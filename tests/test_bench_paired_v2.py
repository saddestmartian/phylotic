"""Fast pure-CPU unit tests for `scripts/bench_paired_v2.py`."""
from __future__ import annotations

import ast
import hashlib
import http.server
import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_paired_v2 as bp2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


MOCK_SERVER_CODE = r'''
import http.server
import json
import os
import re
import sys
import time


def parse_args(argv):
    host = "127.0.0.1"
    port = 8192
    sam_max_k = 63
    no_sam = False
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--host" and i + 1 < len(argv):
            host = argv[i + 1]; i += 2
        elif a == "--port" and i + 1 < len(argv):
            port = int(argv[i + 1]); i += 2
        elif a == "--sam-max-k" and i + 1 < len(argv):
            sam_max_k = int(argv[i + 1]); i += 2
        elif a == "--no-sam":
            no_sam = True; i += 1
        else:
            i += 1
    return host, port, sam_max_k, no_sam


HOST, PORT, SAM_MAX_K, NO_SAM = parse_args(sys.argv)
SLEEP_MS = float(os.environ.get("MOCK_SLEEP_MS", "0"))
SPEED_MULT = float(os.environ.get("MOCK_SPEED_MULT", "1.0"))
DRIFT_FILE = os.environ.get("MOCK_DRIFT_FILE", "")
FORCE_NOSAM_DIFF = os.environ.get("MOCK_NOSAM_DIFF", "0") == "1"

# Optional per-launch drift multiplier for testing CTL1 != CTL2 drift failure.
LAUNCH_MULT = 1.0
if DRIFT_FILE:
    p = DRIFT_FILE
    count = 0
    if os.path.exists(p):
        try:
            count = int(open(p, "r", encoding="utf-8").read().strip() or "0")
        except Exception:
            count = 0
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(str(count + 1))
    # 1st launch (CTL1): 1.0, 2nd (CAND): 1.05, 3rd (CTL2): 1.03 (3% drift > 0.5%)
    if count == 2:
        LAUNCH_MULT = 1.03

SEEN_PREFIXES = []
RESET_COUNT = 0
LAST_TIMINGS = {}

print(f"[MOCK-SERVER] stdout boot host={HOST} port={PORT} sam_k={SAM_MAX_K} no_sam={NO_SAM}", flush=True)
print(f"[MOCK-SERVER] stderr diagnostic ready speed_mult={SPEED_MULT}", file=sys.stderr, flush=True)


def approx_tokens(text):
    return max(1, len(text.split()))


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send_json(200, {
                "status": "ok",
                "engine": "phylotic-mock",
                "model_id": "Mock-Phylotic-35B",
                "arch": "qwen4_exp",
                "sam_max_k": 0 if NO_SAM else SAM_MAX_K,
            })
            return
        if self.path.startswith("/v1/telemetry"):
            self._send_json(200, {
                "status": "ok",
                "model_id": "Mock-Phylotic-35B",
                "arch": "qwen4_exp",
                "kv_mode": "K8V8",
                "drafter_mode": "5L DMTP B=16",
                "vram_used_mib": 12288.0,
                "vram_total_mib": 32768.0,
                "reset_count": RESET_COUNT,
                "last_timings": LAST_TIMINGS,
            })
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        global RESET_COUNT, LAST_TIMINGS
        cl = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        if self.path.startswith("/v1/telemetry/reset"):
            RESET_COUNT += 1
            self._send_json(200, {"status": "ok", "reset": True})
            return
        if self.path.startswith("/v1/chat/completions"):
            if SLEEP_MS > 0:
                time.sleep(SLEEP_MS / 1000.0)
            req = json.loads(raw.decode("utf-8"))
            msgs = req.get("messages") or []
            full_prompt = "\n".join(str(m.get("content", "")) for m in msgs)
            first_user = str(msgs[0].get("content", "")) if msgs else ""
            prompt_n = approx_tokens(full_prompt)

            # Prefix cache simulation: hit if first user message was seen earlier
            cache_n = 0
            for prev in SEEN_PREFIXES:
                if full_prompt.startswith(prev):
                    cache_n = max(cache_n, approx_tokens(prev))
            SEEN_PREFIXES.append(first_user)
            if cache_n > prompt_n:
                cache_n = prompt_n

            uncached_n = max(0, prompt_n - cache_n)
            if cache_n > 0:
                prompt_ms = 5.20
            else:
                prompt_ms = max(18.5, uncached_n / 50.0)
            pp_s = (1000.0 * uncached_n / prompt_ms) if (uncached_n > 0 and prompt_ms > 0) else 0.0

            # Build deterministic response matching needles / SAM edit markers
            needles = re.findall(r"PHYLOTIC-[A-Z0-9-]+", full_prompt)
            if "kDefaultRingCapacity = 1024;" in full_prompt:
                reply = (
                    "```cpp\n"
                    "constexpr uint32_t kDefaultRingCapacity = 2048;\n"
                    "constexpr uint32_t kDefaultMaxRetries = 8;\n"
                    "class RingRecorder { double mean_decode_tps() const noexcept { return 0.0; } };\n"
                    "```"
                )
                if NO_SAM and FORCE_NOSAM_DIFF:
                    reply = reply.replace("2048", "4096")
                sam_rounds = 0 if NO_SAM else 14
                dmtp_rounds = 16 if NO_SAM else 2
                spec_rounds = sam_rounds + dmtp_rounds
                emit_r = 24.0 if not NO_SAM else 4.5
                ms_r = 4.40 / (SPEED_MULT * LAUNCH_MULT)
                pred_n = int(round(spec_rounds * emit_r))
                dec_ms = spec_rounds * ms_r
                tps = 1000.0 * pred_n / dec_ms
            else:
                reply = "Needles: " + ", ".join(needles) if needles else "Telemetry nominal and verified."
                spec_rounds = 50
                sam_rounds = 0
                dmtp_rounds = 50
                emit_r = 4.60
                ms_r = 4.50 / (SPEED_MULT * LAUNCH_MULT)
                pred_n = int(round(spec_rounds * emit_r))
                dec_ms = spec_rounds * ms_r
                tps = 1000.0 * pred_n / dec_ms

            timings = {
                "prompt_n": prompt_n,
                "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": round(pp_s, 2),
                "cache_n": cache_n,
                "predicted_n": pred_n,
                "predicted_ms": round(dec_ms, 3),
                "decode_ms": round(dec_ms, 3),
                "predicted_per_second": round(tps, 2),
                "ms_per_round": round(ms_r, 3),
                "spec_rounds": spec_rounds,
                "spec_accepted": pred_n - spec_rounds,
                "spec_emit_per_round": round(emit_r, 3),
                "dmtp_rounds": dmtp_rounds,
                "sam_rounds": sam_rounds,
                "t1_tail_rounds": 0,
            }
            LAST_TIMINGS = timings
            if req.get("stream", False):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}],
                }
                fin = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": pred_n,
                        "prompt_tokens_details": {"cached_tokens": cache_n},
                    },
                    "timings": timings,
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                return

            self._send_json(200, {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_n,
                    "completion_tokens": pred_n,
                    "prompt_tokens_details": {"cached_tokens": cache_n},
                },
                "timings": timings,
            })
            return
        self._send_json(404, {"error": "not_found"})


srv = http.server.ThreadingHTTPServer((HOST, PORT), Handler)
srv.serve_forever()
'''


def _create_mock_server_binary(work_dir: Path, name: str = "mock_server") -> tuple[Path, Path]:
    """Creates a runnable mock server script + OS-native executable wrapper (.cmd on Windows, .sh on POSIX)."""
    py_script = work_dir / f"{name}.py"
    py_script.write_text(MOCK_SERVER_CODE, encoding="utf-8")
    if os.name == "nt":
        wrapper = work_dir / f"{name}.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{py_script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = work_dir / f"{name}.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py_script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper, py_script


class TestSha256BinaryReuse(unittest.TestCase):
    def test_sha256_calculation_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "phylotic-server.bin"
            payload = b"PHYLOTIC_TEST_BINARY_V2_PAYLOAD" * 1024
            f.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()

            self.assertEqual(bp2.compute_file_sha256(f), expected)
            ident = bp2.verify_binary_sha256(f, expect_sha256=f"SHA256:{expected.upper()}")
            self.assertTrue(ident.verified)
            self.assertEqual(ident.sha256, expected)
            self.assertEqual(ident.size_bytes, len(payload))

            bad_hash = "0" * 64
            with self.assertRaises(ValueError) as ctx:
                bp2.verify_binary_sha256(f, expect_sha256=bad_hash)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

            # Top-level --print-sha256 exits 0 and prints exact hash
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = bp2.main(["--binary", str(f), "--print-sha256", "--expect-sha256", expected])
            self.assertEqual(rc, 0)
            self.assertIn(expected, out_buf.getvalue())

            # Mismatch via CLI exits non-zero cleanly
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad = bp2.main(["--binary", str(f), "--expect-sha256", bad_hash])
            self.assertEqual(rc_bad, 1)
            self.assertIn("SHA-256 mismatch", err_buf.getvalue())


class TestFileRedirectedSubprocessAndTimeouts(unittest.TestCase):
    def test_no_subprocess_pipe_in_server_process(self) -> None:
        """Static AST check + runtime spy guaranteeing ServerProcess never uses subprocess.PIPE."""
        src = (SCRIPTS_DIR / "bench_paired_v2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "ServerProcess":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute):
                        self.assertNotEqual(sub.attr, "PIPE")
                    elif isinstance(sub, ast.Name):
                        self.assertNotEqual(sub.id, "PIPE")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            _, py_script = _create_mock_server_binary(td_p)
            port = _free_port()
            log_path = td_p / "server.log"

            seen_kwargs: dict[str, object] = {}
            orig_popen = subprocess.Popen

            def spy_popen(*args, **kwargs):
                seen_kwargs.update(kwargs)
                return orig_popen(*args, **kwargs)

            with mock.patch("bench_paired_v2.subprocess.Popen", side_effect=spy_popen):
                with bp2.ServerProcess(
                    cmd=[sys.executable, str(py_script), "--host", "127.0.0.1", "--port", str(port)],
                    host="127.0.0.1",
                    port=port,
                    log_path=log_path,
                    boot_timeout_s=15.0,
                ) as srv:
                    self.assertNotEqual(seen_kwargs.get("stdout"), subprocess.PIPE)
                    self.assertNotEqual(seen_kwargs.get("stderr"), subprocess.PIPE)
                    self.assertIsNotNone(seen_kwargs.get("stdout"))
                    self.assertIs(seen_kwargs.get("stdout"), seen_kwargs.get("stderr"))
                    self.assertEqual(srv.health_info.get("status"), "ok")
                    sample = bp2.post_chat_completion(
                        srv.base_url,
                        {"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                        timeout_s=10.0,
                    )
                    self.assertGreater(sample.predicted_per_second, 0.0)

            # Log file received both stdout and stderr from mock server
            log_txt = log_path.read_text(encoding="utf-8")
            self.assertIn("stdout boot", log_txt)
            self.assertIn("stderr diagnostic", log_txt)

            # Server socket is closed after context exit
            with self.assertRaises(Exception):
                bp2.http_get_json(f"http://127.0.0.1:{port}/health", timeout_s=0.5)

    def test_per_request_timeout_and_clean_teardown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            _, py_script = _create_mock_server_binary(td_p)
            port = _free_port()
            log_path = td_p / "slow_server.log"

            with bp2.ServerProcess(
                cmd=[sys.executable, str(py_script), "--host", "127.0.0.1", "--port", str(port)],
                host="127.0.0.1",
                port=port,
                log_path=log_path,
                boot_timeout_s=15.0,
                extra_env={"MOCK_SLEEP_MS": "3000"},
            ) as srv:
                t0 = time.monotonic()
                with self.assertRaises(TimeoutError):
                    bp2.post_chat_completion(
                        srv.base_url,
                        {"model": "mock", "messages": [{"role": "user", "content": "slow"}], "max_tokens": 8},
                        timeout_s=0.35,
                    )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.0)

            # Process cleanly terminated after timeout
            with self.assertRaises(Exception):
                bp2.http_get_json(f"http://127.0.0.1:{port}/health", timeout_s=0.5)

    def test_stage_budget_timeout_and_windows_taskkill_fallback(self) -> None:
        budget = bp2.StageBudget("unit-stage", timeout_s=0.05)
        time.sleep(0.08)
        with self.assertRaises(TimeoutError):
            budget.remaining_s()

        # Verify Windows taskkill /PID <pid> /T /F invocation in kill_process_tree
        fake_proc = mock.MagicMock()
        fake_proc.pid = 424242
        fake_proc.poll.side_effect = [None, 0]
        with mock.patch("bench_paired_v2.os.name", "nt"), mock.patch("bench_paired_v2.subprocess.run") as m_run:
            bp2.kill_process_tree(fake_proc, grace_timeout_s=1.0)
            m_run.assert_called_once()
            cmd_arg = m_run.call_args.args[0]
            self.assertEqual(cmd_arg, ["taskkill", "/PID", "424242", "/T", "/F"])

    def test_keyboard_interrupt_during_boot_reaps_child(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            port = _free_port()
            log_path = td_p / "boot_interrupt.log"
            sleeper = td_p / "sleeper.py"
            sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

            spawned_procs: list[subprocess.Popen[bytes]] = []
            orig_popen = subprocess.Popen

            def capture_popen(*args, **kwargs):
                p = orig_popen(*args, **kwargs)
                if args and isinstance(args[0], (list, tuple)) and str(sleeper) in args[0]:
                    spawned_procs.append(p)
                return p

            srv_obj = bp2.ServerProcess(
                cmd=[sys.executable, str(sleeper)],
                host="127.0.0.1",
                port=port,
                log_path=log_path,
                boot_timeout_s=10.0,
            )
            with mock.patch("bench_paired_v2.subprocess.Popen", side_effect=capture_popen), mock.patch(
                "bench_paired_v2.http_get_json", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    with srv_obj:
                        pass

            self.assertEqual(len(spawned_procs), 1)
            self.assertIsNotNone(spawned_procs[0].poll())
            self.assertIsNone(srv_obj._proc)
            self.assertIsNone(srv_obj._log_fh)


class TestGpuPreflightGuard(unittest.TestCase):
    def test_swap_guard_idle_busy_and_unreachable(self) -> None:
        # Unreachable port passes cleanly
        closed_port = _free_port()
        res_unreach = bp2.check_swap_idle(url=f"http://127.0.0.1:{closed_port}/running", timeout_s=0.5)
        self.assertEqual(res_unreach["status"], "unreachable_ok")

        # Spin up a tiny local mock swap endpoint
        state = {"running": []}

        class SwapHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                body = json.dumps({"running": state["running"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        port = _free_port()
        httpd = http.server.HTTPServer(("127.0.0.1", port), SwapHandler)
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{port}/running"
            res_idle = bp2.check_swap_idle(url=url, timeout_s=2.0)
            self.assertEqual(res_idle["status"], "idle_ok")

            state["running"] = [{"model": "competing-gpu-model"}]
            with self.assertRaises(RuntimeError) as ctx:
                bp2.check_swap_idle(url=url, timeout_s=2.0)
            self.assertIn("GPU pre-flight guard FAILED", str(ctx.exception))
        finally:
            httpd.shutdown()
            httpd.server_close()
            thr.join(timeout=2.0)

    def test_competing_server_process_guard(self) -> None:
        closed_port = _free_port()
        with mock.patch(
            "bench_paired_v2.find_competing_server_processes",
            return_value=[{"name": "phylotic-server.exe", "pid": 99999}],
        ):
            with self.assertRaises(RuntimeError) as ctx:
                bp2.run_gpu_preflight_guard(swap_url=f"http://127.0.0.1:{closed_port}/running")
            self.assertIn("competing phylotic-server", str(ctx.exception))

            # Bypass works when skip_gpu_guard=True
            skipped = bp2.run_gpu_preflight_guard(
                swap_url=f"http://127.0.0.1:{closed_port}/running",
                skip_gpu_guard=True,
            )
            self.assertTrue(skipped["skipped"])


class TestPairedMathAndDriftGate(unittest.TestCase):
    def _mk_agg(self, label: str, tps: float, msr: float, emit: float, text: str = "same") -> bp2.PassAggregate:
        return bp2.PassAggregate(
            label=label,
            median_tps=tps,
            mean_tps=tps,
            median_ms_per_round=msr,
            mean_ms_per_round=msr,
            median_emit_per_round=emit,
            mean_emit_per_round=emit,
            median_prompt_ms=25.0,
            median_pp_s=40000.0,
            samples_tps=[tps],
            samples_ms_per_round=[msr],
            samples_emit_per_round=[emit],
            total_spec_rounds=50,
            total_dmtp_rounds=50,
            total_sam_rounds=0,
            total_t1_tail_rounds=0,
            peak_vram_mib=24000.0,
            boot_ms=1000.0,
            first_output_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            first_output_text=text,
        )

    def test_paired_deltas_and_drift_pass(self) -> None:
        ctl1 = self._mk_agg("ctl1", tps=1000.0, msr=4.500, emit=4.500)
        cand = self._mk_agg("cand", tps=1100.0, msr=4.091, emit=4.500)
        ctl2 = self._mk_agg("ctl2", tps=1002.0, msr=4.491, emit=4.500)

        comp = bp2.evaluate_paired_comparison(ctl1, cand, ctl2, drift_threshold_pct=0.5, temperature=0.0)
        self.assertTrue(comp["drift_gate"]["passed"])
        self.assertEqual(comp["drift_gate"]["status"], "PASS")
        self.assertLessEqual(comp["drift_gate"]["checked_drift_pct"], 0.5)
        self.assertAlmostEqual(comp["ctl_mean"]["tps"], 1001.0, places=2)
        self.assertAlmostEqual(comp["deltas_pct"]["tps"], (1100.0 - 1001.0) / 1001.0 * 100.0, places=2)
        self.assertLess(comp["deltas_pct"]["ms_per_round"], -8.5)
        self.assertAlmostEqual(comp["deltas_pct"]["emit_per_round"], 0.0, places=3)
        self.assertEqual(comp["parity"]["status"], "EXACT")

    def test_paired_drift_fail(self) -> None:
        ctl1 = self._mk_agg("ctl1", tps=1000.0, msr=4.500, emit=4.500)
        cand = self._mk_agg("cand", tps=1050.0, msr=4.286, emit=4.500)
        ctl2 = self._mk_agg("ctl2", tps=1015.0, msr=4.433, emit=4.500)  # ~1.49% drift > 0.5%

        comp = bp2.evaluate_paired_comparison(ctl1, cand, ctl2, drift_threshold_pct=0.5, temperature=0.0)
        self.assertFalse(comp["drift_gate"]["passed"])
        self.assertEqual(comp["drift_gate"]["status"], "FAIL")
        self.assertGreater(comp["drift_gate"]["checked_drift_pct"], 0.5)


class TestEndToEndSubcommandsWithMockServer(unittest.TestCase):
    def test_paired_e2e_pass_and_drift_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wrapper, _ = _create_mock_server_binary(td_p, name="mock_phylotic")
            expected_sha = bp2.compute_file_sha256(wrapper)
            port = _free_port()
            out_json = td_p / "paired.json"
            out_md = td_p / "paired.md"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bp2.main([
                    "paired",
                    "--binary", str(wrapper),
                    "--expect-sha256", expected_sha,
                    "--candidate-env", "MOCK_SPEED_MULT=1.10",
                    "--port", str(port),
                    "--warmup-reps", "1",
                    "--timed-reps", "2",
                    "--max-tokens", "32",
                    "--skip-gpu-guard",
                    "--log-dir", str(td_p / "logs"),
                    "--out-json", str(out_json),
                    "--out-md", str(out_md),
                ])
            self.assertEqual(rc, 0, msg=buf.getvalue())
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["candidate_binary"]["sha256"], expected_sha)
            comp = report["results"]["comparison"]
            self.assertEqual(comp["drift_gate"]["status"], "PASS")
            self.assertAlmostEqual(comp["deltas_pct"]["tps"], 10.0, delta=0.5)
            self.assertAlmostEqual(comp["deltas_pct"]["ms_per_round"], -9.09, delta=0.5)
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Decode (`t/s`)", md_text)
            self.assertIn("Round Time (`ms/r`)", md_text)
            self.assertIn("Spec Emit (`emit/r`)", md_text)
            self.assertIn("**PASS**", md_text)

            # Now simulate CTL1 != CTL2 drift > 0.5% -> exit code 2
            drift_file = td_p / "drift_counter.txt"
            out_json_fail = td_p / "paired_fail.json"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = bp2.main([
                    "paired",
                    "--binary", str(wrapper),
                    "--env", f"MOCK_DRIFT_FILE={drift_file}",
                    "--port", str(_free_port()),
                    "--warmup-reps", "0",
                    "--timed-reps", "1",
                    "--skip-gpu-guard",
                    "--out-json", str(out_json_fail),
                ])
            self.assertEqual(rc2, 2)
            rep2 = json.loads(out_json_fail.read_text(encoding="utf-8"))
            self.assertFalse(rep2["passed"])
            self.assertEqual(rep2["results"]["comparison"]["drift_gate"]["status"], "FAIL")

    def test_warm_ttft_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wrapper, _ = _create_mock_server_binary(td_p, name="mock_warm")
            out_json = td_p / "warm.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bp2.main([
                    "warm-ttft",
                    "--binary", str(wrapper),
                    "--port", str(_free_port()),
                    "--depths", "1k",
                    "--reps", "2",
                    "--warmup-reps", "1",
                    "--skip-gpu-guard",
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 0, msg=buf.getvalue())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            sc = rep["results"]["short_cold"]
            self.assertTrue(sc["under_128_tok"])
            self.assertGreater(sc["median_cold_ttft_ms"], 0.0)
            row = rep["results"]["turns"][0]
            self.assertEqual(row["depth_label"], "1K")
            self.assertGreater(row["turn2_cache_n"], 0)
            self.assertGreater(row["turn2_cache_hit_pct"], 50.0)
            self.assertGreater(row["ttft_speedup_x"], 1.0)
            self.assertIn("Warm Prefix & Short Cold TTFT Scorecard", rep["markdown"])

    def test_depth_panel_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wrapper, _ = _create_mock_server_binary(td_p, name="mock_depth")
            out_json = td_p / "depth.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bp2.main([
                    "depth-panel",
                    "--binary", str(wrapper),
                    "--port", str(_free_port()),
                    "--depths", "512,2k",
                    "--warmup-reps", "0",
                    "--skip-gpu-guard",
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 0, msg=buf.getvalue())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            rows = rep["results"]["depths"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["needles_passed"], rows[0]["needles_total"])
            self.assertGreater(rows[1]["cold_pp_s"], 0.0)
            self.assertIsNotNone(rows[1]["warm_ttft_ms"])
            self.assertIn("Context Depth Scaling Scorecard", rep["markdown"])

    def test_sam_e2e_exactness_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wrapper, _ = _create_mock_server_binary(td_p, name="mock_sam")
            out_json = td_p / "sam_pass.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bp2.main([
                    "sam",
                    "--binary", str(wrapper),
                    "--port", str(_free_port()),
                    "--sam-k", "63",
                    "--reps", "2",
                    "--warmup-reps", "0",
                    "--verify-no-sam",
                    "--skip-gpu-guard",
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 0, msg=buf.getvalue())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["results"]["sam_max_k"], 63)
            self.assertGreater(rep["results"]["sam_round_share_pct"], 50.0)
            self.assertEqual(rep["results"]["exactness"]["no_sam_parity"], "EXACT_TVD0")

            # Now force --no-sam divergence -> exactness gate must fail with exit code 2
            out_json_bad = td_p / "sam_fail.json"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = bp2.main([
                    "sam",
                    "--binary", str(wrapper),
                    "--port", str(_free_port()),
                    "--reps", "1",
                    "--warmup-reps", "0",
                    "--verify-no-sam",
                    "--env", "MOCK_NOSAM_DIFF=1",
                    "--skip-gpu-guard",
                    "--out-json", str(out_json_bad),
                ])
            self.assertEqual(rc2, 2)
            rep2 = json.loads(out_json_bad.read_text(encoding="utf-8"))
            self.assertFalse(rep2["passed"])
            self.assertEqual(rep2["results"]["exactness"]["no_sam_parity"], "MISMATCH")
            self.assertIsNotNone(rep2["results"]["exactness"]["divergence"])


class TestErrorEventsAndStreamingDeadlines(unittest.TestCase):
    def test_sse_and_json_error_events_rejected_without_stale_telemetry(self) -> None:
        """200 OK SSE/JSON error payloads must raise RuntimeError and never record stale telemetry."""
        stale_timings = {
            "prompt_n": 32,
            "prompt_ms": 12.0,
            "prompt_per_second": 2666.7,
            "cache_n": 0,
            "predicted_n": 64,
            "decode_ms": 64.0,
            "predicted_per_second": 1000.0,
            "ms_per_round": 4.0,
            "spec_rounds": 16,
            "spec_accepted": 48,
            "spec_emit_per_round": 4.0,
        }
        state = {
            "mode": "ok",
            "telemetry_hits": 0,
            "chat_hits": 0,
            "last_timings": {},
        }

        class ErrorEventHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send_json(self, code: int, obj: dict[str, object]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.startswith("/health"):
                    self._send_json(200, {"status": "ok", "model_id": "mock-err"})
                    return
                if self.path.startswith("/v1/telemetry"):
                    state["telemetry_hits"] = int(state["telemetry_hits"]) + 1
                    self._send_json(200, {"status": "ok", "last_timings": state["last_timings"]})
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                if self.path.startswith("/v1/telemetry/reset"):
                    self._send_json(200, {"status": "ok", "reset": True})
                    return
                if self.path.startswith("/v1/chat/completions"):
                    req = json.loads(raw.decode("utf-8"))
                    state["chat_hits"] = int(state["chat_hits"]) + 1
                    mode = state["mode"]
                    if mode == "ok_then_sse_error":
                        mode = "ok" if int(state["chat_hits"]) == 1 else "sse_error"
                    if req.get("stream", False):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        if mode == "sse_error":
                            self.wfile.write(b'data: {"error": {"message": "oom"}}\n\n')
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            return
                        state["last_timings"] = stale_timings
                        chunk = {
                            "id": "chatcmpl-ok",
                            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
                        }
                        fin = {
                            "id": "chatcmpl-ok",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "timings": stale_timings,
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    if mode == "json_error":
                        self._send_json(200, {"error": {"message": "oom"}})
                        return
                    state["last_timings"] = stale_timings
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-ok",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                            "timings": stale_timings,
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

        port = _free_port()
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), ErrorEventHandler)
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            # 1) Populate /v1/telemetry with an earlier successful SSE request
            ok_sample = bp2.post_chat_completion(
                base_url,
                {"model": "mock-err", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                timeout_s=5.0,
            )
            self.assertAlmostEqual(ok_sample.predicted_per_second, 1000.0, places=2)
            tel_before = bp2.fetch_server_telemetry(base_url, timeout_s=2.0)
            self.assertEqual(tel_before["last_timings"]["predicted_per_second"], 1000.0)
            hits_before = int(state["telemetry_hits"])

            # 2) SSE 200 OK error event + [DONE] must raise and NEVER fall back to /v1/telemetry
            state["mode"] = "sse_error"
            with self.assertRaises(RuntimeError) as ctx:
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock-err", "messages": [{"role": "user", "content": "boom"}], "stream": True},
                    timeout_s=5.0,
                )
            self.assertIn("oom", str(ctx.exception))
            self.assertEqual(int(state["telemetry_hits"]), hits_before)

            # 3) Non-streaming 200 OK JSON error payload must also raise without falling back to /v1/telemetry
            state["mode"] = "json_error"
            with self.assertRaises(RuntimeError) as ctx_json:
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock-err", "messages": [{"role": "user", "content": "boom"}], "stream": False},
                    timeout_s=5.0,
                )
            self.assertIn("oom", str(ctx_json.exception))
            self.assertEqual(int(state["telemetry_hits"]), hits_before)

            # 4) End-to-end benchmark command must fail and NOT record a passing sample
            state["chat_hits"] = 0
            state["mode"] = "ok_then_sse_error"
            with tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / "sam_err.json"
                err_buf = io.StringIO()
                out_buf = io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = bp2.main([
                        "sam",
                        "--url", base_url,
                        "--warmup-reps", "0",
                        "--reps", "2",
                        "--stream",
                        "--out-json", str(out_json),
                    ])
                self.assertEqual(rc, 1)
                self.assertIn("oom", err_buf.getvalue())
                self.assertFalse(out_json.exists())
        finally:
            httpd.shutdown()
            httpd.server_close()
            thr.join(timeout=2.0)

    def test_trickling_sse_enforces_wall_clock_and_stage_deadline(self) -> None:
        """Trickling SSE (1 byte / 35 ms without newline) must trip TimeoutError in < 0.50 s."""
        stop_evt = threading.Event()
        payload = b'data: {"choices":[{"delta":{"content":"trickling_sse_body_without_newline"}}]}'

        class TricklingSseHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                if cl > 0:
                    self.rfile.read(cl)
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(len(payload)):
                    if stop_evt.is_set():
                        return
                    try:
                        self.wfile.write(payload[i : i + 1])
                        self.wfile.flush()
                    except OSError:
                        return
                    if stop_evt.wait(0.035):
                        return

        port = _free_port()
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), TricklingSseHandler)
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock", "messages": [{"role": "user", "content": "trickle"}], "stream": True},
                    timeout_s=0.20,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.50, msg=f"Trickling SSE took {elapsed:.3f}s (expected < 0.50s)")

            # Also enforce tighter stage_budget.deadline identically during reads
            t1 = time.monotonic()
            budget = bp2.StageBudget("trickle-sse-stage", timeout_s=0.20)
            with self.assertRaises(TimeoutError):
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock", "messages": [{"role": "user", "content": "trickle"}], "stream": True},
                    timeout_s=5.0,
                    stage_budget=budget,
                )
            elapsed_stage = time.monotonic() - t1
            self.assertLess(elapsed_stage, 0.50, msg=f"Stage-budget SSE took {elapsed_stage:.3f}s (expected < 0.50s)")
        finally:
            stop_evt.set()
            httpd.shutdown()
            httpd.server_close()
            thr.join(timeout=2.0)

    def test_trickling_non_streaming_json_enforces_wall_clock_and_stage_deadline(self) -> None:
        """Trickling non-streaming JSON (1 byte / 35 ms) must trip TimeoutError in < 0.50 s."""
        stop_evt = threading.Event()
        payload = json.dumps(
            {
                "id": "chatcmpl-trickle",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "trickling_json_response"}}],
                "timings": {"predicted_per_second": 100.0},
            }
        ).encode("utf-8")

        class TricklingJsonHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                if cl > 0:
                    self.rfile.read(cl)
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                for i in range(len(payload)):
                    if stop_evt.is_set():
                        return
                    try:
                        self.wfile.write(payload[i : i + 1])
                        self.wfile.flush()
                    except OSError:
                        return
                    if stop_evt.wait(0.035):
                        return

        port = _free_port()
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), TricklingJsonHandler)
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock", "messages": [{"role": "user", "content": "trickle"}], "stream": False},
                    timeout_s=0.20,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.50, msg=f"Trickling JSON took {elapsed:.3f}s (expected < 0.50s)")

            # Also enforce tighter stage_budget.deadline identically during reads
            t1 = time.monotonic()
            budget = bp2.StageBudget("trickle-json-stage", timeout_s=0.20)
            with self.assertRaises(TimeoutError):
                bp2.post_chat_completion(
                    base_url,
                    {"model": "mock", "messages": [{"role": "user", "content": "trickle"}], "stream": False},
                    timeout_s=5.0,
                    stage_budget=budget,
                )
            elapsed_stage = time.monotonic() - t1
            self.assertLess(elapsed_stage, 0.50, msg=f"Stage-budget JSON took {elapsed_stage:.3f}s (expected < 0.50s)")
        finally:
            stop_evt.set()
            httpd.shutdown()
            httpd.server_close()
            thr.join(timeout=2.0)


class TestCliHelpAndDepthParsing(unittest.TestCase):
    def test_depth_parsing_and_formatting(self) -> None:
        self.assertEqual(bp2.parse_depth_token("1k"), 1024)
        self.assertEqual(bp2.parse_depth_token("64K"), 65536)
        self.assertEqual(bp2.parse_depth_token("1m"), 1048576)
        self.assertEqual(bp2.parse_depth_token("88800"), 88800)
        self.assertEqual(bp2.format_depth_label(65536), "64K")
        self.assertEqual(bp2.format_depth_label(1048576), "1M")
        with self.assertRaises(ValueError):
            bp2.parse_depth_token("not-a-depth")

    def test_cli_help_all_subcommands(self) -> None:
        for argv in (
            ["--help"],
            ["paired", "--help"],
            ["warm-ttft", "--help"],
            ["depth-panel", "--help"],
            ["sam", "--help"],
            ["step5b-gates", "--help"],
        ):
            res = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "bench_paired_v2.py"), *argv],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"argv={argv} stderr={res.stderr}")
            self.assertTrue(res.stdout.strip())


class TestStep5bGatesIntegrationAndHelpers(unittest.TestCase):
    def test_d7_helper_functions(self) -> None:
        d7 = bp2._load_step5b_gates_module()
        self.assertEqual(d7.normalize_families("qwen4,muse,nano,flash-next"), ["qwen4", "muse", "nano", "flash-next"])
        self.assertEqual(d7.normalize_families("muse-glimmer,nemochonk,flash_next"), ["muse", "nano", "flash-next"])
        with self.assertRaises(ValueError):
            d7.normalize_families("nonexistent_family")

        self.assertEqual(d7.first_diff_index("abc", "abc"), -1)
        self.assertEqual(d7.first_diff_index("abc", "axc"), 1)

        v_mib_pref, key_mib_pref = d7.extract_vram_used_mb({"vram_used_mb": 34.0, "vram_used_mib": 1200.0})
        self.assertEqual((v_mib_pref, key_mib_pref), (1200.0, "vram_used_mib"))
        v_mb_fb, key_mb_fb = d7.extract_vram_used_mb({"vram_used_mb": 34.0})
        self.assertEqual((v_mb_fb, key_mb_fb), (34.0, "vram_used_mb"))
        with self.assertRaises(RuntimeError):
            d7.extract_vram_used_mb({"status": "ok"})

        # `_normalize_argv` must not be confused when a flag value equals another subcommand name (e.g. `--model-id sam`).
        self.assertEqual(
            bp2._normalize_argv(["--step5b-gates", "--url", "http://127.0.0.1:8080", "--model-id", "sam"]),
            ["step5b-gates", "--url", "http://127.0.0.1:8080", "--model-id", "sam"],
        )

        cmd = d7.build_fixture_server_cmd(
            Path("phylotic-server"),
            model_path=Path("m.jane"),
            tokenizer_path=Path("tok.json"),
            ple_file=Path("m.ple"),
            models_dir=Path("mdir"),
        )
        self.assertIn("--port", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--sam-max-k", cmd)
        self.assertIn("63", cmd)
        self.assertIn("--ple-file", cmd)
        self.assertIn("--models-dir", cmd)

    def test_bench_paired_step5b_gates_cli_pass_and_fail(self) -> None:
        d7 = bp2._load_step5b_gates_module()

        # 1. Clean mock server via top-level `--step5b-gates` shorthand -> PASS (rc=0) + JSON/MD artifacts
        with tempfile.TemporaryDirectory() as td, d7._MockStep5bServer() as srv:
            out_json = Path(td) / "step5b.json"
            out_md = Path(td) / "step5b.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bp2.main(
                    [
                        "--step5b-gates",
                        "--url",
                        srv.base_url,
                        "--hot-swap-targets",
                        "muse/muse_mini.jane,qwen4/qwen4_mini_m8.jane",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0, msg=buf.getvalue())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["command"], "step5b-gates")
            self.assertTrue(rep["passed"])
            self.assertEqual(len(rep["results"]["gates"]), 4)
            self.assertTrue(all(g["passed"] for g in rep["results"]["gates"]))
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("Step 5b Determinism & Parity Regression Gates", md_txt)
            self.assertIn("gate4_hotswap_vram_leak", md_txt)

        # 2. Faulty mock server (warm parity break + SAM bleed) via `step5b-gates` subcommand -> FAIL (rc=2)
        with d7._MockStep5bServer(break_warm_parity=True, inject_sam_bleed=True) as srv:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_fail = bp2.main(["step5b-gates", "--url", srv.base_url])
            self.assertEqual(rc_fail, 2)
            self.assertIn("FAIL", buf.getvalue())

    def test_d7_self_test_entrypoint(self) -> None:
        d7 = bp2._load_step5b_gates_module()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = d7.main(["--self-test"])
        self.assertEqual(rc, 0)
        self.assertIn("[PASS]", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
