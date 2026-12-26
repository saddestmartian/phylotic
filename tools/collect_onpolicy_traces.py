#!/usr/bin/env python3
"""
Track B Rank 4 (B4): Cross-Model On-Policy Target Trace Collector.
Collects on-policy completions + top-K target token logprobs from an OpenAI-compatible
`/v1/chat/completions` server (including `phylotic-server`, which natively emits
`choices[0].logprobs.content[].top_logprobs` for `0..20` top logprobs) into compact
JSONL trace shards for on-policy Tree-DFlash2 / Hydra-EAGLE (`Arch C`) training.

Supports both plain-text `.txt`/line-delimited prompt files and structured JSONL prompt
manifests (`{"id", "domain", "context_band", "temperature", "max_tokens", "messages" | "prompt"}`),
preserving prompt metadata (`prompt_id`, `domain`, `context_band`, `temperature`, `usage`)
in each output trace JSONL line and supporting safe `--resume` deduplication.

Pass `--allow-text-only` to collect text-only completions from legacy or third-party
endpoints that do not emit `top_logprobs`; by default missing logprobs are rejected
fail-closed so empty target-distribution shards are never silently written.

Usage:
  python tools/collect_onpolicy_traces.py --self-test
  python tools/collect_onpolicy_traces.py --url http://127.0.0.1:8099 --prompts prompts.jsonl --out traces.jsonl
  python tools/collect_onpolicy_traces.py --url http://127.0.0.1:8099 --model qwen4 --prompts manifest.jsonl --out traces.jsonl --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import math
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Sequence


def parse_openai_logprobs_trace(response_json: dict, require_logprobs: bool = True) -> dict:
    """Convert an OpenAI /v1/chat/completions response with logprobs into a normalized trace record."""
    choices = response_json.get("choices") or []
    if not choices:
        raise ValueError("OpenAI response missing 'choices'")
    choice = choices[0]
    text = (choice.get("message") or {}).get("content") or ""
    lp_obj = choice.get("logprobs")
    lp_content = (lp_obj or {}).get("content") if isinstance(lp_obj, dict) else None
    if require_logprobs:
        if not isinstance(lp_content, list) or (text and len(lp_content) == 0):
            raise ValueError(
                "OpenAI response missing required 'choices[0].logprobs.content' for training trace "
                "(endpoint does not emit top_logprobs; use a logprobs-enabled server or pass --allow-text-only)"
            )
    lp_content = lp_content or []
    steps = []
    any_top = False
    for item in lp_content:
        top = item.get("top_logprobs") or []
        raw_lps = [float(entry["logprob"]) for entry in top if entry.get("logprob") is not None]
        toks = [entry["token"] for entry in top if entry.get("logprob") is not None]
        if toks:
            any_top = True
        max_lp = max(raw_lps) if raw_lps else 0.0
        probs = [math.exp(max(-700.0, lp - max_lp)) for lp in raw_lps]
        s = sum(probs)
        if s > 0.0:
            probs = [p / s for p in probs]
        item_lp = item.get("logprob")
        steps.append({
            "token": item.get("token", ""),
            "logprob": float(item_lp) if item_lp is not None else -100.0,
            "top_tokens": toks,
            "top_probs": probs,
        })
    if require_logprobs and steps and not any_top:
        raise ValueError(
            "OpenAI response contained 'logprobs.content' without 'top_logprobs' distributions "
            "(pass --allow-text-only to disable target-distribution validation)"
        )
    usage = response_json.get("usage")
    return {
        "model": response_json.get("model", "unknown"),
        "text": text,
        "steps": steps,
        "usage": usage if isinstance(usage, dict) else {},
    }


def load_prompts(path: Path) -> list[str | dict[str, Any]]:
    """Load prompts from either a plain-text line file or a structured JSONL manifest.

    Each non-empty line is parsed as a structured JSON object when it is valid JSON
    mapping containing `"prompt"` or `"messages"` (with optional `"id"`, `"domain"`,
    `"context_band"`, `"temperature"`, `"max_tokens"`); otherwise it is kept as a
    plain-text prompt string.
    """
    items: list[str | dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and ("prompt" in obj or "messages" in obj):
                items.append(obj)
                continue
        items.append(line)
    return items


def _normalize_prompt_entry(
    item: str | dict[str, Any],
    default_max_tokens: int,
    default_temperature: float,
) -> dict[str, Any]:
    if isinstance(item, str):
        return {
            "prompt_id": None,
            "domain": None,
            "context_band": None,
            "temperature": float(default_temperature),
            "max_tokens": int(default_max_tokens),
            "messages": [{"role": "user", "content": item}],
            "prompt": item,
        }
    if not isinstance(item, dict):
        raise ValueError(f"Unsupported prompt entry type: {type(item).__name__}")

    raw_id = item.get("id")
    if raw_id is None:
        raw_id = item.get("prompt_id")
    prompt_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else None

    raw_messages = item.get("messages")
    raw_prompt = item.get("prompt")
    if isinstance(raw_messages, list) and raw_messages:
        messages = raw_messages
        if isinstance(raw_prompt, str):
            prompt_text = raw_prompt
        else:
            user_msgs = [
                str(m.get("content", ""))
                for m in messages
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            prompt_text = user_msgs[-1] if user_msgs else str(messages[-1].get("content", "") if isinstance(messages[-1], dict) else "")
    elif raw_prompt is not None:
        prompt_text = str(raw_prompt)
        messages = [{"role": "user", "content": prompt_text}]
    else:
        raise ValueError(f"Structured prompt entry missing both 'messages' and 'prompt': {item!r}")

    eff_temp = float(item["temperature"]) if item.get("temperature") is not None else float(default_temperature)
    eff_max_tokens = int(item["max_tokens"]) if item.get("max_tokens") is not None else int(default_max_tokens)
    return {
        "prompt_id": prompt_id,
        "domain": item.get("domain"),
        "context_band": item.get("context_band"),
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
        "messages": messages,
        "prompt": prompt_text,
    }


def load_completed_keys(out_path: Path) -> tuple[set[str], set[int]]:
    """Read already-collected `prompt_id` and `prompt_idx` keys from an existing output JSONL file."""
    seen_ids: set[str] = set()
    seen_idxs: set[int] = set()
    if not out_path.exists():
        return seen_ids, seen_idxs
    for line_no, raw_line in enumerate(out_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSONL line {line_no} in existing output file {out_path}: {exc}") from exc
        if not isinstance(rec, dict):
            continue
        pid = rec.get("prompt_id")
        if pid is not None and str(pid) != "":
            seen_ids.add(str(pid))
        pidx = rec.get("prompt_idx")
        if isinstance(pidx, int) and not isinstance(pidx, bool):
            seen_idxs.add(pidx)
    return seen_ids, seen_idxs


def collect_from_server(
    url: str,
    prompts: Sequence[str | dict[str, Any]],
    out_path: Path,
    max_tokens: int = 256,
    temperature: float = 0.7,
    require_logprobs: bool = True,
    model: str = "default",
    top_logprobs: int = 8,
    timeout: float = 600.0,
    resume: bool = False,
    limit: int = 0,
    concurrency: int = 1,
) -> int:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid server URL (http/https required): {url!r}")
    if top_logprobs < 0 or top_logprobs > 20:
        raise ValueError(f"--top-logprobs must be in [0, 20], got {top_logprobs}")
    if timeout <= 0.0:
        raise ValueError(f"--timeout must be positive, got {timeout}")
    if limit < 0:
        raise ValueError(f"--limit must be >= 0, got {limit}")
    if concurrency < 1:
        raise ValueError(f"--concurrency must be >= 1, got {concurrency}")

    endpoint = url.rstrip("/") + "/v1/chat/completions"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    seen_idxs: set[int] = set()
    if resume and out_path.exists():
        seen_ids, seen_idxs = load_completed_keys(out_path)

    selected = list(prompts[:limit]) if limit > 0 else list(prompts)
    work_items: list[tuple[int, dict[str, Any]]] = []
    for idx, raw_item in enumerate(selected):
        entry = _normalize_prompt_entry(raw_item, max_tokens, temperature)
        prompt_id = entry["prompt_id"]
        if resume:
            if prompt_id is not None and prompt_id in seen_ids:
                continue
            if prompt_id is None and idx in seen_idxs:
                continue
            if prompt_id is not None:
                seen_ids.add(prompt_id)
            seen_idxs.add(idx)
        work_items.append((idx, entry))

    appending = resume and out_path.exists()
    needs_leading_newline = False
    if appending and out_path.stat().st_size > 0:
        with out_path.open("rb") as rfh:
            rfh.seek(-1, 2)
            needs_leading_newline = rfh.read(1) != b"\n"
    mode = "a" if appending else "w"
    written = 0
    write_lock = threading.Lock()

    def _fetch_one(idx: int, entry: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": entry["messages"],
            "max_tokens": entry["max_tokens"],
            "temperature": entry["temperature"],
            "stream": False,
        }
        if require_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        rec = parse_openai_logprobs_trace(body, require_logprobs=require_logprobs)
        rec["prompt_idx"] = idx
        rec["prompt_id"] = entry["prompt_id"]
        rec["domain"] = entry["domain"]
        rec["context_band"] = entry["context_band"]
        rec["temperature"] = entry["temperature"]
        rec["prompt"] = entry["prompt"]
        return rec

    with out_path.open(mode, encoding="utf-8") as fh:
        if needs_leading_newline:
            fh.write("\n")
            fh.flush()
        if not work_items:
            return 0
        if concurrency == 1:
            for idx, entry in work_items:
                rec = _fetch_one(idx, entry)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                written += 1
        else:
            abort_ev = threading.Event()

            def _worker(item: tuple[int, dict[str, Any]]) -> int:
                if abort_ev.is_set():
                    return 0
                idx, entry = item
                rec = _fetch_one(idx, entry)
                if abort_ev.is_set():
                    return 0
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                with write_lock:
                    if abort_ev.is_set():
                        return 0
                    fh.write(line)
                    fh.flush()
                return 1

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_worker, item) for item in work_items]
                try:
                    for fut in concurrent.futures.as_completed(futures):
                        written += fut.result()
                except Exception:
                    abort_ev.set()
                    for fut in futures:
                        fut.cancel()
                    raise
    return written


def run_self_test() -> None:
    mock_resp = {
        "model": "muse-glimmer-1.5-30b",
        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
        "choices": [{
            "message": {"content": "Hello world"},
            "logprobs": {
                "content": [
                    {
                        "token": "Hello",
                        "logprob": -0.2,
                        "top_logprobs": [
                            {"token": "Hello", "logprob": -0.2},
                            {"token": "Hi", "logprob": -1.8},
                        ],
                    },
                    {
                        "token": " world",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": " world", "logprob": -0.1},
                            {"token": " there", "logprob": -2.4},
                        ],
                    },
                ]
            },
        }],
    }
    rec = parse_openai_logprobs_trace(mock_resp)
    assert rec["model"] == "muse-glimmer-1.5-30b"
    assert rec["usage"] == {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}
    assert len(rec["steps"]) == 2
    assert abs(sum(rec["steps"][0]["top_probs"]) - 1.0) < 1e-6
    assert rec["steps"][0]["top_probs"][0] > rec["steps"][0]["top_probs"][1]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "traces.jsonl"
        p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        loaded = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
        assert loaded["text"] == "Hello world"

    # Fail-closed check: non-empty completion lacking logprobs MUST be rejected by default!
    no_lp_resp = {
        "model": "phylotic-server",
        "choices": [{"message": {"content": "Hello without logprobs"}}],
    }
    try:
        parse_openai_logprobs_trace(no_lp_resp, require_logprobs=True)
        raise AssertionError("Expected ValueError when logprobs are missing")
    except ValueError:
        pass
    text_only_rec = parse_openai_logprobs_trace(no_lp_resp, require_logprobs=False)
    assert text_only_rec["text"] == "Hello without logprobs" and text_only_rec["steps"] == []

    # Fail-closed check: logprobs present without top_logprobs MUST also be rejected by default!
    no_top_resp = {
        "model": "mock",
        "choices": [{
            "message": {"content": "Hi"},
            "logprobs": {"content": [{"token": "Hi", "logprob": -0.1, "top_logprobs": []}]},
        }],
    }
    try:
        parse_openai_logprobs_trace(no_top_resp, require_logprobs=True)
        raise AssertionError("Expected ValueError when top_logprobs are empty")
    except ValueError:
        pass

    # End-to-end test: structured JSONL manifest loading, plain-text loading, metadata preservation,
    # --model / --top-logprobs / --limit, --concurrency 4, and --resume deduplication over a local mock HTTP server.
    seen_requests: list[dict[str, Any]] = []
    req_lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0, "delay_s": 0.0}

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            with req_lock:
                seen_requests.append(req_body)
                state["in_flight"] += 1
                if state["in_flight"] > state["max_in_flight"]:
                    state["max_in_flight"] = state["in_flight"]
                delay_s = state["delay_s"]
            try:
                if delay_s > 0.0:
                    time.sleep(delay_s)
                user_text = req_body["messages"][-1]["content"]
                resp_body = {
                    "model": req_body.get("model", "default"),
                    "usage": {
                        "prompt_tokens": len(user_text.split()) + 4,
                        "completion_tokens": 2,
                        "total_tokens": len(user_text.split()) + 6,
                    },
                    "choices": [{
                        "message": {"content": f"Echo: {user_text[:16]}"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "Echo:",
                                    "logprob": -0.15,
                                    "top_logprobs": [
                                        {"token": "Echo:", "logprob": -0.15},
                                        {"token": "Reply:", "logprob": -2.1},
                                    ],
                                },
                                {
                                    "token": " ok",
                                    "logprob": -0.05,
                                    "top_logprobs": [
                                        {"token": " ok", "logprob": -0.05},
                                        {"token": " done", "logprob": -3.0},
                                    ],
                                },
                            ]
                        },
                    }],
                }
                raw = json.dumps(resp_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            finally:
                with req_lock:
                    state["in_flight"] -= 1

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1) Structured JSONL manifest (both `prompt` and `messages` forms)
            manifest_path = td_path / "manifest.jsonl"
            manifest_rows = [
                {
                    "id": "code-001",
                    "domain": "code",
                    "context_band": "8k",
                    "temperature": 0.2,
                    "max_tokens": 128,
                    "prompt": "Write a binary search in Rust.",
                },
                {
                    "id": "math-002",
                    "domain": "math",
                    "context_band": "16k",
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Prove sqrt(2) is irrational."},
                    ],
                },
                {
                    "id": "agent-003",
                    "domain": "agentic",
                    "context_band": "64k",
                    "prompt": "Summarize the build error.",
                },
            ]
            manifest_path.write_text(
                "\n".join(json.dumps(r) for r in manifest_rows) + "\n",
                encoding="utf-8",
            )
            loaded_manifest = load_prompts(manifest_path)
            assert len(loaded_manifest) == 3 and isinstance(loaded_manifest[0], dict)

            out_manifest = td_path / "manifest_traces.jsonl"
            # First pass with --limit 2
            n1 = collect_from_server(
                base_url, loaded_manifest, out_manifest,
                max_tokens=256, temperature=0.7, require_logprobs=True,
                model="mistral5-nano", top_logprobs=12, timeout=30.0,
                resume=False, limit=2,
            )
            assert n1 == 2 and len(seen_requests) == 2
            assert seen_requests[0]["model"] == "mistral5-nano"
            assert seen_requests[0]["top_logprobs"] == 12
            assert seen_requests[0]["temperature"] == 0.2
            assert seen_requests[0]["max_tokens"] == 128
            assert seen_requests[1]["messages"][0]["role"] == "system"
            assert seen_requests[1]["temperature"] == 0.0
            assert seen_requests[1]["max_tokens"] == 64

            # Second pass with --resume across all 3 items -> must skip first 2 and append only agent-003!
            n2 = collect_from_server(
                base_url, loaded_manifest, out_manifest,
                max_tokens=256, temperature=0.7, require_logprobs=True,
                model="mistral5-nano", top_logprobs=12, timeout=30.0,
                resume=True, limit=0,
            )
            assert n2 == 1 and len(seen_requests) == 3

            # Third pass with --resume -> all 3 already collected, must write 0 and send 0 HTTP requests!
            n3 = collect_from_server(
                base_url, loaded_manifest, out_manifest,
                max_tokens=256, temperature=0.7, require_logprobs=True,
                model="mistral5-nano", top_logprobs=12, timeout=30.0,
                resume=True, limit=0,
            )
            assert n3 == 0 and len(seen_requests) == 3

            records = [json.loads(line) for line in out_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert [r["prompt_id"] for r in records] == ["code-001", "math-002", "agent-003"]
            assert [r["domain"] for r in records] == ["code", "math", "agentic"]
            assert [r["context_band"] for r in records] == ["8k", "16k", "64k"]
            assert [r["temperature"] for r in records] == [0.2, 0.0, 0.7]
            assert all(isinstance(r["usage"], dict) and r["usage"].get("completion_tokens") == 2 for r in records)

            # 2) Plain-text prompt file + --resume deduplication by prompt_idx
            txt_path = td_path / "prompts.txt"
            txt_path.write_text("First plain prompt\n\nSecond plain prompt\n", encoding="utf-8")
            loaded_txt = load_prompts(txt_path)
            assert loaded_txt == ["First plain prompt", "Second plain prompt"]

            out_txt = td_path / "txt_traces.jsonl"
            t1 = collect_from_server(
                base_url, loaded_txt, out_txt,
                max_tokens=64, temperature=0.6, require_logprobs=True,
                model="default", top_logprobs=8, timeout=30.0,
                resume=False, limit=1,
            )
            assert t1 == 1
            t2 = collect_from_server(
                base_url, loaded_txt, out_txt,
                max_tokens=64, temperature=0.6, require_logprobs=True,
                model="default", top_logprobs=8, timeout=30.0,
                resume=True, limit=0,
            )
            assert t2 == 1
            txt_records = [json.loads(line) for line in out_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert [r["prompt_idx"] for r in txt_records] == [0, 1]
            assert [r["prompt"] for r in txt_records] == ["First plain prompt", "Second plain prompt"]
            assert all(r["prompt_id"] is None and r["temperature"] == 0.6 for r in txt_records)

            # 3) Concurrent collection (--concurrency 4) + thread-safe JSONL + --resume dedup
            par_prompts = [
                {"id": f"par-{i:03d}", "domain": "code", "context_band": "4k", "prompt": f"Parallel prompt #{i}"}
                for i in range(8)
            ]
            out_par = td_path / "par_traces.jsonl"
            with req_lock:
                state["max_in_flight"] = 0
                state["delay_s"] = 0.03
            c1 = collect_from_server(
                base_url, par_prompts, out_par,
                max_tokens=64, temperature=0.5, require_logprobs=True,
                model="qwen4", top_logprobs=8, timeout=30.0,
                resume=False, limit=4, concurrency=4,
            )
            assert c1 == 4
            with req_lock:
                assert state["max_in_flight"] >= 2, f"Expected parallel requests, max_in_flight={state['max_in_flight']}"
                req_count_after_c1 = len(seen_requests)

            c2 = collect_from_server(
                base_url, par_prompts, out_par,
                max_tokens=64, temperature=0.5, require_logprobs=True,
                model="qwen4", top_logprobs=8, timeout=30.0,
                resume=True, limit=0, concurrency=4,
            )
            assert c2 == 4
            c3 = collect_from_server(
                base_url, par_prompts, out_par,
                max_tokens=64, temperature=0.5, require_logprobs=True,
                model="qwen4", top_logprobs=8, timeout=30.0,
                resume=True, limit=0, concurrency=4,
            )
            assert c3 == 0
            with req_lock:
                assert len(seen_requests) == req_count_after_c1 + 4
                state["delay_s"] = 0.0

            par_records = [json.loads(line) for line in out_par.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(par_records) == 8
            assert {r["prompt_id"] for r in par_records} == {f"par-{i:03d}" for i in range(8)}
            assert {r["prompt_idx"] for r in par_records} == set(range(8))
    finally:
        server.shutdown()
        server.server_close()

    print(
        "[PASS] collect_onpolicy_traces --self-test: OpenAI logprobs normalization, "
        "fail-closed guard, structured JSONL manifest & plain-text loading, metadata preservation, "
        "--concurrency 4 parallel collection, and --resume deduplication OK"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B B4: Cross-Model On-Policy Trace Collector")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="default",
                    help="Model identifier sent in /v1/chat/completions payload (default: 'default')")
    ap.add_argument("--prompts", type=str, default="",
                    help="Path to plain-text line prompts (.txt) or structured JSONL prompt manifest (.jsonl)")
    ap.add_argument("--out", type=str, default="onpolicy_traces.jsonl")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-logprobs", type=int, default=8,
                    help="Number of top token logprobs requested per step (0..20, default: 8)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="Per-request HTTP timeout in seconds (default: 600.0)")
    ap.add_argument("--resume", action="store_true",
                    help="Append to existing --out file and skip already-collected prompt_id / prompt_idx entries")
    ap.add_argument("--limit", type=int, default=0,
                    help="Maximum number of prompts from the input file to process (0 = all)")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="Number of concurrent in-flight HTTP requests (default: 1; e.g. 8..16 for batched serving)")
    ap.add_argument("--allow-text-only", action="store_true",
                    help="Allow collecting text-only completions without logprobs/top_logprobs")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.prompts:
        ap.print_help()
        return
    prompts = load_prompts(Path(args.prompts))
    n = collect_from_server(
        args.url,
        prompts,
        Path(args.out),
        args.max_tokens,
        args.temperature,
        require_logprobs=not args.allow_text_only,
        model=args.model,
        top_logprobs=args.top_logprobs,
        timeout=args.timeout,
        resume=args.resume,
        limit=args.limit,
        concurrency=args.concurrency,
    )
    print(f"Collected {n} on-policy traces -> {args.out}")


if __name__ == "__main__":
    main()
