#!/usr/bin/env python3
"""
Track B Rank 4 (B4): Cross-Model On-Policy Target Trace Collector.
Collects on-policy completions + top-K target token logprobs from an OpenAI-compatible
`/v1/chat/completions` server returning `choices[0].logprobs.content[].top_logprobs`
into compact JSONL trace shards for on-policy Tree-DFlash2 / Hydra-EAGLE (`Arch C`) training.
Pass `--allow-text-only` to collect text-only completions from endpoints (such as current
`phylotic-server`) that do not emit `top_logprobs`; by default missing logprobs are rejected
fail-closed so empty target-distribution shards are never silently written.

Usage:
  python tools/collect_onpolicy_traces.py --self-test
  python tools/collect_onpolicy_traces.py --url http://127.0.0.1:8099 --prompts prompts.jsonl --out traces.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path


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
    return {
        "model": response_json.get("model", "unknown"),
        "text": text,
        "steps": steps,
    }


def collect_from_server(
    url: str,
    prompts: list[str],
    out_path: Path,
    max_tokens: int = 256,
    temperature: float = 0.7,
    require_logprobs: bool = True,
) -> int:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid server URL (http/https required): {url!r}")
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, prompt in enumerate(prompts):
            payload = {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "logprobs": True,
                "top_logprobs": 8,
                "stream": False,
            }
            req = urllib.request.Request(
                endpoint, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            rec = parse_openai_logprobs_trace(body, require_logprobs=require_logprobs)
            rec["prompt_idx"] = idx
            rec["prompt"] = prompt
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def run_self_test() -> None:
    mock_resp = {
        "model": "muse-glimmer-1.5-30b",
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

    print("[PASS] collect_onpolicy_traces --self-test: OpenAI logprobs normalization, fail-closed missing-logprobs guard & JSONL roundtrip OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B B4: Cross-Model On-Policy Trace Collector")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--prompts", type=str, default="")
    ap.add_argument("--out", type=str, default="onpolicy_traces.jsonl")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--allow-text-only", action="store_true",
                    help="Allow collecting text-only completions without logprobs/top_logprobs")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.prompts:
        ap.print_help()
        return
    prompts = [line.strip() for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
    n = collect_from_server(
        args.url, prompts, Path(args.out), args.max_tokens, args.temperature,
        require_logprobs=not args.allow_text_only,
    )
    print(f"Collected {n} on-policy traces -> {args.out}")


if __name__ == "__main__":
    main()
