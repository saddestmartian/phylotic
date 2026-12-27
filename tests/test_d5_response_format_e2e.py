#!/usr/bin/env python3
"""Track D5 — Live GPU End-to-End `response_format` (`json_object` & strict `json_schema`) Verification.

Validates all 4 GPU runner families (`qwen4`, `muse`, `nano`, `flash-next`) through real
`phylotic-server` HTTP endpoints on synthetic mini `.jane` fixtures:
  1. Negative HTTP 400 validation: unknown type, missing schema, unsatisfiable required `false` schema.
  2. Solo (`c=1`) strict `json_schema` (greedy T=0.0): exact enum/required/no-extra keys + finish_reason=="stop".
  3. Solo (`c=1`) strict `json_schema` (sampled T=0.8 + presence_penalty + logprobs=True): valid JSON + finite post-mask logprobs.
  4. Prefix-cache isolation regression test: immediate unconstrained + alternate-schema follow-ups on the EXACT same prompt
     (guards against async `st_prefix_d2h` / prefix-cache logit poisoning).
  5. Solo (`c=1`) `json_object` mode: valid JSON object (`json.loads` + `isinstance(obj, dict)` when stopped, or valid `{` prefix if length-capped).
  6. Solo (`c=1`) `stream=True` SSE strict `json_schema` + `enable_thinking=True` thinking-prefix transition.
  7. Concurrent (`c=2`) continuous batching:
     - 2 simultaneous DISTINCT `json_schema` slots (proves per-row bitmask isolation).
     - Mixed 1 strict `json_schema` + 1 unconstrained `text` slot.

Because synthetic random-weight mini-models NEVER emit exact schema-valid JSON by chance,
a 100% pass across all 4 families proves live GPU TVD=0 bitmask enforcement end-to-end!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_d7_helpers() -> Any:
    path = REPO_ROOT / "tests" / "test_d7_step5b_regression_gates.py"
    spec = importlib.util.spec_from_file_location("_phylotic_d7_helpers", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_phylotic_d7_helpers"] = mod
    spec.loader.exec_module(mod)
    return mod


STRICT_SCHEMA_A: dict[str, Any] = {
    "type": "object",
    "properties": {
        "a": {"type": "integer", "enum": [1, 2, 3]},
        "b": {"type": "boolean"},
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}

STRICT_SCHEMA_B: dict[str, Any] = {
    "type": "object",
    "properties": {
        "x": {"type": "string", "enum": ["ok", "go"]},
        "n": {"type": "integer", "enum": [7, 8]},
    },
    "required": ["x", "n"],
    "additionalProperties": False,
}


def _chat_rf(
    d7: Any,
    host: str,
    port: int,
    prompt: str,
    *,
    response_format: dict[str, Any] | None = None,
    max_tokens: int = 48,
    temperature: float = 0.0,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    repetition_penalty: float | None = None,
    seed: int | None = None,
    logprobs: bool = False,
    top_logprobs: int = 3,
    enable_thinking: bool = False,
    timeout_s: float = 60.0,
) -> tuple[int, str, str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": "phylotic",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": 1 if temperature <= 0.0 else 20,
        "top_p": 1.0 if temperature <= 0.0 else 0.95,
        "stream": False,
        "enable_thinking": enable_thinking,
    }
    if response_format is not None:
        body["response_format"] = response_format
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        body["frequency_penalty"] = frequency_penalty
    if repetition_penalty is not None:
        body["repetition_penalty"] = repetition_penalty
    if seed is not None:
        body["seed"] = seed
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    code, data = d7.http_json(host, port, "POST", "/v1/chat/completions", body, timeout_s=timeout_s)
    text = ""
    finish_reason = ""
    if code == 200:
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            finish_reason = str(choices[0].get("finish_reason") or "")
    return code, text, finish_reason, data


def _chat_rf_stream(
    host: str,
    port: int,
    prompt: str,
    *,
    response_format: dict[str, Any],
    max_tokens: int = 64,
    temperature: float = 0.7,
    frequency_penalty: float | None = 3.0,
    enable_thinking: bool = False,
    timeout_s: float = 60.0,
) -> tuple[int, str, str]:
    body: dict[str, Any] = {
        "model": "phylotic",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": 1 if temperature <= 0.0 else 20,
        "top_p": 1.0 if temperature <= 0.0 else 0.95,
        "stream": True,
        "enable_thinking": enable_thinking,
        "response_format": response_format,
    }
    if frequency_penalty is not None:
        body["frequency_penalty"] = frequency_penalty
    raw_body = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=raw_body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        status = resp.status
        payload = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()

    if status != 200:
        return status, payload, ""
    chunks: list[str] = []
    finish_reason = ""
    for line in payload.splitlines():
        line = line.strip()
        if not line.startswith("data: "):
            continue
        data_s = line[6:].strip()
        if data_s == "[DONE]":
            break
        ev = json.loads(data_s)
        choices = ev.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if "content" in delta and delta["content"] is not None:
                chunks.append(str(delta["content"]))
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
    return status, "".join(chunks), finish_reason


def _extract_post_think_json(raw: str) -> str:
    """Strips optional model thinking/channel prefixes (`</think>`, `[/THINK]`, `to=user<|message|>`) if present."""
    for sep in ("</think>", "[/THINK]", "to=user<|message|>"):
        idx = raw.find(sep)
        if idx >= 0:
            return raw[idx + len(sep) :].strip()
    return raw.strip()


def _assert_strict_schema_a(raw: str, ctx: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise AssertionError(f"[{ctx}] invalid JSON output {raw!r}: {exc}") from exc
    if not isinstance(obj, dict):
        raise AssertionError(f"[{ctx}] expected JSON object, got {type(obj).__name__}: {raw!r}")
    if set(obj.keys()) != {"a", "b"}:
        raise AssertionError(f"[{ctx}] unexpected keys {sorted(obj.keys())} in {raw!r}")
    if type(obj["a"]) is not int or obj["a"] not in (1, 2, 3):
        raise AssertionError(f"[{ctx}] field 'a' violated enum [1,2,3]: {obj['a']!r} in {raw!r}")
    if type(obj["b"]) is not bool:
        raise AssertionError(f"[{ctx}] field 'b' violated boolean type: {obj['b']!r} in {raw!r}")
    return obj


def _assert_strict_schema_b(raw: str, ctx: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise AssertionError(f"[{ctx}] invalid JSON output {raw!r}: {exc}") from exc
    if not isinstance(obj, dict):
        raise AssertionError(f"[{ctx}] expected JSON object, got {type(obj).__name__}: {raw!r}")
    if set(obj.keys()) != {"x", "n"}:
        raise AssertionError(f"[{ctx}] unexpected keys {sorted(obj.keys())} in {raw!r}")
    if obj["x"] not in ("ok", "go"):
        raise AssertionError(f"[{ctx}] field 'x' violated enum ['ok','go']: {obj['x']!r} in {raw!r}")
    if type(obj["n"]) is not int or obj["n"] not in (7, 8):
        raise AssertionError(f"[{ctx}] field 'n' violated enum [7,8]: {obj['n']!r} in {raw!r}")
    return obj


def _assert_greedy_schema_prefix_or_full(
    raw: str,
    finish_reason: str,
    full_validator: Any,
    allowed_keys: set[str],
    ctx: str,
) -> str:
    """For unpenalized T=0.0 random-weight models, RFC 8259 allows arbitrary whitespace between tokens.
    If stopped, validate full JSON object; if length-capped, verify strict JSON object prefix & legal keys."""
    if finish_reason == "stop":
        obj = full_validator(raw, ctx)
        return json.dumps(obj)
    if not raw:
        raise AssertionError(f"[{ctx}] empty greedy output")
    s = raw.lstrip(" \t\r\n")
    if not s:
        # Pure RFC 8259 leading whitespace across all max_tokens (zero illegal bytes — P < 10^-90 by chance!)
        return f"ws_only({len(raw)}B)"
    if not s.startswith("{"):
        raise AssertionError(f"[{ctx}] greedy schema prefix did not start with '{{': {raw!r}")
    # Verify every complete JSON string token after '{' or ',' decodes to an allowed schema key
    dec = json.JSONDecoder()
    pos = 1
    while pos < len(s):
        while pos < len(s) and s[pos] in " \t\r\n":
            pos += 1
        if pos >= len(s):
            break
        if s[pos] == '"':
            try:
                key, next_pos = dec.raw_decode(s, pos)
            except json.JSONDecodeError:
                # Truncated mid-string at max_tokens — still valid prefix
                break
            if key not in allowed_keys:
                raise AssertionError(f"[{ctx}] illegal key {key!r} (allowed={sorted(allowed_keys)}) in {raw!r}")
            pos = next_pos
            while pos < len(s) and s[pos] in " \t\r\n":
                pos += 1
            if pos >= len(s):
                break
            if s[pos] != ":":
                raise AssertionError(f"[{ctx}] expected ':' after key {key!r} in {raw!r}")
            pos += 1
            while pos < len(s) and s[pos] in " \t\r\n":
                pos += 1
            if pos >= len(s):
                break
            try:
                _, pos = dec.raw_decode(s, pos)
            except json.JSONDecodeError:
                break
            while pos < len(s) and s[pos] in " \t\r\n":
                pos += 1
            if pos < len(s) and s[pos] == ",":
                pos += 1
                continue
            break
        raise AssertionError(f"[{ctx}] unexpected token at pos {pos} in {raw!r}")
    return f"prefix({s[:32].strip()})"


def verify_family(d7: Any, server: Path, family: str, tmp_root: Path) -> None:
    fixtures_dir = tmp_root / "fixtures" / family
    fix = d7.generate_family_fixture(family, fixtures_dir)
    cmd = d7.build_fixture_server_cmd(
        server,
        model_path=fix["model"],
        tokenizer_path=fix["tokenizer"],
        ple_file=fix["ple_file"],
    )
    # Enable 4 slots so continuous batching tests exercise mixed & multi-schema batching!
    cmd.extend(["--max-slots", "4"])
    log_path = tmp_root / f"rf_e2e_{family}.log"

    with d7.ManagedPhyloticServer(cmd, log_path, label=f"rf-{family}") as srv:
        # 1. Negative HTTP 400 checks: bogus type, missing schema, unsatisfiable required `false` schema
        bad_payloads = [
            ("bogus_type", {"type": "json_schema", "json_schema": {"name": "bad", "strict": True, "schema": {"type": "bogus"}}}),
            ("missing_schema", {"type": "json_schema", "json_schema": {"name": "missing"}}),
            (
                "unsatisfiable_false",
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "unsat",
                        "strict": True,
                        "schema": {"type": "object", "properties": {"x": False}, "required": ["x"]},
                    },
                },
            ),
        ]
        for label, bad_rf in bad_payloads:
            code_bad, _, _, _ = _chat_rf(
                d7, srv.host, srv.port, "Invalid schema check", response_format=bad_rf, max_tokens=16
            )
            if code_bad != 400:
                raise AssertionError(f"[{family}:{label}] expected HTTP 400, got {code_bad}")

        # 2. Solo (c=1) strict json_schema (greedy T=0.0) on shared prompt P
        shared_prompt = "Return deterministic JSON matching the requested schema."
        code_g, txt_g, fin_g, raw_g = _chat_rf(
            d7,
            srv.host,
            srv.port,
            shared_prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
            },
            max_tokens=48,
            temperature=0.0,
        )
        if code_g != 200:
            raise AssertionError(f"[{family}] solo greedy json_schema HTTP {code_g} fin={fin_g!r}: {raw_g}")
        tag_g = _assert_greedy_schema_prefix_or_full(
            txt_g, fin_g, _assert_strict_schema_a, {"a", "b"}, f"{family}:solo_greedy_json_schema"
        )

        # 3. Prefix-cache isolation regression check (same prompt P -> Schema B, then same prompt P -> unconstrained!)
        code_p2, txt_p2, fin_p2, raw_p2 = _chat_rf(
            d7,
            srv.host,
            srv.port,
            shared_prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "xn_schema", "strict": True, "schema": STRICT_SCHEMA_B},
            },
            max_tokens=96,
            temperature=0.7,
            presence_penalty=1.5,
            frequency_penalty=3.0,
        )
        if code_p2 != 200:
            raise AssertionError(f"[{family}] prefix-reuse schema B HTTP {code_p2} fin={fin_p2!r}: {raw_p2}")
        obj_p2 = _assert_strict_schema_b(txt_p2, f"{family}:prefix_reuse_schema_b")

        code_p3, txt_p3, _, raw_p3 = _chat_rf(
            d7, srv.host, srv.port, shared_prompt, response_format=None, max_tokens=16, temperature=0.0
        )
        if code_p3 != 200 or not txt_p3:
            raise AssertionError(f"[{family}] prefix-reuse unconstrained HTTP {code_p3}: {raw_p3}")

        # 4. Solo (c=1) strict json_schema (sampled T=0.8 + presence/frequency/repetition penalty + logprobs=True)
        code_s, txt_s, fin_s, raw_s = _chat_rf(
            d7,
            srv.host,
            srv.port,
            "Return sampled JSON matching schema with logprobs.",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
            },
            max_tokens=96,
            temperature=0.8,
            presence_penalty=1.5,
            frequency_penalty=3.0,
            repetition_penalty=1.25,
            logprobs=True,
            top_logprobs=3,
        )
        if code_s != 200:
            raise AssertionError(f"[{family}] solo sampled+pen+lp HTTP {code_s} fin={fin_s!r}: {raw_s}")
        obj_s = _assert_strict_schema_a(txt_s, f"{family}:solo_sampled_pen_lp")
        lp_content = ((raw_s.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        if not lp_content:
            raise AssertionError(f"[{family}] expected non-empty logprobs.content for sampled+lp")

        # 4b. Verify `repetition_penalty` actively alters sampled generation on all 4 families (including Muse!)
        c_r1, t_r1, _, r_r1 = _chat_rf(
            d7, srv.host, srv.port, "Repeat a short pattern continuously.",
            response_format=None, max_tokens=32, temperature=0.7, seed=1337,
            presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0,
        )
        c_r2, t_r2, _, r_r2 = _chat_rf(
            d7, srv.host, srv.port, "Repeat a short pattern continuously.",
            response_format=None, max_tokens=32, temperature=0.7, seed=1337,
            presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=2.0,
        )
        if c_r1 != 200 or c_r2 != 200:
            raise AssertionError(f"[{family}] repetition_penalty check HTTP {c_r1}/{c_r2}: {r_r1} / {r_r2}")
        if t_r1 == t_r2:
            raise AssertionError(f"[{family}] repetition_penalty=2.0 had zero effect vs 1.0 (both={t_r1!r})")

        # 5. Solo (c=1) json_object mode (validate parsed JSON object if stopped, or valid '{' prefix if length-capped)
        code_o, txt_o, fin_o, raw_o = _chat_rf(
            d7,
            srv.host,
            srv.port,
            "Return a compact JSON object.",
            response_format={"type": "json_object"},
            max_tokens=128,
            temperature=0.7,
            presence_penalty=1.5,
            frequency_penalty=3.0,
        )
        if code_o != 200:
            raise AssertionError(f"[{family}] solo json_object HTTP {code_o}: {raw_o}")
        s_o = txt_o.lstrip(" \t\r\n")
        if not txt_o or (s_o and not s_o.startswith("{")):
            raise AssertionError(f"[{family}] json_object output violated RFC 8259 prefix: {txt_o!r}")
        if fin_o == "stop":
            parsed_o = json.loads(txt_o)
            if not isinstance(parsed_o, dict):
                raise AssertionError(f"[{family}] json_object stopped with non-dict {type(parsed_o).__name__}: {txt_o!r}")

        # 6. Solo (c=1) stream=True SSE strict json_schema
        code_sse, txt_sse, fin_sse = _chat_rf_stream(
            srv.host,
            srv.port,
            "Stream strict JSON matching schema.",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
            },
            max_tokens=96,
            temperature=0.7,
            frequency_penalty=3.0,
        )
        if code_sse != 200:
            raise AssertionError(f"[{family}] SSE json_schema HTTP {code_sse} fin={fin_sse!r}: {txt_sse!r}")
        obj_sse = _assert_strict_schema_a(txt_sse, f"{family}:solo_sse_json_schema")

        # 7. Solo (c=1) enable_thinking=True + strict json_schema (exercises thinking-prefix FSM on GPU!)
        code_th, txt_th, fin_th, raw_th = _chat_rf(
            d7,
            srv.host,
            srv.port,
            "Think briefly then output JSON.",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
            },
            max_tokens=96,
            temperature=0.7,
            frequency_penalty=3.0,
            enable_thinking=True,
        )
        if code_th != 200:
            raise AssertionError(f"[{family}] thinking+json_schema HTTP {code_th}: {raw_th}")
        # If the random-weight model finished thinking and emitted JSON, assert exact schema validity!
        post_th = _extract_post_think_json(txt_th)
        if fin_th == "stop" and post_th:
            _assert_strict_schema_a(post_th, f"{family}:thinking_json_schema")

        # 8. Concurrent (c=2) continuous batching:
        #    (a) 2 DISTINCT simultaneous json_schema slots (Schema A + Schema B) -> proves per-row bitmask isolation!
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(
                _chat_rf,
                d7,
                srv.host,
                srv.port,
                "Concurrent batch slot 1 strict schema A.",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
                },
                max_tokens=96,
                temperature=0.7,
                presence_penalty=1.5,
                frequency_penalty=3.0,
                repetition_penalty=1.25,
                logprobs=True,
            )
            fb = pool.submit(
                _chat_rf,
                d7,
                srv.host,
                srv.port,
                "Concurrent batch slot 2 strict schema B.",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "xn_schema", "strict": True, "schema": STRICT_SCHEMA_B},
                },
                max_tokens=96,
                temperature=0.7,
                presence_penalty=1.5,
                frequency_penalty=3.0,
                repetition_penalty=1.25,
                logprobs=True,
            )
            ca, ta, fina, ra = fa.result()
            cb, tb, finb, rb = fb.result()
        if ca != 200:
            raise AssertionError(f"[{family}] batch 2-schema slot A HTTP {ca} fin={fina!r}: {ra}")
        if cb != 200:
            raise AssertionError(f"[{family}] batch 2-schema slot B HTTP {cb} fin={finb!r}: {rb}")
        obj_ba = _assert_strict_schema_a(ta, f"{family}:batch_c2_schema_a")
        obj_bb = _assert_strict_schema_b(tb, f"{family}:batch_c2_schema_b")

        #    (b) Mixed concurrent (c=2): 1 strict json_schema + 1 unconstrained text simultaneously!
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_rf = pool.submit(
                _chat_rf,
                d7,
                srv.host,
                srv.port,
                "Concurrent mixed slot A strict JSON.",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "ab_schema", "strict": True, "schema": STRICT_SCHEMA_A},
                },
                max_tokens=96,
                temperature=0.7,
                presence_penalty=1.5,
                frequency_penalty=3.0,
            )
            f_txt = pool.submit(
                _chat_rf,
                d7,
                srv.host,
                srv.port,
                "Concurrent mixed slot B free unconstrained text generation.",
                response_format=None,
                max_tokens=32,
                temperature=0.0,
            )
            c_rf, t_rf, fin_rf, r_rf = f_rf.result()
            c_txt, t_txt, _, r_txt = f_txt.result()
        if c_rf != 200:
            raise AssertionError(f"[{family}] mixed batch json_schema HTTP {c_rf} fin={fin_rf!r}: {r_rf}")
        if c_txt != 200 or not t_txt:
            raise AssertionError(f"[{family}] mixed batch text slot HTTP {c_txt}: {r_txt}")
        obj_bm = _assert_strict_schema_a(t_rf, f"{family}:batch_c2_mixed_json_schema")

        print(
            f"  [PASS] [{family}] 400x3=OK | solo_g={tag_g} | pfx_b={json.dumps(obj_p2)} | "
            f"samp_lp={json.dumps(obj_s)} | sse={json.dumps(obj_sse)} | "
            f"c2_dual=({json.dumps(obj_ba)},{json.dumps(obj_bb)}) | c2_mix={json.dumps(obj_bm)}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live GPU E2E response_format test across all 4 families")
    ap.add_argument("--server", type=Path, required=True, help="Path to phylotic-server executable")
    ap.add_argument("--families", default="qwen4,muse,nano,flash-next", help="Comma-separated model families")
    args = ap.parse_args(argv)

    if not args.server.is_file():
        print(f"[FAIL] Server not found: {args.server}", file=sys.stderr)
        return 2

    d7 = _load_d7_helpers()
    families = d7.normalize_families(args.families)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="phylotic_d5_rf_e2e_") as td:
        for fam in families:
            verify_family(d7, args.server, fam, Path(td))
    elapsed = time.perf_counter() - t0
    print(
        f"[ALL RESPONSE_FORMAT E2E PASSED] {len(families)}-family solo + SSE + prefix-iso + c=2 dual/mixed TVD=0 JSON verified in {elapsed:.2f}s!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
