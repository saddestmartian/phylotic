#!/usr/bin/env python3
"""UD3.5 Thinking-Length Ratio / Overthinking & Empty-Think Collapse Gate (`tools/check_thinking_length.py`).

Pure Python stdlib gate comparing a candidate model's thinking-token lengths and accuracy
against a baseline JSONL/JSON eval log.

Flags:
  - Quant-induced overthinking loops: thinking-length ratio > `max_ratio` (default `1.15x`)
  - Empty-think / premature-close collapse: thinking-length ratio < `min_ratio` (default `0.50x`)
    OR empty-think collapse rate > `max_empty_think_rate` (default `0.10`)
  - Accuracy regression (when accuracy/passed fields are present): drop > `max_accuracy_drop_pp`
    (default `2.0` percentage points)

Exit codes:
  0: PASS
  1: GATE FAIL (overthinking, empty-think collapse, or accuracy regression)
  2: INPUT / USAGE ERROR (missing file, malformed JSONL, zero paired records, etc.)

Usage:
  python tools/check_thinking_length.py --baseline base.jsonl --candidate cand.jsonl [--json]
  python tools/check_thinking_length.py --self-test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_MAX_RATIO = 1.15
DEFAULT_MIN_RATIO = 0.50
DEFAULT_MAX_EMPTY_THINK_RATE = 0.10
DEFAULT_MAX_ACCURACY_DROP_PP = 2.0

_THINK_BLOCK_RE = re.compile(
    r"(?:<think>(.*?)</think>|\[THINK\](.*?)\[/THINK\])",
    re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(r"(?:<think>|\[THINK\])(.*)$", re.DOTALL)


class ThinkingGateError(ValueError):
    """Fail-closed input/schema error for thinking-length gate evaluation."""


@dataclasses.dataclass(frozen=True)
class EvalRecord:
    task_id: str
    thinking_tokens: float
    thinking_estimated: bool
    accuracy: float | None = None


def _coerce_bool_or_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)) and not math.isnan(float(val)) and not math.isinf(float(val)):
        return float(val)
    return None


def _coerce_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isnan(f) and not math.isinf(f) and f >= 0.0:
            return f
    return None


def _estimate_thinking_tokens_from_text(text: str) -> float:
    cleaned = text.strip()
    if not cleaned:
        return 0.0
    return float(len(cleaned.split()))


def _extract_inline_think_text(text: str) -> str | None:
    parts: list[str] = []
    last_end = 0
    saw_any_tag = False
    for m in _THINK_BLOCK_RE.finditer(text):
        saw_any_tag = True
        last_end = m.end()
        body = (m.group(1) if m.group(1) is not None else m.group(2)) or ""
        if body.strip():
            parts.append(body)
    tail = text[last_end:]
    unclosed = _UNCLOSED_THINK_RE.search(tail)
    if unclosed is not None:
        saw_any_tag = True
        if unclosed.group(1).strip():
            parts.append(unclosed.group(1))
    if parts:
        return "\n".join(parts)
    if saw_any_tag:
        return ""
    return None


def _extract_thinking_tokens(rec: dict[str, Any]) -> tuple[float, bool]:
    # 1) Direct top-level numeric token counts
    for key in ("thinking_tokens", "reasoning_tokens", "think_tokens", "thought_tokens"):
        val = _coerce_nonneg_float(rec.get(key))
        if val is not None:
            return val, False

    # 2) Nested `usage` or `metrics` dicts (OpenAI / Phylotic eval format)
    for container_key in ("usage", "metrics"):
        sub = rec.get(container_key)
        if isinstance(sub, dict):
            for key in ("thinking_tokens", "reasoning_tokens", "think_tokens", "thought_tokens"):
                val = _coerce_nonneg_float(sub.get(key))
                if val is not None:
                    return val, False
            details = sub.get("completion_tokens_details")
            if isinstance(details, dict):
                val = _coerce_nonneg_float(details.get("reasoning_tokens"))
                if val is not None:
                    return val, False

    # 3) Explicit reasoning text field (whitespace-token estimate); if empty, fall through
    #    to check inline `<think>`/`[THINK]` in response/content before returning 0.0.
    saw_empty_reasoning = False
    for text_key in ("reasoning_content", "thinking", "reasoning"):
        raw = rec.get(text_key)
        if isinstance(raw, str):
            est = _estimate_thinking_tokens_from_text(raw)
            if est > 0.0:
                return est, True
            saw_empty_reasoning = True

    # 4) Inline `<think>...</think>` or `[THINK]...[/THINK]` in response/output/content
    saw_response_field = False
    for resp_key in ("response", "output", "content", "completion"):
        raw = rec.get(resp_key)
        if isinstance(raw, str):
            saw_response_field = True
            extracted = _extract_inline_think_text(raw)
            if extracted is not None:
                return _estimate_thinking_tokens_from_text(extracted), True

    if saw_empty_reasoning or saw_response_field:
        return 0.0, True

    raise ThinkingGateError(
        "Record lacks thinking token count (thinking_tokens/reasoning_tokens/usage.reasoning_tokens) "
        "and reasoning/response text fields"
    )


def _extract_accuracy(rec: dict[str, Any]) -> float | None:
    for key in ("correct", "passed", "pass", "exact_match", "accuracy", "score", "ok"):
        if key in rec:
            val = _coerce_bool_or_float(rec[key])
            if val is not None:
                return val
    metrics = rec.get("metrics")
    if isinstance(metrics, dict):
        for key in ("correct", "passed", "pass", "exact_match", "accuracy", "score", "ok"):
            if key in metrics:
                val = _coerce_bool_or_float(metrics[key])
                if val is not None:
                    return val
    return None


def _extract_task_id(rec: dict[str, Any], index: int) -> str:
    for key in ("id", "task_id", "prompt_id", "name", "sample_id", "index"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"__idx_{index}"


def load_eval_records(path: Path) -> list[EvalRecord]:
    """Loads eval records from a JSONL or JSON log file."""
    if not path.exists():
        raise ThinkingGateError(f"Log file does not exist: {path}")
    if not path.is_file():
        raise ThinkingGateError(f"Log path is not a regular file: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ThinkingGateError(f"Log file is empty: {path.name}")

    raw_items: list[dict[str, Any]] = []
    # Try whole-file JSON first (list or wrapped object), else parse as JSONL
    parsed_whole = False
    stripped = raw_text.lstrip()
    if stripped.startswith("[") or (stripped.startswith("{") and "\n" not in raw_text.strip()):
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, list):
            parsed_whole = True
            for i, item in enumerate(obj):
                if not isinstance(item, dict):
                    raise ThinkingGateError(f"{path.name}: element #{i} is not a JSON object")
                raw_items.append(item)
        elif isinstance(obj, dict):
            for list_key in ("records", "results", "samples", "items", "evals"):
                if isinstance(obj.get(list_key), list):
                    parsed_whole = True
                    for i, item in enumerate(obj[list_key]):
                        if not isinstance(item, dict):
                            raise ThinkingGateError(
                                f"{path.name}: {list_key}[{i}] is not a JSON object"
                            )
                        raw_items.append(item)
                    break
            if not parsed_whole:
                # Single-line JSON object -> treat as 1-record JSONL
                parsed_whole = True
                raw_items.append(obj)
    elif stripped.startswith("{"):
        # Multi-line JSON object (wrapped list OR pretty-printed single record) vs JSONL
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            for list_key in ("records", "results", "samples", "items", "evals"):
                if isinstance(obj.get(list_key), list):
                    parsed_whole = True
                    for i, item in enumerate(obj[list_key]):
                        if not isinstance(item, dict):
                            raise ThinkingGateError(
                                f"{path.name}: {list_key}[{i}] is not a JSON object"
                            )
                        raw_items.append(item)
                    break
            if not parsed_whole:
                parsed_whole = True
                raw_items.append(obj)

    if not parsed_whole:
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ThinkingGateError(f"{path.name}:{lineno}: malformed JSONL line: {exc}") from exc
            if not isinstance(item, dict):
                raise ThinkingGateError(f"{path.name}:{lineno}: expected JSON object per line")
            raw_items.append(item)

    if not raw_items:
        raise ThinkingGateError(f"No evaluation records found in {path.name}")

    records: list[EvalRecord] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items):
        tid = _extract_task_id(item, idx)
        if tid in seen_ids:
            raise ThinkingGateError(f"{path.name}: duplicate task id {tid!r}")
        seen_ids.add(tid)
        toks, estimated = _extract_thinking_tokens(item)
        acc = _extract_accuracy(item)
        records.append(EvalRecord(task_id=tid, thinking_tokens=toks, thinking_estimated=estimated, accuracy=acc))
    return records


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def evaluate_thinking_length(
    baseline_records: list[EvalRecord],
    candidate_records: list[EvalRecord],
    *,
    max_ratio: float = DEFAULT_MAX_RATIO,
    min_ratio: float = DEFAULT_MIN_RATIO,
    max_empty_think_rate: float = DEFAULT_MAX_EMPTY_THINK_RATE,
    max_accuracy_drop_pp: float = DEFAULT_MAX_ACCURACY_DROP_PP,
    ratio_metric: str = "mean",
    allow_zero_baseline: bool = False,
) -> dict[str, Any]:
    """Compares candidate vs baseline thinking lengths & accuracy and returns a structured gate report."""
    if (
        not math.isfinite(max_ratio)
        or not math.isfinite(min_ratio)
        or max_ratio <= 0.0
        or min_ratio < 0.0
        or min_ratio >= max_ratio
    ):
        raise ThinkingGateError(
            f"Invalid ratio thresholds: min_ratio={min_ratio}, max_ratio={max_ratio} "
            "(require finite 0 <= min_ratio < max_ratio)"
        )
    if not math.isfinite(max_empty_think_rate) or max_empty_think_rate < 0.0 or max_empty_think_rate > 1.0:
        raise ThinkingGateError(
            f"Invalid max_empty_think_rate={max_empty_think_rate} (require finite value in [0.0, 1.0])"
        )
    if not math.isfinite(max_accuracy_drop_pp) or max_accuracy_drop_pp < 0.0:
        raise ThinkingGateError(
            f"Invalid max_accuracy_drop_pp={max_accuracy_drop_pp} (require finite value >= 0.0)"
        )
    if ratio_metric not in ("mean", "median", "total"):
        raise ThinkingGateError(f"Unsupported ratio_metric={ratio_metric!r} (expected mean|median|total)")

    base_map = {r.task_id: r for r in baseline_records}
    cand_map = {r.task_id: r for r in candidate_records}

    paired_ids = [r.task_id for r in baseline_records if r.task_id in cand_map]
    missing_in_candidate = [r.task_id for r in baseline_records if r.task_id not in cand_map]
    extra_in_candidate = [r.task_id for r in candidate_records if r.task_id not in base_map]

    if not paired_ids:
        raise ThinkingGateError(
            f"Zero paired task IDs between baseline ({len(baseline_records)} records) "
            f"and candidate ({len(candidate_records)} records)"
        )

    base_vals = [base_map[tid].thinking_tokens for tid in paired_ids]
    cand_vals = [cand_map[tid].thinking_tokens for tid in paired_ids]
    any_estimated = any(base_map[tid].thinking_estimated or cand_map[tid].thinking_estimated for tid in paired_ids)

    base_total = sum(base_vals)
    cand_total = sum(cand_vals)
    base_mean = statistics.fmean(base_vals)
    cand_mean = statistics.fmean(cand_vals)
    base_median = statistics.median(base_vals)
    cand_median = statistics.median(cand_vals)
    base_p95 = _percentile(sorted(base_vals), 0.95)
    cand_p95 = _percentile(sorted(cand_vals), 0.95)

    mean_ratio = (cand_mean / base_mean) if base_mean > 0.0 else None
    median_ratio = (cand_median / base_median) if base_median > 0.0 else None
    total_ratio = (cand_total / base_total) if base_total > 0.0 else None
    p95_ratio = (cand_p95 / base_p95) if base_p95 > 0.0 else None

    primary_ratio = {
        "mean": mean_ratio,
        "median": median_ratio,
        "total": total_ratio,
    }[ratio_metric]

    # Per-task ratios & empty-think collapse detection (over tasks where baseline actually thought)
    thinking_tasks = 0
    empty_think_collapse_ids: list[str] = []
    overthinking_tasks: list[dict[str, Any]] = []
    underthinking_tasks: list[dict[str, Any]] = []
    per_task_ratios: list[float] = []

    for tid in paired_ids:
        b = base_map[tid].thinking_tokens
        c = cand_map[tid].thinking_tokens
        if b > 0.0:
            thinking_tasks += 1
            r = c / b
            per_task_ratios.append(r)
            if c == 0.0:
                empty_think_collapse_ids.append(tid)
            if r > max_ratio:
                overthinking_tasks.append({"id": tid, "baseline": b, "candidate": c, "ratio": round(r, 4)})
            elif r < min_ratio:
                underthinking_tasks.append({"id": tid, "baseline": b, "candidate": c, "ratio": round(r, 4)})

    empty_think_rate = (len(empty_think_collapse_ids) / thinking_tasks) if thinking_tasks > 0 else 0.0

    # Paired accuracy comparison (when present on matched pairs)
    acc_pairs = [
        (base_map[tid].accuracy, cand_map[tid].accuracy)
        for tid in paired_ids
        if base_map[tid].accuracy is not None and cand_map[tid].accuracy is not None
    ]
    accuracy_info: dict[str, Any] | None = None
    if acc_pairs:
        b_acc = statistics.fmean(a for a, _ in acc_pairs)
        c_acc = statistics.fmean(b for _, b in acc_pairs)
        delta_pp = (c_acc - b_acc) * 100.0
        accuracy_info = {
            "paired_with_accuracy": len(acc_pairs),
            "baseline_accuracy": round(b_acc, 6),
            "candidate_accuracy": round(c_acc, 6),
            "delta_pp": round(delta_pp, 4),
            "max_drop_pp": max_accuracy_drop_pp,
        }

    # Gate verdict
    reasons: list[str] = []
    status_flags: list[str] = []

    if primary_ratio is None:
        if not allow_zero_baseline:
            status_flags.append("ZERO_BASELINE_THINKING")
            reasons.append(
                f"Baseline {ratio_metric} thinking tokens is 0.0; cannot compute thinking-length ratio "
                "(pass --allow-zero-baseline to evaluate accuracy-only)"
            )
    else:
        if primary_ratio > max_ratio:
            status_flags.append("OVERTHINKING")
            reasons.append(
                f"Quant-induced overthinking detected: {ratio_metric}_ratio={primary_ratio:.4f}x > {max_ratio:.2f}x "
                f"(baseline={base_mean:.1f}, candidate={cand_mean:.1f} mean tok)"
            )
        if primary_ratio < min_ratio:
            status_flags.append("EMPTY_THINK_COLLAPSE")
            reasons.append(
                f"Empty-think / premature-close collapse detected: {ratio_metric}_ratio={primary_ratio:.4f}x < {min_ratio:.2f}x "
                f"(baseline={base_mean:.1f}, candidate={cand_mean:.1f} mean tok)"
            )

    if thinking_tasks > 0 and empty_think_rate > max_empty_think_rate:
        if "EMPTY_THINK_COLLAPSE" not in status_flags:
            status_flags.append("EMPTY_THINK_COLLAPSE")
        reasons.append(
            f"Empty-think collapse rate {empty_think_rate:.2%} ({len(empty_think_collapse_ids)}/{thinking_tasks}) "
            f"> threshold {max_empty_think_rate:.2%}"
        )

    if accuracy_info is not None and accuracy_info["delta_pp"] < -max_accuracy_drop_pp:
        status_flags.append("ACCURACY_REGRESSION")
        reasons.append(
            f"Accuracy regression detected: delta={accuracy_info['delta_pp']:+.2f} pp "
            f"(baseline={accuracy_info['baseline_accuracy']:.4f}, candidate={accuracy_info['candidate_accuracy']:.4f}, "
            f"max_drop={max_accuracy_drop_pp:.2f} pp)"
        )

    passed = len(status_flags) == 0
    return {
        "gate": "ud35_thinking_length",
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "status_flags": status_flags,
        "reasons": reasons,
        "ratio_metric": ratio_metric,
        "primary_ratio": round(primary_ratio, 6) if primary_ratio is not None else None,
        "thresholds": {
            "max_ratio": max_ratio,
            "min_ratio": min_ratio,
            "max_empty_think_rate": max_empty_think_rate,
            "max_accuracy_drop_pp": max_accuracy_drop_pp,
        },
        "counts": {
            "baseline_total_records": len(baseline_records),
            "candidate_total_records": len(candidate_records),
            "paired_records": len(paired_ids),
            "thinking_tasks": thinking_tasks,
            "missing_in_candidate": len(missing_in_candidate),
            "extra_in_candidate": len(extra_in_candidate),
            "empty_think_collapse_count": len(empty_think_collapse_ids),
            "overthinking_task_count": len(overthinking_tasks),
            "underthinking_task_count": len(underthinking_tasks),
        },
        "thinking_tokens": {
            "estimated_from_text": any_estimated,
            "baseline_total": round(base_total, 2),
            "candidate_total": round(cand_total, 2),
            "total_ratio": round(total_ratio, 6) if total_ratio is not None else None,
            "baseline_mean": round(base_mean, 4),
            "candidate_mean": round(cand_mean, 4),
            "mean_ratio": round(mean_ratio, 6) if mean_ratio is not None else None,
            "baseline_median": round(base_median, 4),
            "candidate_median": round(cand_median, 4),
            "median_ratio": round(median_ratio, 6) if median_ratio is not None else None,
            "baseline_p95": round(base_p95, 4),
            "candidate_p95": round(cand_p95, 4),
            "p95_ratio": round(p95_ratio, 6) if p95_ratio is not None else None,
            "empty_think_collapse_rate": round(empty_think_rate, 6),
            "per_task_min_ratio": round(min(per_task_ratios), 4) if per_task_ratios else None,
            "per_task_max_ratio": round(max(per_task_ratios), 4) if per_task_ratios else None,
        },
        "accuracy": accuracy_info,
        "flagged_tasks": {
            "empty_think_collapse_ids": empty_think_collapse_ids[:20],
            "overthinking": sorted(overthinking_tasks, key=lambda x: -x["ratio"])[:20],
            "underthinking": sorted(underthinking_tasks, key=lambda x: x["ratio"])[:20],
        },
    }


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="phylotic_think_gate_") as td:
        tmp = Path(td)
        base_p = tmp / "base.jsonl"
        ok_p = tmp / "ok.jsonl"
        over_p = tmp / "over.jsonl"
        coll_p = tmp / "collapse.jsonl"

        base_rows = [
            {"id": f"t{i}", "thinking_tokens": 200 + i * 10, "passed": True}
            for i in range(10)
        ]
        ok_rows = [
            {"id": f"t{i}", "thinking_tokens": int((200 + i * 10) * 1.05), "passed": True}
            for i in range(10)
        ]
        over_rows = [
            {"id": f"t{i}", "thinking_tokens": int((200 + i * 10) * 1.30), "passed": True}
            for i in range(10)
        ]
        coll_rows = [
            {"id": f"t{i}", "thinking_tokens": int((200 + i * 10) * 0.30), "passed": False}
            for i in range(10)
        ]
        for p, rows in ((base_p, base_rows), (ok_p, ok_rows), (over_p, over_rows), (coll_p, coll_rows)):
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        b_recs = load_eval_records(base_p)
        r_ok = evaluate_thinking_length(b_recs, load_eval_records(ok_p))
        assert r_ok["passed"] is True, f"Expected PASS, got {r_ok}"

        r_over = evaluate_thinking_length(b_recs, load_eval_records(over_p))
        assert r_over["passed"] is False and "OVERTHINKING" in r_over["status_flags"], r_over

        r_coll = evaluate_thinking_length(b_recs, load_eval_records(coll_p))
        assert (
            r_coll["passed"] is False
            and "EMPTY_THINK_COLLAPSE" in r_coll["status_flags"]
            and "ACCURACY_REGRESSION" in r_coll["status_flags"]
        ), r_coll

    print("[SELF-TEST PASS] check_thinking_length.py (pass, overthinking >1.15x, collapse <0.5x + acc drop)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="check_thinking_length.py",
        description="UD3.5 Thinking-Length Ratio / Overthinking (>1.15x) & Empty-Think Collapse (<0.5x) Gate.",
    )
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline eval log (JSONL or JSON)")
    ap.add_argument("--candidate", type=Path, default=None, help="Candidate eval log (JSONL or JSON)")
    ap.add_argument("--max-ratio", type=float, default=DEFAULT_MAX_RATIO, help="Max allowed ratio before OVERTHINKING fail (default: 1.15)")
    ap.add_argument("--min-ratio", type=float, default=DEFAULT_MIN_RATIO, help="Min allowed ratio before EMPTY_THINK_COLLAPSE fail (default: 0.50)")
    ap.add_argument("--max-empty-think-rate", type=float, default=DEFAULT_MAX_EMPTY_THINK_RATE, help="Max fraction of baseline-thinking tasks collapsing to 0 think tokens (default: 0.10)")
    ap.add_argument("--max-accuracy-drop-pp", type=float, default=DEFAULT_MAX_ACCURACY_DROP_PP, help="Max allowed accuracy drop in percentage points (default: 2.0)")
    ap.add_argument("--ratio-metric", choices=("mean", "median", "total"), default="mean", help="Primary aggregate ratio metric (default: mean)")
    ap.add_argument("--allow-zero-baseline", action="store_true", help="Allow baseline with 0 thinking tokens (accuracy-only check)")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON report")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in gate self-tests")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.baseline is None or args.candidate is None:
        print("[check_thinking_length] Both --baseline and --candidate are required (or pass --self-test)", file=sys.stderr)
        return 2

    try:
        base_recs = load_eval_records(args.baseline)
        cand_recs = load_eval_records(args.candidate)
        report = evaluate_thinking_length(
            base_recs,
            cand_recs,
            max_ratio=args.max_ratio,
            min_ratio=args.min_ratio,
            max_empty_think_rate=args.max_empty_think_rate,
            max_accuracy_drop_pp=args.max_accuracy_drop_pp,
            ratio_metric=args.ratio_metric,
            allow_zero_baseline=args.allow_zero_baseline,
        )
    except ThinkingGateError as exc:
        print(f"[check_thinking_length] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        tt = report["thinking_tokens"]
        ratio_s = f"{report['primary_ratio']:.4f}x" if report["primary_ratio"] is not None else "n/a"
        acc_s = ""
        if report["accuracy"] is not None:
            acc = report["accuracy"]
            acc_s = f" | acc={acc['candidate_accuracy']:.4f} (delta={acc['delta_pp']:+.2f} pp)"
        print(
            f"[THINKING-GATE {report['verdict']}] paired={report['counts']['paired_records']} "
            f"| {report['ratio_metric']}_ratio={ratio_s} "
            f"(base_mean={tt['baseline_mean']:.1f}, cand_mean={tt['candidate_mean']:.1f}, "
            f"empty_collapse={report['counts']['empty_think_collapse_count']}/{report['counts']['thinking_tasks']})"
            f"{acc_s}"
        )
        for reason in report["reasons"]:
            print(f"  - {reason}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
