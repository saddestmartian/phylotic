#!/usr/bin/env python3
"""Pure-CPU unit & pytest suites for UD3.5 preserve_thinking tooling:
  1. `tools/convert_auto.py --calibration-mix <default|agentic>` (UD3.5 multi-domain agentic calibration mix)
  2. `tools/check_thinking_length.py` (UD3.5 overthinking >1.15x / empty-think collapse <0.5x / accuracy gate)
"""
from __future__ import annotations

import io
import json
import re
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_thinking_length as ctl
import convert_auto as ca


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    cursor = 0
    payloads: list[bytes] = []
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
        payloads.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for p in payloads:
            fh.write(p)


def _run_convert_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = ca.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _run_gate_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = ctl.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ============================================================================
# Part 1: UD3.5 Agentic Calibration Mix in `tools/convert_auto.py`
# ============================================================================
class TestConvertAutoUD35CalibrationMix(unittest.TestCase):
    def test_backward_compatibility_when_omitted_or_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_cal_compat_") as td:
            root = Path(td)
            ckpt = root / "qwen4_ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4MoeForCausalLM"],
                        "model_type": "qwen4_moe",
                        "hc_count": 4,
                        "linear_num_key_heads": 16,
                        "num_experts": 128,
                        "torch_dtype": "bfloat16",
                    }
                ),
                encoding="utf-8",
            )
            out_p = root / "out.jane"

            plan_omitted = ca.build_conversion_plan(input_path=ckpt, out_path=out_p)
            plan_default = ca.build_conversion_plan(
                input_path=ckpt, out_path=out_p, calibration_mix="default"
            )
            self.assertNotIn("calibration", plan_omitted)
            self.assertNotIn("calibration", plan_default)
            self.assertEqual(plan_omitted, plan_default)

            # CLI dry-run omitted vs --calibration-mix default must be 100% identical
            rc1, out1, err1 = _run_convert_cli(
                ["--auto", str(ckpt), "--out", str(out_p), "--dry-run", "--json"]
            )
            rc2, out2, err2 = _run_convert_cli(
                [
                    "--auto",
                    str(ckpt),
                    "--out",
                    str(out_p),
                    "--calibration-mix",
                    "default",
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(rc1, 0, err1)
            self.assertEqual(rc2, 0, err2)
            self.assertEqual(json.loads(out1), json.loads(out2))

    def test_agentic_calibration_profile_determinism_and_domains(self) -> None:
        p1 = ca.build_calibration_profile("agentic")
        p2 = ca.build_calibration_profile("agentic")
        self.assertEqual(p1, p2)
        self.assertEqual(p1["profile"], "agentic")
        self.assertEqual(p1["standard"], "ud35_agentic_v1")
        self.assertTrue(p1["preserve_thinking"])
        self.assertEqual(len(p1["profile_sha256"]), 64)

        # Verify all 4 required UD3.5 domains exist and weights sum strictly to 1.0
        weights = p1["domain_weights"]
        self.assertEqual(
            set(weights.keys()),
            {"agentic_coding", "long_reasoning", "strict_json", "multilingual"},
        )
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        for d, w in weights.items():
            self.assertGreater(w, 0.0, f"Domain {d} must have positive weight")

        # Verify seed samples cover all 4 domains, strict JSON parses cleanly, and multilingual has non-ASCII UTF-8
        samples = p1["samples"]
        self.assertGreaterEqual(len(samples), 8)
        sample_domains = {s["domain"] for s in samples}
        self.assertEqual(sample_domains, set(weights.keys()))

        for s in samples:
            self.assertTrue(s["preserve_thinking"])
            asst_msgs = [m for m in s["messages"] if m["role"] == "assistant"]
            self.assertTrue(asst_msgs, f"Sample {s['id']} missing assistant message")
            for am in asst_msgs:
                self.assertTrue(
                    str(am.get("reasoning_content", "")).strip(),
                    f"Sample {s['id']} must include non-empty reasoning_content",
                )
            if s["domain"] == "strict_json":
                # Assistant content must be strictly valid JSON
                parsed = json.loads(asst_msgs[-1]["content"])
                self.assertIsInstance(parsed, dict)
            if s["domain"] == "multilingual":
                # Must include non-ASCII characters (CJK/European/Arabic/Korean)
                self.assertTrue(any(ord(ch) > 127 for ch in asst_msgs[-1]["content"]))
            if s["domain"] == "agentic_coding":
                # Must include tool calls or unified diff
                has_tool_or_diff = any(m.get("tool_calls") or "```diff" in m.get("content", "") for m in asst_msgs)
                self.assertTrue(has_tool_or_diff)

        # Default profile differs from agentic profile
        p_def = ca.build_calibration_profile("default")
        self.assertEqual(p_def["profile"], "default")
        self.assertNotEqual(p_def["profile_sha256"], p1["profile_sha256"])

    def test_agentic_dry_run_plan_and_standalone_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_cal_plan_") as td:
            root = Path(td)
            ckpt = root / "muse_ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["MuseGlimmerForCausalLM"],
                        "model_type": "muse_glimmer",
                        "torch_dtype": "bfloat16",
                    }
                ),
                encoding="utf-8",
            )
            out_p = root / "muse.jane"

            # Dry-run plan with --calibration-mix agentic preserves legacy packer argv untouched!
            plan_base = ca.build_conversion_plan(input_path=ckpt, out_path=out_p)
            rc, out_txt, err_txt = _run_convert_cli(
                [
                    "--auto",
                    str(ckpt),
                    "--out",
                    str(out_p),
                    "--calibration-mix",
                    "agentic",
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, err_txt)
            plan_ag = json.loads(out_txt)
            self.assertEqual(plan_ag["argv"], plan_base["argv"])
            self.assertIn("calibration", plan_ag)
            cal = plan_ag["calibration"]
            self.assertEqual(cal["mix"], "agentic")
            self.assertEqual(cal["standard"], "ud35_agentic_v1")
            self.assertEqual(cal["profile_file"], "muse.jane.calibration.json")
            self.assertEqual(cal["env"]["PHYLOTIC_CALIBRATION_MIX"], "agentic")
            self.assertEqual(cal["env"]["PHYLOTIC_CALIBRATION_SHA256"], cal["profile_sha256"])
            # Dry-run must NOT write sidecar file
            self.assertFalse(Path(f"{out_p}.calibration.json").exists())

            # --export-calibration alongside --auto without explicit --calibration-mix defaults to agentic
            auto_export_p = root / "auto_export.json"
            rc_ae, out_ae, err_ae = _run_convert_cli(
                [
                    "--auto",
                    str(ckpt),
                    "--out",
                    str(out_p),
                    "--export-calibration",
                    str(auto_export_p),
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(rc_ae, 0, err_ae)
            plan_ae = json.loads(out_ae)
            self.assertIn("calibration", plan_ae)
            self.assertEqual(plan_ae["calibration"]["mix"], "agentic")
            self.assertEqual(plan_ae["calibration"]["profile_file"], "auto_export.json")

            # Standalone export writes deterministic JSON profile
            export_p = root / "ud35_agentic.json"
            rc_ex, out_ex, err_ex = _run_convert_cli(
                ["--calibration-mix", "agentic", "--export-calibration", str(export_p), "--json"]
            )
            self.assertEqual(rc_ex, 0, err_ex)
            ex_summary = json.loads(out_ex)
            self.assertTrue(export_p.is_file())
            self.assertEqual(ex_summary["calibration_file"], "ud35_agentic.json")
            self.assertEqual(ex_summary["profile_sha256"], cal["profile_sha256"])
            loaded = json.loads(export_p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["profile_sha256"], cal["profile_sha256"])

    def test_end_to_end_calibration_sidecar_and_hygiene_clean_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_cal_e2e_") as td:
            root = Path(td)
            rng = np.random.default_rng(7)
            bf16_u16 = rng.integers(0, 65536, size=(16, 128), dtype=np.uint16)
            emb_st = root / "embed_tokens.safetensors"
            _write_safetensors(emb_st, {"model.embed_tokens.weight": ("BF16", [16, 128], bf16_u16.tobytes())})

            out_vblk = root / "embed_ud35.vblk"
            rc, out_txt, err_txt = _run_convert_cli(
                [
                    "--auto",
                    str(emb_st),
                    "--out",
                    str(out_vblk),
                    "--calibration-mix",
                    "agentic",
                    "--verify",
                    "--emit-sha256",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, err_txt)
            payload = json.loads(out_txt)
            self.assertTrue(payload["verifications"][0]["verified"])

            cal_file = Path(f"{out_vblk}.calibration.json")
            man_file = Path(f"{out_vblk}.manifest.json")
            self.assertTrue(cal_file.is_file())
            self.assertTrue(man_file.is_file())

            man_raw = man_file.read_text(encoding="utf-8")
            man = json.loads(man_raw)
            self.assertEqual(man["calibration_mix"], "agentic")
            self.assertEqual(man["calibration_standard"], "ud35_agentic_v1")
            self.assertEqual(man["calibration_profile_file"], "embed_ud35.vblk.calibration.json")
            self.assertEqual(
                man["calibration_profile_sha256"],
                json.loads(cal_file.read_text(encoding="utf-8"))["profile_sha256"],
            )
            # Public-hygiene check: ZERO absolute paths, drive letters, or path separators in manifest or calibration!
            self.assertNotIn(str(root), man_raw)
            self.assertIsNone(re.search(r"[A-Za-z]:[/\\]", man_raw))
            self.assertNotIn("/", man["calibration_profile_file"])
            self.assertNotIn("\\", man["calibration_profile_file"])

    def test_invalid_calibration_mix_fails_closed(self) -> None:
        with self.assertRaises(ca.AutoDetectError):
            ca.resolve_calibration_mix("bogus_mix")


# ============================================================================
# Part 2: UD3.5 Thinking-Length Ratio / Overthinking Gate (`tools/check_thinking_length.py`)
# ============================================================================
class TestCheckThinkingLengthGate(unittest.TestCase):
    def test_healthy_candidate_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_ok_") as td:
            root = Path(td)
            base_p = root / "base.jsonl"
            cand_p = root / "cand.jsonl"
            _write_jsonl(
                base_p,
                [
                    {"id": f"p{i}", "thinking_tokens": 300 + i * 20, "correct": True}
                    for i in range(10)
                ],
            )
            # Candidate within [0.50x, 1.15x] (~1.04x) and same accuracy
            _write_jsonl(
                cand_p,
                [
                    {"id": f"p{i}", "thinking_tokens": int((300 + i * 20) * 1.04), "correct": True}
                    for i in range(10)
                ],
            )
            rc, out_txt, err_txt = _run_gate_cli(
                ["--baseline", str(base_p), "--candidate", str(cand_p), "--json"]
            )
            self.assertEqual(rc, 0, err_txt)
            rep = json.loads(out_txt)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["verdict"], "PASS")
            self.assertEqual(rep["status_flags"], [])
            self.assertGreater(rep["primary_ratio"], 1.0)
            self.assertLessEqual(rep["primary_ratio"], 1.15)
            self.assertAlmostEqual(rep["accuracy"]["delta_pp"], 0.0, places=4)

    def test_overthinking_above_1_15x_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_over_") as td:
            root = Path(td)
            base_p = root / "base.jsonl"
            cand_p = root / "cand.jsonl"
            _write_jsonl(base_p, [{"id": f"p{i}", "thinking_tokens": 200, "passed": True} for i in range(8)])
            _write_jsonl(cand_p, [{"id": f"p{i}", "thinking_tokens": 260, "passed": True} for i in range(8)])  # 1.30x

            rc, out_txt, err_txt = _run_gate_cli(
                ["--baseline", str(base_p), "--candidate", str(cand_p), "--json"]
            )
            self.assertEqual(rc, 1, err_txt)
            rep = json.loads(out_txt)
            self.assertFalse(rep["passed"])
            self.assertIn("OVERTHINKING", rep["status_flags"])
            self.assertAlmostEqual(rep["primary_ratio"], 1.30, places=4)
            self.assertEqual(rep["counts"]["overthinking_task_count"], 8)

    def test_empty_think_collapse_below_0_5x_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_coll_") as td:
            root = Path(td)
            base_p = root / "base.jsonl"
            cand_p = root / "cand.jsonl"
            _write_jsonl(base_p, [{"id": f"p{i}", "thinking_tokens": 400, "passed": True} for i in range(8)])
            _write_jsonl(cand_p, [{"id": f"p{i}", "thinking_tokens": 120, "passed": True} for i in range(8)])  # 0.30x

            rc, out_txt, err_txt = _run_gate_cli(
                ["--baseline", str(base_p), "--candidate", str(cand_p), "--json"]
            )
            self.assertEqual(rc, 1, err_txt)
            rep = json.loads(out_txt)
            self.assertFalse(rep["passed"])
            self.assertIn("EMPTY_THINK_COLLAPSE", rep["status_flags"])
            self.assertAlmostEqual(rep["primary_ratio"], 0.30, places=4)

    def test_partial_empty_think_collapse_rate_catches_masked_mean(self) -> None:
        """Even if 2 runaway prompts mask 3 empty-think collapses in the mean, empty-think rate > 10% MUST fail!"""
        with tempfile.TemporaryDirectory(prefix="ud35_gate_masked_") as td:
            root = Path(td)
            base_p = root / "base.jsonl"
            cand_p = root / "cand.jsonl"
            _write_jsonl(base_p, [{"id": f"p{i}", "thinking_tokens": 200} for i in range(10)])
            # 3 tasks collapsed to 0 thinking tokens (30% > 10%), while 2 overthought to keep mean ~1.0x
            cand_vals = [0, 0, 0, 500, 500, 200, 200, 200, 200, 200]
            _write_jsonl(cand_p, [{"id": f"p{i}", "thinking_tokens": v} for i, v in enumerate(cand_vals)])

            rc, out_txt, _ = _run_gate_cli(["--baseline", str(base_p), "--candidate", str(cand_p), "--json"])
            self.assertEqual(rc, 1)
            rep = json.loads(out_txt)
            self.assertAlmostEqual(rep["primary_ratio"], 1.0, places=4)
            self.assertIn("EMPTY_THINK_COLLAPSE", rep["status_flags"])
            self.assertEqual(rep["counts"]["empty_think_collapse_count"], 3)
            self.assertAlmostEqual(rep["thinking_tokens"]["empty_think_collapse_rate"], 0.3, places=4)

    def test_accuracy_regression_fails_even_when_length_ratio_ok(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_acc_") as td:
            root = Path(td)
            base_p = root / "base.jsonl"
            cand_p = root / "cand.jsonl"
            _write_jsonl(base_p, [{"id": f"p{i}", "thinking_tokens": 250, "passed": True} for i in range(10)])
            # 8/10 passed -> -20.0 pp drop (> 2.0 pp threshold)
            _write_jsonl(
                cand_p,
                [{"id": f"p{i}", "thinking_tokens": 255, "passed": i < 8} for i in range(10)],
            )
            rc, out_txt, _ = _run_gate_cli(["--baseline", str(base_p), "--candidate", str(cand_p), "--json"])
            self.assertEqual(rc, 1)
            rep = json.loads(out_txt)
            self.assertIn("ACCURACY_REGRESSION", rep["status_flags"])
            self.assertAlmostEqual(rep["accuracy"]["delta_pp"], -20.0, places=4)

    def test_nested_usage_json_wrapper_and_inline_think_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_formats_") as td:
            root = Path(td)
            # JSON wrapped object with nested OpenAI usage.completion_tokens_details.reasoning_tokens
            base_p = root / "base.json"
            base_p.write_text(
                json.dumps(
                    {
                        "results": [
                            {"task_id": "q1", "usage": {"completion_tokens_details": {"reasoning_tokens": 10}}},
                            {"task_id": "q2", "response": "[THINK]one two three four five six seven eight nine ten[/THINK]Ans"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cand_p = root / "cand.json"
            cand_p.write_text(
                json.dumps(
                    [
                        {"task_id": "q1", "response": "<think>a b c d e f g h i j</think>\nFinal"},
                        {"task_id": "q2", "reasoning_content": "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"},
                    ]
                ),
                encoding="utf-8",
            )
            out_rep = root / "report.json"
            rc, out_txt, err_txt = _run_gate_cli(
                ["--baseline", str(base_p), "--candidate", str(cand_p), "--out", str(out_rep), "--json"]
            )
            self.assertEqual(rc, 0, err_txt)
            rep = json.loads(out_txt)
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["thinking_tokens"]["estimated_from_text"])
            self.assertAlmostEqual(rep["primary_ratio"], 1.0, places=4)
            self.assertTrue(out_rep.is_file())
            self.assertEqual(json.loads(out_rep.read_text(encoding="utf-8")), rep)

    def test_fail_closed_on_malformed_empty_or_unpaired_logs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_err_") as td:
            root = Path(td)
            empty_p = root / "empty.jsonl"
            empty_p.write_text("", encoding="utf-8")
            bad_p = root / "bad.jsonl"
            bad_p.write_text("{not valid json\n", encoding="utf-8")
            a_p = root / "a.jsonl"
            b_p = root / "b.jsonl"
            _write_jsonl(a_p, [{"id": "x1", "thinking_tokens": 100}])
            _write_jsonl(b_p, [{"id": "y1", "thinking_tokens": 100}])

            rc_e, _, _ = _run_gate_cli(["--baseline", str(empty_p), "--candidate", str(a_p)])
            self.assertEqual(rc_e, 2)
            rc_b, _, _ = _run_gate_cli(["--baseline", str(bad_p), "--candidate", str(a_p)])
            self.assertEqual(rc_b, 2)
            rc_u, _, _ = _run_gate_cli(["--baseline", str(a_p), "--candidate", str(b_p)])
            self.assertEqual(rc_u, 2)

    def test_edge_cases_empty_reasoning_fallthrough_unclosed_pretty_json_and_thresholds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ud35_gate_edge_") as td:
            root = Path(td)
            # Pretty-printed single JSON object (multi-line) + empty reasoning_content falling through to inline <think>
            base_p = root / "base_pretty.json"
            base_p.write_text(
                json.dumps(
                    {
                        "id": "single_1",
                        "reasoning_content": "",
                        "content": "<think></think><think>one two three four five",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            cand_p = root / "cand_pretty.json"
            cand_p.write_text(
                json.dumps(
                    {
                        "id": "single_1",
                        "reasoning_content": "",
                        "response": "<think>a b c d e</think>\nDone.",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rc, out_txt, err_txt = _run_gate_cli(
                ["--baseline", str(base_p), "--candidate", str(cand_p), "--json"]
            )
            self.assertEqual(rc, 0, err_txt)
            rep = json.loads(out_txt)
            self.assertTrue(rep["passed"])
            self.assertAlmostEqual(rep["thinking_tokens"]["baseline_mean"], 5.0, places=4)
            self.assertAlmostEqual(rep["thinking_tokens"]["candidate_mean"], 5.0, places=4)
            self.assertAlmostEqual(rep["primary_ratio"], 1.0, places=4)

            # Threshold validation: NaN/inf and negative rates/drops must fail closed (exit 2)
            for bad_args in (
                ["--max-ratio", "nan"],
                ["--min-ratio", "inf"],
                ["--max-empty-think-rate", "-0.1"],
                ["--max-empty-think-rate", "1.5"],
                ["--max-accuracy-drop-pp", "-1.0"],
                ["--max-accuracy-drop-pp", "nan"],
            ):
                rc_bad, _, _ = _run_gate_cli(
                    ["--baseline", str(base_p), "--candidate", str(cand_p), *bad_args]
                )
                self.assertEqual(rc_bad, 2, f"Expected exit 2 for {bad_args}")

    def test_self_test_flag_passes(self) -> None:
        rc, out_txt, err_txt = _run_gate_cli(["--self-test"])
        self.assertEqual(rc, 0, err_txt)
        self.assertIn("SELF-TEST PASS", out_txt)


if __name__ == "__main__":
    unittest.main()
