#!/usr/bin/env python3
"""
Pure-CPU Unit Test Suite for Track B1/B4 Google Colab GPU Training Pipeline:
  1. `tools/train_drafter_colab.py --self-test` & end-to-end training + checkpoint resume + `.jane` contract tests
  2. `tools/package_traces_for_colab.py --self-test` & 3-band/PII/top_logprobs/SHA-256 fail-closed tests
  3. `tools/colab_train_b1_b4.ipynb` nbformat 4 schema, AST syntax, CLI flag parity, and zero-secrets audit

Strictly forces `CUDA_VISIBLE_DEVICES=""` so it NEVER touches any local GPU.

Usage:
  python tests/test_train_drafter_colab.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Enforce pure-CPU execution before any library import
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import package_traces_for_colab as pkg
import train_drafter_colab as tr


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


class TestTrackB1B4ColabPipeline(unittest.TestCase):
    def test_01_train_drafter_colab_cli_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "train_drafter_colab.py"), "--self-test"],
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"train_drafter_colab.py --self-test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("[PASS] train_drafter_colab --self-test", proc.stdout)

    def test_02_package_traces_cli_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "package_traces_for_colab.py"), "--self-test"],
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"package_traces_for_colab.py --self-test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("[PASS] package_traces_for_colab --self-test", proc.stdout)

    def test_03_end_to_end_manifest_to_jane_both_arches(self) -> None:
        """Full pipeline: raw JSONL -> 3-band gzip package + SHA-256 manifest -> train eagle3_b1 & hydra_b4 -> verify JANEv001."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            raw_jsonl = tr.generate_synthetic_traces_jsonl(
                td_path / "pilot_3band.jsonl", n_per_domain=4, n_steps=20
            )
            pkg_dir = td_path / "packaged_gz"
            manifest = pkg.package_traces(
                [raw_jsonl],
                pkg_dir,
                codec="gzip",
                max_shard_mb=0.02,
                require_all_bands=True,
            )
            self.assertTrue(manifest["validation"]["all_required_bands_present"])
            self.assertEqual(manifest["validation"]["pii_violations"], 0)
            self.assertEqual(manifest["validation"]["top_logprobs_valid_pct"], 100.0)
            pkg.verify_manifest(pkg_dir / "manifest.json", deep_check=True)

            # Train eagle3_b1 directly from manifest.json (with DynamicCopyHead)
            cfg_b1 = {
                "target_family": "qwen4",
                "hidden_size": 64,
                "n_taps": 5,
                "tap_layers": [19, 24, 29, 34, 39],
                "tap_mode": "attn_gr",
                "n_layers": 1,
                "head_dim": 16,
                "n_q_heads": 4,
                "n_kv_heads": 2,
                "inter_size": 128,
                "rope_theta": 10000000.0,
                "swa_window": 2048,
                "l4_ward_centroids": 0,
                "ward_window": 256,
                "ward_k": 16,
                "ring_size": 2112,
                "k_draft": 4,
                "draft_vocab_size": 48,
                "rms_norm_eps": 1e-6,
                "copy_rank": 16,
            }
            out_b1 = td_path / "qwen4_b1.jane"
            res_b1 = tr.train_drafter(
                arch="eagle3_b1",
                cfg=cfg_b1,
                trace_inputs=[pkg_dir / "manifest.json"],
                out_jane=out_b1,
                work_dir=td_path / "work_b1",
                steps=16,
                batch_size=8,
                lr=3e-2,
                min_lr=3e-3,
                warmup_steps=3,
                eval_every=8,
                save_every=16,
                device_arg="cpu",
                seed=7,
                allow_numpy_eagle3=True,
            )
            self.assertLess(res_b1["final_loss"], res_b1["initial_loss"] * 0.75)
            self.assertEqual(res_b1["training_mode"], "proxy_anchor")
            self.assertFalse(res_b1["uses_target_hidden_taps"])
            info_b1 = tr.verify_jane_contract(out_b1, expected_arch="eagle3_b1")
            self.assertEqual(info_b1["magic"], "JANEv001")
            self.assertEqual(info_b1["meta"]["use_copy_head"], 1)
            self.assertEqual(info_b1["meta"]["copy_rank"], 16)
            self.assertEqual(info_b1["meta"]["wide_verify_b_range"], [16, 32])
            self.assertEqual(info_b1["meta"]["training_mode"], "proxy_anchor")
            self.assertTrue(set(tr.CANONICAL_DOMAINS).issubset(set(res_b1["validation"]["by_domain"].keys())))
            self.assertTrue(set(tr.CONTEXT_BANDS).issubset(set(res_b1["validation"]["by_context_band"].keys())))

            # Also verify eagle3_b1 with copy_rank=0 omits copy_head cleanly
            cfg_b1_nocopy = dict(cfg_b1)
            cfg_b1_nocopy["copy_rank"] = 0
            out_b1_nc = td_path / "qwen4_b1_nocopy.jane"
            tr.train_drafter(
                arch="eagle3_b1",
                cfg=cfg_b1_nocopy,
                trace_inputs=[pkg_dir / "manifest.json"],
                out_jane=out_b1_nc,
                work_dir=td_path / "work_b1_nc",
                steps=4,
                batch_size=8,
                lr=2e-2,
                warmup_steps=1,
                eval_every=4,
                save_every=4,
                device_arg="cpu",
                seed=8,
                allow_numpy_eagle3=True,
            )
            info_nc = tr.verify_jane_contract(out_b1_nc, expected_arch="eagle3_b1")
            self.assertEqual(info_nc["meta"]["use_copy_head"], 0)
            self.assertEqual(info_nc["n_tensors"], info_b1["n_tensors"] - 4)

            # Train hydra_b4 directly from manifest.json + test checkpoint resume across families
            for fam in ("nano", "flash_next", "muse"):
                cfg_b4 = {
                    "target_family": fam,
                    "hidden_size": 64,
                    "rank": 32,
                    "n_heads": 8,
                    "draft_vocab_size": 64,
                    "rms_norm_eps": 1e-6,
                }
                out_b4 = td_path / f"{fam}_hydra_b4.jane"
                work_b4 = td_path / f"work_{fam}"
                res_p1 = tr.train_drafter(
                    arch="hydra_b4",
                    cfg=cfg_b4,
                    trace_inputs=[pkg_dir / "manifest.json"],
                    out_jane=out_b4,
                    work_dir=work_b4,
                    steps=10,
                    batch_size=8,
                    lr=3e-2,
                    min_lr=3e-3,
                    warmup_steps=2,
                    eval_every=10,
                    save_every=10,
                    device_arg="cpu",
                    seed=19,
                )
                res_p2 = tr.train_drafter(
                    arch="hydra_b4",
                    cfg=cfg_b4,
                    trace_inputs=[pkg_dir / "manifest.json"],
                    out_jane=out_b4,
                    work_dir=work_b4,
                    steps=16,
                    batch_size=8,
                    lr=3e-2,
                    min_lr=3e-3,
                    warmup_steps=2,
                    eval_every=6,
                    save_every=6,
                    resume_ckpt=Path(res_p1["checkpoint_path"]),
                    device_arg="cpu",
                    seed=19,
                )
                self.assertEqual(res_p2["resumed_from_step"], 10)
                self.assertEqual(res_p2["steps_completed"], 16)
                self.assertLess(res_p2["final_loss"], res_p2["initial_loss"] * 0.75)
                info_b4 = tr.verify_jane_contract(out_b4, expected_arch="hydra_b4")
                self.assertEqual(info_b4["meta"]["target_family"], fam)
                self.assertEqual(info_b4["meta"]["n_heads"], 8)
                self.assertEqual(info_b4["n_tensors"], 8 * 4 + 3)

    def test_04_packager_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Unnormalized top_probs
            bad_sum = pkg._make_synthetic_trace("s1", "code", "2k_8k", 0.0, n_steps=4)
            bad_sum["steps"][0]["top_probs"] = [0.2, 0.2, 0.1]
            p_sum = td_path / "bad_sum.jsonl"
            p_sum.write_text(json.dumps(bad_sum) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pkg.package_traces([p_sum], td_path / "out_sum")

            # Private CGNAT IP in text
            bad_ip = pkg._make_synthetic_trace("s2", "agentic", "16k_32k", 0.2, n_steps=4)
            bad_ip["prompt"] = "Connect to " + "100." + "88.12.34"
            p_ip = td_path / "bad_ip.jsonl"
            p_ip.write_text(json.dumps(bad_ip) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                pkg.package_traces([p_ip], td_path / "out_ip")
            self.assertIn("PII/secret", str(ctx.exception))

            # Synthetic HF token (constructed dynamically)
            bad_tok = pkg._make_synthetic_trace("s3", "math", "64k_128k", 0.0, n_steps=4)
            bad_tok["text"] = "token=" + "h" + "f_" + "X" * 26
            p_tok = td_path / "bad_tok.jsonl"
            p_tok.write_text(json.dumps(bad_tok) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx2:
                pkg.package_traces([p_tok], td_path / "out_tok")
            self.assertIn("PII/secret", str(ctx2.exception))

    def test_05_cosine_lr_and_wide_verify_math(self) -> None:
        # Cosine LR warmup -> peak -> min_lr
        self.assertAlmostEqual(tr.cosine_lr(0, 100, 10, 1e-3, 1e-5), 1e-4, places=7)
        self.assertAlmostEqual(tr.cosine_lr(9, 100, 10, 1e-3, 1e-5), 1e-3, places=7)
        self.assertAlmostEqual(tr.cosine_lr(100, 100, 10, 1e-3, 1e-5), 1e-5, places=7)

        # Wide-Verify readiness monotonic across B=8..32
        wv = tr.compute_wide_verify_readiness(
            alpha_per_step=[0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50],
            top2_cover_per_step=[0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68],
            top4_cover_per_step=[0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79],
        )
        b = wv["wide_verify_emit_by_bucket"]
        self.assertLessEqual(b["B=8"], b["B=16"])
        self.assertLessEqual(b["B=16"], b["B=24"])
        self.assertLessEqual(b["B=24"], b["B=32"])
        self.assertIn(wv["recommended_wide_verify_b"], (16, 24, 32))
        self.assertTrue(wv["wide_verify_b16_32_ready"])

    def test_06_colab_notebook_nbformat4_and_hygiene(self) -> None:
        nb_path = TOOLS_DIR / "colab_train_b1_b4.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        raw_text = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw_text)

        # nbformat 4 schema checks
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("nbformat_minor"), int)
        self.assertGreaterEqual(nb["nbformat_minor"], 0)
        meta = nb.get("metadata")
        self.assertIsInstance(meta, dict)
        self.assertEqual(meta.get("accelerator"), "GPU")
        self.assertIn("kernelspec", meta)

        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        all_code_sources: list[str] = []
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), ("markdown", "code", "raw"), f"Cell {idx} bad type")
            self.assertIsInstance(cell.get("metadata"), dict, f"Cell {idx} missing metadata dict")
            src = cell.get("source")
            self.assertIsInstance(src, list, f"Cell {idx} source must be list of lines")
            src_str = "".join(src)
            if cell["cell_type"] == "code":
                self.assertIn("execution_count", cell, f"Code cell {idx} missing execution_count")
                self.assertIsInstance(cell.get("outputs"), list, f"Code cell {idx} missing outputs list")
                # Strip Colab shell/magic lines if any and verify valid Python AST
                clean_lines = [ln for ln in src_str.splitlines() if not ln.lstrip().startswith(("!", "%"))]
                ast.parse("\n".join(clean_lines), filename=f"colab_cell_{idx}.py")
                all_code_sources.append(src_str)

        joined_code = "\n".join(all_code_sources)
        self.assertIn("tools/train_drafter_colab.py", joined_code)
        self.assertIn("tools/package_traces_for_colab.py", joined_code)
        self.assertIn("eagle3_b1", joined_code)
        self.assertIn("hydra_b4", joined_code)
        self.assertIn("--verify-manifest", joined_code)
        self.assertIn("--verify-jane", joined_code)
        self.assertIn("--verify-tap-cache", joined_code)
        self.assertIn("--extract-taps-only", joined_code)
        self.assertIn("--teacher-model", joined_code)
        self.assertIn("--tap-cache", joined_code)
        self.assertIn("--require-real-taps", joined_code)
        self.assertIn("--grad-checkpoint", joined_code)
        self.assertIn("--resume-ckpt", joined_code)

        # Verify every CLI flag passed to train_drafter_colab.py exists in its argparse parser
        parser = tr.build_arg_parser()
        known_flags = set()
        for act in parser._actions:
            known_flags.update(act.option_strings)
        for flag in (
            "--arch", "--target-family", "--traces", "--out-jane", "--work-dir",
            "--device", "--amp", "--quant", "--steps", "--batch-size", "--grad-accum",
            "--lr", "--min-lr", "--warmup-steps", "--eval-every", "--save-every",
            "--grad-checkpoint", "--resume-ckpt", "--verify-jane", "--tokenizer",
            "--teacher-model", "--teacher-dtype", "--teacher-quant", "--teacher-revision",
            "--trust-remote-code", "--teacher-max-seq-len",
            "--tap-layers", "--tap-mode", "--tap-cache", "--tap-shard-mb",
            "--extract-taps-only", "--verify-tap-cache", "--require-real-taps",
        ):
            self.assertIn(flag, known_flags, f"Notebook flag {flag} missing from train_drafter_colab.py")

        # Zero hardcoded secrets / private paths / PII in notebook
        pii_hits = pkg.scan_text_for_pii(raw_text)
        self.assertEqual(pii_hits, [], f"Notebook contains forbidden PII/secret/path: {pii_hits}")

    def test_07_trainer_pytorch_source_ast_integrity(self) -> None:
        src = (TOOLS_DIR / "train_drafter_colab.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="train_drafter_colab.py")
        class_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for expected_cls in (
            "Eagle3B1Drafter",
            "HydraEagleArchCDrafter",
            "NumpyDrafterModel",
            "VocabTable",
            "FrozenTeacherTapExtractor",
            "PhyloticHttpTapExtractor",
        ):
            self.assertIn(expected_cls, class_names)
        for expected_fn in (
            "compute_sparse_first_rejection_loss_torch",
            "export_eagle3_b1_jane",
            "export_hydra_b4_jane",
            "verify_jane_contract",
            "detect_gpu_profile",
            "load_hf_tokenizer_vocab",
            "_save_torch_checkpoint_safe",
            "_load_torch_checkpoint_meta",
            "_resolve_teacher_layers_and_norm",
            "_collapse_multistream_tap",
            "extract_and_save_tap_cache",
            "verify_tap_cache_manifest",
            "load_tap_cache",
            "attach_tap_cache_to_windows",
            "f32_to_bf16_u16",
            "bf16_u16_to_f32",
            "_rms_norm_backward_np",
        ):
            self.assertIn(expected_fn, func_names)
        # Zero unsafe pickle deserialization anywhere in trainer source
        self.assertNotIn("weights_only=False", src)
        self.assertNotIn("allow_pickle=True", src)
        self.assertIn("weights_only=True", src)
        self.assertIn("allow_pickle=False", src)

    def test_08_cwe22_path_traversal_rejection(self) -> None:
        """Verify BOTH packager verify_manifest and trainer resolve_trace_files reject CWE-22 path traversal."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside_secret.jsonl.gz"
            outside.write_bytes(pkg.compress_bytes(b"{}\n", codec="gzip"))
            pkg_dir = root / "pkg"
            pkg_dir.mkdir()

            bad_filenames = [
                "../outside_secret.jsonl.gz",
                "..\\outside_secret.jsonl.gz",
                "/etc/passwd",
                "C:\\Windows\\System32\\cmd.exe",
                str(outside.resolve()),
                "sub/../../outside_secret.jsonl.gz",
            ]
            for bad_fn in bad_filenames:
                manifest_p = pkg_dir / "manifest.json"
                manifest_p.write_text(
                    json.dumps({
                        "schema_version": 1,
                        "totals": {"shards": 1, "records": 1, "completion_tokens": 1},
                        "shards": [{
                            "filename": bad_fn,
                            "compressed_bytes": 10,
                            "sha256": "0" * 64,
                            "records": 1,
                            "completion_tokens": 1,
                        }],
                    }),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError, msg=f"verify_manifest allowed {bad_fn!r}"):
                    pkg.verify_manifest(manifest_p)
                with self.assertRaises(ValueError, msg=f"resolve_trace_files allowed {bad_fn!r}"):
                    tr.resolve_trace_files([manifest_p])

    def test_09_recursive_step_token_pii_and_malformed_usage(self) -> None:
        """Verify recursive PII blocking in steps[*].token, top_tokens, nested dicts, /root/, =:,` boundaries, and safe usage parsing."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1) PII inside steps[*].token with `=` boundary
            sample_home_unix = "/" + "home/" + "alice/key"
            rec_step_tok = pkg._make_synthetic_trace("r1", "code", "2k_8k", 0.0, n_steps=4)
            rec_step_tok["steps"][1]["token"] = "HOME=" + sample_home_unix
            _, errs1 = pkg.validate_trace_record(rec_step_tok, "r1:1")
            self.assertTrue(any("private-unix-home-path" in e and "steps[1].token" in e for e in errs1), errs1)

            # 2) PII inside steps[*].top_tokens with backtick + root path
            sample_root_unix = "/" + "root/.ssh"
            rec_top_tok = pkg._make_synthetic_trace("r2", "code", "2k_8k", 0.0, n_steps=4)
            rec_top_tok["steps"][2]["top_tokens"][1] = "`" + sample_root_unix + "`"
            _, errs2 = pkg.validate_trace_record(rec_top_tok, "r2:1")
            self.assertTrue(any("private-unix-home-path" in e and "steps[2].top_tokens[1]" in e for e in errs2), errs2)

            # 3) PII inside deeply nested metadata dict/list with `:` and `,` boundaries
            sample_macos_user = "/" + "Users/" + "bob/secrets"
            rec_nested = pkg._make_synthetic_trace("r3", "agentic", "16k_32k", 0.2, n_steps=4)
            rec_nested["meta"] = {"env": ["ok", {"cfg": "path:" + sample_macos_user + ",next"}]}
            _, errs3 = pkg.validate_trace_record(rec_nested, "r3:1")
            self.assertTrue(any("private-unix-home-path" in e and "meta.env[1].cfg" in e for e in errs3), errs3)

            # 4) Malformed `usage` fields append validation errors instead of raising ValueError/TypeError
            for bad_usage in (
                {"prompt_tokens": "not_an_int"},
                {"prompt_tokens": ["bad"]},
                {"prompt_tokens": True},
                {"prompt_tokens": -5},
                "usage_not_a_dict",
            ):
                rec_u = pkg._make_synthetic_trace("u1", "math", "2k_8k", 0.0, n_steps=4)
                rec_u["usage"] = bad_usage
                _, errs_u = pkg.validate_trace_record(rec_u, "u1:1")
                self.assertTrue(any("malformed 'usage" in e for e in errs_u), f"usage={bad_usage!r} -> {errs_u}")

            # 5) Hard decompressed byte cap enforced on BOTH packager and trainer readers
            gz_p = td_path / "capped.jsonl.gz"
            gz_p.write_bytes(pkg.compress_bytes(b'{"a": "' + b"x" * 2048 + b'"}\n', codec="gzip"))
            with self.assertRaises(ValueError):
                with pkg.open_text_read(gz_p, max_decompressed_bytes=512) as fh:
                    fh.read()
            with self.assertRaises(ValueError):
                with tr.open_trace_text(gz_p, max_decompressed_bytes=512) as fh:
                    fh.read()

    def test_10_presets_tokenizer_binding_numpy_guard_and_weights_only_resume(self) -> None:
        """Verify corrected flash_next/nano presets, --tokenizer binding, eagle3_b1 numpy guard, and weights_only=True resume."""
        # 1) Exact verified on-disk .jane presets for all 4 flagship families
        self.assertEqual(tr.EAGLE3_B1_PRESETS["qwen4"]["hidden_size"], 2048)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["qwen4"]["tap_layers"], [19, 24, 29, 34, 39])
        self.assertEqual(tr.EAGLE3_B1_PRESETS["qwen4"]["tap_mode"], "attn_gr")
        self.assertEqual(tr.EAGLE3_B1_PRESETS["muse"]["hidden_size"], 6656)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["muse"]["tap_layers"], [1, 13, 25, 37, 49])
        self.assertEqual(tr.EAGLE3_B1_PRESETS["muse"]["tap_mode"], "layer_out")
        self.assertEqual(tr.EAGLE3_B1_PRESETS["muse"]["rms_norm_eps"], 1e-5)
        self.assertEqual(tr.HYDRA_B4_PRESETS["muse"]["hidden_size"], 6656)
        self.assertEqual(tr.HYDRA_B4_PRESETS["muse"]["tap_layers"], [1, 13, 25, 37, 49])
        self.assertEqual(tr.EAGLE3_B1_PRESETS["flash_next"]["hidden_size"], 2560)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["flash_next"]["tap_layers"], [5, 15, 25, 35, 45])
        self.assertEqual(tr.EAGLE3_B1_PRESETS["flash_next"]["tap_mode"], "hc_mean")
        self.assertEqual(tr.HYDRA_B4_PRESETS["flash_next"]["hidden_size"], 2560)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["nano"]["hidden_size"], 3072)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["nano"]["tap_layers"], [0, 10, 19, 29, 39])
        self.assertEqual(tr.EAGLE3_B1_PRESETS["nano"]["tap_mode"], "block_readout")
        self.assertEqual(tr.HYDRA_B4_PRESETS["nano"]["hidden_size"], 3072)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            trace_file = tr.generate_synthetic_traces_jsonl(td_path / "t.jsonl", n_per_domain=2, n_steps=16)

            # 2) Non-self-test eagle3_b1 on simplified NumPy backend MUST be rejected
            with self.assertRaises(RuntimeError) as ctx_np:
                tr.train_drafter(
                    arch="eagle3_b1",
                    cfg={**tr.EAGLE3_B1_PRESETS["qwen4"], "hidden_size": 64, "n_q_heads": 4, "n_kv_heads": 2,
                         "head_dim": 16, "inter_size": 128, "k_draft": 4, "draft_vocab_size": 32, "copy_rank": 8},
                    trace_inputs=[trace_file],
                    out_jane=td_path / "blocked.jane",
                    work_dir=td_path / "work_blocked",
                    steps=2,
                    backend="numpy",
                    device_arg="cpu",
                )
            self.assertIn("simplified Pure-NumPy fallback", str(ctx_np.exception))

            # 3) `--tokenizer tokenizer.json` binds true HF target token IDs into `draft_vocab_ids`
            tok_json = td_path / "tokenizer.json"
            hf_vocab = {
                "def": 10001,
                "\u0120return": 10002,  # BPE space marker -> " return"
                "\u0120x": 10003,       # BPE space marker -> " x"
                "\u010a": 10004,        # BPE newline marker -> "\n"
                "Let": 10005,
                "Sure": 10006,
            }
            for i in range(64):
                hf_vocab[f"extra_tok_{i}"] = 20000 + i
            tok_json.write_text(json.dumps({"model": {"vocab": hf_vocab}, "added_tokens": []}), encoding="utf-8")

            out_b4 = td_path / "tok_bound_hydra.jane"
            res_tok = tr.train_drafter(
                arch="hydra_b4",
                cfg={"target_family": "nano", "hidden_size": 64, "rank": 16, "n_heads": 4, "draft_vocab_size": 32, "rms_norm_eps": 1e-6},
                trace_inputs=[trace_file],
                out_jane=out_b4,
                work_dir=td_path / "work_tok",
                steps=4,
                batch_size=4,
                eval_every=4,
                save_every=4,
                tokenizer_path=tok_json,
                device_arg="cpu",
                seed=42,
            )
            self.assertTrue(res_tok["tokenizer_bound"])
            meta_tok, entries_tok = tr.parse_jane_container(out_b4)
            self.assertTrue(meta_tok["tokenizer_bound"])
            raw_jane = out_b4.read_bytes()
            ve = entries_tok["hydra.draft_vocab_ids"]
            vids = list(tr.np.frombuffer(raw_jane[ve["offset"]:ve["offset"] + ve["nbytes"]], dtype=tr.np.int32))
            self.assertEqual(len(vids), 32)
            # Every exported draft_vocab_id must be a real, UNIQUE, STRICTLY SORTED HF token ID
            # (strictly ascending order is required by `std::binary_search` in `drafter_v3_ar.hpp`!)
            all_hf_ids = set(hf_vocab.values())
            self.assertTrue(all(int(v) in all_hf_ids for v in vids), f"Non-HF IDs found: {vids[:10]}")
            self.assertEqual(len(set(vids)), len(vids), "draft_vocab_ids must contain zero duplicates")
            self.assertEqual(vids, sorted(vids), "draft_vocab_ids must be strictly sorted ascending for C++ std::binary_search")
            self.assertIn(10001, vids)  # "def"
            self.assertIn(10003, vids)  # " x" via BPE Ġ decoding

            # 4) Verify PyTorch safe sidecar `.meta.json` + `torch.load(..., weights_only=True)` contract
            ckpt_pt = td_path / "ckpt_test.pt"
            records = tr.load_trace_records([trace_file])
            vocab = tr.VocabTable.from_traces(records, draft_vocab_size=32, tokenizer_path=tok_json)
            saved_calls: list[dict[str, object]] = []
            load_calls: list[dict[str, object]] = []

            class _FakeTorch:
                @staticmethod
                def save(obj: object, path: object) -> None:
                    saved_calls.append({"obj": obj, "path": Path(str(path))})
                    Path(str(path)).write_bytes(b"FAKE_TENSOR_PT")

                @staticmethod
                def load(path: object, map_location: object = None, weights_only: object = None) -> dict[str, object]:
                    load_calls.append({"path": Path(str(path)), "map_location": map_location, "weights_only": weights_only})
                    if weights_only is not True:
                        raise AssertionError("torch.load MUST be called with weights_only=True")
                    return {"model": {"w": [1.0]}, "optimizer": {"state": {}}}

            orig_torch = tr.torch
            try:
                if orig_torch is None:
                    tr.torch = _FakeTorch  # type: ignore[assignment]
                meta_p = tr._save_torch_checkpoint_safe(
                    ckpt_pt,
                    arch="hydra_b4",
                    cfg={"hidden_size": 64},
                    step_num=12,
                    best_emit=2.5,
                    loss_history=[3.1, 2.2],
                    vocab=vocab,
                    training_mode="proxy_anchor",
                    model_state={"w": tr.torch.tensor([1.0]) if orig_torch is not None else [1.0]},
                    optimizer_state={},
                )
                self.assertEqual(meta_p, td_path / "ckpt_test.meta.json")
                self.assertTrue(meta_p.is_file() and ckpt_pt.is_file())
                loaded_meta = tr._load_torch_checkpoint_meta(ckpt_pt)
                self.assertEqual(loaded_meta["step"], 12)
                self.assertAlmostEqual(loaded_meta["best_emit"], 2.5)
                self.assertEqual(tr.VocabTable.from_dict(loaded_meta["vocab"]).draft_vocab_ids.tolist(), vocab.draft_vocab_ids.tolist())
                loaded_tensors = tr.torch.load(ckpt_pt, map_location="cpu", weights_only=True)
                self.assertIn("model", loaded_tensors)
                if orig_torch is None:
                    self.assertEqual(len(load_calls), 1)
                    self.assertIs(load_calls[0]["weights_only"], True)
                    # Confirm saved `.pt` payload contains ONLY model/optimizer (zero vocab/metadata)
                    self.assertEqual(set(saved_calls[0]["obj"].keys()), {"model", "optimizer"})  # type: ignore[union-attr]
            finally:
                tr.torch = orig_torch

    def test_11_stage1_stage2_5xh_tap_extraction_and_training(self) -> None:
        """End-to-end pure-CPU test of Stage-1 `[5 x H]` tap extraction + multi-shard BF16 cache + Stage-2
        training with frozen teacher embeddings for BOTH `eagle3_b1` and `hydra_b4`."""

        class _MockFrozenTeacher:
            def __init__(self, trace_path: Path, hidden_size: int, n_taps: int, vocab_size: int = 256, seed: int = 777) -> None:
                self.hidden_size = hidden_size
                self.n_taps = n_taps
                self.teacher_model_id = "mock/phylotic-teacher-5xh"
                rng = tr.np.random.default_rng(seed)
                self.embed_table = rng.normal(0.0, 0.25, size=(vocab_size, hidden_size)).astype(tr.np.float32)
                self.tap_projs = [
                    rng.normal(0.0, 0.15, size=(hidden_size, hidden_size)).astype(tr.np.float32)
                    for _ in range(n_taps)
                ]
                # Populate mock HF tokenizer vocab with real trace tokens (leaving rare ident_* as OOV beyond draft_vocab_size)
                hf_exact: dict[str, int] = {}
                next_tid = 10
                for rec in tr.load_trace_records([trace_path]):
                    for st in rec["steps"]:
                        tok = st["token"]
                        if tok not in hf_exact and next_tid < vocab_size - 16:
                            hf_exact[tok] = next_tid
                            next_tid += 1
                        for tt in st.get("top_tokens") or []:
                            if tt not in hf_exact and next_tid < vocab_size - 16:
                                hf_exact[tt] = next_tid
                                next_tid += 1
                while next_tid < vocab_size:
                    hf_exact[f"extra_hf_{next_tid}"] = next_tid
                    next_tid += 1
                self.hf_vocab_maps = (hf_exact, {})
                self.extract_calls = 0
                self.seen_anchor_positions: list[tuple[int, list[int]]] = []

            def extract_sequence(self, token_ids: list[int], anchor_positions: list[int]):
                self.extract_calls += 1
                self.seen_anchor_positions.append((len(token_ids), list(anchor_positions)))
                ids = tr.np.asarray(token_ids, dtype=tr.np.int64) % self.embed_table.shape[0]
                seq_emb = self.embed_table[ids]  # [T, H]
                # Build deterministic causal hidden states across 5 simulated layers
                taps_out = tr.np.zeros((len(anchor_positions), self.n_taps, self.hidden_size), dtype=tr.np.float32)
                hid_out = tr.np.zeros((len(anchor_positions), self.hidden_size), dtype=tr.np.float32)
                for idx_a, pos in enumerate(anchor_positions):
                    h_cur = seq_emb[max(0, pos - 3): pos + 1].mean(axis=0)
                    for ti in range(self.n_taps):
                        h_cur = tr.np.tanh(h_cur @ self.tap_projs[ti]) + 0.5 * seq_emb[pos]
                        taps_out[idx_a, ti] = h_cur
                    hid_out[idx_a] = h_cur
                return tr.f32_to_bf16_u16(taps_out), tr.f32_to_bf16_u16(hid_out)

            def get_embed_rows(self, local_to_target_id, seed: int = 0):
                del seed
                v_act = len(local_to_target_id)
                out = tr.np.zeros((v_act, self.hidden_size), dtype=tr.np.float32)
                bound = 0
                for lid, tid in enumerate(local_to_target_id):
                    if 0 <= int(tid) < self.embed_table.shape[0]:
                        out[lid] = self.embed_table[int(tid)]
                        bound += 1
                return tr.f32_to_bf16_u16(out), bound

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            trace_file = tr.generate_synthetic_traces_jsonl(td_path / "t5xh.jsonl", n_per_domain=3, n_steps=28)
            teacher = _MockFrozenTeacher(trace_file, hidden_size=64, n_taps=5, vocab_size=256)
            tap_dir = td_path / "tap_cache_qwen4"

            cfg_b1 = {
                "target_family": "qwen4",
                "hidden_size": 64,
                "n_taps": 5,
                "tap_layers": [19, 24, 29, 34, 39],
                "tap_mode": "attn_gr",
                "n_layers": 1,
                "head_dim": 16,
                "n_q_heads": 4,
                "n_kv_heads": 2,
                "inter_size": 128,
                "rope_theta": 10000000.0,
                "swa_window": 2048,
                "l4_ward_centroids": 0,
                "ward_window": 256,
                "ward_k": 16,
                "ring_size": 2112,
                "k_draft": 4,
                "draft_vocab_size": 48,
                "rms_norm_eps": 1e-6,
                "copy_rank": 16,
            }

            # 1) Stage 1: Extract `[5 x H]` taps with small shard cap & short teacher_max_seq_len to test chunking + multi-sharding
            s1 = tr.train_drafter(
                arch="eagle3_b1",
                cfg=cfg_b1,
                trace_inputs=[trace_file],
                out_jane=td_path / "unused.jane",
                work_dir=td_path / "work_s1",
                tap_cache=tap_dir,
                tap_shard_mb=0.015,
                teacher_max_seq_len=16,
                extract_taps_only=True,
                teacher_extractor_override=teacher,
                device_arg="cpu",
                seed=55,
            )
            self.assertEqual(s1["stage"], "extract_taps_only")
            self.assertFalse(s1["reused_existing_cache"])
            self.assertEqual(s1["manifest"]["anchor_offset"], -2, "Causal anchor offset must be -2 (zero label leakage)")
            self.assertGreater(len(s1["manifest"]["shards"]), 1, "Expected multi-shard tap cache split")
            self.assertGreater(teacher.extract_calls, 10, "Expected chunked sequence extraction")
            # Re-running Stage 1 on the same cache must reuse it cleanly without calling the teacher again
            prev_calls = teacher.extract_calls
            s1_reuse = tr.train_drafter(
                arch="eagle3_b1",
                cfg=cfg_b1,
                trace_inputs=[trace_file],
                out_jane=td_path / "unused.jane",
                work_dir=td_path / "work_s1",
                tap_cache=tap_dir,
                extract_taps_only=True,
                teacher_extractor_override=teacher,
                device_arg="cpu",
                seed=55,
            )
            self.assertTrue(s1_reuse["reused_existing_cache"])
            self.assertEqual(teacher.extract_calls, prev_calls)

            # Verify via CLI `--verify-tap-cache`
            v_proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "train_drafter_colab.py"), "--verify-tap-cache", s1["tap_cache_manifest"]],
                env=_cpu_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(v_proc.returncode, 0, f"CLI --verify-tap-cache failed:\n{v_proc.stdout}\n{v_proc.stderr}")
            self.assertIn("[PASS] Verified tap cache", v_proc.stdout)

            # 2) Stage 2A: Train `eagle3_b1` from verified tap cache with `--require-real-taps`
            out_b1 = td_path / "qwen4_real_taps.jane"
            res_b1 = tr.train_drafter(
                arch="eagle3_b1",
                cfg=cfg_b1,
                trace_inputs=[trace_file],
                out_jane=out_b1,
                work_dir=td_path / "work_b1_taps",
                tap_cache=tap_dir,
                require_real_taps=True,
                steps=16,
                batch_size=8,
                lr=3e-2,
                min_lr=3e-3,
                warmup_steps=3,
                eval_every=8,
                save_every=16,
                device_arg="cpu",
                seed=55,
                allow_numpy_eagle3=True,
            )
            self.assertEqual(res_b1["training_mode"], "target_hidden_taps")
            self.assertTrue(res_b1["uses_target_hidden_taps"])
            self.assertTrue(res_b1["frozen_teacher_embeddings"])
            self.assertEqual(res_b1["teacher_model_id"], "mock/phylotic-teacher-5xh")
            self.assertLess(res_b1["final_loss"], res_b1["initial_loss"] * 0.75)

            info_b1 = tr.verify_jane_contract(out_b1, expected_arch="eagle3_b1")
            self.assertEqual(info_b1["meta"]["training_mode"], "target_hidden_taps")
            self.assertTrue(info_b1["meta"]["uses_target_hidden_taps"])
            self.assertTrue(info_b1["meta"]["frozen_teacher_embeddings"])
            self.assertEqual(info_b1["meta"]["teacher_model_id"], "mock/phylotic-teacher-5xh")

            # Verify `drafter.tap_fuse.weight` actively moved away from init & `embed_tokens` stayed bit-exact frozen!
            if res_b1["backend"].startswith("torch:"):
                ck_pt = tr.torch.load(Path(res_b1["checkpoint_path"]), map_location="cpu", weights_only=True)
                with tr.np.load(tap_dir / "embed_tokens_bf16.npz", allow_pickle=False) as emb_npz:
                    exp_emb = tr.bf16_u16_to_f32(emb_npz["embed_tokens_bf16"])
                got_emb = ck_pt["model"]["embed_tokens.weight"].detach().float().cpu().numpy()[: exp_emb.shape[0]]
                self.assertTrue(tr.np.allclose(got_emb, exp_emb, atol=0.0, rtol=0.0), "Frozen teacher embed_tokens must stay bit-exact")
                self.assertGreater(float(ck_pt["model"]["tap_fuse.weight"].abs().max()), 1e-4)
            else:
                init_probe = tr.NumpyDrafterModel("eagle3_b1", cfg_b1, tr.VocabTable.from_dict(s1["manifest"]["vocab"]).total_vocab_size, seed=55)
                ckpt_npz = tr.np.load(Path(res_b1["checkpoint_path"]).with_suffix(".npz"), allow_pickle=False)
                self.assertNotIn("p::embed_tokens", ckpt_npz, "Frozen teacher embed_tokens must be excluded from trainable params")
                tap_fuse_diff = float(tr.np.max(tr.np.abs(ckpt_npz["p::drafter.tap_fuse.weight"] - init_probe.weights["drafter.tap_fuse.weight"])))
                self.assertGreater(tap_fuse_diff, 1e-4, "drafter.tap_fuse.weight must receive real [5 x H] tap gradients")
                ckpt_npz.close()

            # 3) Stage 2B: Train `hydra_b4` (k=4 matching k_draft=4 in tap_dir) from real pre-final_norm `h_last` taps + frozen embeddings
            cfg_b4 = {
                "target_family": "qwen4",
                "hidden_size": 64,
                "rank": 32,
                "n_heads": 4,
                "n_taps": 5,
                "tap_layers": [19, 24, 29, 34, 39],
                "tap_mode": "attn_gr",
                "draft_vocab_size": 48,
                "rms_norm_eps": 1e-6,
            }
            out_b4 = td_path / "qwen4_hydra_real_taps.jane"
            res_b4 = tr.train_drafter(
                arch="hydra_b4",
                cfg=cfg_b4,
                trace_inputs=[trace_file],
                out_jane=out_b4,
                work_dir=td_path / "work_b4_taps",
                tap_cache=tap_dir,
                require_real_taps=True,
                steps=16,
                batch_size=8,
                lr=3e-2,
                min_lr=3e-3,
                warmup_steps=3,
                eval_every=8,
                save_every=16,
                device_arg="cpu",
                seed=66,
            )
            self.assertEqual(res_b4["training_mode"], "target_hidden_taps")
            self.assertTrue(res_b4["uses_target_hidden_taps"])
            self.assertTrue(res_b4["frozen_teacher_embeddings"])
            self.assertLess(res_b4["final_loss"], res_b4["initial_loss"] * 0.75)
            info_b4 = tr.verify_jane_contract(out_b4, expected_arch="hydra_b4")
            self.assertEqual(info_b4["meta"]["training_mode"], "target_hidden_taps")
            self.assertTrue(info_b4["meta"]["frozen_teacher_embeddings"])

            # 4) Verify resuming a real-tap checkpoint into proxy_anchor mode fails closed!
            with self.assertRaises(ValueError) as ctx_res:
                tr.train_drafter(
                    arch="hydra_b4",
                    cfg=cfg_b4,
                    trace_inputs=[trace_file],
                    out_jane=td_path / "bad_resume.jane",
                    work_dir=td_path / "work_b4_taps",
                    resume_ckpt=Path(res_b4["checkpoint_path"]),
                    steps=20,
                    device_arg="cpu",
                )
            self.assertIn("incompatible run", str(ctx_res.exception))

    def test_12_tap_cache_fail_closed_security_and_alignment_guards(self) -> None:
        """Verify --require-real-taps, CWE-22 path confinement, SHA-256 tamper rejection, shape mismatch, and alignment checks."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            trace_file = tr.generate_synthetic_traces_jsonl(td_path / "t_guard.jsonl", n_per_domain=2, n_steps=16)

            # 1) --require-real-taps without teacher or tap_cache fails closed
            with self.assertRaises(RuntimeError) as ctx_req:
                tr.train_drafter(
                    arch="hydra_b4",
                    cfg={"target_family": "nano", "hidden_size": 64, "rank": 16, "n_heads": 4, "draft_vocab_size": 32, "rms_norm_eps": 1e-6},
                    trace_inputs=[trace_file],
                    out_jane=td_path / "fail.jane",
                    work_dir=td_path / "work_fail",
                    steps=2,
                    require_real_taps=True,
                    device_arg="cpu",
                )
            self.assertIn("--require-real-taps", str(ctx_req.exception))

            # 2) Build a valid mini tap cache, then test tamper + CWE-22 + shape/alignment failures
            cache_dir = td_path / "cache"
            cache_dir.mkdir()
            emb_p = cache_dir / "embed_tokens_bf16.npz"
            tr.np.savez(emb_p, embed_tokens_bf16=tr.np.zeros((32, 64), dtype=tr.np.uint16))
            sh_p = cache_dir / "tap_shard_0000.npz"
            tr.np.savez(
                sh_p,
                anchor_taps_bf16=tr.np.zeros((2, 5, 64), dtype=tr.np.uint16),
                anchor_hidden_bf16=tr.np.zeros((2, 64), dtype=tr.np.uint16),
                window_keys=tr.np.array([[0, 1], [0, 5]], dtype=tr.np.int64),
            )
            base_manifest = {
                "schema_version": 1,
                "teacher_model_id": "mock/teacher",
                "target_family": "nano",
                "hidden_size": 64,
                "n_taps": 5,
                "tap_layers": [0, 10, 19, 29, 39],
                "tap_mode": "block_readout",
                "total_windows": 2,
                "embed_tokens_file": "embed_tokens_bf16.npz",
                "embed_tokens_sha256": tr.sha256_file(emb_p),
                "embed_tokens_shape": [32, 64],
                "shards": [{
                    "filename": "tap_shard_0000.npz",
                    "sha256": tr.sha256_file(sh_p),
                    "n_windows": 2,
                    "nbytes": sh_p.stat().st_size,
                }],
            }
            mp = cache_dir / "tap_cache_manifest.json"
            mp.write_text(json.dumps(base_manifest), encoding="utf-8")
            tr.verify_tap_cache_manifest(mp, deep_verify=True)

            # CWE-22 traversal on embed_tokens_file and shard filename
            bad_emb_m = dict(base_manifest, embed_tokens_file="../escape.npz")
            mp.write_text(json.dumps(bad_emb_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_tap_cache_manifest(mp)

            bad_sh_m = dict(base_manifest, shards=[dict(base_manifest["shards"][0], filename="../escape.npz")])
            mp.write_text(json.dumps(bad_sh_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_tap_cache_manifest(mp)

            # SHA-256 tamper detection
            tamper_m = dict(base_manifest, shards=[dict(base_manifest["shards"][0], sha256="0" * 64)])
            mp.write_text(json.dumps(tamper_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_tap_cache_manifest(mp)

            # Restore valid manifest -> test hidden_size, tap_layers, tap_mode, k_steps, trace_fingerprint, and duplicate key mismatches
            mp.write_text(json.dumps(base_manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.load_tap_cache(mp, expected_hidden_size=128, expected_n_taps=5)
            with self.assertRaises(ValueError):
                tr.load_tap_cache(mp, expected_hidden_size=64, expected_n_taps=5, expected_tap_layers=[1, 2, 3, 4, 5])
            with self.assertRaises(ValueError):
                tr.load_tap_cache(mp, expected_hidden_size=64, expected_n_taps=5, expected_tap_mode="attn_gr")
            with self.assertRaises(ValueError):
                tr.load_tap_cache(mp, expected_hidden_size=64, expected_n_taps=5, expected_target_family="qwen4")

            # Verify --trust-remote-code defaults to False in argparse
            parsed_defaults = tr.build_arg_parser().parse_args([])
            self.assertFalse(parsed_defaults.trust_remote_code)

            # Verify duplicate window keys in a tap shard fail closed!
            dup_sh = cache_dir / "tap_shard_0000.npz"
            tr.np.savez(
                dup_sh,
                anchor_taps_bf16=tr.np.zeros((2, 5, 64), dtype=tr.np.uint16),
                anchor_hidden_bf16=tr.np.zeros((2, 64), dtype=tr.np.uint16),
                window_keys=tr.np.array([[0, 2], [0, 2]], dtype=tr.np.int64),
            )
            dup_m = dict(base_manifest, shards=[dict(base_manifest["shards"][0], sha256=tr.sha256_file(dup_sh), nbytes=dup_sh.stat().st_size)])
            mp.write_text(json.dumps(dup_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_tap_cache_manifest(mp, deep_verify=True)

            # Restore unique keys -> test window alignment mismatch
            tr.np.savez(
                dup_sh,
                anchor_taps_bf16=tr.np.zeros((2, 5, 64), dtype=tr.np.uint16),
                anchor_hidden_bf16=tr.np.zeros((2, 64), dtype=tr.np.uint16),
                window_keys=tr.np.array([[0, 2], [0, 6]], dtype=tr.np.int64),
            )
            clean_m = dict(base_manifest, shards=[dict(base_manifest["shards"][0], sha256=tr.sha256_file(dup_sh), nbytes=dup_sh.stat().st_size)])
            mp.write_text(json.dumps(clean_m), encoding="utf-8")
            _, _, tap_map = tr.load_tap_cache(mp, expected_hidden_size=64, expected_n_taps=5)
            fake_win = tr.TraceWindow(
                ctx_ids=[0], step_in_ids=[0], target_tok_ids=[0],
                target_top_ids=[[0]], target_top_probs=[[1.0]], oov_ids=[],
                domain="code", context_band="2k_8k", temperature=0.0,
                record_idx=99, start_pos=99,
            )
            with self.assertRaises(ValueError):
                tr.attach_tap_cache_to_windows([fake_win], tap_map)

    def test_13_phylotic_http_tap_extractor_loopback(self) -> None:
        """Pure-CPU loopback HTTP test verifying `PhyloticHttpTapExtractor` (`EMB1` / `TAP1` / `/v1/tokenize`)
        feeds Stage-1 extraction and Stage-2 training end-to-end with zero HF transformers dependency."""
        import http.server
        import struct
        import threading

        H = 64
        N_TAPS = 5
        rng = tr.np.random.default_rng(909)
        fake_embed = tr.f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(256, H)).astype(tr.np.float32))
        embed_f32 = tr.bf16_u16_to_f32(fake_embed)

        class _MockPhyloticHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "model": "mock-qwen4-jane"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/v1/tokenize":
                    # Deterministic mini-tokenizer returning 3 prefix IDs
                    body = json.dumps({"tokens": [1, 2, 3], "count": 3}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/internal/embed-rows":
                    tids = [int(x) for x in req["token_ids"]]
                    rows = fake_embed[[t % 256 for t in tids]]
                    hdr = struct.pack("<4I", 0x31424D45, len(tids), H, 0)
                    body = hdr + rows.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/internal/extract-taps":
                    tids = [int(x) for x in req["token_ids"]]
                    apos = [int(x) for x in req["anchor_positions"]]
                    seq = embed_f32[[t % 256 for t in tids]]
                    taps = tr.np.zeros((len(apos), N_TAPS, H), dtype=tr.np.float32)
                    hid = tr.np.zeros((len(apos), H), dtype=tr.np.float32)
                    for i, p in enumerate(apos):
                        base = seq[max(0, p - 2): p + 1].mean(axis=0)
                        for tp in range(N_TAPS):
                            taps[i, tp] = base * (1.0 + 0.1 * tp)
                        hid[i] = taps[i, -1]
                    hdr = struct.pack("<4I", 0x31504154, len(apos), N_TAPS, H)
                    body = hdr + tr.f32_to_bf16_u16(taps).tobytes() + tr.f32_to_bf16_u16(hid).tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockPhyloticHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                trace_file = tr.generate_synthetic_traces_jsonl(td_path / "loop.jsonl", n_per_domain=2, n_steps=20)
                # Build matching HF tokenizer.json for the synthetic trace tokens
                hf_vocab: dict[str, int] = {}
                nxt = 10
                for rec in tr.load_trace_records([trace_file]):
                    for st in rec["steps"]:
                        for tok in [st["token"], *(st.get("top_tokens") or [])]:
                            if tok not in hf_vocab and nxt < 200:
                                hf_vocab[tok] = nxt
                                nxt += 1
                for i in range(nxt, 250):
                    hf_vocab[f"pad_{i}"] = i
                tok_json = td_path / "tokenizer.json"
                tok_json.write_text(json.dumps({"model": {"vocab": hf_vocab}, "added_tokens": []}), encoding="utf-8")

                cfg_b4 = {
                    "target_family": "nano",
                    "hidden_size": H,
                    "rank": 16,
                    "n_heads": 4,
                    "n_taps": N_TAPS,
                    "tap_layers": [0, 10, 19, 29, 39],
                    "tap_mode": "block_readout",
                    "draft_vocab_size": 48,
                    "rms_norm_eps": 1e-6,
                }
                tap_dir = td_path / "phylotic_taps"
                s1 = tr.train_drafter(
                    arch="hydra_b4",
                    cfg=cfg_b4,
                    trace_inputs=[trace_file],
                    out_jane=td_path / "unused.jane",
                    work_dir=td_path / "work_s1",
                    tokenizer_path=tok_json,
                    phylotic_url=f"http://127.0.0.1:{port}",
                    tap_cache=tap_dir,
                    extract_taps_only=True,
                    device_arg="cpu",
                )
                self.assertEqual(s1["manifest"]["teacher_model_id"], "phylotic:mock-qwen4-jane")
                self.assertEqual(s1["manifest"]["anchor_offset"], -2)

                out_jane = td_path / "nano_phylotic_taps.jane"
                res = tr.train_drafter(
                    arch="hydra_b4",
                    cfg=cfg_b4,
                    trace_inputs=[trace_file],
                    out_jane=out_jane,
                    work_dir=td_path / "work_s2",
                    tap_cache=tap_dir,
                    require_real_taps=True,
                    steps=12,
                    batch_size=8,
                    lr=3e-2,
                    min_lr=3e-3,
                    warmup_steps=2,
                    eval_every=6,
                    save_every=12,
                    device_arg="cpu",
                )
                self.assertEqual(res["training_mode"], "target_hidden_taps")
                self.assertTrue(res["frozen_teacher_embeddings"])
                self.assertEqual(res["teacher_model_id"], "phylotic:mock-qwen4-jane")
                self.assertLess(res["final_loss"], res["initial_loss"] * 0.75)
                info = tr.verify_jane_contract(out_jane, expected_arch="hydra_b4")
                self.assertEqual(info["meta"]["teacher_model_id"], "phylotic:mock-qwen4-jane")
                self.assertEqual(s1["manifest"]["tap_payload"], "hidden_only")
                # Fail-closed guard: hidden_only tap cache must reject eagle3_b1
                with self.assertRaises(ValueError):
                    tr._validate_tap_cache_compatibility(
                        s1["manifest"],
                        expected_hidden_size=H,
                        expected_n_taps=N_TAPS,
                        expected_arch="eagle3_b1",
                    )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_14_pro_review_guards_byte_bpe_causal_oov_record_split_and_repartition(self) -> None:
        """Verify Pro-review fixes: full GPT-2 byte-BPE decode, record-level train/val split (zero leakage),
        causal oov_list (zero future leakage), and VocabTable.repartition_with_embeddings (16k/32k reuse)."""
        # 1) Full GPT-2 byte-BPE decoding (tab, CR, UTF-8 multi-byte)
        self.assertEqual(tr._decode_bpe_token_str("\u0109"), "\t")
        self.assertEqual(tr._decode_bpe_token_str("\u010d\u010a"), "\r\n")
        self.assertEqual(tr._decode_bpe_token_str("\u0120return"), " return")
        # UTF-8 'é' = 0xC3 0xA9 -> GPT-2 unicode chars '\u00c3\u00a9'
        self.assertEqual(tr._decode_bpe_token_str("\u00c3\u00a9"), "\u00e9")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            trace_file = tr.generate_synthetic_traces_jsonl(td_path / "rec_split.jsonl", n_per_domain=6, n_steps=24)
            records = tr.load_trace_records([trace_file])
            vocab = tr.VocabTable.from_traces(records, draft_vocab_size=32)
            windows = tr.build_trace_windows(records, vocab, k_steps=4, stride=4)

            # 2) Record-level stratified split: zero shared record_idx between train and val
            tr_w, va_w = tr.split_train_val_stratified(windows, val_frac=0.25, seed=42)
            tr_recs = {w.record_idx for w in tr_w}
            va_recs = {w.record_idx for w in va_w}
            self.assertGreater(len(tr_recs), 0)
            self.assertGreater(len(va_recs), 0)
            self.assertEqual(tr_recs & va_recs, set(), "Train/val split leaked overlapping record_idx")

            # 3) Causal oov_list: future OOV token must NOT appear in earlier window's oov_ids
            # In synthetic traces, per-record `ident_<dom>_<rep>` occurs ONLY at t=5, 14, 23 (never at t<5).
            for w in windows:
                rec = records[w.record_idx]
                ident_tok = f"ident_{rec['domain']}_{int(rec['prompt_id'].split('-')[-1]):02d}"
                ident_id = vocab.tok_to_id[ident_tok]
                self.assertGreaterEqual(ident_id, vocab.draft_vocab_size)
                if w.start_pos <= 5:
                    self.assertNotIn(ident_id, w.oov_ids, f"Future OOV token leaked into start={w.start_pos}")
                else:
                    self.assertIn(ident_id, w.oov_ids, f"Past OOV token missing from start={w.start_pos}")

            # 4) VocabTable.repartition_with_embeddings preserves target_id sorting & exact embedding rows
            H = 16
            rng = tr.np.random.default_rng(123)
            orig_emb = rng.integers(0, 0x7F00, size=(vocab.total_vocab_size, H), dtype=tr.np.uint16)
            rep_vocab, rep_emb = vocab.repartition_with_embeddings(records, 16, orig_emb)
            self.assertEqual(rep_vocab.draft_vocab_size, 16)
            self.assertIsNotNone(rep_emb)
            self.assertEqual(rep_vocab.draft_vocab_ids.tolist(), sorted(rep_vocab.draft_vocab_ids.tolist()))
            for tok, new_lid in rep_vocab.tok_to_id.items():
                old_lid = vocab.tok_to_id[tok]
                self.assertEqual(int(rep_vocab.local_to_target_id[new_lid]), int(vocab.local_to_target_id[old_lid]))
                self.assertTrue(tr.np.array_equal(rep_emb[new_lid], orig_emb[old_lid]))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTrackB1B4ColabPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
