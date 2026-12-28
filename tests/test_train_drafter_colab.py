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
            "--grad-checkpoint", "--resume-ckpt", "--verify-jane",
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
        for expected_cls in ("Eagle3B1Drafter", "HydraEagleArchCDrafter", "NumpyDrafterModel", "VocabTable"):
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
        ):
            self.assertIn(expected_fn, func_names)
        # Zero unsafe pickle deserialization anywhere in trainer source
        self.assertNotIn("weights_only=False", src)
        self.assertIn("weights_only=True", src)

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
        # 1) Exact corrected presets for flash_next (48L, H=2560) & nano (40L, H=3072)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["flash_next"]["hidden_size"], 2560)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["flash_next"]["tap_layers"], [7, 15, 23, 31, 47])
        self.assertEqual(tr.HYDRA_B4_PRESETS["flash_next"]["hidden_size"], 2560)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["nano"]["hidden_size"], 3072)
        self.assertEqual(tr.EAGLE3_B1_PRESETS["nano"]["tap_layers"], [7, 15, 23, 31, 39])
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
            # Every exported draft_vocab_id must be a real HF token ID from tokenizer.json!
            all_hf_ids = set(hf_vocab.values())
            self.assertTrue(all(int(v) in all_hf_ids for v in vids), f"Non-HF IDs found: {vids[:10]}")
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


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTrackB1B4ColabPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
