"""Pure-CPU unit tests for Phase E multi-model CLI (`phylotic_cli/cli.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phylotic_cli import cli


class TestPhaseECliPresets(unittest.TestCase):
    def test_registry_covers_all_four_models_and_variants(self) -> None:
        for key in ("qwen4", "muse-glimmer", "mistral5-nano", "flash-next"):
            self.assertIn(key, cli.MODEL_REGISTRY)
            spec, var, vname = cli.resolve_model_preset(key)
            self.assertEqual(spec.key, key)
            self.assertEqual(vname, "default")
            self.assertTrue(var.repo_id.startswith("saddestmartian/"))
            self.assertTrue(var.model_file.endswith(".jane"))

        # Verify variants & aliases
        spec_m, var_m, _ = cli.resolve_model_preset("muse", "uncensored")
        self.assertEqual(spec_m.key, "muse-glimmer")
        self.assertEqual(var_m.repo_id, "saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored")
        self.assertEqual(var_m.model_file, "muse-glimmer-1.5-30b-nvfp4-uncensored.jane")

        spec_n, var_n, _ = cli.resolve_model_preset("nemochonk", "h2-uncensored")
        self.assertEqual(spec_n.key, "mistral5-nano")
        self.assertEqual(var_n.repo_id, "saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored")
        self.assertEqual(var_n.model_file, "mistral5-nano-95b-h2-uncensored-exl3.jane")
        self.assertEqual(var_n.tokenizer_file, "tokenizer.json")

        spec_nu, var_nu, _ = cli.resolve_model_preset("mistral5-nano", "uncensored")
        self.assertEqual(spec_nu.key, "mistral5-nano")
        self.assertEqual(var_nu.repo_id, "saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored")

        spec_f, var_f, _ = cli.resolve_model_preset("flash-next", "default")
        self.assertEqual(spec_f.key, "flash-next")
        self.assertEqual(var_f.repo_id, "saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored")
        self.assertEqual(var_f.model_file, "flash-next-125b-exl3-uncensored.jane")
        self.assertEqual(var_f.ple_kind, "ng3")
        self.assertTrue(var_f.ple_file.endswith(".ple"))

        spec_fu, var_fu, _ = cli.resolve_model_preset("flash-next", "uncensored")
        self.assertEqual(spec_fu.key, "flash-next")
        self.assertEqual(var_fu.repo_id, "saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored")

        spec_fs, var_fs, _ = cli.resolve_model_preset("flash-next", "stock")
        self.assertEqual(spec_fs.key, "flash-next")
        self.assertEqual(var_fs.repo_id, "saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN")
        self.assertEqual(var_fs.model_file, "flash-next-125b-exl3.jane")

        with self.assertRaises(ValueError):
            cli.resolve_model_preset("flash-next", "h2-uncensored")
        with self.assertRaises(ValueError):
            cli.resolve_model_preset("nonexistent-model")
        with self.assertRaises(ValueError):
            cli.resolve_model_preset("muse-glimmer", "nonexistent-variant")

    def test_pull_plan_all_presets_and_variants(self) -> None:
        ap = cli.build_arg_parser()
        with tempfile.TemporaryDirectory() as td:
            # Default backward-compatible `phylotic pull`
            a0 = ap.parse_args(["pull", "--dir", td, "--dry-run"])
            a0.model_explicit = a0.model is not None
            a0.model = a0.model or "qwen4"
            p0 = cli.build_pull_plan(a0)
            self.assertEqual(p0["preset"], "qwen4")
            self.assertEqual(len(p0["downloads"]), 2)
            self.assertEqual(p0["downloads"][0]["repo_id"], "saddestmartian/Qwen4-35B-A3B-MDD")
            self.assertEqual(p0["downloads"][1]["repo_id"], "saddestmartian/Qwen4-35B-A3B-MDD-DMTP")

            # `phylotic pull mistral5-nano --variant h2-uncensored --dir <td`
            a1 = ap.parse_args(["pull", "mistral5-nano", "--variant", "h2-uncensored", "--dir", td])
            a1.model_explicit = True
            p1 = cli.build_pull_plan(a1)
            self.assertEqual(p1["preset"], "mistral5-nano")
            self.assertEqual(p1["variant"], "h2-uncensored")
            self.assertEqual(p1["downloads"][0]["repo_id"], "saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored")
            self.assertIn("tokenizer.json", p1["downloads"][0]["allow_patterns"])
            self.assertIn("mistral5-nano-95b-dflash2.jane", p1["downloads"][0]["allow_patterns"])

            # `phylotic pull flash-next --no-drafter --no-ple` (default -> Uncensored; --variant stock -> Stock)
            a2 = ap.parse_args(["pull", "flash-next", "--dir", td, "--no-drafter", "--no-ple"])
            a2.model_explicit = True
            p2 = cli.build_pull_plan(a2)
            self.assertEqual(p2["downloads"][0]["repo_id"], "saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored")
            pats = p2["downloads"][0]["allow_patterns"]
            self.assertIn("flash-next-125b-exl3-uncensored.jane", pats)
            self.assertNotIn("flash-next-125b-dflash2.jane", pats)
            self.assertNotIn("flash-next-125b-ng3.ple", pats)

            a2s = ap.parse_args(["pull", "flash-next", "--variant", "stock", "--dir", td, "--no-drafter", "--no-ple"])
            a2s.model_explicit = True
            p2s = cli.build_pull_plan(a2s)
            self.assertEqual(p2s["downloads"][0]["repo_id"], "saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN")
            self.assertIn("flash-next-125b-exl3.jane", p2s["downloads"][0]["allow_patterns"])

    def test_run_command_auto_pairs_and_24gb_preset(self) -> None:
        ap = cli.build_arg_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create mock Muse-Glimmer directory with model + dflash2 + tokenizer
            muse_dir = root / "muse-glimmer"
            muse_dir.mkdir()
            (muse_dir / "muse-glimmer-1.5-30b-nvfp4.jane").write_bytes(b"JANE")
            (muse_dir / "muse-glimmer-1.5-30b-nvfp4-dflash2.jane").write_bytes(b"JANE")
            (muse_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            a_muse = ap.parse_args(["run", "--model-preset", "muse-glimmer", "--dir", str(root), "--24gb", "--dry-run"])
            cmd, spec, tier = cli.build_run_command(a_muse, Path("phylotic-server"))
            self.assertEqual(spec.key, "muse-glimmer")
            self.assertEqual(tier, "24gb")
            self.assertIn("--k4v4-only-kv", cmd)
            self.assertIn("--prefill-chunk", cmd)
            self.assertIn("4096", cmd)
            self.assertIn("--max-ctx", cmd)
            self.assertIn("262144", cmd)
            self.assertIn("--sam-max-k", cmd)
            self.assertIn("63", cmd)
            self.assertIn("--drafter", cmd)
            self.assertIn("--models-dir", cmd)
            self.assertIn("--tokenizer", cmd)

            # Create mock Flash-Next directory with BOTH Stock & Uncensored .jane + ng3 .ple + dflash2 + tokenizer
            fn_dir = root / "flash-next"
            fn_dir.mkdir()
            (fn_dir / "flash-next-125b-exl3.jane").write_bytes(b"JANE")
            (fn_dir / "flash-next-125b-exl3-uncensored.jane").write_bytes(b"JANE")
            (fn_dir / "flash-next-125b-ng3.ple").write_bytes(b"PLE")
            (fn_dir / "flash-next-125b-dflash2.jane").write_bytes(b"JANE")
            (fn_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            a_fn = ap.parse_args(["run", "--model-preset", "flash-next", "--dir", str(root), "--dry-run"])
            cmd_fn, spec_fn, _ = cli.build_run_command(a_fn, Path("phylotic-server"))
            self.assertEqual(spec_fn.key, "flash-next")
            self.assertIn(str(fn_dir / "flash-next-125b-exl3-uncensored.jane"), cmd_fn)
            self.assertIn("--ple-file", cmd_fn)
            self.assertIn("--drafter", cmd_fn)
            self.assertIn("131072", cmd_fn)

            a_fn_stock = ap.parse_args(["run", "--model-preset", "flash-next", "--variant", "stock", "--dir", str(root), "--dry-run"])
            cmd_fn_s, _, _ = cli.build_run_command(a_fn_stock, Path("phylotic-server"))
            self.assertIn(str(fn_dir / "flash-next-125b-exl3.jane"), cmd_fn_s)

            # Verify --preset 2m, --kv-mode, --max-slots, --cold-kv, --loop-gate, and --kv-cache-dir
            q4_dir = root / "qwen4"
            q4_dir.mkdir()
            (q4_dir / "qwen4-35b-a3b-mdd.jane").write_bytes(b"JANE")
            (q4_dir / "qwen4-35b-a3b-mdd-ple-df11.bin").write_bytes(b"PLE")
            (q4_dir / "qwen4-35b-a3b-mdd-dmtp-b16.jane").write_bytes(b"JANE")
            (q4_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            a_2m = ap.parse_args(["run", "--model-preset", "qwen4", "--dir", str(root), "--preset", "2m", "--max-slots", "64", "--vocab-block", "--loop-gate", "--dry-run"])
            cmd_2m, _, tier_2m = cli.build_run_command(a_2m, Path("phylotic-server"))
            self.assertEqual(tier_2m, "2m")
            self.assertIn("--defect-kv", cmd_2m)
            self.assertIn("2097152", cmd_2m)
            self.assertIn("--max-slots", cmd_2m)
            self.assertIn("64", cmd_2m)
            self.assertIn("--vocab-block", cmd_2m)
            lg_idx = cmd_2m.index("--loop-gate")
            self.assertEqual(cmd_2m[lg_idx + 1], "dynamic")

            a_m1m = ap.parse_args(["run", "--model-preset", "muse-glimmer", "--dir", str(root), "--preset", "1m", "--kv-cache-dir", str(root), "--dry-run"])
            cmd_m1m, _, _ = cli.build_run_command(a_m1m, Path("phylotic-server"))
            self.assertIn("--nvfp4-kv", cmd_m1m)
            self.assertIn("1048576", cmd_m1m)
            self.assertIn("--kv-cache-dir", cmd_m1m)

            # Verify Flash-Next DeepSelect v2 Cold-KV unlocks 1M (`1048576`) & 24GB (`262144`) + flag forwarding
            a_fn_1m = ap.parse_args([
                "run", "--model-preset", "flash-next", "--dir", str(root),
                "--preset", "1m", "--cold-kv-prefetch", "--cold-kv-blocks", "4096",
                "--kv-retrieve-stride", "2", "--dry-run",
            ])
            cmd_fn_1m, _, tier_fn_1m = cli.build_run_command(a_fn_1m, Path("phylotic-server"))
            self.assertEqual(tier_fn_1m, "1m")
            self.assertIn("--cold-kv-prefetch", cmd_fn_1m)
            self.assertIn("--cold-kv-blocks", cmd_fn_1m)
            self.assertIn("4096", cmd_fn_1m)
            self.assertIn("--kv-retrieve-stride", cmd_fn_1m)
            self.assertIn("2", cmd_fn_1m)
            self.assertIn("--k4v4-only-kv", cmd_fn_1m)
            self.assertIn("1048576", cmd_fn_1m)

            # Without Cold-KV, Flash-Next 1m remains capped at VRAM-resident 262144
            a_fn_1m_vram = ap.parse_args(["run", "--model-preset", "flash-next", "--dir", str(root), "--preset", "1m", "--dry-run"])
            cmd_fn_1m_vram, _, _ = cli.build_run_command(a_fn_1m_vram, Path("phylotic-server"))
            self.assertIn("262144", cmd_fn_1m_vram)
            self.assertNotIn("1048576", cmd_fn_1m_vram)

            # Flash-Next --24gb --cold-kv promotes to --cold-kv-prefetch and unlocks 262144
            a_fn_24_cold = ap.parse_args(["run", "--model-preset", "flash-next", "--dir", str(root), "--24gb", "--cold-kv", "--dry-run"])
            cmd_fn_24_cold, _, _ = cli.build_run_command(a_fn_24_cold, Path("phylotic-server"))
            self.assertIn("--cold-kv-prefetch", cmd_fn_24_cold)
            self.assertIn("262144", cmd_fn_24_cold)

            # Verify --dry-run CLI entrypoint returns 0 cleanly
            self.assertEqual(cli.main(["pull", "--list"]), 0)
            self.assertEqual(cli.main(["pull", "muse-glimmer", "--dir", str(root), "--dry-run"]), 0)
            self.assertEqual(cli.main(["run", "--model-preset", "muse-glimmer", "--dir", str(root), "--24gb", "--dry-run"]), 0)
            self.assertEqual(cli.main(["run", "--model-preset", "qwen4", "--dir", str(root), "--preset", "2m", "--dry-run"]), 0)
            self.assertEqual(cli.main(["run", "--model-preset", "flash-next", "--dir", str(root), "--preset", "1m", "--cold-kv-prefetch", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
