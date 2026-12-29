#!/usr/bin/env python3
"""Pure-CPU Unit Test Suite for `tools/finetune_dflash2.py`.

Strictly forces `CUDA_VISIBLE_DEVICES=""` so it NEVER touches any local GPU.

Covers:
  1. `tools/finetune_dflash2.py --self-test` CLI end-to-end across all 3 families (`flash_next`, `nano`, `muse`).
  2. Exact `kernels/dflash2_drafter.cuh` math parity:
     - Standard-`w` RMSNorm (NO `+1.0`!)
     - NeoX half-split FP64-reduced RoPE at large positions (`theta=10000` & `theta=500000`)
     - Grouped dynamic causal conv (`K_conv=2` and `K_conv=4`, `side=0/1`, `B < K_conv`)
     - Nano `no_rope_layers` invariance vs RoPE sensitivity
     - Non-causal SWA window masking (`SWA` vs `FULL`) & bidirectional block attention
  3. 100% frozen `embed_tokens` + 100% frozen `lm_head` invariants, AdamW `weight_decay=0.0` on all 1D
     norms/biases/scalars, and Blackwell B300 `sm_103` cuDNN SDP guard.
  4. LoRA zero-init identity parity + bit-exact merge & HF export parity.
  5. Pretrained loading from BF16 HF, ModelOpt NVFP4 HF, and packed NVFP4/BF16 `.jane` (with fused `qkv`/`gate_up` split).
  6. End-to-end Stage-1 tap cache (`tap_cache_manifest.json`) + traces + `--init-lm-head <npz>` + `--tap-mode` override
     + multi-step `--ctx-taps-len` + `--train-selector` + eval JSON + `.jane` export.
  7. Bilinear `CandidateSelector` greedy path walk exact parity & aux-loss gradient flow.
  8. `--verify-parity-url` against a local CPU mock HTTP server (`cos > 0.99999`).
  9. Real local metadata & tensor layout compatibility against
     `C:\\models\\phylotic\\flash-next\\flash-next-125b-dflash2.jane` (skips gracefully if absent).

Usage:
  pytest tests/test_finetune_dflash2.py
  python -m unittest tests/test_finetune_dflash2.py
"""
from __future__ import annotations

import http.server
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

# Strictly enforce pure-CPU execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import finetune_dflash2 as ftd
import pack_muse_jane as pm
import pack_optc as po
import train_drafter_colab as tdc

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

REAL_FLASH_NEXT_DFLASH2_JANE = Path(r"C:\models\phylotic\flash-next\flash-next-125b-dflash2.jane")


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _build_real_tap_cache_on_disk(
    root: Path,
    cfg: ftd.DFlash2Config,
    *,
    draft_vocab_size: int = 48,
    n_per_domain: int = 3,
    n_steps: int = 18,
    stride: int = 3,
    eagle3_ctx_len: int = 0,
) -> tuple[Path, Path, Path, Path, tdc.VocabTable, np.ndarray]:
    """Create realistic trace JSONL, verified BF16 Stage-1 tap cache, and teacher `lm_head.npz`."""
    rng = np.random.default_rng(20261229)
    trace_path = tdc.generate_synthetic_traces_jsonl(
        root / "traces.jsonl", n_per_domain=n_per_domain, n_steps=n_steps
    )
    records = tdc.load_trace_records([trace_path])
    vocab = tdc.VocabTable.from_traces(records, draft_vocab_size=draft_vocab_size)
    k_steps = cfg.k_pred
    windows = tdc.build_trace_windows(records, vocab, k_steps=k_steps, stride=stride)

    cache_dir = root / "tap_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    H = cfg.hidden_size
    n_taps = cfg.n_taps
    v_active = vocab.total_vocab_size

    embed_f32 = rng.standard_normal((v_active, H)).astype(np.float32) * 0.1
    embed_u16 = tdc.f32_to_bf16_u16(embed_f32)
    emb_path = cache_dir / "embed_tokens.npz"
    np.savez(emb_path, embed_tokens_bf16=embed_u16)

    keys = np.array([[w.record_idx, w.start_pos] for w in windows], dtype=np.int64)
    # Deterministic signal per anchor token so training drops loss cleanly
    taps_f32 = np.empty((len(windows), n_taps, H), dtype=np.float32)
    hid_f32 = np.empty((len(windows), H), dtype=np.float32)
    pat_bank = rng.standard_normal((v_active, n_taps, H)).astype(np.float32) * 0.25
    for i, w in enumerate(windows):
        anc = w.step_in_ids[0] % v_active
        taps_f32[i] = pat_bank[anc] + rng.standard_normal((n_taps, H)).astype(np.float32) * 0.02
        hid_f32[i] = taps_f32[i, -1]
    shard_path = cache_dir / "taps_shard_000.npz"
    np.savez(
        shard_path,
        window_keys=keys,
        anchor_taps_bf16=tdc.f32_to_bf16_u16(taps_f32),
        anchor_hidden_bf16=tdc.f32_to_bf16_u16(hid_f32),
    )

    manifest = {
        "schema_version": tdc.TAP_CACHE_SCHEMA_VERSION,
        "target_family": cfg.family,
        "teacher_model": "mock-teacher",
        "trace_fingerprint": tdc._compute_trace_fingerprint([trace_path]),
        "hidden_size": H,
        "n_taps": n_taps,
        "tap_layers": list(cfg.target_layer_ids),
        "tap_mode": cfg.tap_mode,
        "tap_payload": "both",
        "window_stride": stride,
        "eagle3_ctx_len": int(eagle3_ctx_len),
        "k_steps": k_steps,
        "total_windows": len(windows),
        "embed_tokens_file": emb_path.name,
        "embed_tokens_shape": list(embed_u16.shape),
        "embed_tokens_sha256": tdc.sha256_file(emb_path),
        "vocab": vocab.to_dict(),
        "shards": [
            {
                "filename": shard_path.name,
                "sha256": tdc.sha256_file(shard_path),
                "n_windows": len(windows),
            }
        ],
    }
    (cache_dir / "tap_cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lm_head_f32 = rng.standard_normal((vocab.draft_vocab_size, H)).astype(np.float32) * 0.2
    lm_head_path = root / "teacher_lm_head.npz"
    np.savez(
        lm_head_path,
        lm_head_bf16=tdc.f32_to_bf16_u16(lm_head_f32),
        draft_vocab_ids=vocab.draft_vocab_ids,
    )
    mask_emb_f32 = rng.standard_normal((H,)).astype(np.float32) * 0.1
    mask_embed_path = root / "mask_embed_bf16.npz"
    np.savez(mask_embed_path, mask_embed_bf16=tdc.f32_to_bf16_u16(mask_emb_f32))
    return trace_path, cache_dir, lm_head_path, mask_embed_path, vocab, lm_head_f32


class TestFinetuneDFlash2(unittest.TestCase):
    def test_01_cli_self_test(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed in active interpreter")
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "finetune_dflash2.py"), "--self-test"],
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"finetune_dflash2.py --self-test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("[PASS] finetune_dflash2.py --self-test OK", proc.stdout)

    def test_02_exact_math_norm_rope_conv_nope_swa_and_bidir(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        rng = np.random.default_rng(77)

        # (a) Standard-w RMSNorm (NO +1.0!)
        norm = ftd.StandardRMSNorm(16, eps=1e-6)
        w_np = rng.uniform(0.1, 0.9, size=(16,)).astype(np.float32)
        with torch.no_grad():
            norm.weight.copy_(torch.from_numpy(w_np))
        x_np = rng.standard_normal((2, 4, 16)).astype(np.float32)
        y_got = norm(torch.from_numpy(x_np)).detach().numpy()
        y_ref = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6) * w_np
        self.assertLess(float(np.max(np.abs(y_got - y_ref))), 1e-5)

        # (b) Exact FP64-reduced NeoX half-split RoPE at large pos for theta=10000 and theta=500000
        for theta in (10000.0, 500000.0):
            hd = 128
            half = hd // 2
            q_np = rng.standard_normal((1, 2, 3, hd)).astype(np.float32)
            pos_list = [0, 17, 65537]
            got = ftd.apply_neox_rope_fp64(
                torch.from_numpy(q_np), torch.tensor(pos_list, dtype=torch.long), theta
            ).numpy()
            ref = np.empty_like(q_np)
            for ti, p in enumerate(pos_list):
                for d in range(half):
                    inv_f = math.exp(-math.log(theta) * (d / float(half)))
                    ang = ((p * inv_f / (2.0 * math.pi)) % 1.0) * (2.0 * math.pi)
                    c, s = math.cos(ang), math.sin(ang)
                    x1, x2 = q_np[:, :, ti, d], q_np[:, :, ti, half + d]
                    ref[:, :, ti, d] = x1 * c - x2 * s
                    ref[:, :, ti, half + d] = x2 * c + x1 * s
            self.assertLess(float(np.max(np.abs(got - ref))), 1e-5)

        # (c) Dynamic causal conv edge case: B < K_conv (B=2, K_conv=4)
        x2 = rng.standard_normal((1, 2, 32)).astype(np.float32)
        bk4 = rng.standard_normal((2, 4, 32)).astype(np.float32) * 0.3
        dl4 = rng.standard_normal((1, 2, 2, 4, 2)).astype(np.float32) * 0.2
        for side in (0, 1):
            ref_c = ftd._naive_ref_grouped_dynamic_conv(x2, bk4, dl4, 16, side)
            got_c = ftd.grouped_dynamic_causal_conv(
                torch.from_numpy(x2), torch.from_numpy(bk4), torch.from_numpy(dl4), 16, side
            ).numpy()
            self.assertLess(float(np.max(np.abs(ref_c - got_c))), 1e-5)

        # (d) Nano no_rope_layers invariance vs RoPE sensitivity + SWA vs FULL masking + bidirectional block
        cfg = ftd.DFlash2Config.from_preset(
            "nano",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=64,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            swa_window=4,
            block_size=4,
            mask_token_id=60,
            conv_kernel_size=4,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=8,
            layer_types=["SWA", "FULL"],
            no_rope_layers=[1],
        )
        m = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
        m.eval()

        # Verify L1 (no_rope) is invariant to absolute anchor_pos shift while L0 (RoPE) changes
        x_in = torch.randn(1, 4, 64)
        ctx_p = torch.randn(1, 2, 64)
        with torch.no_grad():
            pos_c_a = torch.tensor([0, 1], dtype=torch.long)
            pos_b_a = torch.tensor([2, 3, 4, 5], dtype=torch.long)
            pos_c_b = torch.tensor([100, 101], dtype=torch.long)
            pos_b_b = torch.tensor([102, 103, 104, 105], dtype=torch.long)

            k1a, v1a = m.layers[1].self_attn.project_ctx_kv(ctx_p, pos_c_a)
            k1b, v1b = m.layers[1].self_attn.project_ctx_kv(ctx_p, pos_c_b)
            self.assertEqual(float((k1a - k1b).abs().max().item()), 0.0)
            out1a = m.layers[1].self_attn(x_in, k1a, v1a, pos_c_a, pos_b_a)
            out1b = m.layers[1].self_attn(x_in, k1b, v1b, pos_c_b, pos_b_b)
            self.assertLess(float((out1a - out1b).abs().max().item()), 1e-6)

            # L0 (RoPE) with non-matching relative gap changes when ctx shifts relative to block
            k0a, v0a = m.layers[0].self_attn.project_ctx_kv(ctx_p, torch.tensor([0, 1]))
            k0b, v0b = m.layers[0].self_attn.project_ctx_kv(ctx_p, torch.tensor([0, 5]))
            out0a = m.layers[0].self_attn(x_in, k0a, v0a, torch.tensor([0, 1]), torch.tensor([6, 7, 8, 9]))
            out0b = m.layers[0].self_attn(x_in, k0b, v0b, torch.tensor([0, 5]), torch.tensor([6, 7, 8, 9]))
            self.assertGreater(float((out0a - out0b).abs().max().item()), 1e-4)

            # SWA vs FULL masking: T_ctx=6, swa_window=4, q_pos=[6,7,8,9] -> k_pos=0 is outside [q_pos-3..q_pos] for ALL q!
            ctx_long = torch.randn(1, 6, 64)
            ctx_long_mut = ctx_long.clone()
            ctx_long_mut[:, 0, :] += 50.0  # Perturb position 0 (strictly outside SWA window for q_pos>=6)
            pc6 = torch.arange(0, 6)
            pb4 = torch.arange(6, 10)
            # SWA layer 0 MUST ignore k_pos=0 completely
            k_swa_a, v_swa_a = m.layers[0].self_attn.project_ctx_kv(ctx_long, pc6)
            k_swa_b, v_swa_b = m.layers[0].self_attn.project_ctx_kv(ctx_long_mut, pc6)
            y_swa_a = m.layers[0].self_attn(x_in, k_swa_a, v_swa_a, pc6, pb4)
            y_swa_b = m.layers[0].self_attn(x_in, k_swa_b, v_swa_b, pc6, pb4)
            self.assertLess(float((y_swa_a - y_swa_b).abs().max().item()), 1e-6)
            # FULL layer 1 MUST attend to k_pos=0
            k_full_a, v_full_a = m.layers[1].self_attn.project_ctx_kv(ctx_long, pc6)
            k_full_b, v_full_b = m.layers[1].self_attn.project_ctx_kv(ctx_long_mut, pc6)
            y_full_a = m.layers[1].self_attn(x_in, k_full_a, v_full_a, pc6, pb4)
            y_full_b = m.layers[1].self_attn(x_in, k_full_b, v_full_b, pc6, pb4)
            self.assertGreater(float((y_full_a - y_full_b).abs().max().item()), 1e-3)

            # Bidirectional block attention: perturbing draft slot b=3 MUST affect slot b=0!
            x_in_mut = x_in.clone()
            x_in_mut[:, 3, :] += 25.0
            y_bidir_a = m.layers[0].self_attn(x_in, k_swa_a, v_swa_a, pc6, pb4)
            y_bidir_b = m.layers[0].self_attn(x_in_mut, k_swa_a, v_swa_a, pc6, pb4)
            self.assertGreater(float((y_bidir_a[:, 0, :] - y_bidir_b[:, 0, :]).abs().max().item()), 1e-4)

    def test_03_frozen_invariants_adamw_zero_wd_and_blackwell_guard(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        # Blackwell B300 sm_103 + cuDNN 9.19 SDP guard
        applied = ftd.configure_cuda_sdp_for_blackwell()
        self.assertTrue(applied)
        self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())

        cfg = ftd.DFlash2Config.from_preset(
            "flash_next",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=64,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            block_size=4,
            mask_token_id=60,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
        )
        m = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
        ftd.configure_full_finetune_params(m, train_selector=False, freeze_lm_head=True)

        self.assertFalse(m.embed_tokens.weight.requires_grad)
        self.assertFalse(m.lm_head.weight.requires_grad)

        groups = ftd.build_adamw_param_groups(m, weight_decay=0.05)
        by_name = {g["group_name"]: g for g in groups}
        self.assertIn("decay", by_name)
        self.assertIn("no_decay", by_name)
        self.assertEqual(by_name["decay"]["weight_decay"], 0.05)
        self.assertEqual(by_name["no_decay"]["weight_decay"], 0.0)

        # Every 1D parameter (norms, biases, scalars) AND `base_kernel` MUST live in no_decay
        no_decay_ids = {id(p) for p in by_name["no_decay"]["params"]}
        for nm, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in nm.lower() or nm.lower().endswith("base_kernel"):
                self.assertIn(id(p), no_decay_ids, f"1D/norm/base_kernel param {nm} erroneously placed in weight_decay group!")

        # Run 1 optimizer step and verify embed_tokens + lm_head changed by exact 0.0
        emb_before = m.embed_tokens.weight.detach().clone()
        lm_before = m.lm_head.weight.detach().clone()
        opt = torch.optim.AdamW(groups, lr=1e-2)
        logits = m(torch.tensor([1, 2]), torch.randn(2, 5, 64))
        loss = logits.pow(2).mean()
        loss.backward()
        opt.step()
        self.assertEqual(float((m.embed_tokens.weight - emb_before).abs().max().item()), 0.0)
        self.assertEqual(float((m.lm_head.weight - lm_before).abs().max().item()), 0.0)

    def test_04_lora_zero_init_and_exact_merge_parity(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        cfg = ftd.DFlash2Config.from_preset(
            "muse",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=64,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            block_size=4,
            mask_token_id=60,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
        )
        m = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
        m.eval()
        toks = torch.tensor([3, 7], dtype=torch.long)
        taps = torch.randn(2, 5, 64)
        with torch.no_grad():
            y_base = m(toks, taps).clone()

        # Zero-init LoRA MUST match base model bit-for-bit at step 0
        lora_info = ftd.apply_lora_to_dflash2(m, rank=8, alpha=16.0, targets="all_linear")
        self.assertEqual(lora_info["adapted_count"], 1 + 9 * cfg.n_layers)
        self.assertFalse(m.embed_tokens.weight.requires_grad)
        self.assertFalse(m.lm_head.weight.requires_grad)
        m.eval()
        with torch.no_grad():
            y_lora0 = m(toks, taps).clone()
        self.assertLess(float((y_base - y_lora0).abs().max().item()), 1e-6)

        # Perturb LoRA B weights, export HF without mutating LoRA, then merge in-place -> both match!
        with torch.no_grad():
            for nm, p in m.named_parameters():
                if nm.endswith("lora_B"):
                    p.normal_(0.0, 0.03)
        with torch.no_grad():
            y_lora1 = m(toks, taps).clone()
        self.assertGreater(float((y_base - y_lora1).abs().max().item()), 1e-4)

        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "exported_hf"
            ftd.export_dflash2_hf_dir(m, hf_dir)
            m_reloaded = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
            ftd.load_pretrained_hf_into_dflash2(m_reloaded, hf_dir)
            with torch.no_grad():
                m_reloaded.embed_tokens.weight.copy_(m.embed_tokens.weight)
                m_reloaded.lm_head.weight.copy_(m.lm_head.weight)
            m_reloaded.eval()
            with torch.no_grad():
                y_reloaded = m_reloaded(toks, taps).clone()
            # BF16 safetensors export introduces only ~BF16 rounding
            cos = float(
                torch.nn.functional.cosine_similarity(y_lora1.reshape(-1), y_reloaded.reshape(-1), dim=0).item()
            )
            self.assertGreater(cos, 0.9999)

        n_merged = ftd.merge_lora_weights(m)
        self.assertEqual(n_merged, 1 + 9 * cfg.n_layers)
        with torch.no_grad():
            y_merged = m(toks, taps).clone()
        self.assertLess(float((y_lora1 - y_merged).abs().max().item()), 1e-5)

    def test_05_pretrained_hf_modelopt_nvfp4_and_jane_split(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        rng = np.random.default_rng(999)
        cfg = ftd.DFlash2Config.from_preset(
            "flash_next",
            n_layers=2,
            hidden_size=128,
            intermediate_size=256,
            vocab_size=128,
            q_heads=4,
            kv_heads=2,
            head_dim=64,
            block_size=6,
            mask_token_id=120,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=32,
        )
        m_src = ftd.DFlash2Drafter(cfg, embed_vocab_size=128, lm_head_vocab_size=128)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Export BF16 HF -> pack BF16 .jane AND NVFP4 .jane -> verify both reload & fused splits
            hf_dir = td_p / "hf_bf16"
            ftd.export_dflash2_hf_dir(m_src, hf_dir)
            jane_bf16 = td_p / "fn_bf16.jane"
            ftd.pack_dflash2_hf_to_jane(hf_dir, jane_bf16, "flash_next", quant="bf16", device_str="cpu")

            m_from_hf = ftd.DFlash2Drafter(cfg, embed_vocab_size=128, lm_head_vocab_size=128)
            ftd.load_pretrained_hf_into_dflash2(m_from_hf, hf_dir)
            m_from_jane = ftd.DFlash2Drafter(cfg, embed_vocab_size=128, lm_head_vocab_size=128)
            info_j = ftd.load_pretrained_jane_into_dflash2(m_from_jane, jane_bf16)
            self.assertEqual(info_j["loaded_tensors"], 6 + 15 * cfg.n_layers)

            # Split qkv & gate_up MUST match HF bit-for-bit on BF16 .jane!
            for l_a, l_b in zip(m_from_hf.layers, m_from_jane.layers):
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    diff = float(
                        (getattr(l_a.self_attn, attr).weight - getattr(l_b.self_attn, attr).weight).abs().max().item()
                    )
                    self.assertEqual(diff, 0.0, f"BF16 split mismatch on {attr}")
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    diff = float(
                        (getattr(l_a.mlp, attr).weight - getattr(l_b.mlp, attr).weight).abs().max().item()
                    )
                    self.assertEqual(diff, 0.0, f"BF16 split mismatch on {attr}")

            # Also verify `model.` prefixed ModelOpt NVFP4 HF checkpoint loads cleanly
            nv_hf = td_p / "hf_modelopt_nvfp4"
            nv_hf.mkdir()
            (nv_hf / "config.json").write_text(json.dumps(cfg.to_hf_config_dict()), encoding="utf-8")
            st_nv: dict[str, tuple[str, list[int], bytes]] = {}
            rd = pm.CheckpointReader(hf_dir)
            try:
                for k in list(rd.weight_map.keys()):
                    arr = rd.read_f32(k)
                    if k.endswith(".weight") and ("norm" not in k) and ("conv" not in k) and ("selector" not in k):
                        q4, s1, s2 = pm.pack_nvfp4_2d_numpy(arr)
                        base = f"model.{k[:-7]}"
                        st_nv[f"{base}.weight"] = ("U8", [arr.shape[0], arr.shape[1] // 2], q4)
                        st_nv[f"{base}.weight_scale"] = ("F8_E4M3", [arr.shape[0], arr.shape[1] // 16], s1)
                        st_nv[f"{base}.weight_scale_2"] = ("F32", [], s2)
                    else:
                        st_nv[f"model.{k}"] = ("BF16", list(arr.shape), pm._f32_to_bf16_bytes(arr))
            finally:
                rd.close()
            pm.write_raw_safetensors(nv_hf / "model.safetensors", st_nv)

            cfg_det = ftd.DFlash2Config.from_hf_dir(nv_hf, family="flash_next")
            self.assertEqual(cfg_det.n_taps, cfg.n_taps)
            self.assertEqual(cfg_det.hidden_size, cfg.hidden_size)
            m_nv = ftd.DFlash2Drafter(cfg_det, embed_vocab_size=128, lm_head_vocab_size=128)
            info_nv = ftd.load_pretrained_hf_into_dflash2(m_nv, nv_hf)
            self.assertEqual(info_nv["loaded_tensors"], 6 + 15 * cfg.n_layers)
            a_fc = m_from_hf.fc.weight.detach().numpy().ravel()
            b_fc = m_nv.fc.weight.detach().numpy().ravel()
            cos_fc = float(np.dot(a_fc, b_fc) / (np.linalg.norm(a_fc) * np.linalg.norm(b_fc) + 1e-12))
            self.assertGreater(cos_fc, 0.99)

    def test_06_end_to_end_tap_cache_nano_next_reader_and_ctx_prefix(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        # Confirm Nano default preset uses `next_reader` (per coordinator #214)
        self.assertEqual(ftd.DFLASH2_FAMILY_PRESETS["nano"]["tap_mode"], "next_reader")

        cfg = ftd.DFlash2Config.from_preset(
            "nano",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=96,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            block_size=5,
            mask_token_id=90,
            conv_kernel_size=4,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=8,
            layer_types=["SWA", "FULL"],
            no_rope_layers=[1],
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Pretrain artifact with older metadata `tap_mode="block_readout"` to test `--tap-mode next_reader` override
            cfg_old = ftd.DFlash2Config.from_preset(
                "nano",
                n_layers=2,
                hidden_size=64,
                intermediate_size=128,
                vocab_size=96,
                q_heads=4,
                kv_heads=2,
                head_dim=32,
                block_size=5,
                mask_token_id=90,
                tap_mode="block_readout",
                conv_kernel_size=4,
                conv_group_size=16,
                selector_rank=16,
                selector_top_k=8,
                layer_types=["SWA", "FULL"],
                no_rope_layers=[1],
            )
            m_init = ftd.DFlash2Drafter(cfg_old, embed_vocab_size=96, lm_head_vocab_size=96)
            pre_hf = td_p / "pre_hf"
            ftd.export_dflash2_hf_dir(m_init, pre_hf)
            pre_jane = td_p / "pre_nano.jane"
            ftd.pack_dflash2_hf_to_jane(pre_hf, pre_jane, "nano", quant="nvfp4", device_str="cpu")

            trace_path, cache_dir, lm_head_path, mask_embed_path, _, _ = _build_real_tap_cache_on_disk(
                td_p, cfg, draft_vocab_size=48, n_per_domain=3, n_steps=18, stride=3, eagle3_ctx_len=2
            )

            out_hf = td_p / "ft_hf"
            out_jane = td_p / "ft_nano.jane"
            out_ckpt = td_p / "best.pt"
            eval_json = td_p / "eval.json"

            res = ftd.finetune_dflash2(
                family="nano",
                mode="lora",
                pretrained_jane=pre_jane,
                traces=[trace_path],
                tap_cache=cache_dir,
                init_lm_head=lm_head_path,
                freeze_lm_head=True,
                mask_embed_path=mask_embed_path,
                tap_mode_override="next_reader",
                lora_rank=8,
                lora_alpha=16.0,
                train_selector=True,
                selector_loss_weight=0.1,
                ctx_taps_len=2,
                max_steps=8,
                batch_size=8,
                grad_accum=1,
                lr=2e-3,
                eval_every=4,
                device_arg="cpu",
                preload_gpu="off",
                out_hf_dir=out_hf,
                out_jane=out_jane,
                out_ckpt=out_ckpt,
                eval_json=eval_json,
                pack_quant="nvfp4",
            )
            self.assertEqual(res["config"]["tap_mode"], "next_reader")
            self.assertEqual(res["embeddings"]["mask_source"], "explicit_mask_embed")
            self.assertTrue(res["embeddings"]["frozen"])
            self.assertTrue(res["lm_head"]["frozen"])
            self.assertEqual(res["lm_head"]["matched_rows"], 48)
            self.assertTrue(out_hf.is_dir() and out_jane.is_file() and out_ckpt.is_file() and eval_json.is_file())
            # L-4: Pure-tensor checkpoint safe with weights_only=True + sidecar meta.json
            loaded_sd = torch.load(out_ckpt, map_location="cpu", weights_only=True)
            self.assertIsInstance(loaded_sd, dict)
            self.assertTrue(out_ckpt.with_suffix(".pt.meta.json").is_file())
            ev = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertIn("overall", ev["best_val"]["report"])
            self.assertIn("by_domain", ev["best_val"]["report"])
            self.assertIn("emp_B16", ev["best_val"])
            self.assertIn("val_emit", ev["best_val"])
            meta_out, entries_out = tdc.parse_jane_container(out_jane)
            self.assertEqual(meta_out["arch_family"], "nemochonk_dflash2")
            self.assertEqual(meta_out["tap_mode"], "next_reader")
            # H-2: Auto-packed NVFP4 draft_head from --init-lm-head when pretrained_jane had none
            self.assertTrue(meta_out["has_draft_head"])
            self.assertEqual(meta_out["draft_head_vocab_size"], 48)
            for k in ("draft_head.q4", "draft_head.s1", "draft_head.s2", "draft_head.vocab_ids"):
                self.assertIn(k, entries_out)

    def test_07_candidate_selector_walk_and_aux_loss(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        torch.manual_seed(42)
        H, V_full, V_head, R, K_sel, S = 32, 64, 16, 8, 4, 3
        sel = ftd.DFlash2CandidateSelector(H, V_full, R, K_sel)
        with torch.no_grad():
            sel.predecessor_codebook.normal_(0.0, 0.2)
            sel.successor_codebook.normal_(0.0, 0.2)

        h_final = torch.randn(2, S, H)
        unary = torch.randn(2, S, V_head)
        draft_vids = torch.arange(0, V_head * 2, 2, dtype=torch.long)  # Local -> global even IDs
        anchor_g = torch.tensor([5, 11], dtype=torch.long)

        got = sel.select_block_tokens(h_final, unary, anchor_g, draft_vocab_ids=draft_vids, top_k=K_sel)
        # Scalar reference matching `dflash2_candidate_selector_walk_body`
        z_np = sel.project_hidden(h_final).detach().numpy()
        p_cb = sel.predecessor_codebook.detach().numpy()
        s_cb = sel.successor_codebook.detach().numpy()
        u_np = unary.numpy()
        vids_np = draft_vids.numpy()
        for bi in range(2):
            prev = int(anchor_g[bi].item())
            self.assertEqual(int(got[bi, 0].item()), prev)
            for step in range(S):
                order = np.argsort(-u_np[bi, step])[:K_sel]
                best_sc, best_gid = -1e30, -1
                for loc in order:
                    gid = int(vids_np[loc])
                    pair = float(np.sum(p_cb[prev] * z_np[bi, step] * s_cb[gid]))
                    sc = float(u_np[bi, step, loc]) + pair
                    if sc > best_sc:
                        best_sc, best_gid = sc, gid
                self.assertEqual(int(got[bi, step + 1].item()), best_gid)
                prev = best_gid

        # Aux loss flows gradients into all 3 CandidateSelector parameter tensors
        step_in = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        target = torch.tensor([[2, 3, 4], [5, 6, 7]], dtype=torch.long)
        loss = sel.compute_aux_loss(h_final, unary, step_in, target, local_to_target_id=draft_vids)
        loss.backward()
        self.assertIsNotNone(sel.hidden_projection.weight.grad)
        self.assertIsNotNone(sel.predecessor_codebook.grad)
        self.assertIsNotNone(sel.successor_codebook.grad)
        self.assertGreater(float(sel.hidden_projection.weight.grad.abs().sum().item()), 0.0)

    def test_08_verify_parity_url_mock_server(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        rng = np.random.default_rng(31415)
        cfg = ftd.DFlash2Config.from_preset(
            "flash_next",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=64,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            block_size=5,
            mask_token_id=60,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
        )
        m = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
        m.eval()

        toks = [4, 9, 12, 7]  # anchor_pos=3, anchor_tok=7, ctx_positions=[0, 1, 2]
        full_emb_u16 = tdc.f32_to_bf16_u16(rng.standard_normal((64, 64)).astype(np.float32) * 0.1)
        taps_u16 = tdc.f32_to_bf16_u16(rng.standard_normal((3, 5, 64)).astype(np.float32) * 0.2)
        hid_u16 = tdc.f32_to_bf16_u16(rng.standard_normal((3, 64)).astype(np.float32) * 0.2)

        # Compute exact ground-truth logits using the same model
        m_ref = ftd.DFlash2Drafter(cfg, embed_vocab_size=64, lm_head_vocab_size=64)
        m_ref.load_state_dict(m.state_dict())
        m_ref.bind_frozen_embeddings(full_emb_u16)
        m_ref.eval()
        with torch.no_grad():
            ref_logits = m_ref(
                torch.tensor([7], dtype=torch.long),
                tdc._u16_np_to_torch_bf16(taps_u16, torch.device("cpu")).unsqueeze(0),
                anchor_pos=3,
            )[0].numpy()

        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/v1/tokenize":
                    out = json.dumps({"tokens": toks}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(out)
                elif self.path == "/v1/internal/embed-rows":
                    req_ids = [int(i) for i in body["token_ids"]]
                    rows = np.ascontiguousarray(full_emb_u16[req_ids], dtype="<u2")
                    hdr = struct.pack("<4I", tdc.PhyloticHttpTapExtractor.EMB1_MAGIC, len(req_ids), 64, 0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(hdr + rows.tobytes())
                elif self.path == "/v1/internal/extract-taps":
                    hdr = struct.pack("<4I", tdc.PhyloticHttpTapExtractor.TAP1_MAGIC, 3, 5, 64)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(hdr + taps_u16.astype("<u2").tobytes() + hid_u16.astype("<u2").tobytes())
                elif self.path == "/v1/internal/dflash2-logits":
                    out = json.dumps({"logits": ref_logits.tolist()}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(out)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rep = ftd.verify_parity_against_server(m, f"http://127.0.0.1:{port}", prompt="ignored")
            self.assertEqual(rep["parity_mode"], "exact_dflash2_logits")
            self.assertTrue(rep["parity_pass_0999"])
            self.assertGreater(rep["mean_cosine"], 0.99999)
            self.assertEqual(rep["top1_match_rate"], 1.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_09_real_local_flash_next_dflash2_jane_compatibility(self) -> None:
        if not REAL_FLASH_NEXT_DFLASH2_JANE.is_file():
            self.skipTest(f"Local Flash-Next DFlash-2 .jane not found: {REAL_FLASH_NEXT_DFLASH2_JANE}")

        meta, entries = tdc.parse_jane_container(REAL_FLASH_NEXT_DFLASH2_JANE)
        cfg = ftd.DFlash2Config.from_jane_meta(meta, family="flash_next")
        self.assertEqual(cfg.arch_family, "flash_next_dflash2")
        self.assertEqual(cfg.n_layers, 5)
        self.assertEqual(cfg.hidden_size, 2560)
        self.assertEqual(cfg.intermediate_size, 7680)
        self.assertEqual(cfg.q_heads, 32)
        self.assertEqual(cfg.kv_heads, 8)
        self.assertEqual(cfg.head_dim, 128)
        self.assertEqual(cfg.block_size, 8)
        self.assertEqual(cfg.conv_kernel_size, 2)
        self.assertEqual(cfg.conv_group_size, 16)
        self.assertEqual(cfg.target_layer_ids, [5, 15, 25, 35, 45])
        self.assertEqual(cfg.mask_token_id, 248077)
        self.assertEqual(cfg.tap_mode, "hc_mean")

        # Verify every single tensor required by `load_pretrained_jane_into_dflash2` exists with exact shape
        for req_stem in ("fc",):
            self.assertIn(f"{req_stem}.q4", entries)
            self.assertIn(f"{req_stem}.s1", entries)
            self.assertIn(f"{req_stem}.s2", entries)
        for req_dense in (
            "hidden_norm.weight",
            "final_norm.weight",
            "candidate_selector.hidden_projection",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ):
            self.assertIn(req_dense, entries)
        for li in range(cfg.n_layers):
            op = f"layers.{li}"
            for norm_nm in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                self.assertIn(f"{op}.{norm_nm}", entries)
            for lin_nm in ("self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj"):
                self.assertIn(f"{op}.{lin_nm}.q4", entries)
            for conv_nm in ("attention_conv", "mlp_conv"):
                self.assertIn(f"{op}.{conv_nm}.base_kernel", entries)
                self.assertIn(f"{op}.{conv_nm}.kernel_projection", entries)

        # Spot-check real NVFP4 dequantization + fused qkv / gate_up split shapes + finiteness (zero GPU!)
        with REAL_FLASH_NEXT_DFLASH2_JANE.open("rb") as fh:
            def _read_e(name: str) -> tuple[list[int], bytes]:
                e = entries[name]
                fh.seek(e["offset"])
                return e["shape"], fh.read(e["nbytes"])

            sh_fc, q4_fc = _read_e("fc.q4")
            _, s1_fc = _read_e("fc.s1")
            _, s2_fc = _read_e("fc.s2")
            w_fc = tdc.dequant_nvfp4_to_f32(q4_fc, s1_fc, s2_fc, rows=sh_fc[0], ng=sh_fc[1])
            self.assertEqual(w_fc.shape, (cfg.hidden_size, cfg.n_taps * cfg.hidden_size))
            self.assertTrue(np.all(np.isfinite(w_fc)))

            sh_qkv, q4_qkv = _read_e("layers.0.self_attn.qkv.q4")
            _, s1_qkv = _read_e("layers.0.self_attn.qkv.s1")
            _, s2_qkv = _read_e("layers.0.self_attn.qkv.s2")
            w_qkv = tdc.dequant_nvfp4_to_f32(q4_qkv, s1_qkv, s2_qkv, rows=sh_qkv[0], ng=sh_qkv[1])
            cq = cfg.q_heads * cfg.head_dim
            ckv = cfg.kv_heads * cfg.head_dim
            self.assertEqual(w_qkv.shape, (cq + 2 * ckv, cfg.hidden_size))
            self.assertTrue(np.all(np.isfinite(w_qkv)))

            sh_gu, q4_gu = _read_e("layers.0.mlp.gate_up.q4")
            _, s1_gu = _read_e("layers.0.mlp.gate_up.s1")
            _, s2_gu = _read_e("layers.0.mlp.gate_up.s2")
            w_gu = tdc.dequant_nvfp4_to_f32(q4_gu, s1_gu, s2_gu, rows=sh_gu[0], ng=sh_gu[1])
            self.assertEqual(w_gu.shape, (2 * cfg.intermediate_size, cfg.hidden_size))
            self.assertTrue(np.all(np.isfinite(w_gu)))

            if "draft_head.vocab_ids" in entries:
                _, raw_vids = _read_e("draft_head.vocab_ids")
                vids = np.frombuffer(raw_vids, dtype=np.int32)
                self.assertEqual(vids.size, int(meta["draft_head_vocab_size"]))
                self.assertGreaterEqual(int(vids.min()), 0)
                self.assertLess(int(vids.max()), cfg.vocab_size)

    def test_10_fail_closed_guards_shared_pool_and_verbatim_draft_head(self) -> None:
        """Regression suite for Two-Axis Pro Review (#219 + #220): H-1..H-4, M-1..M-3, #220 #5."""
        if not _HAS_TORCH:
            self.skipTest("PyTorch not installed")
        import pack_nemochonk_dflash2 as pne_d2

        # #220 #5: pack_nemochonk_dflash2 default tap_mode == "next_reader"
        with tempfile.TemporaryDirectory() as td0:
            p0 = Path(td0)
            (p0 / "config.json").write_text(json.dumps({"dflash_config": {}}), encoding="utf-8")
            parsed_cfg = pne_d2._parse_nemochonk_dflash2_config(
                p0, 5, 3072, 12288, 262144, 24, 8, 128, 5, 4, 192, 256
            )
            self.assertEqual(parsed_cfg["tap_mode"], "next_reader")

        cfg = ftd.DFlash2Config.from_preset(
            "flash_next",
            n_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=96,
            q_heads=4,
            kv_heads=2,
            head_dim=32,
            block_size=5,
            mask_token_id=90,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=8,
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            trace_path, cache_dir, lm_head_path, mask_embed_path, vocab, lm_f32 = _build_real_tap_cache_on_disk(
                td_p, cfg, draft_vocab_size=48, n_per_domain=3, n_steps=18, stride=4, eagle3_ctx_len=0
            )

            # Build a pretrained .jane that already carries a canonical NVFP4 draft_head
            m_init = ftd.DFlash2Drafter(cfg, embed_vocab_size=96, lm_head_vocab_size=96)
            pre_hf = td_p / "pre_hf"
            ftd.export_dflash2_hf_dir(m_init, pre_hf)
            pre_jane = td_p / "pre_fn.jane"
            ftd.pack_dflash2_hf_to_jane(pre_hf, pre_jane, "flash_next", quant="nvfp4", device_str="cpu")
            ftd._inject_draft_head_into_jane(
                pre_jane, lm_head_f32=lm_f32, draft_vocab_ids=vocab.draft_vocab_ids, device_str="cpu"
            )
            _, pre_entries = tdc.parse_jane_container(pre_jane)
            pre_raw = pre_jane.read_bytes()
            pre_dh_bytes = {
                k: pre_raw[pre_entries[k]["offset"] : pre_entries[k]["offset"] + pre_entries[k]["nbytes"]]
                for k in ftd._DRAFT_HEAD_KEYS
            }

            # H-1: Missing mask_token_id without --mask-embed MUST fail closed
            with self.assertRaisesRegex(ValueError, "mask_token_id"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_jane,
                    traces=[trace_path],
                    tap_cache=cache_dir,
                    init_lm_head=lm_head_path,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # H-1: Also verify `embed_bf16` key in --mask-embed works cleanly
            alt_mask = td_p / "alt_mask.npz"
            np.savez(alt_mask, embed_bf16=tdc.f32_to_bf16_u16(np.ones((1, 64), dtype=np.float32) * 0.25))
            loaded_m = ftd._load_mask_embed_file_f32(alt_mask, hidden_size=64)
            self.assertEqual(loaded_m.shape, (64,))
            self.assertTrue(np.allclose(loaded_m, 0.25, atol=1e-2))

            # H-4: Sparse tap_cache (stride=4, eagle3_ctx_len=0) + ctx_taps_len=2 MUST fail closed
            with self.assertRaisesRegex(ValueError, "Sparse tap_cache RoPE guard"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_jane,
                    traces=[trace_path],
                    tap_cache=cache_dir,
                    init_lm_head=lm_head_path,
                    mask_embed_path=mask_embed_path,
                    ctx_taps_len=2,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # H-3: Missing --init-lm-head when pretrained has no draft_head MUST fail closed
            pre_no_dh = td_p / "pre_fn_no_dh.jane"
            ftd.pack_dflash2_hf_to_jane(pre_hf, pre_no_dh, "flash_next", quant="nvfp4", device_str="cpu")
            with self.assertRaisesRegex(ValueError, "No teacher lm_head source provided"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_no_dh,
                    traces=[trace_path],
                    tap_cache=cache_dir,
                    mask_embed_path=mask_embed_path,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # H-3: Truncated lm_head without draft_vocab_ids MUST fail closed
            bad_lm_no_ids = td_p / "bad_lm_no_ids.npz"
            np.savez(bad_lm_no_ids, lm_head_bf16=tdc.f32_to_bf16_u16(lm_f32))
            with self.assertRaisesRegex(ValueError, "without `draft_vocab_ids`"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_no_dh,
                    traces=[trace_path],
                    tap_cache=cache_dir,
                    init_lm_head=bad_lm_no_ids,
                    mask_embed_path=mask_embed_path,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # H-3: Partial row alignment (matched < total) MUST fail closed
            bad_lm_partial = td_p / "bad_lm_partial.npz"
            np.savez(
                bad_lm_partial,
                lm_head_bf16=tdc.f32_to_bf16_u16(lm_f32[:24]),
                draft_vocab_ids=vocab.draft_vocab_ids[:24],
            )
            with self.assertRaisesRegex(ValueError, "row alignment incomplete"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_no_dh,
                    traces=[trace_path],
                    tap_cache=cache_dir,
                    init_lm_head=bad_lm_partial,
                    mask_embed_path=mask_embed_path,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # M-3: Mismatched trace fingerprint MUST fail closed
            other_trace = tdc.generate_synthetic_traces_jsonl(td_p / "other_traces.jsonl", n_per_domain=2, n_steps=16)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                ftd.finetune_dflash2(
                    family="flash_next",
                    mode="lora",
                    pretrained_jane=pre_jane,
                    traces=[other_trace],
                    tap_cache=cache_dir,
                    init_lm_head=lm_head_path,
                    mask_embed_path=mask_embed_path,
                    max_steps=2,
                    batch_size=4,
                    device_arg="cpu",
                    preload_gpu="off",
                )

            # H-2: Verbatim draft_head preservation from --pretrained-jane into --out-jane (0-bit exact!)
            out_jane = td_p / "ft_fn_preserved.jane"
            res = ftd.finetune_dflash2(
                family="flash_next",
                mode="lora",
                pretrained_jane=pre_jane,
                traces=[trace_path],
                tap_cache=cache_dir,
                init_lm_head=lm_head_path,
                mask_embed_path=mask_embed_path,
                max_steps=4,
                batch_size=4,
                eval_every=4,
                device_arg="cpu",
                preload_gpu="off",
                out_jane=out_jane,
            )
            self.assertEqual(
                res["exports"]["jane_export"]["draft_head"]["action"],
                "preserved_verbatim_from_pretrained_jane",
            )
            out_meta, out_entries = tdc.parse_jane_container(out_jane)
            out_raw = out_jane.read_bytes()
            self.assertTrue(out_meta["has_draft_head"])
            self.assertEqual(out_meta["draft_head_vocab_size"], 48)
            for k in ftd._DRAFT_HEAD_KEYS:
                got_b = out_raw[out_entries[k]["offset"] : out_entries[k]["offset"] + out_entries[k]["nbytes"]]
                self.assertEqual(got_b, pre_dh_bytes[k], f"draft_head tensor {k} was not preserved byte-for-byte!")

            # M-1: Shared tap_pool aliasing in _DFlash2GpuWindowDataset (zero duplicate tap_pool & zero duplicate anchor_taps)
            _, _, tap_map = tdc.load_tap_cache(cache_dir, expected_hidden_size=64, expected_n_taps=5)
            recs = tdc.load_trace_records([trace_path])
            ws = tdc.build_trace_windows(recs, vocab, k_steps=cfg.k_pred, stride=4)
            tdc.attach_tap_cache_to_windows(ws, tap_map)
            pidx = tdc.attach_prefix_taps_to_windows(ws, tap_map, 2)
            ds_tr = ftd._DFlash2GpuWindowDataset(ws[:8], torch.device("cpu"), tap_pool_u16=pidx.tap_pool_u16, ctx_taps_len=2)
            ds_va = ftd._DFlash2GpuWindowDataset(ws[8:12], torch.device("cpu"), shared_tap_pool=ds_tr.tap_pool, ctx_taps_len=2)
            self.assertIs(ds_va.tap_pool, ds_tr.tap_pool)
            self.assertIsNone(ds_tr.anchor_taps)
            self.assertIsNone(ds_va.anchor_taps)
            gathered = ds_va.gather(torch.tensor([0, 1], dtype=torch.long))
            self.assertEqual(tuple(gathered["anchor_taps"].shape), (2, 5, 64))
            self.assertEqual(tuple(gathered["prefix_taps"].shape), (2, 2, 5, 64))


if __name__ == "__main__":
    unittest.main()
