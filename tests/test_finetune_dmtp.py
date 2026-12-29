#!/usr/bin/env python3
"""Unit tests for `tools/finetune_dmtp.py` and the B300 `sm_103` SDPA / `next_reader` guards in `tools/train_drafter_colab.py`.

All tests run strictly on CPU (`device="cpu"`), never touching GPU 0.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import finetune_dmtp as ft
import pack_drafter_dmtp as pd
import pack_optc as po
import train_drafter_colab as tdc

REAL_QWEN4_DMTP_JANE = Path(r"C:\models\phylotic\qwen4-dmtp\qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane")


class TestB300GuardAndDequantCPU(unittest.TestCase):
    """Pure-Python / NumPy CPU tests that run even without PyTorch installed."""

    def test_train_drafter_colab_has_b300_cudnn_sdp_guard(self) -> None:
        src = (_TOOLS_DIR / "train_drafter_colab.py").read_text(encoding="utf-8")
        needle = (
            "torch.manual_seed(seed)\n"
            '        if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):\n'
            "            torch.backends.cuda.enable_cudnn_sdp(False)"
        )
        self.assertIn(needle, src, "Missing 2-line Blackwell B300 sm_103 cuDNN SDPA guard in train_drafter_colab.py")

    def test_dequant_int8_row_exact(self) -> None:
        rng = np.random.default_rng(7)
        w = (rng.standard_normal((16, 64)) * 0.25).astype(np.float32)
        sc = np.maximum(np.abs(w).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
        q8 = np.clip(np.rint(w / sc[:, None]), -127.0, 127.0).astype(np.int8)
        deq = ft.dequant_int8_row_to_f32(q8.tobytes(), sc.tobytes(), rows=16, cols=64)
        self.assertEqual(deq.shape, (16, 64))
        rel_err = np.linalg.norm(deq - w) / np.linalg.norm(w)
        self.assertLess(rel_err, 0.01)

    @unittest.skipUnless(REAL_QWEN4_DMTP_JANE.is_file(), "Local pretrained Qwen4 DMTP .jane not present")
    def test_real_qwen4_dmtp_jane_schema_and_norm_audit(self) -> None:
        magic = ft.read_optc_magic(REAL_QWEN4_DMTP_JANE)
        self.assertIn(magic, po.VALID_MAGICS)
        meta, entries = pd.read_optc_container(REAL_QWEN4_DMTP_JANE)

        self.assertEqual(meta["arch"], "optc_dmtp_v1")
        self.assertEqual(int(meta["hidden_size"]), 2048)
        self.assertEqual(int(meta["dmtp_num_layers"]), 5)
        self.assertEqual(int(meta["dmtp_n_taps"]), 5)
        self.assertEqual(int(meta["dmtp_head_dim"]), 256)
        self.assertEqual(int(meta["dmtp_rotary_dim"]), 64)
        self.assertEqual(int(meta["dmtp_num_q_heads"]), 16)
        self.assertEqual(int(meta["dmtp_num_kv_heads"]), 2)
        self.assertEqual(list(meta["target_layer_ids"]), [0, 10, 20, 30, 39])
        self.assertIs(meta["dmtp_conditioner_norm_zero_centered"], False)

        mtp_names = [k for k in entries if k.startswith("mtp.")]
        dmtp_names = [k for k in entries if k.startswith("dmtp.")]
        self.assertGreater(len(mtp_names), 0)
        self.assertGreater(len(dmtp_names), 0)
        self.assertIn("dmtp.draft_vocab_ids", entries)
        self.assertTrue("dmtp.draft_head.qlo" in entries or "dmtp.draft_head.weight" in entries)

        # Audit real norm payloads: zero-centered (1+w) norms are O(0.4..2.5), whereas
        # PLAIN `dmtp.conditioner.norm.weight` is small (~0.0075, NOT shifted by +1.0!).
        with REAL_QWEN4_DMTP_JANE.open("rb") as fh:
            def _read_f32(name: str) -> np.ndarray:
                e = entries[name]
                fh.seek(int(e["offset"]))
                return np.frombuffer(fh.read(int(e["nbytes"])), dtype=np.float32)

            hidden_n = _read_f32("dmtp.hidden_norm.weight")
            cond_n = _read_f32("dmtp.conditioner.norm.weight")
            q_n = _read_f32("dmtp.layers.0.self_attn.q_norm")
            k_n = _read_f32("dmtp.layers.0.self_attn.k_norm")
            self.assertGreater(float(hidden_n.mean()), 0.5)
            self.assertGreater(float(q_n.mean()), 0.5)
            self.assertGreater(float(k_n.mean()), 0.5)
            self.assertLess(abs(float(cond_n.mean())), 0.25)


@unittest.skipUnless(ft._HAS_TORCH, "PyTorch not installed in this Python interpreter")
class TestFinetuneDmtpTorchCPU(unittest.TestCase):
    """Comprehensive CPU-only PyTorch tests for `Qwen4DmtpDrafter`, loaders, safety guards, LoRA, full FT, and `.jane` repack."""

    def test_frozen_teacher_tap_extractor_rejects_next_reader(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            tdc.FrozenTeacherTapExtractor(object(), [0, 10, 19, 29, 39], tap_mode="next_reader")
        self.assertIn("next_reader", str(ctx.exception))

    def test_hyper_connection_exact_math(self) -> None:
        torch = ft.torch
        torch.manual_seed(11)
        H, R = 32, 16
        hc = ft.DmtpHyperConnection(H, R, has_inj=True, eps=1e-6)
        with torch.no_grad():
            hc.gamma.copy_(torch.randn(4, H) * 0.2 + 1.0)
            hc.w_down.weight.copy_(torch.randn(R, 4 * H) * 0.05)
            hc.w_up.weight.copy_(torch.randn(4 * H, R) * 0.05)
            assert hc.w_inj is not None
            hc.w_inj.weight.copy_(torch.randn(4, 4 * H) * 0.05)

        S = torch.randn(2, 4, 4, H)
        y, inj = hc(S)
        assert inj is not None

        # Independent reference matching `hc_fused_bf16.cuh` & `drafter_dmtp.hpp`
        inv_rms = torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_norm = S * inv_rms * hc.gamma.view(1, 1, 4, H)
        x_flat = x_norm.reshape(2, 4, 4 * H)
        m_down = torch.nn.functional.silu(0.25 * (x_flat @ hc.w_down.weight.T))
        gate = (m_down @ hc.w_up.weight.T).view(2, 4, 4, H)
        y_ref = 0.25 * (x_norm * torch.sigmoid(gate)).sum(dim=-2)
        inj_ref = 0.25 * (x_flat @ hc.w_inj.weight.T)

        self.assertLess(float((y - y_ref).abs().max().item()), 1e-6)
        self.assertLess(float((inj - inj_ref).abs().max().item()), 1e-6)

        sub = torch.randn(2, 4, H)
        S_next = hc.combine(S, sub, inj)
        S_ref = S + sub.unsqueeze(-2) * (2.0 * torch.sigmoid(inj)).unsqueeze(-1)
        self.assertLess(float((S_next - S_ref).abs().max().item()), 1e-6)

    def test_dynamic_conv_and_partial_neox_rope_exact_math(self) -> None:
        torch = ft.torch
        torch.manual_seed(13)
        H = 32
        conv = ft.DmtpDynamicConv(H, kernel_size=2, group_size=16)
        with torch.no_grad():
            conv.base_kernel.copy_(torch.randn(4, H) * 0.2)
            conv.kernel_projection.weight.copy_(torch.randn(4 * (H // 16), H) * 0.1)

        x = torch.randn(1, 5, H)
        proj = conv.project(x)  # [1, 5, 4, 2]
        prep = conv.prepare(x, proj)

        d0_s0 = proj[0, 0, 0].repeat_interleave(16)
        ref_s0 = (conv.base_kernel[0] + d0_s0) * x[0, 0]
        self.assertLess(float((prep[0, 0] - ref_s0).abs().max().item()), 1e-6)

        d0_s2 = proj[0, 2, 0].repeat_interleave(16)
        d1_s2 = proj[0, 2, 1].repeat_interleave(16)
        ref_s2 = (conv.base_kernel[0] + d0_s2) * x[0, 2] + (conv.base_kernel[1] + d1_s2) * x[0, 1]
        self.assertLess(float((prep[0, 2] - ref_s2).abs().max().item()), 1e-6)

        huge = torch.full((1, 3, H), 1e5)
        fin_clipped = conv.finish(huge, proj[:, :3], clip=1000.0)
        self.assertLessEqual(float(fin_clipped.abs().max().item()), 1000.0)

        q = torch.randn(1, 2, 4, 32)
        pos = torch.arange(10, 14, dtype=torch.long)
        q_rot = ft.apply_partial_neox_rope(q, pos, rotary_dim=8, theta=1e7)
        self.assertTrue(torch.equal(q[..., 8:], q_rot[..., 8:]), "Unrotated tail dims must be bit-identical!")
        self.assertGreater(float((q[..., :8] - q_rot[..., :8]).abs().max().item()), 1e-3)
        self.assertLess(
            float((q[..., :8].norm(dim=-1) - q_rot[..., :8].norm(dim=-1)).abs().max().item()),
            1e-5,
        )

    def test_swa_window_exact_lookback_minus_one(self) -> None:
        torch = ft.torch
        torch.manual_seed(17)
        # SWA window=4 with P=6 prefix keys and B_blk=2:
        # Query at pos P=6 must see keys {3, 4, 5, 6, 7} (my_lo = 6 - (4-1) = 3), NOT key 2!
        layer = ft.DmtpLayer(
            hidden_size=32,
            hc_lowrank=16,
            num_q_heads=2,
            num_kv_heads=2,
            head_dim=16,
            rotary_dim=8,
            intermediate_size=16,
            rope_theta=1e7,
            swa_window=4,
            is_full_attn=False,
        )
        layer.eval()
        S = torch.randn(1, 2, 4, 32)
        ctx_k = torch.randn(1, 2, 6, 16)
        ctx_v_a = torch.randn(1, 2, 6, 16)
        ctx_v_b = ctx_v_a.clone()
        ctx_v_b[:, :, 2, :] += 1000.0  # Key 2 is outside `q_pos - 3 = 3` for BOTH q_pos=6 and q_pos=7!
        ctx_v_c = ctx_v_a.clone()
        ctx_v_c[:, :, 3, :] += 1000.0  # Key 3 IS inside `q_pos - 3 = 3` for q_pos=6!
        with torch.no_grad():
            y_a = layer(S, ctx_k, ctx_v_a)
            y_b = layer(S, ctx_k, ctx_v_b)
            y_c = layer(S, ctx_k, ctx_v_c)
        self.assertLess(float((y_a - y_b).abs().max().item()), 1e-6, "Key at q_pos - swa_window must be masked out!")
        self.assertGreater(float((y_a - y_c).abs().max().item()), 1e-2, "Key at q_pos - (swa_window - 1) must be visible!")

    def test_conditioner_zero_delta_guard_and_fail_closed_train_conditioner(self) -> None:
        torch = ft.torch
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_jane = td_p / "base.jane"
            trace_file = tdc.generate_synthetic_traces_jsonl(td_p / "traces.jsonl", n_per_domain=2, n_steps=16)
            ft.build_synthetic_dmtp_jane(base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=2, block_size=8)
            meta, weights, _ = ft.load_dmtp_from_jane(base_jane, load_selector_codebooks=False)

            model = ft.Qwen4DmtpDrafter(meta, total_vocab_size=64, draft_vocab_size=64, mode="full")
            model.load_dmtp_weights_f32(weights, strict=True)
            model.eval()
            a_tok = torch.tensor([1, 2])
            t1_tok = torch.tensor([3, 4])
            taps = torch.randn(2, 5, 64)

            with torch.no_grad():
                y_no_hmtp_a = model(a_tok, t1_tok, anchor_taps=taps, h_mtp=None, block_size=8)
                model.conditioner.proj.weight.add_(5.0)
                y_no_hmtp_b = model(a_tok, t1_tok, anchor_taps=taps, h_mtp=None, block_size=8)
                y_with_hmtp = model(a_tok, t1_tok, anchor_taps=taps, h_mtp=torch.randn(2, 64), block_size=8)
            self.assertTrue(
                torch.equal(y_no_hmtp_a, y_no_hmtp_b),
                "When h_mtp is None, conditioner MUST NOT run (exact zero-delta guard)!",
            )
            self.assertGreater(float((y_no_hmtp_b - y_with_hmtp).abs().max().item()), 1e-3)

            # `--train-conditioner` must fail closed without cached `d_h_mtp_`
            with self.assertRaises(ValueError) as ctx:
                ft.finetune_dmtp(
                    pretrained_jane=base_jane,
                    trace_inputs=[trace_file],
                    out_jane=td_p / "out.jane",
                    work_dir=td_p / "wk",
                    train_conditioner=True,
                    allow_synthetic_mask_embed=True,
                    allow_synthetic_lm_head=True,
                    device_arg="cpu",
                    steps=2,
                )
            self.assertIn("d_h_mtp_", str(ctx.exception))

    def test_mask_embed_and_lm_head_fail_closed_invariants(self) -> None:
        torch = ft.torch
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_jane = td_p / "base.jane"
            fixture = ft.build_synthetic_dmtp_jane(base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=2, block_size=8)
            meta, weights, _ = ft.load_dmtp_from_jane(base_jane, load_selector_codebooks=False)
            model = ft.Qwen4DmtpDrafter(meta, total_vocab_size=64, draft_vocab_size=64, mode="lora", lora_rank=4)
            model.load_dmtp_weights_f32(weights, strict=True)

            # 1) Missing mask embeds MUST fail closed unless allow_synthetic_mask_embed=True
            emb_u16 = tdc.f32_to_bf16_u16(np.zeros((64, 64), dtype=np.float32))
            with self.assertRaises(ValueError):
                model.bind_frozen_embeddings(
                    emb_u16,
                    local_to_target_id=np.arange(64, dtype=np.int32),
                    required_mask_slots=6,
                    allow_synthetic_mask_embed=False,
                )

            # 2) Valid `--mask-embed` binds exact rows and freezes mask_embeddings
            mask_base = int(meta["dmtp_mask_token_id"])
            mask_tids = np.arange(mask_base + 1, mask_base + 7, dtype=np.int32)
            mask_f32 = np.arange(6 * 64, dtype=np.float32).reshape(6, 64) * 0.01
            rep = model.bind_frozen_embeddings(
                emb_u16,
                mask_embed_u16=tdc.f32_to_bf16_u16(mask_f32),
                mask_embed_token_ids=mask_tids,
                required_mask_slots=6,
            )
            self.assertEqual(rep["bound_mask_tokens"], 6)
            self.assertFalse(model.mask_embeddings.weight.requires_grad)
            self.assertLess(
                float((model.mask_embeddings.weight[:6].cpu() - torch.from_numpy(mask_f32)).abs().max().item()),
                0.02,
            )

            # 3) Truncated lm_head without draft_vocab_ids MUST fail closed (H-3)
            bad_npy = td_p / "bad_lm_head.npy"
            np.save(bad_npy, np.zeros((64, 64), dtype=np.float32))
            with self.assertRaises(ValueError):
                model.bind_frozen_lm_head(
                    draft_vocab_ids=fixture["draft_vocab_ids"],
                    init_lm_head=bad_npy,
                )

            # 4) Partial lm_head match MUST fail closed unless allow_synthetic_lm_head=True
            partial_npz = td_p / "partial_lm_head.npz"
            np.savez(
                partial_npz,
                lm_head_bf16=tdc.f32_to_bf16_u16(fixture["draft_head_w"][:32]),
                draft_vocab_ids=fixture["draft_vocab_ids"][:32],
            )
            with self.assertRaises(ValueError):
                model.bind_frozen_lm_head(
                    draft_vocab_ids=fixture["draft_vocab_ids"],
                    init_lm_head=partial_npz,
                )

            # 5) export_dmtp_jane refuses verbatim draft_head preservation on vocab mismatch (H-2)
            with self.assertRaises(ValueError):
                ft.export_dmtp_jane(
                    model.export_dmtp_weights_f32(include_selector_codebooks=False),
                    td_p / "mismatch.jane",
                    metadata=meta,
                    pretrained_jane=base_jane,
                    draft_vocab_ids=fixture["draft_vocab_ids"] + 1,
                    repack_draft_head=False,
                )

    def test_selector_oov_pred_masking(self) -> None:
        torch = ft.torch
        torch.manual_seed(29)
        with tempfile.TemporaryDirectory() as td:
            base_jane = Path(td) / "base.jane"
            ft.build_synthetic_dmtp_jane(base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=1, block_size=8)
            meta, weights, _ = ft.load_dmtp_from_jane(base_jane, load_selector_codebooks=True)
            model = ft.Qwen4DmtpDrafter(
                meta, total_vocab_size=65, draft_vocab_size=64, mode="full",
                polish_selector=True, allocate_selector_codebooks=True,
            )
            model.load_dmtp_weights_f32(weights, strict=True)
            model.configure_trainability(mode="full", polish_selector=True)

            # Local token 64 maps to target_id = -1 (unbound OOV!)
            local_to_target_t = torch.arange(65, dtype=torch.long)
            local_to_target_t[64] = -1
            draft_vocab_t = torch.arange(64, dtype=torch.long)

            logits = torch.zeros((1, 2, 64))
            logits[0, 0, 5] = 10.0
            logits[0, 1, 6] = 10.0
            scored_h = torch.randn((1, 2, 64))
            pred_local_ids = torch.tensor([[64, 64]], dtype=torch.long)  # ALL -1 OOV predecessors!
            tgt_ids = torch.tensor([[[5], [6]]], dtype=torch.long)
            tgt_probs = torch.ones((1, 2, 1), dtype=torch.float32)

            loss = ft._compute_selector_polish_loss(
                model, logits, scored_h, pred_local_ids, tgt_ids, tgt_probs, local_to_target_t, draft_vocab_t
            )
            self.assertEqual(float(loss.item()), 0.0)
            loss.backward()
            assert model.selector.predecessor_codebook is not None
            grad = model.selector.predecessor_codebook.grad
            if grad is not None:
                self.assertEqual(float(grad[0].abs().max().item()), 0.0, "predecessor_codebook[0] must get 0 grad for -1 OOV!")

    def test_hf_dir_loader_norm_conventions_1_plus_w_vs_plain_w(self) -> None:
        torch = ft.torch
        from safetensors.torch import save_file

        H, R_hc, D, Hq, Hkv, I, R_cond, R_sel, V = 64, 16, 32, 4, 2, 32, 16, 16, 128
        G = H // 16
        with tempfile.TemporaryDirectory() as td:
            dmtp_dir = Path(td)
            sd: dict[str, ft.torch.Tensor] = {
                "fc.weight": (torch.randn(H, 5 * H) * 0.03).bfloat16(),
                "hidden_norm.weight": torch.full((H,), 0.25, dtype=torch.bfloat16),               # 1+w -> 1.25
                "hc_mixer.hc_norm.weight": torch.full((4 * H,), 0.10, dtype=torch.bfloat16),      # 1+w -> 1.10
                "hc_mixer.input_mix_weight_down.weight": (torch.randn(R_hc, 4 * H) * 0.03).bfloat16(),
                "hc_mixer.input_mix_weight_up.weight": (torch.randn(4 * H, R_hc) * 0.03).bfloat16(),
                "mtp_prefix_conditioner.norm.weight": torch.full((H,), 0.03, dtype=torch.bfloat16),  # PLAIN w -> 0.03!
                "mtp_prefix_conditioner.down_proj.weight": (torch.randn(R_cond, H) * 0.03).bfloat16(),
                "mtp_prefix_conditioner.proj.weight": (torch.randn(H, R_cond) * 0.03).bfloat16(),
                "candidate_selector.hidden_projection.weight": (torch.randn(R_sel, H) * 0.03).bfloat16(),
                "candidate_selector.predecessor_codebook": (torch.randn(V, R_sel) * 0.03).bfloat16(),
                "candidate_selector.successor_codebook": (torch.randn(V, R_sel) * 0.03).bfloat16(),
                "layers.0.attn_hc.hc_norm.weight": torch.full((4 * H,), -0.20, dtype=torch.bfloat16),  # 1+w -> 0.80
                "layers.0.attn_hc.input_mix_weight_down.weight": (torch.randn(R_hc, 4 * H) * 0.03).bfloat16(),
                "layers.0.attn_hc.input_mix_weight_up.weight": (torch.randn(4 * H, R_hc) * 0.03).bfloat16(),
                "layers.0.attn_hc.block_inject_weight.weight": (torch.randn(4, 4 * H) * 0.02).bfloat16(),
                "layers.0.mlp_hc.hc_norm.weight": torch.full((4 * H,), 0.05, dtype=torch.bfloat16),    # 1+w -> 1.05
                "layers.0.mlp_hc.input_mix_weight_down.weight": (torch.randn(R_hc, 4 * H) * 0.03).bfloat16(),
                "layers.0.mlp_hc.input_mix_weight_up.weight": (torch.randn(4 * H, R_hc) * 0.03).bfloat16(),
                "layers.0.mlp_hc.block_inject_weight.weight": (torch.randn(4, 4 * H) * 0.02).bfloat16(),
                "layers.0.attention_conv.base_kernel": torch.zeros(2, 2, H, dtype=torch.bfloat16),
                "layers.0.attention_conv.kernel_projection.weight": (torch.randn(4 * G, H) * 0.03).bfloat16(),
                "layers.0.mlp_conv.base_kernel": torch.zeros(2, 2, H, dtype=torch.bfloat16),
                "layers.0.mlp_conv.kernel_projection.weight": (torch.randn(4 * G, H) * 0.03).bfloat16(),
                "layers.0.self_attn.q_proj.weight": (torch.randn(Hq * D, H) * 0.03).bfloat16(),
                "layers.0.self_attn.output_gate_proj.weight": (torch.randn(Hq * D, H) * 0.03).bfloat16(),
                "layers.0.self_attn.k_proj.weight": (torch.randn(Hkv * D, H) * 0.03).bfloat16(),
                "layers.0.self_attn.v_proj.weight": (torch.randn(Hkv * D, H) * 0.03).bfloat16(),
                "layers.0.self_attn.q_norm.weight": torch.full((D,), 0.15, dtype=torch.bfloat16),      # 1+w -> 1.15
                "layers.0.self_attn.k_norm.weight": torch.full((D,), -0.10, dtype=torch.bfloat16),     # 1+w -> 0.90
                "layers.0.self_attn.o_proj.weight": (torch.randn(H, Hq * D) * 0.03).bfloat16(),
                "layers.0.mlp.gate_proj.weight": (torch.randn(I, H) * 0.03).bfloat16(),
                "layers.0.mlp.up_proj.weight": (torch.randn(I, H) * 0.03).bfloat16(),
                "layers.0.mlp.down_proj.weight": (torch.randn(H, I) * 0.03).bfloat16(),
            }
            save_file(sd, str(dmtp_dir / "model.safetensors"))
            (dmtp_dir / "config.json").write_text(
                json.dumps({"hidden_size": H, "rms_norm_eps": 1e-6, "rope_theta": 1e7, "dflash_config": {"block_size": 8}}),
                encoding="utf-8",
            )

            meta, weights, _ = ft.load_dmtp_from_hf_dir(dmtp_dir)
            self.assertIs(meta["dmtp_conditioner_norm_zero_centered"], False)
            self.assertAlmostEqual(float(weights["dmtp.hidden_norm.weight"].mean()), 1.25, places=2)
            self.assertAlmostEqual(float(weights["dmtp.hc_mixer.gamma"].mean()), 1.10, places=2)
            self.assertAlmostEqual(float(weights["dmtp.layers.0.attn_hc.gamma"].mean()), 0.80, places=2)
            self.assertAlmostEqual(float(weights["dmtp.layers.0.mlp_hc.gamma"].mean()), 1.05, places=2)
            self.assertAlmostEqual(float(weights["dmtp.layers.0.self_attn.q_norm"].mean()), 1.15, places=2)
            self.assertAlmostEqual(float(weights["dmtp.layers.0.self_attn.k_norm"].mean()), 0.90, places=2)
            self.assertAlmostEqual(float(weights["dmtp.conditioner.norm.weight"].mean()), 0.03, places=3)

            model = ft.Qwen4DmtpDrafter(meta, total_vocab_size=V, draft_vocab_size=64, mode="full")
            model.load_dmtp_weights_f32(weights, strict=True)
            self.assertFalse(model.conditioner.norm.zero_centered)
            self.assertTrue(model.hidden_norm.zero_centered)

    def test_adamw_param_groups_and_frozen_lm_head_invariants(self) -> None:
        torch = ft.torch
        with tempfile.TemporaryDirectory() as td:
            base_jane = Path(td) / "base.jane"
            ft.build_synthetic_dmtp_jane(base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=2, block_size=8)
            meta, weights, _ = ft.load_dmtp_from_jane(base_jane, load_selector_codebooks=False)

            model = ft.Qwen4DmtpDrafter(meta, total_vocab_size=64, draft_vocab_size=64, mode="full")
            model.load_dmtp_weights_f32(weights, strict=True)
            model.configure_trainability(mode="full")

            # Hard invariants: lm_head, embed_tokens, mask_embeddings, and conditioner (default) are all frozen!
            self.assertFalse(model.lm_head.weight.requires_grad)
            self.assertFalse(model.embed_tokens.weight.requires_grad)
            self.assertFalse(model.mask_embeddings.weight.requires_grad)
            self.assertFalse(model.conditioner.norm.weight.requires_grad)

            groups = model.build_adamw_param_groups(weight_decay=0.01)
            by_name = {g["group_name"]: g for g in groups}
            self.assertEqual(by_name["no_decay"]["weight_decay"], 0.0)
            self.assertAlmostEqual(by_name["decay"]["weight_decay"], 0.01)

            no_decay_ids = {id(p) for p in by_name["no_decay"]["params"]}
            self.assertIn(id(model.hidden_norm.weight), no_decay_ids)
            self.assertIn(id(model.hc_mixer.gamma), no_decay_ids)
            self.assertIn(id(model.layers[0].attn_hc.gamma), no_decay_ids)
            self.assertIn(id(model.layers[0].q_norm.weight), no_decay_ids)
            self.assertIn(id(model.layers[0].k_norm.weight), no_decay_ids)
            self.assertIn(id(model.layers[0].attention_conv.base_kernel), no_decay_ids)

            decay_ids = {id(p) for p in by_name["decay"]["params"]}
            self.assertIn(id(model.fc.weight), decay_ids)
            self.assertIn(id(model.layers[0].qkvg.weight), decay_ids)
            self.assertIn(id(model.layers[0].o_proj.weight), decay_ids)

            lm_before = model.lm_head.weight.detach().clone()
            opt = torch.optim.AdamW(groups, lr=1e-2)
            logits = model(
                torch.tensor([1, 2]),
                torch.tensor([3, 4]),
                anchor_taps=torch.randn(2, 5, 64),
                block_size=8,
            )
            logits.pow(2).mean().backward()
            opt.step()
            self.assertTrue(torch.equal(lm_before, model.lm_head.weight))

    def test_end_to_end_tap_cache_guards_lora_full_selector_and_jane_roundtrip(self) -> None:
        torch = ft.torch
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_jane = td_p / "base_dmtp.jane"
            trace_file = tdc.generate_synthetic_traces_jsonl(td_p / "traces.jsonl", n_per_domain=4, n_steps=20)
            fixture = ft.build_synthetic_dmtp_jane(
                base_jane, H=64, R_hc=16, V_full=128, V_draft=64, n_layers=2, block_size=8
            )

            records = tdc.load_trace_records([trace_file])
            vocab = tdc.VocabTable.from_traces(records, draft_vocab_size=64)
            wins = tdc.build_trace_windows(records, vocab=vocab, k_steps=7, ctx_len=8, max_oov=0, stride=4)

            tap_dir = td_p / "tap_cache_qwen4"
            tap_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(99)
            emb_u16 = tdc.f32_to_bf16_u16((rng.standard_normal((vocab.total_vocab_size, 64)) * 0.1).astype(np.float32))
            emb_file = tap_dir / "embed_tokens_bf16.npz"
            np.savez(emb_file, embed_tokens_bf16=emb_u16)

            keys = np.asarray([[w.record_idx, w.start_pos] for w in wins], dtype=np.int64)
            taps_u16 = tdc.f32_to_bf16_u16((rng.standard_normal((len(wins), 5, 64)) * 0.2).astype(np.float32))
            shard_file = tap_dir / "tap_shard_0000.npz"
            np.savez(shard_file, window_keys=keys, anchor_taps_bf16=taps_u16)

            manifest = {
                "schema_version": 1,
                "teacher_model_id": "synth:qwen4",
                "target_family": "qwen4",
                "trace_fingerprint": tdc._compute_trace_fingerprint([trace_file]),
                "hidden_size": 64,
                "n_taps": 5,
                "tap_layers": [19, 24, 29, 34, 39],
                "tap_mode": "attn_gr",
                "tap_payload": "taps_only",
                "dtype": "bfloat16_uint16",
                "window_stride": 4,
                "eagle3_ctx_len": 0,
                "k_steps": 7,
                "total_windows": len(wins),
                "embed_tokens_file": emb_file.name,
                "embed_tokens_sha256": tdc.sha256_file(emb_file),
                "vocab": vocab.to_dict(),
                "shards": [
                    {
                        "filename": shard_file.name,
                        "sha256": tdc.sha256_file(shard_file),
                        "n_windows": len(wins),
                    }
                ],
            }
            (tap_dir / "tap_cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            lm_npz = td_p / "qwen4_lm_head.npz"
            np.savez(
                lm_npz,
                lm_head_bf16=tdc.f32_to_bf16_u16(fixture["draft_head_w"]),
                draft_vocab_ids=vocab.draft_vocab_ids,
            )
            mask_base = int(fixture["meta"]["dmtp_mask_token_id"])
            mask_npz = td_p / "qwen4_mask_embed_bf16.npz"
            np.savez(
                mask_npz,
                mask_embed_bf16=tdc.f32_to_bf16_u16((rng.standard_normal((14, 64)) * 0.05).astype(np.float32)),
                mask_token_ids=np.arange(mask_base + 1, mask_base + 15, dtype=np.int32),
            )

            # Guard A (#220 #4): tap_layers mismatch ([19,24,29,34,39] vs [0,10,20,30,39]) MUST fail without --allow-retap-layers!
            with self.assertRaises(ValueError):
                ft.finetune_dmtp(
                    pretrained_jane=base_jane,
                    trace_inputs=[trace_file],
                    tap_cache=tap_dir,
                    require_real_taps=True,
                    init_lm_head=lm_npz,
                    mask_embed=mask_npz,
                    out_jane=td_p / "fail_retap.jane",
                    work_dir=td_p / "wk_fail",
                    ctx_taps=0,
                    window_stride=4,
                    steps=2,
                    device_arg="cpu",
                )

            # Guard B (H-4 / #220 #3): ctx_taps > 0 on sparse stride=4 cache MUST fail closed!
            with self.assertRaises(ValueError) as ctx_rope:
                ft.finetune_dmtp(
                    pretrained_jane=base_jane,
                    trace_inputs=[trace_file],
                    tap_cache=tap_dir,
                    require_real_taps=True,
                    allow_retap_layers=True,
                    init_lm_head=lm_npz,
                    mask_embed=mask_npz,
                    out_jane=td_p / "fail_rope.jane",
                    work_dir=td_p / "wk_fail2",
                    ctx_taps=4,
                    window_stride=4,
                    steps=2,
                    device_arg="cpu",
                )
            self.assertIn("sparse tap_cache", str(ctx_rope.exception))

            # Capture exact passthrough bytes before fine-tuning
            _, base_entries = pd.read_optc_container(base_jane)
            mtp_bytes = {}
            head_bytes = {}
            cond_bytes = {}
            with base_jane.open("rb") as fh:
                for k, e in base_entries.items():
                    fh.seek(int(e["offset"]))
                    if k.startswith("mtp."):
                        mtp_bytes[k] = fh.read(int(e["nbytes"]))
                    elif k.startswith("dmtp.draft_head.") or k == "dmtp.draft_vocab_ids":
                        head_bytes[k] = fh.read(int(e["nbytes"]))
                    elif k.startswith("dmtp.conditioner."):
                        cond_bytes[k] = fh.read(int(e["nbytes"]))

            # 1) LoRA fine-tune with real tap cache + allow_retap_layers=True + ctx_taps=0 + --mask-embed
            out_lora = td_p / "ft_lora.jane"
            res_lora = ft.finetune_dmtp(
                pretrained_jane=base_jane,
                trace_inputs=[trace_file],
                tap_cache=tap_dir,
                require_real_taps=True,
                allow_retap_layers=True,
                init_lm_head=lm_npz,
                mask_embed=mask_npz,
                out_jane=out_lora,
                work_dir=td_p / "wk_lora",
                mode="lora",
                lora_rank=8,
                lora_alpha=16.0,
                block_size=8,
                ctx_taps=0,
                window_stride=4,
                steps=12,
                batch_size=8,
                lr=1.5e-2,
                warmup_steps=2,
                eval_every=6,
                save_every=0,
                device_arg="cpu",
                seed=123,
            )
            self.assertLess(res_lora["final_loss"], res_lora["initial_loss"])
            self.assertEqual(res_lora["contract"]["target_layer_ids"], [19, 24, 29, 34, 39])
            self.assertEqual(res_lora["export_report"]["preserved_mtp_tensors"], len(mtp_bytes))
            self.assertEqual(res_lora["export_report"]["preserved_draft_head_tensors"], len(head_bytes))
            self.assertEqual(res_lora["export_report"]["preserved_conditioner_tensors"], len(cond_bytes))

            _, out_entries = pd.read_optc_container(out_lora)
            with out_lora.open("rb") as fh:
                for k, expected in {**mtp_bytes, **head_bytes, **cond_bytes}.items():
                    fh.seek(int(out_entries[k]["offset"]))
                    self.assertEqual(fh.read(int(out_entries[k]["nbytes"])), expected, f"{k} bytes changed!")

            # 2) Full fine-tune + `--polish-selector`
            out_sel = td_p / "ft_full_sel.jane"
            res_sel = ft.finetune_dmtp(
                pretrained_jane=base_jane,
                trace_inputs=[trace_file],
                tap_cache=tap_dir,
                require_real_taps=True,
                allow_retap_layers=True,
                init_lm_head=lm_npz,
                mask_embed=mask_npz,
                out_jane=out_sel,
                work_dir=td_p / "wk_sel",
                mode="full",
                polish_selector=True,
                selector_loss_weight=0.1,
                block_size=8,
                ctx_taps=0,
                window_stride=4,
                steps=10,
                batch_size=8,
                lr=5e-3,
                warmup_steps=2,
                eval_every=5,
                save_every=0,
                device_arg="cpu",
                seed=124,
            )
            self.assertLess(res_sel["final_loss"], res_sel["initial_loss"])
            self.assertEqual(res_sel["export_report"]["preserved_selector_tensors"], 0)
            self.assertEqual(res_sel["export_report"]["preserved_mtp_tensors"], len(mtp_bytes))

    def test_shared_tap_pool_dataset_no_duplication(self) -> None:
        torch = ft.torch
        rng = np.random.default_rng(5)
        pool_u16 = tdc.f32_to_bf16_u16(rng.standard_normal((10, 5, 32)).astype(np.float32))
        shared_pool = tdc._u16_np_to_torch_bf16(pool_u16, torch.device("cpu"))
        wins = [
            tdc.TraceWindow(
                ctx_ids=[0],
                step_in_ids=[1, 2, 3],
                target_tok_ids=[2, 3, 4],
                target_top_ids=[[2], [3], [4]],
                target_top_probs=[[1.0], [1.0], [1.0]],
                oov_ids=[],
                domain="general",
                context_band="2k_8k",
                temperature=0.0,
                record_idx=0,
                start_pos=i,
                anchor_taps_u16=pool_u16[i],
                prefix_tap_indices=[-1, i],
            )
            for i in range(6)
        ]
        ds_tr = ft._DmtpGpuWindowDataset(wins[:4], torch.device("cpu"), has_real_taps=True, shared_tap_pool=shared_pool, ctx_taps=2)
        ds_va = ft._DmtpGpuWindowDataset(wins[4:], torch.device("cpu"), has_real_taps=True, shared_tap_pool=shared_pool, ctx_taps=2)
        self.assertIs(ds_tr.tap_pool, ds_va.tap_pool)
        self.assertIsNone(ds_tr.anchor_taps)
        self.assertIsNone(ds_va.anchor_taps)
        b = ds_tr.gather(torch.tensor([0, 1], dtype=torch.long))
        self.assertEqual(tuple(b["prefix_taps"].shape), (2, 2, 5, 32))
        self.assertEqual(tuple(b["anchor_taps"].shape), (2, 5, 32))


if __name__ == "__main__":
    unittest.main()
