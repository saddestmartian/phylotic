#!/usr/bin/env python3
"""Phylotic Universal Auto-Detecting `.jane` Converter (`tools/convert_auto.py`).

Unifies all Phylotic packer scripts in `tools/pack_*.py` behind a single
deterministic, fail-closed auto-detecting CLI with zero packer logic duplication:

  Target Models (6 families):
    - `qwen4_mdd`            -> `tools/pack_jane.py` (Qwen4-35B-A3B BF16/NVFP4/FP8 + `.jane` optimize)
    - `dense_hybrid`         -> `tools/pack_muse_jane.py` (Muse-Glimmer-1.5-30B ModelOpt NVFP4 / BF16)
    - `nemochonk_latent_moe` -> `tools/pack_nemochonk_exl3_jane.py` (Mistral 5 Nano 95B EXL3 mul1)
    - `flash_next_exl3`      -> `tools/pack_flash_next_exl3_jane.py` (Qwen 3.8 Flash-Next 125B EXL3 mul1 + ng3 PLE)
    - `inkling2_loop`        -> `tools/pack_inkling2_jane.py` (Inkling-2-Mini Looped MoE native NVFP4/MXFP8/FP8)
    - `afmoe`                -> `tools/pack_afmoe_jane.py` (Arcee AFMoE Neo-Lite / Trinity-Large -> .jane + .opme)
    - `minimax_m2`           -> `tools/pack_minimax_m2_jane.py` (MiniMax-M2.7 228.7B-A10B -> .jane + .opme)

  Speculative Drafters (5 families):
    - `dmtp`                 -> `tools/pack_drafter_dmtp.py` (Qwen4 MTP-T1 + 5L DMTP)
    - `muse_dflash2`         -> `tools/pack_muse_dflash2.py` (Muse DFlash-2)
    - `nemochonk_dflash2`    -> `tools/pack_nemochonk_dflash2.py` (Mistral 5 Nano DFlash-2)
    - `flash_next_dflash2`   -> `tools/pack_flash_next_dflash2.py` (Qwen 3.8 Flash-Next DFlash-2)
    - `inkling2_dspark`      -> `tools/pack_inkling2_dspark.py` (Inkling-2-Mini 3L DSpark Markov drafter)

  Auxiliary Artifacts (3 families):
    - `ple_df11`             -> `tools/pack_ple_df11.py` (Qwen4 Layer-1 FP8 PLE -> `OPDF11v1`)
    - `vocab_block_v1`       -> `tools/pack_vocab_block_v1.py` (lossless BF16 `embed_tokens` -> `VBLKv001`)
    - `vision_section`       -> `tools/pack_vision_jane.py` (Muse/SigLIP, Pixtral, Qwen-VL ViT -> `JANEv001`)

Usage:
  python tools/convert_auto.py --auto <input_dir_or_file> --out <output_path> \\
      [--family <override>] [--format <fmt>] [--dry-run] [--json] \\
      [--verify] [--emit-sha256] [-- <extra packer args>]

  # Subcommand compatibility:
  python tools/convert_auto.py convert --auto <input_dir_or_file> --out <output_path> ...

  # Standalone artifact verification (+ optional SHA-256 / manifest emission):
  python tools/convert_auto.py --verify --out <artifact_path> [--emit-sha256] [--json]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent

# Container / binary format magics & struct layouts
JANE_MAGIC = b"JANEv001"
OPTC_MAGIC = b"OPTCv001"
VALID_JANE_MAGICS = (JANE_MAGIC, OPTC_MAGIC)
JANE_HDR_FMT = "<8sIIQQQQQ"
JANE_HDR_SIZE = struct.calcsize(JANE_HDR_FMT)  # 56 bytes
JANE_ENT_FMT = "<128sBBH4IQQQ"
JANE_ENT_SIZE = struct.calcsize(JANE_ENT_FMT)  # 172 bytes

OPDF11_MAGIC = b"OPDF11v1"
OPDF11_HDR_FMT = "<8sIIIIQQQif3q16q16q16BQQQQQQQQQQ80s"
OPDF11_HDR_SIZE = struct.calcsize(OPDF11_HDR_FMT)  # 512 bytes
OPDF11_PRE_CRC_SIZE = 424

OPNG3_MAGIC = b"OPNG3v01"
OPNG3_HDR_FMT = "<8s8I2i6Q3q16q16qQ128s"
OPNG3_HDR_SIZE = struct.calcsize(OPNG3_HDR_FMT)  # 512 bytes
OPNG3_PRE_CRC_SIZE = 376
MUL1_CODEBOOK_MAGIC = 0x83DCD12D
SECTOR_ALIGN = 4096

VBLK_MAGIC = b"VBLKv001"
VBLK_VERSION = 1
VBLK_CHUNK_ELEMS = 64
VBLK_LUT_BYTES = 2048 * 2  # 4096 bytes
# <8s magic, 4x uint32 (ver, V, H, chunk_elems), 11x uint64 (5x offset/bytes + total_bytes), uint64 crc, 8s pad
VBLK_PRE_CRC_FMT = "<8sIIII11Q"
VBLK_PRE_CRC_SIZE = struct.calcsize(VBLK_PRE_CRC_FMT)  # 112 bytes
VBLK_HDR_FMT = "<8sIIII11QQ8s"
VBLK_HDR_SIZE = struct.calcsize(VBLK_HDR_FMT)  # 128 bytes
assert VBLK_PRE_CRC_SIZE == 112 and VBLK_HDR_SIZE == 128

_UNSUPPORTED_QUANT_METHODS = frozenset({"awq", "gptq", "gguf", "bitsandbytes", "bnb", "hqq", "eetq", "aqlm"})
_EMBED_KEYS = (
    "embed_tokens.weight",
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
)

# ============================================================================
# UD3.5 Multi-Domain Agentic Calibration Mix (`--calibration-mix default|agentic`)
# ============================================================================
CALIBRATION_MIX_CHOICES = ("default", "agentic")
UD35_AGENTIC_SEED = 20260350
UD35_AGENTIC_DOMAIN_WEIGHTS: dict[str, float] = {
    "agentic_coding": 0.35,
    "long_reasoning": 0.30,
    "strict_json": 0.20,
    "multilingual": 0.15,
}

# Deterministic built-in seed samples spanning all 4 UD3.5 calibration domains
# (zero network dependency; directly consumable by imatrix / quant packers).
_UD35_AGENTIC_SEED_SAMPLES: tuple[dict[str, Any], ...] = (
    {
        "id": "ud35_code_01",
        "domain": "agentic_coding",
        "preserve_thinking": True,
        "messages": [
            {"role": "system", "content": "You are an autonomous software engineer. Use tools precisely."},
            {"role": "user", "content": "Fix the off-by-one bug in ring_buffer.hpp and run unit tests."},
            {
                "role": "assistant",
                "reasoning_content": "Inspect ring_buffer.hpp around wrap-around index modulo capacity before editing.",
                "content": "Checking ring_buffer.hpp first.",
                "tool_calls": [
                    {"id": "call_1", "name": "read_file", "arguments": '{"path":"include/ring_buffer.hpp","start_line":1,"end_line":80}'}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "size_t next(size_t i) const { return (i + 1 == cap_) ? 1 : (i + 1); } // BUG: should wrap to 0",
            },
            {
                "role": "assistant",
                "reasoning_content": "Found it: wrap-around returns 1 instead of 0. Patch with edit_file and verify.",
                "content": "Patching wrap-around index to 0.",
                "tool_calls": [
                    {"id": "call_2", "name": "edit_file", "arguments": '{"path":"include/ring_buffer.hpp","target":"? 1 :","replacement":"? 0 :"}'}
                ],
            },
        ],
    },
    {
        "id": "ud35_code_02",
        "domain": "agentic_coding",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Diagnose why git bisect flagged commit 9f2a1c4 on the CUDA prefix-sum kernel."},
            {
                "role": "assistant",
                "reasoning_content": "Check warp-level shuffle mask and shared-memory bank stride in the diff for 9f2a1c4.",
                "content": "```diff\n- __shfl_up_sync(0xffffffffu, val, offset);\n+ __shfl_up_sync(active_mask, val, offset);\n```\nEnsure inactive lanes are masked cleanly before writing to smem.",
            },
        ],
    },
    {
        "id": "ud35_reason_01",
        "domain": "long_reasoning",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Prove whether every graph with n>=3 vertices and minimum degree >= n/2 has a Hamiltonian cycle, and verify on n=6."},
            {
                "role": "assistant",
                "reasoning_content": (
                    "This is Dirac's theorem (1952). Suppose for contradiction there exists a maximal non-Hamiltonian graph G on n>=3 vertices "
                    "with delta(G) >= n/2. Adding any missing edge creates a Hamiltonian cycle, hence G has a Hamiltonian path v_1, ..., v_n "
                    "with v_1 not adjacent to v_n. Let A = {i in [1, n-1] : (v_1, v_{i+1}) in E} and B = {i in [1, n-1] : (v_i, v_n) in E}. "
                    "Then |A| = deg(v_1) >= n/2 and |B| = deg(v_n) >= n/2. Since A, B are subsets of {1, ..., n-1} of size n-1, by pigeonhole "
                    "|A intersect B| >= n/2 + n/2 - (n-1) = 1. Picking k in A intersect B yields the cycle v_1 - v_{k+1} - ... - v_n - v_k - ... - v_1, "
                    "contradiction. Check n=6: K_{3,3} has delta=3=n/2 and is Hamiltonian; K_{2,4} has delta=2<3 and is not."
                ),
                "content": "Yes — by Dirac's theorem, any simple graph with n >= 3 vertices and minimum degree >= n/2 is Hamiltonian.",
            },
        ],
    },
    {
        "id": "ud35_reason_02",
        "domain": "long_reasoning",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "A KV cache holds 256K tokens across 10 attention layers, 4 KV heads, head_dim 256, at 4.25 bits/elem. Estimate MiB."},
            {
                "role": "assistant",
                "reasoning_content": (
                    "Elements per token per layer (K+V) = 2 * 4 * 256 = 2048 elements. "
                    "Across 10 layers = 20,480 elements/token. "
                    "At 4.25 bits/element = 20,480 * 4.25 / 8 = 10,880 bytes/token. "
                    "For 262,144 tokens: 262,144 * 10,880 = 2,852,126,720 bytes = 2,720.0 MiB (~2.66 GiB). Double-check: 262144/1024 = 256, 256*10880/1024 = 2720 MiB exact."
                ),
                "content": "Exactly 2,720.0 MiB (2.65625 GiB).",
            },
        ],
    },
    {
        "id": "ud35_json_01",
        "domain": "strict_json",
        "preserve_thinking": True,
        "messages": [
            {"role": "system", "content": "Respond ONLY with valid JSON matching the requested schema."},
            {"role": "user", "content": "Emit a deployment plan JSON with keys service, replicas (int), canary (bool), regions (list of strings), and limits (object)."},
            {
                "role": "assistant",
                "reasoning_content": "Ensure strict RFC 8259 JSON with no trailing commas, exact types, and escaped strings.",
                "content": '{"service":"phylotic-gateway","replicas":4,"canary":true,"regions":["us-west-2","eu-central-1"],"limits":{"max_vram_mib":28672,"timeout_ms":30000,"fallback":null}}',
            },
        ],
    },
    {
        "id": "ud35_json_02",
        "domain": "strict_json",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Serialize a nested tool-call audit record with escaped quotes and newline payloads in strict JSON."},
            {
                "role": "assistant",
                "reasoning_content": "Validate all backslashes and quotes inside diff_patch string.",
                "content": '{"audit_id":"aud-2026-0042","ok":true,"metrics":{"latency_ms":14.25,"retries":0},"diff_patch":"@@ -1,2 +1,2 @@\\n-old=\\"a\\"\\n+new=\\"b\\""}',
            },
        ],
    },
    {
        "id": "ud35_multi_01",
        "domain": "multilingual",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Summarize in Japanese, Chinese, and French why preserving multi-turn thinking helps coding agents."},
            {
                "role": "assistant",
                "reasoning_content": "Draft concise accurate translations in ja, zh, and fr preserving technical terms.",
                "content": (
                    "JA: マルチターン思考履歴を保持することで、コーディングエージェントの推論一貫性が大幅に向上します。\n"
                    "ZH: 保留多轮思考上下文可以避免空思考锁定，显著提升代码智能体的准确率。\n"
                    "FR: Conserver la réflexion multi-tours évite l'effondrement du raisonnement et stabilise les agents de code."
                ),
            },
        ],
    },
    {
        "id": "ud35_multi_02",
        "domain": "multilingual",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Translate the SQL diagnostic message into Spanish, German, Korean, and Arabic while preserving identifiers."},
            {
                "role": "assistant",
                "reasoning_content": "Keep identifier `idx_orders_created_at` verbatim across all four scripts.",
                "content": (
                    "ES: El índice `idx_orders_created_at` requiere reconstrucción.\n"
                    "DE: Der Index `idx_orders_created_at` muss neu erstellt werden.\n"
                    "KO: 인덱스 `idx_orders_created_at`를 다시 작성해야 합니다.\n"
                    "AR: يجب إعادة بناء الفهرس `idx_orders_created_at`."
                ),
            },
        ],
    },
)


def resolve_calibration_mix(mix: str | None) -> str:
    """Validates and normalizes `--calibration-mix` (`None` -> `'default'`)."""
    if mix is None:
        return "default"
    norm = str(mix).strip().lower()
    if norm not in CALIBRATION_MIX_CHOICES:
        raise AutoDetectError(
            f"Unknown --calibration-mix {mix!r}. Supported values: {', '.join(CALIBRATION_MIX_CHOICES)}"
        )
    return norm


def build_calibration_profile(mix: str) -> dict[str, Any]:
    """Builds a 100% deterministic UD3.5 calibration profile dictionary for quant packers / imatrix tools."""
    norm = resolve_calibration_mix(mix)
    if norm == "default":
        payload: dict[str, Any] = {
            "schema_version": 1,
            "profile": "default",
            "standard": "phylotic_default_v1",
            "seed": 0,
            "preserve_thinking": True,
            "domain_weights": {},
            "imatrix_options": {
                "chunk_tokens": 512,
                "preserve_thinking_tags": True,
            },
            "samples": [],
        }
    else:
        payload = {
            "schema_version": 1,
            "profile": "agentic",
            "standard": "ud35_agentic_v1",
            "seed": UD35_AGENTIC_SEED,
            "preserve_thinking": True,
            "recommended_seq_len": 4096,
            "recommended_max_seq_len": 8192,
            "recommended_num_samples": 512,
            "domain_weights": dict(UD35_AGENTIC_DOMAIN_WEIGHTS),
            "imatrix_options": {
                "chunk_tokens": 512,
                "preserve_thinking_tags": True,
                "protect_tool_delimiters": True,
                "protect_json_delimiters": True,
                "protect_multilingual_tails": True,
            },
            "samples": [dict(s) for s in _UD35_AGENTIC_SEED_SAMPLES],
        }
    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload["profile_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return payload


def write_calibration_profile(out_path: Path, mix: str = "agentic") -> tuple[Path, dict[str, Any]]:
    """Writes a deterministic, public-hygiene-clean calibration profile JSON to `out_path`."""
    profile = build_calibration_profile(mix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path, profile


class AutoDetectError(ValueError):
    """Fail-closed error raised when an input checkpoint or artifact cannot be unambiguously routed."""


class VerificationError(ValueError):
    """Raised when post-pack or standalone binary header / integrity verification fails."""


@dataclasses.dataclass(frozen=True)
class FamilySpec:
    family: str
    role: str  # "target" | "drafter" | "ple" | "vocab_block"
    packer: str
    dispatch_mode: str  # "subprocess" | "library"
    expected_magic_group: str  # "jane" | "ple" | "vblk"
    supported_formats: tuple[str, ...]
    aliases: tuple[str, ...]
    description: str


FAMILY_SPECS: dict[str, FamilySpec] = {
    "qwen4_mdd": FamilySpec(
        family="qwen4_mdd",
        role="target",
        packer="pack_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "h64_int6", "h64_int8", "nvfp4", "mxf4_1t", "fp8_e4m3"),
        aliases=("qwen4_mdd", "qwen4", "qwen4_35b", "qwen4_35b_a3b", "qwen4_exp", "optc"),
        description="Qwen4-35B-A3B MDD target model (BF16/NVFP4/FP8 or .jane optimize -> .jane)",
    ),
    "dense_hybrid": FamilySpec(
        family="dense_hybrid",
        role="target",
        packer="pack_muse_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "nvfp4", "int6_g32", "bf16"),
        aliases=("dense_hybrid", "muse", "muse_glimmer", "muse-glimmer", "muse_glimmer_30b"),
        description="Muse-Glimmer-1.5-30B target model (ModelOpt NVFP4 or BF16 -> .jane v2)",
    ),
    "nemochonk_latent_moe": FamilySpec(
        family="nemochonk_latent_moe",
        role="target",
        packer="pack_nemochonk_exl3_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "exl3", "exl3_mul1"),
        aliases=("nemochonk_latent_moe", "nemochonk", "mistral5_nano", "mistral5-nano", "mistral5", "nano"),
        description="Mistral 5 Nano / NemoChonk-Nano-95B-A7B EXL3 mul1 target model -> .jane v2",
    ),
    "flash_next_exl3": FamilySpec(
        family="flash_next_exl3",
        role="target",
        packer="pack_flash_next_exl3_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "exl3", "exl3_mul1"),
        aliases=("flash_next_exl3", "flash_next", "flash-next", "qwen3.8_flash_next", "qwen3.8-flash-next"),
        description="Qwen 3.8 Flash-Next 125B EXL3 mul1 target model (+ optional ng3 .ple) -> .jane v2",
    ),
    "inkling2_loop": FamilySpec(
        family="inkling2_loop",
        role="target",
        packer="pack_inkling2_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto",),
        aliases=("inkling2_loop", "inkling2", "inkling-2", "inkling-2-mini", "inkling2_mini"),
        description="Inkling-2-Mini Looped MoE target model (native NVFP4 L0..19 + MXFP8 L20..23 + FP8 dense -> .jane v2)",
    ),
    "afmoe": FamilySpec(
        family="afmoe",
        role="target",
        packer="pack_afmoe_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "exl3", "mxfp4"),
        aliases=("afmoe", "neo-lite", "neo_lite", "trinity-large", "trinity_large"),
        description="Arcee AFMoE target model (Neo-Lite 206B-A4B / Trinity-Large -> .jane backbone + .opme M5 tiered experts)",
    ),
    "minimax_m2": FamilySpec(
        family="minimax_m2",
        role="target",
        packer="pack_minimax_m2_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "exl3_mcg", "exl3_mul1", "mxfp4"),
        aliases=("minimax_m2", "minimax-m2", "minimax_m2_7", "minimax-m2.7", "minimax"),
        description="MiniMax-M2 target model (MiniMax-M2.7 228.7B-A10B -> .jane backbone + .opme M5 2-Tier EXL3-MCG/MXFP4)",
    ),
    "dmtp": FamilySpec(
        family="dmtp",
        role="drafter",
        packer="pack_drafter_dmtp.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "mxf4_1t", "nvfp4", "h64_int6", "h64_int8", "bf16"),
        aliases=("dmtp", "qwen4_dmtp", "optc_dmtp_v1", "drafter_dmtp"),
        description="Qwen4 MTP-T1 + 5L DMTP speculative drafter -> .jane/.optc",
    ),
    "muse_dflash2": FamilySpec(
        family="muse_dflash2",
        role="drafter",
        packer="pack_muse_dflash2.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "nvfp4"),
        aliases=("muse_dflash2", "muse-dflash2", "muse_assistant"),
        description="Muse-Glimmer-1.5-30B DFlash-2 speculative drafter (ModelOpt NVFP4 or BF16 -> .jane v2)",
    ),
    "nemochonk_dflash2": FamilySpec(
        family="nemochonk_dflash2",
        role="drafter",
        packer="pack_nemochonk_dflash2.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "nvfp4", "bf16"),
        aliases=("nemochonk_dflash2", "nemochonk-dflash2", "nano_dflash2", "mistral5_nano_dflash2"),
        description="Mistral 5 Nano DFlash-2 speculative drafter (BF16/NVFP4 -> .jane v2)",
    ),
    "flash_next_dflash2": FamilySpec(
        family="flash_next_dflash2",
        role="drafter",
        packer="pack_flash_next_dflash2.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "nvfp4", "bf16"),
        aliases=("flash_next_dflash2", "flash-next-dflash2", "qwen3.8_flash_next_dflash2"),
        description="Qwen 3.8 Flash-Next DFlash-2 speculative drafter (BF16 -> NVFP4/BF16 .jane v2)",
    ),
    "inkling2_dspark": FamilySpec(
        family="inkling2_dspark",
        role="drafter",
        packer="pack_inkling2_dspark.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto",),
        aliases=("inkling2_dspark", "inkling2-dspark", "dspark"),
        description="Inkling-2-Mini 3-layer DSpark Markov speculative drafter (mtp.safetensors -> .jane v2)",
    ),
    "ple_df11": FamilySpec(
        family="ple_df11",
        role="ple",
        packer="pack_ple_df11.py",
        dispatch_mode="subprocess",
        expected_magic_group="ple",
        supported_formats=("auto", "df11", "opdf11"),
        aliases=("ple_df11", "ple-df11", "ple", "df11", "opdf11"),
        description="Qwen4 Layer-1 FP8 E4M3 PLE table -> lossless OPDF11v1 binary",
    ),
    "vocab_block_v1": FamilySpec(
        family="vocab_block_v1",
        role="vocab_block",
        packer="pack_vocab_block_v1.py",
        dispatch_mode="library",
        expected_magic_group="vblk",
        supported_formats=("auto", "vblk", "vocab_block_v1"),
        aliases=("vocab_block_v1", "vocab-block-v1", "vocab_block", "vblk"),
        description="Lossless BF16 embed_tokens codec -> VBLKv001 binary container",
    ),
    "vision_section": FamilySpec(
        family="vision_section",
        role="vision",
        packer="pack_vision_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "bf16", "fp16"),
        aliases=("vision", "vision_section", "vit", "muse_vision", "pixtral", "qwen_vl"),
        description="Standalone pluggable ViT vision section (Muse/SigLIP, Pixtral, Qwen-VL -> .jane v2)",
    ),
    "mxfp4_ue8m0": FamilySpec(
        family="mxfp4_ue8m0",
        role="target",
        packer="pack_mxfp4_jane.py",
        dispatch_mode="subprocess",
        expected_magic_group="jane",
        supported_formats=("auto", "mxfp4", "mxfp4_ue8m0_g32"),
        aliases=("mxfp4", "mxfp4_ue8m0", "mxfp4_ue8m0_g32", "mistral5_mxfp4"),
        description="Native Blackwell MXFP4 (E2M1 g32 UE8M0) + optional --h2-protect -> .jane v2",
    ),
}

_ALIAS_TO_FAMILY: dict[str, str] = {}
for _fam_key, _fam_spec in FAMILY_SPECS.items():
    for _alias in _fam_spec.aliases:
        _ALIAS_TO_FAMILY[_alias.lower()] = _fam_key


def supported_families_help() -> str:
    return ", ".join(FAMILY_SPECS.keys())


def resolve_family_name(name: str) -> FamilySpec:
    norm = (name or "").strip().lower()
    if norm not in _ALIAS_TO_FAMILY:
        raise AutoDetectError(
            f"Unknown --family value {name!r}. Supported canonical families: {supported_families_help()}"
        )
    return FAMILY_SPECS[_ALIAS_TO_FAMILY[norm]]


# ============================================================================
# Low-level binary utilities (zero external dependencies)
# ============================================================================
def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def compute_sha256_streaming(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Reads ONLY the JSON header of a `.safetensors` file (zero bulk payload I/O)."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors header in {path.name}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Implausible safetensors header length {hdr_len} in {path.name}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {path.name}")
    parsed = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header root type in {path.name}")
    st_meta_raw = parsed.get("__metadata__")
    st_meta = {str(k): str(v) for k, v in st_meta_raw.items()} if isinstance(st_meta_raw, dict) else {}
    tensors = {
        str(k): v
        for k, v in parsed.items()
        if k != "__metadata__" and isinstance(v, dict) and "dtype" in v and "shape" in v
    }
    return tensors, st_meta


def _peek_jane_header_and_meta(path: Path) -> tuple[bytes, dict[str, Any]] | None:
    try:
        size = path.stat().st_size
        if size < JANE_HDR_SIZE:
            return None
        with path.open("rb") as fh:
            hdr_raw = fh.read(JANE_HDR_SIZE)
            magic, ver, _nt, _do, _dao, meta_off, meta_bytes, total_bytes = struct.unpack(JANE_HDR_FMT, hdr_raw)
            if magic not in VALID_JANE_MAGICS or ver != 1:
                return None
            if total_bytes != size or meta_off + meta_bytes > size:
                return None
            fh.seek(meta_off)
            meta = json.loads(fh.read(meta_bytes).decode("utf-8"))
            if not isinstance(meta, dict):
                return None
            return magic, meta
    except (OSError, ValueError, struct.error, json.JSONDecodeError):
        return None


# ============================================================================
# Header-Only Input Inspection & Source Quantization Detection
# ============================================================================
@dataclasses.dataclass
class InputInspection:
    input_path: Path
    input_kind: str  # "dir" | "safetensors" | "container" | "other"
    config: dict[str, Any] | None
    text_config: dict[str, Any]
    quantization_config: dict[str, Any] | None
    dflash_config: dict[str, Any] | None
    architectures: list[str]
    model_types: list[str]
    tensor_keys: list[str]
    tensor_dtypes: dict[str, str]
    tensor_shapes: dict[str, list[int]]
    st_metadata: dict[str, str]
    safetensors_files: list[str]
    has_ngram_safetensors: bool
    container_magic: str | None
    container_meta: dict[str, Any] | None
    source_format: str
    source_format_signals: list[str]
    standalone_file_override: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "input_name": self.input_path.name,
            "input_kind": self.input_kind,
            "has_config_json": self.config is not None,
            "architectures": list(self.architectures),
            "model_types": list(self.model_types),
            "quantization_config_keys": sorted(self.quantization_config.keys()) if self.quantization_config else [],
            "quant_method": (
                self.quantization_config.get("quant_method") or self.quantization_config.get("quant_algo")
                if self.quantization_config
                else None
            ),
            "dflash_config_keys": sorted(self.dflash_config.keys()) if self.dflash_config else [],
            "n_inspected_tensor_keys": len(self.tensor_keys),
            "sample_tensor_keys": self.tensor_keys[:12],
            "has_ngram_safetensors": self.has_ngram_safetensors,
            "source_format": self.source_format,
            "source_format_signals": list(self.source_format_signals),
        }


def _detect_source_format(
    config: dict[str, Any] | None,
    text_config: dict[str, Any],
    quant_cfg: dict[str, Any] | None,
    tensor_keys: list[str],
    tensor_dtypes: dict[str, str],
    container_magic: str | None,
) -> tuple[str, list[str]]:
    """Deterministically detects checkpoint weight format from quantization_config + safetensors keys."""
    signals: list[str] = []
    if container_magic is not None:
        return "jane_container", [f"container_magic={container_magic}"]

    # 1) Inspect explicit quantization_config first
    qm_raw = ""
    cb_raw = ""
    if isinstance(quant_cfg, dict) and quant_cfg:
        qm_raw = str(
            quant_cfg.get("quant_method")
            or quant_cfg.get("quant_algo")
            or quant_cfg.get("format")
            or ""
        ).strip().lower()
        cb_raw = str(quant_cfg.get("codebook") or "").strip().lower()
        if qm_raw:
            signals.append(f"quantization_config.method={qm_raw}")
        if cb_raw:
            signals.append(f"quantization_config.codebook={cb_raw}")
        if "exl3" in qm_raw or "exl3" in quant_cfg or cb_raw in ("mul1", "mcg"):
            if cb_raw == "mcg":
                return "exl3_mcg", signals
            if cb_raw == "mul1":
                return "exl3_mul1", signals
            # When codebook is omitted in quantization_config, inspect safetensors markers first
            if any(k.endswith(".mcg") for k in tensor_keys):
                signals.append("safetensors:*.mcg")
                return "exl3_mcg", signals
            if any(k.endswith(".mul1") for k in tensor_keys):
                signals.append("safetensors:*.mul1")
                return "exl3_mul1", signals
            return "exl3_mul1" if cb_raw == "" else "exl3", signals
        if "nvfp4" in qm_raw or ("modelopt" in qm_raw and "nvfp4" in json.dumps(quant_cfg).lower()):
            return "modelopt_nvfp4", signals
        if "fp8" in qm_raw:
            return "fp8_e4m3", signals
        if qm_raw in _UNSUPPORTED_QUANT_METHODS:
            return f"unsupported:{qm_raw}", signals

    # 2) Inspect safetensors tensor key patterns & dtypes
    has_trellis = any(k.endswith(".trellis") for k in tensor_keys)
    has_suh_svh = any(k.endswith(".suh") or k.endswith(".svh") for k in tensor_keys)
    has_mul1 = any(k.endswith(".mul1") for k in tensor_keys)
    has_mcg = any(k.endswith(".mcg") for k in tensor_keys)
    has_w_scale = any(k.endswith(".weight_scale") for k in tensor_keys)
    has_w_scale2 = any(k.endswith(".weight_scale_2") for k in tensor_keys)
    has_w_scale_inv = any(k.endswith(".weight_scale_inv") for k in tensor_keys)
    has_ple_fp8 = any(
        "ngram_embedding.shard_" in k and tensor_dtypes.get(k) == "F8_E4M3"
        for k in tensor_keys
    )

    if has_trellis and (has_suh_svh or has_mul1 or has_mcg or any(k.endswith(".signs") for k in tensor_keys)):
        signals.append("safetensors:*.trellis")
        if has_mcg:
            signals.append("safetensors:*.mcg")
            return "exl3_mcg", signals
        if has_mul1:
            signals.append("safetensors:*.mul1")
            return "exl3_mul1", signals
        return "exl3", signals

    if has_w_scale and has_w_scale2:
        signals.append("safetensors:*.weight_scale+weight_scale_2")
        return "modelopt_nvfp4", signals

    if has_w_scale_inv or has_ple_fp8:
        signals.append("safetensors:fp8_e4m3")
        return "fp8_e4m3", signals

    # 3) Inspect floating-point tensor dtypes / config torch_dtype
    linear_dtypes = {
        dt
        for k, dt in tensor_dtypes.items()
        if k.endswith(".weight") or k.endswith("_proj") or "embed_tokens" in k
    }
    if "BF16" in linear_dtypes:
        signals.append("safetensors:BF16")
        return "bf16", signals
    if "F16" in linear_dtypes:
        signals.append("safetensors:F16")
        return "fp16", signals
    if "F8_E4M3" in linear_dtypes:
        signals.append("safetensors:F8_E4M3")
        return "fp8_e4m3", signals

    cfg_dtype = ""
    if isinstance(config, dict):
        cfg_dtype = str(
            text_config.get("dtype")
            or text_config.get("torch_dtype")
            or config.get("dtype")
            or config.get("torch_dtype")
            or ""
        ).strip().lower()
    if cfg_dtype in ("bfloat16", "bf16"):
        signals.append(f"config.dtype={cfg_dtype}")
        return "bf16", signals
    if cfg_dtype in ("float16", "fp16"):
        signals.append(f"config.dtype={cfg_dtype}")
        return "fp16", signals

    return "unknown", signals


def inspect_input(input_path: Path) -> InputInspection:
    """Performs fast, header-only inspection of a checkpoint directory or single artifact file."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    config: dict[str, Any] | None = None
    tensor_keys: list[str] = []
    tensor_dtypes: dict[str, str] = {}
    tensor_shapes: dict[str, list[int]] = {}
    st_metadata: dict[str, str] = {}
    st_files: list[str] = []
    has_ngram_st = False
    container_magic: str | None = None
    container_meta: dict[str, Any] | None = None
    input_kind = "other"

    if input_path.is_file():
        if input_path.suffix.lower() == ".safetensors":
            input_kind = "safetensors"
            st_files = [input_path.name]
            try:
                hdr, md = _read_safetensors_header(input_path)
            except (OSError, ValueError, struct.error, json.JSONDecodeError) as exc:
                st_metadata["__inspect_error__"] = str(exc)
            else:
                st_metadata.update(md)
                for k, info in hdr.items():
                    tensor_keys.append(k)
                    tensor_dtypes[k] = str(info["dtype"])
                    tensor_shapes[k] = [int(x) for x in info["shape"]]
        else:
            peek = _peek_jane_header_and_meta(input_path)
            if peek is not None:
                input_kind = "container"
                container_magic = peek[0].decode("ascii")
                container_meta = peek[1]
    elif input_path.is_dir():
        input_kind = "dir"
        cfg_path = input_path / "config.json"
        if cfg_path.is_file():
            try:
                loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_cfg, dict):
                    raise AutoDetectError(f"config.json in {input_path.name} is not a JSON object")
                config = loaded_cfg
            except json.JSONDecodeError as exc:
                raise AutoDetectError(f"Invalid JSON in {input_path.name}/config.json: {exc}") from exc

        # Inspect index weight_map first (instant key list without opening dozens of shards)
        idx_path = input_path / "model.safetensors.index.json"
        seen_keys: set[str] = set()
        if idx_path.is_file():
            try:
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                wm = idx_obj.get("weight_map", {})
                if isinstance(wm, dict):
                    for k in wm.keys():
                        ks = str(k)
                        if ks not in seen_keys:
                            seen_keys.add(ks)
                            tensor_keys.append(ks)
            except (OSError, json.JSONDecodeError):
                pass

        # Inspect headers of up to 4 safetensors shards (header-only) for dtype/shape/key verification
        found_st = sorted(p for p in input_path.glob("*.safetensors") if p.is_file())
        st_files = [p.name for p in found_st]
        if (input_path / "ngram_embedding.safetensors").is_file():
            has_ngram_st = True

        inspect_st = [p for p in found_st if p.name != "abliteration_edit.safetensors"][:4]
        for sp in inspect_st:
            try:
                hdr, md = _read_safetensors_header(sp)
            except (OSError, ValueError, struct.error, json.JSONDecodeError):
                continue
            st_metadata.update(md)
            for k, info in hdr.items():
                if k not in seen_keys:
                    seen_keys.add(k)
                    tensor_keys.append(k)
                tensor_dtypes[k] = str(info["dtype"])
                tensor_shapes[k] = [int(x) for x in info["shape"]]

    text_config: dict[str, Any] = {}
    quant_cfg: dict[str, Any] | None = None
    dflash_cfg: dict[str, Any] | None = None
    architectures: list[str] = []
    model_types: list[str] = []

    if isinstance(config, dict):
        tc = config.get("text_config")
        text_config = tc if isinstance(tc, dict) else config
        qc = config.get("quantization_config")
        if not isinstance(qc, dict):
            qc = text_config.get("quantization_config")
        quant_cfg = qc if isinstance(qc, dict) else None

        dc = config.get("dflash_config")
        if not isinstance(dc, dict):
            dc = text_config.get("dflash_config")
        dflash_cfg = dc if isinstance(dc, dict) else None

        raw_arch = config.get("architectures")
        if isinstance(raw_arch, list):
            architectures = [str(a) for a in raw_arch]
        elif isinstance(raw_arch, str):
            architectures = [raw_arch]

        for mt in (config.get("model_type"), text_config.get("model_type")):
            if isinstance(mt, str) and mt.strip():
                mts = mt.strip().lower()
                if mts not in model_types:
                    model_types.append(mts)

    source_format, sf_signals = _detect_source_format(
        config=config,
        text_config=text_config,
        quant_cfg=quant_cfg,
        tensor_keys=tensor_keys,
        tensor_dtypes=tensor_dtypes,
        container_magic=container_magic,
    )

    return InputInspection(
        input_path=input_path,
        input_kind=input_kind,
        config=config,
        text_config=text_config,
        quantization_config=quant_cfg,
        dflash_config=dflash_cfg,
        architectures=architectures,
        model_types=model_types,
        tensor_keys=tensor_keys,
        tensor_dtypes=tensor_dtypes,
        tensor_shapes=tensor_shapes,
        st_metadata=st_metadata,
        safetensors_files=st_files,
        has_ngram_safetensors=has_ngram_st,
        container_magic=container_magic,
        container_meta=container_meta,
        source_format=source_format,
        source_format_signals=sf_signals,
    )


# ============================================================================
# Deterministic, Fail-Closed Model / Artifact Auto-Detector
# ============================================================================
@dataclasses.dataclass
class DetectionResult:
    spec: FamilySpec
    source_format: str
    signals: list[str]
    overridden: bool = False
    optimize_optc: bool = False
    resolved_input: Path | None = None
    warnings: list[str] = dataclasses.field(default_factory=list)


def _format_fail_closed_diagnostic(reason: str, insp: InputInspection) -> str:
    summary = insp.to_summary_dict()
    return (
        f"[convert_auto] Auto-detection failed closed: {reason}\n"
        f"  Inspected summary: {json.dumps(summary, sort_keys=True)}\n"
        f"  Supported --family overrides: {supported_families_help()}"
    )


def _is_ple_fp8_tensor_set(insp: InputInspection) -> bool:
    has_shard0 = any(
        k.endswith("ngram_embedding.shard_0.weight")
        and insp.tensor_dtypes.get(k) in ("F8_E4M3", "BF16")
        and len(insp.tensor_shapes.get(k, [])) == 2
        and insp.tensor_shapes[k][1] == 128
        for k in insp.tensor_keys
    )
    has_decoder_layers = any(
        (".self_attn." in k or ".linear_attn." in k or ".mixer." in k) and not k.startswith("mtp.")
        for k in insp.tensor_keys
    )
    return has_shard0 and not has_decoder_layers


def _is_embed_only_bf16_tensor_set(insp: InputInspection) -> bool:
    embed_key = next((k for k in _EMBED_KEYS if k in insp.tensor_dtypes), None)
    if embed_key is None:
        return False
    if insp.tensor_dtypes.get(embed_key) != "BF16":
        return False
    shape = insp.tensor_shapes.get(embed_key, [])
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[1] % VBLK_CHUNK_ELEMS) != 0:
        return False
    # Reject full model checkpoints or drafters
    if any(
        ("layers." in k or k.endswith("fc.weight") or k.startswith("mtp.") or "ngram_embedding." in k)
        for k in insp.tensor_keys
    ):
        return False
    return True


def _detect_drafter_family(insp: InputInspection) -> DetectionResult | None:
    cfg = insp.config or {}
    dc = insp.dflash_config or {}
    arch_low = [a.lower() for a in insp.architectures]
    keys = insp.tensor_keys

    is_dmtp_key = any(
        k == "mtp_prefix_conditioner.norm.weight"
        or k.endswith("mtp_prefix_conditioner.norm.weight")
        or k == "layers.0.attn_hc.hc_norm.weight"
        for k in keys
    )
    is_dflash_key = any(k.endswith("candidate_selector.predecessor_codebook") for k in keys) and any(
        k == "fc.weight" or k.endswith(".fc.weight") for k in keys
    )
    is_drafter = (
        bool(dc)
        or any("dflash" in a or "dmtp" in a for a in arch_low)
        or is_dmtp_key
        or is_dflash_key
    )
    if not is_drafter:
        return None

    # 1) Gather DMTP signals
    dmtp_signals: list[str] = []
    if any("dmtp" in a for a in arch_low):
        dmtp_signals.append("architectures:DMTP")
    if str(dc.get("feature_source", "")).strip().lower() == "post_next_hc_mix":
        dmtp_signals.append("dflash_config.feature_source=post_next_hc_mix")
    if "known_prefix_tokens" in dc:
        dmtp_signals.append("dflash_config.known_prefix_tokens")
    if "scored_query_slots" in dc:
        dmtp_signals.append("dflash_config.scored_query_slots")
    if "full_attention_layer_ids" in dc:
        dmtp_signals.append("dflash_config.full_attention_layer_ids")
    if dc.get("mask_token_id") == 248280:
        dmtp_signals.append("dflash_config.mask_token_id=248280")
    if is_dmtp_key:
        dmtp_signals.append("safetensors:mtp_prefix_conditioner/attn_hc")

    # 2) Gather DFlash-2 sub-family signals
    name_blob = " ".join(
        str(cfg.get(k, "")) for k in ("_name_or_path", "target_model", "target_model_name", "model_name")
    ).lower()
    rp = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else {}
    rope_theta_raw = rp.get("rope_theta", cfg.get("rope_theta"))
    rope_theta = float(rope_theta_raw) if isinstance(rope_theta_raw, (int, float)) else None
    mask_id = dc.get("mask_token_id")
    tap_mode = str(dc.get("tap_mode", "")).strip().lower()
    raw_taps = dc.get("target_layer_ids")
    taps = [int(x) for x in raw_taps] if isinstance(raw_taps, list) else []
    conv_k = dc.get("conv_kernel_size")
    sel_top_k = dc.get("selector_top_k")
    block_size = dc.get("block_size")
    hidden_size = cfg.get("hidden_size")
    vocab_size = cfg.get("vocab_size")
    no_rope = cfg.get("no_rope_layers", dc.get("no_rope_layers", []))
    has_no_rope = isinstance(no_rope, list) and len(no_rope) > 0

    muse_signals: list[str] = []
    if mask_id == 201818:
        muse_signals.append("dflash_config.mask_token_id=201818")
    if taps == [1, 13, 25, 37, 49]:
        muse_signals.append("dflash_config.target_layer_ids=[1,13,25,37,49]")
    if rope_theta is not None and abs(rope_theta - 500000.0) < 1e-3:
        muse_signals.append("rope_theta=500000.0")
    if isinstance(vocab_size, int) and 200000 <= vocab_size <= 210000:
        muse_signals.append(f"vocab_size={vocab_size} (Muse BPE range)")
    if "muse" in name_blob:
        muse_signals.append("name_hint:muse")

    nano_signals: list[str] = []
    if tap_mode == "block_readout":
        nano_signals.append("dflash_config.tap_mode=block_readout")
    if mask_id == 999:
        nano_signals.append("dflash_config.mask_token_id=999")
    if conv_k == 4:
        nano_signals.append("dflash_config.conv_kernel_size=4")
    if sel_top_k == 32:
        nano_signals.append("dflash_config.selector_top_k=32")
    if taps == [0, 10, 19, 29, 39] and not dmtp_signals:
        nano_signals.append("dflash_config.target_layer_ids=[0,10,19,29,39]")
    if has_no_rope:
        nano_signals.append(f"no_rope_layers={no_rope}")
    if hidden_size == 3072 and vocab_size == 262144:
        nano_signals.append("geometry:H=3072,V=262144")
    if "nemochonk" in name_blob or "mistral5" in name_blob or "mistral-5" in name_blob:
        nano_signals.append("name_hint:nemochonk")

    flash_signals: list[str] = []
    if tap_mode == "hc_mean":
        flash_signals.append("dflash_config.tap_mode=hc_mean")
    if mask_id == 248077:
        flash_signals.append("dflash_config.mask_token_id=248077")
    if taps == [5, 15, 25, 35, 45]:
        flash_signals.append("dflash_config.target_layer_ids=[5,15,25,35,45]")
    if taps == [5, 15, 33, 43, 53]:
        flash_signals.append("dflash_config.target_layer_ids=[5,15,33,43,53](Agnes-3.1-Pro)")
    if hidden_size == 2560 and vocab_size == 248320:
        flash_signals.append("geometry:H=2560,V=248320")
    if block_size == 8 and conv_k == 2 and vocab_size == 248320 and not dmtp_signals:
        flash_signals.append("dflash_config:B=8,K_conv=2,V=248320")
    if any(k in name_blob for k in ("flash-next", "flash_next", "agnes-3.1-pro", "agnes_3_1_pro", "agnes-pro", "agnes_pro")):
        flash_signals.append("name_hint:flash_next/agnes_pro")

    # Cross-check conflicts between DMTP and DFlash-2 sub-families
    matched_dflash: dict[str, list[str]] = {}
    if muse_signals:
        matched_dflash["muse_dflash2"] = muse_signals
    if nano_signals:
        matched_dflash["nemochonk_dflash2"] = nano_signals
    if flash_signals:
        matched_dflash["flash_next_dflash2"] = flash_signals

    if dmtp_signals and matched_dflash:
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Conflicting drafter signals: matched both 'dmtp' ({dmtp_signals}) and "
                f"{list(matched_dflash.keys())} ({matched_dflash})",
                insp,
            )
        )
    if dmtp_signals:
        return DetectionResult(
            spec=FAMILY_SPECS["dmtp"],
            source_format=insp.source_format,
            signals=dmtp_signals,
        )
    if len(matched_dflash) == 1:
        fam, sigs = next(iter(matched_dflash.items()))
        return DetectionResult(
            spec=FAMILY_SPECS[fam],
            source_format=insp.source_format,
            signals=sigs,
        )
    if len(matched_dflash) > 1:
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Ambiguous DFlash-2 drafter config matching multiple families: {matched_dflash}",
                insp,
            )
        )
    raise AutoDetectError(
        _format_fail_closed_diagnostic(
            "Detected DFlash-2 / drafter config, but could not determine target family "
            "(muse_dflash2 vs nemochonk_dflash2 vs flash_next_dflash2 vs dmtp)",
            insp,
        )
    )


def detect_family(insp: InputInspection) -> DetectionResult:
    """Deterministically classifies an inspected input into a canonical FamilySpec or fails closed."""
    # Reject explicitly unsupported quant methods immediately
    if insp.source_format.startswith("unsupported:"):
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Unsupported checkpoint quantization method ({insp.source_format})",
                insp,
            )
        )

    # 1) Existing `.jane` / `.optc` container input
    if insp.input_kind == "container":
        cmeta = insp.container_meta or {}
        c_arch = str(cmeta.get("arch", "")).lower()
        c_fam = str(cmeta.get("arch_family", "")).lower()
        if c_fam == "qwen4_exp" or c_arch.startswith("qwen4"):
            return DetectionResult(
                spec=FAMILY_SPECS["qwen4_mdd"],
                source_format="jane_container",
                signals=[f"container.arch={c_arch or c_fam}"],
                optimize_optc=True,
            )
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Existing container has unsupported/non-repackable arch={c_arch!r}, arch_family={c_fam!r}",
                insp,
            )
        )

    # 2) Single `.safetensors` file input
    if insp.input_kind == "safetensors":
        if _is_ple_fp8_tensor_set(insp):
            return DetectionResult(
                spec=FAMILY_SPECS["ple_df11"],
                source_format="fp8_e4m3",
                signals=["safetensors:ngram_embedding.shard_0.weight(F8_E4M3,[*,128])"],
            )
        if "markov_head.rnn_proj.weight" in insp.tensor_keys and "fuse_weight" in insp.tensor_keys:
            parent_dir = insp.input_path.parent
            if not (parent_dir / "config.json").is_file():
                raise AutoDetectError(
                    _format_fail_closed_diagnostic(
                        "Detected Inkling-2 DSpark mtp.safetensors, but sibling config.json is missing",
                        insp,
                    )
                )
            return DetectionResult(
                spec=FAMILY_SPECS["inkling2_dspark"],
                source_format=insp.source_format,
                signals=["safetensors:markov_head.rnn_proj.weight+fuse_weight(DSpark)"],
                resolved_input=parent_dir,
            )
        drafter_res = _detect_drafter_family(insp)
        if drafter_res is not None:
            return drafter_res
        if _is_embed_only_bf16_tensor_set(insp):
            return DetectionResult(
                spec=FAMILY_SPECS["vocab_block_v1"],
                source_format="bf16",
                signals=["safetensors:embed_tokens.weight(BF16,2D,H%64==0)"],
            )
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                "Standalone .safetensors file does not match PLE DF11, DMTP, or vocab-block-v1 embed_tokens",
                insp,
            )
        )

    if insp.input_kind != "dir":
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Unsupported input file type '{insp.input_path.suffix or '<none>'}'",
                insp,
            )
        )

    # 3) Directory WITHOUT config.json -> check standalone PLE DF11 or embed_tokens-only dir
    if insp.config is None:
        if len(insp.safetensors_files) == 1:
            single_st = insp.input_path / insp.safetensors_files[0]
            if _is_ple_fp8_tensor_set(insp):
                return DetectionResult(
                    spec=FAMILY_SPECS["ple_df11"],
                    source_format="fp8_e4m3",
                    signals=[f"dir_single_safetensors:{single_st.name}(PLE FP8)"],
                    resolved_input=single_st,
                )
            if _is_embed_only_bf16_tensor_set(insp):
                return DetectionResult(
                    spec=FAMILY_SPECS["vocab_block_v1"],
                    source_format="bf16",
                    signals=[f"dir_single_safetensors:{single_st.name}(BF16 embed_tokens)"],
                    resolved_input=single_st,
                )
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                "Directory lacks config.json and does not contain a unique PLE DF11 or BF16 embed_tokens safetensors file",
                insp,
            )
        )

    # 4) Directory WITH config.json -> check drafters first
    drafter_res = _detect_drafter_family(insp)
    if drafter_res is not None:
        return drafter_res

    # 5) Target model classification (collect ALL matched families to catch ambiguity!)
    tc = insp.text_config
    arch_low = [a.lower() for a in insp.architectures]
    mts = insp.model_types
    matched_targets: dict[str, list[str]] = {}
    warnings: list[str] = []

    # 5a) Mistral 5 Nano / NemoChonk (`nemochonk_latent_moe`)
    nano_sigs: list[str] = []
    if any("nemochonk" in a or "mistral5" in a for a in arch_low):
        nano_sigs.append(f"architectures={insp.architectures}")
    if any("nemochonk" in m or "mistral5" in m for m in mts):
        nano_sigs.append(f"model_type={mts}")
    if isinstance(tc.get("hybrid_layer_pattern"), str) and tc["hybrid_layer_pattern"].strip():
        nano_sigs.append("text_config.hybrid_layer_pattern")
    if "moe_expert_latent_dim" in tc and "wide_residual_num_streams" in tc:
        nano_sigs.append("text_config.moe_expert_latent_dim+wide_residual_num_streams")
    if nano_sigs:
        matched_targets["nemochonk_latent_moe"] = nano_sigs

    # 5b) Muse-Glimmer (`dense_hybrid`)
    muse_sigs: list[str] = []
    if any("museglimmer" in a or "muse_glimmer" in a for a in arch_low):
        muse_sigs.append(f"architectures={insp.architectures}")
    if any("muse_glimmer" in m or m == "muse" for m in mts):
        muse_sigs.append(f"model_type={mts}")
    if (
        "qk_scale_factor" in tc
        and "final_logit_softcapping" in tc
        and "sliding_window" in tc
        and not tc.get("num_experts")
        and not tc.get("moe_num_experts")
    ):
        muse_sigs.append("text_config:qk_scale_factor+final_logit_softcapping+sliding_window(dense)")
    if muse_sigs:
        matched_targets["dense_hybrid"] = muse_sigs

    # 5c) Qwen4 family (`qwen4_mdd` vs `flash_next_exl3`, incl. 48L Agnes-3.1-Flash & 56L Agnes-3.1-Pro)
    q4_sigs: list[str] = []
    is_agnes_pro = any("agnespro" in a or "agnes_pro" in a for a in arch_low) or any(
        m.startswith("agnes_pro") for m in mts
    )
    if any("qwen4" in a or "agnesmoe" in a or "agnes_moe" in a for a in arch_low) or is_agnes_pro:
        q4_sigs.append(f"architectures={insp.architectures}")
    if any(m.startswith("qwen4") or m.startswith("agnes_moe") or m.startswith("agnes_pro") for m in mts):
        q4_sigs.append(f"model_type={mts}")
    if "hc_count" in tc and "linear_num_key_heads" in tc and "num_experts" in tc:
        q4_sigs.append("text_config:hc_count+linear_num_key_heads+num_experts")
    if (
        isinstance(tc.get("lastkv_donor_layers"), list)
        and len(tc["lastkv_donor_layers"]) > 0
        and isinstance(tc.get("lastkv_consumer_to_donor"), dict)
        and len(tc["lastkv_consumer_to_donor"]) > 0
    ):
        q4_sigs.append(
            f"lastkv:donors={tc['lastkv_donor_layers']},consumers={len(tc['lastkv_consumer_to_donor'])},"
            f"mode={tc.get('lastkv_prev_chunk_mode', 'sliding_1c')}"
        )

    if q4_sigs:
        is_exl3 = insp.source_format in ("exl3_mul1", "exl3")
        is_flash_geometry = (
            tc.get("num_experts") == 512
            and tc.get("hidden_size") == 2560
            and tc.get("num_hidden_layers") in (48, 56)
        )
        if is_exl3:
            matched_targets["flash_next_exl3"] = q4_sigs + insp.source_format_signals
        elif is_agnes_pro:
            matched_targets["flash_next_exl3"] = q4_sigs + ["architecture:agnes_pro(56L EXL3 M5)"]
        elif insp.has_ngram_safetensors and not insp.tensor_keys:
            matched_targets["flash_next_exl3"] = q4_sigs + ["ngram_embedding.safetensors"]
        elif insp.source_format in ("modelopt_nvfp4", "fp8_e4m3", "bf16", "fp16"):
            matched_targets["qwen4_mdd"] = q4_sigs + insp.source_format_signals
        elif is_flash_geometry:
            matched_targets["flash_next_exl3"] = q4_sigs + [
                f"geometry:{tc.get('num_hidden_layers')}L,512E,H=2560(Flash-Next/Agnes-Pro)"
            ]
            warnings.append(
                "Detected Flash-Next / Agnes-3.1-Pro geometry without EXL3 quantization_config or .safetensors; "
                "pack_flash_next_exl3_jane.py requires EXL3 mul1 weights at execution time."
            )
        else:
            matched_targets["qwen4_mdd"] = q4_sigs

    # 5d) Inkling-2-Mini Looped MoE (`inkling2_loop`)
    ink_sigs: list[str] = []
    if any("inkling2" in a for a in arch_low):
        ink_sigs.append(f"architectures={insp.architectures}")
    if any("inkling2" in m for m in mts):
        ink_sigs.append(f"model_type={mts}")
    if isinstance(tc.get("loop_config"), dict) and "n_layers_per_attn_res_block" in tc and "d_rel" in tc:
        ink_sigs.append("text_config:loop_config+n_layers_per_attn_res_block+d_rel")
    if ink_sigs:
        matched_targets["inkling2_loop"] = ink_sigs

    # 5e) Arcee AFMoE (`afmoe` — Neo-Lite / Trinity-Large)
    afmoe_sigs: list[str] = []
    if any("afmoe" in a for a in arch_low):
        afmoe_sigs.append(f"architectures={insp.architectures}")
    if any(m == "afmoe" for m in mts):
        afmoe_sigs.append(f"model_type={mts}")
    if afmoe_sigs:
        matched_targets["afmoe"] = afmoe_sigs

    # 5f) MiniMax-M2 (`minimax_m2` — MiniMax-M2.7 228.7B-A10B)
    mm2_sigs: list[str] = []
    if any("minimaxm2" in a for a in arch_low):
        mm2_sigs.append(f"architectures={insp.architectures}")
    if any(m == "minimax_m2" for m in mts):
        mm2_sigs.append(f"model_type={mts}")
    if mm2_sigs:
        matched_targets["minimax_m2"] = mm2_sigs

    if len(matched_targets) == 0:
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                "No supported Phylotic target or drafter model family matched config.json",
                insp,
            )
        )
    if len(matched_targets) > 1:
        raise AutoDetectError(
            _format_fail_closed_diagnostic(
                f"Ambiguous config matching multiple target families: {matched_targets}",
                insp,
            )
        )

    fam_id, sigs = next(iter(matched_targets.items()))

    # 6) Source-format compatibility validation (fail closed on incompatible weight formats!)
    if fam_id in ("nemochonk_latent_moe", "flash_next_exl3"):
        if insp.source_format not in ("exl3_mul1", "exl3", "unknown"):
            raise AutoDetectError(
                _format_fail_closed_diagnostic(
                    f"Family '{fam_id}' requires an EXL3 mul1 checkpoint, but detected source_format='{insp.source_format}'",
                    insp,
                )
            )
        if insp.tensor_keys and insp.source_format == "unknown":
            raise AutoDetectError(
                _format_fail_closed_diagnostic(
                    f"Family '{fam_id}' requires EXL3 mul1 (*.trellis/*.suh/*.svh) tensors, but none were found",
                    insp,
                )
            )
        if not insp.tensor_keys and insp.source_format == "unknown":
            warnings.append(
                f"No .safetensors files or EXL3 quantization_config inspected; {FAMILY_SPECS[fam_id].packer} "
                f"requires EXL3 mul1 tensors at execution time."
            )
    elif fam_id == "dense_hybrid":
        if insp.source_format in ("exl3_mul1", "exl3", "fp8_e4m3"):
            raise AutoDetectError(
                _format_fail_closed_diagnostic(
                    f"Family 'dense_hybrid' (Muse) supports ModelOpt NVFP4 or BF16, not '{insp.source_format}'",
                    insp,
                )
            )

    return DetectionResult(
        spec=FAMILY_SPECS[fam_id],
        source_format=insp.source_format,
        signals=sigs,
        warnings=warnings,
    )


# ============================================================================
# Packer Command Builder (Exact Verified CLI Flags Per `tools/pack_*.py`)
# ============================================================================
def _discover_mtp_path(input_path: Path, insp: InputInspection) -> tuple[Path | None, bool]:
    """Tries to unambiguously locate an MTP-T1 safetensors source for DMTP packing."""
    if any(k == "mtp.fc_embedding.weight" for k in insp.tensor_keys):
        return input_path, True
    search_dirs = [input_path] if input_path.is_dir() else [input_path.parent]
    if input_path.is_dir() and input_path.parent != input_path:
        search_dirs.append(input_path.parent)
    candidates: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*mtp*.safetensors")):
            low = p.name.lower()
            if "dmtp" in low:
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)
    if len(candidates) == 1:
        return candidates[0], True
    return None, False


def _extra_has_flag(extra_args: list[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in extra_args)


def build_conversion_plan(
    *,
    input_path: Path,
    out_path: Path,
    family_override: str | None = None,
    fmt: str = "auto",
    device: str | None = None,
    name: str | None = None,
    mtp_path: Path | None = None,
    ple_out: Path | None = None,
    calibration_mix: str | None = None,
    calibration_out: Path | None = None,
    extra_packer_args: list[str] | None = None,
) -> dict[str, Any]:
    """Inspects input, resolves family & packer, validates format/inputs, and constructs exact argv."""
    extra = list(extra_packer_args or [])
    cal_mix = resolve_calibration_mix(calibration_mix)
    insp = inspect_input(input_path)

    if family_override:
        spec = resolve_family_name(family_override)
        det = DetectionResult(
            spec=spec,
            source_format=insp.source_format,
            signals=[f"override:--family={spec.family}"],
            overridden=True,
            optimize_optc=(spec.family == "qwen4_mdd" and insp.input_kind == "container"),
        )
        if spec.family in ("ple_df11", "vocab_block_v1") and insp.input_kind == "dir" and len(insp.safetensors_files) == 1:
            det.resolved_input = input_path / insp.safetensors_files[0]
    else:
        det = detect_family(insp)

    spec = det.spec
    fmt_norm = (fmt or "auto").strip().lower()
    if fmt_norm not in spec.supported_formats:
        raise AutoDetectError(
            f"Unsupported --format {fmt!r} for family {spec.family!r}. "
            f"Supported formats: {', '.join(spec.supported_formats)}"
        )

    effective_input = det.resolved_input if det.resolved_input is not None else input_path
    packer_path = (TOOLS_DIR / spec.packer).resolve()
    missing_required: list[str] = []
    warnings = list(det.warnings)
    argv: list[str] = []
    outputs: list[dict[str, str]] = [{"path": str(out_path), "magic_group": spec.expected_magic_group}]

    if spec.dispatch_mode == "library":
        if extra:
            raise AutoDetectError(
                f"Family {spec.family!r} uses builtin codec wrapper ({spec.packer}) and does not accept raw extra args: {extra}"
            )
        argv = []
    elif spec.family == "qwen4_mdd":
        argv = [sys.executable, str(packer_path)]
        if det.optimize_optc:
            if fmt_norm != "auto":
                raise AutoDetectError(
                    f"--format {fmt!r} is not supported when optimizing an existing .jane/.optc container "
                    f"(use --format auto with --optimize-optc)"
                )
            argv.extend(["--optimize-optc", str(effective_input), "--out", str(out_path)])
        else:
            argv.extend(["--ckpt-dir", str(effective_input), "--out", str(out_path)])
            if fmt_norm != "auto" and not _extra_has_flag(extra, "--dense-fmt"):
                argv.extend(["--dense-fmt", fmt_norm])
            if device and not _extra_has_flag(extra, "--device"):
                argv.extend(["--device", device])
    elif spec.family == "dense_hybrid":
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if fmt_norm != "auto" and not _extra_has_flag(extra, "--lm-head-quant"):
            argv.extend(["--lm-head-quant", fmt_norm])
            if fmt_norm == "bf16" and not _extra_has_flag(extra, "--embed-quant"):
                argv.extend(["--embed-quant", "bf16"])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "nemochonk_latent_moe":
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
    elif spec.family == "flash_next_exl3":
        argv = [sys.executable, str(packer_path), "--input", str(effective_input), "--output", str(out_path)]
        if ple_out is not None and not _extra_has_flag(extra, "--ple-out"):
            argv.extend(["--ple-out", str(ple_out)])
            outputs.append({"path": str(ple_out), "magic_group": "ple"})
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
    elif spec.family == "inkling2_loop":
        if not (effective_input.is_dir() and (effective_input / "config.json").is_file()):
            missing_required.append("inkling2_ckpt_dir")
            warnings.append("pack_inkling2_jane.py requires an Inkling-2 HF checkpoint directory containing config.json.")
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "afmoe":
        if not (effective_input.is_dir() and (effective_input / "config.json").is_file()):
            missing_required.append("afmoe_ckpt_dir")
            warnings.append("pack_afmoe_jane.py requires an AFMoE HF checkpoint directory containing config.json.")
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if fmt and fmt != "auto" and not _extra_has_flag(extra, "--expert-format"):
            argv.extend(["--expert-format", fmt])
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "minimax_m2":
        if not (effective_input.is_dir() and (effective_input / "config.json").is_file()):
            missing_required.append("minimax_m2_ckpt_dir")
            warnings.append("pack_minimax_m2_jane.py requires a MiniMax-M2 HF checkpoint directory containing config.json.")
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if fmt and fmt != "auto" and not _extra_has_flag(extra, "--expert-format"):
            argv.extend(["--expert-format", fmt])
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "inkling2_dspark":
        if effective_input.is_file() and effective_input.suffix.lower() == ".safetensors":
            effective_input = effective_input.parent
        if not (effective_input.is_dir() and (effective_input / "config.json").is_file() and (effective_input / "mtp.safetensors").is_file()):
            missing_required.append("inkling2_dspark_ckpt_dir")
            warnings.append("pack_inkling2_dspark.py requires a checkpoint directory containing config.json and mtp.safetensors.")
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "dmtp":
        resolved_mtp = mtp_path
        auto_found_mtp = False
        if resolved_mtp is None and not _extra_has_flag(extra, "--mtp-path"):
            resolved_mtp, auto_found_mtp = _discover_mtp_path(effective_input, insp)
        argv = [sys.executable, str(packer_path)]
        if not _extra_has_flag(extra, "--mtp-path"):
            if resolved_mtp is not None:
                argv.extend(["--mtp-path", str(resolved_mtp)])
                if auto_found_mtp:
                    det.signals.append(f"auto_discovered_mtp:{resolved_mtp.name}")
            else:
                missing_required.append("--mtp-path")
                argv.extend(["--mtp-path", "<REQUIRED:--mtp-path>"])
                warnings.append(
                    "pack_drafter_dmtp.py requires --mtp-path <mtp-t1.safetensors>; "
                    "pass --mtp-path on convert_auto.py before running."
                )
        argv.extend(["--dmtp-dir", str(effective_input), "--out", str(out_path)])
        if fmt_norm != "auto" and not _extra_has_flag(extra, "--dense-fmt"):
            argv.extend(["--dense-fmt", fmt_norm])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "muse_dflash2":
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "nemochonk_dflash2":
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if fmt_norm != "auto" and not _extra_has_flag(extra, "--quant"):
            argv.extend(["--quant", fmt_norm])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "flash_next_dflash2":
        argv = [sys.executable, str(packer_path), "--input", str(effective_input), "--output", str(out_path)]
        if name and not _extra_has_flag(extra, "--name"):
            argv.extend(["--name", name])
        if fmt_norm != "auto" and not _extra_has_flag(extra, "--quant"):
            argv.extend(["--quant", fmt_norm])
        if device and not _extra_has_flag(extra, "--device"):
            argv.extend(["--device", device])
    elif spec.family == "ple_df11":
        if not (effective_input.is_file() or (effective_input.is_dir() and (effective_input / "model.safetensors.index.json").is_file())):
            missing_required.append("ple_safetensors_input")
            warnings.append(
                "pack_ple_df11.py requires a PLE FP8/BF16 .safetensors file or sharded HF checkpoint directory (with model.safetensors.index.json) as --input."
            )
        argv = [sys.executable, str(packer_path), "--input", str(effective_input), "--output", str(out_path)]
    elif spec.family == "vision_section":
        if not effective_input.is_dir():
            missing_required.append("vision_ckpt_dir")
            warnings.append("pack_vision_jane.py requires an HF checkpoint directory as --ckpt-dir.")
        argv = [sys.executable, str(packer_path), "--ckpt-dir", str(effective_input), "--out", str(out_path)]
        if fmt_norm != "auto" and not _extra_has_flag(extra, "--dtype"):
            argv.extend(["--dtype", fmt_norm])
        if family_override and not _extra_has_flag(extra, "--arch"):
            ov_norm = family_override.strip().lower()
            if ov_norm in ("muse_vision", "pixtral", "qwen_vl"):
                argv.extend(["--arch", ov_norm])
    elif spec.family == "mxfp4_ue8m0":
        if not effective_input.exists():
            missing_required.append("mxfp4_input")
            warnings.append("pack_mxfp4_jane.py requires a safetensors directory or file as --input.")
        argv = [sys.executable, str(packer_path), "--input", str(effective_input), "--out", str(out_path)]
        if not _extra_has_flag(extra, "--verify"):
            argv.append("--verify")
    else:
        raise AutoDetectError(f"Unhandled family {spec.family!r}")

    if spec.dispatch_mode == "subprocess" and extra:
        argv.extend(extra)

    input_ok = effective_input.exists() and packer_path.is_file() and not missing_required
    plan: dict[str, Any] = {
        "family": spec.family,
        "role": spec.role,
        "source_format": det.source_format,
        "format": fmt_norm,
        "packer": spec.packer,
        "packer_path": str(packer_path),
        "dispatch_mode": spec.dispatch_mode,
        "argv": argv,
        "expected_magic_group": spec.expected_magic_group,
        "effective_input": str(effective_input),
        "outputs": outputs,
        "input_validation": {
            "ok": input_ok,
            "input_exists": effective_input.exists(),
            "packer_exists": packer_path.is_file(),
            "missing_required": missing_required,
            "warnings": warnings,
        },
        "detection": {
            "overridden": det.overridden,
            "optimize_optc": det.optimize_optc,
            "signals": det.signals,
            "inspected": insp.to_summary_dict(),
        },
    }
    if cal_mix != "default":
        cal_profile = build_calibration_profile(cal_mix)
        cal_sidecar = calibration_out if calibration_out is not None else Path(f"{out_path}.calibration.json")
        plan["calibration"] = {
            "mix": cal_mix,
            "standard": cal_profile["standard"],
            "seed": cal_profile["seed"],
            "preserve_thinking": cal_profile["preserve_thinking"],
            "domain_weights": cal_profile["domain_weights"],
            "imatrix_options": cal_profile["imatrix_options"],
            "num_seed_samples": len(cal_profile["samples"]),
            "profile_sha256": cal_profile["profile_sha256"],
            "profile_path": str(cal_sidecar),
            "profile_file": cal_sidecar.name,
            "env": {
                "PHYLOTIC_CALIBRATION_MIX": cal_mix,
                "PHYLOTIC_CALIBRATION_PROFILE": str(cal_sidecar),
                "PHYLOTIC_CALIBRATION_SHA256": cal_profile["profile_sha256"],
            },
        }
    return plan


# ============================================================================
# `vocab_block_v1` Library Wrapper (Zero Codec Duplication -> `VBLKv001`)
# ============================================================================
def _load_pack_vocab_block_module() -> Any:
    mod_path = TOOLS_DIR / "pack_vocab_block_v1.py"
    spec = importlib.util.spec_from_file_location("pack_vocab_block_v1", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_pack_vision_jane_module() -> Any:
    mod_path = TOOLS_DIR / "pack_vision_jane.py"
    spec = importlib.util.spec_from_file_location("pack_vision_jane", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_bf16_embed_u16(input_path: Path) -> Any:
    import numpy as np

    if input_path.suffix.lower() == ".npy":
        arr = np.load(input_path)
        if arr.ndim != 2 or arr.dtype != np.uint16:
            raise ValueError(f"Expected 2D uint16 BF16 array in {input_path.name}, got {arr.dtype} {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.uint16)

    if input_path.suffix.lower() == ".safetensors":
        hdr, _ = _read_safetensors_header(input_path)
        embed_key = next((k for k in _EMBED_KEYS if k in hdr), None)
        if embed_key is None:
            raise ValueError(f"Missing BF16 embed_tokens tensor in {input_path.name} (keys={list(hdr.keys())[:8]})")
        info = hdr[embed_key]
        if info["dtype"] != "BF16" or len(info["shape"]) != 2:
            raise ValueError(f"{embed_key}: expected 2D BF16, got {info['dtype']} {info['shape']}")
        v_dim, h_dim = int(info["shape"][0]), int(info["shape"][1])
        if v_dim <= 0 or h_dim <= 0:
            raise ValueError(f"{embed_key}: invalid shape {info['shape']} in {input_path.name}")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{embed_key}: missing/invalid data_offsets in {input_path.name}")
        s_off, e_off = int(offsets[0]), int(offsets[1])
        expected_bytes = v_dim * h_dim * 2
        if s_off < 0 or e_off < s_off or (e_off - s_off) != expected_bytes:
            raise ValueError(
                f"{embed_key}: invalid byte range [{s_off}, {e_off}) for {v_dim}x{h_dim} BF16 "
                f"(expected {expected_bytes} B) in {input_path.name}"
            )
        file_size = input_path.stat().st_size
        with input_path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            abs_start = 8 + hdr_len + s_off
            if abs_start + expected_bytes > file_size:
                raise ValueError(
                    f"{embed_key}: payload [{abs_start}, {abs_start + expected_bytes}) exceeds file size {file_size}"
                )
            fh.seek(abs_start)
            raw = fh.read(expected_bytes)
            if len(raw) != expected_bytes:
                raise ValueError(f"{embed_key}: short read ({len(raw)} < {expected_bytes} B) in {input_path.name}")
        return np.frombuffer(raw, dtype=np.uint16).reshape(v_dim, h_dim).copy()

    # Check if input is an existing `.jane`/`.optc` container containing `embed_tokens.weight` (FMT_BF16=0)
    peek = _peek_jane_header_and_meta(input_path)
    if peek is not None:
        file_size = input_path.stat().st_size
        with input_path.open("rb") as fh:
            _, _, n_tens, dir_off, _, _, _, _ = struct.unpack(JANE_HDR_FMT, fh.read(JANE_HDR_SIZE))
            fh.seek(dir_off)
            for _ in range(n_tens):
                nb, fmt_id, ndim, _, s0, s1, _s2, _s3, off, nbytes, _chk = struct.unpack(
                    JANE_ENT_FMT, fh.read(JANE_ENT_SIZE)
                )
                nm = nb.split(b"\x00", 1)[0].decode("utf-8")
                if nm == "embed_tokens.weight":
                    if fmt_id != 0 or ndim != 2:
                        raise ValueError(f"embed_tokens.weight in {input_path.name} is not 2D BF16 (fmt={fmt_id}, ndim={ndim})")
                    expected_bytes = int(s0) * int(s1) * 2
                    if int(s0) <= 0 or int(s1) <= 0 or int(nbytes) != expected_bytes or int(off) + int(nbytes) > file_size:
                        raise ValueError(
                            f"embed_tokens.weight in {input_path.name} has invalid bounds (shape=({s0},{s1}), off={off}, nbytes={nbytes}, size={file_size})"
                        )
                    fh.seek(off)
                    raw = fh.read(expected_bytes)
                    if len(raw) != expected_bytes:
                        raise ValueError(f"embed_tokens.weight in {input_path.name}: short read ({len(raw)} < {expected_bytes} B)")
                    return np.frombuffer(raw, dtype=np.uint16).reshape(s0, s1).copy()
        raise ValueError(f"Container {input_path.name} does not contain embed_tokens.weight")

    raise ValueError(f"Unsupported input for vocab_block_v1: {input_path.name} (expected .safetensors, .jane/.optc, or .npy)")


def write_vblk_container(out_path: Path, packed: dict[str, Any]) -> dict[str, Any]:
    """Writes canonical `VBLKv001` binary container with 64-byte section alignment & FNV-1a-64 header CRC."""
    sm8_raw = packed["sm8"].tobytes()
    exp_raw = packed["exp_stream"].tobytes()
    row_raw = packed["row_byte_off"].tobytes()
    chk_raw = packed["chunk_rel_byte"].tobytes()
    lut_raw = packed["dec_lut"].tobytes()
    v_dim, h_dim = int(packed["sm8"].shape[0]), int(packed["sm8"].shape[1])

    sm8_off = align_up(VBLK_HDR_SIZE, 64)
    exp_off = align_up(sm8_off + len(sm8_raw), 64)
    row_off = align_up(exp_off + len(exp_raw), 64)
    chk_off = align_up(row_off + len(row_raw), 64)
    lut_off = align_up(chk_off + len(chk_raw), 64)
    total_bytes = align_up(lut_off + len(lut_raw), 64)

    pre_crc = struct.pack(
        VBLK_PRE_CRC_FMT,
        VBLK_MAGIC,
        VBLK_VERSION,
        v_dim,
        h_dim,
        VBLK_CHUNK_ELEMS,
        sm8_off,
        len(sm8_raw),
        exp_off,
        len(exp_raw),
        row_off,
        len(row_raw),
        chk_off,
        len(chk_raw),
        lut_off,
        len(lut_raw),
        total_bytes,
    )
    crc = fnv1a_64(pre_crc)
    hdr = pre_crc + struct.pack("<Q8s", crc, b"\x00" * 8)
    assert len(hdr) == VBLK_HDR_SIZE

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(hdr)
        for off, blob in (
            (sm8_off, sm8_raw),
            (exp_off, exp_raw),
            (row_off, row_raw),
            (chk_off, chk_raw),
            (lut_off, lut_raw),
        ):
            pad = off - fh.tell()
            if pad > 0:
                fh.write(b"\x00" * pad)
            fh.write(blob)
        tail_pad = total_bytes - fh.tell()
        if tail_pad > 0:
            fh.write(b"\x00" * tail_pad)

    return {
        "vocab_size": v_dim,
        "hidden_size": h_dim,
        "total_bytes": total_bytes,
        "header_crc_fnv1a": f"0x{crc:016X}",
    }


def _execute_vocab_block_v1(effective_input: Path, out_path: Path, *, quiet: bool = False) -> None:
    vb = _load_pack_vocab_block_module()
    bf16_u16 = _read_bf16_embed_u16(effective_input)
    packed = vb.encode_bf16_vocab_block_v1(bf16_u16)
    info = write_vblk_container(out_path, packed)
    if not quiet:
        print(
            f"[CONVERT_AUTO] Packed vocab_block_v1 ({info['vocab_size']}x{info['hidden_size']}, "
            f"{info['total_bytes']:,} B) -> {out_path.name}",
            flush=True,
        )


# ============================================================================
# Post-Pack & Standalone Binary Verification (`--verify`) + SHA-256 Manifest
# ============================================================================
def _verify_jane_container(path: Path, size: int) -> dict[str, Any]:
    if size < JANE_HDR_SIZE:
        raise VerificationError(f"{path.name}: file too small ({size} B < {JANE_HDR_SIZE} B header)")
    with path.open("rb") as fh:
        hdr_raw = fh.read(JANE_HDR_SIZE)
        magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            JANE_HDR_FMT, hdr_raw
        )
        if magic not in VALID_JANE_MAGICS:
            raise VerificationError(f"{path.name}: invalid .jane/.optc magic {magic!r}")
        if ver != 1:
            raise VerificationError(f"{path.name}: unsupported container version {ver}")
        if total_bytes != size:
            raise VerificationError(
                f"{path.name}: header total_bytes ({total_bytes}) != actual file size ({size})"
            )
        if meta_bytes == 0 or meta_off < JANE_HDR_SIZE or meta_off + meta_bytes > size:
            raise VerificationError(
                f"{path.name}: metadata range [{meta_off}, {meta_off + meta_bytes}) out of bounds ({size})"
            )
        dir_end = dir_off + n_tens * JANE_ENT_SIZE
        if dir_off < JANE_HDR_SIZE or data_off < JANE_HDR_SIZE or dir_end > size or data_off > size:
            raise VerificationError(
                f"{path.name}: directory/data offsets out of bounds (dir_off={dir_off}, dir_end={dir_end}, data_off={data_off}, size={size})"
            )
        fh.seek(meta_off)
        meta_raw = fh.read(meta_bytes)
        if len(meta_raw) != meta_bytes:
            raise VerificationError(f"{path.name}: truncated metadata JSON ({len(meta_raw)} < {meta_bytes})")
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VerificationError(f"{path.name}: corrupted metadata JSON: {exc}") from exc
        if not isinstance(meta, dict):
            raise VerificationError(f"{path.name}: metadata JSON must be an object")

        fh.seek(dir_off)
        for idx in range(n_tens):
            ent_raw = fh.read(JANE_ENT_SIZE)
            if len(ent_raw) != JANE_ENT_SIZE:
                raise VerificationError(f"{path.name}: truncated directory entry #{idx}")
            nb, _fmt, ndim, _res, _s0, _s1, _s2, _s3, off, nbytes, _chk = struct.unpack(JANE_ENT_FMT, ent_raw)
            tname = nb.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            if ndim > 4:
                raise VerificationError(f"{path.name}: tensor {tname!r} invalid ndim={ndim}")
            if nbytes > 0 and (off < data_off or off + nbytes > size):
                raise VerificationError(
                    f"{path.name}: tensor {tname!r} payload [{off}, {off + nbytes}) out of bounds (data_off={data_off}, size={size})"
                )

    header_info: dict[str, Any] = {
        "version": int(ver),
        "n_tensors": int(n_tens),
        "arch": meta.get("arch"),
        "arch_family": meta.get("arch_family"),
        "schema_version": meta.get("schema_version", 1),
    }
    ms_obj = meta.get("model_shape")
    if isinstance(ms_obj, dict) and isinstance(ms_obj.get("lastkv"), dict) and ms_obj["lastkv"].get("enabled"):
        lk = ms_obj["lastkv"]
        header_info["lastkv"] = {
            "enabled": True,
            "donor_layers": lk.get("donor_layers", []),
            "num_consumers": len(lk.get("consumer_to_donor", {})),
            "prev_chunk_mode": lk.get("prev_chunk_mode", "sliding_1c"),
            "chunk_size": lk.get("chunk_size", 0),
            "sink_tokens": lk.get("sink_tokens", 0),
            "use_cross_head_dual_donor": bool(lk.get("use_cross_head_dual_donor", False)),
            "use_dyn_adapter": bool(lk.get("use_dyn_adapter", False)),
            "dyn_rank": lk.get("dyn_rank", 0),
        }

    if meta.get("section") == "vision":
        pvj = _load_pack_vision_jane_module()
        try:
            vinfo = pvj.verify_vision_jane(path)
        except Exception as exc:
            raise VerificationError(f"{path.name}: vision section deep verification failed: {exc}") from exc
        header_info["section"] = "vision"
        header_info["vision_arch"] = vinfo.get("arch")
        header_info["text_hidden_size"] = vinfo.get("text_hidden_size")

    return {
        "format_kind": "jane",
        "magic_group": "jane",
        "magic": magic.decode("ascii"),
        "header": header_info,
    }


def _verify_ple_df11(path: Path, size: int) -> dict[str, Any]:
    if size < OPDF11_HDR_SIZE:
        raise VerificationError(f"{path.name}: OPDF11v1 file too small ({size} B < {OPDF11_HDR_SIZE} B)")
    with path.open("rb") as fh:
        hdr_raw = fh.read(OPDF11_HDR_SIZE)
    unpacked = struct.unpack(OPDF11_HDR_FMT, hdr_raw)
    assert len(unpacked) == 72
    magic = unpacked[0]
    ver = unpacked[1]
    head_dim = unpacked[3]
    n_shards = unpacked[4]
    shard_rows = unpacked[5]
    total_rows = unpacked[6]
    (
        sm_off,
        sm_bytes,
        sb_off,
        sb_bytes,
        rl_off,
        rl_bytes,
        exp_off,
        exp_bytes,
        exp_pad_bytes,
        crc,
    ) = unpacked[61:71]
    if magic != OPDF11_MAGIC or ver != 1:
        raise VerificationError(f"{path.name}: invalid OPDF11v1 magic/version ({magic!r}, v={ver})")
    calc_crc = fnv1a_64(hdr_raw[:OPDF11_PRE_CRC_SIZE])
    if calc_crc != crc:
        raise VerificationError(f"{path.name}: OPDF11v1 header CRC mismatch 0x{calc_crc:016X} != 0x{crc:016X}")
    for label, off, nb in (
        ("sm_data", sm_off, sm_bytes),
        ("sb_off", sb_off, sb_bytes),
        ("row_len", rl_off, rl_bytes),
        ("exp_stream", exp_off, exp_pad_bytes),
    ):
        if off < OPDF11_HDR_SIZE or off + nb > size:
            raise VerificationError(f"{path.name}: OPDF11v1 section {label} [{off}, {off + nb}) out of bounds ({size})")
    if exp_bytes > exp_pad_bytes:
        raise VerificationError(f"{path.name}: OPDF11v1 exp_stream_bytes ({exp_bytes}) > padded ({exp_pad_bytes})")
    return {
        "format_kind": "ple_df11",
        "magic_group": "ple",
        "magic": magic.decode("ascii"),
        "header": {
            "version": int(ver),
            "head_dim": int(head_dim),
            "n_shards": int(n_shards),
            "shard_rows": int(shard_rows),
            "total_rows": int(total_rows),
            "header_crc_fnv1a": f"0x{crc:016X}",
        },
    }


def _verify_ple_ng3(path: Path, size: int) -> dict[str, Any]:
    if size < OPNG3_HDR_SIZE or (size % SECTOR_ALIGN) != 0:
        raise VerificationError(f"{path.name}: OPNG3v01 file size {size} must be >= {OPNG3_HDR_SIZE} and 4 KiB-aligned")
    with path.open("rb") as fh:
        hdr_raw = fh.read(OPNG3_HDR_SIZE)
    unpacked = struct.unpack(OPNG3_HDR_FMT, hdr_raw)
    magic = unpacked[0]
    ver = unpacked[1]
    trellis_k, head_dim, row_bytes, num_heads, n_shards, mul1 = unpacked[3:9]
    shard_rows, total_rows, data_off, data_bytes, hb_off, hb_bytes = unpacked[11:17]
    crc = unpacked[52]
    if magic != OPNG3_MAGIC or ver != 1:
        raise VerificationError(f"{path.name}: invalid OPNG3v01 magic/version ({magic!r}, v={ver})")
    if mul1 != MUL1_CODEBOOK_MAGIC:
        raise VerificationError(f"{path.name}: OPNG3v01 bad mul1 0x{mul1:08X}")
    calc_crc = fnv1a_64(hdr_raw[:OPNG3_PRE_CRC_SIZE])
    if calc_crc != crc:
        raise VerificationError(f"{path.name}: OPNG3v01 header CRC mismatch 0x{calc_crc:016X} != 0x{crc:016X}")
    if data_off < OPNG3_HDR_SIZE or (data_off % SECTOR_ALIGN) != 0 or data_bytes != total_rows * row_bytes:
        raise VerificationError(f"{path.name}: OPNG3v01 invalid data_offset={data_off} or data_bytes={data_bytes}")
    expected_size = align_up(data_off + data_bytes, SECTOR_ALIGN)
    if size != expected_size or (hb_bytes > 0 and hb_off < OPNG3_HDR_SIZE) or hb_off + hb_bytes > data_off:
        raise VerificationError(f"{path.name}: OPNG3v01 size {size} != expected {expected_size} or invalid header_bias bounds")
    return {
        "format_kind": "ple_ng3",
        "magic_group": "ple",
        "magic": magic.decode("ascii"),
        "header": {
            "version": int(ver),
            "trellis_k": int(trellis_k),
            "head_dim": int(head_dim),
            "row_bytes": int(row_bytes),
            "num_heads": int(num_heads),
            "n_shards": int(n_shards),
            "shard_rows": int(shard_rows),
            "total_rows": int(total_rows),
            "header_crc_fnv1a": f"0x{crc:016X}",
        },
    }


def _verify_vblk(path: Path, size: int) -> dict[str, Any]:
    if size < VBLK_HDR_SIZE:
        raise VerificationError(f"{path.name}: VBLKv001 file too small ({size} B < {VBLK_HDR_SIZE} B)")
    with path.open("rb") as fh:
        hdr_raw = fh.read(VBLK_HDR_SIZE)
    unpacked = struct.unpack(VBLK_HDR_FMT, hdr_raw)
    magic, ver, v_dim, h_dim, chunk_elems = unpacked[:5]
    sm8_off, sm8_b, exp_off, exp_b, row_off, row_b, chk_off, chk_b, lut_off, lut_b, total_bytes = unpacked[5:16]
    crc = unpacked[16]
    if magic != VBLK_MAGIC or ver != VBLK_VERSION:
        raise VerificationError(f"{path.name}: invalid VBLKv001 magic/version ({magic!r}, v={ver})")
    calc_crc = fnv1a_64(hdr_raw[:VBLK_PRE_CRC_SIZE])
    if calc_crc != crc:
        raise VerificationError(f"{path.name}: VBLKv001 header CRC mismatch 0x{calc_crc:016X} != 0x{crc:016X}")
    if total_bytes != size:
        raise VerificationError(f"{path.name}: VBLKv001 total_bytes ({total_bytes}) != actual size ({size})")
    if v_dim == 0 or h_dim == 0 or chunk_elems != VBLK_CHUNK_ELEMS or (h_dim % chunk_elems) != 0:
        raise VerificationError(f"{path.name}: VBLKv001 invalid geometry V={v_dim}, H={h_dim}, chunk={chunk_elems}")
    if lut_b != VBLK_LUT_BYTES:
        raise VerificationError(f"{path.name}: VBLKv001 dec_lut_bytes ({lut_b}) != {VBLK_LUT_BYTES}")
    expected_sm8_b = v_dim * h_dim
    expected_row_b = (v_dim + 1) * 4
    expected_chk_b = v_dim * (h_dim // chunk_elems) * 2
    if sm8_b != expected_sm8_b or row_b != expected_row_b or chk_b != expected_chk_b:
        raise VerificationError(
            f"{path.name}: VBLKv001 section size mismatch (sm8={sm8_b} vs {expected_sm8_b}, "
            f"row={row_b} vs {expected_row_b}, chk={chk_b} vs {expected_chk_b})"
        )
    for label, off, nb in (
        ("sm8", sm8_off, sm8_b),
        ("exp_stream", exp_off, exp_b),
        ("row_byte_off", row_off, row_b),
        ("chunk_rel_byte", chk_off, chk_b),
        ("dec_lut", lut_off, lut_b),
    ):
        if off < VBLK_HDR_SIZE or off + nb > size:
            raise VerificationError(f"{path.name}: VBLKv001 section {label} [{off}, {off + nb}) out of bounds ({size})")
    return {
        "format_kind": "vocab_block_v1",
        "magic_group": "vblk",
        "magic": magic.decode("ascii"),
        "header": {
            "version": int(ver),
            "vocab_size": int(v_dim),
            "hidden_size": int(h_dim),
            "chunk_elems": int(chunk_elems),
            "header_crc_fnv1a": f"0x{crc:016X}",
        },
    }


def _verify_opme(path: Path, size: int) -> dict[str, Any]:
    if size < 4096 or (size % SECTOR_ALIGN) != 0:
        raise VerificationError(f"{path.name}: OPMEv001 file size {size} must be >= 4096 and 4 KiB-aligned")
    with path.open("rb") as fh:
        hdr_raw = fh.read(80)
    if len(hdr_raw) < 80:
        raise VerificationError(f"{path.name}: truncated OPMEv001 header")
    magic, ver, act_kind, n_layers, n_exp, h_dim, i_dim, slab_b, data_off, total_slabs, crc = struct.unpack(
        "<8sIIIIIIQQQQ", hdr_raw[:64]
    )
    if magic != b"OPMEv001" or ver not in (1, 2):
        raise VerificationError(f"{path.name}: invalid OPMEv001 magic/version ({magic!r}, v={ver})")
    calc_crc = fnv1a_64(hdr_raw[:56])
    if calc_crc != crc:
        raise VerificationError(f"{path.name}: OPMEv001 header CRC mismatch 0x{calc_crc:016X} != 0x{crc:016X}")
    quant_kind, exl3_bits_x2 = 0, 0
    if ver == 2:
        quant_kind, exl3_bits_x2, ext_crc = struct.unpack("<IIQ", hdr_raw[64:80])
        calc_ext = fnv1a_64(hdr_raw[64:72])
        if calc_ext != ext_crc:
            raise VerificationError(f"{path.name}: OPMEv001 v2 ext CRC mismatch 0x{calc_ext:016X} != 0x{ext_crc:016X}")
        if quant_kind not in (0, 1, 2):
            raise VerificationError(f"{path.name}: OPMEv001 v2 unknown quant_kind={quant_kind}")
    if data_off < 4096 or (data_off % SECTOR_ALIGN) != 0 or slab_b == 0 or (slab_b % SECTOR_ALIGN) != 0:
        raise VerificationError(f"{path.name}: OPMEv001 invalid alignment data_off={data_off}, slab_bytes={slab_b}")
    if total_slabs != n_layers * n_exp:
        raise VerificationError(f"{path.name}: OPMEv001 total_slabs={total_slabs} != {n_layers}*{n_exp}")
    expected_size = data_off + total_slabs * slab_b
    if size < expected_size:
        raise VerificationError(f"{path.name}: OPMEv001 truncated ({size} B < expected {expected_size} B)")
    return {
        "format_kind": "opme",
        "magic_group": "opme",
        "magic": magic.decode("ascii"),
        "header": {
            "version": int(ver),
            "act_kind": int(act_kind),
            "num_layers": int(n_layers),
            "num_experts": int(n_exp),
            "hidden_size": int(h_dim),
            "moe_intermediate_size": int(i_dim),
            "slab_bytes": int(slab_b),
            "quant_kind": int(quant_kind),
            "exl3_bits_x2": int(exl3_bits_x2),
            "header_crc_fnv1a": f"0x{crc:016X}",
        },
    }


def verify_artifact(path: Path, *, expected_magic_group: str | None = None) -> dict[str, Any]:
    """Verifies artifact existence, non-empty size, valid Phylotic magic/header structure, and SHA-256."""
    if not path.exists():
        raise VerificationError(f"Output artifact does not exist: {path.name}")
    if not path.is_file():
        raise VerificationError(f"Output artifact is not a regular file: {path.name}")
    size = path.stat().st_size
    if size <= 0:
        raise VerificationError(f"Output artifact is empty (0 bytes): {path.name}")

    with path.open("rb") as fh:
        magic = fh.read(8)
    if len(magic) < 8:
        raise VerificationError(f"{path.name}: truncated artifact ({size} B < 8 B magic)")

    if magic in VALID_JANE_MAGICS:
        details = _verify_jane_container(path, size)
    elif magic == OPDF11_MAGIC:
        details = _verify_ple_df11(path, size)
    elif magic == OPNG3_MAGIC:
        details = _verify_ple_ng3(path, size)
    elif magic == VBLK_MAGIC:
        details = _verify_vblk(path, size)
    elif magic == b"OPMEv001":
        details = _verify_opme(path, size)
    else:
        raise VerificationError(
            f"{path.name}: unrecognized magic header {magic!r} "
            f"(expected JANEv001, OPTCv001, OPDF11v1, OPNG3v01, VBLKv001, or OPMEv001)"
        )

    if expected_magic_group is not None and details["magic_group"] != expected_magic_group:
        raise VerificationError(
            f"{path.name}: expected magic group {expected_magic_group!r}, got {details['magic_group']!r} ({details['magic']})"
        )

    # For AFMoE or M5-tiered Flash-Next `.jane` containers, also verify the companion `.opme` expert pack!
    companion_opme_info: dict[str, Any] | None = None
    if magic in VALID_JANE_MAGICS:
        peek = _peek_jane_header_and_meta(path)
        meta = peek[1] if peek is not None else {}
        arch_low = str(meta.get("arch", "")).lower()
        fam_low = str(meta.get("arch_family", "")).lower()
        if arch_low == "afmoe":
            n_layers_m = int(meta.get("n_layers", 0))
            n_dense_m = int(meta.get("num_dense_layers", 0))
            if n_layers_m > n_dense_m:
                opme_path = path.with_suffix(".opme")
                if not opme_path.exists():
                    raise VerificationError(f"{path.name}: missing companion AFMoE expert pack {opme_path.name}")
                companion_opme_info = _verify_opme(opme_path, opme_path.stat().st_size)
        elif arch_low == "minimax_m2" or fam_low == "minimax_m2":
            opme_file = meta.get("tiered_opme_file")
            if opme_file:
                opme_str = str(opme_file)
                if (
                    Path(opme_str).is_absolute()
                    or "/" in opme_str
                    or "\\" in opme_str
                    or ":" in opme_str
                    or ".." in Path(opme_str).parts
                    or opme_str != Path(opme_str).name
                ):
                    raise VerificationError(
                        f"{path.name}: unsafe tiered_opme_file metadata {opme_str!r} (must be a bare sibling filename)"
                    )
                opme_path = path.parent / opme_str
            else:
                opme_path = path.with_suffix(".opme")
            if not opme_path.exists():
                raise VerificationError(f"{path.name}: missing companion MiniMax-M2 expert pack {opme_path.name}")
            if not opme_path.resolve().is_relative_to(path.parent.resolve()):
                raise VerificationError(f"{path.name}: companion {opme_path.name} escapes container directory via symlink")
            companion_opme_info = _verify_opme(opme_path, opme_path.stat().st_size)
            oh = companion_opme_info["header"]
            exp_fmt_to_qk = {"mxfp4": 0, "exl3_mul1": 1, "exl3_mcg": 2}
            ef_m = str(meta.get("expert_format", "")).lower()
            if ef_m in exp_fmt_to_qk and int(oh["quant_kind"]) != exp_fmt_to_qk[ef_m]:
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} quant_kind={oh['quant_kind']} != expected {exp_fmt_to_qk[ef_m]} for {ef_m}"
                )
            if "n_layers" in meta and int(oh["num_layers"]) != int(meta["n_layers"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} num_layers={oh['num_layers']} != .jane {meta['n_layers']}"
                )
            if "num_local_experts" in meta and int(oh["num_experts"]) != int(meta["num_local_experts"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} num_experts={oh['num_experts']} != .jane {meta['num_local_experts']}"
                )
            if "hidden_size" in meta and int(oh["hidden_size"]) != int(meta["hidden_size"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} hidden_size={oh['hidden_size']} != .jane {meta['hidden_size']}"
                )
            if "intermediate_size" in meta and int(oh["moe_intermediate_size"]) != int(meta["intermediate_size"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} moe_intermediate_size={oh['moe_intermediate_size']} != .jane {meta['intermediate_size']}"
                )
            if "tiered_opme_slab_bytes" in meta and int(oh["slab_bytes"]) != int(meta["tiered_opme_slab_bytes"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} slab_bytes={oh['slab_bytes']} != .jane {meta['tiered_opme_slab_bytes']}"
                )
            if "tiered_opme_bits_x2" in meta and int(oh["exl3_bits_x2"]) != int(meta["tiered_opme_bits_x2"]):
                raise VerificationError(
                    f"{path.name}: companion {opme_path.name} exl3_bits_x2={oh['exl3_bits_x2']} != .jane {meta['tiered_opme_bits_x2']}"
                )
        elif arch_low == "flash_next_exl3" or fam_low == "flash_next_exl3":
            ms = meta.get("model_shape") if isinstance(meta.get("model_shape"), dict) else {}
            ms_tier = str(ms.get("expert_tier", "")).lower()
            tier_name = str(meta.get("expert_tier", ms_tier)).lower()
            opme_file = meta.get("tiered_opme_file")
            if opme_file or tier_name == "pinned_ram_rotation":
                if opme_file:
                    opme_str = str(opme_file)
                    if Path(opme_str).is_absolute() or "/" in opme_str or "\\" in opme_str or ".." in Path(opme_str).parts or opme_str != Path(opme_str).name:
                        raise VerificationError(
                            f"{path.name}: unsafe tiered_opme_file metadata {opme_str!r} (must be a bare sibling filename)"
                        )
                    opme_path = path.parent / opme_str
                else:
                    opme_path = path.with_suffix(".opme")
                if not opme_path.exists():
                    raise VerificationError(f"{path.name}: missing companion Flash-Next M5 expert pack {opme_path.name}")
                companion_opme_info = _verify_opme(opme_path, opme_path.stat().st_size)
                oh = companion_opme_info["header"]
                if int(oh["quant_kind"]) != 1:
                    raise VerificationError(f"{path.name}: companion {opme_path.name} quant_kind={oh['quant_kind']} != 1 (EXL3_MUL1)")
                if "tiered_opme_bits_x2" in meta and int(oh["exl3_bits_x2"]) != int(meta["tiered_opme_bits_x2"]):
                    raise VerificationError(
                        f"{path.name}: companion {opme_path.name} exl3_bits_x2={oh['exl3_bits_x2']} != .jane {meta['tiered_opme_bits_x2']}"
                    )
                if "tiered_opme_slab_bytes" in meta and int(oh["slab_bytes"]) != int(meta["tiered_opme_slab_bytes"]):
                    raise VerificationError(
                        f"{path.name}: companion {opme_path.name} slab_bytes={oh['slab_bytes']} != .jane {meta['tiered_opme_slab_bytes']}"
                    )
                if "n_layers" in meta and int(oh["num_layers"]) != int(meta["n_layers"]):
                    raise VerificationError(
                        f"{path.name}: companion {opme_path.name} num_layers={oh['num_layers']} != .jane {meta['n_layers']}"
                    )
                if "hidden_size" in meta and int(oh["hidden_size"]) != int(meta["hidden_size"]):
                    raise VerificationError(
                        f"{path.name}: companion {opme_path.name} hidden_size={oh['hidden_size']} != .jane {meta['hidden_size']}"
                    )

    sha256_hex = compute_sha256_streaming(path)
    res = {
        "verified": True,
        "artifact": path.name,
        "size_bytes": int(size),
        "sha256": sha256_hex,
        "format_kind": details["format_kind"],
        "magic_group": details["magic_group"],
        "magic": details["magic"],
        "header": details["header"],
    }
    if companion_opme_info is not None:
        res["companion_opme"] = companion_opme_info["header"]
    return res


def emit_sha256_and_manifest(
    out_path: Path,
    verify_info: dict[str, Any],
    *,
    plan: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Writes strictly public-hygiene-clean `<out>.sha256` and `<out>.manifest.json` (basenames only!)."""
    artifact_name = out_path.name
    sha256_hex = str(verify_info["sha256"])

    sha_path = Path(f"{out_path}.sha256")
    sha_path.write_text(f"{sha256_hex}  {artifact_name}\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "tool": "convert_auto.py",
        "artifact": artifact_name,
        "size_bytes": int(verify_info["size_bytes"]),
        "sha256": sha256_hex,
        "format_kind": verify_info["format_kind"],
        "magic_group": verify_info["magic_group"],
        "magic": verify_info["magic"],
        "header": verify_info["header"],
    }
    if plan is not None:
        manifest["family"] = plan["family"]
        manifest["role"] = plan["role"]
        manifest["source_format"] = plan["source_format"]
        manifest["format"] = plan["format"]
        manifest["packer"] = Path(str(plan["packer"])).name
        cal = plan.get("calibration")
        if isinstance(cal, dict) and cal.get("mix") and cal.get("mix") != "default":
            manifest["calibration_mix"] = str(cal["mix"])
            manifest["calibration_standard"] = str(cal["standard"])
            manifest["calibration_profile_file"] = Path(str(cal["profile_file"])).name
            manifest["calibration_profile_sha256"] = str(cal["profile_sha256"])
            manifest["calibration_domain_weights"] = dict(cal["domain_weights"])

    manifest_path = Path(f"{out_path}.manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha_path, manifest_path


# ============================================================================
# CLI Entry Point (Supports Both Direct Flags & `convert --auto ...`)
# ============================================================================
def _split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1 :]
    return list(argv), []


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="convert_auto.py",
        description="Universal auto-detecting .jane / .ple / .vblk converter unifying all tools/pack_*.py packers.",
    )
    ap.add_argument(
        "--auto",
        "--input",
        "-i",
        dest="auto_input",
        type=Path,
        default=None,
        help="Input HF checkpoint directory, .safetensors file, or .jane/.optc container to auto-detect and convert",
    )
    ap.add_argument(
        "--out",
        "--output",
        "-o",
        dest="out_path",
        type=Path,
        default=None,
        help="Output artifact path (.jane, .ple, .vblk), or target path for standalone --verify",
    )
    ap.add_argument(
        "--family",
        type=str,
        default=None,
        help=f"Explicit model/artifact family override ({supported_families_help()})",
    )
    ap.add_argument(
        "--format",
        dest="fmt",
        type=str,
        default="auto",
        help="Target quantization/output format (default: auto; family-specific e.g. nvfp4, bf16, fp8_e4m3, exl3_mul1)",
    )
    ap.add_argument("--device", type=str, default=None, help="Quantization device (cpu or cuda) for supported packers")
    ap.add_argument("--name", type=str, default=None, help="Optional display name for v2 container metadata")
    ap.add_argument(
        "--mtp-path",
        type=Path,
        default=None,
        help="MTP-T1 .safetensors path (required for DMTP drafter if not auto-discovered)",
    )
    ap.add_argument(
        "--ple-out",
        type=Path,
        default=None,
        help="Optional OPNG3v01 .ple output path (for flash_next_exl3)",
    )
    ap.add_argument(
        "--calibration-mix",
        choices=CALIBRATION_MIX_CHOICES,
        default=None,
        help="Optional UD3.5 calibration mix profile for quant packers/imatrix (default: omitted/default; agentic: coding+reasoning+json+multilingual)",
    )
    ap.add_argument(
        "--calibration-out",
        type=Path,
        default=None,
        help="Optional explicit output path for exported calibration profile JSON (default: <out>.calibration.json when --calibration-mix agentic)",
    )
    ap.add_argument(
        "--export-calibration",
        type=Path,
        default=None,
        help="Standalone export of the deterministic calibration profile JSON (defaults to --calibration-mix agentic if omitted)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Inspect & print resolved conversion plan without executing")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON output")
    ap.add_argument(
        "--verify",
        nargs="?",
        const="__TRUE__",
        default=None,
        metavar="ARTIFACT_PATH",
        help="Verify output magic header, structure & streaming SHA-256 (post-pack, or standalone `--verify <path>` / `--verify --out <path>`)",
    )
    ap.add_argument(
        "--emit-sha256",
        action="store_true",
        help="Verify output and write public-hygiene-clean <out>.sha256 + <out>.manifest.json",
    )
    ap.add_argument("--list-families", action="store_true", help="List all supported families, roles, packers & aliases")
    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Subcommand-style compatibility: `convert_auto.py convert --auto ...`
    if raw_argv and raw_argv[0] == "convert":
        raw_argv = raw_argv[1:]

    main_argv, extra_packer_args = _split_passthrough(raw_argv)
    ap = build_arg_parser()
    args = ap.parse_args(main_argv)

    if args.list_families:
        rows = [
            {
                "family": s.family,
                "role": s.role,
                "packer": s.packer,
                "dispatch_mode": s.dispatch_mode,
                "expected_magic_group": s.expected_magic_group,
                "supported_formats": list(s.supported_formats),
                "aliases": list(s.aliases),
                "description": s.description,
            }
            for s in FAMILY_SPECS.values()
        ]
        if args.as_json:
            print(json.dumps({"families": rows}, indent=2))
        else:
            for r in rows:
                print(
                    f"{r['family']:22s} [{r['role']:11s}] -> {r['packer']:30s} "
                    f"formats={','.join(r['supported_formats'])}"
                )
        return 0

    if args.export_calibration is not None and args.auto_input is None:
        mix = args.calibration_mix if args.calibration_mix is not None else "agentic"
        try:
            cal_path, profile = write_calibration_profile(args.export_calibration, mix)
        except AutoDetectError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.as_json:
            print(
                json.dumps(
                    {
                        "calibration_file": cal_path.name,
                        "profile": profile["profile"],
                        "standard": profile["standard"],
                        "profile_sha256": profile["profile_sha256"],
                        "domain_weights": profile["domain_weights"],
                        "num_seed_samples": len(profile["samples"]),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(
                f"[CALIBRATION EXPORT] {cal_path.name} | profile={profile['profile']} "
                f"({profile['standard']}) | samples={len(profile['samples'])} | sha256={profile['profile_sha256']}"
            )
        return 0

    verify_enabled = args.verify is not None
    verify_target = (
        Path(args.verify)
        if (isinstance(args.verify, str) and args.verify != "__TRUE__")
        else args.out_path
    )

    # Standalone verification mode: `--verify <path>` or `--verify --out <path>` (without `--auto`)
    if args.auto_input is None:
        if (verify_enabled or args.emit_sha256) and verify_target is not None:
            expected_group: str | None = None
            if args.family:
                try:
                    expected_group = resolve_family_name(args.family).expected_magic_group
                except AutoDetectError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
            try:
                ver = verify_artifact(verify_target, expected_magic_group=expected_group)
                out_obj: dict[str, Any] = dict(ver)
                if args.emit_sha256:
                    sha_p, man_p = emit_sha256_and_manifest(verify_target, ver)
                    out_obj["sha256_file"] = sha_p.name
                    out_obj["manifest_file"] = man_p.name
                if args.as_json:
                    print(json.dumps(out_obj, indent=2))
                else:
                    print(
                        f"[VERIFY OK] {ver['artifact']} | magic={ver['magic']} ({ver['format_kind']}) | "
                        f"size={ver['size_bytes']:,} B | sha256={ver['sha256']}"
                    )
                return 0
            except VerificationError as exc:
                print(f"[VERIFY FAIL] {exc}", file=sys.stderr)
                return 1
        ap.print_help()
        return 2

    if args.out_path is None:
        print("[convert_auto] --out <output_path> is required with --auto", file=sys.stderr)
        return 2

    effective_cal_mix = args.calibration_mix
    if effective_cal_mix is None and args.export_calibration is not None:
        effective_cal_mix = "agentic"

    try:
        plan = build_conversion_plan(
            input_path=args.auto_input,
            out_path=args.out_path,
            family_override=args.family,
            fmt=args.fmt,
            device=args.device,
            name=args.name,
            mtp_path=args.mtp_path,
            ple_out=args.ple_out,
            calibration_mix=effective_cal_mix,
            calibration_out=args.calibration_out or args.export_calibration,
            extra_packer_args=extra_packer_args,
        )
    except (AutoDetectError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.dry_run:
        if args.as_json:
            print(json.dumps(plan, indent=2))
        else:
            print(
                f"[DRY-RUN] family={plan['family']} role={plan['role']} "
                f"source_format={plan['source_format']} packer={plan['packer']} ({plan['dispatch_mode']})"
            )
            if plan["argv"]:
                print(f"  argv: {' '.join(plan['argv'])}")
            if "calibration" in plan:
                cal = plan["calibration"]
                print(
                    f"  calibration: mix={cal['mix']} ({cal['standard']}) "
                    f"profile={cal['profile_file']} sha256={cal['profile_sha256'][:16]}..."
                )
            if plan["input_validation"]["warnings"]:
                for w in plan["input_validation"]["warnings"]:
                    print(f"  warning: {w}")
        return 0

    if not plan["input_validation"]["ok"]:
        missing = plan["input_validation"]["missing_required"]
        print(
            f"[convert_auto] Refusing to execute {plan['packer']}: missing required inputs {missing}. "
            f"Warnings: {plan['input_validation']['warnings']}",
            file=sys.stderr,
        )
        return 2

    # Ensure parent output directories exist before dispatching
    for out_spec in plan["outputs"]:
        Path(out_spec["path"]).parent.mkdir(parents=True, exist_ok=True)

    # Export opt-in calibration profile sidecar & build subprocess env when requested
    sub_env: dict[str, str] | None = None
    if "calibration" in plan:
        cal = plan["calibration"]
        write_calibration_profile(Path(cal["profile_path"]), cal["mix"])
        sub_env = os.environ.copy()
        sub_env.update(cal["env"])

    # Execute conversion
    if plan["dispatch_mode"] == "library":
        try:
            _execute_vocab_block_v1(Path(plan["effective_input"]), args.out_path, quiet=args.as_json)
        except Exception as exc:
            print(f"[convert_auto] vocab_block_v1 encoding failed: {exc}", file=sys.stderr)
            return 1
    else:
        sub_stdout: Any = None
        if args.as_json:
            try:
                sys.stderr.fileno()
                sub_stdout = sys.stderr
            except (AttributeError, io.UnsupportedOperation):
                sub_stdout = subprocess.DEVNULL
        proc = subprocess.run(
            plan["argv"],
            stdout=sub_stdout,
            env=sub_env,
            check=False,
        )
        if proc.returncode != 0:
            print(
                f"[convert_auto] Packer {plan['packer']} exited with code {proc.returncode}",
                file=sys.stderr,
            )
            return int(proc.returncode)

    # Optional post-pack verification & SHA-256 / manifest emission
    verifications: list[dict[str, Any]] = []
    if verify_enabled or args.emit_sha256:
        for out_spec in plan["outputs"]:
            out_p = Path(out_spec["path"])
            try:
                ver = verify_artifact(out_p, expected_magic_group=out_spec["magic_group"])
            except VerificationError as exc:
                print(f"[VERIFY FAIL] {exc}", file=sys.stderr)
                return 1
            if args.emit_sha256:
                sha_p, man_p = emit_sha256_and_manifest(out_p, ver, plan=plan)
                ver["sha256_file"] = sha_p.name
                ver["manifest_file"] = man_p.name
            verifications.append(ver)

    if args.as_json:
        print(json.dumps({"plan": plan, "verifications": verifications}, indent=2))
    elif verifications:
        for ver in verifications:
            print(
                f"[VERIFY OK] {ver['artifact']} | magic={ver['magic']} ({ver['format_kind']}) | "
                f"size={ver['size_bytes']:,} B | sha256={ver['sha256']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
