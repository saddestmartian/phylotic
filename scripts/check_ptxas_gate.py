#!/usr/bin/env python3
"""Empirical `nvcc -Xptxas=-v` Spill / Stack-Frame / Static-SMEM / Register Gate + Dynamic SMEM Audit.

Protects sm_120a kernel occupancy and zero-spill invariants across refactors and multi-TU splits:
  1. `--generate-baseline <log> --out <json>`:
     Parses an empirical `nvcc -Xptxas=-v` compiler log (handling interleaved MSVC/nvcc warnings
     captured via `> build\\ptxas_report.log 2>&1`), records exact per-kernel ceilings
     (`registers`, `smem_bytes`, `stack_frame_bytes`, `cumulative_stack_bytes`, `lmem_bytes`,
     `spill_stores_bytes`, `spill_loads_bytes`), isolates any pre-existing baseline kernels with
     non-zero spill/stack-frame into an explicit zero-growth `spill_allowlist`, and embeds
     documented per-kernel dynamic SMEM ceilings.
  2. `--check <log> --budgets <json>`:
     Hard-fails if:
       - The log contains 0 compiled kernels (prevents empty/missing log false-greens),
       - Any non-allowlisted kernel (including any newly added kernel) has > 0 bytes of
         `spill stores`, `spill loads`, `stack frame`, `cumulative stack size`, or `lmem`,
       - Any allowlisted pre-existing kernel grows above its recorded baseline spill/stack/lmem,
       - Any baseline kernel regresses in `registers` or static `smem_bytes` above budget,
       - Any newly added kernel exceeds `max_new_kernel_static_smem_bytes` (default 49,152 B).
  3. `--check-dynamic-smem-audit [--repo-root .] [--budgets <json>]`:
     Audits all `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`
     sites and `k*Smem*` / `*_smem_bytes` constexpr declarations across `kernels/*.cuh` and
     `include/optc/*.hpp` against documented per-kernel dynamic SMEM ceilings and the sm_120a
     99 KiB (`101,376 B`) hardware limit.
  4. `--self-test`:
     Runs self-contained CPU unit tests covering all parser & regression failure modes plus
     live dynamic SMEM audit on the repository.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SM120A_MAX_SMEM_BYTES = 101_376  # 99 KiB max dynamic/total SMEM per CTA on sm_120a
DEFAULT_NEW_KERNEL_STATIC_SMEM_LIMIT = 49_152  # 48 KiB default static SMEM limit

# Verified sm_120a per-kernel dynamic SMEM ceilings (P0-1 baseline on main @ 81fb588)
DEFAULT_DYNAMIC_SMEM_BUDGETS: dict[str, dict[str, Any]] = {
    "gdn_ck64_stage1_wy_kernel": {
        "file": "kernels/gdn_tc_prefill.cuh",
        "max_bytes": 68096,
        "notes": "GDN chunk-64 Stage 1 WY prefill (66.5 KiB)",
    },
    "gdn_ck64_stage2_scan_v2_kernel": {
        "file": "kernels/gdn_step_fused.cuh",
        "max_bytes": 62464,
        "notes": "GDN Stage 2 scan v2 (DV=16: 47,616 B; DV=32: 61,952 B)",
    },
    "gdn_ck64_stage2_scan_h2_kernel": {
        "file": "kernels/gdn_step_fused.cuh",
        "max_bytes": 62464,
        "notes": "GDN Stage 2 scan h2 (DV=16: 47,872 B; DV=32: 62,208 B)",
    },
    "gdn_ck64_stage2_scan_r3_kernel": {
        "file": "kernels/gdn_step_fused.cuh",
        "max_bytes": 55296,
        "notes": "GDN Stage 2 scan r3 (DV=16: 47,872 B; DV=32: 54,016 B)",
    },
    "gdn_ck64_stage2_scan_y3_kernel": {
        "file": "kernels/gdn_step_fused.cuh",
        "max_bytes": 55296,
        "notes": "GDN Stage 2 scan y3 (DV=16: 47,744 B; DV=32: 53,888 B)",
    },
    "gdn_ck64_stage2_scan_y3_a5_kernel": {
        "file": "kernels/gdn_stage2_ws_a5.cuh",
        "max_bytes": 55296,
        "notes": "Track A A5 Flash-Next GDN Stage 2 scan y3 (DV=32: 53,888 B, S1||S2 co-resident)",
    },
    "gdn_ck64_stage2_ws_a5_kernel": {
        "file": "kernels/gdn_stage2_ws_a5.cuh",
        "max_bytes": 55296,
        "notes": "Track A A5 warp-specialized GDN Stage 2 (384T, DV=32: 54,912 B <= 56.5 KB S1||S2 co-resident)",
    },
    "qsa_flash_dense_k8v8_a5_bkv64_kernel": {
        "file": "kernels/qsa_tma_prefill_a5.cuh",
        "max_bytes": 50688,
        "notes": "Track A A5 2D TMA BKV=64 dense K8V8 QSA prefill (50,176 B <= 50,688 B -> 2 CTAs/SM)",
    },
    "router_gate_softmax_topk_1pass_v4_gsh_kernel": {
        "file": "kernels/hc_a4_fused.cuh",
        "max_bytes": 16384,
        "notes": "Track A A4 router-fused shared_expert_gate (12,288 B <= 16,384 B)",
    },
    "h64_int6_tc_prefill_i8_pertok_bk128_kernel": {
        "file": "kernels/h64_int6_gemv.cuh",
        "max_bytes": 89088,
        "notes": "H64-INT6 BK=128 TC prefill (87.0 KiB, 1 CTA/SM)",
    },
    "h64_int8_tc_prefill_i8_pertok_bk128_kernel": {
        "file": "kernels/h64_int6_gemv.cuh",
        "max_bytes": 73728,
        "notes": "H64-INT8 BK=128 TC prefill (72.0 KiB, 1 CTA/SM)",
    },
    "lm_head_int6_g32_y4_warpbal_bk256_kernel": {
        "file": "kernels/lm_head_int6_g32.cuh",
        "max_bytes": 76800,
        "notes": "LM-head Y4 warp-balanced BK=256 (T_MAX<=16 -> <= 75,776 B)",
    },
    "moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel": {
        "file": "kernels/moe_nvfp4_tc_prefill.cuh",
        "max_bytes": 55296,
        "notes": "MoE NVFP4 TC prefill GU+SwiGLU Y2 (54.0 KiB)",
    },
    "moe_nvfp4_tma_gu_swiglu_bm128_bn128_1t_3s_kernel": {
        "file": "kernels/moe_nvfp4_tma_prefill.cuh",
        "max_bytes": 93312,
        "notes": "Track A A1 warp-specialized 3D TMA grouped MoE GU+SwiGLU BM128xBN128xBK128 3-stage (91.125 KiB)",
    },
    "moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel": {
        "file": "kernels/moe_nvfp4_tma_prefill.cuh",
        "max_bytes": 65664,
        "notes": "Track A A1 warp-specialized 2D+3D TMA grouped MoE DOWN BM128xBN128xBK128 3-stage (64.125 KiB)",
    },
    "mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel": {
        "file": "kernels/mxf4_dense_gemm.cuh",
        "max_bytes": 55296,
        "notes": "MXF4 dense prefill Y2 (54.0 KiB)",
    },
    "nvfp4_prefill_prequant_m2_bk128_kernel": {
        "file": "kernels/nvfp4_dense_prefill_m2.cuh",
        "max_bytes": 55296,
        "notes": "Wave M2-1 pre-quantized 2-Term NVFP4 prefill TC BM64xBN256xBK128 2-stage (54.0 KiB)",
    },
    "nvfp4_prefill_prequant_m2_bk256_kernel": {
        "file": "kernels/nvfp4_dense_prefill_m2.cuh",
        "max_bytes": 73728,
        "notes": "Wave M2-1 pre-quantized 2-Term NVFP4 prefill TC BM64xBN128xBK256 2-stage (72.0 KiB)",
    },
    "nvfp4_prefill_m4_bm64_bn256_bk128_32b_kernel": {
        "file": "kernels/nvfp4_dense_prefill_m4.cuh",
        "max_bytes": 73728,
        "notes": "Wave M4-1a 32B-scale quad-step NVFP4 prefill TC BM64xBN256xBK128 2-stage (72.0 KiB)",
    },
    "nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel": {
        "file": "kernels/nvfp4_dense_prefill_m4.cuh",
        "max_bytes": 81920,
        "notes": "Wave M4-1a 32B-scale double-step NVFP4 prefill TC BM64xBN128xBK256 2-stage (80.0 KiB)",
    },
    "nvfp4_prefill_m4_bm64_bn256_bk128_8b_kernel": {
        "file": "kernels/nvfp4_dense_prefill_m4.cuh",
        "max_bytes": 55296,
        "notes": "Wave M4-1a 8B-scale fallback NVFP4 prefill TC BM64xBN256xBK128 2-stage (54.0 KiB)",
    },
    "nvfp4_tma_prefill_m6_bm256_bn128_bk128_3s_kernel": {
        "file": "kernels/nvfp4_tma_prefill_m6.cuh",
        "max_bytes": 98432,
        "notes": "Wave M6-1 warp-specialized 2D TMA 1-term NVFP4 MLP prefill BM256xBN128xBK128 3-stage data + 2-stage 32B scale (96.125 KiB)",
    },
    "nvfp4_tma_prefill_m7_2t_bm128_bn128_bk128_3s_kernel": {
        "file": "kernels/nvfp4_tma_prefill_m6.cuh",
        "max_bytes": 98432,
        "notes": "Wave M7-1 warp-specialized 2D TMA 2-term NVFP4 attention prefill BM128xBN128xBK128 3-stage data + 2-stage 32B scale (96.125 KiB)",
    },
    "qsa_flash_dense_k4v4_bm_kernel": {
        "file": "kernels/qsa_k4v4.cuh",
        "max_bytes": 73728,
        "notes": "QSA K4V4 Flash dense BM=16/HQT=8 prefill (72.0 KiB)",
    },
    "qsa_flash_dense_k8v8_bm_kernel": {
        "file": "kernels/qsa_prefill_k8v8.cuh",
        "max_bytes": 73728,
        "notes": "QSA K8V8 Flash dense BM=16/HQT=8 prefill (72.0 KiB)",
    },
    "router_gate_softmax_topk_1pass_v2_kernel": {
        "file": "kernels/router_topk_sort.cuh",
        "max_bytes": 81920,
        "notes": "Router prefill 1-pass v2 (BM=64: 80.0 KiB; BM=32: 72.0 KiB)",
    },
    "router_gate_softmax_topk_1pass_v4_kernel": {
        "file": "kernels/router_topk_sort.cuh",
        "max_bytes": 49152,
        "notes": "Router prefill 1-pass v4 (BM=64: 48.0 KiB)",
    },
    "router_gate_softmax_topk_1pass_v5_kernel": {
        "file": "kernels/router_topk_sort.cuh",
        "max_bytes": 49152,
        "notes": "Router prefill 1-pass v5 (BM=32: 40.25 KiB)",
    },
}

_RE_ENTRY = re.compile(r"ptxas info\s*:\s*Compiling entry function\s+'([^']+)'\s+for\s+'([^']+)'")
_RE_FUNC_PROPS = re.compile(r"ptxas info\s*:\s*Function properties for\s+(\S+)")
_RE_STACK_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_USED = re.compile(r"ptxas info\s*:\s*Used\s+(\d+)\s+registers\b(.*)")
_RE_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes smem\b")
_RE_LMEM = re.compile(r"(\d+)\s+bytes lmem\b")
_RE_CUM_STACK = re.compile(r"(\d+)\s+bytes cumulative stack size\b")
_RE_CMEM0 = re.compile(r"(\d+)\s+bytes cmem\[0\]")


@dataclass
class KernelPtxasStats:
    symbol: str
    arch: str = ""
    registers: int = 0
    barriers: int = 0
    smem_bytes: int = 0
    lmem_bytes: int = 0
    stack_frame_bytes: int = 0
    cumulative_stack_bytes: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    cmem0_bytes: int = 0

    def has_spill(self) -> bool:
        return self.spill_stores_bytes > 0 or self.spill_loads_bytes > 0

    def has_stack_or_lmem(self) -> bool:
        return self.stack_frame_bytes > 0 or self.cumulative_stack_bytes > 0 or self.lmem_bytes > 0


def parse_ptxas_log(text: str) -> dict[str, KernelPtxasStats]:
    """Parses `nvcc -Xptxas=-v` output (interleaved warnings safe) into `{symbol: KernelPtxasStats}`."""
    kernels: dict[str, KernelPtxasStats] = {}
    cur: KernelPtxasStats | None = None
    pending_props_sym: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            sym, arch = m_entry.group(1), m_entry.group(2)
            cur = kernels.get(sym)
            if cur is None:
                cur = KernelPtxasStats(symbol=sym, arch=arch)
                kernels[sym] = cur
            else:
                cur.arch = arch
            pending_props_sym = None
            continue

        m_fp = _RE_FUNC_PROPS.search(line)
        if m_fp:
            pending_props_sym = m_fp.group(1)
            continue

        m_sp = _RE_STACK_SPILL.search(line)
        if m_sp:
            sf, ss, sl = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            target = cur
            if pending_props_sym and cur is not None and pending_props_sym == cur.symbol:
                target = cur
            elif pending_props_sym and pending_props_sym in kernels:
                target = kernels[pending_props_sym]
            elif target is not None:
                # Helper __device__ function compiled under current entry: take max so spills never hide!
                target.stack_frame_bytes = max(target.stack_frame_bytes, sf)
                target.spill_stores_bytes = max(target.spill_stores_bytes, ss)
                target.spill_loads_bytes = max(target.spill_loads_bytes, sl)
                pending_props_sym = None
                continue
            if target is not None:
                target.stack_frame_bytes = max(target.stack_frame_bytes, sf)
                target.spill_stores_bytes = max(target.spill_stores_bytes, ss)
                target.spill_loads_bytes = max(target.spill_loads_bytes, sl)
            pending_props_sym = None
            continue

        m_used = _RE_USED.search(line)
        if m_used and cur is not None:
            regs = int(m_used.group(1))
            rest = m_used.group(2)
            cur.registers = max(cur.registers, regs)
            if m_b := _RE_BARRIERS.search(rest):
                cur.barriers = max(cur.barriers, int(m_b.group(1)))
            if m_s := _RE_SMEM.search(rest):
                cur.smem_bytes = max(cur.smem_bytes, int(m_s.group(1)))
            if m_l := _RE_LMEM.search(rest):
                cur.lmem_bytes = max(cur.lmem_bytes, int(m_l.group(1)))
            if m_cs := _RE_CUM_STACK.search(rest):
                cur.cumulative_stack_bytes = max(cur.cumulative_stack_bytes, int(m_cs.group(1)))
            if m_c0 := _RE_CMEM0.search(rest):
                cur.cmem0_bytes = max(cur.cmem0_bytes, int(m_c0.group(1)))
            continue

    return kernels


def generate_baseline_budget(
    log_path: Path,
    out_path: Path,
    *,
    baseline_commit: str = "81fb588",
    max_reg_increase: int = 0,
    max_smem_increase_bytes: int = 0,
) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    kernels = parse_ptxas_log(text)
    if not kernels:
        raise RuntimeError(f"No ptxas entry functions parsed from {log_path}")

    spill_allowlist: dict[str, dict[str, int]] = {}
    kernel_budgets: dict[str, dict[str, int]] = {}
    max_regs = 0
    max_smem = 0

    for sym in sorted(kernels.keys()):
        st = kernels[sym]
        max_regs = max(max_regs, st.registers)
        max_smem = max(max_smem, st.smem_bytes)
        kernel_budgets[sym] = {
            "registers": st.registers,
            "smem_bytes": st.smem_bytes,
            "stack_frame_bytes": st.stack_frame_bytes,
            "cumulative_stack_bytes": st.cumulative_stack_bytes,
            "lmem_bytes": st.lmem_bytes,
            "spill_stores_bytes": st.spill_stores_bytes,
            "spill_loads_bytes": st.spill_loads_bytes,
        }
        if st.has_spill() or st.has_stack_or_lmem():
            spill_allowlist[sym] = {
                "stack_frame_bytes": st.stack_frame_bytes,
                "cumulative_stack_bytes": st.cumulative_stack_bytes,
                "lmem_bytes": st.lmem_bytes,
                "spill_stores_bytes": st.spill_stores_bytes,
                "spill_loads_bytes": st.spill_loads_bytes,
            }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "baseline_commit": baseline_commit,
        "arch": next((k.arch for k in kernels.values() if k.arch), "sm_120a"),
        "policy": {
            "max_reg_increase": int(max_reg_increase),
            "max_smem_increase_bytes": int(max_smem_increase_bytes),
            "max_new_kernel_static_smem_bytes": DEFAULT_NEW_KERNEL_STATIC_SMEM_LIMIT,
            "disallow_new_spills": True,
            "disallow_new_stack_frames": True,
            "sm120a_max_smem_bytes": SM120A_MAX_SMEM_BYTES,
        },
        "summary": {
            "total_kernels": len(kernels),
            "preexisting_spill_kernels": sum(1 for k in kernels.values() if k.has_spill()),
            "preexisting_stack_or_lmem_kernels": sum(1 for k in kernels.values() if k.has_stack_or_lmem()),
            "max_registers": max_regs,
            "max_static_smem_bytes": max_smem,
        },
        "dynamic_smem_budgets": DEFAULT_DYNAMIC_SMEM_BUDGETS,
        "spill_allowlist": spill_allowlist,
        "kernels": kernel_budgets,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PTXAS BASELINE] Wrote {out_path} ({len(kernels)} kernels | "
        f"preexisting spills={payload['summary']['preexisting_spill_kernels']}, "
        f"stack/lmem={payload['summary']['preexisting_stack_or_lmem_kernels']}, "
        f"max_regs={max_regs}, max_static_smem={max_smem} B)",
        flush=True,
    )
    return payload


def check_ptxas_against_budgets(log_path: Path, budgets_path: Path) -> tuple[bool, list[str], dict[str, Any]]:
    budgets = json.loads(budgets_path.read_text(encoding="utf-8"))
    text = log_path.read_text(encoding="utf-8", errors="replace")
    kernels = parse_ptxas_log(text)

    violations: list[str] = []
    if not kernels:
        violations.append(f"Empty or unparseable ptxas log: 0 kernels found in {log_path}")
        return False, violations, {"total_kernels": 0}

    policy = budgets.get("policy", {})
    max_reg_inc = int(policy.get("max_reg_increase", 0))
    max_smem_inc = int(policy.get("max_smem_increase_bytes", 0))
    max_new_smem = int(policy.get("max_new_kernel_static_smem_bytes", DEFAULT_NEW_KERNEL_STATIC_SMEM_LIMIT))
    sm_hw_max = int(policy.get("sm120a_max_smem_bytes", SM120A_MAX_SMEM_BYTES))

    allowlist: dict[str, dict[str, int]] = budgets.get("spill_allowlist", {})
    base_kernels: dict[str, dict[str, int]] = budgets.get("kernels", {})

    new_kernels = 0
    max_regs = 0
    max_smem = 0

    for sym, st in sorted(kernels.items()):
        max_regs = max(max_regs, st.registers)
        max_smem = max(max_smem, st.smem_bytes)

        if st.smem_bytes > sm_hw_max:
            violations.append(f"[HW SMEM] {sym}: static smem={st.smem_bytes} B > sm_120a limit {sm_hw_max} B")

        # 1) Spill / stack frame / lmem check
        allow = allowlist.get(sym)
        if allow is None:
            if st.spill_stores_bytes > 0 or st.spill_loads_bytes > 0:
                violations.append(
                    f"[SPILL] {sym}: {st.spill_stores_bytes} B spill stores, {st.spill_loads_bytes} B spill loads (budget: 0 B)"
                )
            if st.stack_frame_bytes > 0 or st.cumulative_stack_bytes > 0 or st.lmem_bytes > 0:
                violations.append(
                    f"[STACK/LMEM] {sym}: stack_frame={st.stack_frame_bytes} B, "
                    f"cum_stack={st.cumulative_stack_bytes} B, lmem={st.lmem_bytes} B (budget: 0 B)"
                )
        else:
            for fld in ("spill_stores_bytes", "spill_loads_bytes", "stack_frame_bytes", "cumulative_stack_bytes", "lmem_bytes"):
                got_v = getattr(st, fld)
                lim_v = int(allow.get(fld, 0))
                if got_v > lim_v:
                    violations.append(f"[ALLOWLIST GROWTH] {sym}: {fld}={got_v} B > allowlisted {lim_v} B")

        # 2) Per-kernel register & static SMEM ceiling check
        base = base_kernels.get(sym)
        if base is not None:
            reg_lim = int(base["registers"]) + max_reg_inc
            smem_lim = int(base["smem_bytes"]) + max_smem_inc
            if st.registers > reg_lim:
                violations.append(f"[REG REGRESSION] {sym}: {st.registers} regs > budget {reg_lim} (base {base['registers']})")
            if st.smem_bytes > smem_lim:
                violations.append(f"[SMEM REGRESSION] {sym}: {st.smem_bytes} B > budget {smem_lim} B (base {base['smem_bytes']} B)")
        else:
            new_kernels += 1
            if st.smem_bytes > max_new_smem:
                violations.append(
                    f"[NEW KERNEL SMEM] {sym}: static smem={st.smem_bytes} B > new-kernel limit {max_new_smem} B"
                )

    stats = {
        "total_kernels": len(kernels),
        "new_kernels": new_kernels,
        "max_registers": max_regs,
        "max_static_smem_bytes": max_smem,
        "violations": len(violations),
    }
    return len(violations) == 0, violations, stats


# ============================================================================
# Dynamic SMEM Audit (P0-1: inspects cudaFuncSetAttribute + k*Smem* constants)
# ============================================================================
_RE_DYN_ATTR_HEAD = re.compile(r"cudaFuncSetAttribute\s*\(")
_RE_CONSTEXPR_FN_HEAD = re.compile(
    r"(?:template\s*<([^>]*)>\s*)?constexpr\s+size_t\s+(\w*smem_bytes)\s*\(\s*\)\s*\{"
)
_RE_CONSTEXPR_VAR = re.compile(r"constexpr\s+(?:size_t|int|uint32_t)\s+(\w+)\s*=\s*([^;]+);")


def _extract_balanced(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Returns index of matching `close_ch` for `open_ch` at `open_idx`, skipping comments/strings, or -1."""
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_top_level_args(arg_str: str) -> list[str]:
    """Splits a C++ call argument list on commas at paren/bracket/angle depth 0."""
    parts: list[str] = []
    cur: list[str] = []
    p_depth = 0
    a_depth = 0
    b_depth = 0
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth = max(0, b_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        elif ch == "," and p_depth == 0 and a_depth == 0 and b_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_cpp_comments(s: str) -> str:
    s = re.sub(r"//[^\n]*", "", s)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    return s


def _strip_outer_static_cast(expr: str) -> str:
    cleaned = _strip_cpp_comments(expr).strip()
    while True:
        m = re.match(r"^static_cast\s*<[^>]+>\s*\((.*)\)$", cleaned, re.DOTALL)
        if not m:
            break
        inner = m.group(1).strip()
        # Verify the closing paren matches the opening paren of static_cast<...>(
        open_pos = cleaned.find("(", cleaned.find(">"))
        if _extract_balanced(cleaned, open_pos, "(", ")") == len(cleaned) - 1:
            cleaned = inner
        else:
            break
    return cleaned


def _safe_eval_int_expr(expr: str, env: dict[str, int]) -> int | None:
    """Safely evaluates a C++ integer constexpr arithmetic expression."""
    cleaned = _strip_cpp_comments(expr)
    # Replace sizeof(...) with exact byte sizes
    sizeof_map = {
        "uint4": "16",
        "uint2": "8",
        "float": "4",
        "uint32_t": "4",
        "int32_t": "4",
        "int": "4",
        "__nv_bfloat16": "2",
        "__half": "2",
        "uint16_t": "2",
        "uint8_t": "1",
    }
    for ty, sz in sizeof_map.items():
        cleaned = re.sub(rf"sizeof\s*\(\s*{re.escape(ty)}\s*\)", sz, cleaned)
    # Strip any static_cast<...>(...) recursively
    while "static_cast" in cleaned:
        m_sc = re.search(r"static_cast\s*<[^>]+>\s*\(", cleaned)
        if not m_sc:
            break
        open_p = m_sc.end() - 1
        close_p = _extract_balanced(cleaned, open_p, "(", ")")
        if close_p < 0:
            break
        cleaned = cleaned[: m_sc.start()] + "(" + cleaned[open_p + 1 : close_p] + ")" + cleaned[close_p + 1 :]
    # Strip integer suffixes (u, U, ull, ULL, ul)
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    # Convert C ternary `a ? b : c` (simple single-level) to Python `(b if a else c)`
    if "?" in cleaned and ":" in cleaned:
        m_t = re.match(r"^\s*(.+?)\?(.+?):(.+?)\s*$", cleaned, re.DOTALL)
        if m_t:
            cleaned = f"({m_t.group(2)}) if ({m_t.group(1)}) else ({m_t.group(3)})"
    cleaned = cleaned.replace("&&", " and ").replace("||", " or ").replace("true", "True").replace("false", "False")
    cleaned = " ".join(cleaned.split())
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise KeyError(node.id)
        if isinstance(node, ast.BinOp):
            l, r = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add): return l + r
            if isinstance(node.op, ast.Sub): return l - r
            if isinstance(node.op, ast.Mult): return l * r
            if isinstance(node.op, ast.FloorDiv): return l // r
            if isinstance(node.op, ast.Div): return l // r
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.USub): return -v
            if isinstance(node.op, ast.UAdd): return +v
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            l, r = _eval(node.left), _eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Gt): return l > r
            if isinstance(op, ast.GtE): return l >= r
            if isinstance(op, ast.Lt): return l < r
            if isinstance(op, ast.LtE): return l <= r
            if isinstance(op, ast.Eq): return l == r
            if isinstance(op, ast.NotEq): return l != r
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        val = _eval(tree)
        return int(val) if isinstance(val, (int, float)) else None
    except Exception:
        return None


def _eval_constexpr_smem_fn(body: str, tparams_str: str | None) -> int | None:
    """Evaluates worst-case return value of a `constexpr size_t *_smem_bytes()` function."""
    clean_body = _strip_cpp_comments(body)
    param_sets: list[dict[str, int]] = [{}]
    if tparams_str:
        if "DV" in tparams_str:
            param_sets = [{"DV": 16}, {"DV": 32}]
        elif "BM" in tparams_str:
            if "BM == 32" in clean_body and "BM == 64" not in clean_body:
                param_sets = [{"BM": 32}]
            else:
                param_sets = [{"BM": 32}, {"BM": 64}]
        elif "T_MAX" in tparams_str:
            param_sets = [{"T_MAX": 8, "WRITE_LOGITS": 1}, {"T_MAX": 16, "WRITE_LOGITS": 1}]

    best: int | None = None
    for pset in param_sets:
        env = dict(pset)
        # Handle `if constexpr (DV == 16) { return ...; } else { return ...; }`
        m_if = re.search(
            r"if\s+constexpr\s*\(\s*DV\s*==\s*16\s*\)\s*\{\s*return\s+([^;]+);\s*\}\s*else\s*\{\s*return\s+([^;]+);\s*\}",
            clean_body,
            re.DOTALL,
        )
        if m_if:
            expr = m_if.group(1) if env.get("DV") == 16 else m_if.group(2)
            v = _safe_eval_int_expr(expr, env)
            if v is not None:
                best = v if best is None else max(best, v)
            continue

        # Sequentially evaluate local `constexpr size_t kFoo = ...;` statements then `return ...;`
        for m_loc in _RE_CONSTEXPR_VAR.finditer(clean_body):
            lv = _safe_eval_int_expr(m_loc.group(2), env)
            if lv is not None:
                env[m_loc.group(1)] = lv
        m_ret = re.search(r"\breturn\s+([^;]+);", clean_body)
        if m_ret:
            v = _safe_eval_int_expr(m_ret.group(1), env)
            if v is not None:
                best = v if best is None else max(best, v)
    return best


def run_dynamic_smem_audit(
    repo_root: Path,
    budgets_path: Path | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Audits every `cudaFuncAttributeMaxDynamicSharedMemorySize` call site against per-kernel ceilings."""
    if budgets_path is not None and budgets_path.exists():
        bdata = json.loads(budgets_path.read_text(encoding="utf-8"))
        dyn_budgets: dict[str, dict[str, Any]] = bdata.get("dynamic_smem_budgets", DEFAULT_DYNAMIC_SMEM_BUDGETS)
        sm_hw_max = int(bdata.get("policy", {}).get("sm120a_max_smem_bytes", SM120A_MAX_SMEM_BYTES))
    else:
        dyn_budgets = DEFAULT_DYNAMIC_SMEM_BUDGETS
        sm_hw_max = SM120A_MAX_SMEM_BYTES

    findings: list[dict[str, Any]] = []
    violations: list[str] = []

    scan_dirs = [repo_root / "kernels", repo_root / "include" / "optc"]
    files: list[Path] = []
    for d in scan_dirs:
        if d.exists():
            files.extend(sorted(p for p in d.rglob("*") if p.suffix in (".cuh", ".hpp")))

    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        src = path.read_text(encoding="utf-8", errors="replace")
        if "cudaFuncAttributeMaxDynamicSharedMemorySize" not in src:
            continue

        # 1) Parse all `constexpr size_t *_smem_bytes()` functions with balanced brace scanning
        local_fns: dict[str, int] = {}
        for m_fh in _RE_CONSTEXPR_FN_HEAD.finditer(src):
            open_b = m_fh.end() - 1
            close_b = _extract_balanced(src, open_b, "{", "}")
            if close_b < 0:
                continue
            body = src[open_b + 1 : close_b]
            val = _eval_constexpr_smem_fn(body, m_fh.group(1))
            if val is not None:
                local_fns[m_fh.group(2)] = val

        # 2) Collect all constexpr variable declarations with their exact source positions
        const_decls: list[tuple[int, str, str]] = [
            (m_c.start(), m_c.group(1), m_c.group(2).strip())
            for m_c in _RE_CONSTEXPR_VAR.finditer(src)
        ]

        # 3) Walk every `cudaFuncSetAttribute(...)` call site with balanced-paren extraction
        for m_ah in _RE_DYN_ATTR_HEAD.finditer(src):
            # Ignore matches inside single-line comments
            line_start = src.rfind("\n", 0, m_ah.start()) + 1
            if "//" in src[line_start : m_ah.start()]:
                continue
            open_p = m_ah.end() - 1
            close_p = _extract_balanced(src, open_p, "(", ")")
            if close_p < 0:
                continue
            call_args = _split_top_level_args(src[open_p + 1 : close_p])
            if len(call_args) != 3:
                continue
            if _strip_cpp_comments(call_args[1]).strip() != "cudaFuncAttributeMaxDynamicSharedMemorySize":
                continue

            kern_raw = _strip_cpp_comments(call_args[0]).strip()
            kernel_name = re.sub(r"<.*>$", "", kern_raw).strip().split("::")[-1]
            arg_expr = _strip_cpp_comments(call_args[2]).strip()
            line_no = src[: m_ah.start()].count("\n") + 1

            # Build source-ordered `local_consts` strictly up to this call site (prevents later
            # `else if` branches from overwriting preceding `kSmemBytes` definitions!)
            local_consts: dict[str, int] = {}
            for pos, cname, cexpr in const_decls:
                if pos >= m_ah.start():
                    break
                m_call = re.match(r"^(\w*smem_bytes)\s*(?:<[^>]*>)?\s*\(\s*\)$", _strip_cpp_comments(cexpr).strip())
                if m_call and m_call.group(1) in local_fns:
                    local_consts[cname] = local_fns[m_call.group(1)]
                else:
                    v = _safe_eval_int_expr(cexpr, local_consts)
                    if v is not None:
                        local_consts[cname] = v

            # Resolve the 3rd argument strictly (NO substring fallback!)
            unwrapped = _strip_outer_static_cast(arg_expr)
            resolved: int | None = None
            m_fn_call = re.match(r"^(\w*smem_bytes)\s*(?:<[^>]*>)?\s*\(\s*\)$", unwrapped)
            if m_fn_call and m_fn_call.group(1) in local_fns:
                resolved = local_fns[m_fn_call.group(1)]
            else:
                resolved = _safe_eval_int_expr(unwrapped, local_consts)

            findings.append({
                "kernel": kernel_name,
                "file": rel,
                "line": line_no,
                "expr": " ".join(arg_expr.split()),
                "bytes": resolved,
            })

            if resolved is None:
                violations.append(f"[DYN SMEM UNRESOLVED] {rel}:{line_no} {kernel_name}: could not resolve '{arg_expr}'")
                continue

            if resolved > sm_hw_max:
                violations.append(
                    f"[DYN SMEM HW LIMIT] {rel}:{line_no} {kernel_name}: {resolved} B > sm_120a limit {sm_hw_max} B"
                )

            budget_entry = dyn_budgets.get(kernel_name)
            if budget_entry is None:
                if resolved > DEFAULT_NEW_KERNEL_STATIC_SMEM_LIMIT:
                    violations.append(
                        f"[DYN SMEM UNBUDGETED] {rel}:{line_no} {kernel_name}: {resolved} B > 49,152 B "
                        f"(add documented entry to dynamic_smem_budgets)"
                    )
            else:
                ceiling = int(budget_entry["max_bytes"])
                if resolved > ceiling:
                    violations.append(
                        f"[DYN SMEM CEILING] {rel}:{line_no} {kernel_name}: {resolved} B > ceiling {ceiling} B"
                    )

    if not findings:
        violations.append(f"[DYN SMEM AUDIT] No cudaFuncAttributeMaxDynamicSharedMemorySize sites found under {repo_root}")

    return len(violations) == 0, violations, findings


# ============================================================================
# Blackwell sm_120a SASS Audit: 0 `(LDG|STG|LDGSTS) [R+UR]` Address Traps
# ============================================================================
_RE_SASS_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
_RE_SASS_COMMENT = re.compile(r"/\*.*?\*/")
_RE_SASS_MEM_OP = re.compile(r"\b(LDG|STG|LDGSTS)(?:\.[A-Z0-9_]+)*\b")
_RE_SASS_R_PLUS_UR = re.compile(
    r"\[\s*(?:R\d+(?:\.\d+)?\s*\+\s*UR\d+(?:\.\d+)?|UR\d+(?:\.\d+)?\s*\+\s*R\d+(?:\.\d+)?)(?:\s*[+-][^]]*)?\s*\]"
)


def parse_sass_r_plus_ur(sass_text: str) -> tuple[int, list[dict[str, str]]]:
    """Scans `cuobjdump --dump-sass` output for `(LDG|STG|LDGSTS) [R+UR]` traps.

    Returns `(num_functions, hits)` where each hit records `function`, `opcode`, `operand`, `line`.
    """
    num_functions = 0
    cur_func = "<unknown>"
    hits: list[dict[str, str]] = []

    for raw_line in sass_text.splitlines():
        m_fn = _RE_SASS_FUNC.match(raw_line)
        if m_fn:
            cur_func = m_fn.group(1)
            num_functions += 1
            continue

        stripped = _RE_SASS_COMMENT.sub(" ", raw_line).strip()
        if not stripped:
            continue

        m_op = _RE_SASS_MEM_OP.search(stripped)
        if not m_op:
            continue

        m_addr = _RE_SASS_R_PLUS_UR.search(stripped)
        if m_addr:
            hits.append({
                "function": cur_func,
                "opcode": m_op.group(0),
                "operand": m_addr.group(0),
                "line": " ".join(stripped.split()),
            })

    return num_functions, hits


def _find_cuobjdump(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    found = shutil.which("cuobjdump")
    if found:
        return found
    cuda_env = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda_env:
        cand = Path(cuda_env) / "bin" / ("cuobjdump.exe" if os.name == "nt" else "cuobjdump")
        if cand.exists():
            return str(cand)
    if os.name == "nt":
        for ver in ("13.2", "13.1", "13.0", "12.8"):
            cand = Path(f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{ver}/bin/cuobjdump.exe")
            if cand.exists():
                return str(cand)
    return None


def run_sass_r_plus_ur_check(
    targets: list[Path],
    cuobjdump: str | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verifies 0 `(LDG|STG|LDGSTS) [R+UR]` SASS instructions across compiled CUDA objects/binaries."""
    violations: list[str] = []
    if not targets:
        violations.append("[SASS R+UR] No object or binary targets supplied to --check-sass")
        return False, violations, {"files_checked": 0, "functions": 0, "hits": 0}

    tool = _find_cuobjdump(cuobjdump)
    if not tool:
        violations.append("[SASS R+UR] cuobjdump executable not found (pass --cuobjdump or add CUDA bin to PATH)")
        return False, violations, {"files_checked": 0, "functions": 0, "hits": 0}

    total_funcs = 0
    total_hits = 0
    files_checked = 0

    for target in targets:
        if not target.exists():
            violations.append(f"[SASS R+UR] Target file not found: {target}")
            continue
        proc = subprocess.run(
            [tool, "--dump-sass", str(target)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            violations.append(f"[SASS R+UR] cuobjdump failed on {target.name} (rc={proc.returncode}): {' | '.join(err_tail)}")
            continue

        files_checked += 1
        n_funcs, hits = parse_sass_r_plus_ur(proc.stdout)
        total_funcs += n_funcs
        total_hits += len(hits)
        if n_funcs == 0:
            violations.append(f"[SASS R+UR] 0 CUDA SASS functions decoded from {target.name} (refusing silent false-green)")
            continue
        for h in hits:
            violations.append(
                f"[SASS R+UR] {target.name} :: {h['function']}: {h['opcode']} {h['operand']} ({h['line']})"
            )

    stats = {
        "files_checked": files_checked,
        "functions": total_funcs,
        "hits": total_hits,
    }
    return len(violations) == 0, violations, stats


# ============================================================================
# Pure-CPU Self-Test
# ============================================================================
def run_self_test(repo_root: Path) -> None:
    sample_base_log = """\
include\\optc/engine.hpp(100): warning #177-D: unused variable
ptxas info    : 1024 bytes gmem
ptxas info    : Compiling entry function '_ZN4optc7kernels15clean_fast_kernEv' for 'sm_120a'
ptxas info    : Function properties for _ZN4optc7kernels15clean_fast_kernEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 32768 bytes smem
ptxas info    : Compile time = 0.000 ms
ptxas info    : Compiling entry function '_ZN4optc7kernels14legacy_cold_fnEv' for 'sm_120a'
ptxas info    : Function properties for _ZN4optc7kernels14legacy_cold_fnEv
    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 96 registers, used 1 barriers, 8 bytes cumulative stack size, 16384 bytes smem
"""

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_log = td_p / "base.log"
        base_json = td_p / "budgets.json"
        base_log.write_text(sample_base_log, encoding="utf-8")

        # 1) Generate baseline + verify self-check passes
        generate_baseline_budget(base_log, base_json, baseline_commit="testsha")
        ok, viols, stats = check_ptxas_against_budgets(base_log, base_json)
        assert ok and not viols and stats["total_kernels"] == 2, f"Baseline self-check failed: {viols}"

        # 2) Verify new spill on clean kernel fails hard
        bad_spill = td_p / "bad_spill.log"
        bad_spill.write_text(
            sample_base_log.replace(
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                "0 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads",
            ),
            encoding="utf-8",
        )
        ok, viols, _ = check_ptxas_against_budgets(bad_spill, base_json)
        assert not ok and any("[SPILL]" in v for v in viols), f"Failed to catch spill: {viols}"

        # 3) Verify stack-frame / lmem spill with 0 spill stores/loads fails hard (P0-1!)
        bad_stack = td_p / "bad_stack.log"
        bad_stack.write_text(
            sample_base_log.replace(
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                "32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            ),
            encoding="utf-8",
        )
        ok, viols, _ = check_ptxas_against_budgets(bad_stack, base_json)
        assert not ok and any("[STACK/LMEM]" in v for v in viols), f"Failed to catch stack frame: {viols}"

        # 4) Verify register regression fails hard
        bad_reg = td_p / "bad_reg.log"
        bad_reg.write_text(sample_base_log.replace("Used 64 registers", "Used 72 registers"), encoding="utf-8")
        ok, viols, _ = check_ptxas_against_budgets(bad_reg, base_json)
        assert not ok and any("[REG REGRESSION]" in v for v in viols), f"Failed to catch reg regression: {viols}"

        # 5) Verify static SMEM regression fails hard
        bad_smem = td_p / "bad_smem.log"
        bad_smem.write_text(sample_base_log.replace("32768 bytes smem", "40960 bytes smem"), encoding="utf-8")
        ok, viols, _ = check_ptxas_against_budgets(bad_smem, base_json)
        assert not ok and any("[SMEM REGRESSION]" in v for v in viols), f"Failed to catch smem regression: {viols}"

        # 6) Verify allowlist growth fails hard
        bad_allow = td_p / "bad_allow.log"
        bad_allow.write_text(
            sample_base_log.replace(
                "8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads",
                "16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads",
            ),
            encoding="utf-8",
        )
        ok, viols, _ = check_ptxas_against_budgets(bad_allow, base_json)
        assert not ok and any("[ALLOWLIST GROWTH]" in v for v in viols), f"Failed to catch allowlist growth: {viols}"

        # 7) Verify empty log fails hard (no silent false-green!)
        empty_log = td_p / "empty.log"
        empty_log.write_text("just a warning\n", encoding="utf-8")
        ok, viols, _ = check_ptxas_against_budgets(empty_log, base_json)
        assert not ok, "Empty ptxas log must fail!"

    # 8) Verify live dynamic SMEM audit on repo `kernels/*.cuh` with EXACT per-kernel resolved byte assertions!
    ok_dyn, viols_dyn, findings_dyn = run_dynamic_smem_audit(repo_root)
    assert ok_dyn and not viols_dyn, f"Dynamic SMEM audit failed: {viols_dyn}"
    assert len(findings_dyn) >= 15, f"Expected >= 15 dynamic SMEM sites, found {len(findings_dyn)}"
    by_kern: dict[str, int] = {}
    for item in findings_dyn:
        assert item["bytes"] is not None, f"Unresolved dynamic SMEM entry: {item}"
        k = item["kernel"]
        by_kern[k] = max(by_kern.get(k, 0), int(item["bytes"]))
    expected_exact = {
        "gdn_ck64_stage1_wy_kernel": 68096,
        "gdn_ck64_stage2_scan_v2_kernel": 61952,
        "gdn_ck64_stage2_scan_h2_kernel": 62208,
        "gdn_ck64_stage2_scan_r3_kernel": 54016,
        "gdn_ck64_stage2_scan_y3_kernel": 53888,
        "h64_int6_tc_prefill_i8_pertok_bk128_kernel": 89088,
        "h64_int8_tc_prefill_i8_pertok_bk128_kernel": 73728,
        "lm_head_int6_g32_y4_warpbal_bk256_kernel": 75776,
        "moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel": 55296,
        "mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel": 55296,
        "qsa_flash_dense_k4v4_bm_kernel": 73728,
        "qsa_flash_dense_k8v8_bm_kernel": 73728,
        "router_gate_softmax_topk_1pass_v2_kernel": 81920,
        "router_gate_softmax_topk_1pass_v4_kernel": 49152,
        "router_gate_softmax_topk_1pass_v5_kernel": 41216,
    }
    for kname, exp_b in expected_exact.items():
        got_b = by_kern.get(kname)
        assert got_b == exp_b, f"Dynamic SMEM mismatch for {kname}: got {got_b} B != expected {exp_b} B"

    # 9) Verify SASS `(LDG|STG|LDGSTS) [R+UR]` parser (clean pass + 4 trap detections + empty rejection)
    clean_sass = """\
        Function : _ZN4optc7kernels15clean_fast_kernEv
        /*0080*/  LDG.E.256 R4, [R2.64+0x20] ; /* 0x000 */
        /*0090*/  STG.E.128 [R8.64], R4 ; /* 0x000 */
        /*00a0*/  LDGSTS.E.BYPASS.LTC256B.128 [R12], [R6.64+0x10], desc[UR6] ; /* 0x000 */
        /*00b0*/  LDC R1, c[0x0][0x37c] ; /* 0x000 */
"""
    n_fn, hits = parse_sass_r_plus_ur(clean_sass)
    assert n_fn == 1 and len(hits) == 0, f"Clean SASS false-positive: {hits}"

    bad_sass = """\
        Function : _ZN4optc7kernels12bad_r_ur_fnEv
        /*0080*/  LDG.E.256 R4, [R2.64+UR4] ; /* 0x000 */
        /*0090*/  @P0 STG.E.128 [R8.64+UR2+0x10], R4 ; /* 0x000 */
        /*00a0*/  LDGSTS.E.BYPASS.LTC256B.128 [R12], [R6.64+UR4], desc[UR6] ; /* 0x000 */
        /*00b0*/  LDG.E R0, [UR4+R2] ; /* 0x000 */
"""
    n_fn_bad, hits_bad = parse_sass_r_plus_ur(bad_sass)
    assert n_fn_bad == 1 and len(hits_bad) == 4, f"Expected 4 SASS [R+UR] hits, got {hits_bad}"

    n_fn_empty, _ = parse_sass_r_plus_ur("no functions here\n")
    assert n_fn_empty == 0, "Empty SASS must report 0 functions"

    # 10) Verify --check-sass-list fails closed on an existing 0-line (or whitespace-only) file
    with tempfile.TemporaryDirectory() as td_sass:
        empty_sass_list = Path(td_sass) / "empty.objs.txt"
        empty_sass_list.write_text("\n   \n", encoding="utf-8")
        rc_empty = main(["--check-sass-list", str(empty_sass_list)])
        assert rc_empty != 0, "Empty --check-sass-list file must fail closed!"

    print(
        f"[PASS] check_ptxas_gate.py --self-test OK "
        f"(7/7 parser+regression checks + {len(findings_dyn)} dynamic SMEM sites / {len(expected_exact)} exact byte assertions + SASS [R+UR] & empty-list checks)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Empirical nvcc -Xptxas=-v spill/stack/SMEM/reg gate & dynamic SMEM audit")
    ap.add_argument("--generate-baseline", type=Path, default=None, help="Input ptxas -v log to generate baseline budgets JSON")
    ap.add_argument("--out", type=Path, default=None, help="Output path for --generate-baseline (e.g. tests/golden/ptxas_budgets.json)")
    ap.add_argument("--baseline-commit", type=str, default="81fb588", help="Baseline git commit recorded in generated budget JSON")
    ap.add_argument("--check", type=Path, default=None, help="Input ptxas -v log to check against --budgets")
    ap.add_argument("--budgets", type=Path, default=None, help="Path to ptxas_budgets.json")
    ap.add_argument("--check-dynamic-smem-audit", action="store_true", help="Audit cudaFuncSetAttribute MaxDynamicSharedMemorySize sites in kernels/")
    ap.add_argument("--check-sass", type=Path, action="append", default=[], help="Check compiled .obj/.o/binary with cuobjdump --dump-sass for 0 (LDG|STG|LDGSTS) [R+UR] traps")
    ap.add_argument("--check-sass-list", type=Path, action="append", default=[], help="File containing newline-separated .obj/.o/binary paths to check with cuobjdump --dump-sass")
    ap.add_argument("--cuobjdump", type=str, default=None, help="Explicit path to cuobjdump executable (auto-detected if omitted)")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent, help="Repository root for dynamic SMEM audit")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit tests + live dynamic SMEM audit")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test(args.repo_root)
        return 0

    did_action = False
    failed = False

    if args.generate_baseline is not None:
        if args.out is None:
            ap.error("--out is required with --generate-baseline")
        generate_baseline_budget(args.generate_baseline, args.out, baseline_commit=args.baseline_commit)
        did_action = True

    if args.check is not None:
        if args.budgets is None:
            ap.error("--budgets is required with --check")
        ok, viols, stats = check_ptxas_against_budgets(args.check, args.budgets)
        if ok:
            print(
                f"[PASS] ptxas gate PASSED: {stats['total_kernels']} kernels checked "
                f"(new={stats['new_kernels']}, max_regs={stats['max_registers']}, "
                f"max_static_smem={stats['max_static_smem_bytes']} B, 0 regressions)",
                flush=True,
            )
        else:
            print(f"[FAIL] ptxas gate FAILED ({len(viols)} violation(s)):", file=sys.stderr, flush=True)
            for v in viols[:50]:
                print(f"  - {v}", file=sys.stderr, flush=True)
            if len(viols) > 50:
                print(f"  ... and {len(viols) - 50} more", file=sys.stderr, flush=True)
            failed = True
        did_action = True

    if args.check_dynamic_smem_audit:
        ok, viols, findings = run_dynamic_smem_audit(args.repo_root, args.budgets)
        if ok:
            max_b = max((f["bytes"] or 0) for f in findings)
            print(
                f"[PASS] dynamic SMEM audit PASSED: {len(findings)} cudaFuncSetAttribute site(s) verified "
                f"(max={max_b} B <= sm_120a {SM120A_MAX_SMEM_BYTES} B)",
                flush=True,
            )
        else:
            print(f"[FAIL] dynamic SMEM audit FAILED ({len(viols)} violation(s)):", file=sys.stderr, flush=True)
            for v in viols:
                print(f"  - {v}", file=sys.stderr, flush=True)
            failed = True
        did_action = True

    sass_targets: list[Path] = list(args.check_sass)
    for list_path in args.check_sass_list:
        did_action = True
        if not list_path.exists():
            print(f"[FAIL] SASS target list not found: {list_path}", file=sys.stderr, flush=True)
            failed = True
            continue
        entries = [
            Path(line.strip())
            for line in list_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if not entries:
            print(
                f"[FAIL] SASS target list is empty (0 targets; refusing silent skip): {list_path}",
                file=sys.stderr,
                flush=True,
            )
            failed = True
            continue
        sass_targets.extend(entries)

    if sass_targets:
        ok, viols, stats = run_sass_r_plus_ur_check(sass_targets, cuobjdump=args.cuobjdump)
        if ok:
            print(
                f"[PASS] SASS [R+UR] gate PASSED: {stats['files_checked']} object(s), "
                f"{stats['functions']} CUDA function(s) checked, 0 (LDG|STG|LDGSTS) [R+UR] traps",
                flush=True,
            )
        else:
            print(f"[FAIL] SASS [R+UR] gate FAILED ({len(viols)} violation(s)):", file=sys.stderr, flush=True)
            for v in viols[:50]:
                print(f"  - {v}", file=sys.stderr, flush=True)
            if len(viols) > 50:
                print(f"  ... and {len(viols) - 50} more", file=sys.stderr, flush=True)
            failed = True
        did_action = True

    if not did_action:
        ap.print_help()
        return 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
