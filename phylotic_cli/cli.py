"""Phylotic simplified CLI: pull `.jane` models from HF, launch multi-model presets + live cockpit, bench, or convert."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL_REPO = "saddestmartian/Qwen4-35B-A3B-MDD"
DEFAULT_DRAFTER_REPO = "saddestmartian/Qwen4-35B-A3B-MDD-DMTP"
DEFAULT_CACHE = Path.home() / ".cache" / "phylotic" / "models"


@dataclass(frozen=True)
class ModelVariantSpec:
    repo_id: str
    model_file: str
    drafter_repo: str = ""
    drafter_file: str = ""
    drafter_file_1m: str = ""
    ple_file: str = ""
    ple_kind: str = ""  # "df11" (--ple-df11) or "ng3" (--ple-file) or ""
    tokenizer_file: str = "tokenizer.json"


@dataclass(frozen=True)
class ModelPresetSpec:
    key: str
    display_name: str
    arch_family: str
    quant_recipe: str
    aliases: tuple[str, ...]
    variants: dict[str, ModelVariantSpec]
    ctx_32gb: int
    ctx_1m: int
    ctx_24gb: int
    ctx_2m: int = 0
    supports_sam: bool = True
    sam_max_k: int = 63
    drafter_label: str = "Tree-DFlash2"
    kv_32gb: str = "k8v8"
    kv_1m: str = "k4v4"
    kv_24gb: str = "k4v4"
    prefill_chunk_24gb: int = 4096
    extra_notes: str = ""


MODEL_REGISTRY: dict[str, ModelPresetSpec] = {
    "qwen4": ModelPresetSpec(
        key="qwen4",
        display_name="Qwen4-35B-A3B-MDD",
        arch_family="qwen4_exp",
        quant_recipe="NVFP4 + FP8 + DF11 PLE",
        aliases=("qwen4", "qwen4-35b", "qwen4-35b-a3b", "qwen4-35b-a3b-mdd"),
        variants={
            "default": ModelVariantSpec(
                repo_id="saddestmartian/Qwen4-35B-A3B-MDD",
                model_file="qwen4-35b-a3b-mdd.jane",
                drafter_repo="saddestmartian/Qwen4-35B-A3B-MDD-DMTP",
                drafter_file="qwen4-35b-a3b-mdd-dmtp-b16.jane",
                drafter_file_1m="",
                ple_file="qwen4-35b-a3b-mdd-ple-df11.bin",
                ple_kind="df11",
                tokenizer_file="tokenizer.json",
            ),
            "uncensored": ModelVariantSpec(
                repo_id="saddestmartian/Qwen4-35B-A3B-MDD",
                model_file="qwen4-35b-a3b-mdd.jane",
                drafter_repo="saddestmartian/Qwen4-35B-A3B-MDD-DMTP",
                drafter_file="qwen4-35b-a3b-mdd-dmtp-b16.jane",
                drafter_file_1m="",
                ple_file="qwen4-35b-a3b-mdd-ple-df11.bin",
                ple_kind="df11",
                tokenizer_file="tokenizer.json",
            ),
        },
        ctx_32gb=524288,
        ctx_1m=1064960,
        ctx_24gb=262144,
        ctx_2m=2097152,
        supports_sam=True,
        sam_max_k=63,
        drafter_label="5L DMTP B=16",
        extra_notes="512K K8V8 (32GB) / 1M K4V4 (--preset 1m) / 2.09M 2-Bit Compact KV (--preset 2m) / 256K K4V4 (--24gb)",
    ),
    "muse-glimmer": ModelPresetSpec(
        key="muse-glimmer",
        display_name="Muse-Glimmer-1.5-30B",
        arch_family="dense_hybrid",
        quant_recipe="NVFP4-UE4M3-G16 + Tree-DFlash2",
        aliases=("muse-glimmer", "muse", "muse-glimmer-30b", "muse-glimmer-1.5-30b"),
        variants={
            "default": ModelVariantSpec(
                repo_id="saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL",
                model_file="muse-glimmer-1.5-30b-nvfp4.jane",
                drafter_file="muse-glimmer-1.5-30b-nvfp4-dflash2.jane",
                tokenizer_file="tokenizer.json",
            ),
            "uncensored": ModelVariantSpec(
                repo_id="saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored",
                model_file="muse-glimmer-1.5-30b-nvfp4-uncensored.jane",
                drafter_file="muse-glimmer-1.5-30b-nvfp4-dflash2.jane",
                tokenizer_file="tokenizer.json",
            ),
        },
        ctx_32gb=524288,
        ctx_1m=1048576,
        ctx_24gb=262144,
        ctx_2m=1048576,
        supports_sam=True,
        sam_max_k=63,
        drafter_label="Tree-DFlash2",
        extra_notes="SWA-BF16 + Global-K8V8 (32GB) / 1M NVFP4-g16 (22.57 GiB, fits 24GB)",
    ),
    "mistral5-nano": ModelPresetSpec(
        key="mistral5-nano",
        display_name="Mistral-5-Nano-95B-A7B",
        arch_family="nemochonk_latent_moe",
        quant_recipe="EXL3 mul1 + Tree-DFlash2",
        aliases=("mistral5-nano", "mistral5", "nemochonk", "nemochonk-nano", "nano"),
        variants={
            "default": ModelVariantSpec(
                repo_id="saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored",
                model_file="mistral5-nano-95b-exl3.jane",
                drafter_file="mistral5-nano-95b-dflash2.jane",
                tokenizer_file="tokenizer.json",
            ),
            "uncensored": ModelVariantSpec(
                repo_id="saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored",
                model_file="mistral5-nano-95b-exl3.jane",
                drafter_file="mistral5-nano-95b-dflash2.jane",
                tokenizer_file="tokenizer.json",
            ),
            "h2-uncensored": ModelVariantSpec(
                repo_id="saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored",
                model_file="mistral5-nano-95b-h2-uncensored-exl3.jane",
                drafter_file="mistral5-nano-95b-dflash2.jane",
                tokenizer_file="tokenizer.json",
            ),
        },
        ctx_32gb=65536,
        ctx_1m=1048576,
        ctx_24gb=65536,
        supports_sam=True,
        sam_max_k=63,
        drafter_label="Tree-DFlash2",
        extra_notes="95B-A7B EXL3 Latent-MoE + Tree-DFlash2 + SAM K=63",
    ),
    "flash-next": ModelPresetSpec(
        key="flash-next",
        display_name="Qwen3.8-Flash-Next-125B-EXL3",
        arch_family="flash_next_exl3",
        quant_recipe="EXL3 mul1 + ng3 NVMe PLE + Tree-DFlash2",
        aliases=("flash-next", "flash_next", "flash-next-125b", "qwen3.8-flash-next"),
        variants={
            "default": ModelVariantSpec(
                repo_id="saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored",
                model_file="flash-next-125b-exl3-uncensored.jane",
                drafter_file="flash-next-125b-dflash2.jane",
                ple_file="flash-next-125b-ng3.ple",
                ple_kind="ng3",
                tokenizer_file="tokenizer.json",
            ),
            "uncensored": ModelVariantSpec(
                repo_id="saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored",
                model_file="flash-next-125b-exl3-uncensored.jane",
                drafter_file="flash-next-125b-dflash2.jane",
                ple_file="flash-next-125b-ng3.ple",
                ple_kind="ng3",
                tokenizer_file="tokenizer.json",
            ),
            "stock": ModelVariantSpec(
                repo_id="saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN",
                model_file="flash-next-125b-exl3.jane",
                drafter_file="flash-next-125b-dflash2.jane",
                ple_file="flash-next-125b-ng3.ple",
                ple_kind="ng3",
                tokenizer_file="tokenizer.json",
            ),
        },
        ctx_32gb=131072,
        ctx_1m=262144,
        ctx_24gb=32768,
        supports_sam=True,
        sam_max_k=63,
        drafter_label="Tree-DFlash2",
        extra_notes="125B EXL3 + Direct NVMe ng3 PLE + Tree-DFlash2 + SAM K=63",
    ),
}

_ALIAS_TO_KEY: dict[str, str] = {}
for _k, _spec in MODEL_REGISTRY.items():
    for _a in _spec.aliases:
        _ALIAS_TO_KEY[_a.lower()] = _k


def resolve_model_preset(name: str, variant: str = "default") -> tuple[ModelPresetSpec, ModelVariantSpec, str]:
    norm = (name or "qwen4").strip().lower()
    if norm not in _ALIAS_TO_KEY:
        valid = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model preset '{name}'. Supported presets: {valid}")
    spec = MODEL_REGISTRY[_ALIAS_TO_KEY[norm]]
    var_norm = (variant or "default").strip().lower()
    if var_norm not in spec.variants:
        valid_v = ", ".join(spec.variants.keys())
        raise ValueError(f"Unknown variant '{variant}' for preset '{spec.key}'. Available variants: {valid_v}")
    return spec, spec.variants[var_norm], var_norm


def _is_drafter_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in ("dflash2", "dmtp", "drafter", "assistant", "solospec"))


def _search_dirs_for_preset(base_dir: Path, preset_key: str) -> list[Path]:
    dirs: list[Path] = []
    sub = base_dir / preset_key
    if sub.exists() and sub.is_dir():
        dirs.append(sub)
    if base_dir.exists() and base_dir.is_dir():
        dirs.append(base_dir)
        for child in sorted(base_dir.iterdir()):
            if child.is_dir() and child not in dirs:
                low = child.name.lower()
                if preset_key.replace("-", "") in low.replace("-", "").replace("_", "") or (
                    preset_key == "mistral5-nano" and ("nemo" in low or "mistral" in low)
                ) or (preset_key == "qwen4" and "qwen4" in low):
                    dirs.append(child)
    return dirs or [sub, base_dir]


def resolve_local_artifacts(
    base_dir: Path,
    spec: ModelPresetSpec,
    var: ModelVariantSpec,
    tier: str = "32gb",
) -> dict[str, str]:
    """Auto-resolve local .jane, drafter, PLE, and tokenizer paths in base_dir or base_dir/<preset>."""
    search_dirs = _search_dirs_for_preset(base_dir, spec.key)
    preferred_dir = base_dir / spec.key if (base_dir / spec.key).is_dir() else base_dir

    def find_exact(filename: str) -> Path | None:
        if not filename:
            return None
        for d in search_dirs:
            cand = d / filename
            if cand.exists() and cand.is_file():
                return cand
        return None

    # 1. Target .jane
    model_p = find_exact(var.model_file)
    if model_p is None:
        want_unc = ("uncensored" in var.model_file.lower() or "abliterated" in var.model_file.lower())
        want_stock = (var.repo_id.endswith("-BEAN") or var.repo_id.endswith("-VAL"))
        for d in search_dirs:
            if not d.is_dir():
                continue
            cands: list[Path] = []
            for cand in sorted(d.glob("*.jane")):
                if _is_drafter_name(cand.name):
                    continue
                low = cand.name.lower()
                if spec.key == "qwen4" and "qwen4" in low:
                    cands.append(cand)
                elif spec.key == "muse-glimmer" and "muse" in low:
                    cands.append(cand)
                elif spec.key == "mistral5-nano" and ("mistral" in low or "nemo" in low):
                    cands.append(cand)
                elif spec.key == "flash-next" and "flash" in low:
                    cands.append(cand)
            if cands:
                # Prefer variant-matching filename (uncensored vs stock) when multiple local .jane files coexist
                for cand in cands:
                    low = cand.name.lower()
                    cand_unc = ("uncensored" in low or "abliterated" in low)
                    if want_unc and cand_unc:
                        model_p = cand; break
                    if want_stock and not cand_unc:
                        model_p = cand; break
                if model_p is None and not (want_stock and all(("uncensored" in c.name.lower() or "abliterated" in c.name.lower()) for c in cands)):
                    model_p = cands[0]
            if model_p is not None:
                break

    model_str = str(model_p) if model_p is not None else str(preferred_dir / var.model_file)
    model_parent = model_p.parent if model_p is not None else preferred_dir
    if model_parent not in search_dirs:
        search_dirs = [model_parent] + search_dirs

    # 2. Drafter .jane
    drafter_fname = var.drafter_file_1m if (tier in ("1m", "2m") and var.drafter_file_1m) else var.drafter_file
    drafter_p = find_exact(drafter_fname)
    if drafter_p is None and var.drafter_file and drafter_fname != var.drafter_file:
        drafter_p = find_exact(var.drafter_file)
    if drafter_p is None:
        for d in search_dirs:
            if not d.is_dir():
                continue
            for cand in sorted(d.glob("*.jane")):
                low = cand.name.lower()
                if spec.key == "qwen4" and "dmtp" in low:
                    drafter_p = cand; break
                if spec.key != "qwen4" and ("dflash2" in low or "assistant" in low):
                    drafter_p = cand; break
            if drafter_p is not None:
                break
    drafter_str = str(drafter_p) if drafter_p is not None else (str(model_parent / drafter_fname) if drafter_fname else "")

    # 3. PLE artifact (.bin DF11 or .ple ng3)
    ple_p = find_exact(var.ple_file)
    if ple_p is None and var.ple_kind:
        pat = "*-ple-df11.bin" if var.ple_kind == "df11" else "*.ple"
        for d in search_dirs:
            if not d.is_dir():
                continue
            matches = sorted(d.glob(pat))
            if matches:
                ple_p = matches[0]
                break
    ple_str = str(ple_p) if ple_p is not None else (str(model_parent / var.ple_file) if var.ple_file else "")

    # 4. Tokenizer (tekken.json preferred for mistral5-nano, else tokenizer.json)
    tok_p = find_exact(var.tokenizer_file)
    if tok_p is None and var.tokenizer_file != "tokenizer.json":
        tok_p = find_exact("tokenizer.json")
    tok_str = str(tok_p) if tok_p is not None else ""

    return {
        "model": model_str,
        "drafter": drafter_str,
        "drafter_exists": "1" if (drafter_p is not None) else "",
        "ple": ple_str,
        "ple_kind": var.ple_kind,
        "ple_exists": "1" if (ple_p is not None) else "",
        "tokenizer": tok_str,
    }


def find_binary(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        repo_root / "build" / "ninja-release" / "phylotic-server.exe",
        repo_root / "build" / "ninja-release" / "phylotic-server",
        repo_root / "build" / "phylotic-server.exe",
        repo_root / "build" / "phylotic-server",
        repo_root / "build_e" / "Release" / "phylotic-server.exe",
        repo_root / "build_e" / "phylotic-server.exe",
    ):
        if cand.exists():
            return cand
    for name in ("phylotic-server", "phylotic-server.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "Could not find 'phylotic-server' binary. Build it first via scripts/install.ps1 (Windows) or scripts/install.sh (Linux)."
    )


def build_pull_plan(args: argparse.Namespace) -> dict[str, Any]:
    spec, var, var_name = resolve_model_preset(getattr(args, "model", "qwen4"), getattr(args, "variant", "default"))
    base_dir = Path(args.dir).expanduser().resolve()
    # Keep default qwen4 backward-compatible with flat cache dir; isolate other presets into <dir>/<preset>
    target_dir = base_dir if (spec.key == "qwen4" and var_name == "default" and not getattr(args, "model_explicit", False)) else (base_dir / spec.key)

    model_repo = args.model_repo or var.repo_id
    drafter_repo = args.drafter_repo or var.drafter_repo
    allow_patterns: list[str] = [var.model_file, var.tokenizer_file, "tokenizer.json", "tekken.json", "config.json"]
    if not args.no_drafter and var.drafter_file and not drafter_repo:
        allow_patterns.append(var.drafter_file)
    if not getattr(args, "no_ple", False) and var.ple_file:
        allow_patterns.append(var.ple_file)

    downloads: list[dict[str, Any]] = [
        {
            "role": "model",
            "repo_id": model_repo,
            "local_dir": str(target_dir),
            "allow_patterns": sorted(set(p for p in allow_patterns if p)),
        }
    ]
    if not args.no_drafter and drafter_repo:
        downloads.append(
            {
                "role": "drafter",
                "repo_id": drafter_repo,
                "local_dir": str(target_dir),
                "allow_patterns": None,
            }
        )
    return {
        "preset": spec.key,
        "display_name": spec.display_name,
        "variant": var_name,
        "target_dir": str(target_dir),
        "models_root": str(base_dir),
        "downloads": downloads,
    }


def cmd_pull(args: argparse.Namespace) -> int:
    if getattr(args, "list_models", False):
        print("Available Phylotic model presets:")
        for key, spec in MODEL_REGISTRY.items():
            vars_str = ", ".join(spec.variants.keys())
            print(f"  {key:15s}  {spec.display_name:28s}  [{spec.quant_recipe}]  variants: {vars_str}")
            print(f"                   default repo: {spec.variants['default'].repo_id}")
        return 0

    try:
        plan = build_pull_plan(args)
    except ValueError as e:
        print(f"[phylotic pull] Error: {e}", file=sys.stderr)
        return 2

    if getattr(args, "dry_run", False):
        print(json.dumps(plan, indent=2))
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install 'phylotic[hf]' (or pip install huggingface_hub)", file=sys.stderr)
        return 1

    out_dir = Path(plan["target_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for dl in plan["downloads"]:
        print(f"[phylotic] Downloading {dl['role']} ({plan['preset']}/{plan['variant']}) from {dl['repo_id']} -> {dl['local_dir']} ...")
        kwargs: dict[str, Any] = {"repo_id": dl["repo_id"], "local_dir": dl["local_dir"]}
        if dl.get("allow_patterns") and plan["preset"] != "qwen4":
            kwargs["allow_patterns"] = dl["allow_patterns"]
        snapshot_download(**kwargs)

    var_flag = f" --variant {plan['variant']}" if plan["variant"] != "default" else ""
    print(
        f"[phylotic] Ready! Start server + live cockpit with:\n"
        f"  phylotic run --model-preset {plan['preset']}{var_flag} --dir \"{plan['models_root']}\" --open-ui"
    )
    return 0


def build_run_command(args: argparse.Namespace, exe: Path) -> tuple[list[str], ModelPresetSpec, str]:
    tier = "24gb" if getattr(args, "preset_24gb", False) else args.preset
    spec, var, _ = resolve_model_preset(getattr(args, "model_preset", "qwen4"), getattr(args, "variant", "default"))
    mdir = Path(args.dir).expanduser().resolve()
    resolved = resolve_local_artifacts(mdir, spec, var, tier=tier)

    model = args.model or resolved["model"]
    drafter = args.drafter or ("" if args.no_drafter else resolved["drafter"])
    drafter_should_pass = bool(args.drafter) or (not args.no_drafter and bool(drafter) and Path(drafter).exists())

    ple_df11 = args.ple_df11
    ple_file = getattr(args, "ple_file", "")
    if not ple_df11 and not ple_file and resolved["ple"]:
        if resolved["ple_kind"] == "df11" and (Path(resolved["ple"]).exists() or spec.key == "qwen4"):
            ple_df11 = resolved["ple"]
        elif resolved["ple_kind"] == "ng3" and Path(resolved["ple"]).exists():
            ple_file = resolved["ple"]

    loop_depth = 1 if args.loop_depth == 0 else args.loop_depth
    if loop_depth > 1 and not args.loop_dir:
        print(
            f"[phylotic] Note: --loop-depth {loop_depth} requires --loop-dir <adapter_dir>; running single-pass (--loop-depth 1).",
            file=sys.stderr,
        )
        loop_depth = 1

    models_dir = getattr(args, "models_dir", "") or str(mdir)
    cmd = [str(exe), "--model", model, "--models-dir", models_dir, "--port", str(args.port)]
    if ple_df11:
        cmd += ["--ple-df11", ple_df11]
    elif ple_file:
        cmd += ["--ple-file", ple_file]
    if spec.key == "qwen4" or args.loop_dir:
        cmd += ["--loop-depth", str(loop_depth)]
    if args.loop_dir:
        cmd += ["--loop-dir", args.loop_dir]
    lg_val = getattr(args, "loop_gate", "")
    if lg_val:
        cmd += ["--loop-gate", "dynamic" if lg_val is True else str(lg_val)]

    if getattr(args, "max_slots", 0):
        cmd += ["--max-slots", str(args.max_slots)]
    if getattr(args, "kv_cache_dir", ""):
        cmd += ["--kv-cache-dir", args.kv_cache_dir]
    cold_kv_flag = bool(getattr(args, "cold_kv", False))
    cold_kv_prefetch_flag = bool(getattr(args, "cold_kv_prefetch", False))
    use_cold_kv = cold_kv_flag or cold_kv_prefetch_flag
    # When --cold-kv is combined with K4V4/DEFECT presets (1m/2m/24gb), promote to --cold-kv-prefetch (DeepSelect v2)
    # so phylotic-server does not reject --cold-kv + --k4v4-only-kv / --defect-kv as mutually exclusive.
    kv_mode = (getattr(args, "kv_mode", "") or "").strip().lower()
    if cold_kv_flag and not cold_kv_prefetch_flag and (
        tier in ("1m", "2m", "24gb") or kv_mode in ("k4v4", "defect")
    ):
        cold_kv_prefetch_flag = True

    if cold_kv_flag:
        cmd += ["--cold-kv"]
    if cold_kv_prefetch_flag:
        cmd += ["--cold-kv-prefetch"]
    if getattr(args, "cold_kv_blocks", 0):
        cmd += ["--cold-kv-blocks", str(int(args.cold_kv_blocks))]
    if getattr(args, "kv_retrieve_stride", 0) and int(args.kv_retrieve_stride) > 1:
        cmd += ["--kv-retrieve-stride", str(int(args.kv_retrieve_stride))]
    if getattr(args, "vocab_block", False):
        cmd += ["--vocab-block"]
    if getattr(args, "lsa_indexer", False):
        cmd += ["--lsa-indexer"]

    if args.temperature is not None:
        cmd += ["--temperature", str(args.temperature)]
    if args.top_p is not None:
        cmd += ["--top-p", str(args.top_p)]
    if args.top_k is not None:
        cmd += ["--top-k", str(args.top_k)]
    if args.presence_penalty is not None:
        cmd += ["--presence-penalty", str(args.presence_penalty)]
    if args.frequency_penalty is not None:
        cmd += ["--frequency-penalty", str(args.frequency_penalty)]
    if args.repetition_penalty is not None:
        cmd += ["--repetition-penalty", str(args.repetition_penalty)]

    if drafter_should_pass:
        cmd += ["--drafter", drafter]

    if getattr(args, "no_sam", False):
        cmd += ["--no-sam"]
    elif spec.supports_sam:
        sam_k = getattr(args, "sam_max_k", 0) or spec.sam_max_k
        cmd += ["--sam-max-k", str(sam_k)]

    if kv_mode:
        cmd += ["--kv-mode", kv_mode]

    if tier == "32gb":
        cmd += ["--max-ctx", str(args.max_ctx or spec.ctx_32gb)]
    elif tier == "1m":
        if not kv_mode:
            cmd += ["--nvfp4-kv" if spec.key == "muse-glimmer" else "--k4v4-only-kv"]
        default_1m_ctx = 1048576 if (spec.key == "flash-next" and use_cold_kv) else spec.ctx_1m
        cmd += ["--max-ctx", str(args.max_ctx or default_1m_ctx)]
    elif tier == "2m":
        if not kv_mode:
            if spec.key == "muse-glimmer":
                cmd += ["--nvfp4-kv"]
            elif use_cold_kv and spec.key in ("flash-next", "mistral5-nano"):
                cmd += ["--k4v4-only-kv"]
            else:
                cmd += ["--defect-kv"]
        default_2m_ctx = 1048576 if (spec.key == "flash-next" and use_cold_kv) else (spec.ctx_2m or spec.ctx_1m)
        cmd += ["--max-ctx", str(args.max_ctx or default_2m_ctx)]
    elif tier == "24gb":
        if not kv_mode:
            cmd += ["--k4v4-only-kv"]
        default_24gb_ctx = 262144 if (spec.key == "flash-next" and use_cold_kv) else spec.ctx_24gb
        cmd += ["--prefill-chunk", str(spec.prefill_chunk_24gb), "--max-ctx", str(args.max_ctx or default_24gb_ctx)]

    tok = args.tokenizer or resolved["tokenizer"]
    if tok:
        cmd += ["--tokenizer", tok]

    return cmd, spec, tier


def cmd_run(args: argparse.Namespace) -> int:
    try:
        exe = Path(args.bin) if (getattr(args, "dry_run", False) and args.bin) else (
            Path("phylotic-server") if getattr(args, "dry_run", False) else find_binary(args.bin)
        )
        cmd, spec, tier = build_run_command(args, exe)
    except (ValueError, FileNotFoundError) as e:
        print(f"[phylotic run] Error: {e}", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{args.port}/"
    print(f"[phylotic] Launching model={spec.key} ({spec.display_name}) tier={tier} -> Cockpit: {url}")
    print("[phylotic] Command:", " ".join(cmd))
    if getattr(args, "dry_run", False):
        return 0

    proc = subprocess.Popen(cmd)
    if args.open_ui:
        time.sleep(2.5)
        webbrowser.open(url)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


def _http_post_chat(url: str, prompt: str, max_tokens: int, temp: float, seed: int, think: bool) -> tuple[dict, dict, str]:
    body = json.dumps({
        "model": "phylotic",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp, "top_p": 0.95, "top_k": 20,
        "max_tokens": max_tokens, "seed": seed, "enable_thinking": think, "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    return data.get("timings", {}), data.get("usage", {}), txt


def _build_code_haystack(target_chars: int, codes: list[tuple[float, str]], question: str) -> str:
    repo_root = Path(__file__).resolve().parent.parent
    chunks: list[str] = []
    for sub in ("include", "kernels", "src"):
        d = repo_root / sub
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in (".hpp", ".cuh", ".cu") and len(chunks) < 24:
                try:
                    chunks.append(f"\n// === FILE: {p.name} ===\n" + p.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pass
    base = "".join(chunks) or ("// Blackwell CUDA kernel benchmark filler\nint warp_step(int x) { return x * 3 + 1; }\n" * 500)
    full = (base * ((target_chars // max(1, len(base))) + 2))[:target_chars]
    for frac, code in sorted(codes, key=lambda x: -x[0]):
        ins = int(len(full) * frac)
        full = full[:ins] + f"\n// IMPORTANT_SECRET_PASSCODE_{int(frac*100)}: The secret verification code is {code}.\n" + full[ins:]
    return full + "\n\n" + question


def cmd_bench(args: argparse.Namespace) -> int:
    """Reproducible 1-command Phylotic claims verifier against a live server (watch it in http://127.0.0.1:8099/!)."""
    url = args.url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print(f"[phylotic bench] Cannot reach {url}/health ({e}). Start the server first with 'phylotic run'.", file=sys.stderr)
        return 1

    print(f"=== Phylotic Claims Verifier -> {url} (tier={args.tier}, engine={health.get('engine', '?')}, loop=L{health.get('loop_depth', 1)}) ===")
    print(f"    Tip: Open {url}/ in your browser to watch live telemetry animate during this run!\n")

    prompts = [
        "Find the number of ordered pairs of positive integers (a, b) such that a*b + 2*a + 3*b = 2026. Show all steps clearly.",
        "Prove that for every positive integer n, 7^(2n) - 4^(2n) is divisible by 33, and compute the remainder when 7^100 is divided by 33.",
        "Write a complete, clean C++20 lock-free single-producer single-consumer ring buffer with acquire/release memory ordering and explain every memory fence.",
        "Derive the closed-form solution for the recurrence a_n = 5*a_{n-1} - 6*a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify a_4.",
        "Implement a Python B-tree supporting insert, search, and in-order traversal with clear invariants and complexity analysis.",
        "Explain how CUDA warp-level matrix multiply-accumulate (WMMA / MMA PTX) maps fragments to lanes and how shared-memory bank conflicts are avoided with swizzling.",
    ]

    _http_post_chat(url, prompts[0], 64, 0.0, 42, think=True)
    results: dict[str, Any] = {"url": url, "tier": args.tier, "health": health}

    for label, temp in [("1K T=0.0 (Det)", 0.0), ("1K T=1.0 (Stoch)", 1.0)]:
        tps, emits, msrs = [], [], []
        for i, p in enumerate(prompts):
            tim, _, _ = _http_post_chat(url, p, args.max_tokens, temp, 200 + i, think=True)
            tps.append(float(tim.get("predicted_per_second", 0.0)))
            emits.append(float(tim.get("spec_emit_per_round", 0.0)))
            sr = max(1, int(tim.get("spec_rounds", 1)))
            msrs.append(float(tim.get("predicted_ms", 0.0)) / sr)
        row = {
            "median_tps": round(statistics.median(tps), 1),
            "mean_tps": round(statistics.mean(tps), 1),
            "peak_tps": round(max(tps), 1),
            "mean_emit": round(statistics.mean(emits), 3),
            "mean_ms_per_round": round(statistics.mean(msrs), 2),
        }
        results[label] = row
        print(
            f"[{label:16s}] med={row['median_tps']:7.1f} | mean={row['mean_tps']:7.1f} | peak={row['peak_tps']:7.1f} tok/s | emit={row['mean_emit']:.3f} | ms/r={row['mean_ms_per_round']:.2f}",
            flush=True,
        )

    warm_prompt = _build_code_haystack(
        18000, [(0.50, "PHYLOTIC-WARM-4201")],
        "Reply with ONLY the exact IMPORTANT_SECRET_PASSCODE_50 above."
    )
    t_cold, u_cold, txt_cold = _http_post_chat(url, warm_prompt, 32, 0.0, 42, think=False)
    t_warm, u_warm, txt_warm = _http_post_chat(url, warm_prompt, 32, 0.0, 42, think=False)
    warm_res = {
        "prompt_tokens": int(u_cold.get("prompt_tokens", t_cold.get("prompt_n", 0))),
        "cold_pp_tps": round(float(t_cold.get("prompt_per_second", 0.0)), 1),
        "cold_ttft_ms": round(float(t_cold.get("prompt_ms", 0.0)), 2),
        "warm_cache_n": int(t_warm.get("cache_n", 0)),
        "warm_ttft_ms": round(float(t_warm.get("prompt_ms", 0.0)), 2),
        "needle_pass": "PHYLOTIC-WARM-4201" in txt_cold,
    }
    results["warm_ttft"] = warm_res
    print(
        f"[Warm Prefix TTFT] {warm_res['prompt_tokens']:,} tok | Cold={warm_res['cold_ttft_ms']:.1f} ms ({warm_res['cold_pp_tps']:,.0f} pp/s) -> Warm={warm_res['warm_ttft_ms']:.2f} ms (cache_n={warm_res['warm_cache_n']:,}) | needle={'PASS' if warm_res['needle_pass'] else 'FAIL'}",
        flush=True,
    )

    tier_specs = []
    if args.tier in ("64k", "full", "2m"):
        tier_specs.append(("64K", 185000, [(0.52, "PHYLOTIC-64K-7913")]))
    if args.tier in ("full", "2m"):
        tier_specs.append(("256K", 760000, [(0.52, "PHYLOTIC-256K-3184")]))
        tier_specs.append(("512K", 1500000, [(0.52, "PHYLOTIC-512K-6027")]))
        tier_specs.append(("1M", 2920000, [(0.15, "PHYLOTIC-1M-1589"), (0.52, "PHYLOTIC-1M-4721"), (0.88, "PHYLOTIC-1M-9034")]))
    if args.tier == "2m":
        tier_specs.append(("2M", 5850000, [(0.15, "PHYLOTIC-2M-1942"), (0.52, "PHYLOTIC-2M-5817"), (0.88, "PHYLOTIC-2M-9306")]))

    for tname, chars, codes in tier_specs:
        q = (
            "List all IMPORTANT_SECRET_PASSCODE values mentioned above (in order), then write a concise 3-sentence technical summary."
            if len(codes) > 1
            else "State the exact IMPORTANT_SECRET_PASSCODE mentioned above first, then write a concise 3-sentence summary of the engine architecture."
        )
        hay = _build_code_haystack(chars, codes, q)
        try:
            tim, u, txt = _http_post_chat(url, hay, 256, 0.0, 42, think=False)
            hits = sum(1 for _, c in codes if c in txt)
            sr = max(1, int(tim.get("spec_rounds", 1)))
            row = {
                "prompt_tokens": int(u.get("prompt_tokens", tim.get("prompt_n", 0))),
                "cold_pp_tps": round(float(tim.get("prompt_per_second", 0.0)), 1),
                "decode_tps": round(float(tim.get("predicted_per_second", 0.0)), 1),
                "ms_per_round": round(float(tim.get("predicted_ms", 0.0)) / sr, 2),
                "needles": f"{hits}/{len(codes)}",
            }
            results[tname] = row
            print(
                f"[Long {tname:4s} {row['prompt_tokens']:7,d}t] PP={row['cold_pp_tps']:7,.0f} pp/s | DEC={row['decode_tps']:6.1f} tok/s | ms/r={row['ms_per_round']:.2f} | needles={row['needles']}",
                flush=True,
            )
        except Exception as e:
            print(f"[Long {tname:4s}] Skipped/Error (ensure server --max-ctx covers {tname}): {e}", flush=True)

    conc = int(getattr(args, "concurrency", 1) or 1)
    if conc > 1:
        t0_c = time.perf_counter()
        def _worker(i: int) -> tuple[int, float]:
            p = f"[Request {i}] " + prompts[i % len(prompts)]
            tim, u, _ = _http_post_chat(url, p, min(args.max_tokens, 256), 0.0, 400 + i, think=False)
            ntok = int(u.get("completion_tokens", tim.get("predicted_n", 0)) or 0)
            return ntok, float(tim.get("prompt_ms", 0.0))
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            outs = list(pool.map(_worker, range(conc)))
        wall_s = max(1e-6, time.perf_counter() - t0_c)
        tot_toks = sum(o[0] for o in outs)
        agg_tps = tot_toks / wall_s
        results["concurrency"] = {
            "c": conc,
            "total_tokens": tot_toks,
            "wall_s": round(wall_s, 3),
            "aggregate_e2e_tps": round(agg_tps, 1),
            "max_ttft_ms": round(max(o[1] for o in outs), 1),
        }
        print(
            f"[Batch c={conc:2d} Burst] agg={agg_tps:7.1f} tok/s ({tot_toks} tok in {wall_s:.2f}s) | max_ttft={results['concurrency']['max_ttft_ms']:.1f} ms",
            flush=True,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON scorecard -> {args.out_json}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    packer = repo_root / "tools" / "pack_jane.py"
    if not packer.exists():
        print(f"Missing {packer}. Run from a Phylotic source checkout.", file=sys.stderr)
        return 1
    cmd = [
        sys.executable, str(packer),
        "--ckpt-dir", args.hf_dir,
        "--out", args.out,
        "--arch", args.arch,
        "--dense-fmt", args.dense_fmt,
        "--hc-fmt", args.hc_fmt,
        "--top-k-uniform", str(args.top_k),
        "--skip-ple-table",
        "--device", args.device,
    ]
    print("[phylotic] Converting HF checkpoint -> .jane:", " ".join(cmd))
    return subprocess.call(cmd)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="phylotic", description="Phylotic Blackwell CUDA Inference CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="Download .jane model packs, drafters & PLE artifacts from Hugging Face")
    p_pull.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Model preset to pull: qwen4 | muse-glimmer | mistral5-nano | flash-next (default: qwen4)",
    )
    p_pull.add_argument("--variant", default="default", help="Model variant (e.g. default, uncensored, stock, h2-uncensored)")
    p_pull.add_argument("--model-repo", default="", help="Optional override Hugging Face repo ID for target weights")
    p_pull.add_argument("--drafter-repo", default="", help="Optional override Hugging Face repo ID for drafter weights")
    p_pull.add_argument("--dir", default=str(DEFAULT_CACHE), help="Target models root directory")
    p_pull.add_argument("--no-drafter", action="store_true", help="Skip downloading companion speculative drafter")
    p_pull.add_argument("--no-ple", action="store_true", help="Skip downloading companion PLE artifact")
    p_pull.add_argument("--list", dest="list_models", action="store_true", help="List supported model presets and variants")
    p_pull.add_argument("--dry-run", action="store_true", help="Print resolved download plan JSON without downloading")
    p_pull.set_defaults(func=cmd_pull)

    p_run = sub.add_parser("run", help="Launch Phylotic server + live localhost telemetry cockpit")
    p_run.add_argument(
        "--model-preset",
        default="qwen4",
        help="Model preset: qwen4 | muse-glimmer | mistral5-nano | flash-next (auto-resolves .jane, drafter, PLE, tokenizer)",
    )
    p_run.add_argument("--variant", default="default", help="Model variant (e.g. default, uncensored, stock, h2-uncensored)")
    p_run.add_argument("--preset", choices=["32gb", "1m", "2m", "24gb"], default="32gb", help="Memory/context tier preset")
    p_run.add_argument("--24gb", dest="preset_24gb", action="store_true", help="24 GB laptop preset (K4V4 KV + 4096 prefill chunk + 256K ctx for Muse/Qwen4)")
    p_run.add_argument("--dir", default=str(DEFAULT_CACHE), help="Models root directory (also passed as --models-dir for cockpit switcher)")
    p_run.add_argument("--models-dir", default="", help="Explicit --models-dir override for Web Cockpit model catalog")
    p_run.add_argument("--model", default="")
    p_run.add_argument("--ple-df11", default="")
    p_run.add_argument("--ple-file", default="")
    p_run.add_argument("--drafter", default="")
    p_run.add_argument("--no-drafter", action="store_true")
    p_run.add_argument("--sam-max-k", type=int, default=0, help="SAM K-limit override (default: 63 for supported presets)")
    p_run.add_argument("--no-sam", action="store_true", help="Disable SAM code-edit speculation")
    p_run.add_argument("--tokenizer", default="")
    p_run.add_argument("--port", type=int, default=8099)
    p_run.add_argument("--loop", "--loop-depth", dest="loop_depth", type=int, choices=[0, 1, 2, 3], default=1, help="Forward passes: 1 (default single-pass; 0 alias), 2/3 w/ --loop-dir")
    p_run.add_argument("--loop-dir", default="", help="Optional path to LoopAdapter checkpoint directory (required for --loop-depth 2 or 3)")
    p_run.add_argument("--loop-gate", nargs="?", const="dynamic", default="", choices=["off", "dynamic", "auto", "on"], help="Enable dynamic per-token Loop-2 entropy/routing gate (B5; bare flag defaults to dynamic)")
    p_run.add_argument("--kv-mode", choices=["bf16", "k8v8", "k4v4", "defect", "nvfp4"], default="", help="Explicit KV storage mode override")
    p_run.add_argument("--cold-kv", action="store_true", help="Enable CUDA-Graphed DeepSelect Cold-KV")
    p_run.add_argument("--cold-kv-prefetch", action="store_true", help="Enable DeepSelect v2 L-3/L-4 async Cold-KV prefetch + adaptive price + score_resident")
    p_run.add_argument("--cold-kv-blocks", type=int, default=0, help="GPU Hot-LRU block/micro-page budget per sparse layer for Cold-KV")
    p_run.add_argument("--kv-retrieve-stride", type=int, default=1, help="StrideKV batch-synchronized sparse retrieval stride (1=every step, 2=skip odd steps)")
    p_run.add_argument("--vocab-block", action="store_true", help="Enable lossless vocab-block-v1 embed_tokens compression")
    p_run.add_argument("--lsa-indexer", action="store_true", help="Enable Ward-sealed LSA QSA indexer")
    p_run.add_argument("--max-slots", type=int, default=0, help="Max concurrent continuous-batching slots (1..64)")
    p_run.add_argument("--kv-cache-dir", default="", help="Persistent SHA-NI NVMe Disk KV cache directory")
    p_run.add_argument("--temperature", type=float, default=None, help="Provider default sampling temperature (default: 0.70)")
    p_run.add_argument("--top-p", type=float, default=None, help="Provider default top_p (default: 0.95)")
    p_run.add_argument("--top-k", type=int, default=None, help="Provider default top_k (default: 20)")
    p_run.add_argument("--presence-penalty", type=float, default=None, help="Provider default presence_penalty (default: 0.0)")
    p_run.add_argument("--frequency-penalty", type=float, default=None, help="Provider default frequency_penalty (default: 0.0)")
    p_run.add_argument("--repetition-penalty", type=float, default=None, help="Provider default repetition_penalty (default: 1.0 = off)")
    p_run.add_argument("--max-ctx", type=int, default=0)
    p_run.add_argument("--bin", default="")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved phylotic-server command without launching")
    p_run.add_argument("--open-ui", action="store_true", help="Open http://127.0.0.1:<port>/ in browser")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench", help="Run reproducible 1K-2M claims & batching verification against a running Phylotic server")
    p_bench.add_argument("--url", default="http://127.0.0.1:8099", help="Running Phylotic server URL")
    p_bench.add_argument("--tier", choices=["quick", "64k", "full", "2m"], default="quick", help="quick=1K+WarmTTFT, 64k=+64K, full=1K..1M, 2m=1K..2M")
    p_bench.add_argument("--concurrency", type=int, default=1, help="Optional concurrent batch burst size (e.g. 4 or 8) to measure aggregate E2E tok/s")
    p_bench.add_argument("--max-tokens", type=int, default=384)
    p_bench.add_argument("--out-json", default="", help="Optional path to save benchmark JSON")
    p_bench.set_defaults(func=cmd_bench)

    p_conv = sub.add_parser("convert", help="Convert a Hugging Face Qwen4 checkpoint into a .jane container")
    p_conv.add_argument("--hf-dir", required=True, help="Path to sharded HF safetensors checkpoint")
    p_conv.add_argument("--out", required=True, help="Output .jane file path")
    p_conv.add_argument("--arch", default="qwen4_35b_a3b")
    p_conv.add_argument("--dense-fmt", default="fp8_e4m3", choices=["fp8_e4m3", "mxf4_1t", "h64_int6", "h64_int8", "nvfp4"])
    p_conv.add_argument("--hc-fmt", default="fp8_e4m3", choices=["fp8_e4m3", "int8", "nvfp4", "bf16"])
    p_conv.add_argument("--top-k", type=int, default=8)
    p_conv.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_conv.set_defaults(func=cmd_convert)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.cmd == "pull":
        args.model_explicit = args.model is not None
        if args.model is None:
            args.model = "qwen4"
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
