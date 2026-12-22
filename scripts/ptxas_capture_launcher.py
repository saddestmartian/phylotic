#!/usr/bin/env python3
"""Single-pass NVCC `-Xptxas=-v` capture launcher & per-runner log/object aggregator.

Replaces duplicate serial PTXAS probe compilations in CMake:
  1. Launcher mode (invoked via target `CUDA_COMPILER_LAUNCHER` on `phylotic-server`):
       python scripts/ptxas_capture_launcher.py --log-dir <dir> --source-root <root> -- [sccache] nvcc ...
     Executes the real compilation ONCE (preserving Ninja `-MD -MT -MF` depfiles and
     optional `sccache` caching, including replayed `ptxas info` on cache hits), writes
     the TU's raw `-Xptxas=-v` output to `<log-dir>/<tu_key>.ptxas.log` and object metadata
     to `<log-dir>/<tu_key>.meta.json`, and keeps Ninja's console output clean by filtering
     only verbose `ptxas info` chatter on success (unless `PHYLOTIC_PTXAS_VERBOSE=1`).
  2. Aggregate mode (invoked via `POST_BUILD` on `phylotic-server`):
       python scripts/ptxas_capture_launcher.py --aggregate --manifest <manifest.json>
     Combines all per-TU `.ptxas.log` files and `.obj` paths for each enabled runner
     (seamlessly supporting both single-TU and split-TU runners from `cmake/runner_sources.cmake`)
     into the runner's combined `ptxas_*.log` and `<runner>.objs.txt` for `check_ptxas_gate.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


_RE_PTXAS_INFO = re.compile(r"^\s*ptxas info\s*:")
_RE_PTXAS_STACK_CONT = re.compile(
    r"^\s*\d+\s+bytes stack frame,\s+\d+\s+bytes spill stores,\s+\d+\s+bytes spill loads\b"
)


def canonical_tu_key(src_path: str | Path, source_root: str | Path) -> str:
    """Stable, collision-free filename stem derived from source path relative to repo root."""
    src_p = Path(src_path)
    root_p = Path(source_root)
    try:
        resolved_src = src_p.resolve(strict=False)
    except OSError:
        resolved_src = Path(os.path.abspath(str(src_p)))
    try:
        resolved_root = root_p.resolve(strict=False)
    except OSError:
        resolved_root = Path(os.path.abspath(str(root_p)))

    try:
        rel = os.path.relpath(str(resolved_src), str(resolved_root))
    except ValueError:
        rel = str(resolved_src)

    rel_posix = rel.replace("\\", "/")
    if os.name == "nt":
        rel_posix = rel_posix.lower()
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "__", rel_posix).strip("_")
    return sanitized or "unknown_tu"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _extract_compile_io(cmd: list[str]) -> tuple[str | None, str | None]:
    """Extracts `-c <src>` and `-o <obj>` from an nvcc command line."""
    src: str | None = None
    obj: str | None = None
    i = 0
    n = len(cmd)
    while i < n:
        arg = cmd[i]
        if arg == "-c" and i + 1 < n:
            src = cmd[i + 1]
            i += 2
            continue
        if arg == "-o" and i + 1 < n:
            obj = cmd[i + 1]
            i += 2
            continue
        if arg.startswith("-o") and len(arg) > 2:
            obj = arg[2:]
        i += 1
    return src, obj


def _filter_console_ptxas_noise(text: str) -> str:
    """Drops verbose `ptxas info` lines (and stack/spill continuations) on clean builds."""
    if not text:
        return ""
    out_lines: list[str] = []
    skip_next_stack = False
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if _RE_PTXAS_INFO.match(stripped):
            skip_next_stack = "Function properties for" in stripped
            continue
        if skip_next_stack and _RE_PTXAS_STACK_CONT.match(stripped):
            skip_next_stack = False
            continue
        skip_next_stack = False
        out_lines.append(line)
    return "".join(out_lines)


def run_launcher(log_dir: Path, source_root: Path, cmd: list[str]) -> int:
    if not cmd:
        print("[ptxas_capture_launcher] ERROR: missing compiler command after --", file=sys.stderr)
        return 2

    src, obj = _extract_compile_io(cmd)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )

    verbose = os.environ.get("PHYLOTIC_PTXAS_VERBOSE", "0") not in ("", "0", "false", "False")

    if proc.returncode != 0:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        return proc.returncode

    if src is not None:
        tu_key = canonical_tu_key(src, source_root)
        log_path = log_dir / f"{tu_key}.ptxas.log"
        meta_path = log_dir / f"{tu_key}.meta.json"

        combined_parts: list[str] = []
        if proc.stdout:
            combined_parts.append(proc.stdout)
        if proc.stderr:
            combined_parts.append(proc.stderr)
        combined = "".join(combined_parts)
        if combined and not combined.endswith("\n"):
            combined += "\n"
        _atomic_write_text(log_path, combined)

        obj_abs = str(Path(obj).resolve(strict=False)) if obj else ""
        src_abs = str(Path(src).resolve(strict=False))
        meta = {
            "tu_key": tu_key,
            "src": src_abs,
            "obj": obj_abs,
            "log": str(log_path.resolve(strict=False)),
        }
        _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")

    if verbose:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
    else:
        filtered_out = _filter_console_ptxas_noise(proc.stdout)
        filtered_err = _filter_console_ptxas_noise(proc.stderr)
        if filtered_out:
            sys.stdout.write(filtered_out)
        if filtered_err:
            sys.stderr.write(filtered_err)

    return 0


def run_aggregate(manifest_path: Path) -> int:
    if not manifest_path.exists():
        print(f"[ptxas_capture_launcher] ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    log_dir = Path(data["log_dir"])
    source_root = Path(data["source_root"])
    runners: dict[str, dict] = data.get("runners", {})

    for runner_name, rinfo in runners.items():
        sources: list[str] = rinfo.get("sources", [])
        cu_sources = [s for s in sources if s.lower().endswith(".cu")]
        out_log = Path(rinfo["out_log"])
        out_objs = Path(rinfo["out_objs"])

        if not cu_sources:
            print(
                f"[ptxas_capture_launcher] ERROR: runner '{runner_name}' has 0 .cu sources in manifest",
                file=sys.stderr,
            )
            return 1

        combined_chunks: list[str] = []
        obj_paths: list[str] = []
        for rel_src in cu_sources:
            src_p = Path(rel_src)
            if not src_p.is_absolute():
                src_p = source_root / src_p
            tu_key = canonical_tu_key(src_p, source_root)
            tu_log = log_dir / f"{tu_key}.ptxas.log"
            tu_meta = log_dir / f"{tu_key}.meta.json"
            if not tu_log.exists():
                print(
                    f"[ptxas_capture_launcher] ERROR: missing captured ptxas log for {runner_name} TU "
                    f"'{rel_src}' (expected {tu_log}). Rebuild with -DPHYLOTIC_PTXAS_GATE=ON.",
                    file=sys.stderr,
                )
                return 1
            if not tu_meta.exists():
                print(
                    f"[ptxas_capture_launcher] ERROR: missing TU metadata for {runner_name} TU "
                    f"'{rel_src}' (expected {tu_meta}).",
                    file=sys.stderr,
                )
                return 1
            meta = json.loads(tu_meta.read_text(encoding="utf-8"))
            obj_str = meta.get("obj", "")
            if not obj_str or not Path(obj_str).exists():
                print(
                    f"[ptxas_capture_launcher] ERROR: missing compiled object for {runner_name} TU "
                    f"'{rel_src}' (expected {obj_str}).",
                    file=sys.stderr,
                )
                return 1
            obj_paths.append(obj_str)
            combined_chunks.append(f"# PHYLOTIC_PTXAS_TU: {rel_src}\n")
            combined_chunks.append(tu_log.read_text(encoding="utf-8", errors="replace"))
            if combined_chunks[-1] and not combined_chunks[-1].endswith("\n"):
                combined_chunks.append("\n")

        _atomic_write_text(out_log, "".join(combined_chunks))
        _atomic_write_text(out_objs, "\n".join(obj_paths) + "\n")

    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        idx = raw.index("--")
        own_args = raw[:idx]
        cmd_args = raw[idx + 1 :]
    else:
        own_args = raw
        cmd_args = []

    ap = argparse.ArgumentParser(description="Single-pass NVCC -Xptxas=-v capture launcher & aggregator")
    ap.add_argument("--log-dir", type=Path, default=None, help="Directory for per-TU captured ptxas logs")
    ap.add_argument("--source-root", type=Path, default=None, help="Repository source root for canonical TU keys")
    ap.add_argument("--aggregate", action="store_true", help="Aggregate per-TU logs & objects from manifest JSON")
    ap.add_argument("--manifest", type=Path, default=None, help="Path to runner PTXAS manifest JSON")
    args = ap.parse_args(own_args)

    if args.aggregate:
        if args.manifest is None:
            ap.error("--manifest is required with --aggregate")
        return run_aggregate(args.manifest)

    if args.log_dir is None or args.source_root is None:
        ap.error("--log-dir and --source-root are required in launcher mode")
    return run_launcher(args.log_dir, args.source_root, cmd_args)


if __name__ == "__main__":
    raise SystemExit(main())
