"""Phylotic simplified CLI: pull `.jane` models from HF, launch presets + live dashboard, or convert HF checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_MODEL_REPO = "saddestmartian/Qwen4-35B-A3B-MDD"
DEFAULT_DRAFTER_REPO = "saddestmartian/Qwen4-35B-A3B-MDD-DMTP"
DEFAULT_CACHE = Path.home() / ".cache" / "phylotic" / "models"


def find_binary(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        repo_root / "build" / "phylotic-server.exe",
        repo_root / "build" / "phylotic-server",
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


def cmd_pull(args: argparse.Namespace) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install 'phylotic[hf]' (or pip install huggingface_hub)", file=sys.stderr)
        return 1

    out_dir = Path(args.dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[phylotic] Downloading model from {args.model_repo} -> {out_dir} ...")
    snapshot_download(repo_id=args.model_repo, local_dir=str(out_dir))
    if not args.no_drafter:
        print(f"[phylotic] Downloading 5L DMTP B=16 drafters from {args.drafter_repo} -> {out_dir} ...")
        snapshot_download(repo_id=args.drafter_repo, local_dir=str(out_dir))
    print(f"[phylotic] Ready! Start server + live dashboard with:\n  phylotic run --dir \"{out_dir}\" --preset 32gb --loop 1 --open-ui")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    exe = find_binary(args.bin)
    mdir = Path(args.dir).expanduser().resolve()

    model = args.model or str(mdir / "qwen4-35b-a3b-mdd.jane")
    ple = args.ple_df11 or str(mdir / "qwen4-35b-a3b-mdd-ple-df11.bin")
    drafter_name = (
        "qwen4-35b-a3b-mdd-dmtp-b16-v1prefix.jane"
        if args.preset == "1m"
        else "qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane"
    )
    drafter = args.drafter or ("" if args.no_drafter else str(mdir / drafter_name))

    loop_depth = 1 if args.loop_depth == 0 else args.loop_depth
    if loop_depth > 1 and not args.loop_dir:
        print(
            f"[phylotic] Note: --loop-depth {loop_depth} requires --loop-dir <adapter_dir>; running single-pass (--loop-depth 1).",
            file=sys.stderr,
        )
        loop_depth = 1

    cmd = [str(exe), "--model", model, "--ple-df11", ple, "--port", str(args.port), "--loop-depth", str(loop_depth)]
    if args.loop_dir:
        cmd += ["--loop-dir", args.loop_dir]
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
    if drafter and Path(drafter).exists():
        cmd += ["--drafter", drafter]

    if args.preset == "32gb":
        cmd += ["--max-ctx", str(args.max_ctx or 524288)]
    elif args.preset == "1m":
        cmd += ["--k4v4-only-kv", "--max-ctx", str(args.max_ctx or 1064960)]
    elif args.preset == "24gb":
        cmd += ["--k4v4-only-kv", "--prefill-chunk", "4096", "--max-ctx", str(args.max_ctx or 262144)]

    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]

    url = f"http://127.0.0.1:{args.port}/"
    print(f"[phylotic] Launching preset={args.preset} -> Dashboard: {url}")
    print("[phylotic] Command:", " ".join(cmd))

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

    # Warmup (DF11 PLE pages + CUDA Graphs)
    _http_post_chat(url, prompts[0], 64, 0.0, 42, think=True)

    results: dict = {"url": url, "tier": args.tier, "health": health}

    # 1) Short 1K Decode (T=0.0 + T=1.0)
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

    # 2) Cold -> Warm Prefix Reuse TTFT Check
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

    # 3) Optional Long-Context Tiers (64K / 256K / 512K / 1M)
    tier_specs = []
    if args.tier in ("64k", "full"):
        tier_specs.append(("64K", 185000, [(0.52, "PHYLOTIC-64K-7913")]))
    if args.tier == "full":
        tier_specs.append(("256K", 760000, [(0.52, "PHYLOTIC-256K-3184")]))
        tier_specs.append(("512K", 1500000, [(0.52, "PHYLOTIC-512K-6027")]))
        tier_specs.append(("1M", 2920000, [(0.15, "PHYLOTIC-1M-1589"), (0.52, "PHYLOTIC-1M-4721"), (0.88, "PHYLOTIC-1M-9034")]))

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


def main() -> int:
    ap = argparse.ArgumentParser(prog="phylotic", description="Phylotic Blackwell CUDA Inference CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="Download .jane flagship weights & DMTP drafters from Hugging Face")
    p_pull.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    p_pull.add_argument("--drafter-repo", default=DEFAULT_DRAFTER_REPO)
    p_pull.add_argument("--dir", default=str(DEFAULT_CACHE))
    p_pull.add_argument("--no-drafter", action="store_true")
    p_pull.set_defaults(func=cmd_pull)

    p_run = sub.add_parser("run", help="Launch Phylotic server + live localhost telemetry cockpit")
    p_run.add_argument("--preset", choices=["32gb", "1m", "24gb"], default="32gb")
    p_run.add_argument("--dir", default=str(DEFAULT_CACHE))
    p_run.add_argument("--model", default="")
    p_run.add_argument("--ple-df11", default="")
    p_run.add_argument("--drafter", default="")
    p_run.add_argument("--no-drafter", action="store_true")
    p_run.add_argument("--tokenizer", default="")
    p_run.add_argument("--port", type=int, default=8099)
    p_run.add_argument("--loop", "--loop-depth", dest="loop_depth", type=int, choices=[0, 1, 2, 3], default=1, help="Forward passes: 1 (default single-pass; 0 alias), 2 (Loop-2 w/ --loop-dir), 3 (Loop-3 w/ --loop-dir)")
    p_run.add_argument("--loop-dir", default="", help="Optional path to LoopAdapter checkpoint directory (required for --loop-depth 2 or 3)")
    p_run.add_argument("--temperature", type=float, default=None, help="Provider default sampling temperature (default: 0.70)")
    p_run.add_argument("--top-p", type=float, default=None, help="Provider default top_p (default: 0.95)")
    p_run.add_argument("--top-k", type=int, default=None, help="Provider default top_k (default: 20)")
    p_run.add_argument("--presence-penalty", type=float, default=None, help="Provider default presence_penalty (default: 0.0)")
    p_run.add_argument("--frequency-penalty", type=float, default=None, help="Provider default frequency_penalty (default: 0.0)")
    p_run.add_argument("--repetition-penalty", type=float, default=None, help="Provider default repetition_penalty (default: 1.0 = off)")
    p_run.add_argument("--max-ctx", type=int, default=0)
    p_run.add_argument("--bin", default="")
    p_run.add_argument("--open-ui", action="store_true", help="Open http://127.0.0.1:<port>/ in browser")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench", help="Run reproducible 1K-1M claims verification against a running Phylotic server")
    p_bench.add_argument("--url", default="http://127.0.0.1:8099", help="Running Phylotic server URL")
    p_bench.add_argument("--tier", choices=["quick", "64k", "full"], default="quick", help="quick=1K+WarmTTFT, 64k=+64K, full=1K..1M")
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

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
