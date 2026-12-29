#!/usr/bin/env python3
"""
B8-Lite Zero-Relayout `.jane` Router & Shared-Expert Patcher (`tools/patch_jane_b8lite.py`).

Applies a compact B8-Lite delta checkpoint (`.safetensors` or `.npz`) containing updated
MoE routers and/or shared-expert projections onto an existing `.jane` (`OPTCv001`/`JANEv001`)
container via copy-on-write (`--out`, recommended) or explicit `--in-place` patching:
  - Patches ONLY matching tensor payload slices in-place at their exact existing 256-byte aligned
    offsets (ZERO container relayout, ZERO change to frozen routed experts / attention / embeddings!).
  - Supports:
      * Qwen4 (`qwen4_35b_a3b`):
          - `layers.{l}.mlp.gate.weight`               (BF16 `[256, 2048]`)
          - `layers.{l}.mlp.shared_gate_up.{fp8,sc}`   (FP8_E4M3 `[1024, 2048]` + FP32 `[1024]`)
          - `layers.{l}.mlp.shared_down.{fp8,sc}`      (FP8_E4M3 `[2048, 512]` + FP32 `[2048]`)
          - `layers.{l}.mlp.shared_expert_gate.weight` (BF16 `[2048]`)
      * Nano (`nemochonk_nano_95b`) / Flash-Next (`flash_next_125b`):
          - `layers.{l}.ffn.gate.weight` / `layers.{l}.mlp.gate.weight` (FP16 / BF16)
          - `layers.{l}.ffn.router_biases` (FP32)
  - Recomputes exact FNV-1a-64 checksums in the `.jane` tensor directory for every modified entry
    (preserving `fnv1a_64 = 0` sentinel if the original entry omitted checksum for >2 MB tensors,
    or computing exact FNV-1a-64 whenever non-zero!).
  - Fails closed on any shape, byte-length, NaN/Inf, or missing-key mismatch.

Usage:
  python patch_jane_b8lite.py --self-test
  python patch_jane_b8lite.py --base qwen4-35b-a3b-mdd.jane --delta b8_lite_delta.safetensors --out qwen4-b8lite.jane
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_TOOLS = Path(__file__).resolve().parent
if str(REPO_TOOLS) not in sys.path:
    sys.path.insert(0, str(REPO_TOOLS))
import pack_optc as po  # noqa: E402

HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)
VALID_MAGICS = (b"OPTCv001", b"JANEv001")

FMT_BF16 = 0
FMT_FP32 = 1
FMT_FP8_E4M3 = 9
FMT_FP16 = 11


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u = f32.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16 = np.where(
        is_nan,
        (u >> np.uint32(16)) | np.uint32(0x0040),
        (u + rounding) >> np.uint32(16),
    ).astype(np.uint16)
    return bf16.tobytes()


def fnv1a_64_fast(data: bytes) -> int:
    """Bit-exact FNV-1a-64 matching C++ `optc::fnv1a_64`."""
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def load_delta_tensors(path: Path) -> Dict[str, np.ndarray]:
    """Load FP32 tensors from `.safetensors` (pure Python+NumPy) or `.npz`."""
    if path.suffix.lower() == ".npz":
        z = np.load(str(path), allow_pickle=False)
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    if path.suffix.lower() == ".safetensors":
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            out: Dict[str, np.ndarray] = {}
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                dt = str(info["dtype"]).upper()
                shp = tuple(int(d) for d in info["shape"])
                off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                f.seek(data_base + off0)
                raw = f.read(off1 - off0)
                if dt == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
                elif dt == "F16":
                    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shp)
                elif dt == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shp).copy()
                else:
                    raise ValueError(f"Unsupported delta dtype {dt} for {k}")
                out[k] = arr
            return out
    raise ValueError(f"Unsupported delta format: {path}")


def normalize_delta_key(k: str) -> str:
    if k.startswith("model."):
        k = k[6:]
    return k


def read_jane_directory(fp) -> Tuple[Tuple[Any, ...], List[Dict[str, Any]]]:
    fp.seek(0)
    hdr = struct.unpack(HDR_FMT, fp.read(HDR_SIZE))
    if hdr[0] not in VALID_MAGICS:
        raise ValueError(f"Invalid .jane magic: {hdr[0]!r}")
    tensor_count = int(hdr[2])
    dir_offset = int(hdr[3])
    fp.seek(dir_offset)
    entries: List[Dict[str, Any]] = []
    for idx in range(tensor_count):
        raw_ent = fp.read(ENT_SIZE)
        e = struct.unpack(ENT_FMT, raw_ent)
        name = e[0].split(b"\x00", 1)[0].decode("utf-8")
        ndim = int(e[2])
        entries.append({
            "index": idx,
            "entry_offset": dir_offset + idx * ENT_SIZE,
            "name": name,
            "format": int(e[1]),
            "ndim": ndim,
            "reserved": int(e[3]),
            "shape": tuple(int(e[4 + i]) for i in range(ndim)),
            "shape4": tuple(int(e[4 + i]) for i in range(4)),
            "data_offset": int(e[8]),
            "nbytes": int(e[9]),
            "fnv1a_64": int(e[10]),
        })
    return hdr, entries


def encode_payload_for_entry(arr_f32: np.ndarray, entry: Dict[str, Any]) -> bytes:
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError(f"Non-finite values in delta tensor for {entry['name']}")
    if tuple(arr_f32.shape) != entry["shape"]:
        raise ValueError(
            f"Shape mismatch for {entry['name']}: delta={tuple(arr_f32.shape)} vs jane={entry['shape']}"
        )
    fmt = entry["format"]
    if fmt == FMT_BF16:
        raw = f32_to_bf16_bytes(arr_f32)
    elif fmt == FMT_FP32:
        raw = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()
    elif fmt == FMT_FP16:
        raw = np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
    else:
        raise ValueError(f"Unsupported direct format {fmt} for {entry['name']}")
    if len(raw) != entry["nbytes"]:
        raise ValueError(f"Byte-length mismatch for {entry['name']}: {len(raw)} vs {entry['nbytes']}")
    return raw


def patch_jane_b8lite(
    base_jane: Path,
    delta_path: Path,
    out_jane: Path,
    *,
    in_place: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    deltas_raw = load_delta_tensors(delta_path)
    deltas = {normalize_delta_key(k): v for k, v in deltas_raw.items()}
    if not deltas:
        raise ValueError(f"Empty delta checkpoint: {delta_path}")

    if not in_place:
        if base_jane.resolve() == out_jane.resolve():
            raise ValueError("Refusing to overwrite --base without --in-place")
        out_jane.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_jane, out_jane)
        target = out_jane
    else:
        target = base_jane

    patched: List[Dict[str, Any]] = []
    with target.open("r+b") as f:
        _, entries = read_jane_directory(f)
        by_name = {e["name"]: e for e in entries}

        # Handle fused Qwen4 shared_gate + shared_up if delta provides separate HF keys
        for l_idx in range(256):
            gk = f"layers.{l_idx}.mlp.shared_expert.gate_proj.weight"
            uk = f"layers.{l_idx}.mlp.shared_expert.up_proj.weight"
            fk = f"layers.{l_idx}.mlp.shared_gate_up.weight"
            if gk in deltas and uk in deltas and fk not in deltas:
                deltas[fk] = np.concatenate([deltas.pop(gk), deltas.pop(uk)], axis=0)
            dk_hf = f"layers.{l_idx}.mlp.shared_expert.down_proj.weight"
            dk_j = f"layers.{l_idx}.mlp.shared_down.weight"
            if dk_hf in deltas and dk_j not in deltas:
                deltas[dk_j] = deltas.pop(dk_hf)

        def write_entry_bytes(ent: Dict[str, Any], raw: bytes) -> None:
            if len(raw) != ent["nbytes"]:
                raise ValueError(f"Payload byte mismatch for {ent['name']}: {len(raw)} vs {ent['nbytes']}")
            f.seek(ent["data_offset"])
            f.write(raw)
            new_hash = fnv1a_64_fast(raw) if ent["fnv1a_64"] != 0 else 0
            name_b = ent["name"].encode("utf-8")[:127].ljust(128, b"\x00")
            new_ent = struct.pack(
                ENT_FMT,
                name_b,
                ent["format"],
                ent["ndim"],
                ent["reserved"],
                *ent["shape4"],
                ent["data_offset"],
                ent["nbytes"],
                new_hash,
            )
            f.seek(ent["entry_offset"])
            f.write(new_ent)
            ent["fnv1a_64"] = new_hash

        for k, arr in sorted(deltas.items()):
            stem = k[:-7] if k.endswith(".weight") else k
            if k in by_name:
                ent = by_name[k]
                raw = encode_payload_for_entry(arr, ent)
                write_entry_bytes(ent, raw)
                patched.append({"name": ent["name"], "format": ent["format"], "nbytes": len(raw)})
            elif f"{stem}.fp8" in by_name and f"{stem}.sc" in by_name:
                ent_q = by_name[f"{stem}.fp8"]
                ent_s = by_name[f"{stem}.sc"]
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite values in FP8 delta {k}")
                if tuple(arr.shape) != ent_q["shape"]:
                    raise ValueError(f"FP8 shape mismatch for {stem}: {arr.shape} vs {ent_q['shape']}")
                q8_b, sc_b = po.pack_fp8_e4m3_row_numpy(arr, is_bf16=False)
                write_entry_bytes(ent_q, q8_b)
                write_entry_bytes(ent_s, sc_b)
                patched.append({"name": ent_q["name"], "format": FMT_FP8_E4M3, "nbytes": len(q8_b)})
                patched.append({"name": ent_s["name"], "format": FMT_FP32, "nbytes": len(sc_b)})
            else:
                raise KeyError(f"Delta key `{k}` does not match any tensor (or `.fp8`/`.sc` pair) in {base_jane}")

        f.flush()
        os.fsync(f.fileno())

        if verify:
            _, v_ents = read_jane_directory(f)
            v_by_name = {e["name"]: e for e in v_ents}
            for item in patched:
                ve = v_by_name[item["name"]]
                if ve["fnv1a_64"] != 0:
                    f.seek(ve["data_offset"])
                    got_h = fnv1a_64_fast(f.read(ve["nbytes"]))
                    if got_h != ve["fnv1a_64"]:
                        raise RuntimeError(f"Checksum verify FAILED for {ve['name']}")

    return {
        "base": str(base_jane),
        "delta": str(delta_path),
        "out": str(target),
        "patched_count": len(patched),
        "patched_bytes": sum(p["nbytes"] for p in patched),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "verified": verify,
    }


def run_self_test() -> None:
    rng = np.random.default_rng(20261229)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_p = td_p / "mini_qwen4.jane"
        out_p = td_p / "mini_qwen4_b8lite.jane"
        delta_p = td_p / "delta.npz"

        # Build minimal synthetic OPTCv001 container with router BF16 + shared_gate_up FP8/sc + shared_expert_gate BF16
        w_rtr = rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)
        w_gu = rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32)
        w_shg = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
        q8_0, sc_0 = po.pack_fp8_e4m3_row_numpy(w_gu, is_bf16=False)
        tensors = [
            ("layers.0.mlp.gate.weight", FMT_BF16, (16, 64), f32_to_bf16_bytes(w_rtr)),
            ("layers.0.mlp.shared_gate_up.fp8", FMT_FP8_E4M3, (32, 64), q8_0),
            ("layers.0.mlp.shared_gate_up.sc", FMT_FP32, (32,), sc_0),
            ("layers.0.mlp.shared_expert_gate.weight", FMT_BF16, (64,), f32_to_bf16_bytes(w_shg)),
        ]
        dir_off = 256
        data_off = po.align_up(dir_off + len(tensors) * ENT_SIZE)
        cur = data_off
        ents = []
        payloads = []
        for name, fmt, shp, raw in tensors:
            h = fnv1a_64_fast(raw)
            shp4 = tuple(list(shp) + [0] * (4 - len(shp)))
            ents.append(struct.pack(ENT_FMT, name.encode().ljust(128, b"\x00"), fmt, len(shp), 0, *shp4, cur, len(raw), h))
            payloads.append((cur, raw))
            cur = po.align_up(cur + len(raw))
        meta_b = json.dumps({"arch": "qwen4_35b_a3b", "n_layers": 1}).encode()
        meta_off = cur
        tot = po.align_up(meta_off + len(meta_b))
        hdr = struct.pack(HDR_FMT, b"OPTCv001", 1, len(tensors), dir_off, data_off, meta_off, len(meta_b), tot)
        buf = bytearray(tot)
        buf[0:HDR_SIZE] = hdr
        for i, eb in enumerate(ents):
            buf[dir_off + i * ENT_SIZE: dir_off + (i + 1) * ENT_SIZE] = eb
        for off, raw in payloads:
            buf[off: off + len(raw)] = raw
        buf[meta_off: meta_off + len(meta_b)] = meta_b
        base_p.write_bytes(bytes(buf))

        # Patch with new weights
        w_rtr2 = rng.normal(0.0, 0.3, size=(16, 64)).astype(np.float32)
        w_gu2 = rng.normal(0.0, 0.3, size=(32, 64)).astype(np.float32)
        w_shg2 = rng.normal(0.0, 0.3, size=(64,)).astype(np.float32)
        np.savez(
            delta_p,
            **{
                "model.layers.0.mlp.gate.weight": w_rtr2,
                "model.layers.0.mlp.shared_gate_up.weight": w_gu2,
                "model.layers.0.mlp.shared_expert_gate.weight": w_shg2,
            },
        )
        res = patch_jane_b8lite(base_p, delta_p, out_p, verify=True)
        assert res["patched_count"] == 4 and res["verified"]
        assert out_p.stat().st_size == base_p.stat().st_size

        # Verify patched router matches bit-for-bit
        with out_p.open("rb") as f:
            _, v_ents = read_jane_directory(f)
            e0 = v_ents[0]
            f.seek(e0["data_offset"])
            got_rtr = f.read(e0["nbytes"])
            assert got_rtr == f32_to_bf16_bytes(w_rtr2)
    print(f"[PASS] patch_jane_b8lite --self-test OK ({res['patched_count']} entries, 0-relayout, FNV-1a-64 verified)")


def main() -> int:
    ap = argparse.ArgumentParser(description="B8-Lite zero-relayout .jane router & shared-expert patcher")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base", type=Path, help="Base .jane container path")
    ap.add_argument("--delta", type=Path, help="B8-Lite delta checkpoint (.safetensors or .npz)")
    ap.add_argument("--out", type=Path, help="Output patched .jane path")
    ap.add_argument("--in-place", action="store_true", help="Patch --base in place (dangerous)")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.base or not args.delta or (not args.out and not args.in_place):
        ap.error("Provide --base, --delta, and --out (or --in-place)")
    res = patch_jane_b8lite(args.base, args.delta, args.out or args.base, in_place=args.in_place, verify=not args.no_verify)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
