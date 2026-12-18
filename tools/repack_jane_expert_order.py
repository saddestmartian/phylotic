"""Direct `.jane` -> `.jane` MoE Spectral + Hot-K Expert Permutation Repacker.

Applies a validated per-layer expert bijection `perm[li][new_e] = old_e` directly to an existing
`OPTCv001` / `JANEv001` container without re-quantizing or touching any non-expert weights:
  - Permutes all expert-indexed MoE tensors along axis 0 (`layers.<li >.mlp.gate.weight` and
    `layers.<li>.mlp.experts.w_{gate,up,down}.{q4,s1,s2}`).
  - Streams all non-expert tensors byte-for-byte with zero temporary copy file and < 256 MiB RAM.
  - Recomputes exact FNV-1a 64-bit checksums for permuted tensors that carry a checksum.
  - Preserves container magic, format IDs, tensor shapes, alignment (256B), and all non-expert
    metadata keys while marking `expert_permuted = true`.

Also computes hot-K frequency + Fiedler normalized-Laplacian spectral permutations from real
router co-activation statistics (`--coact-bin`) and verifies exact FP64 MoE forward invariance +
container round-trip (`--self-test`).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling tools/ modules (`pack_jane.py`, `pack_optc.py`) are importable when invoked as a script.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from pack_jane import (  # noqa: E402
    _moe_forward_ref,
    compute_spectral_hot_order,
    load_expert_order,
    permute_moe_layer_tensors,
    validate_expert_permutation,
)

OPTC_MAGIC = b"OPTCv001"
JANE_MAGIC = b"JANEv001"
VALID_MAGICS = (OPTC_MAGIC, JANE_MAGIC)
ALIGN = 256
HDR_FMT = "<8sIIQQQQQ"
ENT_FMT = "<128sBBH4IQQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
ENT_SIZE = struct.calcsize(ENT_FMT)
COACT_MAGIC = b"JCOACT01"
COACT_HDR_FMT = "<8sIIQQ"
COACT_HDR_SIZE = struct.calcsize(COACT_HDR_FMT)


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def fnv1a_64(data: bytes | memoryview) -> int:
    """Exact 64-bit FNV-1a matching `optc::fnv1a_64` in `include/optc/container.hpp`."""
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def is_expert_indexed_tensor(name: str) -> tuple[bool, int | None]:
    """Return `(True, layer_idx)` iff `name` is indexed by MoE expert ID along axis 0."""
    if not name.startswith("layers."):
        return False, None
    parts = name.split(".")
    if len(parts) < 4 or not parts[1].isdigit():
        return False, None
    li = int(parts[1])
    rest = ".".join(parts[2:])
    if rest == "mlp.gate.weight" or rest == "mlp.gate.bias" or rest.startswith("mlp.experts.w_"):
        return True, li
    return False, None


def read_container_index(path: Path) -> tuple[bytes, int, dict[str, Any], list[dict[str, Any]]]:
    """Read header, metadata JSON, and tensor directory from an OPTCv001/JANEv001 container."""
    with path.open("rb") as f:
        magic, ver, n_tensors, dir_off, _data_off, meta_off, meta_bytes, total_bytes = struct.unpack(
            HDR_FMT, f.read(HDR_SIZE)
        )
        if magic not in VALID_MAGICS:
            raise ValueError(f"Unsupported container magic {magic!r} in {path}")
        file_size = path.stat().st_size
        if total_bytes > file_size:
            raise ValueError(f"Truncated container {path}: header total_bytes={total_bytes} > size={file_size}")
        f.seek(meta_off)
        meta = json.loads(f.read(meta_bytes).decode("utf-8"))
        f.seek(dir_off)
        entries: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            nb, fmt, ndim, reserved, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ENT_FMT, f.read(ENT_SIZE))
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            shape = [s0, s1, s2, s3][:ndim]
            entries.append(
                {
                    "name": name,
                    "fmt": fmt,
                    "ndim": ndim,
                    "reserved": reserved,
                    "shape": shape,
                    "offset": off,
                    "nbytes": nbytes,
                    "chk": chk,
                }
            )
    return magic, ver, meta, entries


def repack_jane_expert_order(
    in_path: Path,
    out_path: Path,
    expert_order: dict[int, list[int]],
    allow_partial: bool = False,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream-repack `in_path` -> `out_path`, permuting all per-layer MoE expert tensors along axis 0.

    Uses single-pass streaming with zero temporary copy file (writes to `<out>.partial` then renames).
    """
    t0 = time.perf_counter()
    magic, ver, meta, entries = read_container_index(in_path)

    # Validate every expert-indexed tensor against `expert_order` before touching disk.
    expert_layers_found: dict[int, list[str]] = {}
    expert_count_by_layer: dict[int, int] = {}
    for ent in entries:
        is_exp, li = is_expert_indexed_tensor(ent["name"])
        if not is_exp or li is None:
            continue
        if not ent["shape"]:
            raise ValueError(f"Expert tensor {ent['name']} has empty shape")
        e_dim = int(ent["shape"][0])
        if ent["nbytes"] % e_dim != 0:
            raise ValueError(f"Expert tensor {ent['name']} nbytes={ent['nbytes']} not divisible by E={e_dim}")
        prev_e = expert_count_by_layer.get(li)
        if prev_e is not None and prev_e != e_dim:
            raise ValueError(f"Layer {li} mismatched expert count: {prev_e} vs {e_dim} on {ent['name']}")
        expert_count_by_layer[li] = e_dim
        expert_layers_found.setdefault(li, []).append(ent["name"])

    if not expert_layers_found:
        raise ValueError(f"No MoE expert tensors found in {in_path}")

    validated_perms: dict[int, np.ndarray] = {}
    for li, e_dim in sorted(expert_count_by_layer.items()):
        if li not in expert_order:
            if allow_partial:
                continue
            raise ValueError(f"Missing expert permutation for layer {li} (found {len(expert_order)} layers in JSON)")
        p = validate_expert_permutation(expert_order[li], n_experts=e_dim, layer_idx=li)
        validated_perms[li] = np.asarray(p, dtype=np.int64)

    out_meta = dict(meta)
    out_meta["expert_permuted"] = True
    if meta_extra:
        out_meta.update(meta_extra)
    meta_bytes = json.dumps(out_meta, separators=(",", ":")).encode("utf-8")

    meta_off = align_up(HDR_SIZE)
    dir_off = align_up(meta_off + len(meta_bytes))
    data_off = align_up(dir_off + ENT_SIZE * len(entries))

    out_offsets: list[int] = []
    cursor = data_off
    for ent in entries:
        out_offsets.append(cursor)
        cursor = align_up(cursor + ent["nbytes"])
    total_bytes = cursor

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".partial")
    chunk_sz = 64 * 1024 * 1024

    n_permuted = 0
    n_copied = 0
    permuted_bytes = 0
    copied_bytes = 0
    out_chks: list[int] = []

    try:
        with in_path.open("rb") as fin, tmp_out.open("wb") as fout:
            # Write header + metadata + placeholder directory (filled with final checksums at the end).
            fout.write(
                struct.pack(
                    HDR_FMT,
                    magic,
                    ver,
                    len(entries),
                    dir_off,
                    data_off,
                    meta_off,
                    len(meta_bytes),
                    total_bytes,
                )
            )
            fout.write(b"\x00" * (meta_off - fout.tell()))
            fout.write(meta_bytes)
            fout.write(b"\x00" * (dir_off - fout.tell()))
            fout.write(b"\x00" * (data_off - fout.tell()))

            for idx, (ent, dst_off) in enumerate(zip(entries, out_offsets)):
                cur_pos = fout.tell()
                if dst_off > cur_pos:
                    fout.write(b"\x00" * (dst_off - cur_pos))
                elif dst_off != cur_pos:
                    raise RuntimeError(f"Output cursor mismatch at tensor {ent['name']}: {cur_pos} vs {dst_off}")

                fin.seek(ent["offset"])
                nbytes = int(ent["nbytes"])
                is_exp, li = is_expert_indexed_tensor(ent["name"])
                if is_exp and li is not None and li in validated_perms:
                    perm = validated_perms[li]
                    e_dim = len(perm)
                    row_bytes = nbytes // e_dim
                    raw = fin.read(nbytes)
                    if len(raw) != nbytes:
                        raise IOError(f"Short read on {ent['name']}: got {len(raw)}, expected {nbytes}")
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(e_dim, row_bytes)
                    perm_bytes = np.ascontiguousarray(arr[perm]).tobytes()
                    fout.write(perm_bytes)
                    # Preserve checksum policy: recompute whenever source carried a checksum or tensor <= 2 MiB.
                    chk = fnv1a_64(perm_bytes) if (ent["chk"] != 0 or nbytes <= 2_000_000) else 0
                    out_chks.append(chk)
                    n_permuted += 1
                    permuted_bytes += nbytes
                else:
                    rem = nbytes
                    while rem > 0:
                        blk = fin.read(min(chunk_sz, rem))
                        if not blk:
                            raise IOError(f"Short read while streaming {ent['name']}")
                        fout.write(blk)
                        rem -= len(blk)
                    out_chks.append(int(ent["chk"]))
                    n_copied += 1
                    copied_bytes += nbytes

                if (idx + 1) % 200 == 0 or (idx + 1) == len(entries):
                    elapsed = time.perf_counter() - t0
                    done_gb = (permuted_bytes + copied_bytes) / 1e9
                    print(
                        f"[REPACK] {idx + 1}/{len(entries)} tensors ({done_gb:.2f} GB, "
                        f"perm={n_permuted}, copy={n_copied}, {elapsed:.1f}s)",
                        flush=True,
                    )

            if total_bytes > fout.tell():
                fout.write(b"\x00" * (total_bytes - fout.tell()))

            # Patch final directory entries with updated checksums and offsets.
            fout.seek(dir_off)
            for ent, dst_off, chk in zip(entries, out_offsets, out_chks):
                name_b = ent["name"].encode("utf-8").ljust(128, b"\x00")
                sh4 = (list(ent["shape"]) + [0, 0, 0, 0])[:4]
                fout.write(
                    struct.pack(
                        ENT_FMT,
                        name_b,
                        ent["fmt"],
                        ent["ndim"],
                        ent["reserved"],
                        sh4[0],
                        sh4[1],
                        sh4[2],
                        sh4[3],
                        dst_off,
                        ent["nbytes"],
                        chk,
                    )
                )
            fout.flush()

        if out_path.exists():
            out_path.unlink()
        tmp_out.rename(out_path)
    finally:
        if tmp_out.exists():
            tmp_out.unlink()

    elapsed = time.perf_counter() - t0
    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "n_layers_permuted": len(validated_perms),
        "n_tensors_total": len(entries),
        "n_tensors_permuted": n_permuted,
        "n_tensors_copied": n_copied,
        "permuted_gb": round(permuted_bytes / 1e9, 3),
        "copied_gb": round(copied_bytes / 1e9, 3),
        "total_gb": round(total_bytes / 1e9, 3),
        "elapsed_s": round(elapsed, 2),
    }


def verify_repacked_container(
    in_path: Path,
    out_path: Path,
    expert_order: dict[int, list[int]],
    sample_non_expert_bytes: bool = True,
) -> dict[str, Any]:
    """Verify bit-exact header/metadata, exact permuted expert rows, FNV-1a checksums, and non-expert identity."""
    t0 = time.perf_counter()
    in_magic, in_ver, in_meta, in_entries = read_container_index(in_path)
    out_magic, out_ver, out_meta, out_entries = read_container_index(out_path)

    assert in_magic == out_magic, f"Magic mismatch: {in_magic!r} vs {out_magic!r}"
    assert in_ver == out_ver, f"Version mismatch: {in_ver} vs {out_ver}"
    assert len(in_entries) == len(out_entries), f"Tensor count mismatch: {len(in_entries)} vs {len(out_entries)}"
    assert out_meta.get("expert_permuted") is True, "Output metadata missing expert_permuted=True"
    for k, v in in_meta.items():
        if k in ("expert_permuted", "expert_order_info"):
            continue
        assert out_meta.get(k) == v, f"Metadata key {k!r} modified unexpectedly"

    checked_perm = 0
    checked_copy = 0
    checked_chks = 0
    chunk_sz = 32 * 1024 * 1024

    with in_path.open("rb") as fin, out_path.open("rb") as fout:
        for ei, eo in zip(in_entries, out_entries):
            assert ei["name"] == eo["name"], f"Name mismatch: {ei['name']} vs {eo['name']}"
            assert ei["fmt"] == eo["fmt"], f"Fmt mismatch on {ei['name']}"
            assert ei["shape"] == eo["shape"], f"Shape mismatch on {ei['name']}"
            assert ei["nbytes"] == eo["nbytes"], f"Size mismatch on {ei['name']}"

            is_exp, li = is_expert_indexed_tensor(ei["name"])
            nbytes = int(ei["nbytes"])
            fin.seek(ei["offset"])
            fout.seek(eo["offset"])

            if is_exp and li is not None and li in expert_order:
                perm = expert_order[li]
                e_dim = len(perm)
                row_bytes = nbytes // e_dim
                raw_in = fin.read(nbytes)
                raw_out = fout.read(nbytes)
                a_in = np.frombuffer(raw_in, dtype=np.uint8).reshape(e_dim, row_bytes)
                a_out = np.frombuffer(raw_out, dtype=np.uint8).reshape(e_dim, row_bytes)
                if not np.array_equal(a_out, a_in[perm]):
                    raise AssertionError(f"Permutation mismatch on {ei['name']}")
                if eo["chk"] != 0:
                    actual_chk = fnv1a_64(raw_out)
                    assert actual_chk == eo["chk"], f"FNV-1a mismatch on {ei['name']}: {actual_chk} vs {eo['chk']}"
                    checked_chks += 1
                checked_perm += 1
            else:
                assert ei["chk"] == eo["chk"], f"Non-expert checksum changed on {ei['name']}"
                if sample_non_expert_bytes:
                    rem = nbytes
                    while rem > 0:
                        step = min(chunk_sz, rem)
                        if fin.read(step) != fout.read(step):
                            raise AssertionError(f"Non-expert byte mismatch on {ei['name']}")
                        rem -= step
                checked_copy += 1

    return {
        "verified_permuted_tensors": checked_perm,
        "verified_copied_tensors": checked_copy,
        "verified_checksums": checked_chks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def load_coact_bin(path: Path) -> dict[str, Any]:
    """Load binary co-activation matrices emitted by the router statistics collector."""
    with path.open("rb") as f:
        magic, n_layers, n_experts, dec_tokens, pre_tokens = struct.unpack(COACT_HDR_FMT, f.read(COACT_HDR_SIZE))
        if magic != COACT_MAGIC:
            raise ValueError(f"Bad coact magic {magic!r} in {path}")
        mat_elems = n_layers * n_experts * n_experts
        dec_same = np.frombuffer(f.read(mat_elems * 8), dtype=np.uint64).reshape(n_layers, n_experts, n_experts).copy()
        dec_win8 = np.frombuffer(f.read(mat_elems * 8), dtype=np.uint64).reshape(n_layers, n_experts, n_experts).copy()
        pre_same = np.frombuffer(f.read(mat_elems * 8), dtype=np.uint64).reshape(n_layers, n_experts, n_experts).copy()
        pre_win8 = np.frombuffer(f.read(mat_elems * 8), dtype=np.uint64).reshape(n_layers, n_experts, n_experts).copy()
    return {
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "dec_tokens": int(dec_tokens),
        "pre_tokens": int(pre_tokens),
        "dec_same": dec_same,
        "dec_win8": dec_win8,
        "pre_same": pre_same,
        "pre_win8": pre_win8,
    }


def _weighted_avg_expert_span(coact_offdiag: np.ndarray, perm: list[int]) -> float:
    """Mean index distance |pos(i) - pos(j)| weighted by off-diagonal co-activation counts."""
    e_cnt = len(perm)
    pos = np.empty(e_cnt, dtype=np.float64)
    for new_e, old_e in enumerate(perm):
        pos[old_e] = float(new_e)
    w = np.asarray(coact_offdiag, dtype=np.float64).copy()
    np.fill_diagonal(w, 0.0)
    tot = float(w.sum())
    if tot <= 0.0:
        return 0.0
    dist = np.abs(pos[:, None] - pos[None, :])
    return float((w * dist).sum() / tot)


def build_spectral_order_from_coact(
    coact_data: dict[str, Any],
    hot_k: int = 64,
    mode: str = "blend",
    decode_weight: float = 0.70,
    win8_weight: float = 0.50,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Compute per-layer hot-K + Fiedler spectral expert order and locality metrics."""
    n_layers = coact_data["n_layers"]
    n_experts = coact_data["n_experts"]

    perms: dict[str, list[int]] = {}
    layer_metrics: list[dict[str, Any]] = []
    ident = list(range(n_experts))

    for li in range(n_layers):
        ds = coact_data["dec_same"][li].astype(np.float64)
        dw = coact_data["dec_win8"][li].astype(np.float64)
        ps = coact_data["pre_same"][li].astype(np.float64)
        pw = coact_data["pre_win8"][li].astype(np.float64)

        def _norm(m: np.ndarray) -> np.ndarray:
            s = float(np.diag(m).sum())
            return m / s if s > 0.0 else np.zeros_like(m)

        if mode == "decode":
            mat = (1.0 - win8_weight) * _norm(ds) + win8_weight * _norm(dw)
        elif mode == "prefill":
            mat = (1.0 - win8_weight) * _norm(ps) + win8_weight * _norm(pw)
        elif mode == "same":
            mat = decode_weight * _norm(ds) + (1.0 - decode_weight) * _norm(ps)
        elif mode == "win8":
            mat = decode_weight * _norm(dw) + (1.0 - decode_weight) * _norm(pw)
        else:  # blend: decode-weighted frequency + same-token & 8-token-window co-activation
            dec_m = (1.0 - win8_weight) * _norm(ds) + win8_weight * _norm(dw)
            pre_m = (1.0 - win8_weight) * _norm(ps) + win8_weight * _norm(pw)
            mat = decode_weight * dec_m + (1.0 - decode_weight) * pre_m

        perm = compute_spectral_hot_order(mat, hot_k=hot_k)
        perms[str(li)] = perm

        # Evaluate real hit concentration & co-activation distance on BOTH decode and prefill!
        dec_freq = np.diag(ds)
        pre_freq = np.diag(ps)
        hot_set = perm[:hot_k]
        dec_hot_hit = float(dec_freq[hot_set].sum() / max(float(dec_freq.sum()), 1.0))
        pre_hot_hit = float(pre_freq[hot_set].sum() / max(float(pre_freq.sum()), 1.0))

        # Baseline vs spectral expected expert index span (both all-pairs and intra-hot-K pairs)
        dec_span_base = _weighted_avg_expert_span(ds, ident)
        dec_span_spec = _weighted_avg_expert_span(ds, perm)
        win_span_base = _weighted_avg_expert_span(dw, ident)
        win_span_spec = _weighted_avg_expert_span(dw, perm)

        hot_sub_ds = ds[np.ix_(hot_set, hot_set)]
        hot_ident_span = _weighted_avg_expert_span(hot_sub_ds, list(range(len(hot_set))))
        hot_freq_only = sorted(range(len(hot_set)), key=lambda i: (-float(dec_freq[hot_set[i]]), i))
        hot_freq_span = _weighted_avg_expert_span(hot_sub_ds, hot_freq_only)

        layer_metrics.append(
            {
                "layer": li,
                "dec_hot_hit": round(dec_hot_hit, 4),
                "pre_hot_hit": round(pre_hot_hit, 4),
                "dec_same_span_base": round(dec_span_base, 2),
                "dec_same_span_spec": round(dec_span_spec, 2),
                "dec_win8_span_base": round(win_span_base, 2),
                "dec_win8_span_spec": round(win_span_spec, 2),
                "hot_intra_span_spec": round(hot_ident_span, 2),
                "hot_intra_span_freq_only": round(hot_freq_span, 2),
            }
        )

    def _mean(k: str) -> float:
        return round(float(np.mean([m[k] for m in layer_metrics])), 4)

    summary = {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "hot_k": hot_k,
        "mode": mode,
        "decode_weight": decode_weight,
        "win8_weight": win8_weight,
        "dec_tokens": coact_data["dec_tokens"],
        "pre_tokens": coact_data["pre_tokens"],
        "mean_dec_hot_hit": _mean("dec_hot_hit"),
        "mean_pre_hot_hit": _mean("pre_hot_hit"),
        "mean_dec_same_span_base": round(_mean("dec_same_span_base"), 2),
        "mean_dec_same_span_spec": round(_mean("dec_same_span_spec"), 2),
        "mean_dec_win8_span_base": round(_mean("dec_win8_span_base"), 2),
        "mean_dec_win8_span_spec": round(_mean("dec_win8_span_spec"), 2),
        "mean_hot_intra_span_spec": round(_mean("hot_intra_span_spec"), 2),
        "mean_hot_intra_span_freq_only": round(_mean("hot_intra_span_freq_only"), 2),
        "layers": layer_metrics,
    }
    return perms, summary


def run_self_test() -> None:
    """Comprehensive pure-CPU self-test:
    1. Spectral hot-64 ordering & strict bijection checks on E=256 and E=128.
    2. Exact FP64 MoE forward invariance (`max_abs < 1e-12`).
    3. Direct `.jane -> .jane` round-trip for OPTCv001 & JANEv001 containers:
       - All 10 MoE expert tensors per layer permuted identically
       - Non-expert tensors preserved byte-for-byte with identical checksums
       - FNV-1a checksums verified
       - Applying inverse permutation recovers 100% bit-identical tensor payloads!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261218)

    for n_exp, hot_k in ((256, 64), (128, 64)):
        n_layers, h_dim, inter, t_cnt, top_k = 2, 32, 16, 6, 8
        perms: dict[int, list[int]] = {}
        inv_perms: dict[int, list[int]] = {}
        for li in range(n_layers):
            freq = rng.uniform(1.0, 5.0, size=n_exp)
            hot_true = rng.choice(n_exp, size=hot_k, replace=False)
            freq[hot_true] += rng.uniform(80.0, 250.0, size=hot_k)
            coact = np.outer(np.sqrt(freq), np.sqrt(freq)) * rng.uniform(0.1, 1.0, size=(n_exp, n_exp))
            coact = 0.5 * (coact + coact.T)
            np.fill_diagonal(coact, freq)
            perm = compute_spectral_hot_order(coact, hot_k=hot_k)
            assert set(perm[:hot_k]) == set(int(e) for e in hot_true)
            perms[li] = perm
            inv = [0] * n_exp
            for new_e, old_e in enumerate(perm):
                inv[old_e] = new_e
            inv_perms[li] = inv

        # FP64 MoE forward invariance
        x = rng.standard_normal((t_cnt, h_dim)) * 0.5
        for li in range(n_layers):
            rw = rng.standard_normal((n_exp, h_dim)) * 0.25
            gu = rng.standard_normal((n_exp, 2 * inter, h_dim)) * 0.1
            dn = rng.standard_normal((n_exp, h_dim, inter)) * 0.1
            gu_s2 = rng.uniform(0.5, 1.5, size=(n_exp,)).astype(np.float32)
            dn_s2 = rng.uniform(0.5, 1.5, size=(n_exp,)).astype(np.float32)
            y0 = _moe_forward_ref(x, rw, gu, dn, top_k=top_k, gate_up_s2=gu_s2, down_s2=dn_s2)
            p_t = permute_moe_layer_tensors(rw, gu, dn, perms[li], gate_up_s2=gu_s2, down_s2=dn_s2)
            y1 = _moe_forward_ref(
                x, p_t["router_w"], p_t["gate_up_w"], p_t["down_w"],
                top_k=top_k, gate_up_s2=p_t["gate_up_s2"], down_s2=p_t["down_s2"],
            )
            max_abs = float(np.max(np.abs(y0 - y1)))
            assert max_abs < 1e-12, f"E={n_exp} L{li} FP64 invariance failed: {max_abs}"

        # Direct container round-trip + inverse recovery
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            magic = OPTC_MAGIC if n_exp == 256 else JANE_MAGIC
            in_p = td_p / "orig.jane"
            mid_p = td_p / "repacked.jane"
            rec_p = td_p / "recovered.jane"

            tensors: list[tuple[str, int, list[int], bytes]] = []
            tensors.append(("embed_tokens.weight", 0, [64, h_dim], rng.integers(0, 256, size=64 * h_dim * 2, dtype=np.uint8).tobytes()))
            for li in range(n_layers):
                tensors.append((f"layers.{li}.gdn.in_proj_qkvz.fp8", 9, [64, h_dim], rng.integers(0, 256, size=64 * h_dim, dtype=np.uint8).tobytes()))
                tensors.append((f"layers.{li}.mlp.gate.weight", 0, [n_exp, h_dim], rng.integers(0, 256, size=n_exp * h_dim * 2, dtype=np.uint8).tobytes()))
                for bank, out_d, ng in (("w_gate", inter, h_dim // 16), ("w_up", inter, h_dim // 16), ("w_down", h_dim, inter // 16)):
                    tensors.append((f"layers.{li}.mlp.experts.{bank}.q4", 2, [n_exp, out_d, ng], rng.integers(0, 256, size=n_exp * out_d * ng * 8, dtype=np.uint8).tobytes()))
                    tensors.append((f"layers.{li}.mlp.experts.{bank}.s1", 2, [n_exp, out_d, ng], rng.integers(0, 256, size=n_exp * out_d * ng, dtype=np.uint8).tobytes()))
                    tensors.append((f"layers.{li}.mlp.experts.{bank}.s2", 1, [n_exp], rng.uniform(0.1, 1.0, size=n_exp).astype(np.float32).tobytes()))
                tensors.append((f"layers.{li}.mlp.shared_expert_gate.weight", 0, [h_dim], rng.integers(0, 256, size=h_dim * 2, dtype=np.uint8).tobytes()))

            # Write synthetic source container
            meta = {"arch": "qwen4_35b_a3b", "optc_version": 1, "n_layers": n_layers, "expert_permuted": False}
            meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            meta_off = align_up(HDR_SIZE)
            dir_off = align_up(meta_off + len(meta_b))
            data_off = align_up(dir_off + ENT_SIZE * len(tensors))
            offs = []
            cur = data_off
            for _, _, _, raw in tensors:
                offs.append(cur)
                cur = align_up(cur + len(raw))
            with in_p.open("wb") as f:
                f.write(struct.pack(HDR_FMT, magic, 1, len(tensors), dir_off, data_off, meta_off, len(meta_b), cur))
                f.write(b"\x00" * (meta_off - f.tell()))
                f.write(meta_b)
                f.write(b"\x00" * (dir_off - f.tell()))
                for (name, fmt, sh, raw), off in zip(tensors, offs):
                    sh4 = (sh + [0, 0, 0, 0])[:4]
                    chk = fnv1a_64(raw) if len(raw) <= 2_000_000 else 0
                    f.write(struct.pack(ENT_FMT, name.encode("utf-8").ljust(128, b"\x00"), fmt, len(sh), 0, *sh4, off, len(raw), chk))
                f.write(b"\x00" * (data_off - f.tell()))
                for (_, _, _, raw), off in zip(tensors, offs):
                    f.write(b"\x00" * (off - f.tell()))
                    f.write(raw)
                if cur > f.tell():
                    f.write(b"\x00" * (cur - f.tell()))

            st1 = repack_jane_expert_order(in_p, mid_p, perms)
            assert st1["n_tensors_permuted"] == n_layers * 10
            vr1 = verify_repacked_container(in_p, mid_p, perms)
            assert vr1["verified_permuted_tensors"] == n_layers * 10

            # Inverse permutation recovers exact original payloads!
            repack_jane_expert_order(mid_p, rec_p, inv_perms)
            ident_map = {li: list(range(n_exp)) for li in range(n_layers)}
            verify_repacked_container(in_p, rec_p, ident_map)

    print(
        f"[PASS] repack_jane_expert_order.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(E=256 & E=128, 10 MoE tensors/layer, FP64 max_abs<1e-12, OPTCv001+JANEv001 round-trip & inverse exact)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct `.jane` MoE spectral+hot-K expert permutation repacker")
    ap.add_argument("--self-test", action="store_true", help="Run FP64 invariance & container round-trip self-test")
    ap.add_argument("--coact-bin", default="", help="Input binary co-activation dump from router stats collector")
    ap.add_argument("--write-order", default="", help="Output JSON path for computed per-layer spectral expert order")
    ap.add_argument("--hot-k", type=int, default=64, help="Hot expert partition size (default: 64)")
    ap.add_argument("--mode", default="blend", choices=["blend", "decode", "prefill", "same", "win8"])
    ap.add_argument("--decode-weight", type=float, default=0.70, help="Decode weight in blend mode (default: 0.70)")
    ap.add_argument("--win8-weight", type=float, default=0.50, help="8-token window weight vs same-token (default: 0.50)")
    ap.add_argument("--in", dest="in_path", default="", help="Source `.jane` container path")
    ap.add_argument("--out", dest="out_path", default="", help="Destination repacked `.jane` container path")
    ap.add_argument("--expert-order", default="", help="Per-layer expert permutation JSON path")
    ap.add_argument("--verify", action="store_true", help="Verify output `.jane` against input & permutation after repacking")
    ap.add_argument("--allow-partial", action="store_true", help="Allow permuting a subset of layers")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    order_dict: dict[int, list[int]] | None = None
    order_meta: dict[str, Any] | None = None

    if args.coact_bin:
        coact = load_coact_bin(Path(args.coact_bin))
        perms_str, summary = build_spectral_order_from_coact(
            coact,
            hot_k=args.hot_k,
            mode=args.mode,
            decode_weight=args.decode_weight,
            win8_weight=args.win8_weight,
        )
        order_dict = {int(k): v for k, v in perms_str.items()}
        order_meta = {
            "expert_order_info": {
                "hot_k": args.hot_k,
                "mode": args.mode,
                "decode_weight": args.decode_weight,
                "win8_weight": args.win8_weight,
                "mean_dec_hot_hit": summary["mean_dec_hot_hit"],
                "mean_pre_hot_hit": summary["mean_pre_hot_hit"],
            }
        }
        payload = {"perm": perms_str, "summary": summary}
        if args.write_order:
            out_j = Path(args.write_order)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[SPECTRAL] Wrote {out_j}", flush=True)
        print(
            f"[SPECTRAL] L={summary['n_layers']} E={summary['n_experts']} hot_k={args.hot_k} mode={args.mode} | "
            f"dec_hot_hit={summary['mean_dec_hot_hit']*100:.2f}% pre_hot_hit={summary['mean_pre_hot_hit']*100:.2f}% | "
            f"dec_same_span: {summary['mean_dec_same_span_base']:.2f}->{summary['mean_dec_same_span_spec']:.2f} | "
            f"dec_win8_span: {summary['mean_dec_win8_span_base']:.2f}->{summary['mean_dec_win8_span_spec']:.2f} | "
            f"hot_intra_span(freq_only->fiedler): {summary['mean_hot_intra_span_freq_only']:.2f}->{summary['mean_hot_intra_span_spec']:.2f}",
            flush=True,
        )

    if args.in_path and args.out_path:
        if order_dict is None:
            if not args.expert_order:
                ap.error("--in/--out requires either --expert-order or --coact-bin")
            order_dict = load_expert_order(Path(args.expert_order))
        stats = repack_jane_expert_order(
            Path(args.in_path),
            Path(args.out_path),
            order_dict,
            allow_partial=args.allow_partial,
            meta_extra=order_meta,
        )
        print(f"[REPACK OK] {json.dumps(stats)}", flush=True)
        if args.verify:
            vstats = verify_repacked_container(Path(args.in_path), Path(args.out_path), order_dict)
            print(f"[VERIFY OK] {json.dumps(vstats)}", flush=True)
    elif not args.coact_bin:
        ap.print_help()


if __name__ == "__main__":
    main()
