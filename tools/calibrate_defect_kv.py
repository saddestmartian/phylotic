#!/usr/bin/env python3
"""Offline calibration CLI for DEFECT Track 2 Main QSA KV 2D-VQ Codebooks (`DKM1`, arXiv:2612.22714).

Reads pre-RoPE post-RMSNorm Main QSA K samples and post-norm Q 2x2 pair covariances from an
offline `DMC1` capture file (matching the binary layout parsed in `load_dmc1()` below; note that
`--kv-mode defect` Mode 0 zero-calibration requires no capture file or codebook),
fits per-(layer, hkv, pair) 16-centroid 2D-VQ codebooks (`128` pairs x `4` bits/pair = `64 B/tok`
= `256 B / 4-tok blk` = exact `2.000 BPE`, `8 KB` SMEM per `(layer, hkv)`), and writes a compact
`DKM1` binary file consumed by `--kv-mode defect --defect-kv-codebook <path.dkm1>`.

Exploits Phylotic's Partial-IMRoPE (`N_ROT = 64` out of `D = 256` -> 75% pure NoPE!):
  - RoPE pairs `p = 0..31`   : dims `(p, p + 32)`, phase-averaged query-energy cost
  - NoPE pairs `p = 32..127` : dims `(64 + 2*(p-32), 64 + 2*(p-32) + 1)`, exact anisotropic
    covariance cost `tr(Q_i @ S_i)` evaluated under Euclidean nearest-centroid assignment!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DMC_MAGIC = b"DMC1"
DKM_MAGIC = b"DKM1"
DKM_VERSION = 1
K_CENTROIDS = 16


def _kmeans_2d_16(
    pts: np.ndarray,
    rng: np.random.Generator,
    max_iters: int = 80,
    tol: float = 1e-4,
) -> np.ndarray:
    """Fast vectorized 2D Lloyd k-means (k=16) with greedy k-means++ seeding."""
    n = pts.shape[0]
    k = K_CENTROIDS
    if n <= k:
        c = np.zeros((k, 2), dtype=np.float32)
        if n > 0:
            c[:n] = pts
            c[n:] = pts[-1]
        return c

    centers = np.empty((k, 2), dtype=np.float32)
    centers[0] = pts[int(rng.integers(0, n))]
    closest_d2 = (pts[:, 0] - centers[0, 0]) ** 2 + (pts[:, 1] - centers[0, 1]) ** 2

    for ci in range(1, k):
        pot = float(closest_d2.sum())
        if pot <= 1e-18:
            centers[ci] = pts[int(rng.integers(0, n))]
            continue
        cdf = np.cumsum(closest_d2, dtype=np.float64)
        u = rng.random(3) * cdf[-1]
        cand_ids = np.clip(np.searchsorted(cdf, u, side="right"), 0, n - 1)
        cand_pts = pts[cand_ids]
        dx = pts[:, 0:1] - cand_pts[None, :, 0]
        dy = pts[:, 1:2] - cand_pts[None, :, 1]
        min_d2 = np.minimum(closest_d2[:, None], dx * dx + dy * dy)
        best = int(np.argmin(min_d2.sum(axis=0)))
        centers[ci] = cand_pts[best]
        closest_d2 = min_d2[:, best]

    pts_n2 = np.sum(pts * pts, axis=1, keepdims=True)
    for _ in range(max_iters):
        c_n2 = np.sum(centers * centers, axis=1)[None, :]
        d2 = pts_n2 + c_n2 - 2.0 * (pts @ centers.T)
        lbl = np.argmin(d2, axis=1).astype(np.int32)
        counts = np.bincount(lbl, minlength=k)
        sx = np.bincount(lbl, weights=pts[:, 0], minlength=k)
        sy = np.bincount(lbl, weights=pts[:, 1], minlength=k)

        new_c = centers.copy()
        nz = counts > 0
        new_c[nz, 0] = (sx[nz] / counts[nz]).astype(np.float32)
        new_c[nz, 1] = (sy[nz] / counts[nz]).astype(np.float32)
        if not np.all(nz):
            empty_ids = np.where(~nz)[0]
            worst = np.argsort(d2[np.arange(n), lbl])[-len(empty_ids):]
            for ei, wi in zip(empty_ids, worst):
                new_c[ei] = pts[wi]

        shift = float(np.sqrt(np.sum((new_c - centers) ** 2)))
        scale = float(np.sqrt(np.sum(centers ** 2))) + 1e-8
        centers = new_c
        if shift / scale < tol:
            break
    return centers


def fit_pair_cb16(
    pts: np.ndarray,
    qcov: np.ndarray,
    is_nope: bool,
    restarts: int,
    max_iters: int,
    seed: int,
) -> Tuple[np.ndarray, float]:
    """Fit 16-centroid 2D codebook for one (layer, hkv, pair), returning (cb[16,2] fp32, cost)."""
    rng = np.random.default_rng(seed)
    pts32 = np.ascontiguousarray(pts, dtype=np.float32)
    q2 = np.array([[qcov[0], qcov[1]], [qcov[2], qcov[3]]], dtype=np.float64)
    q2 = 0.5 * (q2 + q2.T)
    q_tr = max(float(q2[0, 0] + q2[1, 1]), 1e-12)

    whitened = None
    inv_sqrt_q = None
    if is_nope:
        evals, evecs = np.linalg.eigh(q2)
        evals = np.maximum(evals, q_tr * 1e-6)
        w_mat = (np.sqrt(evals)[:, None] * evecs.T).astype(np.float32)
        inv_sqrt_q = (evecs * (1.0 / np.sqrt(evals))[None, :]).astype(np.float32)
        whitened = np.ascontiguousarray(pts32 @ w_mat.T, dtype=np.float32)

    def eval_cost(cb: np.ndarray) -> float:
        if pts32.shape[0] == 0:
            return 0.0
        cb16 = cb.astype(np.float16).astype(np.float32)
        pts_n2 = np.sum(pts32 * pts32, axis=1, keepdims=True)
        c_n2 = np.sum(cb16 * cb16, axis=1)[None, :]
        lbl = np.argmin(pts_n2 + c_n2 - 2.0 * (pts32 @ cb16.T), axis=1)
        resid = (pts32 - cb16[lbl]).astype(np.float64)
        if is_nope:
            s_mat = (resid.T @ resid) / float(resid.shape[0])
            return float(np.sum(q2 * s_mat))
        return 0.5 * q_tr * float(np.mean(np.sum(resid * resid, axis=1)))

    best_cb = None
    best_cost = float("inf")
    for r in range(restarts):
        c_e = _kmeans_2d_16(pts32, rng, max_iters=max_iters)
        ce = eval_cost(c_e)
        if ce < best_cost:
            best_cost, best_cb = ce, c_e
        if whitened is not None and r < max(1, restarts // 2):
            c_w = _kmeans_2d_16(whitened, rng, max_iters=max_iters)
            c_o = (c_w @ inv_sqrt_q.T).astype(np.float32)
            cw = eval_cost(c_o)
            if cw < best_cost:
                best_cost, best_cb = cw, c_o
    assert best_cb is not None
    return best_cb.astype(np.float32), best_cost


def _worker(item):
    qi, hkv, p, pts, qcov, is_nope, restarts, max_iters, seed = item
    cb, cost = fit_pair_cb16(pts, qcov, is_nope, restarts, max_iters, seed)
    return qi, hkv, p, cb, cost


def read_dmc1(path: Path) -> Dict[str, object]:
    """Read DMC1 Main-QSA K capture binary:
    Header (48 B):
      [ 0.. 3] magic = "DMC1"
      [ 4.. 7] version = 1 (uint32)
      [ 8..11] n_qsa (uint32)
      [12..15] hkv (uint32)
      [16..19] head_dim (uint32, 256)
      [20..23] n_rot (uint32, 64 or 0)
      [24..27] n_samples (uint32)
      [28..31] rope_theta (float32)
      [32..47] reserved[4] (uint32)
    Payload:
      k_pre : float16[n_qsa, hkv, n_samples, head_dim]
      qcov  : float32[n_qsa, hkv, head_dim//2, 4]  (optional; identity if absent)
    """
    with path.open("rb") as f:
        hdr = f.read(48)
        if len(hdr) < 48 or hdr[:4] != DMC_MAGIC:
            raise ValueError(f"Invalid DMC1 header in {path}")
        ver, n_qsa, hkv, d, n_rot, n_samp = struct.unpack("<6I", hdr[4:28])
        (rope_theta,) = struct.unpack("<f", hdr[28:32])
        if ver != 1 or d != 256:
            raise ValueError(f"Unsupported DMC1 version={ver} D={d}")
        k_cnt = n_qsa * hkv * n_samp * d
        raw_k = f.read(k_cnt * 2)
        if len(raw_k) != k_cnt * 2:
            raise ValueError(f"Truncated DMC1 k_pre payload in {path}: got {len(raw_k)} B, expected {k_cnt * 2} B")
        k_pre = np.frombuffer(raw_k, dtype=np.float16).reshape(n_qsa, hkv, n_samp, d)
        rem = f.read()
        n_pairs = d // 2
        qcov_bytes = n_qsa * hkv * n_pairs * 4 * 4
        if len(rem) >= qcov_bytes:
            qcov = np.frombuffer(rem[:qcov_bytes], dtype=np.float32).reshape(n_qsa, hkv, n_pairs, 4)
        else:
            qcov = np.zeros((n_qsa, hkv, n_pairs, 4), dtype=np.float32)
            qcov[..., 0] = 1.0
            qcov[..., 3] = 1.0
    return {
        "n_qsa": n_qsa,
        "hkv": hkv,
        "d": d,
        "n_rot": n_rot,
        "n_samples": n_samp,
        "rope_theta": rope_theta,
        "k_pre": k_pre,
        "qcov": qcov,
    }


def write_dkm1(
    path: Path,
    n_qsa: int,
    hkv: int,
    d: int,
    n_rot: int,
    rope_theta: float,
    centroids_f16: np.ndarray,  # [n_qsa, hkv, 128, 16, 2] float16
) -> Dict[str, object]:
    """Write compact DKM1 Main QSA KV codebook binary:
    Header (48 B):
      [ 0.. 3] magic = "DKM1"
      [ 4.. 7] version = 1 (uint32)
      [ 8..11] n_qsa (uint32)
      [12..15] hkv (uint32)
      [16..19] head_dim (uint32, 256)
      [20..23] n_rot (uint32, 64 or 0)
      [24..27] centroids_per_pair (uint32, 16)
      [28..31] rope_theta (float32)
      [32..47] reserved[4] (uint32)
    Payload:
      centroids : float16[n_qsa, hkv, 128, 16, 2]  (exact 8,192 B per (layer, hkv)!)
    """
    arr = np.ascontiguousarray(centroids_f16, dtype=np.float16)
    expected = (n_qsa, hkv, d // 2, K_CENTROIDS, 2)
    if arr.shape != expected:
        raise ValueError(f"Expected centroid shape {expected}, got {arr.shape}")
    hdr = (
        DKM_MAGIC
        + struct.pack("<6I", DKM_VERSION, n_qsa, hkv, d, n_rot, K_CENTROIDS)
        + struct.pack("<f", float(rope_theta))
        + struct.pack("<4I", 0, 0, 0, 0)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())
    return {"path": str(path), "file_bytes": len(hdr) + arr.nbytes}


def read_dkm1(path: Path) -> Dict[str, object]:
    with path.open("rb") as f:
        hdr = f.read(48)
        if len(hdr) < 48 or hdr[:4] != DKM_MAGIC:
            raise ValueError(f"Invalid DKM1 magic in {path}")
        ver, n_qsa, hkv, d, n_rot, k_c = struct.unpack("<6I", hdr[4:28])
        (rope_theta,) = struct.unpack("<f", hdr[28:32])
        if ver != DKM_VERSION or d != 256 or k_c != K_CENTROIDS:
            raise ValueError(f"Unsupported DKM1 ver={ver} d={d} k={k_c}")
        cnt = n_qsa * hkv * (d // 2) * k_c * 2
        raw_cb = f.read(cnt * 2)
        if len(raw_cb) != cnt * 2:
            raise ValueError(f"Truncated DKM1 centroid payload in {path}: got {len(raw_cb)} B, expected {cnt * 2} B")
        cb = np.frombuffer(raw_cb, dtype=np.float16).reshape(n_qsa, hkv, d // 2, k_c, 2)
    return {
        "n_qsa": n_qsa,
        "hkv": hkv,
        "d": d,
        "n_rot": n_rot,
        "rope_theta": rope_theta,
        "centroids": cb,
    }


def extract_pair(k_mat: np.ndarray, p: int, n_rot: int) -> np.ndarray:
    half = n_rot // 2
    if p < half:
        return np.stack([k_mat[:, p], k_mat[:, p + half]], axis=1)
    j = p - half
    return np.stack([k_mat[:, n_rot + 2 * j], k_mat[:, n_rot + 2 * j + 1]], axis=1)


def run_self_test() -> int:
    print("[SELF-TEST] Running calibrate_defect_kv.py self-tests...")
    rng = np.random.default_rng(42)
    n_qsa, hkv, d, n_rot, n_samp = 2, 2, 256, 64, 512
    ch_sc = np.exp(rng.normal(0.0, 0.7, size=(1, 1, 1, d))).astype(np.float32)
    k_raw = (rng.normal(0.0, 1.0, size=(n_qsa, hkv, n_samp, d)) * ch_sc).astype(np.float16)
    qcov = np.zeros((n_qsa, hkv, 128, 4), dtype=np.float32)
    qcov[..., 0] = 1.0
    qcov[..., 3] = 1.0
    with tempfile.TemporaryDirectory() as td:
        dmc_p = Path(td) / "cap.dmc1"
        dkm_p = Path(td) / "cb.dkm1"
        hdr = DMC_MAGIC + struct.pack("<6I", 1, n_qsa, hkv, d, n_rot, n_samp) + struct.pack("<f", 1e7) + struct.pack("<4I", 0, 0, 0, 0)
        with dmc_p.open("wb") as f:
            f.write(hdr)
            f.write(k_raw.tobytes())
            f.write(qcov.tobytes())
        data = read_dmc1(dmc_p)
        assert data["k_pre"].shape == (n_qsa, hkv, n_samp, d)
        cb_out = np.zeros((n_qsa, hkv, 128, 16, 2), dtype=np.float16)
        for qi in range(n_qsa):
            for hi in range(hkv):
                km = data["k_pre"][qi, hi].astype(np.float32)
                for p in range(128):
                    pts = extract_pair(km, p, n_rot)
                    cb, _ = fit_pair_cb16(pts, qcov[qi, hi, p], p >= (n_rot // 2), restarts=1, max_iters=20, seed=p + 1)
                    cb_out[qi, hi, p] = cb.astype(np.float16)
        info = write_dkm1(dkm_p, n_qsa, hkv, d, n_rot, 1e7, cb_out)
        rd = read_dkm1(dkm_p)
        assert np.array_equal(rd["centroids"], cb_out)
        print(f"  [PASS] DMC1 -> fit -> DKM1 round-trip exact ({info['file_bytes']} B)")
    print("[SELF-TEST] ALL TESTS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate DEFECT Track 2 Main QSA KV DKM1 codebooks.")
    ap.add_argument("--input", type=Path, help="Input DMC1 capture binary.")
    ap.add_argument("--out", type=Path, help="Output DKM1 codebook binary.")
    ap.add_argument("--restarts", type=int, default=3, help="k-means++ restarts per pair (default: 3).")
    ap.add_argument("--max-iters", type=int, default=80, help="Max Lloyd iterations (default: 80).")
    ap.add_argument("--max-samples", type=int, default=16384, help="Subsample cap per (layer, hkv) (default: 16384).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 8)))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.input or not args.out:
        ap.error("--input and --out are required unless --self-test is set.")

    t0 = time.perf_counter()
    data = read_dmc1(args.input)
    n_qsa = int(data["n_qsa"])
    hkv = int(data["hkv"])
    d = int(data["d"])
    n_rot = int(data["n_rot"])
    rope_theta = float(data["rope_theta"])
    k_pre = data["k_pre"]
    qcov = data["qcov"]
    n_samp = k_pre.shape[2]
    half_rot = n_rot // 2

    rng = np.random.default_rng(args.seed)
    if n_samp > args.max_samples:
        sel_idx = np.sort(rng.choice(n_samp, size=args.max_samples, replace=False))
    else:
        sel_idx = np.arange(n_samp)

    print(
        f"[DKM1] Loaded {args.input}: n_qsa={n_qsa}, hkv={hkv}, D={d}, N_ROT={n_rot}, "
        f"samples={n_samp} (fit={len(sel_idx)}), rope_theta={rope_theta:.1f}",
        flush=True,
    )

    tasks = []
    for qi in range(n_qsa):
        for hi in range(hkv):
            km = k_pre[qi, hi, sel_idx].astype(np.float32)
            for p in range(d // 2):
                pts = extract_pair(km, p, n_rot)
                tasks.append((
                    qi, hi, p, pts, qcov[qi, hi, p], p >= half_rot,
                    args.restarts, args.max_iters, args.seed + qi * 10007 + hi * 997 + p * 17,
                ))

    cb_out = np.zeros((n_qsa, hkv, d // 2, K_CENTROIDS, 2), dtype=np.float16)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_i, (qi, hi, p, cb, _) in enumerate(ex.map(_worker, tasks, chunksize=8), start=1):
            cb_out[qi, hi, p] = cb.astype(np.float16)
            if done_i % 256 == 0 or done_i == len(tasks):
                print(f"[DKM1]   fitted {done_i}/{len(tasks)} pairs ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Report SQNR & cosine across all layers
    sqnrs, coss = [], []
    for qi in range(n_qsa):
        for hi in range(hkv):
            km = k_pre[qi, hi, sel_idx[: min(2048, len(sel_idx))]].astype(np.float32)
            rec = np.zeros_like(km)
            for p in range(d // 2):
                pts = extract_pair(km, p, n_rot)
                cb = cb_out[qi, hi, p].astype(np.float32)
                d2 = np.sum(pts * pts, axis=1, keepdims=True) + np.sum(cb * cb, axis=1)[None, :] - 2.0 * (pts @ cb.T)
                r = cb[np.argmin(d2, axis=1)]
                if p < half_rot:
                    rec[:, p] = r[:, 0]
                    rec[:, p + half_rot] = r[:, 1]
                else:
                    j = p - half_rot
                    rec[:, n_rot + 2 * j] = r[:, 0]
                    rec[:, n_rot + 2 * j + 1] = r[:, 1]
            mse = float(np.mean((km - rec) ** 2))
            pwr = float(np.mean(km ** 2)) + 1e-12
            sqnrs.append(-10.0 * math.log10(mse / pwr))
            c = float(np.mean(np.sum(km * rec, axis=1) / (np.linalg.norm(km, axis=1) * np.linalg.norm(rec, axis=1) + 1e-12)))
            coss.append(c)

    info = write_dkm1(args.out, n_qsa, hkv, d, n_rot, rope_theta, cb_out)
    print(
        f"[DKM1] Wrote {info['path']} ({info['file_bytes'] / 1024.0:.1f} KiB) in {time.perf_counter() - t0:.1f}s | "
        f"Mean K-SQNR={np.mean(sqnrs):.2f} dB (min={np.min(sqnrs):.2f}), Mean Cos={np.mean(coss):.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
