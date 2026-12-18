#!/usr/bin/env python3
"""Offline calibration CLI for DEFECT 2D-VQ QSA Indexer Keys (arXiv:2612.22714).

Reads pre-RoPE block-4 indexer keys and post-norm query 2x2 covariances across
all QSA layers, fits per-pair 2D codebooks for bit widths b in {1, 2, 4, 8},
solves the exact Multiple-Choice Knapsack Problem (MCKP) DP for global bit
allocation under a target BPE budget, and writes a compact DKB1 binary codebook.

Key Phylotic adaptations for partial-IMRoPE (N_ROT = D_idx / 2):
  - RoPE pairs (p = 0..N_ROT/2 - 1): dims (p, p + N_ROT/2), phase-averaged
    query-energy cost E_{i,b} = 0.5 * tr(Q_i) * MSE_{i,b}.
  - NoPE pairs (p = N_ROT/2..D_idx/2 - 1): dims (N_ROT + 2*j, N_ROT + 2*j + 1),
    exact anisotropic covariance cost E_{i,b} = tr(Q_i @ S_{i,b}) evaluated
    under Euclidean nearest-centroid assignment (matching the GPU encoder).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BIT_WIDTHS = (1, 2, 4, 8)
CENTROID_COUNTS = (2, 4, 16, 256)
DKC_MAGIC = b"DKC1"
DKB_MAGIC = b"DKB1"
DKB_VERSION = 1


def _kmeans_2d_single(
    pts: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iters: int = 100,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fast vectorized 2D Lloyd k-means with greedy k-means++ seeding."""
    n = pts.shape[0]
    if n <= k:
        centers = np.zeros((k, 2), dtype=np.float32)
        centers[:n] = pts
        if n < k and n > 0:
            centers[n:] = pts[-1]
        labels = np.arange(n, dtype=np.int32)
        return centers, labels, 0.0

    # Fast vectorized greedy k-means++ initialization
    n_local = min(3, max(1, int(1 + math.log2(max(k, 2)) // 2)))
    centers = np.empty((k, 2), dtype=np.float32)
    idx0 = int(rng.integers(0, n))
    centers[0] = pts[idx0]
    closest_d2 = (pts[:, 0] - centers[0, 0]) ** 2 + (pts[:, 1] - centers[0, 1]) ** 2

    for c in range(1, k):
        pot = float(closest_d2.sum())
        if pot <= 1e-18:
            centers[c] = pts[int(rng.integers(0, n))]
            continue
        # Fast cumulative-sum sampling without Python overhead of rng.choice(p=...)
        cdf = np.cumsum(closest_d2, dtype=np.float64)
        u = rng.random(n_local) * cdf[-1]
        cand_ids = np.searchsorted(cdf, u, side="right")
        np.clip(cand_ids, 0, n - 1, out=cand_ids)
        cand_pts = pts[cand_ids]  # [n_local, 2]
        dx = pts[:, 0:1] - cand_pts[None, :, 0]
        dy = pts[:, 1:2] - cand_pts[None, :, 1]
        cand_d2 = dx * dx + dy * dy
        min_d2 = np.minimum(closest_d2[:, None], cand_d2)
        pots = min_d2.sum(axis=0)
        best = int(np.argmin(pots))
        centers[c] = cand_pts[best]
        closest_d2 = min_d2[:, best]

    pts_norm2 = np.sum(pts * pts, axis=1, keepdims=True)  # [n, 1]
    labels = np.zeros(n, dtype=np.int32)

    for _ in range(max_iters):
        c_norm2 = np.sum(centers * centers, axis=1)[None, :]  # [1, k]
        # Squared Euclidean distance matrix [n, k]
        d2 = pts_norm2 + c_norm2 - 2.0 * (pts @ centers.T)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)

        counts = np.bincount(new_labels, minlength=k)
        sx = np.bincount(new_labels, weights=pts[:, 0], minlength=k)
        sy = np.bincount(new_labels, weights=pts[:, 1], minlength=k)

        new_centers = centers.copy()
        non_empty = counts > 0
        new_centers[non_empty, 0] = (sx[non_empty] / counts[non_empty]).astype(np.float32)
        new_centers[non_empty, 1] = (sy[non_empty] / counts[non_empty]).astype(np.float32)

        # Re-seed any empty clusters to highest-error points
        if not np.all(non_empty):
            empty_ids = np.where(~non_empty)[0]
            assigned_d2 = d2[np.arange(n), new_labels]
            worst_pts = np.argsort(assigned_d2)[-len(empty_ids):]
            for ei, pi in zip(empty_ids, worst_pts):
                new_centers[ei] = pts[pi]

        shift = float(np.sqrt(np.sum((new_centers - centers) ** 2)))
        scale = float(np.sqrt(np.sum(centers ** 2))) + 1e-8
        centers = new_centers
        labels = new_labels
        if shift / scale < tol:
            break

    resid = pts - centers[labels]
    mse = float(np.mean(np.sum(resid * resid, axis=1)))
    return centers, labels, mse


def fit_pair_codebooks(
    pts: np.ndarray,
    qcov: np.ndarray,
    is_nope: bool,
    restarts: int,
    max_iters: int,
    seed: int,
    use_query_weight: bool,
    use_anisotropic_nope: bool,
    max_bits: int = 8,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Fit b in {1,2,4,8} (up to max_bits) 2D codebooks for one pair and return (codebooks, costs[4])."""
    rng = np.random.default_rng(seed)
    pts32 = np.ascontiguousarray(pts, dtype=np.float32)
    q2 = np.array([[qcov[0], qcov[1]], [qcov[2], qcov[3]]], dtype=np.float64)
    q2 = 0.5 * (q2 + q2.T)
    q_tr = max(float(q2[0, 0] + q2[1, 1]), 1e-12)

    # Optional whitened coordinates for NoPE candidate search
    whitened_pts = None
    inv_sqrt_q = None
    if is_nope and use_query_weight and use_anisotropic_nope:
        evals, evecs = np.linalg.eigh(q2)
        evals = np.maximum(evals, q_tr * 1e-6)
        sqrt_l = np.sqrt(evals)
        inv_sqrt_l = 1.0 / sqrt_l
        # W = diag(sqrt_l) @ evecs.T
        w_mat = (sqrt_l[:, None] * evecs.T).astype(np.float32)
        inv_sqrt_q = (evecs * inv_sqrt_l[None, :]).astype(np.float32)
        whitened_pts = np.ascontiguousarray(pts32 @ w_mat.T, dtype=np.float32)

    def eval_cost(centers: np.ndarray) -> float:
        # Exact Euclidean nearest-centroid assignment matching GPU online encoder
        pts_n2 = np.sum(pts32 * pts32, axis=1, keepdims=True)
        c_n2 = np.sum(centers * centers, axis=1)[None, :]
        d2 = pts_n2 + c_n2 - 2.0 * (pts32 @ centers.T)
        lbl = np.argmin(d2, axis=1)
        resid = (pts32 - centers[lbl]).astype(np.float64)
        if not use_query_weight:
            return float(np.mean(np.sum(resid * resid, axis=1)))
        if is_nope and use_anisotropic_nope:
            # Exact tr(Q_i S_{i,b}) = mean_n (r_n^T Q_i r_n)
            s_mat = (resid.T @ resid) / float(resid.shape[0])
            return float(np.sum(q2 * s_mat))
        mse = float(np.mean(np.sum(resid * resid, axis=1)))
        return 0.5 * q_tr * mse

    codebooks: List[np.ndarray] = []
    costs = np.zeros(len(BIT_WIDTHS), dtype=np.float64)

    for bi, k in enumerate(CENTROID_COUNTS):
        if BIT_WIDTHS[bi] > max_bits:
            codebooks.append(np.zeros((k, 2), dtype=np.float32))
            costs[bi] = 1e300
            continue
        best_c = None
        best_cost = float("inf")
        for r in range(restarts):
            c_euc, _, _ = _kmeans_2d_single(pts32, k, rng, max_iters=max_iters)
            cost_euc = eval_cost(c_euc)
            if cost_euc < best_cost:
                best_cost = cost_euc
                best_c = c_euc
            # For anisotropic NoPE, also try whitened k-means (evaluated under Euclidean assignment)
            if whitened_pts is not None and r < max(1, restarts // 2):
                c_w, _, _ = _kmeans_2d_single(whitened_pts, k, rng, max_iters=max_iters)
                c_orig = (c_w @ inv_sqrt_q.T).astype(np.float32)
                cost_w = eval_cost(c_orig)
                if cost_w < best_cost:
                    best_cost = cost_w
                    best_c = c_orig
        assert best_c is not None
        codebooks.append(best_c.astype(np.float32))
        costs[bi] = best_cost

    return codebooks, costs


def solve_mckp_dp(
    costs: np.ndarray,
    target_bpe: float,
    n_layers: int,
    n_pairs: int,
    max_layer_centroids: int = 0,
    max_bits: int = 8,
) -> np.ndarray:
    """Exact Multiple-Choice Knapsack DP minimizing sum_i costs[i, w_i] s.t. sum_i b_i <= budget.

    costs: [M, 4] float64 where M = n_layers * n_pairs and columns correspond to b in {1, 2, 4, 8}.
    If max_layer_centroids > 0, enforces per-layer total centroids <= max_layer_centroids by
    demoting lowest-cost-increase 8-bit pairs in any overflowing layer and re-allocating freed bits.
    """
    m = costs.shape[0]
    assert m == n_layers * n_pairs
    max_wi = max(wi for wi, bw in enumerate(BIT_WIDTHS) if bw <= max_bits)
    total_bits = int(round(2.0 * m * target_bpe))
    total_bits = max(m * BIT_WIDTHS[0], min(m * BIT_WIDTHS[max_wi], total_bits))
    extra_cap = total_bits - m
    extra_w = [b - 1 for b in BIT_WIDTHS]  # [0, 1, 3, 7]

    inf = 1e300
    dp = np.full(extra_cap + 1, inf, dtype=np.float64)
    dp[0] = 0.0
    choice = np.zeros((m, extra_cap + 1), dtype=np.uint8)

    for i in range(m):
        new_dp = np.full(extra_cap + 1, inf, dtype=np.float64)
        row_c = costs[i]
        # w = 0 (b=1, extra=0)
        cand0 = dp + row_c[0]
        new_dp[:] = cand0
        choice[i, :] = 0
        for wi in range(1, max_wi + 1):
            ew = extra_w[wi]
            if ew > extra_cap:
                continue
            cand = dp[:-ew] + row_c[wi]
            better = cand < new_dp[ew:]
            new_dp[ew:] = np.where(better, cand, new_dp[ew:])
            choice[i, ew:] = np.where(better, wi, choice[i, ew:])
        dp = new_dp

    # Backtrack from optimal budget <= extra_cap
    best_c = int(np.argmin(dp))
    sel = np.zeros(m, dtype=np.int32)
    cur = best_c
    for i in range(m - 1, -1, -1):
        wi = int(choice[i, cur])
        sel[i] = wi
        cur -= extra_w[wi]

    # Enforce optional per-layer SMEM centroid cap (greedy minimal-regret redistribution)
    if max_layer_centroids > 0:
        sel_2d = sel.reshape(n_layers, n_pairs)
        costs_2d = costs.reshape(n_layers, n_pairs, 4)
        for _ in range(m):
            layer_c = np.array([sum(CENTROID_COUNTS[w] for w in sel_2d[l]) for l in range(n_layers)])
            if int(layer_c.max()) <= max_layer_centroids:
                break
            ov_l = int(np.argmax(layer_c))
            # Pick highest-bit pair in ov_l with smallest cost penalty to step down by 1 width
            best_p = -1
            best_pen = float("inf")
            for p in range(n_pairs):
                w = int(sel_2d[ov_l, p])
                if w > 0:
                    pen = float(costs_2d[ov_l, p, w - 1] - costs_2d[ov_l, p, w])
                    if pen < best_pen:
                        best_pen = pen
                        best_p = p
            if best_p < 0:
                break
            old_w = int(sel_2d[ov_l, best_p])
            freed = BIT_WIDTHS[old_w] - BIT_WIDTHS[old_w - 1]
            sel_2d[ov_l, best_p] = old_w - 1
            # Re-invest freed bits in non-full layers with best cost reduction per bit
            while freed > 0:
                best_gain = 0.0
                best_move = None
                for l in range(n_layers):
                    cur_cent = sum(CENTROID_COUNTS[w] for w in sel_2d[l])
                    for p in range(n_pairs):
                        w = int(sel_2d[l, p])
                        for nw in range(w + 1, 4):
                            db = BIT_WIDTHS[nw] - BIT_WIDTHS[w]
                            dc = CENTROID_COUNTS[nw] - CENTROID_COUNTS[w]
                            if db <= freed and cur_cent + dc <= max_layer_centroids:
                                gain = float(costs_2d[l, p, w] - costs_2d[l, p, nw]) / float(db)
                                if gain > best_gain:
                                    best_gain = gain
                                    best_move = (l, p, nw, db)
                if best_move is None:
                    break
                ml, mp, mnw, mdb = best_move
                sel_2d[ml, mp] = mnw
                freed -= mdb
        sel = sel_2d.reshape(m)

    return sel


def pack_layer_meta(pair_bits: np.ndarray) -> Tuple[int, int, np.ndarray]:
    """Pack per-pair bit-width metadata into byte-aligned block layout [8b | 4b | 2b | 1b].

    Returns (blk_bytes, n_centroids, pair_meta[64] uint32):
      bits  0.. 5: byte_off (0..63)
      bits  6.. 8: bit_shift (0..7)
      bits  9..16: mask (0x01, 0x03, 0x0F, 0xFF)
      bits 17..31: cb_offset (0..32767)
    """
    n_pairs = len(pair_bits)
    pair_meta = np.zeros(n_pairs, dtype=np.uint32)

    # Compute centroid offsets in pair order 0..63
    cb_offsets = np.zeros(n_pairs, dtype=np.uint32)
    cur_cb = 0
    for p in range(n_pairs):
        cb_offsets[p] = cur_cb
        cur_cb += 1 << int(pair_bits[p])
    assert cur_cb <= 32767, f"Layer centroids {cur_cb} exceeds 15-bit offset limit"

    # Assign block byte/bit positions grouped by width: 8b, then 4b, then 2b, then 1b
    bit_pos = 0
    for bw in (8, 4, 2, 1):
        # Align each band to a byte boundary for clean, non-straddling loads/stores
        if bit_pos % 8 != 0:
            bit_pos = ((bit_pos + 7) // 8) * 8
        mask = (1 << bw) - 1
        for p in range(n_pairs):
            if int(pair_bits[p]) != bw:
                continue
            byte_off = bit_pos // 8
            bit_shift = bit_pos % 8
            assert byte_off < 64, f"byte_off {byte_off} >= 64"
            assert bit_shift + bw <= 8, "Code must not straddle byte boundary"
            meta = (
                (byte_off & 0x3F)
                | ((bit_shift & 0x7) << 6)
                | ((mask & 0xFF) << 9)
                | ((int(cb_offsets[p]) & 0x7FFF) << 17)
            )
            pair_meta[p] = np.uint32(meta)
            bit_pos += bw

    raw_bytes = (bit_pos + 7) // 8
    # Pad blk_bytes to a multiple of 4 bytes so 64 blocks = 256*k bytes (exact LDG.256 multiple)
    blk_bytes = ((raw_bytes + 3) // 4) * 4
    assert blk_bytes <= 64
    return blk_bytes, cur_cb, pair_meta


def write_dkb1(
    path: Path,
    n_layers: int,
    d_idx: int,
    n_rot: int,
    target_bpe: float,
    rope_theta: float,
    layer_pair_bits: List[np.ndarray],
    layer_codebooks: List[List[np.ndarray]],
) -> Dict[str, object]:
    """Serialize calibrated codebooks to compact DKB1 binary file."""
    n_pairs = d_idx // 2
    layer_descs = []
    all_centroids: List[np.ndarray] = []
    total_centroids = 0
    max_layer_centroids = 0
    max_blk_bytes = 0
    total_blk_bytes = 0

    for l in range(n_layers):
        pbits = layer_pair_bits[l].astype(np.uint8)
        blk_bytes, n_cent, pmeta = pack_layer_meta(pbits)
        layer_c = np.concatenate(layer_codebooks[l], axis=0).astype(np.float32)
        assert layer_c.shape == (n_cent, 2)
        layer_max_abs = float(np.max(np.abs(layer_c))) if n_cent > 0 else 0.0
        layer_descs.append((blk_bytes, n_cent, total_centroids, layer_max_abs, pbits, pmeta))
        all_centroids.append(layer_c)
        total_centroids += n_cent
        max_layer_centroids = max(max_layer_centroids, n_cent)
        max_blk_bytes = max(max_blk_bytes, blk_bytes)
        total_blk_bytes += blk_bytes

    actual_bpe = (total_blk_bytes * 8.0) / float(n_layers * d_idx)
    flat_c = np.concatenate(all_centroids, axis=0).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        # 64-byte global header
        f.write(
            struct.pack(
                "<4sIIIIIIfffII4I",
                DKB_MAGIC,
                DKB_VERSION,
                n_layers,
                d_idx,
                n_rot,
                n_pairs,
                max_blk_bytes,
                float(target_bpe),
                float(actual_bpe),
                float(rope_theta),
                total_centroids,
                max_layer_centroids,
                0,
                0,
                0,
                0,
            )
        )
        for blk_bytes, n_cent, cb_off, lmax, pbits, pmeta in layer_descs:
            f.write(struct.pack("<IIIf", blk_bytes, n_cent, cb_off, lmax))
            f.write(pbits.tobytes())
            f.write(pmeta.tobytes())
        f.write(flat_c.tobytes())

    return {
        "path": str(path),
        "actual_bpe": actual_bpe,
        "max_blk_bytes": max_blk_bytes,
        "total_blk_bytes": total_blk_bytes,
        "total_centroids": total_centroids,
        "max_layer_centroids": max_layer_centroids,
        "file_bytes": path.stat().st_size,
        "layer_descs": layer_descs,
    }


def read_dkb1(path: Path) -> Dict[str, object]:
    """Read DKB1 binary codebook file back into memory for verification."""
    with open(path, "rb") as f:
        hdr = f.read(64)
        (
            magic,
            version,
            n_layers,
            d_idx,
            n_rot,
            n_pairs,
            max_blk_bytes,
            target_bpe,
            actual_bpe,
            rope_theta,
            total_centroids,
            max_layer_centroids,
            _,
            _,
            _,
            _,
        ) = struct.unpack("<4sIIIIIIfffII4I", hdr)
        assert magic == DKB_MAGIC and version == DKB_VERSION
        layers = []
        for _ in range(n_layers):
            blk_bytes, n_cent, cb_off, lmax = struct.unpack("<IIIf", f.read(16))
            pbits = np.frombuffer(f.read(n_pairs), dtype=np.uint8).copy()
            pmeta = np.frombuffer(f.read(n_pairs * 4), dtype=np.uint32).copy()
            layers.append(
                {
                    "blk_bytes": blk_bytes,
                    "n_centroids": n_cent,
                    "cb_offset": cb_off,
                    "layer_max_abs": lmax,
                    "pair_bits": pbits,
                    "pair_meta": pmeta,
                }
            )
        centroids = np.frombuffer(f.read(total_centroids * 8), dtype=np.float32).reshape(total_centroids, 2).copy()
    return {
        "n_layers": n_layers,
        "d_idx": d_idx,
        "n_rot": n_rot,
        "n_pairs": n_pairs,
        "max_blk_bytes": max_blk_bytes,
        "target_bpe": target_bpe,
        "actual_bpe": actual_bpe,
        "rope_theta": rope_theta,
        "total_centroids": total_centroids,
        "max_layer_centroids": max_layer_centroids,
        "layers": layers,
        "centroids": centroids,
    }


def read_dkc1(path: Path) -> Dict[str, object]:
    """Read DKC1 calibration & validation capture binary."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != DKC_MAGIC:
            raise ValueError(f"Expected magic {DKC_MAGIC!r}, got {magic!r}")
        n_qsa, d_idx, n_rot, n_heads, cal_blks, val_blks, val_n_q = struct.unpack("<7I", f.read(28))
        (rope_theta,) = struct.unpack("<f", f.read(4))
        n_pairs = d_idx // 2
        qcov = np.frombuffer(f.read(n_qsa * n_pairs * 4 * 8), dtype=np.float64).reshape(n_qsa, n_pairs, 4).copy()
        cal_k = np.frombuffer(f.read(n_qsa * cal_blks * d_idx * 4), dtype=np.float32).reshape(n_qsa, cal_blks, d_idx).copy()
        val_k = (
            np.frombuffer(f.read(n_qsa * val_blks * d_idx * 4), dtype=np.float32).reshape(n_qsa, val_blks, d_idx).copy()
            if val_blks > 0
            else None
        )
        val_q_pos = (
            np.frombuffer(f.read(val_n_q * 4), dtype=np.int32).copy()
            if val_n_q > 0
            else None
        )
        val_q = (
            np.frombuffer(f.read(n_qsa * val_n_q * n_heads * d_idx * 4), dtype=np.float32)
            .reshape(n_qsa, val_n_q, n_heads, d_idx)
            .copy()
            if val_n_q > 0
            else None
        )
    return {
        "n_qsa": n_qsa,
        "d_idx": d_idx,
        "n_rot": n_rot,
        "n_heads": n_heads,
        "cal_blks": cal_blks,
        "val_blks": val_blks,
        "val_n_q": val_n_q,
        "rope_theta": rope_theta,
        "qcov": qcov,
        "cal_k": cal_k,
        "val_k": val_k,
        "val_q_pos": val_q_pos,
        "val_q": val_q,
    }


def extract_pair_views(k_mat: np.ndarray, n_rot: int) -> List[np.ndarray]:
    """Extract all 64 2D pairs from K [N, D] using exact Phylotic partial-IMRoPE layout."""
    d_idx = k_mat.shape[1]
    half_rot = n_rot // 2
    n_nope_pairs = (d_idx - n_rot) // 2
    pairs: List[np.ndarray] = []
    for pi in range(half_rot):
        pairs.append(np.stack([k_mat[:, pi], k_mat[:, pi + half_rot]], axis=1))
    for j in range(n_nope_pairs):
        pairs.append(np.stack([k_mat[:, n_rot + 2 * j], k_mat[:, n_rot + 2 * j + 1]], axis=1))
    return pairs


def apply_rope_blocks(k_pre: np.ndarray, n_rot: int, rope_theta: float) -> np.ndarray:
    """Apply exact block-4 partial-IMRoPE at position p0 = 4*b (matching qsa_indexer_pack_blocks_kernel)."""
    nb, d_idx = k_pre.shape
    half = n_rot // 2
    k_post = k_pre.copy()
    p0 = (np.arange(nb, dtype=np.float32) * 4.0)[:, None]  # [NB, 1]
    pi = np.arange(half, dtype=np.float32)[None, :]  # [1, 32]
    freqs = np.power(np.float32(rope_theta), -2.0 * pi / np.float32(n_rot))
    ang = p0 * freqs
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x0 = k_pre[:, :half]
    x1 = k_pre[:, half:n_rot]
    k_post[:, :half] = x0 * c - x1 * s
    k_post[:, half:n_rot] = x1 * c + x0 * s
    return k_post


def quantize_rows_sym_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization matching qsa_indexer_pack_blocks_kernel."""
    amax = np.max(np.abs(mat), axis=-1, keepdims=True)
    sc = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(mat / sc), -127.0, 127.0).astype(np.int8)
    return q, sc.squeeze(-1)


def score_qsa_fp32(q_post: np.ndarray, k_post: np.ndarray) -> np.ndarray:
    """Compute S[nq, nb] = sum_{h=0..3} ReLU(q[nq, h] . k[nb])."""
    # q_post: [nq, 4, D], k_post: [nb, D]
    dots = np.einsum("qhd,bd->qhb", q_post, k_post, optimize=True)
    return np.maximum(dots, 0.0).sum(axis=1)


def score_qsa_int8(q_post: np.ndarray, k_post: np.ndarray) -> np.ndarray:
    """Exact INT8 baseline scoring matching qsa_rows_int8 (int8 Q + int8 K)."""
    nq, nh, d = q_post.shape
    q_i8, q_sc = quantize_rows_sym_int8(q_post.reshape(nq * nh, d))
    q_i8 = q_i8.reshape(nq, nh, d).astype(np.float32)
    q_sc = q_sc.reshape(nq, nh, 1)
    k_i8, k_sc = quantize_rows_sym_int8(k_post)
    dots = np.einsum("qhd,bd->qhb", q_i8, k_i8.astype(np.float32), optimize=True)
    return (np.maximum(dots, 0.0) * q_sc).sum(axis=1) * k_sc[None, :]


def encode_decode_defect_layer(
    k_pre: np.ndarray,
    layer_codebooks: List[np.ndarray],
    n_rot: int,
    fp16_centroids: bool = True,
) -> np.ndarray:
    """Simulate exact GPU online Euclidean encoding + codebook lookup."""
    nb, d_idx = k_pre.shape
    half = n_rot // 2
    pairs = extract_pair_views(k_pre, n_rot)
    k_rec = np.empty_like(k_pre, dtype=np.float32)
    for p, pts in enumerate(pairs):
        cb = layer_codebooks[p]
        if fp16_centroids:
            cb = cb.astype(np.float16).astype(np.float32)
        d2 = np.sum(pts * pts, axis=1, keepdims=True) + np.sum(cb * cb, axis=1)[None, :] - 2.0 * (pts @ cb.T)
        lbl = np.argmin(d2, axis=1)
        rec = cb[lbl]
        if p < half:
            k_rec[:, p] = rec[:, 0]
            k_rec[:, p + half] = rec[:, 1]
        else:
            j = p - half
            k_rec[:, n_rot + 2 * j] = rec[:, 0]
            k_rec[:, n_rot + 2 * j + 1] = rec[:, 1]
    return k_rec


def _fit_pair_worker(item):
    qi, p, pts, qc, is_nope, restarts, max_iters, seed, use_qw, use_aniso, max_bits = item
    cbs, cs = fit_pair_codebooks(
        pts,
        qc,
        is_nope=is_nope,
        restarts=restarts,
        max_iters=max_iters,
        seed=seed,
        use_query_weight=use_qw,
        use_anisotropic_nope=use_aniso,
        max_bits=max_bits,
    )
    return qi, p, cbs, cs


def evaluate_validation(
    data: Dict[str, object],
    layer_codebooks: List[List[np.ndarray]],
    layer_pair_bits: List[np.ndarray],
) -> Dict[str, float]:
    """Run exact held-out Top-512 / Top-64 / Top-16 overlap recall & cosine validation."""
    n_qsa = int(data["n_qsa"])
    n_rot = int(data["n_rot"])
    rope_theta = float(data["rope_theta"])
    val_k = data["val_k"]
    val_q = data["val_q"]
    val_q_pos = data["val_q_pos"]
    assert val_k is not None and val_q is not None and val_q_pos is not None

    rec512_vs_i8 = []
    rec512_vs_fp32 = []
    rec64_vs_i8 = []
    rec16_vs_i8 = []
    cos_vs_i8 = []
    i8_vs_fp32_rec512 = []

    print("\n[EVAL] Per-layer held-out validation (16K ctx, 4096 blks, 128 queries):")
    print(f"{'L':>2} {'Bits(1/2/4/8)':>14} {'Cent':>5} {'SMEM_KB':>7} {'BlkB':>4} {'R@512(i8)':>10} {'R@512(fp)':>10} {'R@64(i8)':>9} {'R@16(i8)':>9} {'Cos(i8)':>9}")

    for qi in range(n_qsa):
        k_pre = val_k[qi]
        q_post = val_q[qi]

        k_post_fp32 = apply_rope_blocks(k_pre, n_rot, rope_theta)
        k_rec_pre = encode_decode_defect_layer(k_pre, layer_codebooks[qi], n_rot, fp16_centroids=True)
        k_post_def = apply_rope_blocks(k_rec_pre, n_rot, rope_theta)

        s_fp32 = score_qsa_fp32(q_post, k_post_fp32)
        s_i8 = score_qsa_int8(q_post, k_post_fp32)
        s_def = score_qsa_int8(q_post, k_post_def)  # Exact GPU path: FP16 codebook + RoPE + per-blk INT8 IMMA!

        l_r512_i8, l_r512_fp, l_r64_i8, l_r16_i8, l_cos, l_i8_fp = [], [], [], [], [], []
        for q_idx, pos in enumerate(val_q_pos):
            nb_c = int(pos) // 4 + 1
            a_fp = s_fp32[q_idx, :nb_c]
            a_i8 = s_i8[q_idx, :nb_c]
            a_df = s_def[q_idx, :nb_c]

            num = float(np.dot(a_i8, a_df))
            den = float(np.linalg.norm(a_i8) * np.linalg.norm(a_df)) + 1e-12
            l_cos.append(num / den)

            for k_top, dst_list, ref_arr in (
                (512, l_r512_i8, a_i8),
                (512, l_r512_fp, a_fp),
                (64, l_r64_i8, a_i8),
                (16, l_r16_i8, a_i8),
            ):
                k_eff = min(k_top, nb_c)
                ref_top = set(np.argpartition(ref_arr, -k_eff)[-k_eff:].tolist())
                def_top = set(np.argpartition(a_df, -k_eff)[-k_eff:].tolist())
                dst_list.append(len(ref_top & def_top) / float(k_eff))

            k_eff = min(512, nb_c)
            ref_top = set(np.argpartition(a_fp, -k_eff)[-k_eff:].tolist())
            i8_top = set(np.argpartition(a_i8, -k_eff)[-k_eff:].tolist())
            l_i8_fp.append(len(ref_top & i8_top) / float(k_eff))

        pbits = layer_pair_bits[qi]
        b_counts = "/".join(str(int(np.sum(pbits == b))) for b in BIT_WIDTHS)
        blk_b, n_cent, _ = pack_layer_meta(pbits)
        smem_kb = (n_cent * 4) / 1024.0

        m512_i8 = float(np.mean(l_r512_i8))
        m512_fp = float(np.mean(l_r512_fp))
        m64_i8 = float(np.mean(l_r64_i8))
        m16_i8 = float(np.mean(l_r16_i8))
        mcos = float(np.mean(l_cos))
        mi8_fp = float(np.mean(l_i8_fp))

        rec512_vs_i8.append(m512_i8)
        rec512_vs_fp32.append(m512_fp)
        rec64_vs_i8.append(m64_i8)
        rec16_vs_i8.append(m16_i8)
        cos_vs_i8.append(mcos)
        i8_vs_fp32_rec512.append(mi8_fp)

        print(
            f"{qi:>2} {b_counts:>14} {n_cent:>5} {smem_kb:>7.2f} {blk_b:>4} "
            f"{m512_i8*100:>9.2f}% {m512_fp*100:>9.2f}% {m64_i8*100:>8.2f}% {m16_i8*100:>8.2f}% {mcos:>9.5f}"
        )

    summary = {
        "mean_r512_i8": float(np.mean(rec512_vs_i8)),
        "min_r512_i8": float(np.min(rec512_vs_i8)),
        "mean_r512_fp32": float(np.mean(rec512_vs_fp32)),
        "mean_r64_i8": float(np.mean(rec64_vs_i8)),
        "mean_r16_i8": float(np.mean(rec16_vs_i8)),
        "mean_cos_i8": float(np.mean(cos_vs_i8)),
        "baseline_i8_vs_fp32_r512": float(np.mean(i8_vs_fp32_rec512)),
    }
    print(
        f"[EVAL] MEAN: R@512(vs INT8)={summary['mean_r512_i8']*100:.2f}% (min={summary['min_r512_i8']*100:.2f}%), "
        f"R@512(vs FP32)={summary['mean_r512_fp32']*100:.2f}% (INT8 ref={summary['baseline_i8_vs_fp32_r512']*100:.2f}%), "
        f"R@64={summary['mean_r64_i8']*100:.2f}%, R@16={summary['mean_r16_i8']*100:.2f}%, Cos={summary['mean_cos_i8']:.5f}"
    )
    # Also check fixed per-layer scale INT8 (exact 126.5 headroom) + Top-512-in-Top-2048 & Mass@2048!
    rec512_fixed_i8 = []
    in2048_fixed_i8 = []
    mass2048_fixed_i8 = []
    half = n_rot // 2
    for qi in range(n_qsa):
        k_pre = val_k[qi]
        q_post = val_q[qi]
        k_post_fp32 = apply_rope_blocks(k_pre, n_rot, rope_theta)
        k_rec_pre = encode_decode_defect_layer(k_pre, layer_codebooks[qi], n_rot, fp16_centroids=True)
        k_post_def = apply_rope_blocks(k_rec_pre, n_rot, rope_theta)
        s_i8 = score_qsa_int8(q_post, k_post_fp32)
        lmax = 1e-6
        for p_idx, cb_arr in enumerate(layer_codebooks[qi]):
            if p_idx < half:
                lmax = max(lmax, float(np.max(np.hypot(cb_arr[:, 0], cb_arr[:, 1]))))
            else:
                lmax = max(lmax, float(np.max(np.abs(cb_arr))))
        fixed_sc = max(lmax / 126.5, 1e-8)
        nq, nh, d = q_post.shape
        q_i8, q_sc = quantize_rows_sym_int8(q_post.reshape(nq * nh, d))
        q_i8 = q_i8.reshape(nq, nh, d).astype(np.float32)
        q_sc = q_sc.reshape(nq, nh, 1)
        k_fix_i8 = np.clip(np.rint(k_post_def / fixed_sc), -127.0, 127.0).astype(np.int8).astype(np.float32)
        dots_f = np.einsum("qhd,bd->qhb", q_i8, k_fix_i8, optimize=True)
        s_fix = (np.maximum(dots_f, 0.0) * q_sc).sum(axis=1) * fixed_sc
        lf, l_in2048, l_mass2048 = [], [], []
        for q_idx, pos in enumerate(val_q_pos):
            nb_c = int(pos) // 4 + 1
            k_eff = min(512, nb_c)
            k2048 = min(2048, nb_c)
            ref_top = set(np.argpartition(s_i8[q_idx, :nb_c], -k_eff)[-k_eff:].tolist())
            fix_top = set(np.argpartition(s_fix[q_idx, :nb_c], -k_eff)[-k_eff:].tolist())
            fix_2048 = np.argpartition(s_fix[q_idx, :nb_c], -k2048)[-k2048:]
            ref_2048 = np.argpartition(s_i8[q_idx, :nb_c], -k2048)[-k2048:]
            lf.append(len(ref_top & fix_top) / float(k_eff))
            l_in2048.append(len(ref_top & set(fix_2048.tolist())) / float(k_eff))
            ref_m = float(np.sum(s_i8[q_idx, ref_2048])) + 1e-12
            def_m = float(np.sum(s_i8[q_idx, fix_2048]))
            l_mass2048.append(def_m / ref_m)
        rec512_fixed_i8.append(float(np.mean(lf)))
        in2048_fixed_i8.append(float(np.mean(l_in2048)))
        mass2048_fixed_i8.append(float(np.mean(l_mass2048)))
    summary["mean_r512_fixed_i8"] = float(np.mean(rec512_fixed_i8))
    summary["min_r512_fixed_i8"] = float(np.min(rec512_fixed_i8))
    summary["mean_top512_in_2048"] = float(np.mean(in2048_fixed_i8))
    summary["min_top512_in_2048"] = float(np.min(in2048_fixed_i8))
    summary["mean_mass2048"] = float(np.mean(mass2048_fixed_i8))
    print(
        f"[EVAL] FIXED-SCALE INT8: R@512={summary['mean_r512_fixed_i8']*100:.2f}% (min={summary['min_r512_fixed_i8']*100:.2f}%), "
        f"Top512-in-2048={summary['mean_top512_in_2048']*100:.3f}% (min={summary['min_top512_in_2048']*100:.3f}%), "
        f"Mass@2048={summary['mean_mass2048']*100:.3f}%",
        flush=True,
    )
    return summary


def run_self_test() -> int:
    """Self-test covering k-means, anisotropic NoPE, MCKP DP optimality, DKB1 round-trip & bit-packing."""
    print("[SELF-TEST] Running calibrate_defect_kidx.py self-tests...")
    rng = np.random.default_rng(1234)

    # 1. Verify exact MCKP DP vs brute force on a small 6-pair problem
    small_costs = rng.uniform(0.1, 10.0, size=(6, 4))
    small_costs = np.sort(small_costs, axis=1)[:, ::-1]  # monotonic decreasing with bit width
    sel_dp = solve_mckp_dp(small_costs, target_bpe=2.0, n_layers=1, n_pairs=6)
    dp_cost = sum(small_costs[i, sel_dp[i]] for i in range(6))
    dp_bits = sum(BIT_WIDTHS[sel_dp[i]] for i in range(6))
    best_bf = float("inf")
    import itertools
    for comb in itertools.product(range(4), repeat=6):
        if sum(BIT_WIDTHS[w] for w in comb) <= 24:
            c = sum(small_costs[i, comb[i]] for i in range(6))
            if c < best_bf:
                best_bf = c
    assert abs(dp_cost - best_bf) < 1e-9, f"DP cost {dp_cost} != brute-force {best_bf}"
    assert dp_bits <= 24
    print(f"  [PASS] MCKP DP exactness (cost={dp_cost:.6f} == brute-force, bits={dp_bits}/24)")

    # 2. Verify anisotropic NoPE cost beats isotropic on strongly anisotropic Q
    n_pts = 2048
    pts = np.stack([rng.normal(0.0, 1.0, n_pts), rng.normal(0.0, 4.0, n_pts)], axis=1).astype(np.float32)
    qcov_aniso = np.array([100.0, 0.0, 0.0, 0.1], dtype=np.float64)  # x-axis 1000x more important!
    cb_aniso, c_aniso = fit_pair_codebooks(pts, qcov_aniso, True, 2, 50, 7, True, True)
    cb_iso, _ = fit_pair_codebooks(pts, qcov_aniso, True, 2, 50, 7, True, False)
    # Compare actual anisotropic error on 2-bit (4 centroids)
    def true_aniso_err(cb: np.ndarray) -> float:
        d2 = np.sum((pts[:, None, :] - cb[None, :, :]) ** 2, axis=2)
        r = (pts - cb[np.argmin(d2, axis=1)]).astype(np.float64)
        return float(np.mean(100.0 * r[:, 0] ** 2 + 0.1 * r[:, 1] ** 2))
    err_a = true_aniso_err(cb_aniso[1])
    err_i = true_aniso_err(cb_iso[1])
    assert err_a < err_i * 0.7, f"Expected anisotropic error ({err_a}) << isotropic ({err_i})"
    print(f"  [PASS] Anisotropic NoPE 2-bit error {err_a:.2f} < isotropic {err_i:.2f}")

    # 3. Verify pack_layer_meta bit-packing/unpacking round-trip across all widths {1,2,4,8}
    pbits = np.array([1] * 8 + [2] * 12 + [4] * 28 + [8] * 16, dtype=np.uint8)
    rng.shuffle(pbits)
    blk_bytes, n_cent, pmeta = pack_layer_meta(pbits)
    codes_in = np.array([int(rng.integers(0, 1 << int(b))) for b in pbits], dtype=np.uint32)
    buf = np.zeros(blk_bytes, dtype=np.uint8)
    for p in range(64):
        m = int(pmeta[p])
        boff = m & 0x3F
        bsh = (m >> 6) & 0x7
        msk = (m >> 9) & 0xFF
        assert (int(codes_in[p]) & ~msk) == 0
        buf[boff] |= np.uint8((int(codes_in[p]) & msk) << bsh)
    for p in range(64):
        m = int(pmeta[p])
        boff = m & 0x3F
        bsh = (m >> 6) & 0x7
        msk = (m >> 9) & 0xFF
        got = (int(buf[boff]) >> bsh) & msk
        assert got == int(codes_in[p]), f"Mismatch at pair {p}: got {got}, expected {codes_in[p]}"
    print(f"  [PASS] Bit-pack/unpack 64-pair round-trip exact (blk_bytes={blk_bytes}, n_cent={n_cent})")

    # 4. Verify DKB1 binary write/read round-trip
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td) / "test_cb.bin"
        cbs = [[rng.normal(size=(1 << int(b), 2)).astype(np.float32) for b in pbits]]
        info = write_dkb1(tmp_p, 1, 128, 64, 2.5, 1e7, [pbits], cbs)
        rd = read_dkb1(tmp_p)
        assert rd["n_layers"] == 1 and rd["d_idx"] == 128 and rd["n_rot"] == 64
        assert rd["total_centroids"] == n_cent
        assert np.array_equal(rd["layers"][0]["pair_bits"], pbits)
        assert np.array_equal(rd["layers"][0]["pair_meta"], pmeta)
        ref_flat = np.concatenate(cbs[0], axis=0)
        assert np.allclose(rd["centroids"], ref_flat, atol=0.0)
        print(f"  [PASS] DKB1 binary round-trip exact ({info['file_bytes']} B, actual_bpe={info['actual_bpe']:.3f})")

    print("[SELF-TEST] ALL 4 TESTS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate DEFECT 2D-VQ codebooks for QSA indexer keys.")
    ap.add_argument("--input", type=Path, help="Input DKC1 calibration capture binary.")
    ap.add_argument("--out", type=Path, help="Output DKB1 codebook binary path.")
    ap.add_argument("--bpe", type=float, default=2.5, help="Target bits per scalar element (default: 2.5).")
    ap.add_argument(
        "--pareto-bpes",
        type=str,
        default="",
        help="Optional comma-separated extra BPE targets to evaluate & emit alongside --bpe (e.g. '2.0,3.0').",
    )
    ap.add_argument(
        "--max-layer-centroids",
        type=int,
        default=6144,
        help="Optional per-layer centroid cap for SMEM budget (default: 6144 = 24 KB FP16; 0 = uncapped).",
    )
    ap.add_argument("--restarts", type=int, default=4, help="k-means++ restarts per (pair, width) (default: 4).")
    ap.add_argument("--max-iters", type=int, default=100, help="Max Lloyd iterations (default: 100).")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42).")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 8))), help="Parallel worker threads.")
    ap.add_argument(
        "--max-bits", "--max-pair-bits",
        dest="max_bits",
        type=int,
        choices=[4, 8],
        default=8,
        help="Max bits per 2D pair (4 = pure <=4b register-shfl V5, 8 = allow 8b).",
    )
    ap.add_argument(
        "--uniform-4b",
        action="store_true",
        help="Shorthand for --max-bits 4 --bpe 2.0 (exact 2.000 BPE, 32 B/blk, 0B sh_cb V5).",
    )
    ap.add_argument("--no-query-weight", action="store_true", help="Ablation: disable query-energy weighting.")
    ap.add_argument("--no-anisotropic-nope", action="store_true", help="Ablation: disable anisotropic NoPE cost.")
    ap.add_argument("--self-test", action="store_true", help="Run standalone unit self-test and exit.")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.uniform_4b:
        args.max_bits = 4
        args.bpe = 2.0

    if not args.input or not args.out:
        ap.error("--input and --out are required unless --self-test is specified.")

    t0 = time.perf_counter()
    data = read_dkc1(args.input)
    n_qsa = int(data["n_qsa"])
    d_idx = int(data["d_idx"])
    n_rot = int(data["n_rot"])
    n_pairs = d_idx // 2
    half_rot = n_rot // 2
    rope_theta = float(data["rope_theta"])
    qcov = data["qcov"]
    cal_k = data["cal_k"]

    print(
        f"[CALIB] Loaded {args.input}: n_qsa={n_qsa}, D={d_idx}, N_ROT={n_rot}, "
        f"cal_blks={data['cal_blks']}, val_blks={data['val_blks']}, val_n_q={data['val_n_q']}, rope_theta={rope_theta:.1f}"
    )

    # Dynamic range diagnostic across layers & pairs
    pair_stds = []
    pair_maxs = []
    for qi in range(n_qsa):
        pvs = extract_pair_views(cal_k[qi], n_rot)
        for p in range(n_pairs):
            pair_stds.append(float(np.std(pvs[p])))
            pair_maxs.append(float(np.max(np.abs(pvs[p]))))
    print(
        f"[CALIB] Pre-RoPE K pair |max| p50={np.median(pair_maxs):.3f}, p95={np.percentile(pair_maxs, 95):.3f}, "
        f"max={np.max(pair_maxs):.3f} | std p50={np.median(pair_stds):.3f}, max={np.max(pair_stds):.3f}"
    )

    # Fit candidate 2D codebooks for all M = n_qsa * n_pairs pairs in parallel across CPU cores
    tasks = []
    for qi in range(n_qsa):
        pvs = extract_pair_views(cal_k[qi], n_rot)
        for p in range(n_pairs):
            tasks.append((
                qi, p, pvs[p], qcov[qi, p], p >= half_rot,
                args.restarts, args.max_iters, args.seed + qi * 1009 + p * 17,
                not args.no_query_weight, not args.no_anisotropic_nope, args.max_bits,
            ))

    cand_codebooks: List[List[List[np.ndarray]]] = [[[] for _ in range(n_pairs)] for _ in range(n_qsa)]
    cost_matrix = np.zeros((n_qsa * n_pairs, len(BIT_WIDTHS)), dtype=np.float64)

    print(
        f"[CALIB] Fitting {len(tasks)} pairs x 4 widths (restarts={args.restarts}, workers={args.workers}, "
        f"q_weight={not args.no_query_weight}, aniso_nope={not args.no_anisotropic_nope})...",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_i, (qi, p, cbs, cs) in enumerate(ex.map(_fit_pair_worker, tasks, chunksize=4), start=1):
            cand_codebooks[qi][p] = cbs
            cost_matrix[qi * n_pairs + p] = cs
            if done_i % 64 == 0 or done_i == len(tasks):
                print(f"[CALIB]   fitted {done_i}/{len(tasks)} pairs ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Solve global exact MCKP DP for primary --bpe and any optional --pareto-bpes
    bpe_list: List[Tuple[float, Path]] = [(args.bpe, args.out)]
    if args.pareto_bpes.strip():
        stem = args.out.stem
        for tok in args.pareto_bpes.split(","):
            tok = tok.strip()
            if not tok:
                continue
            bv = float(tok)
            if abs(bv - args.bpe) < 1e-6:
                continue
            tag = f"{bv:.1f}".replace(".", "p")
            out_p = args.out.with_name(f"{stem}_{tag}bpe{args.out.suffix}")
            bpe_list.append((bv, out_p))

    pareto_rows = []
    for target_bpe, out_path in bpe_list:
        print(f"\n==================== TARGET BPE = {target_bpe:.2f} ====================")
        # Scale SMEM centroid cap gracefully for higher BPEs (>=3.0 allows up to 9216 = 36 KB FP16)
        eff_cap = args.max_layer_centroids
        if eff_cap > 0 and target_bpe >= 2.95 and eff_cap < 9216:
            eff_cap = 9216
        sel_w = solve_mckp_dp(
            cost_matrix,
            target_bpe=target_bpe,
            n_layers=n_qsa,
            n_pairs=n_pairs,
            max_layer_centroids=eff_cap,
            max_bits=args.max_bits,
        )
        sel_2d = sel_w.reshape(n_qsa, n_pairs)

        layer_pair_bits: List[np.ndarray] = []
        layer_selected_cbs: List[List[np.ndarray]] = []
        hist = {b: 0 for b in BIT_WIDTHS}
        rope_bits_sum = 0
        nope_bits_sum = 0
        for qi in range(n_qsa):
            pbits = np.array([BIT_WIDTHS[int(sel_2d[qi, p])] for p in range(n_pairs)], dtype=np.uint8)
            layer_pair_bits.append(pbits)
            layer_selected_cbs.append([cand_codebooks[qi][p][int(sel_2d[qi, p])] for p in range(n_pairs)])
            for p, b in enumerate(pbits):
                hist[int(b)] += 1
                if p < half_rot:
                    rope_bits_sum += int(b)
                else:
                    nope_bits_sum += int(b)

        mean_bits_pair = sum(b * c for b, c in hist.items()) / float(n_qsa * n_pairs)
        print(
            f"[CALIB] Global MCKP DP allocation @ target {target_bpe:.2f} BPE (cap={eff_cap}): "
            f"1b={hist[1]}, 2b={hist[2]}, 4b={hist[4]}, 8b={hist[8]} | "
            f"mean={mean_bits_pair:.3f} b/pair ({mean_bits_pair/2.0:.3f} raw BPE) | "
            f"RoPE avg={rope_bits_sum/(n_qsa*half_rot):.2f} b/pair, NoPE avg={nope_bits_sum/(n_qsa*(n_pairs-half_rot)):.2f} b/pair"
        )

        info = write_dkb1(
            out_path,
            n_layers=n_qsa,
            d_idx=d_idx,
            n_rot=n_rot,
            target_bpe=target_bpe,
            rope_theta=rope_theta,
            layer_pair_bits=layer_pair_bits,
            layer_codebooks=layer_selected_cbs,
        )
        print(
            f"[CALIB] Wrote {info['path']} ({info['file_bytes']/1024.0:.1f} KiB): "
            f"actual_bpe={info['actual_bpe']:.3f}, total_centroids={info['total_centroids']}, "
            f"max_layer_centroids={info['max_layer_centroids']} ({info['max_layer_centroids']*4/1024.0:.2f} KiB FP16 SMEM), "
            f"max_blk_bytes={info['max_blk_bytes']}"
        )

        summary = None
        if data["val_k"] is not None and data["val_q"] is not None:
            summary = evaluate_validation(data, layer_selected_cbs, layer_pair_bits)
        pareto_rows.append((target_bpe, info, summary))

    if len(pareto_rows) > 1:
        print("\n[PARETO SUMMARY]")
        for tb, inf, sm in pareto_rows:
            if sm is not None:
                print(
                    f"  target={tb:.2f} BPE -> actual={inf['actual_bpe']:.3f} BPE, max_SMEM={inf['max_layer_centroids']*4/1024.0:.2f} KB, "
                    f"R@512(i8)={sm['mean_r512_i8']*100:.2f}% (min={sm['min_r512_i8']*100:.2f}%), "
                    f"R@64={sm['mean_r64_i8']*100:.2f}%, R@16={sm['mean_r16_i8']*100:.2f}%, Cos={sm['mean_cos_i8']:.5f}"
                )

    print(f"[CALIB] Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
