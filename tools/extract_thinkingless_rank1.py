#!/usr/bin/env python3
"""Closed-Form Oblique Ridge-LDA Rank-1 Thinkingless Adapter Extractor (`tools/extract_thinkingless_rank1.py`).

Extracts zero-backprop Rank-1 steering adapters (`layers.<l>.attn_residual.lora_A/B.weight`)
for Qwen4-35B-A3B-MDD (and reusable across Flash-Next, Nano, and Muse) from local RTX 5090
traces using Phylotic's `/v1/internal/extract-taps` all-layer residual tap endpoint.

Algorithm:
  1. Contrasts late circular re-verification thinking tokens (`H_loop`) against concise direct
     reasoning / conclusion-commitment tokens (`H_concise`).
  2. Estimates ridge-regularized clean non-reasoning activation covariance (`Sigma_clean`) from
     a neutral prose/code/math calibration corpus to minimize clean PPL drift.
  3. Solves closed-form Oblique Ridge-LDA per layer:
       v_l = normalize(Sigma_clean^{-1} (mu_loop - mu_concise))       # read gate (fires on circular loops)
       u_l = normalize(Sigma_clean^{-1} (mu_concise - mu_loop))       # write vector (nudges to conclude)
  4. Orthogonally projects both `u_l` and `v_l` against optional abliteration basis vectors
     (`--abliteration-adapter`) and enforces `max |cos| <= 0.02`.
  5. Ranks layers by Fisher SNR `((v_l^T delta_mu)^2) / (v_l^T Sigma_clean v_l)`, selects the
     top-K layers, calibrates per-layer Frobenius norm, and exports a BF16 `.safetensors` adapter
     directly loadable via `phylotic-server --thinkingless <adapter.safetensors>`.

Usage:
  # Self-test (pure CPU, no server/GPU required):
  python tools/extract_thinkingless_rank1.py --self-test

  # Collect on-policy reasoning traces from a running phylotic-server:
  python tools/extract_thinkingless_rank1.py --mode collect --server http://127.0.0.1:8099 \
      --traces-out traces.jsonl --max-prompts 32

  # Extract Rank-1 adapter via /v1/internal/extract-taps (requires --enable-tap-extract):
  python tools/extract_thinkingless_rank1.py --mode extract --server http://127.0.0.1:8099 \
      --traces-in traces.jsonl --out qwen4_thinkingless_rank1.safetensors \
      --n-layers 40 --top-k-layers 10 --tap-mode attn_in
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_MAX_ABLAT_COS = 0.02
DEFAULT_RIDGE_LAMBDA = 1e-2
DEFAULT_CLEAN_MEAN_WEIGHT = 0.25
DEFAULT_TARGET_FROB = 0.65

_RECHECK_CUE_RE = re.compile(
    r"\b(?:wait|actually|hold on|let me double[- ]?check|let me re[- ]?check|"
    r"let's double[- ]?check|let's verify|let me verify|alternatively|"
    r"on second thought|check again|re-?verify|just to be sure)\b",
    re.IGNORECASE,
)

DEFAULT_REASONING_PROMPTS: tuple[str, ...] = (
    "A fair 6-sided die is rolled until a 6 appears. What is the expected number of rolls, given that all rolls before the first 6 are even? Show your reasoning and give the exact answer.",
    "Find the number of positive integers n <= 1000 such that n^2 + 3n + 2 is divisible by 12. Provide the exact count.",
    "Three circles of radius 1 are mutually tangent externally. What is the radius of the smallest circle that encloses all three? Express in exact radical form.",
    "Let f(x) = x^3 - 3x + 1. How many real solutions does f(f(x)) = 0 have? Prove your answer.",
    "In a tournament of 8 players, every pair plays once with no ties. What is the maximum possible number of 3-cycles (A beats B, B beats C, C beats A)?",
    "Determine the last two digits of 7^(7^7). Show the modular arithmetic cleanly.",
    "A particle moves on a 2D integer grid starting at (0,0). Each step moves +1 in x or +1 in y. How many paths to (6,6) never cross above the line y = x + 1?",
    "Solve for all real x: sqrt(x + 3 - 4*sqrt(x - 1)) + sqrt(x + 8 - 6*sqrt(x - 1)) = 1.",
    "An ideal gas undergoes a reversible adiabatic expansion from V1 to 2*V1 with gamma = 5/3. By what factor does the RMS molecular speed change?",
    "Suppose A is a 3x3 real skew-symmetric matrix with eigenvalues 0, 2i, -2i. Compute det(I + A^2) and trace(exp(pi * A / 2)).",
    "Write a concise proof of whether every planar graph without triangles is 3-colorable, and identify the exact theorem name.",
    "Given a binary tree with n leaves where every internal node has 2 children, prove the exact relationship between the sum of 2^(-depth) over all leaves and 1.",
)

DEFAULT_CLEAN_CALIBRATION_TEXTS: tuple[str, ...] = (
    "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
    "In classical thermodynamics, the Helmholtz free energy F = U - TS measures the useful work obtainable from a closed system at constant temperature and volume.",
    "The HTTP/1.1 protocol supports persistent connections by default, allowing multiple request-response pairs to reuse a single TCP socket without repeated handshakes.",
    "PostgreSQL uses multi-version concurrency control (MVCC) so readers never block writers and writers never block readers when accessing consistent table snapshots.",
    "Photosynthesis converts light energy into chemical energy through light-dependent reactions in the thylakoid membrane and carbon fixation in the Calvin cycle.",
    "struct RingBuffer { std::vector<uint8_t> data; size_t head = 0; size_t tail = 0; bool empty() const noexcept { return head == tail; } };",
)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even BF16 conversion
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def read_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    """Reads a safetensors file (BF16/F16/F32) into float32 numpy arrays using pure stdlib + numpy."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    (hdr_len,) = struct.unpack_from("<Q", raw, 0)
    data_start = 8 + hdr_len
    if hdr_len == 0 or data_start > len(raw):
        raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
    hdr = json.loads(raw[8:data_start].decode("utf-8"))
    out: dict[str, np.ndarray] = {}
    for name, entry in hdr.items():
        if name == "__metadata__":
            continue
        dtype = entry["dtype"]
        shape = tuple(int(x) for x in entry["shape"])
        s0, s1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        chunk = raw[data_start + s0 : data_start + s1]
        if dtype == "F32":
            arr = np.frombuffer(chunk, dtype="<f4").copy().reshape(shape)
        elif dtype == "F16":
            arr = np.frombuffer(chunk, dtype="<f2").astype(np.float32).reshape(shape)
        elif dtype == "BF16":
            arr = _bf16_u16_to_f32(np.frombuffer(chunk, dtype="<u2")).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
        out[name] = arr
    return out


def write_safetensors_bf16(
    path: Path,
    tensors_f32: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> str:
    """Writes float32 tensors as BF16 `.safetensors` and returns SHA-256 hex digest."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors_f32.keys()):
        arr = np.ascontiguousarray(tensors_f32[name], dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in tensor {name!r}")
        bf16_bytes = _f32_to_bf16_u16(arr).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(bf16_bytes)],
        }
        payload_parts.append(bf16_bytes)
        offset += len(bf16_bytes)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(payload_parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def load_abliteration_basis_by_layer(path: Path) -> dict[int, list[np.ndarray]]:
    """Loads optional abliteration directions per layer for strict orthogonality projection."""
    tensors = read_safetensors_f32(path)
    basis: dict[int, list[np.ndarray]] = {}
    l_re = re.compile(r"(?:^L(\d+)_|layers\.(\d+)\.)")
    for name, arr in tensors.items():
        m = l_re.search(name)
        if not m:
            continue
        lid = int(m.group(1) if m.group(1) is not None else m.group(2))
        mat = np.asarray(arr, dtype=np.float64)
        if mat.ndim == 1:
            vecs = [mat]
        elif mat.ndim == 2:
            # Treat smaller dimension as rank k, larger as hidden dim H
            if mat.shape[0] <= mat.shape[1]:
                vecs = [mat[i, :] for i in range(mat.shape[0])]
            else:
                vecs = [mat[:, j] for j in range(mat.shape[1])]
        else:
            continue
        for v in vecs:
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                basis.setdefault(lid, []).append(v / nrm)
    return basis


def orthogonalize_vector(
    vec: np.ndarray,
    basis_vecs: Sequence[np.ndarray],
    max_abs_cos: float = DEFAULT_MAX_ABLAT_COS,
) -> tuple[np.ndarray, float]:
    """Modified Gram-Schmidt orthogonalization against `basis_vecs` of matching dimension."""
    v = np.asarray(vec, dtype=np.float64).copy()
    dim = v.shape[0]
    matching = [np.asarray(b, dtype=np.float64) for b in basis_vecs if b.shape == (dim,)]
    if not matching:
        nrm = float(np.linalg.norm(v))
        return (v / nrm if nrm > 1e-12 else v), 0.0

    # Orthonormalize the matching basis via SVD with singular-value threshold so
    # rank-deficient / duplicate basis vectors never corrupt the orthogonal complement.
    B = np.stack(matching, axis=1)  # [dim, k]
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    if s.size > 0 and s[0] > 1e-12:
        rank = int(np.sum(s > (1e-10 * s[0])))
        Q = U[:, :rank]
        # Two-pass classical Gram-Schmidt against Q for near-machine-precision orthogonality
        for _ in range(2):
            v = v - Q @ (Q.T @ v)
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        raise ValueError("Vector vanished after orthogonalizing against abliteration basis")
    v = v / nrm

    worst_cos = 0.0
    for b in matching:
        bn = float(np.linalg.norm(b))
        if bn > 1e-12:
            c = abs(float(np.dot(v, b) / bn))
            if c > worst_cos:
                worst_cos = c
    if worst_cos > max_abs_cos:
        raise ValueError(
            f"Orthogonality check failed: max |cos| = {worst_cos:.6f} > {max_abs_cos:.6f}"
        )
    return v, worst_cos


@dataclasses.dataclass
class LayerRank1Result:
    layer_id: int
    fisher_snr: float
    clean_var_v: float
    clean_mean_ratio: float
    mean_sep: float
    max_ablat_cos: float
    frob_norm: float
    v_read: np.ndarray   # [H] float32 (lora_A)
    u_write: np.ndarray  # [H] float32 (lora_B)


def solve_oblique_ridge_lda_rank1(
    h_loop: np.ndarray,
    h_concise: np.ndarray,
    h_clean: np.ndarray,
    *,
    layer_id: int,
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
    clean_mean_weight: float = DEFAULT_CLEAN_MEAN_WEIGHT,
    ablation_basis: Sequence[np.ndarray] = (),
    max_ablat_cos: float = DEFAULT_MAX_ABLAT_COS,
) -> LayerRank1Result:
    """Closed-form Oblique Ridge-LDA solver for a single layer's Rank-1 (u_l, v_l) steering pair.

    Args:
      h_loop:    [N_loop, H] activations on late circular re-verification thinking tokens.
      h_concise: [N_conc, H] activations on concise direct reasoning / conclusion tokens.
      h_clean:   [N_clean, H] activations on clean non-reasoning calibration tokens (`Sigma_clean`).
    """
    X_loop = np.asarray(h_loop, dtype=np.float64)
    X_conc = np.asarray(h_concise, dtype=np.float64)
    X_cln = np.asarray(h_clean, dtype=np.float64)
    if X_loop.ndim != 2 or X_conc.ndim != 2 or X_cln.ndim != 2:
        raise ValueError("Activation matrices must be 2D [N, H]")
    if X_loop.shape[0] < 2 or X_conc.shape[0] < 2 or X_cln.shape[0] < 2:
        raise ValueError("Need >= 2 samples in each of loop, concise, and clean activation sets")
    H = X_loop.shape[1]
    if X_conc.shape[1] != H or X_cln.shape[1] != H:
        raise ValueError(f"Hidden dim mismatch: loop={H}, concise={X_conc.shape[1]}, clean={X_cln.shape[1]}")

    mu_loop = X_loop.mean(axis=0)
    mu_conc = X_conc.mean(axis=0)
    mu_clean = X_cln.mean(axis=0)
    delta_loop = mu_loop - mu_conc  # positive on circular overthinking loops

    # Clean non-reasoning second-moment penalty: centered covariance + optional uncentered clean-mean
    # outer product (`alpha * mu_clean mu_clean^T`) so `v^T x` stays near zero on clean non-reasoning text.
    Xc = X_cln - mu_clean[None, :]
    cov_clean = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    if clean_mean_weight > 0.0:
        cov_clean = cov_clean + float(clean_mean_weight) * np.outer(mu_clean, mu_clean)
    trace_scale = float(np.trace(cov_clean)) / float(H)
    reg = float(ridge_lambda) * max(trace_scale, 1e-6)
    sigma_clean = cov_clean + reg * np.eye(H, dtype=np.float64)

    # Pooled within-class thinking variance (small weight so Fisher SNR reflects both clean safety + class separation)
    Xl_c = X_loop - mu_loop[None, :]
    Xn_c = X_conc - mu_conc[None, :]
    cov_within = ((Xl_c.T @ Xl_c) + (Xn_c.T @ Xn_c)) / float(max(1, X_loop.shape[0] + X_conc.shape[0] - 2))
    sigma_oblique = sigma_clean + 0.15 * cov_within

    # Read vector v: Sigma_oblique^{-1} (mu_loop - mu_conc) -> fires on circular loops, silent on clean text
    v_raw = np.linalg.solve(sigma_oblique, delta_loop)
    # Write vector u: pushes residual stream toward concise conclusion commitment, oblique wrt Sigma_clean
    u_raw = np.linalg.solve(sigma_clean, -delta_loop)

    # Enforce strict orthogonality against any abliteration directions (|cos| <= max_ablat_cos)
    v_unit, cos_v = orthogonalize_vector(v_raw, ablation_basis, max_abs_cos=max_ablat_cos)
    u_unit, cos_u = orthogonalize_vector(u_raw, ablation_basis, max_abs_cos=max_ablat_cos)

    # Guarantee sign alignment: v^T (mu_loop - mu_conc) > 0 and u^T (mu_conc - mu_loop) > 0
    if float(np.dot(v_unit, delta_loop)) < 0.0:
        v_unit = -v_unit
    if float(np.dot(u_unit, -delta_loop)) < 0.0:
        u_unit = -u_unit

    mean_sep = float(np.dot(v_unit, delta_loop))
    clean_var_v = float(v_unit @ (sigma_clean @ v_unit))
    clean_mean_ratio = abs(float(np.dot(v_unit, mu_clean))) / max(abs(mean_sep), 1e-12)
    fisher_snr = (mean_sep * mean_sep) / max(clean_var_v, 1e-12)

    return LayerRank1Result(
        layer_id=layer_id,
        fisher_snr=fisher_snr,
        clean_var_v=clean_var_v,
        clean_mean_ratio=clean_mean_ratio,
        mean_sep=mean_sep,
        max_ablat_cos=max(cos_v, cos_u),
        frob_norm=1.0,
        v_read=v_unit.astype(np.float32),
        u_write=u_unit.astype(np.float32),
    )


def _max_abs_cos_against_basis(vec: np.ndarray, basis_vecs: Sequence[np.ndarray]) -> float:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    vn = float(np.linalg.norm(v))
    if vn <= 1e-12 or not basis_vecs:
        return 0.0
    worst = 0.0
    for b in basis_vecs:
        bv = np.asarray(b, dtype=np.float64).reshape(-1)
        if bv.shape != v.shape:
            continue
        bn = float(np.linalg.norm(bv))
        if bn > 1e-12:
            c = abs(float(np.dot(v, bv) / (vn * bn)))
            if c > worst:
                worst = c
    return worst


def build_thinkingless_adapter_from_activations(
    loop_acts_by_layer: dict[int, np.ndarray],
    concise_acts_by_layer: dict[int, np.ndarray],
    clean_acts_by_layer: dict[int, np.ndarray],
    *,
    top_k_layers: int = 10,
    min_layer: int = 2,
    max_layer: int | None = None,
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
    clean_mean_weight: float = DEFAULT_CLEAN_MEAN_WEIGHT,
    target_frob: float = DEFAULT_TARGET_FROB,
    ablation_basis_by_layer: dict[int, list[np.ndarray]] | None = None,
    max_ablat_cos: float = DEFAULT_MAX_ABLAT_COS,
    target_module: str = "attn_residual",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Computes ranked Rank-1 Thinkingless adapter tensors & diagnostic report."""
    common_layers = sorted(
        set(loop_acts_by_layer.keys())
        & set(concise_acts_by_layer.keys())
        & set(clean_acts_by_layer.keys())
    )
    if not common_layers:
        raise ValueError("No overlapping layers across loop, concise, and clean activation sets")

    eligible = [
        lid for lid in common_layers
        if lid >= min_layer and (max_layer is None or lid <= max_layer)
    ]
    if not eligible:
        raise ValueError(f"No layers remaining after filtering [{min_layer}, {max_layer}]")

    ablat_map = ablation_basis_by_layer or {}
    results: list[LayerRank1Result] = []
    for lid in eligible:
        res = solve_oblique_ridge_lda_rank1(
            loop_acts_by_layer[lid],
            concise_acts_by_layer[lid],
            clean_acts_by_layer[lid],
            layer_id=lid,
            ridge_lambda=ridge_lambda,
            clean_mean_weight=clean_mean_weight,
            ablation_basis=ablat_map.get(lid, ()),
            max_ablat_cos=max_ablat_cos,
        )
        results.append(res)

    results.sort(key=lambda r: r.fisher_snr, reverse=True)
    selected = results[: max(1, min(top_k_layers, len(results)))]
    selected.sort(key=lambda r: r.layer_id)

    # Calibrate Frobenius norm proportionally to sqrt(SNR / mean_SNR), clipped to [0.5x, 1.5x] target_frob
    mean_snr = float(np.mean([r.fisher_snr for r in selected]))
    tensors: dict[str, np.ndarray] = {}
    layer_reports: list[dict[str, Any]] = []
    worst_ablat_cos = 0.0
    worst_ablat_cos_bf16 = 0.0

    for r in selected:
        rel = math.sqrt(max(r.fisher_snr, 1e-12) / max(mean_snr, 1e-12))
        frob = float(target_frob) * max(0.5, min(1.5, rel))
        # Scale read/write evenly (||u v^T||_F = ||u||_2 * ||v||_2 = frob)
        half_scale = math.sqrt(frob)
        a_mat = (r.v_read * half_scale).reshape(1, -1).astype(np.float32)
        b_mat = (r.u_write * half_scale).reshape(-1, 1).astype(np.float32)

        # Verify post-BF16 orthogonality against abliteration basis on real exports!
        basis_l = ablat_map.get(r.layer_id, ())
        cos_bf16 = 0.0
        if basis_l:
            a_bf16 = _bf16_u16_to_f32(_f32_to_bf16_u16(a_mat))
            b_bf16 = _bf16_u16_to_f32(_f32_to_bf16_u16(b_mat))
            cos_bf16 = max(
                _max_abs_cos_against_basis(a_bf16, basis_l),
                _max_abs_cos_against_basis(b_bf16, basis_l),
            )
            if cos_bf16 > max_ablat_cos:
                raise ValueError(
                    f"Post-BF16 abliteration orthogonality failed at layer {r.layer_id}: "
                    f"max |cos| = {cos_bf16:.6f} > {max_ablat_cos:.6f}"
                )

        prefix = f"layers.{r.layer_id}.{target_module}"
        tensors[f"{prefix}.lora_A.weight"] = a_mat
        tensors[f"{prefix}.lora_B.weight"] = b_mat
        worst_ablat_cos = max(worst_ablat_cos, r.max_ablat_cos)
        worst_ablat_cos_bf16 = max(worst_ablat_cos_bf16, cos_bf16)
        layer_reports.append(
            {
                "layer_id": r.layer_id,
                "fisher_snr": round(r.fisher_snr, 6),
                "mean_sep": round(r.mean_sep, 6),
                "clean_var_v": round(r.clean_var_v, 6),
                "clean_mean_ratio": round(r.clean_mean_ratio, 6),
                "frob_norm": round(frob, 6),
                "max_ablat_cos": round(r.max_ablat_cos, 6),
                "max_ablat_cos_bf16": round(cos_bf16, 6),
            }
        )

    report = {
        "target_module": target_module,
        "selected_layers": [r.layer_id for r in selected],
        "num_selected": len(selected),
        "num_evaluated": len(results),
        "ridge_lambda": ridge_lambda,
        "clean_mean_weight": clean_mean_weight,
        "target_frob": target_frob,
        "max_ablat_cos": round(worst_ablat_cos, 6),
        "max_ablat_cos_bf16": round(worst_ablat_cos_bf16, 6),
        "layers": layer_reports,
    }
    return tensors, report


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_tap1_response(
    raw: bytes,
    expected_n_anchors: int,
    expected_n_taps: int,
) -> np.ndarray:
    """Parses and strictly validates a `/v1/internal/extract-taps` `TAP1` binary payload.

    Wire format (`src/phylotic_server.cpp`):
      header:  <4sIII  magic=b"TAP1" (0x31504154u), n_anchors, n_taps, hidden_size
      payload: [n_anchors, n_taps, hidden_size] BF16 (u16), followed by optional hidden slice.
    """
    if len(raw) < 16:
        raise RuntimeError(f"Truncated extract-taps response ({len(raw)} B < 16 B header)")
    magic, n_anc, n_taps, H = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"TAP1":
        raise RuntimeError(f"Unexpected extract-taps header magic: {magic!r} (expected b'TAP1')")
    if n_anc != expected_n_anchors:
        raise RuntimeError(
            f"extract-taps n_anchors mismatch: got {n_anc}, expected {expected_n_anchors}"
        )
    if n_taps != expected_n_taps:
        raise RuntimeError(
            f"extract-taps n_taps mismatch: got {n_taps}, expected {expected_n_taps}"
        )
    if H == 0:
        raise RuntimeError("extract-taps returned hidden_size == 0")
    expected_tap_elems = int(n_anc) * int(n_taps) * int(H)
    needed_bytes = 16 + expected_tap_elems * 2
    if len(raw) < needed_bytes:
        raise RuntimeError(
            f"Truncated extract-taps payload: got {len(raw)} B, need >= {needed_bytes} B "
            f"(n_anchors={n_anc}, n_taps={n_taps}, H={H})"
        )
    tap_u16 = np.frombuffer(raw, dtype="<u2", count=expected_tap_elems, offset=16)
    return _bf16_u16_to_f32(tap_u16).reshape(n_anc, n_taps, H)


def pad_tap_layer_batch_distinct(
    batch: Sequence[int],
    target_len: int,
    n_layers: int | None = None,
) -> tuple[list[int], int]:
    """Pads a short layer batch to `target_len` using distinct unused valid layer IDs (never duplicates)."""
    out = [int(x) for x in batch]
    if len(out) >= target_len:
        return out, 0
    used = set(out)
    upper = int(n_layers) if n_layers is not None else max(max(out, default=0) + target_len + 1, target_len)
    pad_n = 0
    for cand in range(upper):
        if len(out) >= target_len:
            break
        if cand not in used:
            out.append(cand)
            used.add(cand)
            pad_n += 1
    if len(out) < target_len:
        raise ValueError(
            f"Cannot pad batch of {len(batch)} layers to {target_len} distinct valid layers (n_layers={n_layers})"
        )
    return out, pad_n


def format_extract_prompt_prefix(prompt: str, chat_template: str = "qwen4") -> str:
    """Formats a user prompt up to the opening reasoning delimiter matching the target chat template."""
    mode = chat_template.strip().lower()
    if mode == "qwen4":
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    if mode == "muse":
        return (
            "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 512.<|eot|>"
            f"<|start|>user<|message|>{prompt}<|eot|><|start|>assistant<|thought|>"
        )
    if mode == "raw":
        return prompt + "\n<think>\n"
    raise ValueError(f"Unsupported --chat-template {chat_template!r} (expected qwen4|muse|raw)")


def load_clean_calibration_texts(path: Path | None) -> list[str]:
    """Loads clean non-reasoning calibration texts from JSONL/JSON/plain text or returns defaults."""
    if path is None:
        return list(DEFAULT_CLEAN_CALIBRATION_TEXTS)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Clean calibration file is empty: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError(f"Expected JSON array of strings in {path}")
        return [x for x in data if x.strip()]
    if path.suffix.lower() == ".jsonl":
        out: list[str] = []
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            txt = obj if isinstance(obj, str) else str(obj.get("text") or obj.get("content") or "")
            if txt.strip():
                out.append(txt)
        if not out:
            raise ValueError(f"No non-empty texts found in {path}")
        return out
    parts = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    return parts if parts else [raw]


def fetch_server_taps(
    server_url: str,
    token_ids: Sequence[int],
    anchor_positions: Sequence[int],
    tap_layers: Sequence[int],
    tap_mode: str = "attn_in",
    n_layers: int | None = None,
) -> np.ndarray:
    """Calls `POST /v1/internal/extract-taps` and returns float32 `[n_anchors, n_taps, H]`.

    Automatically falls back to 5-layer distinct batches if the server rejects > 5 layers.
    """
    base = server_url.rstrip("/")

    def _call_once(layers_batch: Sequence[int]) -> np.ndarray:
        raw = _http_post_json(
            f"{base}/v1/internal/extract-taps",
            {
                "token_ids": [int(t) for t in token_ids],
                "anchor_positions": [int(p) for p in anchor_positions],
                "tap_layers": [int(l) for l in layers_batch],
                "tap_mode": tap_mode,
            },
        )
        return parse_tap1_response(raw, len(anchor_positions), len(layers_batch))

    try:
        return _call_once(tap_layers)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and len(tap_layers) > 5:
            chunks: list[np.ndarray] = []
            for i in range(0, len(tap_layers), 5):
                batch, pad_n = pad_tap_layer_batch_distinct(
                    tap_layers[i : i + 5], target_len=5, n_layers=n_layers
                )
                arr = _call_once(batch)
                if pad_n > 0:
                    arr = arr[:, :-pad_n, :]
                chunks.append(arr)
            return np.concatenate(chunks, axis=1)
        raise


def tokenize_via_server_or_hf(
    text: str,
    *,
    tokenizer_path: Path | None = None,
) -> list[int]:
    """Tokenizes text locally using HuggingFace `tokenizers` (Rust fast tokenizer) when available."""
    if tokenizer_path is None:
        raise ValueError("--tokenizer <path/to/tokenizer.json> is required for --mode extract")
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Install `tokenizers` (pip install tokenizers) to tokenize traces for --mode extract"
        ) from exc
    tok = Tokenizer.from_file(str(tokenizer_path))
    return list(tok.encode(text, add_special_tokens=False).ids)


def select_loop_and_concise_positions(
    think_text: str,
    think_token_ids: Sequence[int],
    offset: int,
    max_per_trace: int = 16,
) -> tuple[list[int], list[int]]:
    """Selects late circular re-verification positions vs concise conclusion-commitment positions."""
    n = len(think_token_ids)
    if n < 24:
        return [], []
    # Heuristic token-index mapping for re-check cues in the middle-to-late segment
    char_len = max(1, len(think_text))
    cue_positions: list[int] = []
    for m in _RECHECK_CUE_RE.finditer(think_text):
        frac = m.start() / float(char_len)
        if 0.35 <= frac <= 0.90:
            tok_idx = min(n - 4, max(4, int(frac * n)))
            cue_positions.append(offset + tok_idx)

    # Late circular segment: 55%..85% of thinking tokens (prioritizing explicit re-check cues)
    loop_pos: list[int] = []
    if cue_positions:
        step = max(1, len(cue_positions) // max_per_trace)
        loop_pos.extend(cue_positions[::step][:max_per_trace])
    if len(loop_pos) < max_per_trace // 2:
        start_l = int(0.55 * n)
        end_l = int(0.85 * n)
        span = max(1, end_l - start_l)
        stride = max(1, span // max_per_trace)
        for p in range(start_l, end_l, stride):
            if offset + p not in loop_pos:
                loop_pos.append(offset + p)
            if len(loop_pos) >= max_per_trace:
                break

    # Concise direct reasoning / conclusion-commitment: final 8% before </think> + early direct setup (10%..22%)
    conc_pos: list[int] = []
    tail_start = max(1, int(0.92 * n))
    tail_span = max(1, n - tail_start)
    tail_stride = max(1, tail_span // max(1, max_per_trace // 2))
    for p in range(tail_start, n, tail_stride):
        conc_pos.append(offset + p)
        if len(conc_pos) >= max_per_trace:
            break

    return sorted(set(loop_pos)), sorted(set(conc_pos))


def collect_onpolicy_traces(
    server_url: str,
    traces_out: Path,
    prompts: Sequence[str],
    *,
    model: str = "default",
    max_tokens: int = 4096,
    temperature: float = 0.6,
    reasoning_effort: str = "xhigh",
) -> int:
    """Collects on-policy reasoning traces from a live phylotic-server into JSONL."""
    base = server_url.rstrip("/")
    traces_out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with traces_out.open("w", encoding="utf-8") as fout:
        for idx, prompt in enumerate(prompts):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
                "enable_thinking": True,
                "stream": False,
            }
            raw = _http_post_json(f"{base}/v1/chat/completions", payload, timeout=600.0)
            resp = json.loads(raw.decode("utf-8"))
            choice = resp["choices"][0]
            msg = choice["message"]
            rec = {
                "id": f"trace_{idx:03d}",
                "prompt": prompt,
                "reasoning_content": msg.get("reasoning_content") or "",
                "content": msg.get("content") or "",
                "finish_reason": choice.get("finish_reason", ""),
                "usage": resp.get("usage", {}),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def run_self_test() -> int:
    """Pure CPU self-test verifying Oblique Ridge-LDA, abliteration orthogonality, and safetensors I/O."""
    rng = np.random.default_rng(42)
    H = 64
    n_layers = 8
    n_loop = 48
    n_conc = 48
    n_clean = 96

    # Construct ground-truth loop direction `d_true` and clean high-variance nuisance subspace `N_clean`
    d_true = rng.standard_normal(H)
    d_true /= np.linalg.norm(d_true)

    ablat_dir = rng.standard_normal(H)
    ablat_dir /= np.linalg.norm(ablat_dir)

    nuisance = rng.standard_normal((H, 4))
    nuisance, _ = np.linalg.qr(nuisance)

    loop_acts: dict[int, np.ndarray] = {}
    conc_acts: dict[int, np.ndarray] = {}
    clean_acts: dict[int, np.ndarray] = {}
    ablat_map: dict[int, list[np.ndarray]] = {}

    # Test rank-deficient / duplicate abliteration basis (SVD threshold safety)
    for lid in range(n_layers):
        # Layers 4 and 5 carry strong circular-overthinking signal; others carry weak noise
        snr_amp = 4.0 if lid in (4, 5) else 0.15
        clean_shift = rng.standard_normal(H) * 0.5
        clean_base = (
            clean_shift[None, :]
            + rng.standard_normal((n_clean, 4)) @ (nuisance.T * 5.0)
            + 0.3 * rng.standard_normal((n_clean, H))
        )
        loop_x = 0.4 * rng.standard_normal((n_loop, H)) + snr_amp * (d_true + 0.4 * ablat_dir)[None, :]
        conc_x = 0.4 * rng.standard_normal((n_conc, H)) - snr_amp * (d_true + 0.4 * ablat_dir)[None, :]
        loop_acts[lid] = loop_x.astype(np.float32)
        conc_acts[lid] = conc_x.astype(np.float32)
        clean_acts[lid] = clean_base.astype(np.float32)
        # Deliberately pass duplicate + scaled collinear vectors to verify SVD rank-deficiency handling
        ablat_map[lid] = [
            ablat_dir.astype(np.float64),
            (ablat_dir * 2.0).astype(np.float64),
            np.zeros(H, dtype=np.float64),
        ]

    tensors, report = build_thinkingless_adapter_from_activations(
        loop_acts,
        conc_acts,
        clean_acts,
        top_k_layers=2,
        min_layer=0,
        max_layer=n_layers - 1,
        ridge_lambda=1e-2,
        clean_mean_weight=DEFAULT_CLEAN_MEAN_WEIGHT,
        target_frob=0.65,
        ablation_basis_by_layer=ablat_map,
        max_ablat_cos=DEFAULT_MAX_ABLAT_COS,
        target_module="attn_residual",
    )

    assert report["selected_layers"] == [4, 5], f"Expected top layers [4, 5], got {report['selected_layers']}"
    assert report["max_ablat_cos"] <= 1e-5, f"Abliteration orthogonality failed: {report['max_ablat_cos']}"
    assert report["max_ablat_cos_bf16"] <= DEFAULT_MAX_ABLAT_COS
    assert all("clean_mean_ratio" in lr for lr in report["layers"])
    assert len(tensors) == 4, f"Expected 4 tensors (2 layers x A/B), got {len(tensors)}"

    # Verify TAP1 wire framing contract (valid parse + fail-closed on bad magic / truncation / count mismatch)
    sample_taps = rng.standard_normal((2, 3, 8)).astype(np.float32)
    sample_u16 = _f32_to_bf16_u16(sample_taps).astype("<u2").tobytes()
    extra_hidden = _f32_to_bf16_u16(np.zeros((2, 8), dtype=np.float32)).astype("<u2").tobytes()
    valid_tap1 = struct.pack("<4sIII", b"TAP1", 2, 3, 8) + sample_u16 + extra_hidden
    parsed_taps = parse_tap1_response(valid_tap1, expected_n_anchors=2, expected_n_taps=3)
    assert parsed_taps.shape == (2, 3, 8)
    assert float(np.max(np.abs(parsed_taps - sample_taps))) < 2e-2

    for bad_label, bad_blob, exp_a, exp_t in [
        ("wrong_magic_TAPS", struct.pack("<4sIII", b"TAPS", 2, 3, 8) + sample_u16, 2, 3),
        ("truncated_hdr", b"TAP1\x00\x00", 2, 3),
        ("truncated_payload", struct.pack("<4sIII", b"TAP1", 2, 3, 8) + sample_u16[:-4], 2, 3),
        ("anchor_mismatch", valid_tap1, 1, 3),
        ("tap_mismatch", valid_tap1, 2, 4),
    ]:
        try:
            parse_tap1_response(bad_blob, expected_n_anchors=exp_a, expected_n_taps=exp_t)
            raise AssertionError(f"Expected TAP1 parser to reject {bad_label}")
        except RuntimeError:
            pass

    # Verify 5-layer distinct fallback padding never introduces duplicate layer IDs
    padded, pad_n = pad_tap_layer_batch_distinct([38, 39], target_len=5, n_layers=40)
    assert len(padded) == 5 and pad_n == 3 and len(set(padded)) == 5 and padded[:2] == [38, 39]
    assert all(0 <= l < 40 for l in padded)

    # Verify chat-template prompt formatting
    assert "<|im_start|>user\n" in format_extract_prompt_prefix("hi", "qwen4")
    assert "Reasoning strength: 512." in format_extract_prompt_prefix("hi", "muse")
    assert format_extract_prompt_prefix("hi", "raw") == "hi\n<think>\n"

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "test_thinkingless.safetensors"
        sha = write_safetensors_bf16(out_p, tensors, metadata={"method": "oblique_ridge_lda"})
        assert len(sha) == 64
        loaded = read_safetensors_f32(out_p)
        assert set(loaded.keys()) == set(tensors.keys())
        for k, orig in tensors.items():
            got = loaded[k]
            assert got.shape == orig.shape
            max_err = float(np.max(np.abs(got - orig)))
            assert max_err < 1e-2, f"BF16 roundtrip drift too high for {k}: {max_err}"
            # Verify BF16-quantized vectors also preserve |cos(vec, ablat_dir)| <= 0.02!
            flat = got.reshape(-1).astype(np.float64)
            c = abs(float(np.dot(flat, ablat_dir) / (np.linalg.norm(flat) * np.linalg.norm(ablat_dir))))
            assert c <= DEFAULT_MAX_ABLAT_COS, f"Post-BF16 abliteration |cos|={c:.5f} > {DEFAULT_MAX_ABLAT_COS}"

    # Verify cue-based position selection finds late re-check positions & concise tail
    sample_think = (
        "First let's set up the equation cleanly. " * 20
        + "Wait, let me double check that sign carefully. " * 10
        + "Actually, let's verify once more just to be sure. " * 10
        + "Therefore the exact answer is 42."
    )
    fake_ids = list(range(200))
    l_pos, c_pos = select_loop_and_concise_positions(sample_think, fake_ids, offset=100, max_per_trace=8)
    assert len(l_pos) > 0 and len(c_pos) > 0
    assert max(c_pos) > max(l_pos)

    print(
        f"[PASS] extract_thinkingless_rank1.py --self-test OK "
        f"(top_layers={report['selected_layers']}, max_ablat_cos={report['max_ablat_cos']:.2e}, BF16 round-trip OK)"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Closed-form Oblique Ridge-LDA Rank-1 Thinkingless adapter extractor")
    ap.add_argument("--self-test", action="store_true", help="Run pure CPU self-test and exit")
    ap.add_argument("--mode", choices=("collect", "extract"), default="extract")
    ap.add_argument("--server", type=str, default="http://127.0.0.1:8099")
    ap.add_argument("--model", type=str, default="default")
    ap.add_argument("--traces-out", type=Path, default=None)
    ap.add_argument("--traces-in", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--abliteration-adapter", type=Path, default=None)
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--top-k-layers", type=int, default=10)
    ap.add_argument("--min-layer", type=int, default=4)
    ap.add_argument("--max-layer", type=int, default=None)
    ap.add_argument("--tap-mode", type=str, default="attn_in")
    ap.add_argument("--chat-template", choices=("qwen4", "muse", "raw"), default="qwen4")
    ap.add_argument("--clean-texts", type=Path, default=None, help="Optional JSONL/JSON/text clean calibration corpus")
    ap.add_argument("--target-module", type=str, default="attn_residual")
    ap.add_argument("--ridge-lambda", type=float, default=DEFAULT_RIDGE_LAMBDA)
    ap.add_argument("--clean-mean-weight", type=float, default=DEFAULT_CLEAN_MEAN_WEIGHT)
    ap.add_argument("--target-frob", type=float, default=DEFAULT_TARGET_FROB)
    ap.add_argument("--max-ablat-cos", type=float, default=DEFAULT_MAX_ABLAT_COS)
    ap.add_argument("--max-prompts", type=int, default=len(DEFAULT_REASONING_PROMPTS))
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.mode == "collect":
        if args.traces_out is None:
            ap.error("--traces-out is required for --mode collect")
        prompts = list(DEFAULT_REASONING_PROMPTS[: max(1, args.max_prompts)])
        n = collect_onpolicy_traces(
            args.server, args.traces_out, prompts, model=args.model, max_tokens=args.max_tokens
        )
        print(f"[INFO] Collected {n} on-policy reasoning traces -> {args.traces_out}")
        return 0

    # --mode extract
    if args.traces_in is None or args.out is None or args.tokenizer is None:
        ap.error("--traces-in, --tokenizer, and --out are required for --mode extract")

    layers = list(range(args.n_layers))
    loop_by_l: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    conc_by_l: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    clean_by_l: dict[int, list[np.ndarray]] = {l: [] for l in layers}

    # 1. Extract loop vs concise activations from traces (using matching chat template framing)
    with args.traces_in.open("r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            prompt = str(rec.get("prompt", ""))
            think = str(rec.get("reasoning_content", ""))
            if len(think.strip()) < 100:
                continue
            prefix_txt = format_extract_prompt_prefix(prompt, args.chat_template)
            p_ids = tokenize_via_server_or_hf(prefix_txt, tokenizer_path=args.tokenizer)
            t_ids = tokenize_via_server_or_hf(think, tokenizer_path=args.tokenizer)
            full_ids = p_ids + t_ids
            l_pos, c_pos = select_loop_and_concise_positions(think, t_ids, offset=len(p_ids))
            anchors = l_pos + c_pos
            if not anchors:
                continue
            taps = fetch_server_taps(
                args.server, full_ids, anchors, layers, tap_mode=args.tap_mode, n_layers=args.n_layers
            )
            n_l = len(l_pos)
            for li_idx, lid in enumerate(layers):
                if n_l > 0:
                    loop_by_l[lid].append(taps[:n_l, li_idx, :])
                if len(c_pos) > 0:
                    conc_by_l[lid].append(taps[n_l:, li_idx, :])

    # 2. Extract clean non-reasoning calibration activations (Sigma_clean)
    clean_texts = load_clean_calibration_texts(args.clean_texts)
    for txt in clean_texts:
        ids = tokenize_via_server_or_hf(txt, tokenizer_path=args.tokenizer)
        if len(ids) < 8:
            continue
        anchors = list(range(2, len(ids), max(1, len(ids) // 24)))
        taps = fetch_server_taps(
            args.server, ids, anchors, layers, tap_mode=args.tap_mode, n_layers=args.n_layers
        )
        for li_idx, lid in enumerate(layers):
            clean_by_l[lid].append(taps[:, li_idx, :])

    loop_mat = {l: np.concatenate(v, axis=0) for l, v in loop_by_l.items() if v}
    conc_mat = {l: np.concatenate(v, axis=0) for l, v in conc_by_l.items() if v}
    clean_mat = {l: np.concatenate(v, axis=0) for l, v in clean_by_l.items() if v}

    ablat_map = (
        load_abliteration_basis_by_layer(args.abliteration_adapter)
        if args.abliteration_adapter is not None
        else {}
    )

    tensors, report = build_thinkingless_adapter_from_activations(
        loop_mat,
        conc_mat,
        clean_mat,
        top_k_layers=args.top_k_layers,
        min_layer=args.min_layer,
        max_layer=args.max_layer,
        ridge_lambda=args.ridge_lambda,
        clean_mean_weight=args.clean_mean_weight,
        target_frob=args.target_frob,
        ablation_basis_by_layer=ablat_map,
        max_ablat_cos=args.max_ablat_cos,
        target_module=args.target_module,
    )

    sha = write_safetensors_bf16(
        args.out,
        tensors,
        metadata={
            "method": "oblique_ridge_lda_rank1",
            "target_module": args.target_module,
            "tap_mode": args.tap_mode,
        },
    )
    report["sha256"] = sha
    report["output_path"] = str(args.out)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[OK] Wrote Rank-1 Thinkingless adapter -> {args.out} "
        f"(layers={report['selected_layers']}, max_ablat_cos={report['max_ablat_cos']:.4f}, sha256={sha[:16]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
