"""Phylotic `.jane` container packer with pack-time spectral/frequency expert ordering (`--expert-order`).

Wraps `pack_optc.py` and adds:
  - `--expert-order <path_to_json>`: per-layer bijection `perm[li][new_e] = old_e` (supports BOTH
    list-of-lists `[[...], ...]` and dict `{"0": [...], ...}` / `{"perm": ...}` / `{"layers": ...}`)
    validated strictly before forwarding to `pack_optc.py` so router rows `mlp.gate.weight[perm]`
    and expert weight/scale slices (`gate_up_proj`, `down_proj`, `w_gate`/`w_up`/`w_down` + scales)
    are permuted identically at pack time (0 runtime overhead, 0.000% KLD exact bijection).
  - `compute_spectral_hot_order()`: hot-K frequency + spectral/Fiedler co-activation ordering helper.
  - `--self-test-expert-order`: synthetic router + expert bijection parity & container round-trip test.
"""
from __future__ import annotations

import json
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def validate_expert_permutation(perm: list[int], n_experts: int | None = None, layer_idx: int | None = None) -> list[int]:
    """Validate that `perm[new_e] = old_e` is a strict bijection of `0..E-1`."""
    if not isinstance(perm, (list, tuple)) or len(perm) == 0:
        raise ValueError(f"Empty or non-sequence expert permutation at layer {layer_idx}")
    out = [int(x) for x in perm]
    e_cnt = len(out)
    if n_experts is not None and e_cnt != n_experts:
        raise ValueError(f"Expert permutation length {e_cnt} != expected {n_experts} at layer {layer_idx}")
    seen = [False] * e_cnt
    for idx in out:
        if idx < 0 or idx >= e_cnt or seen[idx]:
            raise ValueError(f"Invalid expert bijection at layer {layer_idx}: bad/duplicate index {idx}")
        seen[idx] = True
    return out


def load_expert_order(source: str | Path | dict[str, Any] | list[list[int]]) -> dict[int, list[int]]:
    """Load and strictly validate per-layer expert permutation JSON.

    Accepts:
      - List of lists: `perm[li][new_e] = old_e`
      - Dict keyed by layer index: `{"0": [old_e0, ...], "1": [...]}`
      - Wrapped dict: `{"perm": ...}` or `{"layers": ...}` or `{"expert_order": ...}`
    Returns canonical `{layer_idx: [old_e0, ..., old_e_{E-1}]}`.
    """
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    if isinstance(raw, dict):
        for key in ("perm", "layers", "expert_order"):
            if key in raw and isinstance(raw[key], (list, dict)):
                raw = raw[key]
                break

    out: dict[int, list[int]] = {}
    if isinstance(raw, list):
        for li, p in enumerate(raw):
            out[li] = validate_expert_permutation(p, layer_idx=li)
    elif isinstance(raw, dict):
        for k, p in raw.items():
            li = int(k)
            out[li] = validate_expert_permutation(p, layer_idx=li)
    else:
        raise ValueError(f"Unsupported expert-order JSON root type: {type(raw).__name__}")

    if not out:
        raise ValueError("Expert-order specification is empty")
    return out


def compute_spectral_hot_order(
    coactivation_or_freq: np.ndarray,
    hot_k: int = 64,
    tiered_cold: bool = True,
) -> list[int]:
    """Compute pack-time hot-K frequency + spectral (Fiedler) expert permutation `perm[new_e] = old_e`.

    - Places the top `hot_k` most frequently activated experts into contiguous indices `0..hot_k-1`
      so hot experts pack into contiguous DRAM rows/L2 pages.
    - When `tiered_cold=True` and `E > 2 * hot_k` (e.g. `E=256, hot_k=64`), keeps the next `hot_k`
      warm experts in `[hot_k .. 2*hot_k - 1]` so warm experts stay adjacent to the hot bank rather
      than scattering to the tail of HBM.
    - When a 2D `[E, E]` symmetric co-activation matrix is supplied, orders experts within each
      tier by the Fiedler vector of the normalized graph Laplacian (sign-oriented toward higher
      frequency) so frequently co-activated experts sit adjacent in HBM.
    - Returns a verified strict bijection of `0..E-1`.
    """
    arr = np.asarray(coactivation_or_freq, dtype=np.float64)
    if arr.ndim == 1:
        n_exp = int(arr.shape[0])
        freq = arr
        coact = None
    elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        n_exp = int(arr.shape[0])
        coact = 0.5 * (arr + arr.T)
        freq = np.diag(coact).copy()
        if np.all(freq == 0.0):
            freq = coact.sum(axis=1)
    else:
        raise ValueError(f"Expected 1D [E] freq or 2D [E, E] coactivation matrix, got {arr.shape}")

    def _spectral_order(indices: list[int]) -> list[int]:
        if len(indices) <= 2 or coact is None:
            return sorted(indices, key=lambda e: (-float(freq[e]), e))
        sub = np.maximum(coact[np.ix_(indices, indices)], 0.0)
        np.fill_diagonal(sub, 0.0)
        deg = sub.sum(axis=1)
        if float(deg.max()) <= 1e-12:
            return sorted(indices, key=lambda e: (-float(freq[e]), e))
        inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        lap = np.eye(len(indices)) - (inv_sqrt_d[:, None] * sub * inv_sqrt_d[None, :])
        _, evecs = np.linalg.eigh(lap)
        fiedler = evecs[:, 1]
        # Eigenvector sign is arbitrary; orient so higher-frequency experts sit closer to lower indices.
        if float(np.dot(fiedler, np.array([freq[e] for e in indices], dtype=np.float64))) > 0.0:
            fiedler = -fiedler
        order_local = sorted(
            range(len(indices)),
            key=lambda i: (float(fiedler[i]), -float(freq[indices[i]]), indices[i]),
        )
        return [indices[i] for i in order_local]

    ranked = sorted(range(n_exp), key=lambda e: (-float(freq[e]), e))
    hk = max(0, min(int(hot_k), n_exp))
    hot = _spectral_order(ranked[:hk])
    if tiered_cold and hk > 0 and n_exp > 2 * hk:
        warm = _spectral_order(ranked[hk:2 * hk])
        cold = _spectral_order(ranked[2 * hk:])
        return validate_expert_permutation(hot + warm + cold, n_experts=n_exp)
    cold = _spectral_order(ranked[hk:])
    return validate_expert_permutation(hot + cold, n_experts=n_exp)


def permute_moe_layer_tensors(
    router_w: Any,
    gate_up_w: Any,
    down_w: Any,
    perm: list[int],
    gate_up_s1: Any | None = None,
    gate_up_s2: Any | None = None,
    down_s1: Any | None = None,
    down_s2: Any | None = None,
) -> dict[str, Any]:
    """Permute router rows `router_w[perm]` and expert slices/scales identically along axis 0.

    Works seamlessly with both `numpy.ndarray` and `torch.Tensor`.
    """
    n_exp = int(router_w.shape[0])
    order = validate_expert_permutation(perm, n_experts=n_exp)

    def _take0(x: Any) -> Any:
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            return np.ascontiguousarray(x[order])
        # Torch tensor path
        idx_t = x.new_tensor(order, dtype=x.dtype).long()
        return x.index_select(0, idx_t).contiguous()

    return {
        "router_w": _take0(router_w),
        "gate_up_w": _take0(gate_up_w),
        "down_w": _take0(down_w),
        "gate_up_s1": _take0(gate_up_s1),
        "gate_up_s2": _take0(gate_up_s2),
        "down_s1": _take0(down_s1),
        "down_s2": _take0(down_s2),
    }


def _moe_forward_ref(
    x: np.ndarray,
    router_w: np.ndarray,
    gate_up_w: np.ndarray,
    down_w: np.ndarray,
    top_k: int = 8,
    gate_up_s2: np.ndarray | None = None,
    down_s2: np.ndarray | None = None,
) -> np.ndarray:
    """Exact reference top-k SwiGLU MoE forward pass for bijection invariance verification."""
    # x: [T, H], router_w: [E, H], gate_up_w: [E, 2I, H], down_w: [E, H, I]
    logits = x @ router_w.T  # [T, E]
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)

    t_cnt, h_dim = x.shape
    half_i = gate_up_w.shape[1] // 2
    out = np.zeros((t_cnt, h_dim), dtype=np.float64)
    for ti in range(t_cnt):
        top_idx = np.argsort(-probs[ti], kind="mergesort")[:top_k]
        top_w = probs[ti, top_idx]
        top_w = top_w / top_w.sum()
        xt = x[ti]
        for w_e, e in zip(top_w, top_idx):
            gu_scale = float(gate_up_s2[e]) if gate_up_s2 is not None else 1.0
            dn_scale = float(down_s2[e]) if down_s2 is not None else 1.0
            gu = (gate_up_w[e] @ xt) * gu_scale
            g_part = gu[:half_i]
            u_part = gu[half_i:]
            silu_g = g_part / (1.0 + np.exp(-g_part))
            hidden = silu_g * u_part
            y_e = (down_w[e] @ hidden) * dn_scale
            out[ti] += float(w_e) * y_e
    return out


def run_expert_order_self_test() -> None:
    """Fast synthetic CPU self-test proving exact bijection (0.000% KLD / <1e-12 FP64 diff)
    for both direct tensor permutation and `.jane` container `--expert-order` repacking!
    """
    import importlib.util

    rng = np.random.default_rng(20261218)
    n_layers, n_exp, h_dim, inter, t_cnt, top_k = 2, 128, 32, 16, 6, 8

    # 1) Build skewed co-activation matrix (make 64 specific scattered experts hot!)
    perms_list: list[list[int]] = []
    for li in range(n_layers):
        freq = rng.uniform(1.0, 5.0, size=n_exp)
        hot_true = rng.choice(n_exp, size=64, replace=False)
        freq[hot_true] += rng.uniform(50.0, 200.0, size=64)
        coact = np.outer(np.sqrt(freq), np.sqrt(freq)) * rng.uniform(0.1, 1.0, size=(n_exp, n_exp))
        coact = 0.5 * (coact + coact.T)
        np.fill_diagonal(coact, freq)
        perm = compute_spectral_hot_order(coact, hot_k=64)
        assert set(perm[:64]) == set(int(e) for e in hot_true), f"L{li}: hot-64 partition mismatch!"
        assert perm != list(range(n_exp)), "Expected non-trivial permutation"
        perms_list.append(perm)

    # 2) Verify exact MoE forward parity (router + gate_up + down + scales) in FP64
    x = rng.standard_normal((t_cnt, h_dim)) * 0.5
    for li in range(n_layers):
        router_w = rng.standard_normal((n_exp, h_dim)) * 0.25
        gate_up_w = rng.standard_normal((n_exp, 2 * inter, h_dim)) * 0.1
        down_w = rng.standard_normal((n_exp, h_dim, inter)) * 0.1
        gu_s1 = rng.uniform(0.1, 2.0, size=(n_exp, 2 * inter, h_dim // 16)).astype(np.float32)
        gu_s2 = rng.uniform(0.5, 1.5, size=(n_exp,)).astype(np.float32)
        dn_s1 = rng.uniform(0.1, 2.0, size=(n_exp, h_dim, inter // 16)).astype(np.float32)
        dn_s2 = rng.uniform(0.5, 1.5, size=(n_exp,)).astype(np.float32)

        y_orig = _moe_forward_ref(x, router_w, gate_up_w, down_w, top_k=top_k, gate_up_s2=gu_s2, down_s2=dn_s2)
        permuted = permute_moe_layer_tensors(
            router_w, gate_up_w, down_w, perms_list[li],
            gate_up_s1=gu_s1, gate_up_s2=gu_s2, down_s1=dn_s1, down_s2=dn_s2,
        )
        y_perm = _moe_forward_ref(
            x, permuted["router_w"], permuted["gate_up_w"], permuted["down_w"],
            top_k=top_k, gate_up_s2=permuted["gate_up_s2"], down_s2=permuted["down_s2"],
        )
        max_abs = float(np.max(np.abs(y_orig - y_perm)))
        assert max_abs < 1e-12, f"L{li}: MoE bijection parity failed! max_abs={max_abs}"
        # Verify s1 slices permuted identically too
        for new_e, old_e in enumerate(perms_list[li]):
            assert np.array_equal(permuted["gate_up_s1"][new_e], gu_s1[old_e])
            assert np.array_equal(permuted["down_s1"][new_e], dn_s1[old_e])

    # 3) Verify BOTH list-of-lists & dict JSON schemas + invalid permutation rejection
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_list = td_p / "order_list.json"
        p_dict = td_p / "order_dict.json"
        p_list.write_text(json.dumps(perms_list), encoding="utf-8")
        p_dict.write_text(json.dumps({str(i): p for i, p in enumerate(perms_list)}), encoding="utf-8")
        loaded_list = load_expert_order(p_list)
        loaded_dict = load_expert_order(p_dict)
        assert loaded_list == loaded_dict

        for bad in ([0, 0, 1], [0, 1, 3], []):
            rejected = False
            try:
                validate_expert_permutation(bad)
            except ValueError:
                rejected = True
            assert rejected, f"Invalid permutation {bad} was not rejected!"

        # 4) Verify end-to-end `.jane` container `--optimize-optc` + `--expert-order` round-trip!
        spec = importlib.util.spec_from_file_location("pack_optc", Path(__file__).with_name("pack_optc.py"))
        assert spec is not None and spec.loader is not None
        pack_optc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack_optc)

        in_jane = td_p / "in.jane"
        out_jane = td_p / "out.jane"
        wr = pack_optc.OptcContainerWriter()
        raw_routers: dict[int, np.ndarray] = {}
        raw_wg: dict[int, np.ndarray] = {}
        raw_wu: dict[int, np.ndarray] = {}
        raw_wd: dict[int, np.ndarray] = {}
        raw_s2: dict[int, np.ndarray] = {}
        for li in range(n_layers):
            # Store router as FP32 for exact inspection + NVFP4 packed bytes
            rw = rng.standard_normal((n_exp, h_dim)).astype(np.float32)
            wg = rng.integers(0, 256, size=(n_exp, inter, h_dim // 2), dtype=np.uint8)
            wu = rng.integers(0, 256, size=(n_exp, inter, h_dim // 2), dtype=np.uint8)
            wd = rng.integers(0, 256, size=(n_exp, h_dim, inter // 2), dtype=np.uint8)
            s2 = rng.uniform(0.1, 1.0, size=(n_exp,)).astype(np.float32)
            raw_routers[li], raw_wg[li], raw_wu[li], raw_wd[li], raw_s2[li] = rw, wg, wu, wd, s2
            wr.add(f"layers.{li}.mlp.gate.weight", pack_optc.FMT_FP32, [n_exp, h_dim], rw.tobytes())
            wr.add(f"layers.{li}.mlp.experts.w_gate.q4", pack_optc.FMT_NVFP4, [n_exp, inter, h_dim // 16], wg.tobytes())
            wr.add(f"layers.{li}.mlp.experts.w_up.q4", pack_optc.FMT_NVFP4, [n_exp, inter, h_dim // 16], wu.tobytes())
            wr.add(f"layers.{li}.mlp.experts.w_down.q4", pack_optc.FMT_NVFP4, [n_exp, h_dim, inter // 16], wd.tobytes())
            wr.add(f"layers.{li}.mlp.experts.w_gate.s2", pack_optc.FMT_FP32, [n_exp], s2.tobytes())
        wr.write(in_jane, {"arch": "qwen4_35b_a3b", "optc_version": 1, "n_layers": n_layers})

        _dispatch_to_pack_optc([
            "--optimize-optc", str(in_jane),
            "--out", str(out_jane),
            "--hc-fmt", "bf16",
            "--expert-order", str(p_list),
        ])

        # Read back out_jane and verify every single tensor row matches exact perm!
        import struct
        hdr_fmt = "<8sIIQQQQQ"
        ent_fmt = "<128sBBH4IQQQ"
        raw_bytes = out_jane.read_bytes()
        magic, _, n_tens, dir_off, _, meta_off, meta_bytes, _ = struct.unpack(hdr_fmt, raw_bytes[:struct.calcsize(hdr_fmt)])
        assert magic == pack_optc.MAGIC and n_tens == n_layers * 5
        meta = json.loads(raw_bytes[meta_off:meta_off + meta_bytes].decode("utf-8"))
        assert meta.get("expert_permuted") is True
        ent_sz = struct.calcsize(ent_fmt)
        tensors_out: dict[str, bytes] = {}
        for i in range(n_tens):
            nb, _, _, _, _, _, _, _, off, nbytes, _ = struct.unpack(
                ent_fmt, raw_bytes[dir_off + i * ent_sz:dir_off + (i + 1) * ent_sz]
            )
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            tensors_out[name] = raw_bytes[off:off + nbytes]

        for li in range(n_layers):
            perm = perms_list[li]
            rw_out = np.frombuffer(tensors_out[f"layers.{li}.mlp.gate.weight"], dtype=np.float32).reshape(n_exp, h_dim)
            wg_out = np.frombuffer(tensors_out[f"layers.{li}.mlp.experts.w_gate.q4"], dtype=np.uint8).reshape(n_exp, inter, h_dim // 2)
            wu_out = np.frombuffer(tensors_out[f"layers.{li}.mlp.experts.w_up.q4"], dtype=np.uint8).reshape(n_exp, inter, h_dim // 2)
            wd_out = np.frombuffer(tensors_out[f"layers.{li}.mlp.experts.w_down.q4"], dtype=np.uint8).reshape(n_exp, h_dim, inter // 2)
            s2_out = np.frombuffer(tensors_out[f"layers.{li}.mlp.experts.w_gate.s2"], dtype=np.float32).reshape(n_exp)
            assert np.array_equal(rw_out, raw_routers[li][perm])
            assert np.array_equal(wg_out, raw_wg[li][perm])
            assert np.array_equal(wu_out, raw_wu[li][perm])
            assert np.array_equal(wd_out, raw_wd[li][perm])
            assert np.array_equal(s2_out, raw_s2[li][perm])

    print(
        f"[PASS] pack_jane.py --expert-order bijection self-test OK "
        f"(E={n_exp}, hot_k=64, {n_layers}L, FP64 MoE max_abs<1e-12, .jane container exact)",
        flush=True,
    )


def _rewrite_expert_order_args(argv: list[str]) -> tuple[list[str], Path | None]:
    """Translate `--expert-order <json>` into validated canonical `--expert-perm <tmp_json>`."""
    out_argv: list[str] = []
    expert_order_val: str | None = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--expert-order":
            if i + 1 >= len(argv):
                raise ValueError("--expert-order requires a path to a JSON file")
            expert_order_val = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--expert-order="):
            expert_order_val = tok.split("=", 1)[1]
            i += 1
            continue
        out_argv.append(tok)
        i += 1

    if expert_order_val is None:
        return out_argv, None

    if any(a == "--expert-perm" or a.startswith("--expert-perm=") for a in out_argv):
        raise ValueError("Cannot specify both --expert-order and --expert-perm")

    perms = load_expert_order(Path(expert_order_val))
    canonical = {str(li): p for li, p in sorted(perms.items())}
    tf = tempfile.NamedTemporaryFile(mode="w", suffix="_expert_order.json", delete=False, encoding="utf-8")
    try:
        json.dump(canonical, tf)
        tf.flush()
    finally:
        tf.close()
    tmp_path = Path(tf.name)
    out_argv.extend(["--expert-perm", str(tmp_path)])
    return out_argv, tmp_path


def _dispatch_to_pack_optc(argv: list[str]) -> None:
    new_argv, tmp_path = _rewrite_expert_order_args(argv)
    saved_argv = sys.argv
    try:
        sys.argv = [str(Path(__file__).with_name("pack_optc.py"))] + new_argv
        runpy.run_path(str(Path(__file__).with_name("pack_optc.py")), run_name="__main__")
    finally:
        sys.argv = saved_argv
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    if "--self-test-expert-order" in cli_args:
        run_expert_order_self_test()
    elif any(a in ("-h", "--help") for a in cli_args):
        print(
            "Phylotic `.jane` packer (`pack_jane.py`)\n"
            "Extra options over pack_optc.py:\n"
            "  --expert-order PATH          JSON per-layer expert bijection perm[li][new_e]=old_e (list or dict)\n"
            "  --self-test-expert-order     Run synthetic MoE router+expert bijection parity self-test\n",
            flush=True,
        )
        _dispatch_to_pack_optc(cli_args)
    else:
        _dispatch_to_pack_optc(cli_args)
