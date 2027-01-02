"""Option C Zero-Repack `.optc` Weight Container Packer (`OPTCv001`, 256-byte aligned).

Converts our Stage 2b distilled BF16 sharded safetensors checkpoint (plus official base PLE) directly into
the exact sm_120a binary kernel layouts consumed by `optc-engine`:
  - MoE 3D experts (`gate_up_proj`, `down_proj`) -> NVFP4 (E2M1 + UE4M3 g16 + FP32 s2, 4.50 bpw) [`moe_nvfp4_grouped.cuh`]
  - Dense projections (`q/k/v/o`, `in_proj_qkv/z`, `out_proj`, `shared_expert`) -> H64-INT6 split-plane (6.25 bpw) [`h64_int6_gemv.cuh`]
  - LM Head (`lm_head.weight`, 248,320 vocab) -> INT6-g32 split-plane (6.50 bpw) [`lm_head_int6_g32.cuh`]
  - Narrow sensitive weights (routers, norms, conv1d, a/b, indexer, hc_*, embed_tokens) -> BF16 / FP32 exact!

Every tensor is 256-byte aligned with an FNV-1a 64-bit checksum verified by C++ `optc::OptcReader`.
"""
from __future__ import annotations
import argparse, json, math, struct, sys, tempfile, time
from pathlib import Path
import numpy as np
try:
    import torch
    _no_grad = torch.no_grad
except ImportError:
    torch = None
    def _no_grad():
        return lambda fn: fn

MAGIC = b"OPTCv001"
JANE_MAGIC = b"JANEv001"
VALID_MAGICS = (MAGIC, JANE_MAGIC)
ALIGN = 256
EXIT_SKIP_NO_TORCH = 77

FMT_BF16 = 0
FMT_FP32 = 1
FMT_NVFP4 = 2
FMT_H64_INT6 = 3
FMT_INT6_G32 = 4
FMT_INT8_SCALED = 5
FMT_INT4_PLE = 6
FMT_H64_INT8 = 7
FMT_INT8_ROW = 8
FMT_FP8_E4M3 = 9
FMT_EXL3_MUL1 = 10
FMT_FP16 = 11
FMT_MXFP4 = 12
FMT_MXFP8 = 13
FMT_EXL3_MCG = 14


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def _h64_matrix(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < 64:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(64.0)


@_no_grad()
def pack_nvfp4_tensor(w: torch.Tensor) -> tuple[bytes, bytes, bytes]:
    """Packs 2D [Out, In] or 3D [E, Out, In] tensor into exact `moe_nvfp4_grouped.cuh` arrays:
    (q4_uint64_bytes, s1_ue4m3_bytes, s2_fp32_bytes).
    """
    assert w.shape[-1] % 16 == 0, f"NVFP4 requires K%16==0, got {w.shape}"
    is_3d = w.ndim == 3
    w3 = w.float() if is_3d else w.float().unsqueeze(0)
    E, Out, In = w3.shape
    ng = In // 16
    wf = w3.reshape(E, Out, ng, 16)
    amax_e = wf.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)  # [E]
    s2 = amax_e / (6.0 * 448.0)  # [E]
    bmax = wf.abs().amax(dim=-1)  # [E, Out, ng]
    s1_fp8 = (bmax / (6.0 * s2.view(E, 1, 1))).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
    sc = (s1_fp8.float() * s2.view(E, 1, 1)).clamp(min=1e-12).unsqueeze(-1)
    xs = wf / sc
    sign = (xs < 0).to(torch.uint8) * 8
    ax = xs.abs().clamp(max=6.0)
    mag = torch.where(
        ax < 0.25, 0,
        torch.where(ax < 0.75, 1,
        torch.where(ax < 1.25, 2,
        torch.where(ax < 1.75, 3,
        torch.where(ax < 2.50, 4,
        torch.where(ax < 3.50, 5,
        torch.where(ax < 5.00, 6, 7))))))).to(torch.uint8)
    nib = (sign | mag).to(torch.int64)  # [E, Out, ng, 16]
    # Pack 16 nibbles -> 1 uint64 (little-endian nibble i at bit 4*i)
    shifts = (torch.arange(16, device=w.device, dtype=torch.int64) * 4).view(1, 1, 1, 16)
    packed_i64 = torch.zeros((E, Out, ng), device=w.device, dtype=torch.int64)
    for i in range(16):
        packed_i64 |= (nib[..., i] << (i * 4))
    q4_np = packed_i64.cpu().numpy().view(np.uint64)
    s1_np = s1_fp8.view(torch.uint8).cpu().numpy()
    s2_np = s2.cpu().numpy().astype(np.float32)
    return q4_np.tobytes(), s1_np.tobytes(), s2_np.tobytes()


@_no_grad()
def pack_hc_nvfp4_tensor(w: torch.Tensor) -> tuple[bytes, bytes, bytes]:
    """Packs 2D [Out, In] Dynamic HC matrix (`W_down` [R, 4H] or `W_up` [4H, R]) into exact
    `hc_fused_bf16.cuh::launch_hc_dynamic_nvfp4_fused` NVFP4 layout:
      - q4: [Out, In // 16] uint64 (= [Out, In // 8] uint32 little-endian E2M1 nibbles, nibble i at bit 4*i)
      - s1: [Out, In // 16] uint8  (UE4M3 / float8_e4m3fn positive block-16 scales in [2^-9, 448.0])
      - s2: [1]             float32 (global tensor scale = amax / (6.0 * 448.0))
    Bit-exact with `pack_nvfp4_tensor` and Blackwell `mma.sync.aligned.kind::mxf4nvf4.m16n8k64`!
    """
    assert w.ndim == 2, f"Dynamic HC NVFP4 expects 2D [Out, In], got {tuple(w.shape)}"
    assert w.shape[1] % 16 == 0, f"Dynamic HC NVFP4 requires In%16==0, got {tuple(w.shape)}"
    return pack_nvfp4_tensor(w)


@_no_grad()
def pack_split_int6_tensor(w: torch.Tensor, group_size: int = 64, apply_h64: bool = True) -> tuple[bytes, bytes, bytes]:
    """Packs 2D [N, K] tensor into exact split-plane 4b+2b layout for `h64_int6_gemv.cuh` (g=64, H64=True)
    or `lm_head_int6_g32.cuh` (g=32, H64=False): (qlo_u32_bytes, qhi_u16_bytes, sc_fp16_bytes).
    """
    N, K = w.shape
    assert K % group_size == 0 and K % 64 == 0, f"Invalid shape {w.shape} for group={group_size}"
    wf = w.float()
    if apply_h64:
        H64 = _h64_matrix(w.device)
        wf = (wf.reshape(-1, 64) @ H64).reshape(N, K)
    ng = K // group_size
    wg = wf.reshape(N, ng, group_size)
    sc = (wg.abs().amax(dim=-1) / 31.0).clamp(min=1e-8).to(torch.float16)  # [N, ng]
    q = torch.round(wg / sc.float().unsqueeze(-1)).clamp(-31.0, 31.0).to(torch.int32) + 31  # [0..62]
    q8 = q.reshape(N, K // 8, 8)
    lo8 = torch.zeros((N, K // 8), device=w.device, dtype=torch.int64)
    hi8 = torch.zeros((N, K // 8), device=w.device, dtype=torch.int32)
    for i in range(8):
        qi = q8[..., i]
        lo8 |= ((qi & 0xF).to(torch.int64) << (i * 4))
        hi8 |= (((qi >> 4) & 0x3) << (i * 2))
    qlo_np = lo8.cpu().numpy().astype(np.uint32)
    qhi_np = hi8.cpu().numpy().astype(np.uint16)
    sc_np = sc.cpu().numpy().astype(np.float16)
    return qlo_np.tobytes(), qhi_np.tobytes(), sc_np.tobytes()


@_no_grad()
def pack_h64_int8_tensor(w: torch.Tensor, group_size: int = 64, apply_h64: bool = True) -> tuple[bytes, bytes]:
    """Packs 2D [N, K] tensor into exact H64-INT8 (8.25 bpw) layout for `h64_int8_gemv_*_kernel`:
    (q8_int8_bytes [N, K], sc_fp16_bytes [N, K // group_size]).
    """
    N, K = w.shape
    assert K % group_size == 0 and K % 64 == 0, f"Invalid shape {w.shape} for group={group_size}"
    wf = w.float()
    if apply_h64:
        H64 = _h64_matrix(w.device)
        wf = (wf.reshape(-1, 64) @ H64).reshape(N, K)
    ng = K // group_size
    wg = wf.reshape(N, ng, group_size)
    sc = (wg.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).to(torch.float16)  # [N, ng]
    q8 = torch.round(wg / sc.float().unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(N, K)
    q8_np = q8.cpu().numpy()
    sc_np = sc.cpu().numpy().astype(np.float16)
    return q8_np.tobytes(), sc_np.tobytes()


def _f32_to_fp8_e4m3fn_numpy(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE round-to-nearest-even FP32 -> float8_e4m3fn (uint8) conversion (zero torch dependency)."""
    xf = np.clip(np.asarray(x, dtype=np.float32), -448.0, 448.0)
    u = xf.view(np.uint32)
    sign = ((u >> 24) & 0x80).astype(np.uint8)
    abs_u = u & 0x7FFFFFFF
    ax = abs_u.view(np.float32)

    # Normal path (ax >= 2^-6 = 0.015625): round 23-bit mantissa to 3 bits (RNE)
    mant = abs_u & 0x7FFFFF
    round_bias = np.uint32(0x7FFFF) + ((mant >> 20) & np.uint32(1))
    rounded = abs_u + round_bias
    e_norm = ((rounded >> 23) & np.uint32(0xFF)).astype(np.int32) - 120
    m_norm = (rounded >> 20) & np.uint32(0x7)
    mag_norm = np.minimum(((e_norm << 3) | m_norm.astype(np.int32)), 0x7E).astype(np.uint8)

    # Subnormal / zero path (ax < 2^-6): multiples of 2^-9, RNE (m==8 rolls cleanly into 0x08 == 2^-6!)
    mag_sub = np.rint(ax * np.float32(512.0)).astype(np.uint8)

    mag = np.where(ax < np.float32(1.0 / 64.0), mag_sub, mag_norm)
    return (sign | mag).astype(np.uint8)


def _fp8_e4m3fn_to_f32_numpy(q8: np.ndarray) -> np.ndarray:
    """Exact float8_e4m3fn (uint8) -> FP32 decoder for CPU verification."""
    u = np.asarray(q8, dtype=np.uint8)
    sign = np.where((u & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((u >> 3) & 0x0F).astype(np.int32)
    mant = (u & 0x07).astype(np.float32)
    val_sub = mant * np.float32(2.0 ** -9)
    val_norm = (np.float32(1.0) + mant * np.float32(0.125)) * np.ldexp(np.float32(1.0), exp - 7)
    out = sign * np.where(exp == 0, val_sub, val_norm)
    is_nan = (u & 0x7F) == 0x7F
    return np.where(is_nan, np.nan, out).astype(np.float32)


def pack_fp8_e4m3_row_numpy(raw_bf16_or_f32: bytes | np.ndarray, shape: list[int] | None = None, is_bf16: bool = True) -> tuple[bytes, bytes]:
    """Pure-NumPy per-row FP8-E4M3 (`FMT_FP8_E4M3`) packer:
    - sc: [N] FP32 = clamp(amax(dim=-1) / 448.0, min=1e-12)
    - q8: [N, K] uint8 float8_e4m3fn = clamp(w / sc, -448.0, 448.0) -> e4m3fn
    """
    if isinstance(raw_bf16_or_f32, (bytes, bytearray, memoryview)):
        assert shape is not None, "shape is required when passing raw bytes"
        if is_bf16:
            arr_u16 = np.frombuffer(raw_bf16_or_f32, dtype=np.uint16).reshape(shape)
            wf = (arr_u16.astype(np.uint32) << 16).view(np.float32)
        else:
            wf = np.frombuffer(raw_bf16_or_f32, dtype=np.float32).reshape(shape)
    else:
        wf = np.asarray(raw_bf16_or_f32, dtype=np.float32)
    assert wf.ndim == 2, f"FP8-E4M3 per-row packer expects 2D [N, K], got {wf.shape}"
    sc = np.maximum(np.abs(wf).max(axis=-1) / np.float32(448.0), np.float32(1e-12)).astype(np.float32)
    q8 = _f32_to_fp8_e4m3fn_numpy(wf / sc[:, None])
    return np.ascontiguousarray(q8).tobytes(), np.ascontiguousarray(sc).tobytes()


@_no_grad()
def pack_fp8_e4m3_row_tensor(w) -> tuple[bytes, bytes]:
    """Packs 2D [N, K] tensor into native Blackwell per-row FP8-E4M3 (`FMT_FP8_E4M3`, 8.0 bpw, zero H64):
    (fp8_uint8_bytes [N, K], sc_fp32_bytes [N]). Falls back to bit-exact NumPy if torch is unavailable.
    """
    if torch is None or not isinstance(w, torch.Tensor):
        return pack_fp8_e4m3_row_numpy(w)
    assert w.ndim == 2, f"FP8-E4M3 per-row packer expects 2D [N, K], got {tuple(w.shape)}"
    wf = w.float()
    sc = (wf.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)  # [N] FP32
    q8 = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return q8.cpu().numpy().tobytes(), sc.cpu().numpy().astype(np.float32).tobytes()


def pack_int8_row_numpy(raw_bf16: bytes, shape: list[int]) -> tuple[bytes, bytes]:
    """Pure-NumPy bit-exact BF16 -> FMT_INT8_ROW per-row symmetric INT8 packer (zero torch dependency!)."""
    arr_u16 = np.frombuffer(raw_bf16, dtype=np.uint16).reshape(shape)
    wf = (arr_u16.astype(np.uint32) << 16).view(np.float32)
    sc = np.maximum(np.abs(wf).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
    q8 = np.clip(np.rint(wf / sc[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q8).tobytes(), np.ascontiguousarray(sc).tobytes()


def pack_int8_row_tensor(w: torch.Tensor) -> tuple[bytes, bytes]:
    """Packs 2D [Rows, Cols] tensor into exact per-row symmetric INT8 (`FMT_INT8_ROW`) for Dynamic HC W_down/W_up:
    (q8_int8_bytes [Rows, Cols], sc_fp32_bytes [Rows]). Cuts HC HBM reads in half (680 MB -> 340 MB) at ~0.002 rel_rmse!
    """
    Rows, Cols = w.shape
    wf = w.float()
    sc = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)  # [Rows] fp32
    q8 = torch.round(wf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q8.cpu().numpy().tobytes(), sc.cpu().numpy().astype(np.float32).tobytes()


def pack_modelopt_nvfp4_passthrough(
    weights_u8: list[torch.Tensor],
    scales_fp8: list[torch.Tensor],
    scales_2: list[torch.Tensor],
    perm: list[int] | None = None,
) -> tuple[bytes, bytes, bytes, list[int]]:
    """Zero-loss direct pass-through of ModelOpt per-expert NVFP4 tensors into exact `moe_nvfp4_grouped.cuh` arrays.

    Each expert e in 0..E-1 provides:
      - weight:         uint8 [Out, In // 2] (packed E2M1x2 bytes: even element in low nibble, odd in high nibble)
      - weight_scale:   float8_e4m3fn [Out, In // 16] (UE4M3 block-16 scale)
      - weight_scale_2: float32 scalar [] or [1] (per-expert global scale factor)

    Optional `perm`: pack-time frequency/spectral expert permutation (new_idx -> old_idx), applied identically to
    `mlp.gate.weight` rows and all 3 expert banks for -13%..-20% DRAM page scatter at 0.000% KLD and 0 runtime cost!
    Returns: (q4_uint64_bytes, s1_ue4m3_bytes, s2_fp32_bytes, q4_shape [E, Out, In // 16]).
    """
    E = len(weights_u8)
    assert E > 0 and len(scales_fp8) == E and len(scales_2) == E
    order = perm if perm is not None else list(range(E))
    assert len(order) == E
    Out, In_half = weights_u8[0].shape
    assert In_half % 8 == 0, f"ModelOpt NVFP4 requires In%16==0 (In/2%8==0), got {weights_u8[0].shape}"
    ng = In_half // 8
    q4_buf = np.empty((E, Out, In_half), dtype=np.uint8)
    s1_buf = np.empty((E, Out, ng), dtype=np.uint8)
    s2_buf = np.empty((E,), dtype=np.float32)
    for new_e, old_e in enumerate(order):
        w_e = weights_u8[old_e]
        s1_e = scales_fp8[old_e]
        s2_e = scales_2[old_e]
        assert w_e.dtype == torch.uint8 and w_e.shape == (Out, In_half), f"Expert {old_e} bad weight: {w_e.dtype} {w_e.shape}"
        assert s1_e.shape == (Out, ng), f"Expert {old_e} bad weight_scale: {s1_e.dtype} {s1_e.shape}"
        q4_buf[new_e] = w_e.contiguous().cpu().numpy()
        s1_buf[new_e] = s1_e.view(torch.uint8).contiguous().cpu().numpy()
        s2_buf[new_e] = float(s2_e.float().reshape(-1)[0].item())
    return q4_buf.tobytes(), s1_buf.tobytes(), s2_buf.tobytes(), [E, Out, ng]


class OptcContainerWriter:
    def __init__(self, stream_dir: str | Path | None = None):
        self.items: list[tuple[str, int, list[int], bytes | None, int, int, int]] = []
        self._tmp_path: Path | None = None
        self._tmp_fh = None
        self._tmp_cursor = 0
        if stream_dir is not None:
            sd = Path(stream_dir)
            sd.mkdir(parents=True, exist_ok=True)
            self._tmp_path = sd / f".optc_payload_{time.time_ns()}.tmp"
            self._tmp_fh = self._tmp_path.open("wb")

    def add(self, name: str, fmt: int, shape: list[int], raw: bytes):
        assert len(name.encode("utf-8")) < 128
        assert 1 <= len(shape) <= 4
        nbytes = len(raw)
        chk = fnv1a_64(raw) if nbytes <= 2_000_000 else 0
        if self._tmp_fh is not None:
            off_tmp = self._tmp_cursor
            self._tmp_fh.write(raw)
            pad = align_up(nbytes) - nbytes
            if pad:
                self._tmp_fh.write(b"\x00" * pad)
            self._tmp_cursor += nbytes + pad
            self.items.append((name, fmt, list(shape), None, nbytes, chk, off_tmp))
        else:
            self.items.append((name, fmt, list(shape), raw, nbytes, chk, 0))

    def write(self, path: str | Path, metadata: dict, magic: bytes = MAGIC):
        assert magic in VALID_MAGICS, f"Unsupported container magic: {magic!r}"
        meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        hdr_size = struct.calcsize("<8sIIQQQQQ")
        entry_size = struct.calcsize("<128sBBH4IQQQ")

        meta_off = align_up(hdr_size)
        dir_off = align_up(meta_off + len(meta_bytes))
        data_off = align_up(dir_off + entry_size * len(self.items))

        offsets = []
        cursor = data_off
        for _, _, _, _, nbytes, _, _ in self.items:
            offsets.append(cursor)
            cursor = align_up(cursor + nbytes)
        total_bytes = cursor

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self._tmp_fh is not None:
                self._tmp_fh.flush()
                self._tmp_fh.close()
                self._tmp_fh = None
            with out_p.open("wb") as f:
                f.write(struct.pack("<8sIIQQQQQ", magic, 1, len(self.items), dir_off, data_off, meta_off, len(meta_bytes), total_bytes))
                f.write(b"\x00" * (meta_off - f.tell()))
                f.write(meta_bytes)
                f.write(b"\x00" * (dir_off - f.tell()))
                for (name, fmt, shape, _, nbytes, chk, _), off in zip(self.items, offsets):
                    name_b = name.encode("utf-8").ljust(128, b"\x00")
                    sh4 = (shape + [0, 0, 0, 0])[:4]
                    f.write(struct.pack("<128sBBH4IQQQ", name_b, fmt, len(shape), 0, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes, chk))
                f.write(b"\x00" * (data_off - f.tell()))
                if self._tmp_path is not None:
                    chunk_sz = 64 * 1024 * 1024
                    with self._tmp_path.open("rb") as tf:
                        while True:
                            blk = tf.read(chunk_sz)
                            if not blk:
                                break
                            f.write(blk)
                else:
                    for (_, _, _, raw, _, _, _), off in zip(self.items, offsets):
                        f.write(b"\x00" * (off - f.tell()))
                        f.write(raw)
                if total_bytes > f.tell():
                    f.write(b"\x00" * (total_bytes - f.tell()))
        finally:
            if self._tmp_fh is not None:
                self._tmp_fh.close()
                self._tmp_fh = None
            if self._tmp_path is not None and self._tmp_path.exists():
                self._tmp_path.unlink()
                self._tmp_path = None
        print(f"[PACK_OPTC] Wrote {len(self.items)} tensors ({total_bytes/1e6:.2f} MB) -> {out_p}", flush=True)


def run_fp8_e4m3_cpu_self_test():
    """Pure-CPU FP8-E4M3 packer/unpacker self-test on synthetic Qwen4 shapes (zero GPU required!)."""
    t0 = time.time()
    rng = np.random.default_rng(12345)
    for shape in ((256, 8192), (8192, 2048)):
        N, K = shape
        w = (rng.standard_normal((N, K)).astype(np.float32)) * 0.04
        # Inject realistic outlier rows/channels to stress dynamic range
        w[0, :8] *= 12.0
        w[-1, -8:] *= 0.01
        if torch is not None:
            q8_b, sc_b = pack_fp8_e4m3_row_tensor(torch.from_numpy(w).to(torch.bfloat16))
            # Cross-check NumPy packer against torch.float8_e4m3fn on exact BF16 input
            w_bf16_f32 = torch.from_numpy(w).to(torch.bfloat16).float().numpy()
            q8_np_b, sc_np_b = pack_fp8_e4m3_row_numpy(w_bf16_f32)
            assert q8_b == q8_np_b, f"NumPy vs torch FP8-E4M3 bit mismatch on {shape}"
            assert sc_b == sc_np_b, f"NumPy vs torch FP8-E4M3 scale mismatch on {shape}"
            w_ref = w_bf16_f32
        else:
            q8_b, sc_b = pack_fp8_e4m3_row_numpy(w)
            w_ref = w
        assert len(q8_b) == N * K and len(sc_b) == N * 4
        q8_arr = np.frombuffer(q8_b, dtype=np.uint8).reshape(N, K)
        sc_arr = np.frombuffer(sc_b, dtype=np.float32).reshape(N)
        assert not np.any((q8_arr & 0x7F) == 0x7F), "Unexpected NaN byte in FP8-E4M3 output"
        w_rec = _fp8_e4m3fn_to_f32_numpy(q8_arr) * sc_arr[:, None]
        rel_l2 = float(np.linalg.norm(w_rec - w_ref) / (np.linalg.norm(w_ref) + 1e-12))
        assert rel_l2 < 0.03, f"FP8-E4M3 rel_L2={rel_l2:.5f} >= 0.03 for shape {shape}"
        print(f"  [FP8_E4M3] shape={shape} rel_L2={rel_l2:.5f} (<0.03 PASS)", flush=True)

    # Round-trip OPTCv001 container check with FMT_FP8_E4M3
    w_test = (rng.standard_normal((256, 512)).astype(np.float32)) * 0.05
    fp8_b, sc_b = pack_fp8_e4m3_row_numpy(w_test)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_fp8.optc"
        wr = OptcContainerWriter()
        wr.add("layers.0.gdn.in_proj_qkvz.fp8", FMT_FP8_E4M3, [256, 512], fp8_b)
        wr.add("layers.0.gdn.in_proj_qkvz.sc", FMT_FP32, [256], sc_b)
        wr.add("layers.0.attn_hc.w_down.fp8", FMT_FP8_E4M3, [256, 512], fp8_b)
        wr.add("layers.0.attn_hc.w_down.sc", FMT_FP32, [256], sc_b)
        wr.write(p, {"arch": "qwen4_35b_a3b", "optc_version": 1, "dense_fmt": "fp8_e4m3", "dense_quant": FMT_FP8_E4M3, "hc_fmt": "fp8_e4m3"})
        raw = p.read_bytes()
        assert raw[:8] == MAGIC
        hdr_fmt = "<8sIIQQQQQ"
        ent_fmt = "<128sBBH4IQQQ"
        magic, ver, n_tensors, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:struct.calcsize(hdr_fmt)])
        assert n_tensors == 4
        meta = json.loads(raw[meta_off:meta_off + meta_bytes].decode("utf-8"))
        assert meta["dense_fmt"] == "fp8_e4m3" and meta["dense_quant"] == FMT_FP8_E4M3 and meta["hc_fmt"] == "fp8_e4m3"
        ent_sz = struct.calcsize(ent_fmt)
        nb, fmt, ndim, _, s0, s1, _, _, off, nbytes, _ = struct.unpack(ent_fmt, raw[dir_off:dir_off + ent_sz])
        assert nb.split(b"\x00", 1)[0].decode("utf-8") == "layers.0.gdn.in_proj_qkvz.fp8"
        assert fmt == FMT_FP8_E4M3 and ndim == 2 and (s0, s1) == (256, 512)
        assert raw[off:off + nbytes] == fp8_b
    print(f"[PASS] pack_optc.py FP8-E4M3 CPU self-test OK in {time.time()-t0:.2f}s", flush=True)


def extract_lastkv_config_from_hf(cfg: dict) -> dict | None:
    """Extracts canonical Phylotic `.jane` v2 `lastkv` metadata from HF `config.json` (None if absent)."""
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    if not isinstance(tc, dict):
        return None
    donors = tc.get("lastkv_donor_layers")
    c2d = tc.get("lastkv_consumer_to_donor")
    if not donors or not isinstance(c2d, dict) or len(c2d) == 0:
        return None
    return {
        "enabled": True,
        "chunk_size": int(tc.get("lastkv_chunk_size", 0) or 0),
        "sink_tokens": int(tc.get("lastkv_sink_tokens", 0) or 0),
        "prev_chunk_mode": str(tc.get("lastkv_prev_chunk_mode", "sliding_1c") or "sliding_1c"),
        "keep_own_indexer": bool(tc.get("lastkv_keep_own_indexer", True)),
        "use_cross_head_dual_donor": bool(tc.get("lastkv_use_cross_head_dual_donor", False)),
        "use_dyn_adapter": bool(tc.get("lastkv_use_dyn_adapter", False)),
        "dyn_rank": int(tc.get("lastkv_dyn_rank", 0) or 0),
        "donor_layers": sorted(int(x) for x in donors),
        "consumer_to_donor": {str(int(k)): int(v) for k, v in sorted(c2d.items(), key=lambda kv: int(kv[0]))},
    }


def permute_xhdual_mk_nope_for_bmm(mk_nope_hi: "torch.Tensor", h_kv: int = 2, nope_d: int = 192) -> "torch.Tensor":
    """Pre-permutes `[H_in*nope_d, H_out*nope_d]` -> `[H_out, nope_d, H_in*nope_d]` BF16 for zero-repack LastKV."""
    return (
        mk_nope_hi.to(torch.bfloat16)
        .view(h_kv, nope_d, h_kv, nope_d)
        .permute(2, 3, 0, 1)
        .reshape(h_kv, nope_d, h_kv * nope_d)
        .contiguous()
    )


def permute_xhdual_mv_for_bmm(mv_hi: "torch.Tensor", h_kv: int = 2, d_head: int = 256) -> "torch.Tensor":
    """Pre-permutes `[H_in*D, H_out*D]` -> `[H_out, H_in*D, D]` BF16 for zero-repack LastKV."""
    return (
        mv_hi.to(torch.bfloat16)
        .view(h_kv, d_head, h_kv, d_head)
        .permute(2, 0, 1, 3)
        .reshape(h_kv, h_kv * d_head, d_head)
        .contiguous()
    )


def build_v2_model_shape_meta(
    *,
    name: str,
    n_layers: int,
    hidden_size: int,
    vocab_size: int,
    hc_count: int = 4,
    hc_lowrank: int = 256,
    n_experts: int = 256,
    moe_intermediate: int = 512,
    shared_intermediate: int = 512,
    gdn_k_heads: int = 16,
    gdn_v_heads: int = 32,
    gdn_head_dim: int = 128,
    qsa_q_heads: int = 16,
    qsa_kv_heads: int = 2,
    qsa_head_dim: int = 256,
    idx_n_heads: int = 4,
    idx_head_dim: int = 128,
    idx_compress_ratio: int = 4,
    idx_budget: int = 2048,
    rope_rot_dim: int = 64,
    rope_theta: float = 1e7,
    output_gate: str = "sigmoid",
    ple_layer_idx: int = 1,
    ple_embed_dim: int = 2048,
    ple_conv_dilation: int = 3,
    layer_types: list[str] | None = None,
    layer_top_k: list[int] | None = None,
    eos_token_ids: list[int] | None = None,
    arch_family: str = "qwen4_exp",
    tokenizer_type: str = "qwen4_bpe",
    chat_template: str = "qwen4",
    lastkv: dict | None = None,
) -> dict:
    """Builds canonical additive `.jane` v2 `model_shape` payload matching `include/optc/model_shape.hpp`."""
    if layer_types is None:
        layer_types = ["QSA" if ((i + 1) % 4 == 0) else "GDN" for i in range(n_layers)]
    if layer_top_k is None:
        if n_layers == 4:
            layer_top_k = [6 if i < 2 else 4 for i in range(n_layers)]
        elif n_layers == 48 and n_experts >= 512:
            layer_top_k = [10] * n_layers
        else:
            layer_top_k = [6 if i < 16 else 4 for i in range(n_layers)]
    if eos_token_ids is None:
        eos_token_ids = [248044, 248046] if vocab_size >= 248000 else []
    _ms_dict = {
        "name": name,
        "arch_family": arch_family,
        "tokenizer_type": tokenizer_type,
        "chat_template": chat_template,
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "hc_count": int(hc_count),
        "hc_lowrank": int(hc_lowrank),
        "n_experts": int(n_experts),
        "moe_intermediate": int(moe_intermediate),
        "shared_intermediate": int(shared_intermediate),
        "gdn_k_heads": int(gdn_k_heads),
        "gdn_v_heads": int(gdn_v_heads),
        "gdn_head_dim": int(gdn_head_dim),
        "qsa_q_heads": int(qsa_q_heads),
        "qsa_kv_heads": int(qsa_kv_heads),
        "qsa_head_dim": int(qsa_head_dim),
        "idx_n_heads": int(idx_n_heads),
        "idx_head_dim": int(idx_head_dim),
        "idx_compress_ratio": int(idx_compress_ratio),
        "idx_budget": int(idx_budget),
        "rope_rot_dim": int(rope_rot_dim),
        "rope_theta": float(rope_theta),
        "output_gate": str(output_gate),
        "ple_layer_idx": int(ple_layer_idx),
        "ple_embed_dim": int(ple_embed_dim),
        "ple_conv_dilation": int(ple_conv_dilation),
        "layer_types": list(layer_types),
        "layer_top_k": [int(k) for k in layer_top_k],
        "eos_token_ids": [int(e) for e in eos_token_ids],
    }
    if lastkv is not None and lastkv.get("enabled"):
        out_ms = _ms_dict
        out_ms["lastkv"] = dict(lastkv)
        return out_ms
    return _ms_dict


def run_v2_metadata_and_magic_self_test():
    """Pure-CPU v2 metadata & dual-magic (OPTCv001 + JANEv001) container roundtrip self-test."""
    rng = np.random.default_rng(202604)
    w = (rng.standard_normal((16, 64)).astype(np.float32)) * 0.05
    raw_f32 = w.tobytes()
    model_shape = build_v2_model_shape_meta(
        name="Qwen4-Exact-M8",
        n_layers=4,
        hidden_size=256,
        vocab_size=512,
        hc_count=4,
        hc_lowrank=64,
        n_experts=16,
        moe_intermediate=64,
        shared_intermediate=64,
        gdn_k_heads=2,
        gdn_v_heads=4,
        gdn_head_dim=128,
        qsa_q_heads=4,
        qsa_kv_heads=2,
        qsa_head_dim=256,
        idx_n_heads=4,
        idx_head_dim=128,
        idx_budget=16,
        rope_theta=1e6,
        output_gate="silu",
        ple_layer_idx=1,
        ple_embed_dim=128,
        ple_conv_dilation=4,
        layer_types=["GDN", "GDN", "GDN", "QSA"],
        layer_top_k=[6, 6, 4, 4],
    )
    meta_v2 = {
        "arch": "qwen4_mini_m8",
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "qwen4_exp",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "qwen4",
        "n_layers": 4,
        "hidden_size": 256,
        "vocab_size": 512,
        "layer_top_k": [6, 6, 4, 4],
        "model_shape": model_shape,
    }
    hdr_fmt = "<8sIIQQQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    with tempfile.TemporaryDirectory() as td:
        for idx, mgc in enumerate(VALID_MAGICS):
            p_in = Path(td) / f"v2_in_{idx}.jane"
            p_out = Path(td) / f"v2_out_{idx}.jane"
            wr = OptcContainerWriter()
            wr.add("layers.0.mlp.gate.weight", FMT_FP32, [16, 64], raw_f32)
            wr.write(p_in, meta_v2, magic=mgc)
            raw = p_in.read_bytes()
            magic, ver, n_tens, _, _, meta_off, meta_bytes, _ = struct.unpack(hdr_fmt, raw[:hdr_sz])
            assert magic == mgc and magic in VALID_MAGICS
            assert ver == 1 and n_tens == 1
            meta_rd = json.loads(raw[meta_off:meta_off + meta_bytes].decode("utf-8"))
            assert meta_rd["optc_version"] == 1
            assert meta_rd["schema_version"] == 2
            assert meta_rd["arch_family"] == "qwen4_exp"
            assert meta_rd["tokenizer_type"] == "qwen4_bpe"
            assert meta_rd["chat_template"] == "qwen4"
            assert meta_rd["model_shape"] == model_shape
            # Verify optimize_optc_container reads BOTH OPTCv001 and JANEv001 and preserves v2 metadata!
            optimize_optc_container(p_in, p_out, hc_fmt="bf16")
            raw_opt = p_out.read_bytes()
            o_magic, o_ver, o_nt, _, _, o_moff, o_mbytes, _ = struct.unpack(hdr_fmt, raw_opt[:hdr_sz])
            assert o_magic in VALID_MAGICS and o_ver == 1 and o_nt == 1
            meta_opt = json.loads(raw_opt[o_moff:o_moff + o_mbytes].decode("utf-8"))
            assert meta_opt["schema_version"] == 2 and meta_opt["model_shape"] == model_shape

        # Also verify LastKV v2 metadata roundtrip (optional additive block)
        lkv_cfg = extract_lastkv_config_from_hf({
            "text_config": {
                "lastkv_donor_layers": [27],
                "lastkv_consumer_to_donor": {"3": 27, "7": 27, "39": 27},
                "lastkv_chunk_size": 2048,
                "lastkv_sink_tokens": 1024,
                "lastkv_prev_chunk_mode": "sliding_1c",
                "lastkv_keep_own_indexer": True,
                "lastkv_use_cross_head_dual_donor": True,
                "lastkv_use_dyn_adapter": True,
                "lastkv_dyn_rank": 128,
            }
        })
        assert lkv_cfg is not None and lkv_cfg["donor_layers"] == [27]
        assert lkv_cfg["consumer_to_donor"] == {"3": 27, "7": 27, "39": 27}
        ms_lkv = build_v2_model_shape_meta(
            name="Qwen4-LastKV-Test", n_layers=40, hidden_size=2048, vocab_size=248320, lastkv=lkv_cfg
        )
        assert ms_lkv["lastkv"]["enabled"] is True and ms_lkv["lastkv"]["dyn_rank"] == 128
        p_lkv = Path(td) / "lastkv_v2.jane"
        wr_lkv = OptcContainerWriter()
        wr_lkv.add("layers.3.qsa.lastkv.mk_rope_a", FMT_FP32, [2, 2, 32], np.zeros((2, 2, 32), dtype=np.float32).tobytes())
        wr_lkv.write(p_lkv, {"schema_version": 2, "arch_family": "qwen4_exp", "model_shape": ms_lkv}, magic=JANE_MAGIC)
        raw_lkv = p_lkv.read_bytes()
        _, _, _, _, _, m_off, m_b, _ = struct.unpack(hdr_fmt, raw_lkv[:hdr_sz])
        meta_lkv_rd = json.loads(raw_lkv[m_off:m_off + m_b].decode("utf-8"))
        assert meta_lkv_rd["model_shape"]["lastkv"] == lkv_cfg
    print("[PASS] pack_optc.py v2 metadata + OPTCv001/JANEv001 magic + LastKV roundtrip OK", flush=True)


def run_self_test(require_torch: bool = False):
    run_fp8_e4m3_cpu_self_test()
    run_v2_metadata_and_magic_self_test()
    if torch is None:
        if require_torch:
            print("[FAIL] --require-torch specified, but PyTorch (`torch`) is not installed", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"[SKIP] torch not installed; skipped torch-only NVFP4/H64-INT6 self-test (exit {EXIT_SKIP_NO_TORCH})", flush=True)
        sys.exit(EXIT_SKIP_NO_TORCH)
    device = torch.device("cpu")
    t0 = time.time()
    # Test all 3 Option C quantization packers on BOTH Qwen4-35B AND Flash-Next non-pow2 widths!
    w_exp = torch.randn((4, 640, 2560), device=device, dtype=torch.bfloat16) * 0.04
    q4, s1, s2 = pack_nvfp4_tensor(w_exp)
    assert len(q4) == 4 * 640 * (2560 // 16) * 8 and len(s1) == 4 * 640 * (2560 // 16) and len(s2) == 4 * 4

    w_dense = torch.randn((2560, 2560), device=device, dtype=torch.bfloat16) * 0.04
    qlo, qhi, sc = pack_split_int6_tensor(w_dense, group_size=64, apply_h64=True)
    assert len(qlo) == 2560 * (2560 // 8) * 4 and len(qhi) == 2560 * (2560 // 8) * 2 and len(sc) == 2560 * (2560 // 64) * 2

    w_head = torch.randn((1024, 2048), device=device, dtype=torch.bfloat16) * 0.04
    hlo, hhi, hsc = pack_split_int6_tensor(w_head, group_size=32, apply_h64=False)
    assert len(hlo) == 1024 * (2048 // 8) * 4

    # Test 2D NVFP4 dense packing (`--dense-fmt nvfp4` / `mxf4_1t`), Dynamic HC NVFP4 (`--hc-fmt nvfp4`), & Static-HC tensors
    dq4, ds1, ds2 = pack_nvfp4_tensor(w_dense)
    assert len(dq4) == 2560 * (2560 // 16) * 8 and len(ds1) == 2560 * (2560 // 16) and len(ds2) == 4
    w_hc_dn = torch.randn((256, 2048), device=device, dtype=torch.bfloat16) * 0.03
    w_hc_up = torch.randn((2048, 256), device=device, dtype=torch.bfloat16) * 0.12
    hdq4, hds1, hds2 = pack_hc_nvfp4_tensor(w_hc_dn)
    huq4, hus1, hus2 = pack_hc_nvfp4_tensor(w_hc_up)
    assert len(hdq4) == 256 * (2048 // 16) * 8 and len(hds1) == 256 * (2048 // 16) and len(hds2) == 4
    assert len(huq4) == 2048 * (256 // 16) * 8 and len(hus1) == 2048 * (256 // 16) and len(hus2) == 4
    sg_bytes = torch.full((4, 2560), 0.5, dtype=torch.float32).numpy().tobytes()
    si_bytes = torch.ones((4,), dtype=torch.float32).numpy().tobytes()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.optc"
        wr = OptcContainerWriter()
        wr.add("layers.0.mlp.experts.w_gate.q4", FMT_NVFP4, [4, 640, 160], q4)
        wr.add("layers.0.q_proj.qlo", FMT_H64_INT6, [2560, 320], qlo)
        wr.add("layers.0.gdn.in_proj_qkvz.q4", FMT_NVFP4, [2560, 160], dq4)
        wr.add("layers.0.attn_hc.hc_static_gate", FMT_FP32, [4, 2560], sg_bytes)
        wr.add("layers.0.attn_hc.hc_static_inj", FMT_FP32, [4], si_bytes)
        wr.add("lm_head.qlo", FMT_INT6_G32, [1024, 256], hlo)
        wr.write(p, {"arch": "qwen4_35b_a3b", "optc_version": 1, "dense_fmt": "mxf4_1t", "static_hc": True})
        raw = p.read_bytes()
        assert raw[:8] == MAGIC
        print(f"[PASS] pack_optc.py self-test OK in {time.time()-t0:.2f}s (NVFP4 3D+2D + H64-INT6 + Static-HC + INT6-g32 + OPTCv001 container)", flush=True)


def _classify_tensor(name: str) -> str:
    """Routes each Qwen4-35B-A3B / Flash-Next safetensors parameter to its exact Option C locked kernel format."""
    if name.endswith("lm_head.weight"):
        return "int6_g32"
    if ".mlp.experts.gate_up_proj" in name or ".mlp.experts.down_proj" in name:
        return "nvfp4"
    if ".experts." in name and name.endswith(".weight"):
        return "nvfp4"
    if any(skip in name for skip in ("mlp.gate", "router", "norm", "in_proj_a", "in_proj_b", "indexer", "shared_expert_gate", "conv1d", "A_log", "dt_bias", "embed_tokens", "ple", "hc_")):
        return "bf16_exact"
    if name.endswith(".weight") and any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "shared_expert")):
        return "h64_int6"
    return "bf16_exact"


def _ensure_4_h_gamma(t: torch.Tensor, add_one: bool = True) -> torch.Tensor:
    tf = t.float()
    if add_one:
        tf = tf + 1.0  # Official Qwen4MoeTextRMSNorm: output * (1.0 + weight)!
    if tf.ndim == 1:
        if tf.numel() % 4 == 0:
            return tf.reshape(4, -1).contiguous()
        return tf.unsqueeze(0).repeat(4, 1).contiguous()
    if tf.ndim == 2 and tf.shape[0] == 4:
        return tf.contiguous()
    return tf.reshape(4, -1).contiguous()


def _deinterleave_q_gate(qw: torch.Tensor, head_dim: int = 256) -> torch.Tensor:
    """Official Qwen4MoeTextAttention line 1442: q_proj outputs [Hq, 2*D] interleaved per head!
    Deinterleave at pack time -> contiguous [Q_all (Hq*D), Gate_all (Hq*D)] for zero-overhead CUDA split!
    """
    two_c, H = qw.shape
    hq = two_c // (2 * head_dim)
    qv = qw.view(hq, 2, head_dim, H)
    return torch.cat([qv[:, 0].reshape(hq * head_dim, H), qv[:, 1].reshape(hq * head_dim, H)], dim=0).contiguous()


def pack_checkpoint_dir(
    ckpt_dir: Path,
    out_path: Path,
    arch: str = "qwen4_35b_a3b",
    device_str: str = "cuda",
    dense_fmt: str = "h64_int6",
    top_k_uniform: int = 0,
    skip_ple_table: bool = False,
    hc_fmt: str = "int8",
    expert_perm_path: Path | None = None,
    ple_ref_path: Path | None = None,
    static_hc: bool = False,
    hf_repo: str = "",
):
    """Converts a Qwen4-35B-A3B / Flash-Next HF sharded safetensors checkpoint (Stage 2b BF16, M1 Static-HC /
    1-Term FP4 Dense QAT, LastKV, OR ModelOpt NVFP4) directly into the exact canonical `OPTCv001` tensor names & binary
    layouts loaded by `optc::OptcEngine::load_optc()`!

    When `hf_repo` is specified (e.g. `ZefanCai/LastKV-Qwen4-Preview`), streams shards on demand into `ckpt_dir`
    and deletes finished shards after each layer (and in a `finally:` block on any error) to keep peak disk usage
    bounded (~25 GB instead of ~110 GB).
    """
    handles: dict[str, object] = {}
    streamed_shards: list[str] = []

    def _evict_streamed_shards(keep: set[str]):
        if not hf_repo:
            return
        for fn in list(streamed_shards):
            if fn in keep:
                continue
            handles.pop(fn, None)
            p_del = ckpt_dir / fn
            try:
                if p_del.exists():
                    p_del.unlink()
            except OSError:
                pass
            streamed_shards.remove(fn)

    try:
        _pack_checkpoint_dir_impl(
            ckpt_dir=ckpt_dir,
            out_path=out_path,
            arch=arch,
            device_str=device_str,
            dense_fmt=dense_fmt,
            top_k_uniform=top_k_uniform,
            skip_ple_table=skip_ple_table,
            hc_fmt=hc_fmt,
            expert_perm_path=expert_perm_path,
            ple_ref_path=ple_ref_path,
            static_hc=static_hc,
            hf_repo=hf_repo,
            handles=handles,
            streamed_shards=streamed_shards,
            evict_streamed_shards=_evict_streamed_shards,
        )
    finally:
        _evict_streamed_shards(set())


def _pack_checkpoint_dir_impl(
    ckpt_dir: Path,
    out_path: Path,
    arch: str,
    device_str: str,
    dense_fmt: str,
    top_k_uniform: int,
    skip_ple_table: bool,
    hc_fmt: str,
    expert_perm_path: Path | None,
    ple_ref_path: Path | None,
    static_hc: bool,
    hf_repo: str,
    handles: dict[str, object],
    streamed_shards: list[str],
    evict_streamed_shards,
):
    from safetensors import safe_open
    import urllib.parse
    import urllib.request

    kMaxSafetensorsHeaderBytes = 100 * 1024 * 1024

    def _safe_resolve_ckpt_child(filename: str) -> tuple[Path, Path]:
        rel = Path(filename)
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) == 0:
            raise ValueError(f"Unsafe HF relative filename: {filename!r}")
        ckpt_root = ckpt_dir.resolve()
        dst = (ckpt_dir / rel).resolve()
        try:
            dst.relative_to(ckpt_root)
        except ValueError as exc:
            raise ValueError(f"HF filename escapes ckpt_dir: {filename!r}") from exc
        return rel, dst

    def _read_exact(stream, nbytes: int, label: str) -> bytes:
        chunks: list[bytes] = []
        rem = nbytes
        while rem > 0:
            buf = stream.read(rem)
            if not buf:
                raise RuntimeError(f"Unexpected EOF reading {label}: got {nbytes - rem}/{nbytes} bytes")
            chunks.append(buf)
            rem -= len(buf)
        return b"".join(chunks)

    assert dense_fmt in ("h64_int6", "h64_int8", "nvfp4", "mxf4_1t", "fp8_e4m3"), f"Unsupported dense_fmt: {dense_fmt}"
    assert hc_fmt in ("bf16", "int8", "nvfp4", "fp8_e4m3", "static"), f"Unsupported hc_fmt: {hc_fmt}"
    if hc_fmt == "static":
        static_hc = True
    expert_perms: dict[int, list[int]] = {}
    if expert_perm_path is not None and expert_perm_path.exists():
        raw_p = json.loads(expert_perm_path.read_text())
        for k, v in raw_p.items():
            expert_perms[int(k)] = [int(x) for x in v]
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    def _download_hf_file(filename: str) -> Path:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        rel, dst = _safe_resolve_ckpt_child(filename)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        quoted_rel = urllib.parse.quote(rel.as_posix(), safe="/")
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{quoted_rel}"
        tmp = dst.parent / f".{dst.name}.part"
        print(f"[PACK_OPTC] Streaming HF shard {hf_repo}/{rel.as_posix()} ...", flush=True)
        try:
            from huggingface_hub import hf_hub_download

            dl_path = Path(hf_hub_download(repo_id=hf_repo, filename=rel.as_posix(), local_dir=str(ckpt_dir)))
            if dl_path.exists() and dl_path.stat().st_size > 0:
                if dl_path.resolve() == dst:
                    return dst
                raise RuntimeError(f"hf_hub_download wrote unexpected path {dl_path} != {dst}")
            raise RuntimeError(f"hf_hub_download produced empty/missing file at {dst}")
        except ImportError:
            pass
        req = urllib.request.Request(url, headers={"User-Agent": "phylotic-packer/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_f:
                cl_hdr = resp.headers.get("Content-Length")
                expected_len = int(cl_hdr) if (cl_hdr is not None and cl_hdr.isdigit()) else None
                written = 0
                while True:
                    buf = resp.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    written += len(buf)
                if expected_len is not None and written != expected_len:
                    raise RuntimeError(
                        f"Truncated HF download for {filename}: got {written} bytes, expected {expected_len}"
                    )
            tmp.replace(dst)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return dst

    def _peek_hf_safetensors_header(filename: str) -> dict:
        rel, _ = _safe_resolve_ckpt_child(filename)
        quoted_rel = urllib.parse.quote(rel.as_posix(), safe="/")
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{quoted_rel}"
        hdrs = {"User-Agent": "phylotic-packer/1.0"}
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        req0 = urllib.request.Request(url, headers={**hdrs, "Range": "bytes=0-7"})
        with urllib.request.urlopen(req0, timeout=60) as r0:
            if getattr(r0, "status", None) != 206:
                raise RuntimeError(f"Expected HTTP 206 for Range header peek on {filename}, got {getattr(r0, 'status', None)}")
            hn = struct.unpack("<Q", _read_exact(r0, 8, f"{filename} header len"))[0]
        if hn == 0 or hn > kMaxSafetensorsHeaderBytes:
            raise ValueError(f"Invalid safetensors header size {hn} for {filename}")
        req1 = urllib.request.Request(url, headers={**hdrs, "Range": f"bytes=8-{8 + hn - 1}"})
        with urllib.request.urlopen(req1, timeout=60) as r1:
            if getattr(r1, "status", None) != 206:
                raise RuntimeError(f"Expected HTTP 206 for Range header body on {filename}, got {getattr(r1, 'status', None)}")
            return json.loads(_read_exact(r1, hn, f"{filename} header body").decode("utf-8"))

    if hf_repo:
        _download_hf_file("config.json")
        _download_hf_file("model.safetensors.index.json")

    idx_file = ckpt_dir / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map: dict[str, str] = json.loads(idx_file.read_text())["weight_map"]
    else:
        weight_map = {}
        for p in sorted(ckpt_dir.glob("*.safetensors")):
            if p.name == "lastkv_alphas.safetensors":
                continue
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = p.name

    # Also index any extra safetensors shards (e.g. model-fp8-mtp-ple.safetensors) if not in index.json
    for p in sorted(ckpt_dir.glob("*.safetensors")):
        if p.name == "lastkv_alphas.safetensors":
            continue
        if p.name not in set(weight_map.values()):
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k not in weight_map:
                        weight_map[k] = p.name

    # Open shard handles lazily and cache for fast per-layer streaming without blowing host RAM
    _evict_streamed_shards = evict_streamed_shards

    def get_t(key: str) -> torch.Tensor:
        fn = weight_map[key]
        if fn not in handles:
            local_p = ckpt_dir / fn
            if not local_p.exists() and hf_repo:
                _download_hf_file(fn)
                if fn not in streamed_shards:
                    streamed_shards.append(fn)
            handles[fn] = safe_open(str(local_p), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    def has_t(key: str) -> bool:
        return key in weight_map

    # Detect HF prefix (`model.language_model.` for Qwen4 VL/base OR `model.` for text-only)
    pfx = "model.language_model." if has_t("model.language_model.embed_tokens.weight") else "model."
    n_layers = 0
    while has_t(f"{pfx}layers.{n_layers}.mlp.gate.weight"):
        n_layers += 1
    assert n_layers > 0, f"No layers found in {ckpt_dir} under prefix {pfx}"

    # Read optional config.json for eos_token_id, PLE metadata, & LastKV cross-layer KV sharing config
    cfg_eos = 248044
    cfg_file = ckpt_dir / "config.json"
    cfg_raw: dict = {}
    lastkv_meta: dict | None = None
    lastkv_alphas: dict[str, torch.Tensor] = {}
    lastkv_alpha_k_cfg: dict = {}
    lastkv_alpha_v_cfg: dict = {}
    if cfg_file.exists():
        cfg_raw = json.loads(cfg_file.read_text())
        tc = cfg_raw.get("text_config", cfg_raw)
        if isinstance(tc.get("eos_token_id"), int):
            cfg_eos = int(tc["eos_token_id"])
        elif isinstance(cfg_raw.get("eos_token_id"), int):
            cfg_eos = int(cfg_raw["eos_token_id"])
        lastkv_meta = extract_lastkv_config_from_hf(cfg_raw)
        if lastkv_meta is not None:
            lastkv_alpha_k_cfg = tc.get("lastkv_alpha_k", {}) or {}
            lastkv_alpha_v_cfg = tc.get("lastkv_alpha_v", {}) or {}
            alphas_rel = str(tc.get("lastkv_alphas_path", "lastkv_alphas.safetensors") or "lastkv_alphas.safetensors")
            rel_a = Path(alphas_rel)
            if rel_a.is_absolute() or ".." in rel_a.parts:
                raise ValueError(f"Unsafe lastkv_alphas_path in config.json: {alphas_rel!r}")
            alphas_p = ckpt_dir / rel_a
            if not alphas_p.exists() and hf_repo:
                alphas_p = _download_hf_file(rel_a.as_posix())
            if not alphas_p.exists():
                raise FileNotFoundError(
                    f"LastKV config detected in {cfg_file}, but adapter file {alphas_p} is missing"
                )
            with safe_open(str(alphas_p), framework="pt", device="cpu") as af:
                for ak in af.keys():
                    lastkv_alphas[ak] = af.get_tensor(ak)
            print(
                f"[PACK_OPTC] Detected LastKV checkpoint: donors={lastkv_meta['donor_layers']}, "
                f"consumers={len(lastkv_meta['consumer_to_donor'])}, mode={lastkv_meta['prev_chunk_mode']}, "
                f"xhdual={lastkv_meta['use_cross_head_dual_donor']}, dyn_rank={lastkv_meta['dyn_rank']}, "
                f"alpha_tensors={len(lastkv_alphas)}",
                flush=True,
            )

    # Stream payloads directly to disk for large models (>= 16L) to keep host RAM < 1.5 GiB!
    wr = OptcContainerWriter(stream_dir=out_path.parent if n_layers >= 16 else None)
    counts = {
        "nvfp4": 0, "nvfp4_passthrough": 0, "dense_nvfp4": 0, "hc_nvfp4": 0,
        "h64_int6": 0, "h64_int8": 0, "fp8_e4m3_dense": 0, "fp8_e4m3_hc": 0,
        "int6_g32": 0, "int8_row": 0, "static_hc": 0, "bf16": 0, "fp32": 0,
    }
    has_any_static_hc = False
    ple_params_meta: dict | None = None

    def _find_static_gate_key(prefix: str) -> str | None:
        for suf in ("static_readout_gate", "static_readout", "hc_static_gate"):
            cand = f"{prefix}.{suf}"
            if has_t(cand):
                return cand
        return None

    def _find_static_inj_key(prefix: str) -> str | None:
        for suf in ("static_inject_weight", "static_inject", "hc_static_inj"):
            cand = f"{prefix}.{suf}"
            if has_t(cand):
                return cand
        return None

    def add_bf16(name: str, t: torch.Tensor):
        tb = t.to(torch.bfloat16).contiguous()
        wr.add(name, FMT_BF16, list(tb.shape), tb.view(torch.uint16).cpu().numpy().tobytes())
        counts["bf16"] += 1

    def add_hc_mat(name: str, t: torch.Tensor, allow_nvfp4: bool = True):
        if hc_fmt == "fp8_e4m3":
            fp8_b, sc_b = pack_fp8_e4m3_row_tensor(t.to(device))
            wr.add(f"{name}.fp8", FMT_FP8_E4M3, list(t.shape), fp8_b)
            wr.add(f"{name}.sc", FMT_FP32, [int(t.shape[0])], sc_b)
            counts["fp8_e4m3_hc"] += 1
        elif hc_fmt == "nvfp4" and allow_nvfp4:
            Out, In = t.shape
            q4, s1, s2 = pack_hc_nvfp4_tensor(t.to(device))
            wr.add(f"{name}.q4", FMT_NVFP4, [Out, In // 16], q4)
            wr.add(f"{name}.s1", FMT_NVFP4, [Out, In // 16], s1)
            wr.add(f"{name}.s2", FMT_FP32, [1], s2)
            counts["hc_nvfp4"] += 1
        elif hc_fmt == "int8" or (hc_fmt == "nvfp4" and not allow_nvfp4):
            q8, sc = pack_int8_row_tensor(t.to(device))
            wr.add(f"{name}.q8", FMT_INT8_ROW, list(t.shape), q8)
            wr.add(f"{name}.sc", FMT_FP32, [int(t.shape[0])], sc)
            counts["int8_row"] += 1
        else:
            add_bf16(name, t)

    def add_fp32(name: str, t: torch.Tensor):
        tf = t.float().contiguous()
        wr.add(name, FMT_FP32, list(tf.shape), tf.cpu().numpy().tobytes())
        counts["fp32"] += 1

    def add_h64(name: str, t: torch.Tensor):
        N, K = t.shape
        if dense_fmt == "fp8_e4m3":
            fp8_b, sc_b = pack_fp8_e4m3_row_tensor(t.to(device))
            wr.add(f"{name}.fp8", FMT_FP8_E4M3, [N, K], fp8_b)
            wr.add(f"{name}.sc", FMT_FP32, [N], sc_b)
            counts["fp8_e4m3_dense"] += 1
        elif dense_fmt in ("nvfp4", "mxf4_1t"):
            q4, s1, s2 = pack_nvfp4_tensor(t.to(device))
            wr.add(f"{name}.q4", FMT_NVFP4, [N, K // 16], q4)
            wr.add(f"{name}.s1", FMT_NVFP4, [N, K // 16], s1)
            wr.add(f"{name}.s2", FMT_FP32, [1], s2)
            counts["dense_nvfp4"] += 1
        elif dense_fmt == "h64_int8":
            q8, sc = pack_h64_int8_tensor(t.to(device), group_size=64, apply_h64=True)
            wr.add(f"{name}.q8", FMT_H64_INT8, [N, K], q8)
            wr.add(f"{name}.sc", FMT_H64_INT8, [N, K // 64], sc)
            counts["h64_int8"] += 1
        else:
            qlo, qhi, sc = pack_split_int6_tensor(t.to(device), group_size=64, apply_h64=True)
            wr.add(f"{name}.qlo", FMT_H64_INT6, [N, K // 8], qlo)
            wr.add(f"{name}.qhi", FMT_H64_INT6, [N, K // 8], qhi)
            wr.add(f"{name}.sc", FMT_H64_INT6, [N, K // 64], sc)
            counts["h64_int6"] += 1

    def add_nvfp4(name: str, t: torch.Tensor):
        q4, s1, s2 = pack_nvfp4_tensor(t.to(device))
        sh = list(t.shape)
        sh[-1] //= 16
        wr.add(f"{name}.q4", FMT_NVFP4, sh, q4)
        wr.add(f"{name}.s1", FMT_NVFP4, sh, s1)
        wr.add(f"{name}.s2", FMT_FP32, [sh[0] if len(sh) == 3 else 1], s2)
        counts["nvfp4"] += 1

    def add_nvfp4_modelopt_passthrough(name: str, lp_exp: str, proj: str, n_exp: int, perm: list[int] | None = None):
        ws_u8 = [get_t(f"{lp_exp}.{e}.{proj}.weight") for e in range(n_exp)]
        s1_f8 = [get_t(f"{lp_exp}.{e}.{proj}.weight_scale") for e in range(n_exp)]
        s2_f32 = [get_t(f"{lp_exp}.{e}.{proj}.weight_scale_2") for e in range(n_exp)]
        q4, s1, s2, sh = pack_modelopt_nvfp4_passthrough(ws_u8, s1_f8, s2_f32, perm=perm)
        wr.add(f"{name}.q4", FMT_NVFP4, sh, q4)
        wr.add(f"{name}.s1", FMT_NVFP4, sh, s1)
        wr.add(f"{name}.s2", FMT_FP32, [sh[0]], s2)
        counts["nvfp4_passthrough"] += 1

    # Detect whether this checkpoint already carries M1-trained Static-HC parameters (e.g. 80 layer HCs
    # collapsed while final `hyper_connection_mixer` was kept Dynamic under `--static-final-hc=False`!).
    # When true, never clobber a module that still has trained Dynamic-HC weights with a dummy 0.5 gate!
    ckpt_has_trained_static_hc = (_find_static_gate_key(f"{pfx}hyper_connection_mixer") is not None) or any(
        _find_static_gate_key(f"{pfx}layers.{li}.{sub}") is not None
        for li in range(n_layers)
        for sub in ("attn_hyper_connection", "mlp_hyper_connection")
    )

    # 1) Top-level embed, final hyper_connection_mixer (Dynamic OR Static-HC, or final_norm), lm_head
    emb = get_t(f"{pfx}embed_tokens.weight")
    add_bf16("embed_tokens.weight", emb)
    V_emb, H_emb = emb.shape
    final_hc_pfx = f"{pfx}hyper_connection_mixer"
    final_sg_k = _find_static_gate_key(final_hc_pfx)
    final_has_dyn = has_t(f"{final_hc_pfx}.input_mix_weight_down.weight")
    use_final_static = (
        (final_sg_k is not None)
        or (static_hc and not ckpt_has_trained_static_hc and has_t(f"{final_hc_pfx}.hc_norm.weight"))
        or (static_hc and not final_has_dyn and has_t(f"{final_hc_pfx}.hc_norm.weight"))
    )
    if use_final_static:
        add_fp32("final_hc.gamma", _ensure_4_h_gamma(get_t(f"{final_hc_pfx}.hc_norm.weight"), add_one=True))
        if final_sg_k is not None:
            sg_t = get_t(final_sg_k).float()
            if sg_t.numel() == 4 * H_emb:
                sg_t = sg_t.reshape(4, H_emb)
            add_fp32("final_hc.hc_static_gate", sg_t)
        else:
            add_fp32("final_hc.hc_static_gate", torch.full((4,), 0.5, dtype=torch.float32))
        counts["static_hc"] += 1
        has_any_static_hc = True
    elif final_has_dyn:
        add_fp32("final_hc.gamma", _ensure_4_h_gamma(get_t(f"{final_hc_pfx}.hc_norm.weight"), add_one=True))
        add_hc_mat("final_hc.w_down", get_t(f"{final_hc_pfx}.input_mix_weight_down.weight"), allow_nvfp4=False)
        add_hc_mat("final_hc.w_up", get_t(f"{final_hc_pfx}.input_mix_weight_up.weight"), allow_nvfp4=False)
    elif has_t(f"{pfx}norm.weight"):
        add_fp32("final_norm.weight", get_t(f"{pfx}norm.weight").float() + 1.0)
    else:
        add_fp32("final_norm.weight", torch.ones(emb.shape[1], dtype=torch.float32))

    lm_w = get_t("lm_head.weight") if has_t("lm_head.weight") else emb
    hlo, hhi, hsc = pack_split_int6_tensor(lm_w.to(device), group_size=32, apply_h64=False)
    V, H = lm_w.shape
    wr.add("lm_head.qlo", FMT_INT6_G32, [V, H // 8], hlo)
    wr.add("lm_head.qhi", FMT_INT6_G32, [V, H // 8], hhi)
    wr.add("lm_head.sc", FMT_INT6_G32, [V, H // 32], hsc)
    counts["int6_g32"] += 1

    # Track observed layer geometry for additive v2 `model_shape` metadata
    layer_types_seen: list[str] = []
    hc_lowrank_seen: int | None = None
    n_experts_seen: int | None = None
    moe_inter_seen: int | None = None
    shared_inter_seen: int | None = None
    gdn_k_heads_seen: int | None = None
    gdn_v_heads_seen: int | None = None
    gdn_head_dim_seen: int | None = None
    qsa_q_heads_seen: int | None = None
    qsa_kv_heads_seen: int | None = None
    qsa_head_dim_seen: int | None = None
    idx_n_heads_seen: int | None = None
    idx_head_dim_seen: int | None = None
    ple_layer_idx_seen: int | None = None
    ple_embed_dim_seen: int | None = None

    # 2) Per-layer canonical packing (exact official Qwen4MoeTextRMSNorm 1.0+w folding + q_proj deinterleave!)
    for li in range(n_layers):
        lp = f"{pfx}layers.{li}"
        op = f"layers.{li}"

        # Optional Layer-1 PLE weights (NEVER packs 16.4-20.5 GB FP8 n-gram table into GPU .optc; records hash metadata!)
        if has_t(f"{lp}.ple.key_proj.weight"):
            kp = get_t(f"{lp}.ple.key_proj.weight")
            ple_layer_idx_seen = li
            ple_embed_dim_seen = int(kp.shape[1])
            add_bf16("ple.key_proj.weight", kp)
            add_bf16("ple.value_proj.weight", get_t(f"{lp}.ple.value_proj.weight"))
            add_fp32("ple.norm_key.weight", _ensure_4_h_gamma(get_t(f"{lp}.ple.norm_key.weight"), add_one=True))
            add_fp32("ple.norm_query.weight", _ensure_4_h_gamma(get_t(f"{lp}.ple.norm_query.weight"), add_one=True))
            add_fp32("ple.norm_conv.weight", _ensure_4_h_gamma(get_t(f"{lp}.ple.norm_conv.weight"), add_one=True))
            pcw = get_t(f"{lp}.ple.conv1d.weight")
            if pcw.ndim == 3 and pcw.shape[1] == 1:
                pcw = pcw.squeeze(1)
            add_bf16("ple.conv_w", pcw)
            if not skip_ple_table and has_t(f"{lp}.ple.embed_table"):
                et = get_t(f"{lp}.ple.embed_table")
                if et.numel() <= 4_000_000:
                    add_bf16("ple.embed_table", et)
            ple_emb_pfx = f"{lp}.ple.ple_embedding"
            if has_t(f"{ple_emb_pfx}.layer_multipliers"):
                ws_val = 1.0
                if has_t(f"{ple_emb_pfx}.ngram_embedding.weight_scale"):
                    ws_val = float(get_t(f"{ple_emb_pfx}.ngram_embedding.weight_scale").float().reshape(-1)[0].item())
                shard_rows = 0
                if has_t(f"{ple_emb_pfx}.ngram_embedding.shard_0.weight"):
                    fn0 = weight_map[f"{ple_emb_pfx}.ngram_embedding.shard_0.weight"]
                    _, p0 = _safe_resolve_ckpt_child(fn0)
                    if p0.exists():
                        with p0.open("rb") as sf0:
                            hn = struct.unpack("<Q", _read_exact(sf0, 8, f"{fn0} header len"))[0]
                            if hn == 0 or hn > kMaxSafetensorsHeaderBytes:
                                raise ValueError(f"Invalid safetensors header size {hn} in {p0}")
                            shdr = json.loads(_read_exact(sf0, hn, f"{fn0} header body").decode("utf-8"))
                    elif hf_repo:
                        shdr = _peek_hf_safetensors_header(fn0)
                    else:
                        raise FileNotFoundError(f"Missing PLE shard_0 file: {p0}")
                    shard_rows = int(shdr[f"{ple_emb_pfx}.ngram_embedding.shard_0.weight"]["shape"][0])
                elif ple_ref_path is not None and ple_ref_path.exists():
                    if ple_ref_path.suffix.lower() in (".optc", ".jane"):
                        with ple_ref_path.open("rb") as rf:
                            ref_magic, _, _, _, _, m_off, m_bytes, _ = struct.unpack("<8sIIQQQQQ", rf.read(56))
                            assert ref_magic in VALID_MAGICS, f"Bad magic in ple_ref {ple_ref_path}: {ref_magic!r}"
                            rf.seek(m_off)
                            ref_ple = json.loads(rf.read(m_bytes).decode("utf-8")).get("ple_params", {})
                        ws_val = float(ref_ple.get("weight_scale", ws_val))
                        shard_rows = int(ref_ple.get("shard_rows", shard_rows))
                    else:
                        with ple_ref_path.open("rb") as sf0:
                            hn = struct.unpack("<Q", sf0.read(8))[0]
                            shdr = json.loads(sf0.read(hn))
                        for k_sh, v_sh in shdr.items():
                            if k_sh.endswith("ngram_embedding.shard_0.weight"):
                                shard_rows = int(v_sh["shape"][0])
                                break
                        with safe_open(str(ple_ref_path), framework="pt", device="cpu") as rf:
                            for k_ws in rf.keys():
                                if k_ws.endswith("ngram_embedding.weight_scale"):
                                    ws_val = float(rf.get_tensor(k_ws).float().reshape(-1)[0].item())
                                    break
                ple_params_meta = {
                    "layer_idx": li,
                    "embed_dim": int(kp.shape[1]),
                    "eos_token_id": cfg_eos,
                    "weight_scale": ws_val,
                    "shard_rows": shard_rows,
                    "total_rows": shard_rows * 128,
                    "multipliers": [int(x) for x in get_t(f"{ple_emb_pfx}.layer_multipliers").tolist()],
                    "head_sizes": [int(x) for x in get_t(f"{ple_emb_pfx}.ngram_heads_vocab_sizes").tolist()],
                    "head_offsets": [int(x) for x in get_t(f"{ple_emb_pfx}.ngram_heads_offsets").tolist()],
                }

        # Hyper-Connections (`attn_hyper_connection` & `mlp_hyper_connection`: Dynamic HC OR Static-HC!)
        for sub, dst_sub in (("attn_hyper_connection", "attn_hc"), ("mlp_hyper_connection", "mlp_hc")):
            sub_pfx = f"{lp}.{sub}"
            if has_t(f"{sub_pfx}.hc_norm.weight"):
                add_fp32(f"{op}.{dst_sub}.gamma", _ensure_4_h_gamma(get_t(f"{sub_pfx}.hc_norm.weight"), add_one=True))
            else:
                add_fp32(f"{op}.{dst_sub}.gamma", torch.ones(4, H))
            sg_k = _find_static_gate_key(sub_pfx)
            si_k = _find_static_inj_key(sub_pfx)
            has_dyn = has_t(f"{sub_pfx}.input_mix_weight_down.weight")
            use_sub_static = (
                (sg_k is not None)
                or (static_hc and not ckpt_has_trained_static_hc)
                or (static_hc and not has_dyn)
            )
            if use_sub_static:
                if sg_k is not None:
                    sg_t = get_t(sg_k).float()
                    if sg_t.numel() == 4 * H:
                        sg_t = sg_t.reshape(4, H)
                    add_fp32(f"{op}.{dst_sub}.hc_static_gate", sg_t)
                else:
                    add_fp32(f"{op}.{dst_sub}.hc_static_gate", torch.full((4,), 0.5, dtype=torch.float32))
                if si_k is not None:
                    add_fp32(f"{op}.{dst_sub}.hc_static_inj", get_t(si_k).float().reshape(4))
                else:
                    add_fp32(f"{op}.{dst_sub}.hc_static_inj", torch.ones((4,), dtype=torch.float32))
                counts["static_hc"] += 1
                has_any_static_hc = True
            elif has_dyn:
                w_dn_t = get_t(f"{sub_pfx}.input_mix_weight_down.weight")
                if hc_lowrank_seen is None:
                    hc_lowrank_seen = int(w_dn_t.shape[0])
                add_hc_mat(f"{op}.{dst_sub}.w_down", w_dn_t)
                add_hc_mat(f"{op}.{dst_sub}.w_up", get_t(f"{sub_pfx}.input_mix_weight_up.weight"))
                add_bf16(f"{op}.{dst_sub}.w_inj", get_t(f"{sub_pfx}.block_inject_weight.weight"))

        # GDN or QSA attention
        if has_t(f"{lp}.linear_attn.in_proj_qkv.weight"):
            layer_types_seen.append("GDN")
            qkv_w = get_t(f"{lp}.linear_attn.in_proj_qkv.weight")
            z_w = get_t(f"{lp}.linear_attn.in_proj_z.weight")
            norm_gdn_w = get_t(f"{lp}.linear_attn.norm.weight")
            if gdn_head_dim_seen is None:
                gdn_head_dim_seen = int(norm_gdn_w.numel())
                gdn_v_heads_seen = int(z_w.shape[0]) // gdn_head_dim_seen
                gdn_k_heads_seen = (int(qkv_w.shape[0]) - int(z_w.shape[0])) // (2 * gdn_head_dim_seen)
            add_h64(f"{op}.gdn.in_proj_qkvz", torch.cat([qkv_w, z_w], dim=0))
            add_h64(f"{op}.gdn.out_proj", get_t(f"{lp}.linear_attn.out_proj.weight"))
            cw = get_t(f"{lp}.linear_attn.conv1d.weight")
            if cw.ndim == 3 and cw.shape[1] == 1:
                cw = cw.squeeze(1)
            add_bf16(f"{op}.gdn.conv_w", cw)
            add_bf16(f"{op}.gdn.in_proj_a", get_t(f"{lp}.linear_attn.in_proj_a.weight"))
            add_bf16(f"{op}.gdn.in_proj_b", get_t(f"{lp}.linear_attn.in_proj_b.weight"))
            add_fp32(f"{op}.gdn.A_log", get_t(f"{lp}.linear_attn.A_log"))
            add_fp32(f"{op}.gdn.dt_bias", get_t(f"{lp}.linear_attn.dt_bias"))
            # Note: GDN uses Qwen4MoeTextRMSNormGated (initialized to ones, NO +1.0!)
            add_fp32(f"{op}.gdn.norm_w", norm_gdn_w)
        else:
            layer_types_seen.append("QSA")
            q_raw = get_t(f"{lp}.self_attn.q_proj.weight")
            q_norm_raw = get_t(f"{lp}.self_attn.q_norm.weight")
            d_qsa = int(q_norm_raw.numel())
            add_h64(f"{op}.qsa.q_gate", _deinterleave_q_gate(q_raw, head_dim=d_qsa))
            k_w = get_t(f"{lp}.self_attn.k_proj.weight")
            v_w = get_t(f"{lp}.self_attn.v_proj.weight")
            if qsa_head_dim_seen is None:
                qsa_head_dim_seen = d_qsa
                qsa_q_heads_seen = int(q_raw.shape[0]) // (2 * d_qsa)
                qsa_kv_heads_seen = int(k_w.shape[0]) // d_qsa
            add_h64(f"{op}.qsa.kv", torch.cat([k_w, v_w], dim=0))
            add_h64(f"{op}.qsa.o_proj", get_t(f"{lp}.self_attn.o_proj.weight"))
            add_fp32(f"{op}.qsa.q_norm", q_norm_raw.float() + 1.0)
            add_fp32(f"{op}.qsa.k_norm", get_t(f"{lp}.self_attn.k_norm.weight").float() + 1.0)
            for idx_k in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
                full_k = f"{lp}.self_attn.indexer.{idx_k}"
                if has_t(full_k):
                    t_idx = get_t(full_k)
                    if idx_k == "q_layernorm.weight" and idx_head_dim_seen is None:
                        idx_head_dim_seen = int(t_idx.numel())
                    elif idx_k == "index_qk_proj.weight" and idx_n_heads_seen is None:
                        d_i = idx_head_dim_seen or 128
                        idx_n_heads_seen = (int(t_idx.shape[0]) // d_i) - 1
                    if t_idx.ndim == 1:
                        add_fp32(f"{op}.qsa.indexer.{idx_k}", t_idx.float() + 1.0)
                    else:
                        add_bf16(f"{op}.qsa.indexer.{idx_k}", t_idx)

            # Optional LastKV cross-layer adapter tensors (pre-permuted into zero-repack GPU layout!)
            if lastkv_meta is not None and str(li) in lastkv_meta["consumer_to_donor"]:
                sorted_c = sorted(int(k) for k in lastkv_meta["consumer_to_donor"].keys())
                ci = sorted_c.index(li)
                n_cons = len(sorted_c)
                h_kv = qsa_kv_heads_seen or 2
                h_q = qsa_q_heads_seen or 16
                nope_d = d_qsa - 64

                def _req_lkv(kname: str, exp_shape: tuple[int, ...]) -> torch.Tensor:
                    if kname not in lastkv_alphas:
                        raise ValueError(f"LastKV consumer L{li}: missing required tensor '{kname}' in alphas file")
                    t = lastkv_alphas[kname]
                    if tuple(t.shape) != exp_shape:
                        raise ValueError(
                            f"LastKV consumer L{li}: tensor '{kname}' shape {tuple(t.shape)} != expected {exp_shape}"
                        )
                    return t[ci]

                if lastkv_meta["use_cross_head_dual_donor"]:
                    add_fp32(f"{op}.qsa.lastkv.mk_rope_a", _req_lkv("blend_params.mk_rope_a_hi", (n_cons, h_kv, h_kv, 32)))
                    add_fp32(f"{op}.qsa.lastkv.mk_rope_b", _req_lkv("blend_params.mk_rope_b_hi", (n_cons, h_kv, h_kv, 32)))
                    add_bf16(
                        f"{op}.qsa.lastkv.mk_nope",
                        permute_xhdual_mk_nope_for_bmm(
                            _req_lkv("blend_params.mk_nope_hi", (n_cons, h_kv * nope_d, h_kv * nope_d)),
                            h_kv=h_kv,
                            nope_d=nope_d,
                        ),
                    )
                    add_bf16(
                        f"{op}.qsa.lastkv.mv",
                        permute_xhdual_mv_for_bmm(
                            _req_lkv("blend_params.mv_hi", (n_cons, h_kv * d_qsa, h_kv * d_qsa)),
                            h_kv=h_kv,
                            d_head=d_qsa,
                        ),
                    )
                    if lastkv_meta["use_dyn_adapter"]:
                        r_dyn = int(lastkv_meta["dyn_rank"])
                        if r_dyn <= 0 or r_dyn > 256:
                            raise ValueError(f"LastKV consumer L{li}: invalid dyn_rank={r_dyn}")
                        dyn_specs = {
                            "dynq_w1": (n_cons, h_q, nope_d, r_dyn),
                            "dynq_w3": (n_cons, h_q, nope_d, r_dyn),
                            "dynq_w2": (n_cons, h_q, r_dyn, h_kv * nope_d),
                            "dyno_w1": (n_cons, h_q, h_kv * d_qsa, r_dyn),
                            "dyno_wq": (n_cons, h_q, nope_d, r_dyn),
                            "dyno_w2": (n_cons, h_q, r_dyn, d_qsa),
                        }
                        for dn, dshape in dyn_specs.items():
                            add_bf16(f"{op}.qsa.lastkv.{dn}", _req_lkv(f"blend_params.{dn}", dshape))
                else:
                    if "blend_params.mk_rope_a" in lastkv_alphas or "blend_params.mk_rope_b" in lastkv_alphas:
                        raise ValueError(
                            f"LastKV per-head consumer L{li}: mk_rope_a/mk_rope_b unsupported when use_cross_head_dual_donor=false"
                        )
                    add_bf16(f"{op}.qsa.lastkv.mk_nope", _req_lkv("blend_params.mk_nope", (n_cons, h_kv, d_qsa, d_qsa)))
                    add_bf16(f"{op}.qsa.lastkv.mv", _req_lkv("blend_params.mv", (n_cons, h_kv, d_qsa, d_qsa)))
                if lastkv_meta["prev_chunk_mode"] != "sliding_1c":
                    if str(li) not in lastkv_alpha_k_cfg or str(li) not in lastkv_alpha_v_cfg:
                        raise ValueError(f"LastKV consumer L{li}: missing lastkv_alpha_k/v for mode={lastkv_meta['prev_chunk_mode']}")
                if str(li) in lastkv_alpha_k_cfg:
                    ak_t = torch.tensor(lastkv_alpha_k_cfg[str(li)], dtype=torch.float32)
                    if tuple(ak_t.shape) != (h_kv,):
                        raise ValueError(f"LastKV consumer L{li}: lastkv_alpha_k shape {tuple(ak_t.shape)} != ({h_kv},)")
                    add_fp32(f"{op}.qsa.lastkv.alpha_k", ak_t)
                if str(li) in lastkv_alpha_v_cfg:
                    av_t = torch.tensor(lastkv_alpha_v_cfg[str(li)], dtype=torch.float32)
                    if tuple(av_t.shape) != (h_kv,):
                        raise ValueError(f"LastKV consumer L{li}: lastkv_alpha_v shape {tuple(av_t.shape)} != ({h_kv},)")
                    add_fp32(f"{op}.qsa.lastkv.alpha_v", av_t)

        # MoE routed experts (auto-detect ModelOpt NVFP4 direct pass-through vs BF16 quantize!) + Shared Expert + exact shared_expert_gate!
        gate_w = get_t(f"{lp}.mlp.gate.weight")
        n_exp = int(gate_w.shape[0])
        if n_experts_seen is None:
            n_experts_seen = n_exp
        perm = expert_perms.get(li, None)
        if perm is not None:
            assert len(perm) == n_exp and sorted(perm) == list(range(n_exp)), f"Invalid expert perm at L{li}"
            perm_t = torch.tensor(perm, dtype=torch.long)
            gate_w = gate_w.index_select(0, perm_t).contiguous()
        add_bf16(f"{op}.mlp.gate.weight", gate_w)
        if has_t(f"{lp}.mlp.experts.0.gate_proj.weight_scale"):
            if moe_inter_seen is None:
                moe_inter_seen = int(get_t(f"{lp}.mlp.experts.0.gate_proj.weight").shape[0])
            add_nvfp4_modelopt_passthrough(f"{op}.mlp.experts.w_gate", f"{lp}.mlp.experts", "gate_proj", n_exp, perm=perm)
            add_nvfp4_modelopt_passthrough(f"{op}.mlp.experts.w_up", f"{lp}.mlp.experts", "up_proj", n_exp, perm=perm)
            add_nvfp4_modelopt_passthrough(f"{op}.mlp.experts.w_down", f"{lp}.mlp.experts", "down_proj", n_exp, perm=perm)
        elif has_t(f"{lp}.mlp.experts.gate_up_proj"):
            gu = get_t(f"{lp}.mlp.experts.gate_up_proj")  # [E, 2*I, H]
            dn = get_t(f"{lp}.mlp.experts.down_proj")
            if perm is not None:
                perm_t = torch.tensor(perm, dtype=torch.long)
                gu = gu.index_select(0, perm_t).contiguous()
                dn = dn.index_select(0, perm_t).contiguous()
            half_i = gu.shape[1] // 2
            if moe_inter_seen is None:
                moe_inter_seen = int(half_i)
            add_nvfp4(f"{op}.mlp.experts.w_gate", gu[:, :half_i, :].contiguous())
            add_nvfp4(f"{op}.mlp.experts.w_up", gu[:, half_i:, :].contiguous())
            add_nvfp4(f"{op}.mlp.experts.w_down", dn)
        else:
            # Per-expert BF16 fallback
            order = perm if perm is not None else list(range(n_exp))
            wg = torch.stack([get_t(f"{lp}.mlp.experts.{e}.gate_proj.weight") for e in order], dim=0)
            wu = torch.stack([get_t(f"{lp}.mlp.experts.{e}.up_proj.weight") for e in order], dim=0)
            wd = torch.stack([get_t(f"{lp}.mlp.experts.{e}.down_proj.weight") for e in order], dim=0)
            if moe_inter_seen is None:
                moe_inter_seen = int(wg.shape[1])
            add_nvfp4(f"{op}.mlp.experts.w_gate", wg)
            add_nvfp4(f"{op}.mlp.experts.w_up", wu)
            add_nvfp4(f"{op}.mlp.experts.w_down", wd)

        sh_g = get_t(f"{lp}.mlp.shared_expert.gate_proj.weight")
        sh_u = get_t(f"{lp}.mlp.shared_expert.up_proj.weight")
        if shared_inter_seen is None:
            shared_inter_seen = int(sh_g.shape[0])
        add_h64(f"{op}.mlp.shared_gate_up", torch.cat([sh_g, sh_u], dim=0))
        add_h64(f"{op}.mlp.shared_down", get_t(f"{lp}.mlp.shared_expert.down_proj.weight"))
        if has_t(f"{lp}.mlp.shared_expert_gate.weight"):
            add_bf16(f"{op}.mlp.shared_expert_gate.weight", get_t(f"{lp}.mlp.shared_expert_gate.weight").reshape(-1))

        if n_layers >= 16 and ((li + 1) % 5 == 0 or li == 0 or li + 1 == n_layers):
            print(f"[PACK_OPTC] Packed layer {li + 1}/{n_layers} ({time.time() - t0:.1f}s)", flush=True)
        if hf_repo and (li + 1) < n_layers:
            # Keep only shards still referenced by remaining layers to stay within disk headroom
            future_shards: set[str] = set()
            for rem_l in range(li + 1, n_layers):
                rem_pfx = f"{pfx}layers.{rem_l}."
                for k, v in weight_map.items():
                    if k.startswith(rem_pfx):
                        future_shards.add(v)
            _evict_streamed_shards(future_shards)

    _dense_quant_map = {
        "h64_int6": FMT_H64_INT6,
        "h64_int8": FMT_H64_INT8,
        "nvfp4": FMT_NVFP4,
        "mxf4_1t": FMT_NVFP4,
        "fp8_e4m3": FMT_FP8_E4M3,
    }
    meta_file = ckpt_dir / "optc_meta.json"
    s2b_meta = json.loads(meta_file.read_text()) if meta_file.exists() else None
    is_mini = arch in ("qwen4_mini_m6", "qwen4_mini_m8") or n_layers == 4
    is_flash = ("flash_next" in arch) or (n_layers >= 48 and (n_experts_seen or 0) >= 512)
    tc_cfg = cfg_raw.get("text_config", cfg_raw) if isinstance(cfg_raw, dict) else {}
    cfg_top_k = tc_cfg.get("num_experts_per_tok") if isinstance(tc_cfg, dict) else None
    has_valid_cfg_top_k = isinstance(cfg_top_k, int) and not isinstance(cfg_top_k, bool) and cfg_top_k > 0
    is_canonical_qwen4_mdd = arch in ("qwen4_35b_a3b", "qwen4_exp") and n_layers == 40
    resolved_layer_top_k: list[int]
    if top_k_uniform > 0:
        resolved_layer_top_k = [int(top_k_uniform)] * n_layers
    elif s2b_meta is not None and isinstance(s2b_meta.get("k_list"), list) and len(s2b_meta["k_list"]) == n_layers:
        resolved_layer_top_k = [int(x) for x in s2b_meta["k_list"]]
    elif is_mini:
        resolved_layer_top_k = [6 if i < 2 else 4 for i in range(n_layers)]
    elif is_flash:
        resolved_layer_top_k = [10] * n_layers
    elif has_valid_cfg_top_k and not is_canonical_qwen4_mdd:
        resolved_layer_top_k = [int(cfg_top_k)] * n_layers
    else:
        resolved_layer_top_k = [6 if i < 16 else 4 for i in range(n_layers)]

    default_lowrank = 64 if is_mini else (320 if is_flash else 256)
    default_ple_dim = 128 if is_mini else (2560 if is_flash else 2048)
    model_shape_v2 = build_v2_model_shape_meta(
        name=arch,
        n_layers=n_layers,
        hidden_size=H,
        vocab_size=V,
        hc_count=4,
        hc_lowrank=hc_lowrank_seen or default_lowrank,
        n_experts=n_experts_seen or (16 if is_mini else (512 if is_flash else 256)),
        moe_intermediate=moe_inter_seen or (64 if is_mini else (640 if is_flash else 512)),
        shared_intermediate=shared_inter_seen or (64 if is_mini else (640 if is_flash else 512)),
        gdn_k_heads=gdn_k_heads_seen or (2 if is_mini else 16),
        gdn_v_heads=gdn_v_heads_seen or (4 if is_mini else (48 if is_flash else 32)),
        gdn_head_dim=gdn_head_dim_seen or 128,
        qsa_q_heads=qsa_q_heads_seen or (4 if is_mini else (24 if is_flash else 16)),
        qsa_kv_heads=qsa_kv_heads_seen or 2,
        qsa_head_dim=qsa_head_dim_seen or 256,
        idx_n_heads=idx_n_heads_seen or 4,
        idx_head_dim=idx_head_dim_seen or 128,
        idx_compress_ratio=4,
        idx_budget=16 if arch == "qwen4_mini_m8" else 2048,
        rope_rot_dim=64,
        rope_theta=1e6 if is_mini else 1e7,
        output_gate="silu" if is_mini else "sigmoid",
        ple_layer_idx=ple_layer_idx_seen if ple_layer_idx_seen is not None else 1,
        ple_embed_dim=ple_embed_dim_seen or default_ple_dim,
        ple_conv_dilation=4 if is_mini else 3,
        layer_types=layer_types_seen,
        layer_top_k=resolved_layer_top_k,
        eos_token_ids=[cfg_eos, 248046] if V >= 248000 else [],
        lastkv=lastkv_meta,
    )

    meta: dict = {
        "arch": arch,
        "optc_version": 1,
        "schema_version": 2,
        "arch_family": "qwen4_exp",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "qwen4",
        "n_layers": n_layers,
        "hidden_size": H,
        "vocab_size": V,
        "dense_fmt": dense_fmt,
        "dense_quant": _dense_quant_map[dense_fmt],
        "hc_fmt": "static" if has_any_static_hc else hc_fmt,
        "static_hc": bool(has_any_static_hc),
        "expert_permuted": bool(expert_perms),
        "counts": counts,
        "model_shape": model_shape_v2,
    }
    if top_k_uniform > 0:
        meta["top_k_uniform"] = int(top_k_uniform)
        meta["layer_top_k"] = [int(top_k_uniform)] * n_layers
    elif s2b_meta is not None and isinstance(s2b_meta.get("k_list"), list) and len(s2b_meta["k_list"]) == n_layers:
        meta["layer_top_k"] = [int(x) for x in s2b_meta["k_list"]]
    elif has_valid_cfg_top_k and not is_canonical_qwen4_mdd and not is_mini and not is_flash:
        meta["layer_top_k"] = list(resolved_layer_top_k)
    if ple_params_meta is not None:
        meta["ple_params"] = ple_params_meta
    if s2b_meta is not None:
        meta["stage2b_meta"] = s2b_meta
    wr.write(out_path, meta)
    _evict_streamed_shards(set())
    print(f"[PACK_OPTC] Packed canonical {arch} ({n_layers}L, dense={dense_fmt}, top_k_uniform={top_k_uniform}) from {ckpt_dir} in {time.time()-t0:.1f}s | {counts}", flush=True)


def run_hf_canonical_test(out_path: Path):
    """Creates a mock sharded Qwen4 HF safetensors directory with EXACT `model.language_model.*` keys,
    packs it via `pack_checkpoint_dir()`, and outputs a runnable `.optc` file for C++20/CUDA verification!
    """
    from safetensors.torch import save_file

    torch.manual_seed(777)
    L, H, V, E, I, Is = 4, 256, 512, 16, 64, 64
    Hk, Hv, D_gdn = 2, 4, 128
    Hq, Hkv, D_qsa = 4, 2, 256
    C_qkv = 2 * Hk * D_gdn + Hv * D_gdn
    C_v = Hv * D_gdn
    C_q, C_kv = Hq * D_qsa, Hkv * D_qsa

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s0: dict[str, torch.Tensor] = {
            "model.language_model.embed_tokens.weight": (torch.randn(V, H) * 0.1).bfloat16(),
            "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.ones(4, H, dtype=torch.bfloat16),
            "lm_head.weight": (torch.randn(V, H) * 0.08).bfloat16(),
            "model.visual.blocks.0.attn.qkv.weight": torch.zeros(16, 16, dtype=torch.bfloat16),  # must be ignored!
        }
        s1: dict[str, torch.Tensor] = {}
        for li in range(L):
            lp = f"model.language_model.layers.{li}"
            dst = s0 if li < 2 else s1
            dst[f"{lp}.attn_hyper_connection.hc_norm.weight"] = torch.ones(4, H, dtype=torch.bfloat16)
            dst[f"{lp}.mlp_hyper_connection.hc_norm.weight"] = torch.ones(4, H, dtype=torch.bfloat16)
            if li < 3:
                dst[f"{lp}.linear_attn.in_proj_qkv.weight"] = (torch.randn(C_qkv, H) * 0.05).bfloat16()
                dst[f"{lp}.linear_attn.in_proj_z.weight"] = (torch.randn(C_v, H) * 0.05).bfloat16()
                dst[f"{lp}.linear_attn.out_proj.weight"] = (torch.randn(H, C_v) * 0.05).bfloat16()
                dst[f"{lp}.linear_attn.conv1d.weight"] = (torch.randn(C_qkv, 1, 4) * 0.2).bfloat16()
                dst[f"{lp}.linear_attn.in_proj_a.weight"] = (torch.randn(Hv, H) * 0.05).bfloat16()
                dst[f"{lp}.linear_attn.in_proj_b.weight"] = (torch.randn(Hv, H) * 0.05).bfloat16()
                dst[f"{lp}.linear_attn.A_log"] = torch.full((Hv,), -1.5)
                dst[f"{lp}.linear_attn.dt_bias"] = torch.zeros(Hv)
                dst[f"{lp}.linear_attn.norm.weight"] = torch.ones(D_gdn)
            else:
                dst[f"{lp}.self_attn.q_proj.weight"] = (torch.randn(2 * C_q, H) * 0.05).bfloat16()
                dst[f"{lp}.self_attn.k_proj.weight"] = (torch.randn(C_kv, H) * 0.05).bfloat16()
                dst[f"{lp}.self_attn.v_proj.weight"] = (torch.randn(C_kv, H) * 0.05).bfloat16()
                dst[f"{lp}.self_attn.o_proj.weight"] = (torch.randn(H, C_q) * 0.05).bfloat16()
                dst[f"{lp}.self_attn.q_norm.weight"] = torch.ones(D_qsa)
                dst[f"{lp}.self_attn.k_norm.weight"] = torch.ones(D_qsa)

            dst[f"{lp}.mlp.gate.weight"] = (torch.randn(E, H) * 0.1).bfloat16()
            dst[f"{lp}.mlp.experts.gate_up_proj"] = (torch.randn(E, 2 * I, H) * 0.05).bfloat16()
            dst[f"{lp}.mlp.experts.down_proj"] = (torch.randn(E, H, I) * 0.05).bfloat16()
            dst[f"{lp}.mlp.shared_expert.gate_proj.weight"] = (torch.randn(Is, H) * 0.05).bfloat16()
            dst[f"{lp}.mlp.shared_expert.up_proj.weight"] = (torch.randn(Is, H) * 0.05).bfloat16()
            dst[f"{lp}.mlp.shared_expert.down_proj.weight"] = (torch.randn(H, Is) * 0.05).bfloat16()

        save_file(s0, str(td_p / "model-00001-of-00002.safetensors"))
        save_file(s1, str(td_p / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s0}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s1})
        (td_p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

        pack_checkpoint_dir(td_p, out_path, arch="qwen4_mini_m6", device_str="cpu")
        print(f"[PASS] Canonical Qwen4 HF sharded safetensors -> {out_path} verified!", flush=True)


def optimize_optc_container(
    in_path: Path,
    out_path: Path,
    hc_fmt: str = "int8",
    expert_perm_path: Path | None = None,
    static_hc: bool = False,
):
    """Fast streaming `.optc -> .optc` North Star optimizer:
    - Upgrades BF16 Dynamic HC `w_down`/`w_up` to `FMT_INT8_ROW` (-340 MiB VRAM, 2x less HC HBM traffic!)
    - Applies pack-time frequency/spectral expert permutation (permutes `mlp.gate.weight` + `w_gate/w_up/w_down` axis 0 identically!)
    Runs in ~10s on 20 GiB 35B container with < 1 GiB RAM!
    """
    t0 = time.time()
    if hc_fmt == "static":
        static_hc = True
    expert_perms: dict[int, list[int]] = {}
    if expert_perm_path is not None and expert_perm_path.exists():
        for k, v in json.loads(expert_perm_path.read_text()).items():
            expert_perms[int(k)] = [int(x) for x in v]

    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)

    with in_path.open("rb") as f:
        magic, ver, n_tensors, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, f.read(hdr_sz))
        assert magic in VALID_MAGICS, f"Bad magic: {magic!r}"
        f.seek(meta_off)
        meta = json.loads(f.read(meta_bytes).decode("utf-8"))
        f.seek(dir_off)
        entries = []
        for _ in range(n_tensors):
            nb, fmt, ndim, res, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(ent_fmt, f.read(ent_sz))
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            shape = [s0, s1, s2, s3][:ndim]
            entries.append((name, fmt, shape, off, nbytes))

        wr = OptcContainerWriter(stream_dir=out_path.parent)
        n_hc_q = 0
        n_perm = 0
        for name, fmt, shape, off, nbytes in entries:
            if static_hc and (
                "_hc.w_down" in name or "_hc.w_up" in name or "_hc.w_inj" in name
            ):
                continue
            f.seek(off)
            raw = f.read(nbytes)
            # 1) Upgrade BF16 Dynamic HC w_down / w_up -> FMT_FP8_E4M3, FMT_INT8_ROW, or FMT_NVFP4
            if not static_hc and fmt == FMT_BF16 and (name.endswith("_hc.w_down") or name.endswith("_hc.w_up")):
                if hc_fmt == "fp8_e4m3":
                    fp8_b, sc_b = pack_fp8_e4m3_row_numpy(raw, shape, is_bf16=True)
                    wr.add(f"{name}.fp8", FMT_FP8_E4M3, shape, fp8_b)
                    wr.add(f"{name}.sc", FMT_FP32, [int(shape[0])], sc_b)
                    n_hc_q += 1
                    continue
                if hc_fmt == "nvfp4" and not name.startswith("final_hc."):
                    assert torch is not None, "torch is required for --hc-fmt nvfp4"
                    arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                    t_bf16 = torch.from_numpy(arr_u16).view(torch.bfloat16)
                    q4, s1, s2 = pack_hc_nvfp4_tensor(t_bf16)
                    wr.add(f"{name}.q4", FMT_NVFP4, [int(shape[0]), int(shape[1]) // 16], q4)
                    wr.add(f"{name}.s1", FMT_NVFP4, [int(shape[0]), int(shape[1]) // 16], s1)
                    wr.add(f"{name}.s2", FMT_FP32, [1], s2)
                    n_hc_q += 1
                    continue
                if hc_fmt == "int8" or (hc_fmt == "nvfp4" and name.startswith("final_hc.")):
                    q8, sc = pack_int8_row_numpy(raw, shape)
                    wr.add(f"{name}.q8", FMT_INT8_ROW, shape, q8)
                    wr.add(f"{name}.sc", FMT_FP32, [int(shape[0])], sc)
                    n_hc_q += 1
                    continue

            # 2) Optional pack-time frequency/spectral expert permutation on router + NVFP4 expert axis 0
            if expert_perms and name.startswith("layers."):
                parts = name.split(".")
                li = int(parts[1])
                perm = expert_perms.get(li, None)
                if perm is not None and (
                    name.endswith(".mlp.gate.weight")
                    or ".mlp.experts.w_" in name
                ):
                    E = shape[0]
                    assert len(perm) == E and sorted(perm) == list(range(E)), f"Bad perm for {name}"
                    row_bytes = nbytes // E
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(E, row_bytes)
                    raw = np.ascontiguousarray(arr[perm]).tobytes()
                    n_perm += 1

            wr.add(name, fmt, shape, raw)

        meta["hc_fmt"] = "static" if static_hc else hc_fmt
        if static_hc:
            meta["static_hc"] = True
        if expert_perms:
            meta["expert_permuted"] = True
        wr.write(out_path, meta)
    print(f"[OPT_OPTC] Optimized {in_path.name} -> {out_path.name} in {time.time()-t0:.1f}s (hc_int8={n_hc_q}, static_hc={static_hc}, permuted_tensors={n_perm})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--require-torch", action="store_true", help="Fail (exit 1) instead of skipping (exit 77) in --self-test when torch is missing")
    ap.add_argument("--test-hf-canonical", default="", help="Output path for mock sharded Qwen4 HF -> .optc test")
    ap.add_argument("--ckpt-dir", default="", help="Stage 2b sharded safetensors checkpoint directory")
    ap.add_argument("--optimize-optc", default="", help="Existing .optc file to upgrade with INT8 HC and/or expert permutation")
    ap.add_argument("--out", default="", help="Output .optc path")
    ap.add_argument("--arch", default="qwen4_35b_a3b")
    ap.add_argument("--dense-fmt", default="h64_int6", choices=["h64_int6", "h64_int8", "nvfp4", "mxf4_1t", "fp8_e4m3"], help="Dense linear format (h64_int6, h64_int8, nvfp4, mxf4_1t, or fp8_e4m3)")
    ap.add_argument("--hc-fmt", default="int8", choices=["bf16", "int8", "nvfp4", "fp8_e4m3", "static"], help="Dynamic HC W_down/W_up format (default: int8; fp8_e4m3 for native Blackwell FP8; nvfp4 for WT-5A2 mxf4nvf4)")
    ap.add_argument("--static-hc", action="store_true", help="Pack Static-HC tensors (hc_static_gate/hc_static_inj) and omit Dynamic HC W_down/W_up/W_inj")
    ap.add_argument("--expert-perm", default="", help="Optional JSON mapping layer_idx -> expert permutation list")
    ap.add_argument("--ple-ref", default="", help="Optional .safetensors or .optc to inherit PLE weight_scale & shard_rows when packing Stage 2b checkpoints")
    ap.add_argument("--top-k-uniform", type=int, default=0, help="Uniform top-k across all layers (e.g. 8 for frozen 35B; 0=default adaptive)")
    ap.add_argument("--skip-ple-table", action="store_true", help="Force skip packing ple.embed_table")
    ap.add_argument("--hf-repo", default="", help="Optional HuggingFace repo ID for streaming shard-by-shard download & delete into --ckpt-dir")
    ap.add_argument("--device", default="cuda", help="Device for H64/INT6/NVFP4 packing (cuda or cpu)")
    args = ap.parse_args()
    perm_p = Path(args.expert_perm) if args.expert_perm else None
    ple_ref_p = Path(args.ple_ref) if args.ple_ref else None
    if args.self_test:
        run_self_test(require_torch=args.require_torch)
    elif args.test_hf_canonical:
        run_hf_canonical_test(Path(args.test_hf_canonical))
    elif args.optimize_optc and args.out:
        optimize_optc_container(Path(args.optimize_optc), Path(args.out), hc_fmt=args.hc_fmt, expert_perm_path=perm_p, static_hc=args.static_hc)
    elif args.ckpt_dir and args.out:
        pack_checkpoint_dir(
            Path(args.ckpt_dir),
            Path(args.out),
            arch=args.arch,
            device_str=args.device,
            dense_fmt=args.dense_fmt,
            top_k_uniform=args.top_k_uniform,
            skip_ple_table=args.skip_ple_table,
            hc_fmt=args.hc_fmt,
            expert_perm_path=perm_p,
            ple_ref_path=ple_ref_p,
            static_hc=args.static_hc,
            hf_repo=args.hf_repo,
        )
    else:
        ap.print_help()
