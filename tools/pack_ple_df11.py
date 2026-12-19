#!/usr/bin/env python3
"""DFloat11 Lossless FP8 E4M3 PLE Encoder (`OPDF11v1` binary container).

Converts Qwen4-35B-A3B Layer-1 PLE FP8 E4M3 safetensors (`model-fp8-mtp-ple.safetensors`,
128 shards x ~1.25M rows x 128 FP8 bytes = 19.82 GiB) into a compact 100% BIT-EXACT lossless
`OPDF11v1` file (~16.2-16.6 GiB in Host RAM, ~6.55 bpw + ~0.09 bpw superblock index):

  1. Split each FP8 E4M3 byte `b = [s:1][e:4][m:3]` into:
       - `sm4  = ((b & 0x80) >> 4) | (b & 0x07)` (4 bits, packed 2/byte -> fixed 64 B/row)
       - `exp4 = (b >> 3) & 0x0F` (4-bit exponent, 16 symbols)
  2. Build an optimal length-limited canonical Huffman code (`1 <= len <= 8` bits) via
     Larmore-Hirschberg Package-Merge over the 16 exponent symbols.
     Every exponent decodes in ONE branchless 256-entry L1 LUT lookup!
  3. Pack each row's 128 LSB-first Huffman codes into a byte-aligned `exp_stream` (16..128 B/row),
     indexed by a superblock-of-16 table:
       - `sb_byte_off[N_sb]` (`uint64_t`, 8 B / 16 rows = 0.5 B/row)
       - `row_len_bytes[N]`  (`uint8_t`,  1 B / row)
     Total index overhead = 1.5 B/row (~240 MB for 160M rows), O(1) lookup with at most 15 uint8 adds.

Usage:
  # Self-test synthetic + real shard 0 (pure CPU, read-only on safetensors):
  python tools/pack_ple_df11.py --self-test --test-shard0 /path/to/model-fp8-mtp-ple.safetensors

  # Full offline conversion:
  python tools/pack_ple_df11.py \\
      --input /path/to/model-fp8-mtp-ple.safetensors \\
      --output /path/to/qwen4-35b-a3b-mdd-ple-df11.bin \\
      --optc /path/to/qwen4-35b-a3b-mdd.jane \\
      --workers 12
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np

MAGIC = b"OPDF11v1"
VERSION = 1
HEAD_DIM = 128
SM_ROW_BYTES = 64
SUPERBLOCK_ROWS = 16
ALIGN = 4096
EXP_TAIL_PAD = 16
MAX_HUFF_LEN = 8
N_SYMBOLS = 16
N_HEADS = 16
DEFAULT_EOS = 248044

# Exact 512-byte little-endian header matching C++ `optc::OpDf11Header`
HDR_FMT = "<8sIIIIQQQif3q16q16q16BQQQQQQQQQQ80s"
HDR_SIZE = struct.calcsize(HDR_FMT)
assert HDR_SIZE == 512, f"Expected 512-byte header, got {HDR_SIZE}"

# Pre-CRC prefix is bytes [0 .. 424)
HDR_PRE_CRC_FMT = "<8sIIIIQQQif3q16q16q16BQQQQQQQQQ"
assert struct.calcsize(HDR_PRE_CRC_FMT) == 424

PLE_KEY_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def reverse_bits(code: int, length: int) -> int:
    r = 0
    for _ in range(length):
        r = (r << 1) | (code & 1)
        code >>= 1
    return r


def build_length_limited_huffman_lengths(counts: Sequence[int], max_len: int = MAX_HUFF_LEN) -> list[int]:
    """Larmore-Hirschberg Package-Merge optimal length-limited prefix code (1 <= len <= max_len).

    All 16 exponent symbols receive weight >= 1 so every symbol has a valid code in [1, max_len]
    and the code is strictly complete: sum(2^(max_len - len[s])) == 2^max_len.
    """
    n = len(counts)
    assert n == N_SYMBOLS, f"Expected {N_SYMBOLS} symbols, got {n}"
    assert (1 << max_len) >= n

    weights = [max(int(c), 1) for c in counts]
    # Base items at each denomination level, sorted ascending by weight (tie-break by symbol)
    base = sorted((weights[s], (s,)) for s in range(n))
    cur = list(base)
    for _ in range(max_len - 1):
        packages = []
        for i in range(0, len(cur) - 1, 2):
            w0, s0 = cur[i]
            w1, s1 = cur[i + 1]
            packages.append((w0 + w1, s0 + s1))
        cur = sorted(base + packages, key=lambda x: x[0])

    chosen = cur[: 2 * n - 2]
    lens = [0] * n
    for _, syms in chosen:
        for s in syms:
            lens[s] += 1

    kraft = sum(1 << (max_len - l) for l in lens)
    assert kraft == (1 << max_len), f"Invalid Kraft sum {kraft} != {1 << max_len}, lens={lens}"
    assert all(1 <= l <= max_len for l in lens), f"Lengths out of [1,{max_len}]: {lens}"
    return lens


def build_canonical_tables(huff_lens: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """From 16 canonical code lengths (1..8), builds:
      - lsb_codes[16]  (uint16): bit-reversed canonical code for LSB-first emission
      - lens_arr[16]   (uint8):  code length per symbol
      - lut_sym[256]   (uint8):  256-entry L1 decode LUT -> exponent symbol (0..15)
      - lut_len[256]   (uint8):  256-entry L1 decode LUT -> code length (1..8)
    """
    assert len(huff_lens) == N_SYMBOLS
    bl_count = [0] * (MAX_HUFF_LEN + 1)
    for l in huff_lens:
        assert 1 <= int(l) <= MAX_HUFF_LEN
        bl_count[int(l)] += 1

    kraft = sum(bl_count[l] << (MAX_HUFF_LEN - l) for l in range(1, MAX_HUFF_LEN + 1))
    assert kraft == (1 << MAX_HUFF_LEN), f"Incomplete canonical Huffman code (Kraft={kraft})"

    next_code = [0] * (MAX_HUFF_LEN + 1)
    code = 0
    for bits in range(1, MAX_HUFF_LEN + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code

    lsb_codes = np.zeros(N_SYMBOLS, dtype=np.uint16)
    lens_arr = np.array(huff_lens, dtype=np.uint8)
    lut_sym = np.zeros(256, dtype=np.uint8)
    lut_len = np.zeros(256, dtype=np.uint8)

    for s in range(N_SYMBOLS):
        l = int(huff_lens[s])
        msb = next_code[l]
        next_code[l] += 1
        lsb = reverse_bits(msb, l)
        lsb_codes[s] = lsb
        step = 1 << l
        for idx in range(lsb, 256, step):
            lut_sym[idx] = s
            lut_len[idx] = l

    assert np.all(lut_len >= 1) and np.all(lut_len <= MAX_HUFF_LEN)
    return lsb_codes, lens_arr, lut_sym, lut_len


def encode_fp8_chunk(
    raw_u8: np.ndarray,
    lsb_codes: np.ndarray,
    lens_arr: np.ndarray,
) -> tuple[bytes, bytes, np.ndarray]:
    """Vectorized pure-NumPy DFloat11 encoder for a batch of FP8 E4M3 rows `[R, 128]`.

    Returns:
      - sm_bytes:      `R * 64` bytes (2 packed 4-bit sign+mantissa values per byte)
      - exp_bytes:     concatenated byte-aligned LSB-first Huffman bitstreams
      - row_len_bytes: `[R]` uint8 byte length of each row in `exp_bytes`
    """
    assert raw_u8.ndim == 2 and raw_u8.shape[1] == HEAD_DIM and raw_u8.dtype == np.uint8
    R = raw_u8.shape[0]
    if R == 0:
        return b"", b"", np.zeros(0, dtype=np.uint8)

    # Process in L2-friendly 8192-row blocks so scatter stays hot in CPU cache
    sub_block = 8192
    if R > sub_block:
        sm_parts: list[bytes] = []
        exp_parts: list[bytes] = []
        len_parts: list[np.ndarray] = []
        for s0 in range(0, R, sub_block):
            sm_b, exp_b, rlen = encode_fp8_chunk(raw_u8[s0 : s0 + sub_block], lsb_codes, lens_arr)
            sm_parts.append(sm_b)
            exp_parts.append(exp_b)
            len_parts.append(rlen)
        return b"".join(sm_parts), b"".join(exp_parts), np.concatenate(len_parts)

    # 1) Sign + 3-bit mantissa -> 4 bits, packed 2/byte (64 B/row)
    sm4 = ((raw_u8 & np.uint8(0x80)) >> np.uint8(4)) | (raw_u8 & np.uint8(0x07))
    sm_packed = sm4[:, 0::2] | (sm4[:, 1::2] << np.uint8(4))
    sm_bytes = np.ascontiguousarray(sm_packed, dtype=np.uint8).tobytes()

    # 2) 4-bit exponent -> LSB-first canonical Huffman bitstream
    exp4 = (raw_u8 >> np.uint8(3)) & np.uint8(0x0F)
    codes = lsb_codes[exp4]               # [R, 128] uint16
    lens = lens_arr[exp4].astype(np.uint16)  # [R, 128] uint16

    cum_bits = np.cumsum(lens, axis=1, dtype=np.uint16)
    bit_pos = cum_bits - lens             # [R, 128] uint16, max < 1024
    total_bits = cum_bits[:, -1]          # [R] uint16, max <= 1024
    row_len_bytes = ((total_bits + np.uint16(7)) >> np.uint16(3)).astype(np.uint8)

    byte_idx = (bit_pos >> np.uint16(3)).astype(np.int32)
    bit_off = bit_pos & np.uint16(7)
    shifted = codes << bit_off            # [R, 128] uint16 (<= 8b code shifted by <=7 -> fits in 15b)
    lo = (shifted & np.uint16(0xFF)).astype(np.uint8)
    hi = (shifted >> np.uint16(8)).astype(np.uint8)

    # Scratch buffer: width 130 (>= 128 + 2 guard bytes for `idx + 1` on last byte)
    W = HEAD_DIM + 2
    buf = np.zeros((R, W), dtype=np.uint8)
    flat = buf.ravel()
    row_base = np.arange(R, dtype=np.int32) * W

    for c in range(HEAD_DIM):
        idx = row_base + byte_idx[:, c]
        flat[idx] |= lo[:, c]
        flat[idx + 1] |= hi[:, c]

    # Strip per-row trailing unused bytes in one vectorized C-speed boolean mask
    col_grid = np.arange(HEAD_DIM, dtype=np.uint8)[None, :]
    mask = col_grid < row_len_bytes[:, None]
    exp_bytes = buf[:, :HEAD_DIM][mask].tobytes()
    return sm_bytes, exp_bytes, row_len_bytes


def decode_df11_rows_py(
    sm_bytes: bytes | memoryview,
    exp_bytes: bytes | memoryview,
    sb_byte_off: np.ndarray,
    row_len_bytes: np.ndarray,
    lut_sym: np.ndarray,
    lut_len: np.ndarray,
    row_ids: Sequence[int],
) -> np.ndarray:
    """Reference Python decoder mirroring C++ `decode_df11_row_to_fp8` (4-at-a-time 64-bit LSB refill)."""
    sm_mv = memoryview(sm_bytes)
    exp_padded = bytes(exp_bytes) + (b"\x00" * EXP_TAIL_PAD)
    lut_sym_list = lut_sym.tolist()
    lut_len_list = lut_len.tolist()
    sm4_base = [(0x80 | (x & 7)) if (x & 8) else (x & 7) for x in range(16)]

    out = np.empty((len(row_ids), HEAD_DIM), dtype=np.uint8)
    unpack_u64 = struct.Struct("<Q").unpack_from

    for out_i, r in enumerate(row_ids):
        r = int(r)
        sb = r >> 4
        base_r = sb << 4
        byte_off = int(sb_byte_off[sb]) + int(row_len_bytes[base_r:r].sum())
        sm_off = r * SM_ROW_BYTES
        p = byte_off
        bit_off = 0
        row_out = bytearray(HEAD_DIM)
        for j in range(32):
            w = unpack_u64(exp_padded, p)[0] >> bit_off
            idx0 = w & 0xFF
            l0 = lut_len_list[idx0]
            e0 = lut_sym_list[idx0] << 3
            w >>= l0

            idx1 = w & 0xFF
            l1 = lut_len_list[idx1]
            e1 = lut_sym_list[idx1] << 3
            w >>= l1

            idx2 = w & 0xFF
            l2 = lut_len_list[idx2]
            e2 = lut_sym_list[idx2] << 3
            w >>= l2

            idx3 = w & 0xFF
            l3 = lut_len_list[idx3]
            e3 = lut_sym_list[idx3] << 3

            bit_off += l0 + l1 + l2 + l3
            p += bit_off >> 3
            bit_off &= 7

            sm0 = sm_mv[sm_off + 2 * j]
            sm1 = sm_mv[sm_off + 2 * j + 1]
            o = 4 * j
            row_out[o + 0] = sm4_base[sm0 & 0x0F] | e0
            row_out[o + 1] = sm4_base[sm0 >> 4] | e1
            row_out[o + 2] = sm4_base[sm1 & 0x0F] | e2
            row_out[o + 3] = sm4_base[sm1 >> 4] | e3

        out[out_i] = np.frombuffer(row_out, dtype=np.uint8)
    return out


def pack_header(
    n_shards: int,
    shard_rows: int,
    total_rows: int,
    n_superblocks: int,
    eos_token_id: int,
    weight_scale: float,
    multipliers: Sequence[int],
    head_sizes: Sequence[int],
    head_offsets: Sequence[int],
    huff_lens: Sequence[int],
    sm_data_offset: int,
    sm_data_bytes: int,
    sb_off_offset: int,
    sb_off_bytes: int,
    row_len_offset: int,
    row_len_bytes: int,
    exp_stream_offset: int,
    exp_stream_bytes: int,
    exp_stream_padded_bytes: int,
) -> bytes:
    pre = struct.pack(
        HDR_PRE_CRC_FMT,
        MAGIC,
        VERSION,
        0,
        HEAD_DIM,
        n_shards,
        shard_rows,
        total_rows,
        n_superblocks,
        int(eos_token_id),
        float(weight_scale),
        *(int(x) for x in multipliers),
        *(int(x) for x in head_sizes),
        *(int(x) for x in head_offsets),
        *(int(x) for x in huff_lens),
        sm_data_offset,
        sm_data_bytes,
        sb_off_offset,
        sb_off_bytes,
        row_len_offset,
        row_len_bytes,
        exp_stream_offset,
        exp_stream_bytes,
        exp_stream_padded_bytes,
    )
    crc = fnv1a_64(pre)
    hdr = pre + struct.pack("<Q80s", crc, b"\x00" * 80)
    assert len(hdr) == HDR_SIZE
    return hdr


def read_safetensors_ple_meta(safetensors_path: Path) -> tuple[int, float, int, int, list[tuple[int, int]]]:
    """Reads safetensors header and locates all PLE FP8 shards + weight_scale.
    Returns (data_base, weight_scale, n_shards, shard_rows, shard_locs[(file_off, n_bytes)]).
    """
    with safetensors_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        weight_scale = 1.0
        ws_key = PLE_KEY_PREFIX + "weight_scale"
        if ws_key in hdr:
            ws_meta = hdr[ws_key]
            f.seek(data_base + ws_meta["data_offsets"][0])
            if ws_meta["dtype"] == "F32":
                weight_scale = struct.unpack("<f", f.read(4))[0]
            elif ws_meta["dtype"] == "BF16":
                u16 = struct.unpack("<H", f.read(2))[0]
                weight_scale = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]

    shard_locs: list[tuple[int, int]] = []
    shard_rows = 0
    s = 0
    while True:
        key = f"{PLE_KEY_PREFIX}shard_{s}.weight"
        if key not in hdr:
            break
        m = hdr[key]
        if m["dtype"] != "F8_E4M3" or len(m["shape"]) != 2 or m["shape"][1] != HEAD_DIM:
            raise ValueError(f"Unexpected shard dtype/shape for {key}: {m}")
        rows = int(m["shape"][0])
        if s == 0:
            shard_rows = rows
        elif rows != shard_rows:
            raise ValueError(f"Mismatched shard row count in {key}: {rows} != {shard_rows}")
        b0, b1 = m["data_offsets"]
        shard_locs.append((data_base + b0, b1 - b0))
        s += 1

    if not shard_locs:
        raise ValueError(f"No PLE shards found in {safetensors_path}")
    return data_base, weight_scale, len(shard_locs), shard_rows, shard_locs


def read_ple_params_from_optc(optc_path: Path) -> dict:
    with optc_path.open("rb") as rf:
        magic, _v, _f, _nt, _do, m_off, m_bytes, _r = struct.unpack("<8sIIQQQQQ", rf.read(56))
        if magic not in (b"OPTCv001", b"JANEv001"):
            raise ValueError(f"Unexpected container magic {magic!r} in {optc_path}")
        rf.seek(m_off)
        meta = json.loads(rf.read(m_bytes).decode("utf-8"))
    return meta.get("ple_params", {})


def _hist_shard_worker(args: tuple[str, int, int, int]) -> np.ndarray:
    path_str, file_off, n_bytes, sample_step = args
    counts = np.zeros(N_SYMBOLS, dtype=np.int64)
    chunk_rows = 65536
    row_stride = HEAD_DIM
    total_rows = n_bytes // row_stride
    with open(path_str, "rb") as f:
        if sample_step <= 1:
            f.seek(file_off)
            rem = total_rows
            while rem > 0:
                take = min(chunk_rows, rem)
                raw = np.frombuffer(f.read(take * row_stride), dtype=np.uint8)
                exp4 = (raw >> np.uint8(3)) & np.uint8(0x0F)
                counts += np.bincount(exp4, minlength=N_SYMBOLS)
                rem -= take
        else:
            for r in range(0, total_rows, chunk_rows * sample_step):
                take = min(chunk_rows, total_rows - r)
                f.seek(file_off + r * row_stride)
                raw = np.frombuffer(f.read(take * row_stride), dtype=np.uint8)
                exp4 = (raw >> np.uint8(3)) & np.uint8(0x0F)
                counts += np.bincount(exp4, minlength=N_SYMBOLS)
    return counts


def _encode_shard_worker(
    args: tuple[str, int, int, int, list[int]],
) -> tuple[int, bytes, bytes, np.ndarray]:
    shard_idx_path, shard_idx, file_off, n_bytes, huff_lens = args
    lsb_codes, lens_arr, _, _ = build_canonical_tables(huff_lens)
    total_rows = n_bytes // HEAD_DIM
    chunk_rows = 65536
    sm_parts: list[bytes] = []
    exp_parts: list[bytes] = []
    len_parts: list[np.ndarray] = []

    with open(shard_idx_path, "rb") as f:
        f.seek(file_off)
        rem = total_rows
        while rem > 0:
            take = min(chunk_rows, rem)
            raw = np.frombuffer(f.read(take * HEAD_DIM), dtype=np.uint8).reshape(take, HEAD_DIM)
            sm_b, exp_b, rlen = encode_fp8_chunk(raw, lsb_codes, lens_arr)
            sm_parts.append(sm_b)
            exp_parts.append(exp_b)
            len_parts.append(rlen)
            rem -= take

    return shard_idx, b"".join(sm_parts), b"".join(exp_parts), np.concatenate(len_parts)


def write_df11_from_arrays(
    out_path: Path,
    raw_u8: np.ndarray,
    n_shards: int,
    shard_rows: int,
    weight_scale: float = 1.0,
    eos_token_id: int = DEFAULT_EOS,
    multipliers: Sequence[int] | None = None,
    head_sizes: Sequence[int] | None = None,
    head_offsets: Sequence[int] | None = None,
    huff_lens: Sequence[int] | None = None,
) -> dict:
    """Encodes an in-memory `[total_rows, 128]` uint8 FP8 array directly into an `OPDF11v1` file."""
    total_rows = int(raw_u8.shape[0])
    assert raw_u8.shape == (total_rows, HEAD_DIM) and raw_u8.dtype == np.uint8
    assert total_rows == n_shards * shard_rows

    exp4 = (raw_u8 >> np.uint8(3)) & np.uint8(0x0F)
    counts = np.bincount(exp4.ravel(), minlength=N_SYMBOLS)
    if huff_lens is None:
        huff_lens = build_length_limited_huffman_lengths(counts.tolist())
    lsb_codes, lens_arr, lut_sym, lut_len = build_canonical_tables(huff_lens)

    sm_bytes, exp_bytes, row_lens = encode_fp8_chunk(raw_u8, lsb_codes, lens_arr)

    n_sb = (total_rows + SUPERBLOCK_ROWS - 1) // SUPERBLOCK_ROWS
    padded_len = n_sb * SUPERBLOCK_ROWS
    rl_pad = np.zeros(padded_len, dtype=np.uint64)
    rl_pad[:total_rows] = row_lens
    sb_sums = rl_pad.reshape(n_sb, SUPERBLOCK_ROWS).sum(axis=1, dtype=np.uint64)
    sb_byte_off = np.zeros(n_sb, dtype=np.uint64)
    if n_sb > 1:
        sb_byte_off[1:] = np.cumsum(sb_sums[:-1], dtype=np.uint64)
    assert int(sb_sums.sum()) == len(exp_bytes)

    sm_data_offset = align_up(HDR_SIZE, ALIGN)
    sm_data_bytes = len(sm_bytes)
    sb_off_offset = align_up(sm_data_offset + sm_data_bytes, ALIGN)
    sb_off_bytes = n_sb * 8
    row_len_offset = align_up(sb_off_offset + sb_off_bytes, ALIGN)
    row_len_bytes_sz = total_rows
    exp_stream_offset = align_up(row_len_offset + row_len_bytes_sz, ALIGN)
    exp_stream_bytes = len(exp_bytes)
    exp_stream_padded_bytes = exp_stream_bytes + EXP_TAIL_PAD

    mult = list(multipliers) if multipliers is not None else [0, 0, 0]
    hsizes = list(head_sizes) if head_sizes is not None else [0] * N_HEADS
    hoffs = list(head_offsets) if head_offsets is not None else [0] * N_HEADS

    hdr = pack_header(
        n_shards=n_shards,
        shard_rows=shard_rows,
        total_rows=total_rows,
        n_superblocks=n_sb,
        eos_token_id=eos_token_id,
        weight_scale=weight_scale,
        multipliers=mult,
        head_sizes=hsizes,
        head_offsets=hoffs,
        huff_lens=huff_lens,
        sm_data_offset=sm_data_offset,
        sm_data_bytes=sm_data_bytes,
        sb_off_offset=sb_off_offset,
        sb_off_bytes=sb_off_bytes,
        row_len_offset=row_len_offset,
        row_len_bytes=row_len_bytes_sz,
        exp_stream_offset=exp_stream_offset,
        exp_stream_bytes=exp_stream_bytes,
        exp_stream_padded_bytes=exp_stream_padded_bytes,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        f.seek(sm_data_offset)
        f.write(sm_bytes)
        f.seek(sb_off_offset)
        f.write(sb_byte_off.tobytes())
        f.seek(row_len_offset)
        f.write(row_lens.tobytes())
        f.seek(exp_stream_offset)
        f.write(exp_bytes)
        f.write(b"\x00" * EXP_TAIL_PAD)

    total_payload_bytes = sm_data_bytes + sb_off_bytes + row_len_bytes_sz + exp_stream_padded_bytes
    raw_bytes = total_rows * HEAD_DIM
    return {
        "counts": counts.tolist(),
        "huff_lens": list(huff_lens),
        "raw_bytes": raw_bytes,
        "sm_bytes": sm_data_bytes,
        "index_bytes": sb_off_bytes + row_len_bytes_sz,
        "exp_bytes": exp_stream_bytes,
        "total_payload_bytes": total_payload_bytes,
        "bpw_data": 8.0 * (sm_data_bytes + exp_stream_bytes) / raw_bytes,
        "bpw_total": 8.0 * total_payload_bytes / raw_bytes,
        "lut_sym": lut_sym,
        "lut_len": lut_len,
        "sb_byte_off": sb_byte_off,
        "row_lens": row_lens,
        "sm_buf": sm_bytes,
        "exp_buf": exp_bytes,
    }


def encode_safetensors_to_df11(
    input_path: Path,
    output_path: Path,
    optc_path: Path | None = None,
    workers: int = 8,
    hist_sample_step: int = 1,
) -> dict:
    t0 = time.perf_counter()
    _, weight_scale, n_shards, shard_rows, shard_locs = read_safetensors_ple_meta(input_path)
    total_rows = n_shards * shard_rows
    n_sb = (total_rows + SUPERBLOCK_ROWS - 1) // SUPERBLOCK_ROWS

    multipliers = [0, 0, 0]
    head_sizes = [0] * N_HEADS
    head_offsets = [0] * N_HEADS
    eos_token_id = DEFAULT_EOS
    if optc_path is not None:
        pp = read_ple_params_from_optc(optc_path)
        if pp:
            multipliers = list(pp.get("multipliers", multipliers))
            head_sizes = list(pp.get("head_sizes", head_sizes))
            head_offsets = list(pp.get("head_offsets", head_offsets))
            eos_token_id = int(pp.get("eos_token_id", eos_token_id))

    print(
        f"[DF11] Input: {input_path} | shards={n_shards} x {shard_rows:,} rows = {total_rows:,} rows "
        f"({total_rows * HEAD_DIM / (1024**3):.2f} GiB raw FP8) | weight_scale={weight_scale:.6f}"
    )

    # Pass 1: Global 4-bit exponent histogram across all 128 shards
    t_h0 = time.perf_counter()
    counts = np.zeros(N_SYMBOLS, dtype=np.int64)
    hist_jobs = [(str(input_path), off, nb, hist_sample_step) for off, nb in shard_locs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for c in ex.map(_hist_shard_worker, hist_jobs):
            counts += c
    t_h1 = time.perf_counter()

    tot_syms = int(counts.sum())
    probs = counts / max(tot_syms, 1)
    entropy = -sum(float(p) * math.log2(float(p)) for p in probs if p > 0)
    huff_lens = build_length_limited_huffman_lengths(counts.tolist())
    avg_exp_bits = sum(float(probs[s]) * huff_lens[s] for s in range(N_SYMBOLS))
    print(
        f"[DF11] Histogram ({t_h1 - t_h0:.1f}s): exp4 H={entropy:.4f} b | "
        f"canonical(<=8b) avg={avg_exp_bits:.4f} b (+{avg_exp_bits - entropy:.4f} b) | "
        f"lens={huff_lens}"
    )

    # Pre-compute fixed offsets before streaming shards out
    sm_data_offset = align_up(HDR_SIZE, ALIGN)
    sm_data_bytes = total_rows * SM_ROW_BYTES
    sb_off_offset = align_up(sm_data_offset + sm_data_bytes, ALIGN)
    sb_off_bytes = n_sb * 8
    row_len_offset = align_up(sb_off_offset + sb_off_bytes, ALIGN)
    row_len_bytes_sz = total_rows
    exp_stream_offset = align_up(row_len_offset + row_len_bytes_sz, ALIGN)

    all_row_lens = np.empty(total_rows, dtype=np.uint8)
    sb_byte_off = np.empty(n_sb, dtype=np.uint64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t_e0 = time.perf_counter()
    cur_exp_off = 0
    row_cursor = 0
    sb_cursor = 0
    sb_acc = 0

    with output_path.open("wb") as fout:
        # Reserve header + fixed sections
        fout.write(b"\x00" * HDR_SIZE)

        # Bounded in-flight shard encoding (keeps peak RAM < 2 GiB!)
        max_inflight = max(workers, 1)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            inflight: dict[int, concurrent.futures.Future] = {}
            next_submit = 0
            next_write = 0

            while next_write < n_shards:
                while next_submit < n_shards and len(inflight) < max_inflight:
                    off, nb = shard_locs[next_submit]
                    inflight[next_submit] = ex.submit(
                        _encode_shard_worker, (str(input_path), next_submit, off, nb, huff_lens)
                    )
                    next_submit += 1

                fut = inflight.pop(next_write)
                s_idx, sm_b, exp_b, rlens = fut.result()
                assert s_idx == next_write and len(rlens) == shard_rows

                # Write sm_data slice
                fout.seek(sm_data_offset + s_idx * shard_rows * SM_ROW_BYTES)
                fout.write(sm_b)

                # Write exp_stream slice
                fout.seek(exp_stream_offset + cur_exp_off)
                fout.write(exp_b)

                # Update row_len_bytes & superblock offsets
                all_row_lens[row_cursor : row_cursor + shard_rows] = rlens
                # Incremental superblock byte offset tracking across shard boundaries
                rem_rows = shard_rows
                pos = 0
                while rem_rows > 0:
                    in_sb = row_cursor & (SUPERBLOCK_ROWS - 1)
                    if in_sb == 0:
                        sb_byte_off[sb_cursor] = cur_exp_off + sb_acc
                        sb_cursor += 1
                    take = min(SUPERBLOCK_ROWS - in_sb, rem_rows)
                    sb_acc += int(rlens[pos : pos + take].astype(np.uint64).sum())
                    row_cursor += take
                    pos += take
                    rem_rows -= take

                assert sb_acc == len(exp_b)
                cur_exp_off += len(exp_b)
                sb_acc = 0

                if (next_write + 1) % 16 == 0 or next_write + 1 == n_shards:
                    elapsed = time.perf_counter() - t_e0
                    raw_done = (next_write + 1) * shard_rows * HEAD_DIM
                    mb_s = (raw_done / (1024**2)) / max(elapsed, 1e-6)
                    print(
                        f"  shard {next_write + 1:3d}/{n_shards} | "
                        f"exp={cur_exp_off / (1024**3):.2f} GiB | {mb_s:.0f} MB/s raw"
                    )
                next_write += 1

        assert sb_cursor == n_sb
        exp_stream_bytes = cur_exp_off
        exp_stream_padded_bytes = exp_stream_bytes + EXP_TAIL_PAD

        # Tail pad after exp_stream
        fout.seek(exp_stream_offset + exp_stream_bytes)
        fout.write(b"\x00" * EXP_TAIL_PAD)

        # Write superblock index & row lengths
        fout.seek(sb_off_offset)
        fout.write(sb_byte_off.tobytes())
        fout.seek(row_len_offset)
        fout.write(all_row_lens.tobytes())

        # Finalize header
        hdr = pack_header(
            n_shards=n_shards,
            shard_rows=shard_rows,
            total_rows=total_rows,
            n_superblocks=n_sb,
            eos_token_id=eos_token_id,
            weight_scale=weight_scale,
            multipliers=multipliers,
            head_sizes=head_sizes,
            head_offsets=head_offsets,
            huff_lens=huff_lens,
            sm_data_offset=sm_data_offset,
            sm_data_bytes=sm_data_bytes,
            sb_off_offset=sb_off_offset,
            sb_off_bytes=sb_off_bytes,
            row_len_offset=row_len_offset,
            row_len_bytes=row_len_bytes_sz,
            exp_stream_offset=exp_stream_offset,
            exp_stream_bytes=exp_stream_bytes,
            exp_stream_padded_bytes=exp_stream_padded_bytes,
        )
        fout.seek(0)
        fout.write(hdr)

    total_time = time.perf_counter() - t0
    raw_bytes = total_rows * HEAD_DIM
    total_payload = sm_data_bytes + sb_off_bytes + row_len_bytes_sz + exp_stream_padded_bytes
    bpw_total = 8.0 * total_payload / raw_bytes
    print(
        f"[DF11] DONE in {total_time:.1f}s -> {output_path} | "
        f"raw={raw_bytes / (1024**3):.2f} GiB -> payload={total_payload / (1024**3):.2f} GiB "
        f"({bpw_total:.3f} bpw incl. 1.5 B/row index, saved {(raw_bytes - total_payload) / (1024**3):.2f} GiB)"
    )
    return {
        "raw_bytes": raw_bytes,
        "total_payload_bytes": total_payload,
        "bpw_total": bpw_total,
        "elapsed_s": total_time,
    }


def run_synthetic_self_test() -> None:
    print("=== [Self-Test 1] Synthetic bit-exact roundtrip (edge cases + skewed + uniform) ===")
    rng = np.random.default_rng(12345)

    # Case A: All 256 FP8 byte values + skewed realistic exponent distribution
    n_rows = 4096 + 7  # non-multiple of 16 to test tail superblock!
    probs = np.array([
        0.001, 0.001, 0.002, 0.002, 0.003, 0.005, 0.008, 0.015,
        0.030, 0.060, 0.125, 0.228, 0.321, 0.187, 0.010, 0.002,
    ])
    probs /= probs.sum()
    exps = rng.choice(16, size=(n_rows, HEAD_DIM), p=probs).astype(np.uint8)
    signs = rng.integers(0, 2, size=(n_rows, HEAD_DIM), dtype=np.uint8)
    mans = rng.integers(0, 8, size=(n_rows, HEAD_DIM), dtype=np.uint8)
    raw = (signs << 7) | (exps << 3) | mans
    # Embed ALL 256 byte values explicitly in first two rows
    raw[0, :] = np.arange(0, 128, dtype=np.uint8)
    raw[1, :] = np.arange(128, 256, dtype=np.uint8)

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "synth.ple-df11"
        info = write_df11_from_arrays(out_p, raw, n_shards=1, shard_rows=n_rows, weight_scale=0.125)

        # Verify file header CRC & roundtrip read
        with out_p.open("rb") as f:
            hdr_bytes = f.read(HDR_SIZE)
        unpacked = struct.unpack(HDR_FMT, hdr_bytes)
        assert unpacked[0] == MAGIC
        assert unpacked[-2] == fnv1a_64(hdr_bytes[:424])

        # Decode every single row and check 0-byte mismatch
        decoded = decode_df11_rows_py(
            info["sm_buf"],
            info["exp_buf"],
            info["sb_byte_off"],
            info["row_lens"],
            info["lut_sym"],
            info["lut_len"],
            range(n_rows),
        )
        mismatches = int(np.count_nonzero(decoded != raw))
        assert mismatches == 0, f"Synthetic roundtrip had {mismatches} byte mismatches!"
        print(
            f"  [PASS] Skewed ({n_rows} rows, all 256 FP8 bytes): 0 mismatches | "
            f"data={info['bpw_data']:.3f} bpw | total={info['bpw_total']:.3f} bpw | lens={info['huff_lens']}"
        )

    # Case B: Extreme degenerate distribution (1 single exponent symbol 100% of the time -> max len=8 symbols exist)
    raw_deg = np.full((64, HEAD_DIM), (12 << 3) | 5, dtype=np.uint8)
    raw_deg[63, 127] = 0xFF  # single NaN byte with exp=15
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "deg.ple-df11"
        info = write_df11_from_arrays(out_p, raw_deg, n_shards=1, shard_rows=64)
        decoded = decode_df11_rows_py(
            info["sm_buf"],
            info["exp_buf"],
            info["sb_byte_off"],
            info["row_lens"],
            info["lut_sym"],
            info["lut_len"],
            range(64),
        )
        assert int(np.count_nonzero(decoded != raw_deg)) == 0
        print(
            f"  [PASS] Degenerate (99.99% single exp + 0xFF): 0 mismatches | "
            f"data={info['bpw_data']:.3f} bpw | lens={info['huff_lens']}"
        )

    # Case C: Completely uniform random FP8 (worst-case 4.000 bpw exponents -> 8.000 bpw data)
    raw_uni = rng.integers(0, 256, size=(256, HEAD_DIM), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "uni.ple-df11"
        info = write_df11_from_arrays(out_p, raw_uni, n_shards=1, shard_rows=256)
        decoded = decode_df11_rows_py(
            info["sm_buf"],
            info["exp_buf"],
            info["sb_byte_off"],
            info["row_lens"],
            info["lut_sym"],
            info["lut_len"],
            range(256),
        )
        assert int(np.count_nonzero(decoded != raw_uni)) == 0
        print(
            f"  [PASS] Uniform random (256 rows): 0 mismatches | "
            f"data={info['bpw_data']:.3f} bpw | lens={info['huff_lens']}"
        )

    # Case D: Multi-shard with shard_rows not divisible by 16 (mirrors real 1,250,028 % 16 == 12)
    n_sh, sh_r = 3, 100
    raw_ms = rng.integers(0, 256, size=(n_sh * sh_r, HEAD_DIM), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "multishard.ple-df11"
        info = write_df11_from_arrays(out_p, raw_ms, n_shards=n_sh, shard_rows=sh_r)
        decoded = decode_df11_rows_py(
            info["sm_buf"],
            info["exp_buf"],
            info["sb_byte_off"],
            info["row_lens"],
            info["lut_sym"],
            info["lut_len"],
            range(n_sh * sh_r),
        )
        assert int(np.count_nonzero(decoded != raw_ms)) == 0
        print(f"  [PASS] Multi-shard ({n_sh} x {sh_r} rows, shard_rows%16={sh_r % 16}): 0 mismatches")

    # Case E: Dual-magic container metadata reading (OPTCv001 & JANEv001)
    with tempfile.TemporaryDirectory() as td:
        sample_ple = {"eos_token_id": DEFAULT_EOS, "multipliers": [1, 2, 3]}
        meta_b = json.dumps({"ple_params": sample_ple}, separators=(",", ":")).encode("utf-8")
        for mgc in (b"OPTCv001", b"JANEv001"):
            p = Path(td) / f"meta_{mgc.decode('ascii')}.jane"
            hdr = struct.pack("<8sIIQQQQQ", mgc, 1, 0, 256, 256, 256, len(meta_b), 256 + len(meta_b))
            p.write_bytes(hdr + b"\x00" * (256 - len(hdr)) + meta_b)
            got = read_ple_params_from_optc(p)
            assert got == sample_ple, f"Dual-magic read mismatch for {mgc!r}: {got}"
        p_bad = Path(td) / "meta_bad.jane"
        hdr_bad = struct.pack("<8sIIQQQQQ", b"BADMAGIC", 1, 0, 256, 256, 256, len(meta_b), 256 + len(meta_b))
        p_bad.write_bytes(hdr_bad + b"\x00" * (256 - len(hdr_bad)) + meta_b)
        rejected = False
        try:
            read_ple_params_from_optc(p_bad)
        except ValueError:
            rejected = True
        assert rejected, "Invalid magic was not rejected by read_ple_params_from_optc"
        print("  [PASS] Dual-magic container reader (OPTCv001 + JANEv001 accepted, invalid rejected)")


def run_shard0_test(safetensors_path: Path, n_rows: int = 100_000, verify_rows: int = 2000) -> None:
    print(f"=== [Self-Test 2] Real Qwen4 PLE shard_0 ({n_rows:,} rows) from {safetensors_path} ===")
    _, weight_scale, n_shards, shard_rows, shard_locs = read_safetensors_ple_meta(safetensors_path)
    take = min(n_rows, shard_rows)
    off0, _ = shard_locs[0]

    t0 = time.perf_counter()
    with safetensors_path.open("rb") as f:
        f.seek(off0)
        raw = np.frombuffer(f.read(take * HEAD_DIM), dtype=np.uint8).reshape(take, HEAD_DIM)
    t_read = time.perf_counter() - t0

    exp4 = (raw >> np.uint8(3)) & np.uint8(0x0F)
    counts = np.bincount(exp4.ravel(), minlength=N_SYMBOLS)
    probs = counts / counts.sum()
    entropy = -sum(float(p) * math.log2(float(p)) for p in probs if p > 0)
    huff_lens = build_length_limited_huffman_lengths(counts.tolist())
    avg_code_len = sum(float(probs[s]) * huff_lens[s] for s in range(N_SYMBOLS))

    t1 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "shard0_test.ple-df11"
        info = write_df11_from_arrays(
            out_p, raw, n_shards=1, shard_rows=take, weight_scale=weight_scale, huff_lens=huff_lens
        )
    t_enc = time.perf_counter() - t1

    # Verify exact bit-for-bit decode on first 1000 + last 500 + 500 random rows
    rng = np.random.default_rng(7)
    check_ids = sorted(
        set(list(range(min(1000, take))) + list(range(max(0, take - 500), take)) + rng.integers(0, take, size=500).tolist())
    )
    decoded = decode_df11_rows_py(
        info["sm_buf"],
        info["exp_buf"],
        info["sb_byte_off"],
        info["row_lens"],
        info["lut_sym"],
        info["lut_len"],
        check_ids,
    )
    mismatches = int(np.count_nonzero(decoded != raw[check_ids]))
    assert mismatches == 0, f"Shard 0 roundtrip FAILED with {mismatches} byte mismatches!"

    # Project full 128-shard size
    full_rows = n_shards * shard_rows
    full_raw_gib = (full_rows * HEAD_DIM) / (1024**3)
    proj_total_gib = full_raw_gib * (info["bpw_total"] / 8.0)
    enc_mbs = (take * HEAD_DIM / (1024**2)) / max(t_enc, 1e-6)

    print(f"  Read {take:,} rows ({take * HEAD_DIM / (1024**2):.1f} MiB) in {t_read:.2f}s | Encode: {enc_mbs:.1f} MB/s (1 core)")
    print(f"  weight_scale={weight_scale:.6f} | shards={n_shards} x {shard_rows:,} = {full_rows:,} rows ({full_raw_gib:.2f} GiB)")
    print(f"  4-bit exp entropy      = {entropy:.4f} bits")
    print(f"  Canonical (<=8b) avg   = {avg_code_len:.4f} bits (+{avg_code_len - entropy:.4f} b vs H)")
    print(f"  Huffman code lengths   = {huff_lens}")
    print(f"  Byte-aligned data bpw  = {info['bpw_data']:.4f} bpw (4.000 sm + {info['bpw_data'] - 4.0:.4f} exp)")
    print(f"  Total bpw (incl. idx)  = {info['bpw_total']:.4f} bpw (ratio={8.0 / info['bpw_total']:.4f}x)")
    print(f"  Projected full 128-sh  = {proj_total_gib:.2f} GiB (saves {full_raw_gib - proj_total_gib:.2f} GiB vs {full_raw_gib:.2f} GiB raw FP8!)")
    print(f"  [PASS] Bit-exact roundtrip verified on {len(check_ids):,} rows: 0 byte mismatches!")


def main() -> None:
    ap = argparse.ArgumentParser(description="DFloat11 Lossless FP8 PLE Encoder (OPDF11v1)")
    ap.add_argument("--input", type=Path, help="Input PLE safetensors path")
    ap.add_argument("--output", type=Path, help="Output .ple-df11 binary path")
    ap.add_argument("--optc", type=Path, default=None, help="Optional .optc file to embed PleHashParams")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8), help="Parallel worker processes")
    ap.add_argument("--hist-sample-step", type=int, default=1, help="Shard row stride for histogram pass (1=exact)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic bit-exact roundtrip self-tests")
    ap.add_argument("--test-shard0", type=Path, default=None, help="Run bit-exact roundtrip on first 100K rows of shard 0")
    ap.add_argument("--shard0-rows", type=int, default=100_000, help="Number of shard_0 rows to test")
    args = ap.parse_args()

    if args.self_test:
        run_synthetic_self_test()
    if args.test_shard0 is not None:
        run_shard0_test(args.test_shard0, n_rows=args.shard0_rows)
    if args.input is not None:
        if args.output is None:
            ap.error("--output is required when --input is specified")
        encode_safetensors_to_df11(
            input_path=args.input,
            output_path=args.output,
            optc_path=args.optc,
            workers=args.workers,
            hist_sample_step=args.hist_sample_step,
        )
    if not args.self_test and args.test_shard0 is None and args.input is None:
        ap.print_help()


if __name__ == "__main__":
    main()
