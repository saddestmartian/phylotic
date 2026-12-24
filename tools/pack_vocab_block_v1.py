#!/usr/bin/env python3
"""Track A Rank 6 (`A7`): `vocab-block-v1` Offline BF16 `embed_tokens` Codec & Inspector.

Lossless, 0-bit exact BF16 compression for `embed_tokens.weight`:
  - `sm8[V, H]`           (uint8)  : sign bit (bit 7) + mantissa (bits 0..6) = 1.00 B/elem
  - `exp_stream`          (uint8)  : LSB-first canonical Package-Merge Huffman (L <= 11) of exp8,
                                     partitioned into byte-aligned 64-elem chunks
  - `row_byte_off[V + 1]` (uint32) : row byte offset into `exp_stream`
  - `chunk_rel_byte[V, H//64]` (uint16) : per-64-elem chunk byte offset relative to row start
  - `dec_lut[2048]`       (uint16) : single-lookup `(len << 8) | exp8` table

Matches `kernels/vocab_block_v1.cuh` bit-for-bit!
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import numpy as np

CHUNK_ELEMS = 64
MAX_CODE_LEN = 11
LUT_SIZE = 1 << MAX_CODE_LEN


def bit_reverse(x: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def build_canonical_huffman_l11(hist: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Package-Merge length-limited canonical Huffman (max_len <= 11) matching C++."""
    enc_code = np.zeros(256, dtype=np.uint16)
    enc_len = np.zeros(256, dtype=np.uint8)
    dec_lut = np.zeros(LUT_SIZE, dtype=np.uint16)

    syms = [s for s in range(256) if int(hist[s]) > 0]
    if not syms:
        enc_len[0] = 1
        dec_lut[:] = (1 << 8) | 0
        return enc_code, enc_len, dec_lut
    if len(syms) == 1:
        s = syms[0]
        enc_len[s] = 1
        dec_lut[:] = (1 << 8) | s
        return enc_code, enc_len, dec_lut

    syms.sort(key=lambda s: (int(hist[s]), s))
    n = len(syms)
    prev_pkgs: List[Tuple[int, List[int]]] = []
    for lvl in range(MAX_CODE_LEN):
        cur: List[Tuple[int, List[int]]] = [(int(hist[syms[i]]), [i]) for i in range(n)]
        cur.extend(prev_pkgs)
        cur.sort(key=lambda item: item[0])
        if lvl + 1 == MAX_CODE_LEN:
            lens = [0] * n
            for _, leaves in cur[: 2 * n - 2]:
                for leaf in leaves:
                    lens[leaf] += 1
            for i in range(n):
                enc_len[syms[i]] = max(1, min(MAX_CODE_LEN, lens[i]))
            break
        prev_pkgs = []
        for i in range(0, len(cur) - 1, 2):
            w = cur[i][0] + cur[i + 1][0]
            prev_pkgs.append((w, cur[i][1] + cur[i + 1][1]))

    order = sorted(syms, key=lambda s: (int(enc_len[s]), s))
    code = 0
    prev_len = 0
    for s in order:
        ln = int(enc_len[s])
        code <<= ln - prev_len
        rev = bit_reverse(code, ln)
        enc_code[s] = rev
        entry = (ln << 8) | s
        dec_lut[rev :: (1 << ln)] = entry
        code += 1
        prev_len = ln
    return enc_code, enc_len, dec_lut


def encode_bf16_vocab_block_v1(bf16_u16: np.ndarray) -> Dict[str, np.ndarray]:
    """Encode [V, H] uint16 BF16 array into exact vocab-block-v1 buffers."""
    if bf16_u16.ndim != 2 or bf16_u16.dtype != np.uint16:
        raise ValueError("Expected 2D uint16 array [V, H]")
    V, H = bf16_u16.shape
    if H % CHUNK_ELEMS != 0:
        raise ValueError(f"H={H} must be divisible by {CHUNK_ELEMS}")
    n_chunks = H // CHUNK_ELEMS

    exps = ((bf16_u16 >> 7) & 0xFF).astype(np.uint8)
    sm8 = (((bf16_u16 & 0x8000) >> 8) | (bf16_u16 & 0x007F)).astype(np.uint8)
    hist = np.bincount(exps.ravel(), minlength=256).astype(np.uint64)
    enc_code, enc_len, dec_lut = build_canonical_huffman_l11(hist)

    chunk_rel_byte = np.zeros((V, n_chunks), dtype=np.uint16)
    row_byte_off = np.zeros(V + 1, dtype=np.uint32)
    out_bytes = bytearray()

    for r in range(V):
        if len(out_bytes) > 0xFFFFFFFF - 16:
            raise OverflowError("vocab-block-v1 exp_stream exceeds uint32 offset range")
        row_byte_off[r] = len(out_bytes)
        r_start = len(out_bytes)
        row_e = exps[r]
        for c in range(n_chunks):
            rel = len(out_bytes) - r_start
            if rel > 0xFFFF:
                raise OverflowError(f"vocab-block-v1 chunk_rel_byte={rel} exceeds uint16")
            chunk_rel_byte[r, c] = rel
            bitbuf = 0
            nbits = 0
            for sym in row_e[c * CHUNK_ELEMS : (c + 1) * CHUNK_ELEMS]:
                s = int(sym)
                bitbuf |= int(enc_code[s]) << nbits
                nbits += int(enc_len[s])
                while nbits >= 8:
                    out_bytes.append(bitbuf & 0xFF)
                    bitbuf >>= 8
                    nbits -= 8
            if nbits > 0:
                out_bytes.append(bitbuf & 0xFF)
        while (len(out_bytes) - r_start) & 3:
            out_bytes.append(0)
    row_byte_off[V] = len(out_bytes)
    out_bytes.extend(b"\x00" * 16)
    return {
        "sm8": sm8,
        "exp_stream": np.frombuffer(bytes(out_bytes), dtype=np.uint8).copy(),
        "row_byte_off": row_byte_off,
        "chunk_rel_byte": chunk_rel_byte,
        "dec_lut": dec_lut,
    }


def decode_bf16_vocab_block_v1(packed: Dict[str, np.ndarray]) -> np.ndarray:
    """Decode vocab-block-v1 buffers back to exact [V, H] uint16 BF16 array."""
    sm8 = packed["sm8"]
    exp_stream = packed["exp_stream"]
    row_byte_off = packed["row_byte_off"]
    chunk_rel_byte = packed["chunk_rel_byte"]
    dec_lut = packed["dec_lut"]
    V, H = sm8.shape
    n_chunks = H // CHUNK_ELEMS
    out = np.zeros((V, H), dtype=np.uint16)
    mask = LUT_SIZE - 1
    for r in range(V):
        roff = int(row_byte_off[r])
        for c in range(n_chunks):
            pos = roff + int(chunk_rel_byte[r, c])
            bitbuf = 0
            nbits = 0
            for _ in range(7):
                bitbuf |= int(exp_stream[pos]) << nbits
                nbits += 8
                pos += 1
            base = c * CHUNK_ELEMS
            for i in range(CHUNK_ELEMS):
                if nbits < MAX_CODE_LEN:
                    for _ in range(5):
                        bitbuf |= int(exp_stream[pos]) << nbits
                        nbits += 8
                        pos += 1
                entry = int(dec_lut[bitbuf & mask])
                exp8 = entry & 0xFF
                ln = entry >> 8
                bitbuf >>= ln
                nbits -= ln
                sm = int(sm8[r, base + i])
                out[r, base + i] = ((sm & 0x80) << 8) | (exp8 << 7) | (sm & 0x7F)
    return out


def run_self_test() -> int:
    print("[SELF-TEST] Running pack_vocab_block_v1.py self-tests...")
    rng = np.random.default_rng(12345)
    for (V, H) in [(32, 2048), (16, 3072)]:
        # Realistic BF16 embedding distribution (~N(0, 0.02))
        f32 = rng.normal(0.0, 0.02, size=(V, H)).astype(np.float32)
        u32 = f32.view(np.uint32)
        bf16 = (u32 >> 16).astype(np.uint16)
        packed = encode_bf16_vocab_block_v1(bf16)
        dec = decode_bf16_vocab_block_v1(packed)
        assert np.array_equal(bf16, dec), f"Bit-exact mismatch for ({V}, {H})"
        raw_b = bf16.nbytes
        comp_b = sum(v.nbytes for v in packed.values())
        ratio = comp_b / raw_b
        print(f"  [PASS] ({V}x{H}) 0-bit exact round-trip | {raw_b:,} B -> {comp_b:,} B ({ratio*100:.2f}%, saved {(1-ratio)*100:.2f}%)")
    print("[SELF-TEST] ALL TESTS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="vocab-block-v1 lossless BF16 embed_tokens codec.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
