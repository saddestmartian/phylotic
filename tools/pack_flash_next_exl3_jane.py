#!/usr/bin/env python3
"""Phylotic `.jane` v2 Zero-Re-Quant Passthrough Packer + `ng3` `.ple` Packer for `Qwen 3.8 Flash-Next` (125B EXL3).

Converts ExLlamaV3 `mul1` (`0x83DCD12D`, `had=128`) checkpoints (`Qwen4ExpForConditionalGeneration`,
48L = 36 GDN + 12 QSA, H=2560, V=248320, 512E top-10 + 1 shared MoE, 4-stream `GatedResidual` HC R=320,
Layer-1 `ng3` PLE) into:
  1. Contiguous `.jane` v2 container (`JANEv001`, `schema_version=2`, `arch="flash_next_exl3"`,
     `arch_family="flash_next_exl3"`, 4 KiB-aligned payload start/end compatible with
     `include/optc/nemochonk_fast_loader.hpp` DIRECT_IOCP boot, 256 B tensor alignment, FNV-1a-64 checksums).
  2. Flat sector-aligned `OPNG3v01` `.ple` table (`--ple-out`) matching `PleStoreMode::DIRECT_NVME_CACHE`
     (`OpNg3Header`, 512 B header + `head_bias` at `512..5631` + 4 KiB-aligned flat payload at `data_offset=8192`,
     EOF zero-padded to 4 KiB boundary).

Pure Python + NumPy (ZERO PyTorch / GPU dependency; streams directly to disk with zero temp-file duplication).

Canonical Flash-Next `.jane` v2 Tensor Contract:
  - Formats (`QuantFormat`): `FMT_BF16=0`, `FMT_FP32=1`, `FMT_INT8_ROW=8`, `FMT_EXL3_MUL1=10`, `FMT_FP16=11`.
  - Skips vision encoder (`model.visual.*`) and built-in MTP (`mtp.*`) cleanly.
  - Verifies every EXL3 `*.mul1` scalar == `0x83DCD12D` (`had_k=128, had_n=128`).
  - Top-level:
      * `embed_tokens.trellis`:  `FMT_EXL3_MUL1 (10)`, verbatim `I16 [V, 650]` (`K=4` ring trellis, 10x256 groups)
      * `embed_tokens.signs`:    `FMT_FP16 (11)`, verbatim `F16 [10, 256]`
      * `final_hc.gamma`:        `FMT_FP32 (1)`, `[4, H]` = `1.0 + hc_norm.weight` (NO `final_norm`!)
      * `final_hc.w_{down,up}`:  `INT8_ROW` (`.q8` `[Out, In]` + `.sc` `FP32 [Out]`) or `BF16` or `FP16`
      * `lm_head.{trellis,suh,svh}`: EXL3 triplet (`4.0 bpw`, `bits_x2=8`)
  - Layer-1 PLE ops (GPU-resident in `.jane`; `18.48 GiB` n-gram rows go into `.ple`):
      * `ple.head_bias`:         `FMT_FP16 (11)`, `[16, 160]` (copied from `ngram_embedding.safetensors`)
      * `ple.key_proj.weight`:   `FMT_FP16 (11)`, `[4*H, ple_embed_dim]`
      * `ple.value_proj.weight`: `FMT_FP16 (11)`, `[H, ple_embed_dim]`
      * `ple.norm_{key,query,conv}.weight`: `FMT_FP32 (1)`, `[4, H]` = `1.0 + w` (pre-folded `ONE_PLUS_W`)
      * `ple.conv_w`:            `FMT_FP16 (11)`, `[4*H, 4]` (squeezed from `[4*H, 1, 4]`)
  - Per-layer (`layers.{l}.*`, `l = 0..L-1`):
      * `attn_hc` & `mlp_hc`: `gamma` (`FP32 [4, H]` = `1+w`), `w_down`, `w_up`, `w_inj` (`INT8_ROW` default, or `BF16`/`FP16`)
      * GDN (`(l+1)%4 != 0`):
          `gdn.{in_proj_qkv,in_proj_z,out_proj}.{trellis,suh,svh}` (separate `suh`, never concatenated!),
          `gdn.in_proj_{a,b}.weight` (`FP16 [Hv, H]`), `gdn.conv_w` (`BF16 [C, 4]`),
          `gdn.{A_log,dt_bias}` (`FP32 [Hv]`), `gdn.norm_w` (`FP32 [Dk]`, standard `w` NO `+1.0`!)
      * QSA (`(l+1)%4 == 0`):
          `qsa.{q_proj,k_proj,v_proj,o_proj}.{trellis,suh,svh}` (interleaved Q-gate preserved verbatim in trellis),
          `qsa.{q_norm,k_norm}` (`FP32 [D]` = `1+w`),
          `qsa.indexer.index_qk_proj.{trellis,suh,svh}`,
          `qsa.indexer.{q_layernorm,k_layernorm}.weight` (`FP32 [idx_D]` = `1+w`)
      * MoE (all layers):
          `mlp.gate.weight` (`FP16 [E, H]`),
          `mlp.shared_expert_gate.weight` (`FP16 [H]`),
          `mlp.shared_expert.{gate_proj,up_proj,down_proj}.{trellis,suh,svh}`,
          `mlp.experts_{gate,up,down}.{trellis,suh,svh}` (contiguous `[E, ...]` banks; `L0..3,44..47`: `bits_x2=4`, `L4..43`: `bits_x2=3`)

Usage:
  # Self-test (pure CPU, synthetic mini Flash-Next + ng3 PLE):
  python tools/pack_flash_next_exl3_jane.py --self-test

  # Dry-run inventory & validation (header-only):
  python tools/pack_flash_next_exl3_jane.py --input /path/to/ckpt --dry-run

  # Full pack (.jane + .ple):
  python tools/pack_flash_next_exl3_jane.py \\
      --input /path/to/ckpt \\
      --output /path/to/flash-next-125b-exl3-1.66bpw.jane \\
      --ple-out /path/to/flash-next-125b-ng3.ple \\
      --hc-dtype int8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pack_afmoe_jane as paf
import pack_muse_jane as pm
import pack_optc as po

FMT_EXL3_MUL1 = 10
FMT_FP16 = 11
MUL1_CODEBOOK_MAGIC = 0x83DCD12D
VALID_BITS_X2 = frozenset({2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16})
SECTOR_ALIGN = 4096

# Exact 512-byte little-endian `OpNg3Header` (`OPNG3v01`) matching `include/optc/ple_store.hpp`
OPNG3_MAGIC = b"OPNG3v01"
OPNG3_VERSION = 1
OPNG3_HDR_FMT = "<8s8I2i6Q3q16q16qQ128s"
OPNG3_HDR_PRE_CRC_FMT = "<8s8I2i6Q3q16q16q"
OPNG3_HDR_SIZE = struct.calcsize(OPNG3_HDR_FMT)
OPNG3_PRE_CRC_SIZE = struct.calcsize(OPNG3_HDR_PRE_CRC_FMT)
assert OPNG3_HDR_SIZE == 512, f"OpNg3Header must be 512 bytes, got {OPNG3_HDR_SIZE}"
assert OPNG3_PRE_CRC_SIZE == 376, f"OpNg3Header pre-CRC must be 376 bytes, got {OPNG3_PRE_CRC_SIZE}"

OPNG3_HEAD_BIAS_OFFSET = 512
OPNG3_DATA_OFFSET = 8192

_SKIP_PREFIXES = (
    "model.visual.",
    "visual.",
    "mtp.",
)


def _should_skip_key(key: str) -> bool:
    return any(key.startswith(pfx) for pfx in _SKIP_PREFIXES)


def _align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def _validate_trellis_shape(key: str, dt: str, sh: list[int], k_dim: int, n_dim: int) -> int:
    if dt not in ("I16", "U16"):
        raise ValueError(f"{key}: expected I16/U16 trellis dtype, got {dt}")
    if len(sh) != 3:
        raise ValueError(f"{key}: expected 3D trellis [K/16, N/16, 8*bits_x2], got {sh}")
    if k_dim % 128 != 0 or n_dim % 128 != 0:
        raise ValueError(f"{key}: EXL3 had=128 requires K,N%128==0, got K={k_dim}, N={n_dim}")
    if sh[0] != k_dim // 16 or sh[1] != n_dim // 16:
        raise ValueError(
            f"{key}: trellis shape {sh} inconsistent with suh[K={k_dim}]/svh[N={n_dim}]"
        )
    last = sh[2]
    if last % 8 != 0 or (last // 8) not in VALID_BITS_X2:
        raise ValueError(f"{key}: unsupported trellis last dim {last} (bits_x2={last / 8.0})")
    return last // 8


def _validate_mul1_value(label: str, dt: str, sh: list[int], raw: bytes | None, nbytes: int, must_read: bool) -> None:
    if sh != []:
        raise ValueError(f"{label}: expected scalar mul1 marker [], got shape {sh}")
    if dt in ("I32", "U32"):
        expected_nb, unpack_fmt = 4, "<I"
    elif dt in ("I64", "U64"):
        expected_nb, unpack_fmt = 8, "<Q"
    else:
        raise ValueError(f"{label}: unexpected mul1 marker dtype={dt} shape={sh} nbytes={nbytes}")
    if nbytes != expected_nb:
        raise ValueError(f"{label}: unexpected mul1 marker nbytes={nbytes} (expected {expected_nb})")
    if must_read:
        assert raw is not None and len(raw) == expected_nb
        val = struct.unpack(unpack_fmt, raw)[0]
        if val != MUL1_CODEBOOK_MAGIC:
            raise ValueError(f"{label}: unsupported mul1 codebook 0x{val:08X} != 0x{MUL1_CODEBOOK_MAGIC:08X}")


def _pack_int8_row_f32(wf: np.ndarray) -> tuple[bytes, bytes]:
    """Per-row symmetric INT8 (`FMT_INT8_ROW`): q8 int8 `[Rows, Cols]` + sc fp32 `[Rows]`."""
    arr = np.asarray(wf, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"INT8_ROW expects 2D [Rows, Cols], got shape {arr.shape}")
    sc = np.maximum(np.abs(arr).max(axis=-1) / np.float32(127.0), np.float32(1e-8)).astype(np.float32)
    q8 = np.clip(np.rint(arr / sc[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q8).tobytes(), np.ascontiguousarray(sc).tobytes()


def _ensure_4_h_gamma_np(arr: np.ndarray, h_dim: int, hc_count: int = 4, add_one: bool = True) -> np.ndarray:
    f = np.asarray(arr, dtype=np.float32)
    if add_one:
        f = f + np.float32(1.0)
    if f.size == hc_count * h_dim:
        return np.ascontiguousarray(f.reshape(hc_count, h_dim), dtype=np.float32)
    if f.size == h_dim:
        return np.ascontiguousarray(np.broadcast_to(f.reshape(1, h_dim), (hc_count, h_dim)).copy(), dtype=np.float32)
    raise ValueError(f"Unexpected HC/PLE norm element count {f.size} for hc_count={hc_count}, H={h_dim}")


def _shard_offset(rd: pm.CheckpointReader, key: str) -> tuple[str, int]:
    fn = rd.weight_map[key]
    sh = rd._shard(fn)
    return fn, int(sh.meta[key]["data_offsets"][0])


class _StreamingJaneWriter:
    """Zero-temp-file single-pass `.jane` v2 writer with 4 KiB-aligned payload start & EOF.

    Knows the exact planned tensor directory before streaming bulk data so no 26 GiB temporary
    file is ever created on disk, while staying 100% compatible with `OptcReader` and
    `nemochonk_fast_loader.hpp::can_map_contiguous()`.
    """

    def __init__(self, out_path: Path, magic: bytes = po.JANE_MAGIC):
        assert magic in po.VALID_MAGICS
        self.out_path = out_path
        self.magic = magic
        self._planned: list[tuple[str, int, list[int], int]] = []
        self._offsets: list[int] = []
        self._checksums: list[int] = []
        self._meta_bytes: bytes = b""
        self._meta_off: int = 0
        self._dir_off: int = 0
        self._data_off: int = 0
        self._total_bytes: int = 0
        self._fh = None
        self._write_idx: int = 0
        self._sha256 = hashlib.sha256()

    def plan(self, name: str, fmt: int, shape: list[int], nbytes: int) -> None:
        if len(name.encode("utf-8")) >= 128:
            raise ValueError(f"Tensor name >= 128 bytes: {name}")
        if not (1 <= len(shape) <= 4):
            raise ValueError(f"Tensor ndim not in 1..4: {name} {shape}")
        self._planned.append((name, int(fmt), [int(x) for x in shape], int(nbytes)))

    def begin(self, metadata: dict[str, Any]) -> None:
        self._meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        hdr_size = struct.calcsize("<8sIIQQQQQ")
        ent_size = struct.calcsize("<128sBBH4IQQQ")

        self._meta_off = _align_up(hdr_size, po.ALIGN)
        self._dir_off = _align_up(self._meta_off + len(self._meta_bytes), po.ALIGN)
        # 4 KiB-aligned payload start for Win32 FILE_FLAG_NO_BUFFERING DIRECT_IOCP boot!
        self._data_off = _align_up(self._dir_off + ent_size * len(self._planned), SECTOR_ALIGN)

        cursor = self._data_off
        self._offsets = []
        for _, _, _, nb in self._planned:
            self._offsets.append(cursor)
            cursor = _align_up(cursor + nb, po.ALIGN)
        self._total_bytes = _align_up(cursor, SECTOR_ALIGN)
        self._checksums = [0] * len(self._planned)

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.out_path.open("wb")
        # Write placeholder header/metadata/directory padding up to _data_off
        self._fh.write(b"\x00" * self._data_off)
        self._write_idx = 0

    def write_next(self, name: str, raw: bytes) -> None:
        assert self._fh is not None
        idx = self._write_idx
        p_name, _, _, p_nb = self._planned[idx]
        if name != p_name or len(raw) != p_nb:
            raise RuntimeError(
                f"Streaming order/size mismatch at #{idx}: expected ({p_name}, {p_nb} B), got ({name}, {len(raw)} B)"
            )
        target_off = self._offsets[idx]
        cur = self._fh.tell()
        if target_off > cur:
            self._fh.write(b"\x00" * (target_off - cur))
        elif target_off != cur:
            raise RuntimeError(f"File cursor {cur} > target offset {target_off} for {name}")

        self._checksums[idx] = po.fnv1a_64(raw) if p_nb <= 2_000_000 else 0
        self._fh.write(raw)
        self._write_idx += 1

    def finish(self) -> dict[str, Any]:
        assert self._fh is not None
        if self._write_idx != len(self._planned):
            raise RuntimeError(f"Incomplete write: wrote {self._write_idx}/{len(self._planned)} tensors")
        cur = self._fh.tell()
        if self._total_bytes > cur:
            self._fh.write(b"\x00" * (self._total_bytes - cur))

        # Patch finalized header + metadata JSON + directory at offset 0
        self._fh.seek(0)
        hdr = struct.pack(
            "<8sIIQQQQQ",
            self.magic,
            1,
            len(self._planned),
            self._dir_off,
            self._data_off,
            self._meta_off,
            len(self._meta_bytes),
            self._total_bytes,
        )
        self._fh.write(hdr)
        self._fh.write(b"\x00" * (self._meta_off - self._fh.tell()))
        self._fh.write(self._meta_bytes)
        self._fh.write(b"\x00" * (self._dir_off - self._fh.tell()))
        for (name, fmt, shape, nbytes), off, chk in zip(self._planned, self._offsets, self._checksums):
            name_b = name.encode("utf-8").ljust(128, b"\x00")
            sh4 = (shape + [0, 0, 0, 0])[:4]
            self._fh.write(
                struct.pack("<128sBBH4IQQQ", name_b, fmt, len(shape), 0, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes, chk)
            )
        pad_rem = self._data_off - self._fh.tell()
        if pad_rem > 0:
            self._fh.write(b"\x00" * pad_rem)
        self._fh.flush()
        self._fh.close()
        self._fh = None
        return {
            "total_file_bytes": self._total_bytes,
            "data_offset": self._data_off,
            "n_tensors": len(self._planned),
        }

    def abort(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def build_flash_next_v2_model_shape_meta(
    *,
    name: str,
    n_layers: int = 48,
    hidden_size: int = 2560,
    vocab_size: int = 248320,
    hc_count: int = 4,
    hc_lowrank: int = 320,
    n_experts: int = 512,
    moe_top_k: int = 10,
    moe_intermediate: int = 640,
    shared_intermediate: int = 640,
    gdn_k_heads: int = 16,
    gdn_v_heads: int = 48,
    gdn_head_dim: int = 128,
    qsa_q_heads: int = 24,
    qsa_kv_heads: int = 2,
    qsa_head_dim: int = 256,
    idx_n_heads: int = 4,
    idx_head_dim: int = 128,
    idx_compress_ratio: int = 4,
    idx_budget: int = 2048,
    rope_rot_dim: int = 64,
    rope_theta: float = 10000000.0,
    rope_factor: float = 1.0,
    rope_orig_max_pos: int = 0,
    rms_norm_eps: float = 1e-6,
    ple_layer_idx: int = 1,
    ple_embed_dim: int = 2560,
    ple_conv_dilation: int = 3,
    ple_ngram_size: int = 3,
    ple_heads_per_ngram: int = 8,
    ple_ng3_heads: int = 16,
    ple_ng3_head_dim: int = 160,
    ple_ng3_row_bytes: int = 62,
    expert_tier: str = "vram_resident",
    layer_types: list[str] | None = None,
    tap_layers: list[int] | None = None,
    drafter_layers: int = 5,
    drafter_hidden: int | None = None,
    drafter_mask_token_id: int = 248077,
    bos_token_id: int = -1,
    pad_token_id: int = -1,
    eos_token_ids: list[int] | None = None,
    max_context_tokens: int = 262144,
) -> dict[str, Any]:
    """Builds exact `ModelShape` JSON v2 dict matching `include/optc/model_shape.hpp` & `model_metadata.hpp`."""
    if layer_types is None:
        layer_types = ["QSA" if ((i + 1) % 4 == 0) else "GDN" for i in range(n_layers)]
    if tap_layers is None:
        if n_layers == 56:
            tap_layers = [5, 15, 33, 43, 53]
        elif n_layers == 48:
            tap_layers = [5, 15, 25, 35, 45]
        else:
            tap_layers = list(range(n_layers))
    if drafter_hidden is None:
        drafter_hidden = hidden_size
    if eos_token_ids is None:
        eos_token_ids = [248046, 248044]
    return {
        "name": name,
        "arch_family": "flash_next_exl3",
        "tokenizer_type": "qwen4_bpe",
        "chat_template": "qwen4",
        "norm_type": "one_plus_w",
        "act_type": "swiglu",
        "n_layers": int(n_layers),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "hc_count": int(hc_count),
        "hc_lowrank": int(hc_lowrank),
        "n_experts": int(n_experts),
        "moe_intermediate": int(moe_intermediate),
        "shared_intermediate": int(shared_intermediate),
        "dense_intermediate": 0,
        "moe_latent_dim": 0,
        "moe_routed_scale": 1.0,
        "gdn_k_heads": int(gdn_k_heads),
        "gdn_v_heads": int(gdn_v_heads),
        "gdn_head_dim": int(gdn_head_dim),
        "qsa_q_heads": int(qsa_q_heads),
        "qsa_kv_heads": int(qsa_kv_heads),
        "qsa_head_dim": int(qsa_head_dim),
        "swa_window": 0,
        "qk_norm_scaleless": False,
        "attn_output_gate": True,
        "idx_n_heads": int(idx_n_heads),
        "idx_head_dim": int(idx_head_dim),
        "idx_compress_ratio": int(idx_compress_ratio),
        "idx_budget": int(idx_budget),
        "rope_rot_dim": int(rope_rot_dim),
        "rope_theta": float(rope_theta),
        "rope_factor": float(rope_factor),
        "rope_orig_max_pos": int(rope_orig_max_pos),
        "output_gate": "sigmoid",
        "hnorm_scope": "per_stream",
        "rms_norm_eps": float(rms_norm_eps),
        "post_norm_eps": float(rms_norm_eps),
        "ple_layer_idx": int(ple_layer_idx),
        "ple_embed_dim": int(ple_embed_dim),
        "ple_conv_dilation": int(ple_conv_dilation),
        "ple_ngram_size": int(ple_ngram_size),
        "ple_heads_per_ngram": int(ple_heads_per_ngram),
        "ple_ng3_heads": int(ple_ng3_heads),
        "ple_ng3_head_dim": int(ple_ng3_head_dim),
        "ple_ng3_row_bytes": int(ple_ng3_row_bytes),
        "expert_tier": str(expert_tier),
        "ple_store": "direct_nvme_cache",
        "expert_quant": "exl3_mul1",
        "dense_quant": "exl3_mul1",
        "lm_head_quant": "exl3_mul1",
        "layer_types": list(layer_types),
        "layer_ffn_types": ["moe"] * n_layers,
        "layer_ffn_is_moe": [True] * n_layers,
        "layer_top_k": [int(moe_top_k)] * n_layers,
        "tap_layers": [int(t) for t in tap_layers],
        "drafter_layers": int(drafter_layers),
        "drafter_hidden": int(drafter_hidden),
        "drafter_mask_token_id": int(drafter_mask_token_id),
        "bos_token_id": int(bos_token_id),
        "pad_token_id": int(pad_token_id),
        "eos_token_ids": [int(e) for e in eos_token_ids],
        "max_context_tokens": int(max_context_tokens),
    }


def _parse_flash_next_config(ckpt_dir: Path) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)

    n_layers = int(tc["num_hidden_layers"])
    raw_lt = tc.get("layer_types")
    if isinstance(raw_lt, list) and len(raw_lt) == n_layers:
        _qsa_types = {"full_attention", "agnes_global_attention", "indexed_attention", "qsa"}
        _gdn_types = {"linear_attention", "agnes_delta_attention", "gdn"}
        layer_types = []
        for idx, x in enumerate(raw_lt):
            lx = str(x).strip().lower()
            if lx in _qsa_types:
                layer_types.append("QSA")
            elif lx in _gdn_types:
                layer_types.append("GDN")
            else:
                raise ValueError(
                    f"Unsupported Flash-Next/Agnes layer_types[{idx}]={x!r} "
                    f"(expected one of {sorted(_gdn_types | _qsa_types)})"
                )
    else:
        interval = int(tc.get("full_attention_interval", 4))
        layer_types = ["QSA" if ((i + 1) % interval == 0) else "GDN" for i in range(n_layers)]

    # CRITICAL: HF config `ple_layer_ids=[2]` is 1-based -> 0-based Layer 1!
    ple_ids = tc.get("ple_layer_ids", [2])
    if isinstance(ple_ids, list) and len(ple_ids) > 0:
        ple_layer_idx = int(ple_ids[0]) - 1
    else:
        ple_layer_idx = -1

    rp = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
    rope_theta = float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0)))
    partial_rot = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    qsa_head_dim = int(tc.get("head_dim", 256))
    rope_rot_dim = int(round(qsa_head_dim * partial_rot))
    rope_type = str(rp.get("rope_type", rp.get("type", "default"))).strip().lower()
    rope_factor = 1.0
    rope_orig_max_pos = 0
    if rope_type == "yarn":
        rope_factor = float(rp.get("factor", 1.0))
        rope_orig_max_pos = int(rp.get("original_max_position_embeddings", 262144))
        if rope_factor > 1.0:
            bf = float(rp.get("beta_fast", 32.0))
            bs = float(rp.get("beta_slow", 1.0))
            ms = float(rp.get("mscale", 1.0))
            ms_all = rp.get("mscale_all_dim")
            attn_fac = rp.get("attention_factor")
            trunc = rp.get("truncate", True)
            if (
                abs(bf - 32.0) > 1e-6
                or abs(bs - 1.0) > 1e-6
                or abs(ms - 1.0) > 1e-6
                or (ms_all is not None and abs(float(ms_all)) > 1e-6)
                or (attn_fac is not None)
                or (trunc is False)
            ):
                raise ValueError(
                    f"Unsupported custom YaRN params (beta_fast={bf}, beta_slow={bs}, mscale={ms}, "
                    f"mscale_all_dim={ms_all}, attention_factor={attn_fac}, truncate={trunc}); "
                    f"engine expects standard HF defaults (32, 1, 1.0, truncate=True)."
                )
    elif rope_type not in ("default", ""):
        raise ValueError(f"Unsupported Flash-Next/Agnes rope_type={rope_type!r} (expected 'default' or 'yarn')")

    eos_cfg = int(tc.get("eos_token_id", cfg.get("eos_token_id", 248044)))
    eos_token_ids = [248046, eos_cfg] if eos_cfg == 248044 else [eos_cfg]

    return {
        "n_layers": n_layers,
        "layer_types": layer_types,
        "hidden_size": int(tc["hidden_size"]),
        "vocab_size": int(tc["vocab_size"]),
        "hc_count": int(tc.get("hc_count", 4)),
        "hc_lowrank": int(tc.get("hc_lowrank", 320)),
        "n_experts": int(tc["num_experts"]),
        "moe_top_k": int(tc["num_experts_per_tok"]),
        "moe_intermediate": int(tc["moe_intermediate_size"]),
        "shared_intermediate": int(tc.get("shared_expert_intermediate_size", tc["moe_intermediate_size"])),
        "gdn_k_heads": int(tc.get("linear_num_key_heads", 16)),
        "gdn_v_heads": int(tc.get("linear_num_value_heads", 48)),
        "gdn_head_dim": int(tc.get("linear_key_head_dim", 128)),
        "qsa_q_heads": int(tc.get("num_attention_heads", 24)),
        "qsa_kv_heads": int(tc.get("num_key_value_heads", 2)),
        "qsa_head_dim": qsa_head_dim,
        "idx_n_heads": int(tc.get("indexer_n_heads", 4)),
        "idx_head_dim": int(tc.get("indexer_head_dim", 128)),
        "idx_compress_ratio": int(tc.get("indexer_compress_ratio", 4)),
        "idx_budget": int(tc.get("indexer_budget", 2048)),
        "rope_rot_dim": rope_rot_dim,
        "rope_theta": rope_theta,
        "rope_factor": rope_factor,
        "rope_orig_max_pos": rope_orig_max_pos,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "ple_layer_idx": ple_layer_idx,
        "ple_embed_dim": int(tc.get("ple_embed_dim", 2560)),
        "ple_ngram_size": int(tc.get("ngram_size", 3)),
        "ple_heads_per_ngram": int(tc.get("heads_per_ngram", 8)),
        "ple_conv_dilation": 3,
        "ple_eos_token_id": eos_cfg,
        "eos_token_ids": eos_token_ids,
        "max_context_tokens": int(tc.get("max_position_embeddings", 262144)),
    }


def read_ngram_safetensors_meta(ngram_path: Path) -> dict[str, Any]:
    """Reads `ngram_embedding.safetensors` header + small hash parameter tensors (zero bulk read!)."""
    if not ngram_path.exists():
        raise FileNotFoundError(f"Missing ngram_embedding.safetensors: {ngram_path}")
    sh = pm.RawSafetensorsShard(ngram_path)
    try:
        with ngram_path.open("rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            raw_hdr = json.loads(f.read(hl).decode("utf-8"))
        st_meta = raw_hdr.get("__metadata__", {})
        data_base = 8 + hl

        def find_suffix(suf: str) -> str:
            for k in sh.meta:
                if k.endswith(suf):
                    return k
            raise KeyError(f"Missing key ending with '{suf}' in {ngram_path}")

        hb_k = find_suffix("head_bias")
        ho_k = find_suffix("head_offsets")
        hs_k = find_suffix("head_vocab_sizes")
        lm_k = find_suffix("layer_multipliers")

        hb_dt, hb_sh, hb_raw = sh.read_raw(hb_k)
        if hb_dt != "F16" or len(hb_sh) != 2:
            raise ValueError(f"{hb_k}: expected F16 [num_heads, head_dim], got {hb_dt} {hb_sh}")
        num_heads, head_dim = int(hb_sh[0]), int(hb_sh[1])

        _, _, ho_raw = sh.read_raw(ho_k)
        _, _, hs_raw = sh.read_raw(hs_k)
        _, _, lm_raw = sh.read_raw(lm_k)
        head_offsets = [int(x) for x in np.frombuffer(ho_raw, dtype=np.int64).tolist()]
        head_sizes = [int(x) for x in np.frombuffer(hs_raw, dtype=np.int64).tolist()]
        multipliers = [int(x) for x in np.frombuffer(lm_raw, dtype=np.int64).tolist()]
        if len(head_offsets) != num_heads or len(head_sizes) != num_heads or len(multipliers) != 3:
            raise ValueError("Invalid ng3 hash parameter lengths")

        shard_keys = sorted(
            [k for k in sh.meta if ".shard_" in k and k.endswith(".trellis")],
            key=lambda s: int(s.split(".shard_")[1].split(".")[0]),
        )
        if not shard_keys:
            raise ValueError(f"No .shard_*.trellis tensors found in {ngram_path}")

        n_shards = len(shard_keys)
        s0_dt, s0_sh, s0_nb = sh.info(shard_keys[0])
        if s0_dt not in ("I16", "U16") or len(s0_sh) != 2:
            raise ValueError(f"{shard_keys[0]}: expected I16 [shard_rows, words_per_row], got {s0_dt} {s0_sh}")
        shard_rows, words_per_row = int(s0_sh[0]), int(s0_sh[1])
        row_bytes = words_per_row * 2

        shard_ranges: list[tuple[int, int]] = []
        for idx, sk in enumerate(shard_keys):
            dt, shape, _ = sh.info(sk)
            if dt != s0_dt or shape != s0_sh:
                raise ValueError(f"Non-uniform shard {sk}: {dt} {shape} vs shard 0 {s0_dt} {s0_sh}")
            off0, off1 = sh.meta[sk]["data_offsets"]
            if (off1 - off0) != shard_rows * row_bytes:
                raise ValueError(f"Shard {sk} byte size mismatch: {off1 - off0} != {shard_rows * row_bytes}")
            shard_ranges.append((data_base + int(off0), int(off1 - off0)))

        trellis_k = int(st_meta.get("K", 3))
        expected_words = 1 + (head_dim * trellis_k) // 16
        if words_per_row != expected_words:
            raise ValueError(
                f"ng3 words_per_row={words_per_row} != 1 + head_dim({head_dim})*K({trellis_k})/16 = {expected_words}"
            )
        total_rows = n_shards * shard_rows
        if total_rows < head_offsets[-1] + head_sizes[-1]:
            raise ValueError(
                f"ng3 total_rows={total_rows} < last head end {head_offsets[-1] + head_sizes[-1]}"
            )

        return {
            "num_heads": num_heads,
            "head_dim": head_dim,
            "trellis_k": trellis_k,
            "row_bytes": row_bytes,
            "n_shards": n_shards,
            "shard_rows": shard_rows,
            "total_rows": total_rows,
            "head_bias_raw": hb_raw,
            "head_bias_shape": [num_heads, head_dim],
            "head_offsets": head_offsets,
            "head_sizes": head_sizes,
            "multipliers": multipliers,
            "shard_ranges": shard_ranges,
            "st_metadata": st_meta,
        }
    finally:
        sh.close()


def pack_opng3_header(
    *,
    trellis_k: int,
    head_dim: int,
    row_bytes: int,
    num_heads: int,
    n_shards: int,
    eos_token_id: int,
    ngram_size: int,
    shard_rows: int,
    total_rows: int,
    multipliers: list[int],
    head_sizes: list[int],
    head_offsets: list[int],
    head_bias_bytes: int,
    data_offset: int = OPNG3_DATA_OFFSET,
    head_bias_offset: int = OPNG3_HEAD_BIAS_OFFSET,
    flags: int = 0,
) -> bytes:
    """Packs exact 512-byte little-endian `OpNg3Header` (`OPNG3v01`) with FNV-1a-64 header CRC."""
    assert len(multipliers) == 3 and len(head_sizes) == 16 and len(head_offsets) == 16
    assert data_offset % SECTOR_ALIGN == 0
    assert data_offset >= head_bias_offset + head_bias_bytes
    data_bytes = int(total_rows) * int(row_bytes)
    pre_crc = struct.pack(
        OPNG3_HDR_PRE_CRC_FMT,
        OPNG3_MAGIC,
        OPNG3_VERSION,
        int(flags),
        int(trellis_k),
        int(head_dim),
        int(row_bytes),
        int(num_heads),
        int(n_shards),
        MUL1_CODEBOOK_MAGIC,
        int(eos_token_id),
        int(ngram_size),
        int(shard_rows),
        int(total_rows),
        int(data_offset),
        int(data_bytes),
        int(head_bias_offset),
        int(head_bias_bytes),
        int(multipliers[0]),
        int(multipliers[1]),
        int(multipliers[2]),
        *[int(x) for x in head_sizes],
        *[int(x) for x in head_offsets],
    )
    assert len(pre_crc) == OPNG3_PRE_CRC_SIZE
    crc = po.fnv1a_64(pre_crc)
    hdr = pre_crc + struct.pack("<Q128s", crc, b"\x00" * 128)
    assert len(hdr) == OPNG3_HDR_SIZE
    return hdr


def verify_opng3_file(ple_path: Path, *, sample_rows: int = 8) -> dict[str, Any]:
    """Reads and validates an `OPNG3v01` `.ple` header, CRC, alignment, and EOF size."""
    fsize = ple_path.stat().st_size
    if fsize < OPNG3_DATA_OFFSET or (fsize % SECTOR_ALIGN) != 0:
        raise ValueError(f"{ple_path}: file size {fsize} must be >= {OPNG3_DATA_OFFSET} and 4 KiB-aligned")
    with ple_path.open("rb") as f:
        hdr_raw = f.read(OPNG3_HDR_SIZE)
        unpacked = struct.unpack(OPNG3_HDR_FMT, hdr_raw)
        magic = unpacked[0]
        if magic != OPNG3_MAGIC:
            raise ValueError(f"{ple_path}: bad magic {magic!r} != {OPNG3_MAGIC!r}")
        version, flags, trellis_k, head_dim, row_bytes, num_heads, n_shards, mul1 = unpacked[1:9]
        eos_id, ngram_size = unpacked[9:11]
        shard_rows, total_rows, data_off, data_bytes, hb_off, hb_bytes = unpacked[11:17]
        multipliers = list(unpacked[17:20])
        head_sizes = list(unpacked[20:36])
        head_offsets = list(unpacked[36:52])
        crc = unpacked[52]
        if version != OPNG3_VERSION:
            raise ValueError(f"{ple_path}: unsupported version {version}")
        if mul1 != MUL1_CODEBOOK_MAGIC:
            raise ValueError(f"{ple_path}: bad mul1 0x{mul1:08X}")
        calc_crc = po.fnv1a_64(hdr_raw[:OPNG3_PRE_CRC_SIZE])
        if calc_crc != crc:
            raise ValueError(f"{ple_path}: header CRC mismatch 0x{calc_crc:016X} != 0x{crc:016X}")
        if data_off % SECTOR_ALIGN != 0 or data_bytes != total_rows * row_bytes:
            raise ValueError(f"{ple_path}: invalid data_offset={data_off} or data_bytes={data_bytes}")
        expected_fsize = _align_up(data_off + data_bytes, SECTOR_ALIGN)
        if fsize != expected_fsize:
            raise ValueError(f"{ple_path}: file size {fsize} != expected {expected_fsize}")
        f.seek(hb_off)
        hb_raw = f.read(hb_bytes)
        if len(hb_raw) != num_heads * head_dim * 2:
            raise ValueError(f"{ple_path}: head_bias size mismatch")
        if sample_rows > 0 and total_rows > 0:
            f.seek(data_off)
            first_row = f.read(row_bytes)
            assert len(first_row) == row_bytes
            f.seek(data_off + (total_rows - 1) * row_bytes)
            last_row = f.read(row_bytes)
            assert len(last_row) == row_bytes
    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "trellis_k": trellis_k,
        "head_dim": head_dim,
        "row_bytes": row_bytes,
        "num_heads": num_heads,
        "n_shards": n_shards,
        "shard_rows": shard_rows,
        "total_rows": total_rows,
        "eos_token_id": eos_id,
        "ngram_size": ngram_size,
        "data_offset": data_off,
        "data_bytes": data_bytes,
        "head_bias_offset": hb_off,
        "head_bias_bytes": hb_bytes,
        "file_bytes": fsize,
        "header_crc_fnv1a": f"0x{crc:016X}",
        "multipliers": multipliers,
        "head_sizes": head_sizes,
        "head_offsets": head_offsets,
    }


def pack_ngram_ple_binary(
    ngram_path: Path,
    ple_out_path: Path,
    *,
    eos_token_id: int = 248044,
    ngram_size: int = 3,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Streams `ngram_embedding.safetensors` (128 shards x 62 B/row) into flat 4 KiB-aligned `OPNG3v01` `.ple`."""
    t0 = time.perf_counter()
    info = read_ngram_safetensors_meta(ngram_path)
    hb_raw = info["head_bias_raw"]
    hdr = pack_opng3_header(
        trellis_k=info["trellis_k"],
        head_dim=info["head_dim"],
        row_bytes=info["row_bytes"],
        num_heads=info["num_heads"],
        n_shards=info["n_shards"],
        eos_token_id=eos_token_id,
        ngram_size=ngram_size,
        shard_rows=info["shard_rows"],
        total_rows=info["total_rows"],
        multipliers=info["multipliers"],
        head_sizes=info["head_sizes"],
        head_offsets=info["head_offsets"],
        head_bias_bytes=len(hb_raw),
        data_offset=OPNG3_DATA_OFFSET,
        head_bias_offset=OPNG3_HEAD_BIAS_OFFSET,
    )

    ple_out_path.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256() if compute_sha256 else None
    chunk_bytes = 64 * 1024 * 1024  # 64 MiB sequential streaming buffer

    with ngram_path.open("rb") as src, ple_out_path.open("wb") as dst:
        def _write(buf: bytes) -> None:
            dst.write(buf)
            if sha is not None:
                sha.update(buf)

        _write(hdr)
        _write(hb_raw)
        pad_pre = OPNG3_DATA_OFFSET - (len(hdr) + len(hb_raw))
        assert pad_pre >= 0
        if pad_pre:
            _write(b"\x00" * pad_pre)

        # Merge adjacent contiguous shard ranges into a single sequential read stream!
        ranges = info["shard_ranges"]
        merged: list[list[int]] = []
        for start, length in ranges:
            if merged and merged[-1][0] + merged[-1][1] == start:
                merged[-1][1] += length
            else:
                merged.append([start, length])

        total_copied = 0
        total_expected = info["total_rows"] * info["row_bytes"]
        last_report = t0
        for start, length in merged:
            src.seek(start)
            rem = length
            while rem > 0:
                blk = src.read(min(chunk_bytes, rem))
                if not blk:
                    raise EOFError(f"Unexpected EOF in {ngram_path} at copied={total_copied}/{total_expected}")
                _write(blk)
                rem -= len(blk)
                total_copied += len(blk)
                now = time.perf_counter()
                if total_expected > (1 << 30) and (now - last_report) >= 10.0:
                    gib = total_copied / (1024.0 ** 3)
                    tot_gib = total_expected / (1024.0 ** 3)
                    mbps = (total_copied / (1024.0 ** 2)) / max(now - t0, 1e-6)
                    print(
                        f"[PACK_NG3_PLE] {gib:.2f}/{tot_gib:.2f} GiB ({100.0 * total_copied / total_expected:.1f}%) "
                        f"| {mbps:.1f} MiB/s",
                        flush=True,
                    )
                    last_report = now

        assert total_copied == total_expected, f"Copied {total_copied} != expected {total_expected}"
        cur = OPNG3_DATA_OFFSET + total_copied
        pad_eof = _align_up(cur, SECTOR_ALIGN) - cur
        if pad_eof:
            _write(b"\x00" * pad_eof)
        dst.flush()

    ver = verify_opng3_file(ple_out_path)
    elapsed = time.perf_counter() - t0
    if sha is not None:
        ver["sha256"] = sha.hexdigest()
    print(
        f"[PACK_NG3_PLE] Packed {info['total_rows']} rows x {info['row_bytes']} B "
        f"({ver['file_bytes'] / (1024.0 ** 3):.4f} GiB) -> {ple_out_path} in {elapsed:.1f}s "
        f"(CRC={ver['header_crc_fnv1a']})",
        flush=True,
    )
    return ver


def pack_flash_next_exl3_checkpoint(
    ckpt_dir: Path,
    out_path: Path | None,
    *,
    ple_out_path: Path | None = None,
    tiered_opme_path: Path | None = None,
    ngram_path: Path | None = None,
    model_name: str = "Qwen3.8-Flash-Next-125B-EXL3",
    hc_dtype: str = "int8",
    magic: bytes = po.JANE_MAGIC,
    dry_run: bool = False,
    verify_all_mul1: bool = True,
) -> dict[str, Any]:
    """Zero-re-quant EXL3 passthrough packer for Flash-Next / Agnes-3.1-Pro -> `.jane` v2 (+ optional `.opme` & `.ple`)."""
    if hc_dtype not in ("int8", "bf16", "fp16"):
        raise ValueError(f"Unsupported --hc-dtype={hc_dtype!r} (expected 'int8', 'bf16', or 'fp16')")
    assert magic in po.VALID_MAGICS
    if not dry_run and out_path is None:
        raise ValueError("out_path is required unless dry_run=True")

    t0 = time.perf_counter()
    cfg = _parse_flash_next_config(ckpt_dir)
    n_layers = cfg["n_layers"]
    layer_types = cfg["layer_types"]
    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    E = cfg["n_experts"]
    hc_count = cfg["hc_count"]
    ple_layer_idx = cfg["ple_layer_idx"]

    resolved_ngram = ngram_path if ngram_path is not None else (ckpt_dir / "ngram_embedding.safetensors")
    ng3_info: dict[str, Any] | None = None
    if resolved_ngram.exists():
        ng3_info = read_ngram_safetensors_meta(resolved_ngram)
    elif ple_out_path is not None:
        raise FileNotFoundError(f"--ple-out requested but missing {resolved_ngram}")

    rd = pm.CheckpointReader(ckpt_dir)
    try:
        pfx = "model.language_model." if rd.has("model.language_model.embed_tokens.trellis") else "model."
        if not rd.has(f"{pfx}embed_tokens.trellis"):
            raise ValueError(f"Missing '{pfx}embed_tokens.trellis' in {ckpt_dir}")
        if not rd.has(f"{pfx}embed_tokens.signs"):
            raise ValueError(f"Missing '{pfx}embed_tokens.signs' in {ckpt_dir}")

        counts: dict[str, Any] = {
            "exl3_dense_linears": 0,
            "exl3_moe_banks": 0,
            "hc_int8_row": 0,
            "hc_bf16": 0,
            "hc_fp16": 0,
            "fp16_weights": 0,
            "bf16_weights": 0,
            "fp32_params": 0,
            "verified_mul1_markers": 0,
            "skipped_vision_or_mtp": 0,
            "total_payload_bytes": 0,
            "total_jane_tensors": 0,
        }
        bitrate_hist: dict[str, int] = {}
        layer_expert_bits_x2: dict[str, int] = {}
        tiered_layer_ops: list[tuple[int, str, int]] = []
        tiered_bits_x2: int | None = None
        if tiered_opme_path is not None:
            if (H % 128) != 0 or (cfg["moe_intermediate"] % 128) != 0:
                raise ValueError(
                    f"--tiered-opme requires H ({H}) and moe_intermediate ({cfg['moe_intermediate']}) % 128 == 0"
                )

        # Phase 1: Header-only planning & validation pass (computes exact directory & metadata before bulk I/O!)
        plan_ops: list[tuple[str, Any]] = []
        writer = None if dry_run else _StreamingJaneWriter(out_path, magic=magic)

        def plan_tensor(name: str, fmt: int, shape: list[int], nbytes: int) -> None:
            counts["total_payload_bytes"] += int(nbytes)
            counts["total_jane_tensors"] += 1
            if writer is not None:
                writer.plan(name, fmt, shape, nbytes)

        def plan_fp32(dst_name: str, src_key: str, *, shape_override: list[int] | None = None, add_one: bool = False) -> None:
            _, sh, _ = rd.info(src_key)
            rd.consumed.add(src_key)
            out_sh = shape_override if shape_override is not None else sh
            nb = int(np.prod(out_sh)) * 4
            plan_tensor(dst_name, po.FMT_FP32, out_sh, nb)
            plan_ops.append(("fp32", (dst_name, src_key, out_sh, add_one)))
            counts["fp32_params"] += 1

        def plan_fp16(dst_name: str, src_key: str, *, shape_override: list[int] | None = None) -> None:
            dt, sh, nb = rd.info(src_key)
            rd.consumed.add(src_key)
            out_sh = shape_override if shape_override is not None else sh
            out_nb = int(np.prod(out_sh)) * 2
            plan_tensor(dst_name, FMT_FP16, out_sh, out_nb)
            plan_ops.append(("fp16", (dst_name, src_key, out_sh, dt == "F16")))
            counts["fp16_weights"] += 1

        def plan_bf16(dst_name: str, src_key: str, *, shape_override: list[int] | None = None) -> None:
            dt, sh, _ = rd.info(src_key)
            rd.consumed.add(src_key)
            out_sh = shape_override if shape_override is not None else sh
            out_nb = int(np.prod(out_sh)) * 2
            plan_tensor(dst_name, po.FMT_BF16, out_sh, out_nb)
            plan_ops.append(("bf16", (dst_name, src_key, out_sh, dt == "BF16")))
            counts["bf16_weights"] += 1

        def plan_hc_mat(dst_base: str, src_key: str) -> None:
            dt, sh, _ = rd.info(src_key)
            rd.consumed.add(src_key)
            if len(sh) != 2:
                raise ValueError(f"{src_key}: expected 2D HC matrix, got {sh}")
            rows, cols = int(sh[0]), int(sh[1])
            if hc_dtype == "int8":
                plan_tensor(f"{dst_base}.q8", po.FMT_INT8_ROW, [rows, cols], rows * cols)
                plan_tensor(f"{dst_base}.sc", po.FMT_FP32, [rows], rows * 4)
                plan_ops.append(("hc_int8", (dst_base, src_key)))
                counts["hc_int8_row"] += 1
            elif hc_dtype == "bf16":
                plan_tensor(dst_base, po.FMT_BF16, [rows, cols], rows * cols * 2)
                plan_ops.append(("bf16", (dst_base, src_key, [rows, cols], dt == "BF16")))
                counts["hc_bf16"] += 1
            else:
                plan_tensor(dst_base, FMT_FP16, [rows, cols], rows * cols * 2)
                plan_ops.append(("fp16", (dst_base, src_key, [rows, cols], dt == "F16")))
                counts["hc_fp16"] += 1

        def plan_exl3_linear(dst_base: str, src_base: str) -> None:
            mk, tk, uk, vk = f"{src_base}.mul1", f"{src_base}.trellis", f"{src_base}.suh", f"{src_base}.svh"
            if not rd.has(mk):
                raise ValueError(f"Missing EXL3 mul1 marker '{mk}'")
            m_dt, m_sh, m_nb = rd.info(mk)
            _validate_mul1_value(mk, m_dt, m_sh, None, m_nb, must_read=False)
            rd.consumed.update((mk, tk, uk, vk))
            counts["verified_mul1_markers"] += 1

            t_dt, t_sh, t_nb = rd.info(tk)
            u_dt, u_sh, u_nb = rd.info(uk)
            v_dt, v_sh, v_nb = rd.info(vk)
            if u_dt != "F16" or len(u_sh) != 1 or v_dt != "F16" or len(v_sh) != 1:
                raise ValueError(f"{src_base}: bad suh/svh dtype/shape: {u_dt}{u_sh}, {v_dt}{v_sh}")
            bits_x2 = _validate_trellis_shape(tk, t_dt, t_sh, u_sh[0], v_sh[0])
            bpw_key = f"{bits_x2 / 2.0:.1f}"
            bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + 1

            plan_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, t_sh, t_nb)
            plan_tensor(f"{dst_base}.suh", FMT_FP16, u_sh, u_nb)
            plan_tensor(f"{dst_base}.svh", FMT_FP16, v_sh, v_nb)
            plan_ops.append(("exl3_linear", (dst_base, src_base)))
            counts["exl3_dense_linears"] += 1

        def plan_exl3_expert_bank(dst_base: str, layer_mlp_src: str, proj_name: str, li: int) -> int:
            e0 = f"{layer_mlp_src}.experts.0.{proj_name}"
            t_dt0, t_sh0, t_nb0 = rd.info(f"{e0}.trellis")
            u_dt0, u_sh0, u_nb0 = rd.info(f"{e0}.suh")
            v_dt0, v_sh0, v_nb0 = rd.info(f"{e0}.svh")
            if u_dt0 != "F16" or len(u_sh0) != 1 or v_dt0 != "F16" or len(v_sh0) != 1:
                raise ValueError(f"{e0}: bad suh/svh dtype/shape: {u_dt0}{u_sh0}, {v_dt0}{v_sh0}")
            bits_x2 = _validate_trellis_shape(f"{e0}.trellis", t_dt0, t_sh0, u_sh0[0], v_sh0[0])
            bpw_key = f"{bits_x2 / 2.0:.1f}"
            bitrate_hist[bpw_key] = bitrate_hist.get(bpw_key, 0) + E

            for e in range(E):
                eb = f"{layer_mlp_src}.experts.{e}.{proj_name}"
                mk = f"{eb}.mul1"
                if not rd.has(mk):
                    raise ValueError(f"Missing EXL3 mul1 marker '{mk}'")
                m_dt, m_sh, m_nb = rd.info(mk)
                _validate_mul1_value(mk, m_dt, m_sh, None, m_nb, must_read=False)
                t_dt, t_sh, _ = rd.info(f"{eb}.trellis")
                u_dt, u_sh, _ = rd.info(f"{eb}.suh")
                v_dt, v_sh, _ = rd.info(f"{eb}.svh")
                if (t_dt, t_sh) != (t_dt0, t_sh0) or (u_dt, u_sh) != (u_dt0, u_sh0) or (v_dt, v_sh) != (v_dt0, v_sh0):
                    raise ValueError(
                        f"Non-uniform expert shape/bitrate in {layer_mlp_src}.{proj_name} at e={e}: "
                        f"{(t_dt, t_sh)} vs {(t_dt0, t_sh0)}"
                    )
                rd.consumed.update((mk, f"{eb}.trellis", f"{eb}.suh", f"{eb}.svh"))
                counts["verified_mul1_markers"] += 1

            k_tiles, n_tiles, last_dim = t_sh0
            k_dim, n_dim = u_sh0[0], v_sh0[0]
            if tiered_opme_path is None:
                plan_tensor(f"{dst_base}.trellis", FMT_EXL3_MUL1, [E, k_tiles, n_tiles, last_dim], E * t_nb0)
                plan_tensor(f"{dst_base}.suh", FMT_FP16, [E, k_dim], E * u_nb0)
                plan_tensor(f"{dst_base}.svh", FMT_FP16, [E, n_dim], E * v_nb0)
                plan_ops.append(("exl3_bank", (dst_base, layer_mlp_src, proj_name, t_nb0, u_nb0, v_nb0)))
            counts["exl3_moe_banks"] += 1
            return bits_x2

        # 1) Top-level: native EXL3 K=4 trellis embed_tokens + final_hc (NO final_norm!) + lm_head
        et_dt, et_sh, et_nb = rd.info(f"{pfx}embed_tokens.trellis")
        es_dt, es_sh, es_nb = rd.info(f"{pfx}embed_tokens.signs")
        if et_dt not in ("I16", "U16") or len(et_sh) != 2 or et_sh[0] != V:
            raise ValueError(f"embed_tokens.trellis: expected I16 [{V}, words], got {et_dt} {et_sh}")
        if es_dt != "F16" or len(es_sh) != 2 or es_sh[0] * es_sh[1] != H:
            raise ValueError(f"embed_tokens.signs: expected F16 [H/256, 256] matching H={H}, got {es_dt} {es_sh}")
        expected_emb_words = es_sh[0] * (1 + (es_sh[1] * 4) // 16)
        if et_sh[1] != expected_emb_words:
            raise ValueError(f"embed_tokens.trellis cols {et_sh[1]} != expected K=4 ring words {expected_emb_words}")
        rd.consumed.update((f"{pfx}embed_tokens.trellis", f"{pfx}embed_tokens.signs"))
        plan_tensor("embed_tokens.trellis", FMT_EXL3_MUL1, et_sh, et_nb)
        plan_tensor("embed_tokens.signs", FMT_FP16, es_sh, es_nb)
        plan_ops.append(("raw_copy", ("embed_tokens.trellis", f"{pfx}embed_tokens.trellis")))
        plan_ops.append(("raw_copy", ("embed_tokens.signs", f"{pfx}embed_tokens.signs")))

        fhc = f"{pfx}hyper_connection_mixer"
        plan_fp32("final_hc.gamma", f"{fhc}.hc_norm.weight", shape_override=[hc_count, H], add_one=True)
        plan_hc_mat("final_hc.w_down", f"{fhc}.input_mix_weight_down.weight")
        plan_hc_mat("final_hc.w_up", f"{fhc}.input_mix_weight_up.weight")

        lm_base = "lm_head" if rd.has("lm_head.trellis") else f"{pfx}lm_head"
        plan_exl3_linear("lm_head", lm_base)

        # 2) Layer-1 PLE ops (GPU-resident in .jane) + head_bias from ngram_embedding.safetensors
        ple_params_meta: dict[str, Any] | None = None
        if ple_layer_idx >= 0:
            ple_src = f"{pfx}layers.{ple_layer_idx}.ple"
            if not rd.has(f"{ple_src}.key_proj.weight"):
                raise ValueError(f"Expected PLE ops at Layer {ple_layer_idx} ('{ple_src}.key_proj.weight'), not found!")
            if ng3_info is not None:
                hb_raw = ng3_info["head_bias_raw"]
                plan_tensor("ple.head_bias", FMT_FP16, ng3_info["head_bias_shape"], len(hb_raw))
                plan_ops.append(("bytes_literal", ("ple.head_bias", hb_raw)))
                counts["fp16_weights"] += 1
                ple_params_meta = {
                    "format": "opng3_v1",
                    "layer_idx": ple_layer_idx,
                    "embed_dim": cfg["ple_embed_dim"],
                    "num_heads": ng3_info["num_heads"],
                    "head_dim": ng3_info["head_dim"],
                    "trellis_k": ng3_info["trellis_k"],
                    "row_bytes": ng3_info["row_bytes"],
                    "n_shards": ng3_info["n_shards"],
                    "shard_rows": ng3_info["shard_rows"],
                    "total_rows": ng3_info["total_rows"],
                    "eos_token_id": cfg["ple_eos_token_id"],
                    "ngram_size": cfg["ple_ngram_size"],
                    "conv_dilation": cfg["ple_conv_dilation"],
                    "multipliers": ng3_info["multipliers"],
                    "head_sizes": ng3_info["head_sizes"],
                    "head_offsets": ng3_info["head_offsets"],
                }
            plan_fp16("ple.key_proj.weight", f"{ple_src}.key_proj.weight")
            plan_fp16("ple.value_proj.weight", f"{ple_src}.value_proj.weight")
            plan_fp32("ple.norm_key.weight", f"{ple_src}.norm_key.weight", shape_override=[hc_count, H], add_one=True)
            plan_fp32("ple.norm_query.weight", f"{ple_src}.norm_query.weight", shape_override=[hc_count, H], add_one=True)
            plan_fp32("ple.norm_conv.weight", f"{ple_src}.norm_conv.weight", shape_override=[hc_count, H], add_one=True)
            _, pc_sh, _ = rd.info(f"{ple_src}.conv1d.weight")
            pc_out_sh = [pc_sh[0], pc_sh[2]] if (len(pc_sh) == 3 and pc_sh[1] == 1) else pc_sh
            plan_fp16("ple.conv_w", f"{ple_src}.conv1d.weight", shape_override=pc_out_sh)

        # 3) All L decoder layers
        for li in range(n_layers):
            lp = f"{pfx}layers.{li}"
            op = f"layers.{li}"
            lt = layer_types[li]

            for src_sub, dst_sub in (("attn_hyper_connection", "attn_hc"), ("mlp_hyper_connection", "mlp_hc")):
                sp = f"{lp}.{src_sub}"
                plan_fp32(f"{op}.{dst_sub}.gamma", f"{sp}.hc_norm.weight", shape_override=[hc_count, H], add_one=True)
                plan_hc_mat(f"{op}.{dst_sub}.w_down", f"{sp}.input_mix_weight_down.weight")
                plan_hc_mat(f"{op}.{dst_sub}.w_up", f"{sp}.input_mix_weight_up.weight")
                plan_hc_mat(f"{op}.{dst_sub}.w_inj", f"{sp}.block_inject_weight.weight")

            if lt == "GDN":
                plan_exl3_linear(f"{op}.gdn.in_proj_qkv", f"{lp}.linear_attn.in_proj_qkv")
                plan_exl3_linear(f"{op}.gdn.in_proj_z", f"{lp}.linear_attn.in_proj_z")
                plan_exl3_linear(f"{op}.gdn.out_proj", f"{lp}.linear_attn.out_proj")
                plan_fp16(f"{op}.gdn.in_proj_a.weight", f"{lp}.linear_attn.in_proj_a.weight")
                plan_fp16(f"{op}.gdn.in_proj_b.weight", f"{lp}.linear_attn.in_proj_b.weight")
                _, cw_sh, _ = rd.info(f"{lp}.linear_attn.conv1d.weight")
                cw_out_sh = [cw_sh[0], cw_sh[2]] if (len(cw_sh) == 3 and cw_sh[1] == 1) else cw_sh
                plan_bf16(f"{op}.gdn.conv_w", f"{lp}.linear_attn.conv1d.weight", shape_override=cw_out_sh)
                plan_fp32(f"{op}.gdn.A_log", f"{lp}.linear_attn.A_log", add_one=False)
                plan_fp32(f"{op}.gdn.dt_bias", f"{lp}.linear_attn.dt_bias", add_one=False)
                # GDN RMSNormGated is 1-centered standard `w` (NO +1.0!)
                plan_fp32(f"{op}.gdn.norm_w", f"{lp}.linear_attn.norm.weight", add_one=False)
            elif lt == "QSA":
                plan_exl3_linear(f"{op}.qsa.q_proj", f"{lp}.self_attn.q_proj")
                plan_exl3_linear(f"{op}.qsa.k_proj", f"{lp}.self_attn.k_proj")
                plan_exl3_linear(f"{op}.qsa.v_proj", f"{lp}.self_attn.v_proj")
                plan_exl3_linear(f"{op}.qsa.o_proj", f"{lp}.self_attn.o_proj")
                plan_fp32(f"{op}.qsa.q_norm", f"{lp}.self_attn.q_norm.weight", add_one=True)
                plan_fp32(f"{op}.qsa.k_norm", f"{lp}.self_attn.k_norm.weight", add_one=True)
                plan_exl3_linear(f"{op}.qsa.indexer.index_qk_proj", f"{lp}.self_attn.indexer.index_qk_proj")
                plan_fp32(f"{op}.qsa.indexer.q_layernorm.weight", f"{lp}.self_attn.indexer.q_layernorm.weight", add_one=True)
                plan_fp32(f"{op}.qsa.indexer.k_layernorm.weight", f"{lp}.self_attn.indexer.k_layernorm.weight", add_one=True)
            else:
                raise ValueError(f"Unsupported layer_type {lt!r} at L{li}")

            plan_fp16(f"{op}.mlp.gate.weight", f"{lp}.mlp.gate.weight")
            _, sg_sh, _ = rd.info(f"{lp}.mlp.shared_expert_gate.weight")
            sg_out_sh = [int(np.prod(sg_sh))]
            plan_fp16(f"{op}.mlp.shared_expert_gate.weight", f"{lp}.mlp.shared_expert_gate.weight", shape_override=sg_out_sh)
            plan_exl3_linear(f"{op}.mlp.shared_expert.gate_proj", f"{lp}.mlp.shared_expert.gate_proj")
            plan_exl3_linear(f"{op}.mlp.shared_expert.up_proj", f"{lp}.mlp.shared_expert.up_proj")
            plan_exl3_linear(f"{op}.mlp.shared_expert.down_proj", f"{lp}.mlp.shared_expert.down_proj")

            bx_g = plan_exl3_expert_bank(f"{op}.mlp.experts_gate", f"{lp}.mlp", "gate_proj", li)
            bx_u = plan_exl3_expert_bank(f"{op}.mlp.experts_up", f"{lp}.mlp", "up_proj", li)
            bx_d = plan_exl3_expert_bank(f"{op}.mlp.experts_down", f"{lp}.mlp", "down_proj", li)
            if not (bx_g == bx_u == bx_d):
                raise ValueError(f"L{li}: mismatched MoE bits_x2 across gate/up/down: {bx_g}/{bx_u}/{bx_d}")
            layer_expert_bits_x2[str(li)] = bx_g
            if tiered_opme_path is not None:
                if tiered_bits_x2 is None:
                    tiered_bits_x2 = bx_g
                elif tiered_bits_x2 != bx_g:
                    raise ValueError(
                        f"--tiered-opme (OPMEv001 v2) requires uniform expert bitrate across all layers, "
                        f"but L{li} has bits_x2={bx_g} vs earlier bits_x2={tiered_bits_x2}"
                    )
                tiered_layer_ops.append((li, f"{lp}.mlp", bx_g))

        # 4) Strict unconsumed key audit (ZERO silent skips except vision, MTP, & sidecar ng3 PLE table!)
        unexpected: list[str] = []
        for k in rd.weight_map:
            if k in rd.consumed:
                continue
            if _should_skip_key(k) or ".ple_embedding.ngram_embedding." in k:
                counts["skipped_vision_or_mtp"] += 1
            else:
                unexpected.append(k)
        if unexpected:
            raise ValueError(f"Unexpected unconsumed checkpoint keys ({len(unexpected)}): {unexpected[:10]}")

        is_mini = n_layers <= 8 and H <= 512
        opme_layout: dict[str, int] | None = None
        if tiered_opme_path is not None:
            assert tiered_bits_x2 is not None
            opme_layout = paf.compute_opme_layout(
                H, cfg["moe_intermediate"], paf.SLAB_QUANT_EXL3, exl3_bits_x2=tiered_bits_x2, act_kind=0
            )

        model_shape_v2 = build_flash_next_v2_model_shape_meta(
            name=model_name,
            n_layers=n_layers,
            hidden_size=H,
            vocab_size=V,
            hc_count=hc_count,
            hc_lowrank=cfg["hc_lowrank"],
            n_experts=E,
            moe_top_k=cfg["moe_top_k"],
            moe_intermediate=cfg["moe_intermediate"],
            shared_intermediate=cfg["shared_intermediate"],
            gdn_k_heads=cfg["gdn_k_heads"],
            gdn_v_heads=cfg["gdn_v_heads"],
            gdn_head_dim=cfg["gdn_head_dim"],
            qsa_q_heads=cfg["qsa_q_heads"],
            qsa_kv_heads=cfg["qsa_kv_heads"],
            qsa_head_dim=cfg["qsa_head_dim"],
            idx_n_heads=cfg["idx_n_heads"],
            idx_head_dim=cfg["idx_head_dim"],
            idx_compress_ratio=cfg["idx_compress_ratio"],
            idx_budget=cfg["idx_budget"],
            rope_rot_dim=cfg["rope_rot_dim"],
            rope_theta=cfg["rope_theta"],
            rope_factor=cfg["rope_factor"],
            rope_orig_max_pos=cfg["rope_orig_max_pos"],
            rms_norm_eps=cfg["rms_norm_eps"],
            ple_layer_idx=ple_layer_idx,
            ple_embed_dim=cfg["ple_embed_dim"],
            ple_conv_dilation=cfg["ple_conv_dilation"],
            ple_ngram_size=cfg["ple_ngram_size"],
            ple_heads_per_ngram=cfg["ple_heads_per_ngram"],
            ple_ng3_heads=ng3_info["num_heads"] if ng3_info is not None else 16,
            ple_ng3_head_dim=ng3_info["head_dim"] if ng3_info is not None else 160,
            ple_ng3_row_bytes=ng3_info["row_bytes"] if ng3_info is not None else 62,
            expert_tier="pinned_ram_rotation" if tiered_opme_path is not None else "vram_resident",
            layer_types=layer_types,
            eos_token_ids=cfg["eos_token_ids"],
            max_context_tokens=cfg["max_context_tokens"],
        )

        hc_fmt_label = {"int8": "int8_row", "bf16": "bf16", "fp16": "fp16"}[hc_dtype]
        hc_quant_id = {"int8": po.FMT_INT8_ROW, "bf16": po.FMT_BF16, "fp16": FMT_FP16}[hc_dtype]

        meta: dict[str, Any] = {
            "arch": "flash_next_exl3",
            "optc_version": 1,
            "schema_version": 2,
            "arch_family": "flash_next_exl3",
            "tokenizer_type": "qwen4_bpe",
            "chat_template": "qwen4",
            "source_format": "exl3_mul1",
            "exl3_codebook": "mul1",
            "exl3_mul1_magic": f"0x{MUL1_CODEBOOK_MAGIC:08X}",
            "exl3_had_size": 128,
            "n_layers": n_layers,
            "hidden_size": H,
            "vocab_size": V,
            "dense_quant": "exl3_mul1",
            "expert_quant": "exl3_mul1",
            "lm_head_quant": "exl3_mul1",
            "embed_quant": "exl3_ring_k4",
            "hc_fmt": hc_fmt_label,
            "hc_quant": hc_quant_id,
            "default_arena_bytes": (128 * 1024 * 1024) if is_mini else (29 * 1024 * 1024 * 1024),
            "default_max_ctx": 512 if is_mini else cfg["max_context_tokens"],
            "rope_factor": cfg["rope_factor"],
            "rope_orig_max_pos": cfg["rope_orig_max_pos"],
            "bitrate_hist": bitrate_hist,
            "layer_expert_bits_x2": layer_expert_bits_x2,
            "counts": counts,
            "model_shape": model_shape_v2,
        }
        if tiered_opme_path is not None:
            assert opme_layout is not None and tiered_bits_x2 is not None
            meta["expert_tier"] = "pinned_ram_rotation"
            meta["tiered_opme_file"] = tiered_opme_path.name
            meta["tiered_opme_bits_x2"] = int(tiered_bits_x2)
            meta["tiered_opme_slab_bytes"] = int(opme_layout["slab_bytes"])
        if ple_params_meta is not None:
            meta["ple_params"] = ple_params_meta
        if ple_out_path is not None:
            meta["ple_file"] = ple_out_path.name
        if (ckpt_dir / "tokenizer.json").exists():
            meta["tokenizer_file"] = "tokenizer.json"

        if dry_run:
            # Verify first mul1 scalar on disk in dry-run too
            lm_mk = f"{lm_base}.mul1"
            m_dt, m_sh, m_raw = rd.read_raw(lm_mk)
            _validate_mul1_value(lm_mk, m_dt, m_sh, m_raw, len(m_raw), must_read=True)
            elapsed = time.perf_counter() - t0
            opme_note = ""
            if opme_layout is not None:
                opme_bytes = 4096 + n_layers * E * opme_layout["slab_bytes"]
                opme_note = (
                    f", tiered_opme={opme_bytes / (1024.0 ** 3):.4f} GiB "
                    f"(slab={opme_layout['slab_bytes']} B, bits_x2={tiered_bits_x2})"
                )
            print(
                f"[DRY_RUN_FLASH_NEXT] Verified {model_name} ({n_layers}L, hc={hc_fmt_label}, "
                f"{counts['total_jane_tensors']} .jane tensors, "
                f"{counts['total_payload_bytes'] / (1024.0 ** 3):.4f} GiB payload"
                f"{opme_note}, "
                f"skipped={counts['skipped_vision_or_mtp']}, bitrates={bitrate_hist}) in {elapsed:.2f}s",
                flush=True,
            )
            return {"dry_run": True, "meta": meta, "counts": counts}

        # Phase 2: Stream tensors directly into out_path (4 KiB-aligned payload start & EOF, zero temp file!)
        assert writer is not None and out_path is not None
        writer.begin(meta)
        try:
            def _check_mul1_disk(src_base: str) -> None:
                if not verify_all_mul1:
                    return
                mk = f"{src_base}.mul1"
                dt, sh, raw = rd.read_raw(mk)
                _validate_mul1_value(mk, dt, sh, raw, len(raw), must_read=True)

            banks_done = 0
            total_banks = n_layers * 3
            for op_kind, op_args in plan_ops:
                if op_kind == "raw_copy":
                    dst_name, src_key = op_args
                    _, _, raw = rd.read_raw(src_key)
                    writer.write_next(dst_name, raw)
                elif op_kind == "bytes_literal":
                    dst_name, raw = op_args
                    writer.write_next(dst_name, raw)
                elif op_kind == "fp32":
                    dst_name, src_key, out_sh, add_one = op_args
                    arr = rd.read_f32(src_key)
                    if add_one:
                        if len(out_sh) == 2 and out_sh[0] == hc_count and out_sh[1] == H:
                            arr = _ensure_4_h_gamma_np(arr, H, hc_count=hc_count, add_one=True)
                        else:
                            arr = (arr + np.float32(1.0)).astype(np.float32)
                    arr = np.ascontiguousarray(arr.reshape(out_sh), dtype=np.float32)
                    writer.write_next(dst_name, arr.tobytes())
                elif op_kind == "fp16":
                    dst_name, src_key, out_sh, is_f16 = op_args
                    if is_f16:
                        _, _, raw = rd.read_raw(src_key)
                        writer.write_next(dst_name, raw)
                    else:
                        arr = np.ascontiguousarray(rd.read_f32(src_key).reshape(out_sh), dtype=np.float16)
                        writer.write_next(dst_name, arr.tobytes())
                elif op_kind == "bf16":
                    dst_name, src_key, out_sh, is_bf16 = op_args
                    if is_bf16:
                        _, _, raw = rd.read_raw(src_key)
                        writer.write_next(dst_name, raw)
                    else:
                        arr = rd.read_f32(src_key).reshape(out_sh)
                        writer.write_next(dst_name, pm._f32_to_bf16_bytes(arr))
                elif op_kind == "hc_int8":
                    dst_base, src_key = op_args
                    arr = rd.read_f32(src_key)
                    q8_b, sc_b = _pack_int8_row_f32(arr)
                    writer.write_next(f"{dst_base}.q8", q8_b)
                    writer.write_next(f"{dst_base}.sc", sc_b)
                elif op_kind == "exl3_linear":
                    dst_base, src_base = op_args
                    _check_mul1_disk(src_base)
                    _, _, t_raw = rd.read_raw(f"{src_base}.trellis")
                    _, _, u_raw = rd.read_raw(f"{src_base}.suh")
                    _, _, v_raw = rd.read_raw(f"{src_base}.svh")
                    writer.write_next(f"{dst_base}.trellis", t_raw)
                    writer.write_next(f"{dst_base}.suh", u_raw)
                    writer.write_next(f"{dst_base}.svh", v_raw)
                elif op_kind == "exl3_bank":
                    dst_base, layer_mlp_src, proj_name, t_nb0, u_nb0, v_nb0 = op_args
                    t_buf = bytearray(E * t_nb0)
                    u_buf = bytearray(E * u_nb0)
                    v_buf = bytearray(E * v_nb0)
                    t_mv, u_mv, v_mv = memoryview(t_buf), memoryview(u_buf), memoryview(v_buf)
                    # Physical (shard, offset) order -> 100% sequential HDD reads!
                    order = sorted(
                        range(E),
                        key=lambda e: _shard_offset(rd, f"{layer_mlp_src}.experts.{e}.{proj_name}.trellis"),
                    )
                    for e in order:
                        eb = f"{layer_mlp_src}.experts.{e}.{proj_name}"
                        _check_mul1_disk(eb)
                        _, _, t_raw = rd.read_raw(f"{eb}.trellis")
                        _, _, u_raw = rd.read_raw(f"{eb}.suh")
                        _, _, v_raw = rd.read_raw(f"{eb}.svh")
                        t_mv[e * t_nb0 : (e + 1) * t_nb0] = t_raw
                        u_mv[e * u_nb0 : (e + 1) * u_nb0] = u_raw
                        v_mv[e * v_nb0 : (e + 1) * v_nb0] = v_raw
                    writer.write_next(f"{dst_base}.trellis", bytes(t_buf))
                    writer.write_next(f"{dst_base}.suh", bytes(u_buf))
                    writer.write_next(f"{dst_base}.svh", bytes(v_buf))
                    banks_done += 1
                    if n_layers >= 16 and (banks_done % 12 == 0 or banks_done == total_banks):
                        elapsed_s = time.perf_counter() - t0
                        print(
                            f"[PACK_FLASH_NEXT] MoE banks {banks_done}/{total_banks} "
                            f"(L{banks_done // 3}/{n_layers}) | {elapsed_s:.1f}s",
                            flush=True,
                        )
                else:
                    raise RuntimeError(f"Unknown plan op: {op_kind}")

            w_stats = writer.finish()
        except BaseException:
            writer.abort()
            raise

        total_elapsed = time.perf_counter() - t0
        print(
            f"[PACK_FLASH_NEXT] Packed {model_name} ({n_layers}L, hc={hc_fmt_label}, "
            f"{w_stats['n_tensors']} tensors, data_off={w_stats['data_offset']}, "
            f"{w_stats['total_file_bytes'] / (1024.0 ** 3):.4f} GiB) -> {out_path} in {total_elapsed:.1f}s",
            flush=True,
        )

        opme_result: dict[str, Any] | None = None
        if tiered_opme_path is not None:
            assert opme_layout is not None and tiered_bits_x2 is not None
            slab_b = int(opme_layout["slab_bytes"])
            tiered_opme_path.parent.mkdir(parents=True, exist_ok=True)
            opme_hdr = paf.build_opme_header_page(
                num_layers=n_layers,
                num_experts=E,
                hidden_dim=H,
                inter_dim=cfg["moe_intermediate"],
                slab_bytes=slab_b,
                quant_kind=paf.SLAB_QUANT_EXL3,
                exl3_bits_x2=tiered_bits_x2,
                act_kind=0,
            )
            t_opme0 = time.perf_counter()
            slab_buf = bytearray(slab_b)
            slab_mv = memoryview(slab_buf)
            try:
                with tiered_opme_path.open("wb") as ofh:
                    ofh.write(opme_hdr)
                    for li, layer_mlp_src, _ in tiered_layer_ops:
                        for e in range(E):
                            slab_buf[:] = b"\x00" * slab_b
                            for proj_name, t_key, u_key, v_key in (
                                ("gate_proj", "gate_trellis_off", "gate_suh_off", "gate_svh_off"),
                                ("up_proj", "up_trellis_off", "up_suh_off", "up_svh_off"),
                                ("down_proj", "down_trellis_off", "down_suh_off", "down_svh_off"),
                            ):
                                eb = f"{layer_mlp_src}.experts.{e}.{proj_name}"
                                _check_mul1_disk(eb)
                                _, _, t_raw = rd.read_raw(f"{eb}.trellis")
                                _, _, u_raw = rd.read_raw(f"{eb}.suh")
                                _, _, v_raw = rd.read_raw(f"{eb}.svh")
                                toff = opme_layout[t_key]
                                uoff = opme_layout[u_key]
                                voff = opme_layout[v_key]
                                slab_mv[toff : toff + len(t_raw)] = t_raw
                                slab_mv[uoff : uoff + len(u_raw)] = u_raw
                                slab_mv[voff : voff + len(v_raw)] = v_raw
                            ofh.write(slab_buf)
                        if n_layers >= 16 and ((li + 1) % 8 == 0 or (li + 1) == n_layers):
                            print(
                                f"[PACK_FLASH_NEXT_OPME] Layer {li + 1}/{n_layers} written | "
                                f"{time.perf_counter() - t_opme0:.1f}s",
                                flush=True,
                            )
            except BaseException:
                try:
                    tiered_opme_path.unlink(missing_ok=True)
                except OSError:
                    pass
                try:
                    if out_path is not None:
                        out_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            opme_sz = tiered_opme_path.stat().st_size
            opme_result = {
                "path": str(tiered_opme_path),
                "size_bytes": opme_sz,
                "slab_bytes": slab_b,
                "bits_x2": tiered_bits_x2,
                "num_layers": n_layers,
                "num_experts": E,
            }
            print(
                f"[PACK_FLASH_NEXT_OPME] Packed {n_layers}x{E} EXL3 slabs "
                f"(bits_x2={tiered_bits_x2}, slab={slab_b} B, {opme_sz / (1024.0 ** 3):.4f} GiB) -> "
                f"{tiered_opme_path} in {time.perf_counter() - t_opme0:.1f}s",
                flush=True,
            )

        ple_result: dict[str, Any] | None = None
        if ple_out_path is not None:
            ple_result = pack_ngram_ple_binary(
                resolved_ngram,
                ple_out_path,
                eos_token_id=cfg["ple_eos_token_id"],
                ngram_size=cfg["ple_ngram_size"],
            )

        return {
            "path": str(out_path),
            "meta": meta,
            "counts": counts,
            "write_stats": w_stats,
            "opme": opme_result,
            "ple": ple_result,
        }
    finally:
        rd.close()


def _read_jane_container(path: Path) -> tuple[dict[str, Any], dict[str, tuple[int, list[int], bytes]]]:
    raw = path.read_bytes()
    hdr_fmt = "<8sIIQQQQQ"
    ent_fmt = "<128sBBH4IQQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    ent_sz = struct.calcsize(ent_fmt)
    magic, ver, n_tens, dir_off, data_off, meta_off, meta_bytes, total_bytes = struct.unpack(hdr_fmt, raw[:hdr_sz])
    assert magic in po.VALID_MAGICS and ver == 1 and total_bytes == len(raw)
    assert meta_off % po.ALIGN == 0 and dir_off % po.ALIGN == 0
    assert data_off % SECTOR_ALIGN == 0 and total_bytes % SECTOR_ALIGN == 0
    meta = json.loads(raw[meta_off : meta_off + meta_bytes].decode("utf-8"))
    tens: dict[str, tuple[int, list[int], bytes]] = {}
    for i in range(n_tens):
        nb, fmt, ndim, _, s0, s1, s2, s3, off, nbytes, chk = struct.unpack(
            ent_fmt, raw[dir_off + i * ent_sz : dir_off + (i + 1) * ent_sz]
        )
        name = nb.split(b"\x00", 1)[0].decode("utf-8")
        assert off % po.ALIGN == 0
        payload = raw[off : off + nbytes]
        if chk != 0:
            assert po.fnv1a_64(payload) == chk, f"FNV-1a mismatch for {name}"
        tens[name] = (fmt, [s0, s1, s2, s3][:ndim], payload)
    return meta, tens


def run_self_test() -> None:
    """Pure-CPU self-test covering 4L Flash-Next (3 GDN + 1 QSA, L1 PLE, EXL3 K=4 embed,
    INT8_ROW & BF16 HC, 1.5/2.0 bpw stacked MoE banks, OPNG3v01 `.ple`, vision/MTP skip,
    bad-mul1 fail-loud, and 4 KiB-aligned `.jane` verification).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261220)

    L, H, R, V = 4, 256, 64, 512
    E, top_k, I_moe = 8, 4, 128
    Hk, Hv, Dg = 2, 6, 128
    Hq, Hkv, Dq = 4, 2, 256
    idx_h, idx_d = 4, 128
    ple_heads, ple_hdim, ple_shards, ple_srows = 16, 160, 4, 32
    ple_edim = ple_heads * ple_hdim  # 2560

    cfg_obj = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "num_hidden_layers": L,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hidden_size": H,
            "vocab_size": V,
            "hc_count": 4,
            "hc_lowrank": R,
            "num_experts": E,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": I_moe,
            "shared_expert_intermediate_size": I_moe,
            "linear_num_key_heads": Hk,
            "linear_num_value_heads": Hv,
            "linear_key_head_dim": Dg,
            "linear_value_head_dim": Dg,
            "num_attention_heads": Hq,
            "num_key_value_heads": Hkv,
            "head_dim": Dq,
            "indexer_n_heads": idx_h,
            "indexer_head_dim": idx_d,
            "indexer_compress_ratio": 4,
            "indexer_budget": 16,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
            "rms_norm_eps": 1e-6,
            "ple_layer_ids": [2],  # 1-based -> Layer 1!
            "ple_embed_dim": ple_edim,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "eos_token_id": 504,
            "max_position_embeddings": 2048,
        },
    }

    def _exl3_entry(st: dict[str, tuple[str, list[int], bytes]], base: str, k: int, n: int, bx2: int,
                    mul1_val: int = MUL1_CODEBOOK_MAGIC) -> None:
        tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * bx2), dtype=np.int16)
        suh = rng.standard_normal((k,)).astype(np.float16)
        svh = rng.standard_normal((n,)).astype(np.float16)
        st[f"{base}.trellis"] = ("I16", [k // 16, n // 16, 8 * bx2], tr.tobytes())
        st[f"{base}.suh"] = ("F16", [k], suh.tobytes())
        st[f"{base}.svh"] = ("F16", [n], svh.tobytes())
        st[f"{base}.mul1"] = ("I32", [], struct.pack("<I", mul1_val))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ck = td_p / "mock_flash_next"
        ck.mkdir()
        (ck / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")

        pfx = "model.language_model."
        st: dict[str, tuple[str, list[int], bytes]] = {}
        # Native K=4 embed_tokens trellis (H=256 -> 1 group of 256 -> 65 words)
        emb_tr = rng.integers(-32768, 32768, size=(V, 65), dtype=np.int16)
        emb_sg = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(1, 256))
        st[f"{pfx}embed_tokens.trellis"] = ("I16", [V, 65], emb_tr.tobytes())
        st[f"{pfx}embed_tokens.signs"] = ("F16", [1, 256], emb_sg.tobytes())

        fhc_w_down = rng.standard_normal((R, 4 * H)).astype(np.float16) * np.float16(0.05)
        st[f"{pfx}hyper_connection_mixer.hc_norm.weight"] = ("F16", [4 * H], rng.standard_normal((4 * H,)).astype(np.float16).tobytes())
        st[f"{pfx}hyper_connection_mixer.input_mix_weight_down.weight"] = ("F16", [R, 4 * H], fhc_w_down.tobytes())
        st[f"{pfx}hyper_connection_mixer.input_mix_weight_up.weight"] = ("F16", [4 * H, R], rng.standard_normal((4 * H, R)).astype(np.float16).tobytes())
        _exl3_entry(st, "lm_head", H, V, bx2=8)

        # Vision + MTP dummy tensors (must be skipped!)
        st["model.visual.patch_embed.proj.weight"] = ("BF16", [16, 16], pm._f32_to_bf16_bytes(np.zeros((16, 16), dtype=np.float32)))
        st["mtp.fc.weight"] = ("BF16", [16, 16], pm._f32_to_bf16_bytes(np.zeros((16, 16), dtype=np.float32)))

        for li in range(L):
            lp = f"{pfx}layers.{li}"
            for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
                st[f"{lp}.{sub}.hc_norm.weight"] = ("F16", [4 * H], rng.standard_normal((4 * H,)).astype(np.float16).tobytes())
                st[f"{lp}.{sub}.input_mix_weight_down.weight"] = ("F16", [R, 4 * H], (rng.standard_normal((R, 4 * H)) * 0.05).astype(np.float16).tobytes())
                st[f"{lp}.{sub}.input_mix_weight_up.weight"] = ("F16", [4 * H, R], (rng.standard_normal((4 * H, R)) * 0.05).astype(np.float16).tobytes())
                st[f"{lp}.{sub}.block_inject_weight.weight"] = ("F16", [4, 4 * H], (rng.standard_normal((4, 4 * H)) * 0.05).astype(np.float16).tobytes())

            if li == 1:
                st[f"{lp}.ple.key_proj.weight"] = ("F16", [4 * H, ple_edim], rng.standard_normal((4 * H, ple_edim)).astype(np.float16).tobytes())
                st[f"{lp}.ple.value_proj.weight"] = ("F16", [H, ple_edim], rng.standard_normal((H, ple_edim)).astype(np.float16).tobytes())
                st[f"{lp}.ple.norm_key.weight"] = ("BF16", [4 * H], pm._f32_to_bf16_bytes(rng.standard_normal((4 * H,)).astype(np.float32) * 0.1))
                st[f"{lp}.ple.norm_query.weight"] = ("BF16", [4 * H], pm._f32_to_bf16_bytes(rng.standard_normal((4 * H,)).astype(np.float32) * 0.1))
                st[f"{lp}.ple.norm_conv.weight"] = ("BF16", [4 * H], pm._f32_to_bf16_bytes(rng.standard_normal((4 * H,)).astype(np.float32) * 0.1))
                st[f"{lp}.ple.conv1d.weight"] = ("F16", [4 * H, 1, 4], rng.standard_normal((4 * H, 1, 4)).astype(np.float16).tobytes())

            if li < 3:
                c_qkv = (2 * Hk + Hv) * Dg
                c_z = Hv * Dg
                _exl3_entry(st, f"{lp}.linear_attn.in_proj_qkv", H, c_qkv, bx2=10)
                _exl3_entry(st, f"{lp}.linear_attn.in_proj_z", H, c_z, bx2=10)
                _exl3_entry(st, f"{lp}.linear_attn.out_proj", c_z, H, bx2=10)
                st[f"{lp}.linear_attn.in_proj_a.weight"] = ("F16", [Hv, H], rng.standard_normal((Hv, H)).astype(np.float16).tobytes())
                st[f"{lp}.linear_attn.in_proj_b.weight"] = ("F16", [Hv, H], rng.standard_normal((Hv, H)).astype(np.float16).tobytes())
                st[f"{lp}.linear_attn.conv1d.weight"] = ("BF16", [c_qkv, 1, 4], pm._f32_to_bf16_bytes(rng.standard_normal((c_qkv, 1, 4)).astype(np.float32)))
                st[f"{lp}.linear_attn.A_log"] = ("BF16", [Hv], pm._f32_to_bf16_bytes(rng.uniform(-1.0, 0.5, size=(Hv,)).astype(np.float32)))
                st[f"{lp}.linear_attn.dt_bias"] = ("BF16", [Hv], pm._f32_to_bf16_bytes(rng.uniform(-0.5, 0.5, size=(Hv,)).astype(np.float32)))
                st[f"{lp}.linear_attn.norm.weight"] = ("BF16", [Dg], pm._f32_to_bf16_bytes(np.full((Dg,), 0.95, dtype=np.float32)))
            else:
                _exl3_entry(st, f"{lp}.self_attn.q_proj", H, 2 * Hq * Dq, bx2=10)
                _exl3_entry(st, f"{lp}.self_attn.k_proj", H, Hkv * Dq, bx2=10)
                _exl3_entry(st, f"{lp}.self_attn.v_proj", H, Hkv * Dq, bx2=10)
                _exl3_entry(st, f"{lp}.self_attn.o_proj", Hq * Dq, H, bx2=10)
                st[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [Dq], pm._f32_to_bf16_bytes(np.full((Dq,), 0.25, dtype=np.float32)))
                st[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [Dq], pm._f32_to_bf16_bytes(np.full((Dq,), 0.25, dtype=np.float32)))
                _exl3_entry(st, f"{lp}.self_attn.indexer.index_qk_proj", H, (idx_h + 1) * idx_d, bx2=10)
                st[f"{lp}.self_attn.indexer.q_layernorm.weight"] = ("BF16", [idx_d], pm._f32_to_bf16_bytes(np.full((idx_d,), -0.05, dtype=np.float32)))
                st[f"{lp}.self_attn.indexer.k_layernorm.weight"] = ("BF16", [idx_d], pm._f32_to_bf16_bytes(np.full((idx_d,), -0.05, dtype=np.float32)))

            st[f"{lp}.mlp.gate.weight"] = ("F16", [E, H], rng.standard_normal((E, H)).astype(np.float16).tobytes())
            st[f"{lp}.mlp.shared_expert_gate.weight"] = ("F16", [1, H], rng.standard_normal((1, H)).astype(np.float16).tobytes())
            _exl3_entry(st, f"{lp}.mlp.shared_expert.gate_proj", H, I_moe, bx2=10)
            _exl3_entry(st, f"{lp}.mlp.shared_expert.up_proj", H, I_moe, bx2=10)
            _exl3_entry(st, f"{lp}.mlp.shared_expert.down_proj", I_moe, H, bx2=10)

            exp_bx2 = 4 if li in (0, 3) else 3
            for e in range(E):
                _exl3_entry(st, f"{lp}.mlp.experts.{e}.gate_proj", H, I_moe, bx2=exp_bx2)
                _exl3_entry(st, f"{lp}.mlp.experts.{e}.up_proj", H, I_moe, bx2=exp_bx2)
                _exl3_entry(st, f"{lp}.mlp.experts.{e}.down_proj", I_moe, H, bx2=exp_bx2)

        pm.write_raw_safetensors(ck / "model-00001-of-00001.safetensors", st)
        (ck / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in st}}),
            encoding="utf-8",
        )

        # Synthetic ngram_embedding.safetensors (exact ng3 K=3 dim=160 62 B/row)
        ng_pfx = f"{pfx}layers.1.ple.ple_embedding.ngram_embedding."
        hb = rng.standard_normal((ple_heads, ple_hdim)).astype(np.float16) * np.float16(0.05)
        h_sizes = np.array([7] * ple_heads, dtype=np.int64)
        h_offs = np.cumsum(np.concatenate([[0], h_sizes[:-1]])).astype(np.int64)
        mults = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)
        ng_st: dict[str, tuple[str, list[int], bytes]] = {
            f"{ng_pfx}head_bias": ("F16", [ple_heads, ple_hdim], hb.tobytes()),
            f"{ng_pfx}head_offsets": ("I64", [ple_heads], h_offs.tobytes()),
            f"{ng_pfx}head_vocab_sizes": ("I64", [ple_heads], h_sizes.tobytes()),
            f"{ng_pfx}layer_multipliers": ("I64", [3], mults.tobytes()),
        }
        shard_blobs: list[bytes] = []
        for s_i in range(ple_shards):
            sh_arr = rng.integers(-32768, 32768, size=(ple_srows, 31), dtype=np.int16)
            sb = sh_arr.tobytes()
            shard_blobs.append(sb)
            ng_st[f"{ng_pfx}shard_{s_i}.trellis"] = ("I16", [ple_srows, 31], sb)
        # Write with __metadata__
        ng_hdr: dict[str, Any] = {"__metadata__": {"format": "exl3_ngram_trellis", "version": "1", "K": "3", "codebook": "mul1", "row_dim": "160"}}
        cur = 0
        ordered: list[bytes] = []
        for k, (dt, sh_l, raw_b) in ng_st.items():
            ng_hdr[k] = {"dtype": dt, "shape": sh_l, "data_offsets": [cur, cur + len(raw_b)]}
            ordered.append(raw_b)
            cur += len(raw_b)
        hdr_b = json.dumps(ng_hdr, separators=(",", ":")).encode("utf-8")
        hdr_b += b" " * ((8 - len(hdr_b) % 8) % 8)
        with (ck / "ngram_embedding.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_b)))
            f.write(hdr_b)
            for b in ordered:
                f.write(b)

        # 1) Dry-run (2 vision/MTP + 8 sidecar ngram_embedding keys = 10 skipped from trunk)
        dr = pack_flash_next_exl3_checkpoint(ck, None, dry_run=True, hc_dtype="int8")
        assert dr["dry_run"] is True and dr["counts"]["skipped_vision_or_mtp"] == 10

        # 2) Full pack (INT8_ROW HC + OPNG3v01 .ple)
        out_jane = td_p / "flash_next_mini_int8.jane"
        out_ple = td_p / "flash_next_mini_ng3.ple"
        pack_flash_next_exl3_checkpoint(ck, out_jane, ple_out_path=out_ple, hc_dtype="int8")
        meta, tens = _read_jane_container(out_jane)
        assert meta["arch"] == "flash_next_exl3" and meta["arch_family"] == "flash_next_exl3"
        assert meta["hc_fmt"] == "int8_row" and meta["model_shape"]["ple_layer_idx"] == 1
        assert tens["embed_tokens.trellis"][0] == FMT_EXL3_MUL1 and tens["embed_tokens.trellis"][2] == emb_tr.tobytes()
        assert tens["embed_tokens.signs"][0] == FMT_FP16 and tens["embed_tokens.signs"][2] == emb_sg.tobytes()
        assert tens["ple.head_bias"][2] == hb.tobytes()
        assert tens["layers.0.mlp.experts_gate.trellis"][1] == [E, H // 16, I_moe // 16, 32]  # 2.0 bpw
        assert tens["layers.1.mlp.experts_gate.trellis"][1] == [E, H // 16, I_moe // 16, 24]  # 1.5 bpw
        # Verify norm centering: gdn.norm_w stays ~0.95 (standard w); qsa.q_norm folded to ~1.25 (1+w)!
        gdn_nw = np.frombuffer(tens["layers.0.gdn.norm_w"][2], dtype=np.float32)
        qsa_qn = np.frombuffer(tens["layers.3.qsa.q_norm"][2], dtype=np.float32)
        assert abs(float(gdn_nw.mean()) - 0.95) < 0.02, f"GDN norm_w should NOT add +1: {gdn_nw.mean()}"
        assert abs(float(qsa_qn.mean()) - 1.25) < 0.02, f"QSA q_norm should fold 1+w: {qsa_qn.mean()}"
        # Verify INT8_ROW HC accuracy
        q8 = np.frombuffer(tens["final_hc.w_down.q8"][2], dtype=np.int8).reshape(R, 4 * H).astype(np.float32)
        sc = np.frombuffer(tens["final_hc.w_down.sc"][2], dtype=np.float32).reshape(R, 1)
        rel_err = float(np.linalg.norm(q8 * sc - fhc_w_down.astype(np.float32)) / (np.linalg.norm(fhc_w_down.astype(np.float32)) + 1e-12))
        assert rel_err < 0.01, f"INT8_ROW HC rel_err too high: {rel_err}"

        # Verify OPNG3v01 `.ple` payload bit-exactness
        ple_ver = verify_opng3_file(out_ple)
        assert ple_ver["row_bytes"] == 62 and ple_ver["total_rows"] == ple_shards * ple_srows
        ple_raw = out_ple.read_bytes()
        assert ple_raw[OPNG3_HEAD_BIAS_OFFSET : OPNG3_HEAD_BIAS_OFFSET + len(hb.tobytes())] == hb.tobytes()
        expected_payload = b"".join(shard_blobs)
        assert ple_raw[OPNG3_DATA_OFFSET : OPNG3_DATA_OFFSET + len(expected_payload)] == expected_payload

        # 3) BF16 HC option check
        out_bf = td_p / "flash_next_mini_bf16.jane"
        pack_flash_next_exl3_checkpoint(ck, out_bf, hc_dtype="bf16")
        meta_bf, tens_bf = _read_jane_container(out_bf)
        assert meta_bf["hc_fmt"] == "bf16" and tens_bf["final_hc.w_down"][0] == po.FMT_BF16

        # 3b) Agnes-3.1-Pro style config (agnes_global_attention + YaRN 4x + uniform 2.0 bpw --tiered-opme!)
        ck_ag = td_p / "mock_agnes_pro"
        ck_ag.mkdir()
        ag_cfg = json.loads(json.dumps(cfg_obj))
        ag_cfg["architectures"] = ["AgnesProForConditionalGeneration"]
        ag_cfg["model_type"] = "agnes_pro"
        ag_cfg["text_config"]["model_type"] = "agnes_pro_text"
        ag_cfg["text_config"]["layer_types"] = [
            "agnes_delta_attention",
            "agnes_delta_attention",
            "agnes_delta_attention",
            "agnes_global_attention",
        ]
        ag_cfg["text_config"]["rope_parameters"] = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
        }
        ag_cfg["text_config"]["max_position_embeddings"] = 1048576
        (ck_ag / "config.json").write_text(json.dumps(ag_cfg), encoding="utf-8")
        st_ag = dict(st)
        for li in range(L):
            lp = f"{pfx}layers.{li}"
            for e in range(E):
                _exl3_entry(st_ag, f"{lp}.mlp.experts.{e}.gate_proj", H, I_moe, bx2=4)
                _exl3_entry(st_ag, f"{lp}.mlp.experts.{e}.up_proj", H, I_moe, bx2=4)
                _exl3_entry(st_ag, f"{lp}.mlp.experts.{e}.down_proj", I_moe, H, bx2=4)
        pm.write_raw_safetensors(ck_ag / "model-00001-of-00001.safetensors", st_ag)
        (ck_ag / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in st_ag}}),
            encoding="utf-8",
        )
        out_ag_jane = td_p / "agnes_mini_tiered.jane"
        out_ag_opme = td_p / "agnes_mini_tiered.opme"
        ag_res = pack_flash_next_exl3_checkpoint(
            ck_ag, out_ag_jane, tiered_opme_path=out_ag_opme, model_name="Agnes-3.1-Pro-Mini", hc_dtype="int8"
        )
        ag_meta, ag_tens = _read_jane_container(out_ag_jane)
        assert ag_meta["model_shape"]["layer_types"] == ["GDN", "GDN", "GDN", "QSA"]
        assert abs(float(ag_meta["model_shape"]["rope_factor"]) - 4.0) < 1e-6
        assert int(ag_meta["model_shape"]["rope_orig_max_pos"]) == 262144
        assert ag_meta["model_shape"]["expert_tier"] == "pinned_ram_rotation"
        assert ag_meta["tiered_opme_file"] == out_ag_opme.name
        assert "layers.0.mlp.experts_gate.trellis" not in ag_tens
        assert out_ag_opme.exists() and ag_res["opme"]["bits_x2"] == 4
        opme_raw = out_ag_opme.read_bytes()
        assert opme_raw[:8] == b"OPMEv001" and len(opme_raw) % SECTOR_ALIGN == 0

        # 4) Bad mul1 fail-loud check
        st["lm_head.mul1"] = ("I32", [], struct.pack("<I", 0xDEADBEEF))
        pm.write_raw_safetensors(ck / "model-00001-of-00001.safetensors", st)
        failed = False
        try:
            pack_flash_next_exl3_checkpoint(ck, td_p / "bad.jane", hc_dtype="int8")
        except ValueError as exc:
            failed = "0xDEADBEEF" in str(exc)
        assert failed, "Expected bad mul1 codebook to fail loudly!"

    print(
        f"[PASS] pack_flash_next_exl3_jane.py self-test OK in {time.perf_counter() - t0:.2f}s "
        f"(EXL3 K=4 embed, INT8_ROW HC rel_err={rel_err:.5f}, 1.5/2.0 bpw MoE banks, OPNG3v01 bit-exact, 4 KiB-aligned)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Flash-Next / Agnes-3.1-Pro EXL3 mul1 + ng3 PLE into .jane v2 (+ optional .opme & .ple)")
    ap.add_argument("--input", type=Path, default=None, help="Input ExLlamaV3 safetensors checkpoint directory")
    ap.add_argument("--output", type=Path, default=None, help="Output .jane container path")
    ap.add_argument("--tiered-opme", type=Path, default=None, help="Optional output OPMEv001 v2 .opme path for M5 2-Tier VRAM+RAM EXL3 experts")
    ap.add_argument("--ple-out", type=Path, default=None, help="Optional output OPNG3v01 .ple binary path")
    ap.add_argument("--ngram-in", type=Path, default=None, help="Optional explicit ngram_embedding.safetensors path")
    ap.add_argument("--name", type=str, default="Qwen3.8-Flash-Next-125B-EXL3", help="Model display name in metadata")
    ap.add_argument("--hc-dtype", choices=["int8", "bf16", "fp16"], default="int8", help="GatedResidual HC weight format")
    ap.add_argument("--magic", choices=["JANEv001", "OPTCv001"], default="JANEv001", help="Container magic header")
    ap.add_argument("--dry-run", action="store_true", help="Header-only inventory & validation (no output written)")
    ap.add_argument("--skip-mul1-check", action="store_true", help="Skip reading per-expert mul1 bytes (still validates headers)")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU synthetic self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.input is None:
        ap.print_help()
        return 2
    pack_flash_next_exl3_checkpoint(
        args.input,
        args.output,
        ple_out_path=args.ple_out,
        tiered_opme_path=args.tiered_opme,
        ngram_path=args.ngram_in,
        model_name=args.name,
        hc_dtype=args.hc_dtype,
        magic=args.magic.encode("ascii"),
        dry_run=args.dry_run,
        verify_all_mul1=not args.skip_mul1_check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
