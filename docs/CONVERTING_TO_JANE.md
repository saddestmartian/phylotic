# Converting Models to `.jane` Format for Phylotic

Phylotic uses a **zero-repack, 256-byte aligned binary weight container** (`.jane`, magic `JANEv001`, 100% backward-compatible with `OPTCv001`) so tensors mmap and stream straight into native Blackwell `sm_120a` Tensor Core layouts at **`2.4–4.6 s` load time** with zero load-time repacking.

---

## 1. Currently Supported Architectures (Out of the Box)

| Model Family | Status | Notes |
|---|---|---|
| **`Qwen4-35B-A3B`** (base, abliterated, fine-tuned, LoRA-merged) | **Full Production Support** | 40L (`30` GDN + `10` QSA), 256 MoE experts (top-8), Hyper-Connections, Layer-1 PLE, `K8V8` / `K4V4` up to `1M` ctx |
| **`Qwen4-35B-A3B` `MTP-T1 + 5L DMTP` Drafters** | **Full Production Support** | `B=8` and `B=16` block-diffusion drafters (`pack_drafter_dmtp.py`) |
| **`Flash-Next 125B` (`Qwen4`-family MoE/GDN/QSA)** | **Experimental Shape Support** | Shapes wired in `include/optc/model_shape.hpp` |
| **Other Families (Llama / Qwen3 / DeepSeek)** | **Roadmap / Extensible** | Requires adding a `ModelShape` preset + tensor name map in `tools/pack_optc.py` (see §5) |

---

## 2. Converting a `Qwen4-35B-A3B` Hugging Face Checkpoint → `.jane`

### Prerequisites
```bash
pip install torch safetensors numpy
```
*(NVIDIA GPU recommended for `--device cuda` quantization; CPU works as fallback.)*

### Step 1 — Pack Target Model Weights (`pack_jane.py`)

**Option A — All-FP8 Dense + NVFP4 MoE (Recommended Single-Command Recipe, ~20 GiB):**
```bash
python tools/pack_jane.py \
  --ckpt-dir /path/to/Qwen4-35B-A3B-hf \
  --out qwen4-35b-a3b.jane \
  --arch qwen4_35b_a3b \
  --dense-fmt fp8_e4m3 \
  --hc-fmt fp8_e4m3 \
  --top-k-uniform 8 \
  --skip-ple-table \
  --device cuda
```
What this writes into `qwen4-35b-a3b.jane`:
- **256 Routed MoE Experts (`gate_up`, `down`):** Native Blackwell **NVFP4** (`E2M1` + `UE4M3` g16 scales + FP32 `s2`, `4.50 bpw`)
- **Dense Attention & Shared MLP:** Native Blackwell **FP8-E4M3** (`865 TOPS` prefill TC!)
- **Dynamic Hyper-Connections (`W_down`, `W_up`):** Native **FP8-E4M3** (or `--hc-fmt int8`)
- **LM Head (`248,320` vocab):** **H64-INT6-g32** split-plane (`6.50 bpw`, `1,504 GB/s` Blackwell decode)
- **Sensitive narrow tensors (routers, norms, conv1d, `a/b`, indexer, `embed_tokens`):** Exact **BF16 / FP32**

**Option B — High-Speed `MXF4` Dense Variant (Minimum VRAM / Fastest Decode):**
Replace `--dense-fmt fp8_e4m3` with `--dense-fmt mxf4_1t` (packs dense projections as 1-term Blackwell NVFP4; our flagship MDD mixed recipe combines NVFP4 GDN projections with FP8 QSA/shared projections for `19.56 GiB` total and `131/154` `K8V8` quality).

---

## 3. Compressing Layer-1 Per-Layer Embeddings → Lossless `DFloat11` (`.bin`)

Qwen4's Layer-1 PLE table (`~19.82 GiB` raw FP8) compresses **100% bit-for-bit losslessly** down to **`16.05 GiB`** in Host RAM (with a `512 MiB` GPU Zipf hot cache) using canonical Huffman coding over FP8 exponents (`OPDF11v1`):

```bash
python tools/pack_ple_df11.py \
  --input /path/to/model-fp8-mtp-ple.safetensors \
  --output qwen4-35b-a3b-ple-df11.bin \
  --optc qwen4-35b-a3b.jane \
  --workers 12
```

Verify bit-exact round-trip on the first 100K rows:
```bash
python tools/pack_ple_df11.py \
  --test-shard0 /path/to/model-fp8-mtp-ple.safetensors \
  --shard0-rows 100000
```

---

## 4. Packing a `5L DMTP` Speculative Drafter → `.jane`

To pack a `MTP-T1` safetensors file + a `5L DMTP` block-diffusion drafter (`B=8` or `B=16`) into a single `~908 MiB` `.jane` drafter:

```bash
python tools/pack_drafter_dmtp.py \
  --mtp-path /path/to/mtp-t1.safetensors \
  --dmtp-dir /path/to/dmtp-b16-hf-dir \
  --target-lm-head qwen4-35b-a3b.jane \
  --out qwen4-35b-a3b-dmtp-b16.jane \
  --dense-fmt mxf4_1t \
  --hc-fmt int8 \
  --head-fmt h64_int6 \
  --mtp-top-k 8 \
  --device cuda
```

---

## 5. Adding Support for a New Model Architecture

Phylotic's container format (`.jane`) is architecture-agnostic — every tensor is stored by name with its exact `QuantFormat`, shape, alignment, and 64-bit FNV-1a checksum (`include/optc/container.hpp`). To bring a new architecture (e.g., Qwen3-MoE, DeepSeek-V3, Llama-4) to Phylotic:
1. Add a static factory method in [`include/optc/model_shape.hpp`](../include/optc/model_shape.hpp) defining layer counts, head dimensions, MoE expert count, and KV layout.
2. Add the HF tensor-name mapping in [`tools/pack_optc.py`](../tools/pack_optc.py) emitting the corresponding `NVFP4`, `FP8`, `H64-INT6`, and `BF16` tensors.
3. Wire the layer forward path in [`include/optc/engine.hpp`](../include/optc/engine.hpp) reusing Phylotic's existing Blackwell `sm_120a` kernels (`kernels/*.cuh`).
