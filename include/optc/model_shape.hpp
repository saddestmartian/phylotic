#pragma once
// Option C Private Engine (`optc-engine`) — 11-Axis Future-Proof ModelShape Contract
// Supports BOTH Qwen4-35B-A3B (primary RTX 5090 32 GiB target) AND Qwen 4 Flash-Next (125B+ MoE)
// with ZERO hardcoded power-of-2 assumptions (every tiled width aligns to multiples of 64).

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace optc {

static constexpr int kMaxLayers = 96;

enum class LayerType : uint8_t {
    GDN = 0, // GatedDeltaNet linear attention
    QSA = 1, // Sparse Query-Key-Value full attention + indexer
};

enum class OutputGateType : uint8_t {
    SIGMOID = 0, // Qwen4 / Flash-Next GDN sigmoid gate
    SILU = 1,
};

enum class HNormScope : uint8_t {
    PER_STREAM = 0, // Per-HC-stream RMSNorm
    FLAT = 1,       // Flat [HC*H] RMSNorm
};

enum class ExpertTierMode : uint8_t {
    VRAM_RESIDENT = 0,      // Mode 0 (35B): 100% VRAM resident, zero PCIe doorbell
    PINNED_RAM_ROTATION = 1 // Mode 1 (125B+): Strata pinned-RAM + exchange rotation + cudaMemcpyBatchAsync
};

enum class PleStoreMode : uint8_t {
    RAM_INT4_RESIDENT = 0, // Mode 0 (35B): ~11.2 GiB resident INT4 host RAM
    DIRECT_NVME_CACHE = 1  // Mode 1 (125B+): Direct-I/O NVMe RowCache for 26.8-51.2 GiB PLE
};

enum class QuantFormat : uint8_t {
    BF16 = 0,
    FP32 = 1,
    NVFP4_UE4M3_G16 = 2, // PoC A locked: MoE routed experts (4.5 bpw)
    H64_INT6_G64 = 3,    // Stage 2a locked: Dense projections (6.0 bpw, 2.27x cleaner than NVFP4)
    INT6_G32 = 4,        // q4dmtp-44 locked: 248,320-vocab lm_head
    INT8_SCALED = 5,     // PoC C locked: Persistent scaled-INT8 QSA indexer keys
    INT4_PLE = 6,        // Bet #5 locked: PLE n-gram embedding table
    H64_INT8_G64 = 7,    // Frozen 35B Option 2: H64-rotated INT8 g64 dense projections (8.25 bpw)
    INT8_ROW = 8,        // North Star Rocket #4: Per-row symmetric INT8 (HC W_down/W_up: 2x less HBM, -340 MiB VRAM!)
    FP8_E4M3 = 9,        // Wave F1: Native Blackwell per-row FP8-E4M3 ([N, K] uint8 + [N] FP32 scale, 8.0 bpw, zero H64!)
};

struct ModelShape {
    std::string name;

    // Axis 1-2: Layer topology & non-pow2 multiple-of-64 widths
    int n_layers = 40;
    int hidden_size = 2048;        // 2048 (35B) | 2560 (Flash-Next 125B)
    int vocab_size = 248320;       // Exact Qwen4 / Flash-Next vocab
    int hc_count = 4;              // Hyper-connection residual streams
    int hc_lowrank = 256;          // 256 (35B) | 320 (Flash-Next 125B)

    // Axis 3: MoE geometry + per-layer adaptive top_k (Stage 2a locked: L0..15:6 / L16..39:4!)
    int n_experts = 256;
    int moe_intermediate = 512;    // 512 (35B) | 640 (Flash-Next 125B)
    int shared_intermediate = 512; // 512 (35B) | 640 (Flash-Next 125B)
    std::array<uint8_t, kMaxLayers> layer_top_k{};
    std::array<LayerType, kMaxLayers> layer_types{};

    // Axis 4-6: GDN + QSA + Indexer geometry
    int gdn_k_heads = 16;          // 16 (35B) | 24 (Flash-Next)
    int gdn_v_heads = 32;          // 32 (35B) | 48 (Flash-Next)
    int gdn_head_dim = 128;
    int qsa_q_heads = 16;
    int qsa_kv_heads = 2;
    int qsa_head_dim = 256;
    int idx_n_heads = 4;
    int idx_head_dim = 128;        // 128 (35B) | 128 or 256 (Flash-Next)
    int idx_compress_ratio = 4;
    int idx_budget = 2048;
    int rope_rot_dim = 64;         // IMRoPE n_rot=64
    float rope_theta = 1000000.0f; // 1e7 for real Qwen4-35B / Flash-Next; 1e6 default for legacy mini tests

    // Axis 7-8: Gates, norms & PLE
    OutputGateType output_gate = OutputGateType::SILU; // SIGMOID for real Qwen4-35B; SILU default for legacy mini tests
    HNormScope hnorm_scope = HNormScope::PER_STREAM;
    int ple_layer_idx = 1;         // Layer 1 PLE
    int ple_embed_dim = 1024;
    int ple_conv_dilation = 4;     // 3 for real Qwen4-35B; 4 default for legacy M8 mini test
    int ple_ngram_size = 4;
    int ple_heads_per_ngram = 8;

    // Axis 9: Independent MTP / Drafter config (Stage 3: ~80M dense T1 + 4L NVFP4-QAT M1)
    int drafter_layers = 4;
    int drafter_hidden = 2048;
    int drafter_n_experts = 0;     // 0 = dense T1/M1 drafter

    // Axis 10-11: Dual-Mode Expert Tier & PLE Store + Quantization Contract
    ExpertTierMode expert_tier = ExpertTierMode::VRAM_RESIDENT;
    PleStoreMode ple_store = PleStoreMode::RAM_INT4_RESIDENT;
    QuantFormat expert_quant = QuantFormat::NVFP4_UE4M3_G16;
    QuantFormat dense_quant = QuantFormat::H64_INT6_G64;
    QuantFormat lm_head_quant = QuantFormat::INT6_G32;
    QuantFormat residual_x_dtype = QuantFormat::BF16;

    // Paged KV Pool (TensorFold 512-token pages)
    int kv_page_tokens = 512;
    int max_context_tokens = 1048576; // 1M exact context

    void validate() const {
        auto check_m64 = [](int v, const char* label) {
            if (v <= 0 || (v % 64) != 0) {
                throw std::invalid_argument(std::string(label) + " must be >0 and multiple of 64, got " + std::to_string(v));
            }
        };
        if (n_layers <= 0 || n_layers > kMaxLayers)
            throw std::invalid_argument("n_layers out of range");
        check_m64(hidden_size, "hidden_size");
        check_m64(hc_lowrank, "hc_lowrank");
        check_m64(moe_intermediate, "moe_intermediate");
        check_m64(shared_intermediate, "shared_intermediate");
        check_m64(gdn_head_dim, "gdn_head_dim");
        check_m64(qsa_head_dim, "qsa_head_dim");
        check_m64(idx_head_dim, "idx_head_dim");
        if (hc_count != 4)
            throw std::invalid_argument("hc_count must be 4 in v1 kernels");
        for (int i = 0; i < n_layers; ++i) {
            if (layer_top_k[i] == 0 || layer_top_k[i] > n_experts)
                throw std::invalid_argument("invalid layer_top_k at layer " + std::to_string(i));
        }
    }

    double avg_top_k() const {
        double s = 0.0;
        for (int i = 0; i < n_layers; ++i) s += layer_top_k[i];
        return s / double(n_layers);
    }

    int num_qsa_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::QSA) ++c;
        return c;
    }

    static ModelShape qwen4_35b_a3b(bool adaptive_l0_15_k6 = true) {
        ModelShape s;
        s.name = adaptive_l0_15_k6 ? "Qwen4-35B-A3B-OptC-Adaptive64" : "Qwen4-35B-A3B-OptC-Top4";
        s.n_layers = 40;
        s.hidden_size = 2048;
        s.vocab_size = 248320;
        s.hc_count = 4;
        s.hc_lowrank = 256;
        s.n_experts = 256;
        s.moe_intermediate = 512;
        s.shared_intermediate = 512;
        s.gdn_k_heads = 16;
        s.gdn_v_heads = 32;
        s.gdn_head_dim = 128;
        s.qsa_q_heads = 16;
        s.qsa_kv_heads = 2;
        s.qsa_head_dim = 256;
        s.idx_n_heads = 4;
        s.idx_head_dim = 128;
        s.idx_compress_ratio = 4;
        s.idx_budget = 2048;
        s.rope_theta = 10000000.0f;
        s.output_gate = OutputGateType::SIGMOID;
        s.ple_embed_dim = 2048;
        s.ple_conv_dilation = 3;
        s.expert_tier = ExpertTierMode::VRAM_RESIDENT;
        s.ple_store = PleStoreMode::RAM_INT4_RESIDENT;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = ((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN;
            s.layer_top_k[i] = (adaptive_l0_15_k6 && i < 16) ? 6 : 4;
        }
        s.validate();
        return s;
    }

    static ModelShape flash_next_125b() {
        ModelShape s;
        s.name = "Qwen4-Flash-Next-125B-FutureProof";
        s.n_layers = 48;
        s.hidden_size = 2560; // Non-pow2! Multiple of 64!
        s.vocab_size = 248320;
        s.hc_count = 4;
        s.hc_lowrank = 320;   // Non-pow2! Multiple of 64!
        s.n_experts = 256;
        s.moe_intermediate = 640;
        s.shared_intermediate = 640;
        s.gdn_k_heads = 24;
        s.gdn_v_heads = 48;
        s.gdn_head_dim = 128;
        s.qsa_q_heads = 20;
        s.qsa_kv_heads = 2;
        s.qsa_head_dim = 256;
        s.idx_n_heads = 4;
        s.idx_head_dim = 128;
        s.idx_compress_ratio = 4;
        s.idx_budget = 2048;
        s.rope_theta = 10000000.0f;
        s.output_gate = OutputGateType::SIGMOID;
        s.ple_embed_dim = 2048;
        s.ple_conv_dilation = 3;
        s.expert_tier = ExpertTierMode::PINNED_RAM_ROTATION;
        s.ple_store = PleStoreMode::DIRECT_NVME_CACHE;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = ((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN;
            s.layer_top_k[i] = (i < 16) ? 6 : 4;
        }
        s.validate();
        return s;
    }
};

} // namespace optc
