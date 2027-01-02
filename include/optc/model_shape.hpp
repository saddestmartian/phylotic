#pragma once
// Option C Private Engine (`optc-engine`) — Multi-Arch ModelShape Contract
// Supports Qwen4-35B-A3B, Qwen4 Flash-Next (125B MoE), Dense-Hybrid (Muse-Glimmer-1.5-30B),
// and Latent-MoE architectures with zero hardcoded power-of-2 assumptions (every tiled width aligns to multiples of 64).

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

static constexpr int kMaxLayers = 96;

enum class LayerType : uint8_t {
    GDN = 0,         // GatedDeltaNet linear attention
    QSA = 1,         // Sparse Query-Key-Value full attention + indexer
    SWA = 2,         // Sliding Window Attention
    GLOBAL_NOPE = 3, // Global NoPE full attention (no RoPE)
    GDP = 4,         // Gated DeltaProduct (Householder) linear attention
    GQA = 5,         // Standard Full GQA with RoPE (no sparse indexer; e.g. MiniMax-M2.7)
};

enum class LayerFfnType : uint8_t {
    DEFAULT = 0, // Legacy / arch default (MoE if n_experts > 0 && layer_top_k[i] > 0 else Dense)
    NONE = 1,    // Mixer-only layer with no FFN sublayer (e.g. NemoChonk 'M' before '*')
    DENSE = 2,   // Dense FFN sublayer (e.g. NemoChonk '-')
    MOE = 3,     // MoE FFN sublayer (e.g. NemoChonk 'E')
};

enum class ArchFamily : uint8_t {
    QWEN4_EXP = 0,
    DENSE_HYBRID = 1,
    NEMOCHONK_LATENT_MOE = 2,
    FLASH_NEXT_EXL3 = 3,
    INKLING2_LOOP = 4,
    AFMOE = 5,
    MINIMAX_M2 = 6,
};

enum class NormType : uint8_t {
    ONE_PLUS_W = 0, // RMSNorm with (1 + weight)
    STANDARD_W = 1, // RMSNorm with weight
};

enum class ActType : uint8_t {
    SWIGLU = 0,
    CLAMPED_RELU2 = 1,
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
    PINNED_RAM_ROTATION = 1 // Mode 1 (125B+): Tiered pinned-RAM + exchange rotation + cudaMemcpyBatchAsync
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
    EXL3_MUL1 = 10,      // Phase 2: ExLlamaV3 mul1 (0x83DCD12D) trellis [K/16, N/16, 8*bits_x2] + suh/svh (1.0..8.0 bpw)
    FP16 = 11,           // Phase 2: IEEE-754 FP16 (EXL3 suh/svh scales, NemoChonk router/beta/decay/indexer weights)
    MXFP4_UE8M0_G32 = 12, // Track E5: Native Blackwell MXFP4 (E2M1 g32 UE8M0, 4.25 bpw)
    MXFP8_U8 = 13,        // Runner #5: Native Blackwell MXFP8 (E4M3 g32 UE8M0, 8.25 bpw; Inkling-2 L20..23)
    EXL3_MCG = 14,        // Runner #7: ExLlamaV3 mcg (0xCBAC1FED) trellis [K/16, N/16, 8*bits_x2] + suh/svh (1.0..8.0 bpw)
};

enum class LastKvPrevChunkMode : uint8_t {
    BLEND = 0,               // Chunk-aligned prev-chunk alpha blend
    SLIDING_1C = 1,          // APC-safe sliding window [q_pos - chunk + 1 .. q_pos] + sink tokens
    SLIDING_1C_BLEND_1C = 2, // Sliding window + 1-chunk alpha blend
};

inline const char* lastkv_prev_chunk_mode_name(LastKvPrevChunkMode m) noexcept {
    switch (m) {
        case LastKvPrevChunkMode::BLEND:               return "blend";
        case LastKvPrevChunkMode::SLIDING_1C:          return "sliding_1c";
        case LastKvPrevChunkMode::SLIDING_1C_BLEND_1C: return "sliding_1c_blend_1c";
    }
    return "sliding_1c";
}

// Optional Cross-Layer KV Sharing configuration (LastKV: e.g. 10 QSA layers -> 1 global donor [L27]).
// Disabled by default (`enabled == false`) for 100% backward compatibility on standard `.jane` containers.
struct LastKvConfig {
    bool enabled = false;
    int chunk_size = 0;                       // Local sliding/chunk window (0 => pure-donor 0-byte consumer mode)
    int sink_tokens = 0;                      // Permanent sink tokens at start of sequence (e.g. 1024; 0 => none)
    LastKvPrevChunkMode prev_chunk_mode = LastKvPrevChunkMode::SLIDING_1C;
    bool keep_own_indexer = true;
    bool use_cross_head_dual_donor = false;   // Cross-head RoPE-equivariant dual subspace projection (xhdual)
    bool use_dyn_adapter = false;             // Low-rank gated SwiGLU dynamic residual (DynQ / DynO)
    int dyn_rank = 0;                         // e.g. 128 when use_dyn_adapter == true
    std::array<int8_t, kMaxLayers> consumer_to_donor{}; // -1 = not a consumer; >=0 = donor layer index
    std::vector<int> donor_layers;            // Sorted donor layer indices (e.g. {27})
    std::vector<int> consumer_layers;         // Sorted consumer layer indices (e.g. {3,7,11,15,19,23,31,35,39})

    LastKvConfig() { consumer_to_donor.fill(-1); }

    bool is_consumer(int layer_idx) const noexcept {
        return enabled && layer_idx >= 0 && layer_idx < kMaxLayers && consumer_to_donor[layer_idx] >= 0;
    }

    int donor_of(int layer_idx) const noexcept {
        return is_consumer(layer_idx) ? static_cast<int>(consumer_to_donor[layer_idx]) : -1;
    }

    bool is_donor(int layer_idx) const noexcept {
        if (!enabled) return false;
        for (int d : donor_layers) {
            if (d == layer_idx) return true;
        }
        return false;
    }

    int consumer_ordinal(int layer_idx) const noexcept {
        for (size_t i = 0; i < consumer_layers.size(); ++i) {
            if (consumer_layers[i] == layer_idx) return static_cast<int>(i);
        }
        return -1;
    }

    bool has_donor_after_consumer() const noexcept {
        if (!enabled) return false;
        for (int c : consumer_layers) {
            if (donor_of(c) > c) return true;
        }
        return false;
    }

    int own_sink_pages(int page_tokens = 512) const noexcept {
        if (!enabled || sink_tokens <= 0 || page_tokens <= 0) return 0;
        return (sink_tokens + page_tokens - 1) / page_tokens;
    }

    int own_window_tokens() const noexcept {
        if (!enabled || chunk_size <= 0) return 0;
        return (prev_chunk_mode == LastKvPrevChunkMode::SLIDING_1C)
            ? chunk_size : (2 * chunk_size);
    }

    int own_window_pages(int page_tokens = 512) const noexcept {
        if (!enabled || chunk_size <= 0 || page_tokens <= 0) return 0;
        const int win_tok = own_window_tokens();
        // Size the ring so BOTH the full active own-KV window (win_tok) AND an in-flight
        // prefill chunk up to min(chunk_size, 2048) tokens stay strictly non-aliasing at any alignment.
        const int pf_span  = (chunk_size < 2048) ? chunk_size : 2048;
        const int span_tok = win_tok + pf_span - 1;
        return (((span_tok > 1 ? span_tok : 1) - 1) / page_tokens) + 2;
    }

    // Exact maximum single-forward token count T guaranteed not to wrap/alias the own-KV ring.
    // Returns 0 when disabled or in pure-donor mode (no own-KV ring).
    int max_safe_forward_T(int page_tokens = 512) const noexcept {
        if (!enabled || page_tokens <= 0 || consumer_own_pages(page_tokens) <= 0) return 0;
        const int win_p   = own_window_pages(page_tokens);
        const int win_tok = own_window_tokens();
        const int lim     = (win_p - 1) * page_tokens - win_tok + 2;
        return (lim > 1) ? lim : 1;
    }

    // O(1) bounded own-KV page count per consumer layer (0 in pure-donor mode when chunk_size == 0 && sink_tokens == 0).
    int consumer_own_pages(int page_tokens = 512) const noexcept {
        if (!enabled) return 0;
        if (chunk_size <= 0 && sink_tokens <= 0) return 0;
        return own_sink_pages(page_tokens) + own_window_pages(page_tokens);
    }
};

struct ModelShape {
    std::string name;

    // Multi-architecture dispatch & tokenizer/template metadata (Qwen4-compatible defaults)
    ArchFamily arch_family = ArchFamily::QWEN4_EXP;
    std::string tokenizer_type = "qwen4_bpe";
    std::string chat_template = "qwen4";
    NormType norm_type = NormType::ONE_PLUS_W;
    ActType act_type = ActType::SWIGLU;

    // Axis 1-2: Layer topology & non-pow2 multiple-of-64 widths
    int n_layers = 40;
    int hidden_size = 2048;        // 2048 (35B) | 2560 (Flash-Next 125B) | 6656 (Muse-Glimmer 30B)
    int vocab_size = 248320;       // Exact Qwen4 / Flash-Next vocab
    int hc_count = 4;              // Hyper-connection residual streams (4=QWEN4_EXP, 1=DENSE_HYBRID, 3=NEMOCHONK)
    int hc_lowrank = 256;          // 256 (35B) | 320 (Flash-Next 125B) | 0 (DENSE_HYBRID)

    // Axis 3: MoE / Dense MLP geometry + per-layer adaptive top_k (Stage 2a locked: L0..15:6 / L16..39:4!)
    int n_experts = 256;
    int moe_intermediate = 512;    // 512 (35B) | 640 (Flash-Next 125B) | 4096 (NemoChonk) | 0 (dense)
    int shared_intermediate = 512; // 512 (35B) | 640 (Flash-Next 125B) | 4096 (NemoChonk) | 0 (dense)
    int dense_intermediate = 0;    // 0 (MoE-only) | 19968 (Muse-Glimmer 30B) | 12288 (NemoChonk dense layers)
    int moe_latent_dim = 0;        // 0 (non-latent MoE) | 768 (NemoChonk Latent-MoE)
    float moe_routed_scale = 1.0f; // 1.0 (Qwen4) | 3.16 (NemoChonk routed expert scale)
    std::array<uint8_t, kMaxLayers> layer_top_k{};
    std::array<LayerType, kMaxLayers> layer_types{};
    std::array<LayerFfnType, kMaxLayers> layer_ffn_types{};
    std::array<uint8_t, kMaxLayers> layer_ffn_is_moe{};
    std::string hybrid_layer_pattern;

    // Axis 4-6: GDN / GDP + QSA/SWA/Global + Indexer geometry
    int gdn_k_heads = 16;          // 16 (35B / Flash-Next) | 24 (NemoChonk GDP QK heads)
    int gdn_v_heads = 32;          // 32 (35B) | 48 (Flash-Next) | 24 (NemoChonk GDP V heads)
    int gdn_head_dim = 128;        // 128 (Qwen4 / Flash-Next GDN, NemoChonk GDP QK head_dim)
    int gdp_num_householder = 0;   // 0 (non-GDP) | 3 (NemoChonk GDP Householder rank-1 steps/tok)
    int gdp_v_head_dim = 0;        // 0 (same as gdn_head_dim / non-GDP) | 64 (NemoChonk GDP V head_dim)
    int qsa_q_heads = 16;          // 16 (35B / NemoChonk) | 24 (Flash-Next) | 32 (Muse-Glimmer)
    int qsa_kv_heads = 2;          // 2 (Qwen4 / Flash-Next / Muse) | 1 (NemoChonk Sparse MQA)
    int qsa_head_dim = 256;        // 256 (35B / Flash-Next / NemoChonk) | 128 (Muse-Glimmer)
    int swa_window = 0;            // 0 (no SWA) | 2048 (Muse-Glimmer)
    bool qk_norm_scaleless = false;
    bool attn_output_gate = false;
    int idx_n_heads = 4;
    int idx_head_dim = 128;        // 128 (35B) | 128 or 256 (Flash-Next)
    int idx_compress_ratio = 4;
    int idx_budget = 2048;
    int rope_rot_dim = 64;         // IMRoPE n_rot=64
    float rope_theta = 1000000.0f; // 1e7 for real Qwen4-35B / Flash-Next; 1e6 default for legacy mini tests
    float rope_factor = 1.0f;      // >1.0 enables YaRN scaling (e.g. 4.0 for Agnes-3.1-Pro 1M ctx)
    int rope_orig_max_pos = 0;     // YaRN original_max_position_embeddings (e.g. 262144 for Agnes-3.1-Pro)

    // Axis 7-8: Gates, norms & PLE
    OutputGateType output_gate = OutputGateType::SILU; // SIGMOID for real Qwen4-35B; SILU default for legacy mini tests
    HNormScope hnorm_scope = HNormScope::PER_STREAM;
    float rms_norm_eps = 1e-6f;            // 1e-6 (Qwen4) | 1e-5 (Muse-Glimmer pre-norms, qk_norm, embed_norm, final_norm)
    float post_norm_eps = 1e-6f;           // 1e-8 (Muse-Glimmer post_attention_layernorm & post_feedforward_layernorm)
    bool sandwich_norms = false;           // true (Muse-Glimmer: 4 per-layer centered 1+w norms + standard-w final norm)
    bool embed_norm_scaleless = false;     // true (Muse-Glimmer: scaleless RMSNorm on target embed_tokens; raw for DFlash-2)
    float qk_scale_factor = 1.0f;          // 3.87f (Muse-Glimmer: Q *= qk_scale_factor -> attn_scale = qk_scale_factor / sqrt(D))
    float output_multiplier = 1.0f;        // 0.19611613513818404f (Muse-Glimmer: 1 / sqrt(26))
    float final_logit_softcapping = 0.0f;  // 20.0f (Muse-Glimmer: 20 * tanh((logits * output_multiplier) / 20); 0 = disabled)
    float wide_residual_max_forget = 0.0f; // 0.1f (NemoChonk 3-stream WideResidual max forget gate; 0 = disabled)
    float relu2_clamp_scale = 0.0f;        // 16.0f (NemoChonk clamped ReLU^2 tanh clamp scale; 0 = disabled)
    int ple_layer_idx = 1;         // Layer 1 PLE (-1 = disabled)
    int ple_embed_dim = 1024;
    int ple_conv_dilation = 4;     // 3 for real Qwen4-35B / Flash-Next; 4 default for legacy M8 mini test
    int ple_ngram_size = 4;
    int ple_heads_per_ngram = 8;
    int ple_ng3_heads = 0;         // 0 (legacy INT4 PLE / unused) | 16 (Flash-Next ng3 trellis PLE)
    int ple_ng3_head_dim = 0;      // 0 (legacy / unused) | 160 (Flash-Next: 16 * 160 = 2560)
    int ple_ng3_row_bytes = 0;     // 0 (legacy / unused) | 62 (Flash-Next: 31 int16 words/row, K=3 mul1)

    // Axis 9: Independent MTP / Drafter config (Stage 3: ~80M dense T1 + 4L NVFP4-QAT M1)
    int drafter_layers = 4;
    int drafter_hidden = 2048;
    int drafter_n_experts = 0;     // 0 = dense T1/M1 drafter
    std::vector<int> tap_layers;   // Optional drafter tap layer indices (empty = use engine/drafter default)
    int32_t drafter_mask_token_id = -1; // -1 (unused/default) | 999 (NemoChonk DFlash-2 mask token)
    std::vector<int> drafter_no_rope_layers; // Optional drafter layer indices using NoPE (e.g. {4} for NemoChonk DFlash-2)
    int32_t bos_token_id = -1;     // -1 (Qwen4) | 200000 (Muse-Glimmer) | 1 (NemoChonk <s>)
    int32_t pad_token_id = -1;     // -1 (Qwen4) | 200018 (Muse-Glimmer) | 11 (NemoChonk <pad>)
    std::vector<int32_t> eos_token_ids; // Explicit EOS token IDs (empty = legacy Qwen4 fallback when QWEN4_EXP)

    // Axis 10-11: Dual-Mode Expert Tier & PLE Store + Quantization Contract
    ExpertTierMode expert_tier = ExpertTierMode::VRAM_RESIDENT;
    PleStoreMode ple_store = PleStoreMode::RAM_INT4_RESIDENT;
    QuantFormat expert_quant = QuantFormat::NVFP4_UE4M3_G16;
    QuantFormat dense_quant = QuantFormat::H64_INT6_G64;
    QuantFormat lm_head_quant = QuantFormat::INT6_G32;
    QuantFormat residual_x_dtype = QuantFormat::BF16;

    // Paged KV Pool (512-token pages)
    int kv_page_tokens = 512;
    int max_context_tokens = 1048576; // 1M exact context

    // Optional Cross-Layer KV Sharing (LastKV; disabled by default)
    LastKvConfig lastkv{};

    void validate() const {
        auto check_m64 = [](int v, const char* label) {
            if (v <= 0 || (v % 64) != 0) {
                throw std::invalid_argument(std::string(label) + " must be >0 and multiple of 64, got " + std::to_string(v));
            }
        };
        if (n_layers <= 0 || n_layers > kMaxLayers)
            throw std::invalid_argument("n_layers out of range");
        if (vocab_size <= 0)
            throw std::invalid_argument("vocab_size must be >0");
        check_m64(hidden_size, "hidden_size");

        switch (arch_family) {
            case ArchFamily::QWEN4_EXP:
                if (hc_count != 4)
                    throw std::invalid_argument("hc_count must be 4 for QWEN4_EXP");
                check_m64(hc_lowrank, "hc_lowrank");
                break;
            case ArchFamily::FLASH_NEXT_EXL3:
                if (hc_count != 4)
                    throw std::invalid_argument("hc_count must be 4 for FLASH_NEXT_EXL3");
                check_m64(hc_lowrank, "hc_lowrank");
                break;
            case ArchFamily::DENSE_HYBRID:
                if (hc_count != 1)
                    throw std::invalid_argument("hc_count must be 1 for DENSE_HYBRID");
                if (hc_lowrank != 0)
                    throw std::invalid_argument("hc_lowrank must be 0 for DENSE_HYBRID");
                check_m64(dense_intermediate, "dense_intermediate");
                break;
            case ArchFamily::NEMOCHONK_LATENT_MOE:
                if (hc_count != 3)
                    throw std::invalid_argument("hc_count must be 3 for NEMOCHONK_LATENT_MOE");
                if (hc_lowrank < 0 || (hc_lowrank > 0 && (hc_lowrank % 64) != 0))
                    throw std::invalid_argument("hc_lowrank must be 0 or multiple of 64 for NEMOCHONK_LATENT_MOE");
                break;
            case ArchFamily::INKLING2_LOOP:
                if (hc_count != 1)
                    throw std::invalid_argument("hc_count must be 1 for INKLING2_LOOP");
                if (hc_lowrank != 0)
                    throw std::invalid_argument("hc_lowrank must be 0 for INKLING2_LOOP");
                break;
            case ArchFamily::AFMOE:
                if (hc_count != 1)
                    throw std::invalid_argument("hc_count must be 1 for AFMOE");
                if (hc_lowrank != 0)
                    throw std::invalid_argument("hc_lowrank must be 0 for AFMOE");
                break;
            case ArchFamily::MINIMAX_M2:
                if (hc_count != 1)
                    throw std::invalid_argument("hc_count must be 1 for MINIMAX_M2");
                if (hc_lowrank != 0)
                    throw std::invalid_argument("hc_lowrank must be 0 for MINIMAX_M2");
                break;
            default:
                throw std::invalid_argument("unknown arch_family");
        }

        bool has_gdn = false;
        bool has_qsa = false;
        bool has_swa = false;
        bool has_global_nope = false;
        bool has_gdp = false;
        bool has_gqa = false;
        for (int i = 0; i < n_layers; ++i) {
            switch (layer_types[i]) {
                case LayerType::GDN:         has_gdn = true; break;
                case LayerType::QSA:         has_qsa = true; break;
                case LayerType::SWA:         has_swa = true; break;
                case LayerType::GLOBAL_NOPE: has_global_nope = true; break;
                case LayerType::GDP:         has_gdp = true; break;
                case LayerType::GQA:         has_gqa = true; break;
                default:
                    throw std::invalid_argument("unknown layer_type at layer " + std::to_string(i));
            }
        }

        if (n_experts < 0)
            throw std::invalid_argument("n_experts must be >= 0");
        if (moe_latent_dim < 0 || (moe_latent_dim > 0 && (moe_latent_dim % 64) != 0))
            throw std::invalid_argument("moe_latent_dim must be 0 or multiple of 64");
        if (!std::isfinite(moe_routed_scale) || moe_routed_scale <= 0.0f)
            throw std::invalid_argument("moe_routed_scale must be finite and > 0");
        if (gdp_num_householder < 0)
            throw std::invalid_argument("gdp_num_householder must be >= 0");
        if (gdp_v_head_dim < 0 || (gdp_v_head_dim > 0 && (gdp_v_head_dim % 64) != 0))
            throw std::invalid_argument("gdp_v_head_dim must be 0 or multiple of 64");
        if (!std::isfinite(wide_residual_max_forget) || wide_residual_max_forget < 0.0f || wide_residual_max_forget > 1.0f)
            throw std::invalid_argument("wide_residual_max_forget must be finite and in [0, 1]");
        if (!std::isfinite(relu2_clamp_scale) || relu2_clamp_scale < 0.0f)
            throw std::invalid_argument("relu2_clamp_scale must be finite and >= 0");

        if (!hybrid_layer_pattern.empty()) {
            int parsed_blocks = 0;
            std::array<LayerType, kMaxLayers> pat_mixers{};
            std::array<LayerFfnType, kMaxLayers> pat_ffns{};
            for (size_t idx = 0; idx < hybrid_layer_pattern.size(); ++idx) {
                const char ch = hybrid_layer_pattern[idx];
                if (ch == 'M' || ch == '*') {
                    if (parsed_blocks >= kMaxLayers)
                        throw std::invalid_argument("hybrid_layer_pattern exceeds kMaxLayers");
                    pat_mixers[parsed_blocks] = (ch == 'M') ? LayerType::GDP : LayerType::QSA;
                    pat_ffns[parsed_blocks] = LayerFfnType::NONE;
                    ++parsed_blocks;
                } else if (ch == '-' || ch == 'E') {
                    if (parsed_blocks == 0)
                        throw std::invalid_argument("hybrid_layer_pattern FFN has no preceding mixer");
                    if (pat_ffns[parsed_blocks - 1] != LayerFfnType::NONE)
                        throw std::invalid_argument("hybrid_layer_pattern has back-to-back FFNs");
                    pat_ffns[parsed_blocks - 1] = (ch == '-') ? LayerFfnType::DENSE : LayerFfnType::MOE;
                } else {
                    throw std::invalid_argument("unknown character in hybrid_layer_pattern");
                }
            }
            if (parsed_blocks != n_layers) {
                throw std::invalid_argument("hybrid_layer_pattern block count does not match n_layers");
            }
            for (int i = 0; i < n_layers; ++i) {
                if (layer_types[i] != pat_mixers[i]) {
                    throw std::invalid_argument("layer_types disagrees with hybrid_layer_pattern at layer " + std::to_string(i));
                }
                if (layer_ffn_types[i] != LayerFfnType::DEFAULT && layer_ffn_types[i] != pat_ffns[i]) {
                    throw std::invalid_argument("layer_ffn_types disagrees with hybrid_layer_pattern at layer " + std::to_string(i));
                }
            }
        }

        if (n_experts > 0) {
            check_m64(moe_intermediate, "moe_intermediate");
            if (arch_family != ArchFamily::INKLING2_LOOP && arch_family != ArchFamily::AFMOE &&
                arch_family != ArchFamily::MINIMAX_M2) {
                check_m64(shared_intermediate, "shared_intermediate");
            } else if (shared_intermediate < 0 || (shared_intermediate > 0 && (shared_intermediate % 64) != 0)) {
                throw std::invalid_argument("shared_intermediate must be 0 or multiple of 64 for INKLING2_LOOP/AFMOE/MINIMAX_M2");
            }
            bool has_dense_ffn = false;
            for (int i = 0; i < n_layers; ++i) {
                const LayerFfnType ft = layer_ffn_types[i];
                if (arch_family == ArchFamily::NEMOCHONK_LATENT_MOE || arch_family == ArchFamily::AFMOE) {
                    if (layer_top_k[i] > n_experts)
                        throw std::invalid_argument("invalid layer_top_k at layer " + std::to_string(i));
                    if (ft == LayerFfnType::MOE && layer_top_k[i] == 0)
                        throw std::invalid_argument("MOE layer requires layer_top_k > 0 at layer " + std::to_string(i));
                    if ((ft == LayerFfnType::DENSE || ft == LayerFfnType::NONE) && layer_top_k[i] != 0)
                        throw std::invalid_argument("non-MOE layer requires layer_top_k == 0 at layer " + std::to_string(i));
                    if (ft == LayerFfnType::DENSE) has_dense_ffn = true;
                } else {
                    if (layer_top_k[i] == 0 || layer_top_k[i] > n_experts)
                        throw std::invalid_argument("invalid layer_top_k at layer " + std::to_string(i));
                }
            }
            if (has_dense_ffn) {
                check_m64(dense_intermediate, "dense_intermediate");
            }
        } else {
            check_m64(dense_intermediate, "dense_intermediate");
        }

        if (has_gdn) {
            check_m64(gdn_head_dim, "gdn_head_dim");
            if (gdn_k_heads <= 0 || gdn_v_heads <= 0)
                throw std::invalid_argument("gdn_k_heads and gdn_v_heads must be >0 when GDN layers exist");
        }
        if (has_qsa || has_swa || has_global_nope || has_gdp || has_gqa) {
            check_m64(qsa_head_dim, "qsa_head_dim");
            if (qsa_q_heads <= 0 || qsa_kv_heads <= 0)
                throw std::invalid_argument("qsa_q_heads and qsa_kv_heads must be >0 when attention layers exist");
        }
        if (has_qsa || has_gdp) {
            check_m64(idx_head_dim, "idx_head_dim");
        }
        if (has_swa && swa_window <= 0) {
            throw std::invalid_argument("swa_window must be >0 when SWA layers exist");
        }

        for (int tl : tap_layers) {
            if (tl < 0 || tl >= n_layers) {
                throw std::invalid_argument("tap_layer out of range: " + std::to_string(tl));
            }
        }
        for (int nl : drafter_no_rope_layers) {
            if (nl < 0 || (drafter_layers > 0 && nl >= drafter_layers)) {
                throw std::invalid_argument("drafter_no_rope_layer out of range: " + std::to_string(nl));
            }
        }
        if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f) {
            throw std::invalid_argument("rms_norm_eps must be finite and > 0");
        }
        if (!std::isfinite(post_norm_eps) || post_norm_eps <= 0.0f) {
            throw std::invalid_argument("post_norm_eps must be finite and > 0");
        }
        if (!std::isfinite(qk_scale_factor) || qk_scale_factor <= 0.0f) {
            throw std::invalid_argument("qk_scale_factor must be finite and > 0");
        }
        if (!std::isfinite(output_multiplier) || output_multiplier <= 0.0f) {
            throw std::invalid_argument("output_multiplier must be finite and > 0");
        }
        if (!std::isfinite(final_logit_softcapping) || final_logit_softcapping < 0.0f) {
            throw std::invalid_argument("final_logit_softcapping must be finite and >= 0");
        }
        if (ple_ng3_heads < 0 || ple_ng3_head_dim < 0 || ple_ng3_row_bytes < 0) {
            throw std::invalid_argument("ple_ng3_* fields must be >= 0");
        }
        if (ple_ng3_heads > 0 && ple_ng3_head_dim > 0 && ple_embed_dim > 0 &&
            ple_ng3_heads * ple_ng3_head_dim != ple_embed_dim) {
            throw std::invalid_argument("ple_ng3_heads * ple_ng3_head_dim must equal ple_embed_dim");
        }
        if (lastkv.enabled) {
            if (lastkv.chunk_size < 0) {
                throw std::invalid_argument("lastkv.chunk_size must be >= 0");
            }
            if (lastkv.sink_tokens < 0) {
                throw std::invalid_argument("lastkv.sink_tokens must be >= 0");
            }
            if (lastkv.chunk_size == 0 && lastkv.sink_tokens > 0) {
                throw std::invalid_argument("lastkv.sink_tokens > 0 requires lastkv.chunk_size > 0");
            }
            if (idx_n_heads > 0 && !lastkv.keep_own_indexer) {
                throw std::invalid_argument("lastkv requires keep_own_indexer == true when indexer is present");
            }
            if (lastkv.dyn_rank < 0 || lastkv.dyn_rank > 256) {
                throw std::invalid_argument("lastkv.dyn_rank must be in [0, 256]");
            }
            if (lastkv.use_dyn_adapter && lastkv.dyn_rank <= 0) {
                throw std::invalid_argument("lastkv.dyn_rank must be > 0 when use_dyn_adapter is enabled");
            }
            if (lastkv.use_dyn_adapter && !lastkv.use_cross_head_dual_donor) {
                throw std::invalid_argument("lastkv.use_dyn_adapter requires use_cross_head_dual_donor == true");
            }
            if (qsa_q_heads <= 0 || qsa_kv_heads <= 0 || (qsa_q_heads % qsa_kv_heads) != 0) {
                throw std::invalid_argument("lastkv requires qsa_q_heads divisible by qsa_kv_heads");
            }
            if (lastkv.donor_layers.empty()) {
                throw std::invalid_argument("lastkv.donor_layers must not be empty when lastkv is enabled");
            }
            auto is_lkv_attn = [](LayerType lt) noexcept {
                return lt == LayerType::QSA || lt == LayerType::GLOBAL_NOPE;
            };
            std::array<uint8_t, kMaxLayers> donor_seen{};
            bool any_global_nope_donor = false;
            bool any_qsa_donor = false;
            for (int d : lastkv.donor_layers) {
                if (d < 0 || d >= n_layers || !is_lkv_attn(layer_types[d])) {
                    throw std::invalid_argument("lastkv donor layer must be a valid QSA or GLOBAL_NOPE layer: " + std::to_string(d));
                }
                if (donor_seen[static_cast<size_t>(d)]) {
                    throw std::invalid_argument("lastkv.donor_layers contains duplicate layer: " + std::to_string(d));
                }
                donor_seen[static_cast<size_t>(d)] = 1;
                if (layer_types[d] == LayerType::GLOBAL_NOPE) any_global_nope_donor = true;
                else any_qsa_donor = true;
                if (lastkv.consumer_to_donor[static_cast<size_t>(d)] >= 0) {
                    throw std::invalid_argument("lastkv donor layer cannot also be a consumer: " + std::to_string(d));
                }
            }
            if (any_global_nope_donor && any_qsa_donor) {
                throw std::invalid_argument("lastkv.donor_layers cannot mix QSA and GLOBAL_NOPE layer types");
            }
            // Effective LastKV RoPE dim: Muse GLOBAL_NOPE layers are 100% NoPE (rope_rot=0;
            // ModelShape::rope_rot_dim=128 applies ONLY to Muse's SWA layers!).
            const int eff_rope_rot = any_global_nope_donor ? 0 : rope_rot_dim;
            // Supported 4-model flagship geometries:
            //   <256,  64>: Qwen4 35B & Flash-Next 125B (Partial IMRoPE)
            //   <128,   0>: Muse 30B (13 GLOBAL_NOPE layers, pure NoPE, nope_dim=128)
            //   <128, 128>: Optional full-RoPE D=128 variant
            //   <256,   0>: Mistral 5 Nano 95B (Sparse MQA, pure NoPE)
            const bool supported_geom =
                (qsa_head_dim == 256 && eff_rope_rot == 64)  ||
                (qsa_head_dim == 128 && eff_rope_rot == 0)   ||
                (qsa_head_dim == 128 && eff_rope_rot == 128) ||
                (qsa_head_dim == 256 && eff_rope_rot == 0);
            if (!supported_geom) {
                throw std::invalid_argument(
                    "lastkv requires supported (qsa_head_dim, eff_rope_rot) in {(256,64), (128,0), (128,128), (256,0)}, got (" +
                    std::to_string(qsa_head_dim) + "," + std::to_string(eff_rope_rot) + ")");
            }
            const int nope_dim = qsa_head_dim - eff_rope_rot;
            if (lastkv.use_dyn_adapter && nope_dim <= 0) {
                throw std::invalid_argument("lastkv.use_dyn_adapter requires nope_dim = qsa_head_dim - eff_rope_rot > 0");
            }
            std::array<uint8_t, kMaxLayers> consumer_seen{};
            for (int c : lastkv.consumer_layers) {
                if (c < 0 || c >= n_layers) {
                    throw std::invalid_argument("lastkv.consumer_layers contains out-of-range layer: " + std::to_string(c));
                }
                if (consumer_seen[static_cast<size_t>(c)]) {
                    throw std::invalid_argument("lastkv.consumer_layers contains duplicate layer: " + std::to_string(c));
                }
                consumer_seen[static_cast<size_t>(c)] = 1;
                if (lastkv.consumer_to_donor[static_cast<size_t>(c)] < 0) {
                    throw std::invalid_argument("lastkv.consumer_layers entry missing from consumer_to_donor: " + std::to_string(c));
                }
            }
            const bool pure_donor = (lastkv.consumer_own_pages(512) == 0);
            for (int c = 0; c < kMaxLayers; ++c) {
                const int d = static_cast<int>(lastkv.consumer_to_donor[static_cast<size_t>(c)]);
                if (d < 0) continue;
                if (c >= n_layers) {
                    throw std::invalid_argument("lastkv consumer layer out of range (>= n_layers): " + std::to_string(c));
                }
                if (!consumer_seen[static_cast<size_t>(c)]) {
                    throw std::invalid_argument("lastkv.consumer_to_donor entry missing from consumer_layers: " + std::to_string(c));
                }
                if (!is_lkv_attn(layer_types[c])) {
                    throw std::invalid_argument("lastkv consumer layer must be a QSA or GLOBAL_NOPE layer: " + std::to_string(c));
                }
                if (!lastkv.is_donor(d)) {
                    throw std::invalid_argument("lastkv consumer " + std::to_string(c) + " references non-donor layer " + std::to_string(d));
                }
                if (layer_types[c] != layer_types[d]) {
                    throw std::invalid_argument("lastkv consumer " + std::to_string(c) + " and donor " + std::to_string(d) + " must share layer type");
                }
                if (pure_donor && d > c) {
                    throw std::invalid_argument("lastkv pure-donor consumer (chunk_size==0) cannot precede its donor layer " + std::to_string(d));
                }
            }
            if (lastkv.use_cross_head_dual_donor) {
                if (qsa_kv_heads != 2) {
                    throw std::invalid_argument("lastkv cross-head dual donor requires qsa_kv_heads == 2");
                }
            }
        }
    }

    double avg_top_k() const {
        double s = 0.0;
        for (int i = 0; i < n_layers; ++i) s += layer_top_k[i];
        return s / double(n_layers);
    }

    int num_gdn_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::GDN) ++c;
        return c;
    }

    int num_qsa_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::QSA) ++c;
        return c;
    }

    int num_donor_qsa_layers() const {
        if (!lastkv.enabled) return num_qsa_layers();
        int c = 0;
        for (int i = 0; i < n_layers; ++i) {
            if (layer_types[i] == LayerType::QSA && !lastkv.is_consumer(i)) ++c;
        }
        return c;
    }

    int num_donor_global_attn_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) {
            const bool is_glob = (layer_types[i] == LayerType::QSA || layer_types[i] == LayerType::GLOBAL_NOPE);
            if (!is_glob) continue;
            if (!lastkv.enabled || !lastkv.is_consumer(i)) ++c;
        }
        return c;
    }

    // Effective RoPE rotary dimension for LastKV attention layers:
    // Muse's 13 GLOBAL_NOPE layers are 100% NoPE (0 rotary dims; rope_rot_dim=128 applies only to SWA).
    int lastkv_effective_rope_rot_dim() const noexcept {
        if (lastkv.enabled && !lastkv.donor_layers.empty()) {
            const int d0 = lastkv.donor_layers[0];
            if (d0 >= 0 && d0 < n_layers && layer_types[d0] == LayerType::GLOBAL_NOPE) {
                return 0;
            }
        } else if (arch_family == ArchFamily::DENSE_HYBRID) {
            return 0;
        }
        return rope_rot_dim;
    }

    int num_swa_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::SWA) ++c;
        return c;
    }

    int num_global_nope_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::GLOBAL_NOPE) ++c;
        return c;
    }

    int num_gdp_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::GDP) ++c;
        return c;
    }

    int num_gqa_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (layer_types[i] == LayerType::GQA) ++c;
        return c;
    }

    LayerFfnType effective_ffn_type(int layer) const {
        if (layer < 0 || layer >= n_layers) return LayerFfnType::NONE;
        if (layer_ffn_types[layer] != LayerFfnType::DEFAULT) return layer_ffn_types[layer];
        if (n_experts > 0 && layer_top_k[layer] > 0) return LayerFfnType::MOE;
        return LayerFfnType::DENSE;
    }

    int num_moe_ffn_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (effective_ffn_type(i) == LayerFfnType::MOE) ++c;
        return c;
    }

    int num_dense_ffn_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (effective_ffn_type(i) == LayerFfnType::DENSE) ++c;
        return c;
    }

    int num_none_ffn_layers() const {
        int c = 0;
        for (int i = 0; i < n_layers; ++i) if (effective_ffn_type(i) == LayerFfnType::NONE) ++c;
        return c;
    }

    // Populates n_layers, layer_types, layer_ffn_types, layer_ffn_is_moe, and layer_top_k
    // from a NemoChonk hybrid_layer_pattern ('M'=GDP, '*'=QSA/Sparse MQA, '-'=Dense FFN, 'E'=MoE FFN).
    void apply_hybrid_layer_pattern(const std::string& pattern, uint8_t moe_top_k) {
        if (pattern.empty()) {
            throw std::invalid_argument("hybrid_layer_pattern must not be empty");
        }
        int blk = 0;
        layer_types.fill(LayerType::GDN);
        layer_ffn_types.fill(LayerFfnType::DEFAULT);
        layer_ffn_is_moe.fill(0);
        layer_top_k.fill(0);
        for (size_t idx = 0; idx < pattern.size(); ++idx) {
            const char ch = pattern[idx];
            if (ch == 'M' || ch == '*') {
                if (blk >= kMaxLayers) {
                    throw std::invalid_argument("hybrid_layer_pattern exceeds kMaxLayers");
                }
                layer_types[blk] = (ch == 'M') ? LayerType::GDP : LayerType::QSA;
                layer_ffn_types[blk] = LayerFfnType::NONE;
                layer_ffn_is_moe[blk] = 0;
                layer_top_k[blk] = 0;
                ++blk;
            } else if (ch == '-' || ch == 'E') {
                if (blk == 0) {
                    throw std::invalid_argument("hybrid_layer_pattern FFN has no preceding mixer");
                }
                if (layer_ffn_types[blk - 1] != LayerFfnType::NONE) {
                    throw std::invalid_argument("hybrid_layer_pattern has back-to-back FFNs");
                }
                if (ch == '-') {
                    layer_ffn_types[blk - 1] = LayerFfnType::DENSE;
                    layer_ffn_is_moe[blk - 1] = 0;
                    layer_top_k[blk - 1] = 0;
                } else {
                    layer_ffn_types[blk - 1] = LayerFfnType::MOE;
                    layer_ffn_is_moe[blk - 1] = 1;
                    layer_top_k[blk - 1] = moe_top_k;
                }
            } else {
                throw std::invalid_argument("unknown character in hybrid_layer_pattern");
            }
        }
        n_layers = blk;
        hybrid_layer_pattern = pattern;
    }

    static ModelShape qwen4_35b_a3b(bool adaptive_l0_15_k6 = true) {
        ModelShape s;
        s.name = adaptive_l0_15_k6 ? "Qwen4-35B-A3B-OptC-Adaptive64" : "Qwen4-35B-A3B-OptC-Top4";
        s.arch_family = ArchFamily::QWEN4_EXP;
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "qwen4";
        s.norm_type = NormType::ONE_PLUS_W;
        s.act_type = ActType::SWIGLU;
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
        s.eos_token_ids = {248046, 248044};
        s.expert_tier = ExpertTierMode::VRAM_RESIDENT;
        s.ple_store = PleStoreMode::RAM_INT4_RESIDENT;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = ((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN;
            s.layer_top_k[i] = (adaptive_l0_15_k6 && i < 16) ? 6 : 4;
        }
        s.validate();
        return s;
    }

    // Verified preset for Qwen 3.8 Flash-Next (125B 512E EXL3 + ng3 PLE + DFlash-2).
    static ModelShape flash_next_125b() {
        ModelShape s;
        s.name = "Qwen3.8-Flash-Next-125B-EXL3";
        s.arch_family = ArchFamily::FLASH_NEXT_EXL3;
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "qwen4";
        s.norm_type = NormType::ONE_PLUS_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 48;
        s.hidden_size = 2560; // Non-pow2! Multiple of 64 (and 128)!
        s.vocab_size = 248320;
        s.hc_count = 4;
        s.hc_lowrank = 320;   // Non-pow2! Multiple of 64!
        s.n_experts = 512;
        s.moe_intermediate = 640;
        s.shared_intermediate = 640;
        s.gdn_k_heads = 16;
        s.gdn_v_heads = 48;
        s.gdn_head_dim = 128;
        s.qsa_q_heads = 24;
        s.qsa_kv_heads = 2;
        s.qsa_head_dim = 256;
        s.idx_n_heads = 4;
        s.idx_head_dim = 128;
        s.idx_compress_ratio = 4;
        s.idx_budget = 2048;
        s.rope_rot_dim = 64;
        s.rope_theta = 10000000.0f;
        s.output_gate = OutputGateType::SIGMOID;
        s.hnorm_scope = HNormScope::PER_STREAM;
        s.rms_norm_eps = 1e-6f;
        s.ple_layer_idx = 1; // HF ple_layer_ids=[2] is 1-based -> 0-based Layer 1
        s.ple_embed_dim = 2560;
        s.ple_conv_dilation = 3;
        s.ple_ngram_size = 3;
        s.ple_heads_per_ngram = 8;
        s.ple_ng3_heads = 16;
        s.ple_ng3_head_dim = 160;
        s.ple_ng3_row_bytes = 62;
        s.drafter_layers = 5;
        s.drafter_hidden = 2560;
        s.drafter_n_experts = 0;
        s.tap_layers = {5, 15, 25, 35, 45};
        s.drafter_mask_token_id = 248077;
        s.eos_token_ids = {248046, 248044};
        s.expert_tier = ExpertTierMode::VRAM_RESIDENT;
        s.ple_store = PleStoreMode::DIRECT_NVME_CACHE;
        s.expert_quant = QuantFormat::EXL3_MUL1;
        s.dense_quant = QuantFormat::EXL3_MUL1;
        s.lm_head_quant = QuantFormat::EXL3_MUL1;
        s.max_context_tokens = 262144;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = ((i + 1) % 4 == 0) ? LayerType::QSA : LayerType::GDN;
            s.layer_top_k[i] = 10;
        }
        s.validate();
        return s;
    }

    static ModelShape muse_glimmer_30b() {
        ModelShape s;
        s.name = "Muse-Glimmer-1.5-30B";
        s.arch_family = ArchFamily::DENSE_HYBRID;
        s.tokenizer_type = "muse_bpe";
        s.chat_template = "muse";
        // Per-layer 4 sandwich norms use (1+w); final_norm is ALWAYS STANDARD_W (no +1) for DENSE_HYBRID.
        s.norm_type = NormType::ONE_PLUS_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 52;
        s.hidden_size = 6656; // 104 * 64
        s.vocab_size = 202048;
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 0;
        s.moe_intermediate = 0;
        s.shared_intermediate = 0;
        s.dense_intermediate = 19968; // 312 * 64
        s.gdn_k_heads = 0;
        s.gdn_v_heads = 0;
        s.gdn_head_dim = 0;
        s.qsa_q_heads = 32;
        s.qsa_kv_heads = 2;
        s.qsa_head_dim = 128;
        s.swa_window = 2048;
        s.qk_norm_scaleless = true;
        s.attn_output_gate = true;
        s.idx_n_heads = 0;
        s.idx_head_dim = 0;
        s.idx_compress_ratio = 0;
        s.idx_budget = 0;
        s.rope_rot_dim = 128;
        s.rope_theta = 500000.0f;
        s.output_gate = OutputGateType::SIGMOID;
        s.rms_norm_eps = 1e-5f;
        s.post_norm_eps = 1e-8f;
        s.sandwich_norms = true;
        s.embed_norm_scaleless = true;
        s.qk_scale_factor = 3.87f;
        s.output_multiplier = 0.19611613513818404f; // 1 / sqrt(26)
        s.final_logit_softcapping = 20.0f;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.tap_layers = {1, 13, 25, 37, 49};
        s.bos_token_id = 200000;
        s.pad_token_id = 200018;
        s.eos_token_ids = {200001, 200008};
        s.dense_quant = QuantFormat::NVFP4_UE4M3_G16;
        s.lm_head_quant = QuantFormat::NVFP4_UE4M3_G16;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = ((i + 1) % 4 == 0) ? LayerType::GLOBAL_NOPE : LayerType::SWA;
            s.layer_top_k[i] = 0;
        }
        s.validate();
        return s;
    }

    // Verified preset for Mistral 5 Nano (NemoChonk-Nano-95B-A7B EXL3 2.12bpw + DFlash-2)
    static ModelShape nemochonk_nano_95b() {
        ModelShape s;
        s.name = "NemoChonk-Nano-95B-A7B";
        s.arch_family = ArchFamily::NEMOCHONK_LATENT_MOE;
        s.tokenizer_type = "tekken";
        s.chat_template = "mistral_tekken";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::CLAMPED_RELU2;
        s.n_layers = 40;
        s.hidden_size = 3072; // 48 * 64
        s.vocab_size = 262144;
        s.hc_count = 3;       // 3-stream WideResidual
        s.hc_lowrank = 0;
        s.n_experts = 512;
        s.moe_intermediate = 4096;
        s.shared_intermediate = 4096;
        s.dense_intermediate = 12288;
        s.moe_latent_dim = 768;
        s.moe_routed_scale = 3.16f;
        s.gdn_k_heads = 24;   // gdp_n_qk_heads
        s.gdn_v_heads = 24;   // gdp_n_v_heads
        s.gdn_head_dim = 128; // gdp_qk_head_dim
        s.gdp_num_householder = 3;
        s.gdp_v_head_dim = 64;
        s.qsa_q_heads = 16;   // Sparse MQA Q heads
        s.qsa_kv_heads = 1;   // Sparse MQA KV heads
        s.qsa_head_dim = 256;
        s.idx_n_heads = 4;    // DSA Lightning Indexer
        s.idx_head_dim = 128;
        s.idx_compress_ratio = 1;
        s.idx_budget = 2048;
        s.rope_rot_dim = 0;   // NoPE Sparse MQA
        s.rope_theta = 10000.0f;
        s.rms_norm_eps = 1e-5f;
        s.post_norm_eps = 1e-6f; // dsa_norm_eps
        s.wide_residual_max_forget = 0.1f;
        s.relu2_clamp_scale = 16.0f;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.drafter_layers = 5;
        s.drafter_hidden = 3072;
        s.drafter_n_experts = 0;
        s.tap_layers = {0, 10, 19, 29, 39};
        s.drafter_mask_token_id = 999;
        s.drafter_no_rope_layers = {4};
        s.bos_token_id = 1;
        s.pad_token_id = 11;
        s.eos_token_ids = {2};
        s.expert_tier = ExpertTierMode::VRAM_RESIDENT;
        s.expert_quant = QuantFormat::EXL3_MUL1;
        s.dense_quant = QuantFormat::EXL3_MUL1;
        s.lm_head_quant = QuantFormat::EXL3_MUL1;
        s.max_context_tokens = 1048576;
        s.apply_hybrid_layer_pattern(
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            /*moe_top_k=*/10);
        s.validate();
        return s;
    }

    // Verified preset for MiniMaxAI/MiniMax-M2.7 (228.7B total / 10B active, 62L pure GQA + 256E top-8 MoE)
    // Fits 100% in 2-Tier Zero-SSD (RTX 5090 32 GB VRAM + 48 GB DDR5 RAM) at EXL3 2.0 bpw (55.14 GiB)!
    static ModelShape minimax_m2_7() {
        ModelShape s;
        s.name = "MiniMax-M2.7";
        s.arch_family = ArchFamily::MINIMAX_M2;
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "minimax_m2";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 62;
        s.hidden_size = 3072; // 24 * 128
        s.vocab_size = 200064;
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 256;
        s.moe_intermediate = 1536; // 12 * 128
        s.shared_intermediate = 0;
        s.dense_intermediate = 0;
        s.moe_routed_scale = 1.0f;
        s.gdn_k_heads = 0;
        s.gdn_v_heads = 0;
        s.gdn_head_dim = 0;
        s.qsa_q_heads = 48;
        s.qsa_kv_heads = 8;
        s.qsa_head_dim = 128;
        s.swa_window = 0;
        s.idx_n_heads = 0;
        s.idx_head_dim = 0;
        s.idx_compress_ratio = 0;
        s.idx_budget = 0;
        s.rope_rot_dim = 64; // 50% partial neox RoPE (rotary_dim=64 of head_dim=128)
        s.rope_theta = 5000000.0f;
        s.rms_norm_eps = 1e-6f;
        s.final_logit_softcapping = 0.0f;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.bos_token_id = 200034; // ]~!b[
        s.eos_token_ids = {200020}; // [e~[
        s.expert_tier = ExpertTierMode::PINNED_RAM_ROTATION;
        s.expert_quant = QuantFormat::EXL3_MCG;
        s.dense_quant = QuantFormat::EXL3_MCG;
        s.lm_head_quant = QuantFormat::EXL3_MCG;
        s.max_context_tokens = 204800;
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = LayerType::GQA;
            s.layer_ffn_types[i] = LayerFfnType::MOE;
            s.layer_ffn_is_moe[i] = 1;
            s.layer_top_k[i] = 8;
        }
        s.validate();
        return s;
    }
};

} // namespace optc
