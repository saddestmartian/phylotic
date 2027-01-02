#pragma once
// Container metadata v1/v2 parser (`model_metadata.hpp`)
// Parses structured `schema_version >= 2` + `model_shape` JSON via `json_mini.hpp`
// and falls back 100% bit-identically to legacy v1 `shape_from_metadata()` when absent.

#include "json_mini.hpp"
#include "model_shape.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace optc {

struct ParsedModelMeta {
    ModelShape shape;
    size_t default_arena_bytes = 0;
    int default_max_ctx = 0;
    int schema_version = 1;
    std::string tiered_opme_file;
};

namespace detail {

inline std::string ascii_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline int parse_meta_int(const JsonVal& v, const char* field) {
    if (v.kind != JsonVal::JNum || !std::isfinite(v.num)) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be a number");
    }
    const double t = std::trunc(v.num);
    if (t != v.num ||
        v.num < static_cast<double>((std::numeric_limits<int>::min)()) ||
        v.num > static_cast<double>((std::numeric_limits<int>::max)())) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be an int32");
    }
    return static_cast<int>(v.num);
}

inline uint64_t parse_meta_u64(const JsonVal& v, const char* field) {
    if (v.kind != JsonVal::JNum || !std::isfinite(v.num)) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be a non-negative integer");
    }
    if (v.has_u64) return v.u64;
    throw std::invalid_argument(std::string("metadata field '") + field + "' must be a non-negative uint64 integer");
}

inline float parse_meta_float(const JsonVal& v, const char* field) {
    if (v.kind != JsonVal::JNum || !std::isfinite(v.num)) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be a finite number");
    }
    return static_cast<float>(v.num);
}

inline bool parse_meta_bool(const JsonVal& v, const char* field) {
    if (v.kind != JsonVal::JBool) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be a boolean");
    }
    return v.b;
}

inline std::string parse_meta_string(const JsonVal& v, const char* field) {
    if (v.kind != JsonVal::JStr) {
        throw std::invalid_argument(std::string("metadata field '") + field + "' must be a string");
    }
    return v.str;
}

inline ArchFamily parse_arch_family(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "arch_family");
        if (iv == 0) return ArchFamily::QWEN4_EXP;
        if (iv == 1) return ArchFamily::DENSE_HYBRID;
        if (iv == 2) return ArchFamily::NEMOCHONK_LATENT_MOE;
        if (iv == 3) return ArchFamily::FLASH_NEXT_EXL3;
        if (iv == 4) return ArchFamily::INKLING2_LOOP;
        if (iv == 5) return ArchFamily::AFMOE;
        if (iv == 6) return ArchFamily::MINIMAX_M2;
        throw std::invalid_argument("unknown arch_family enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "qwen4_exp") return ArchFamily::QWEN4_EXP;
        if (s == "dense_hybrid") return ArchFamily::DENSE_HYBRID;
        if (s == "nemochonk_latent_moe") return ArchFamily::NEMOCHONK_LATENT_MOE;
        if (s == "flash_next_exl3" || s == "agnes_pro" || s == "agnes_pro_text") return ArchFamily::FLASH_NEXT_EXL3;
        if (s == "inkling2_loop" || s == "inkling2") return ArchFamily::INKLING2_LOOP;
        if (s == "afmoe" || s == "neo_lite" || s == "neo-lite" || s == "trinity_large" || s == "trinity-large") return ArchFamily::AFMOE;
        if (s == "minimax_m2" || s == "minimax-m2" || s == "minimax_m2_7" || s == "minimax-m2.7" || s == "minimax") return ArchFamily::MINIMAX_M2;
        throw std::invalid_argument("unknown arch_family: " + v.str);
    }
    throw std::invalid_argument("metadata field 'arch_family' must be string or int");
}

inline LayerType parse_layer_type(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "layer_types[]");
        if (iv >= 0 && iv <= static_cast<int>(LayerType::GQA)) {
            return static_cast<LayerType>(iv);
        }
        throw std::invalid_argument("unknown layer_type enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "gdn") return LayerType::GDN;
        if (s == "qsa") return LayerType::QSA;
        if (s == "swa") return LayerType::SWA;
        if (s == "global_nope") return LayerType::GLOBAL_NOPE;
        if (s == "gdp") return LayerType::GDP;
        if (s == "gqa") return LayerType::GQA;
        throw std::invalid_argument("unknown layer_type: " + v.str);
    }
    throw std::invalid_argument("layer_types elements must be string or int");
}

inline NormType parse_norm_type(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "norm_type");
        if (iv == 0) return NormType::ONE_PLUS_W;
        if (iv == 1) return NormType::STANDARD_W;
        throw std::invalid_argument("unknown norm_type enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "one_plus_w") return NormType::ONE_PLUS_W;
        if (s == "standard_w") return NormType::STANDARD_W;
        throw std::invalid_argument("unknown norm_type: " + v.str);
    }
    throw std::invalid_argument("metadata field 'norm_type' must be string or int");
}

inline ActType parse_act_type(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "act_type");
        if (iv == 0) return ActType::SWIGLU;
        if (iv == 1) return ActType::CLAMPED_RELU2;
        throw std::invalid_argument("unknown act_type enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "swiglu") return ActType::SWIGLU;
        if (s == "clamped_relu2") return ActType::CLAMPED_RELU2;
        throw std::invalid_argument("unknown act_type: " + v.str);
    }
    throw std::invalid_argument("metadata field 'act_type' must be string or int");
}

inline OutputGateType parse_output_gate(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "output_gate");
        if (iv == 0) return OutputGateType::SIGMOID;
        if (iv == 1) return OutputGateType::SILU;
        throw std::invalid_argument("unknown output_gate enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "sigmoid") return OutputGateType::SIGMOID;
        if (s == "silu") return OutputGateType::SILU;
        throw std::invalid_argument("unknown output_gate: " + v.str);
    }
    throw std::invalid_argument("metadata field 'output_gate' must be string or int");
}

inline HNormScope parse_hnorm_scope(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "hnorm_scope");
        if (iv == 0) return HNormScope::PER_STREAM;
        if (iv == 1) return HNormScope::FLAT;
        throw std::invalid_argument("unknown hnorm_scope enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "per_stream") return HNormScope::PER_STREAM;
        if (s == "flat") return HNormScope::FLAT;
        throw std::invalid_argument("unknown hnorm_scope: " + v.str);
    }
    throw std::invalid_argument("metadata field 'hnorm_scope' must be string or int");
}

inline ExpertTierMode parse_expert_tier(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "expert_tier");
        if (iv == 0) return ExpertTierMode::VRAM_RESIDENT;
        if (iv == 1) return ExpertTierMode::PINNED_RAM_ROTATION;
        throw std::invalid_argument("unknown expert_tier enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "vram_resident") return ExpertTierMode::VRAM_RESIDENT;
        if (s == "pinned_ram_rotation") return ExpertTierMode::PINNED_RAM_ROTATION;
        throw std::invalid_argument("unknown expert_tier: " + v.str);
    }
    throw std::invalid_argument("metadata field 'expert_tier' must be string or int");
}

inline PleStoreMode parse_ple_store(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "ple_store");
        if (iv == 0) return PleStoreMode::RAM_INT4_RESIDENT;
        if (iv == 1) return PleStoreMode::DIRECT_NVME_CACHE;
        throw std::invalid_argument("unknown ple_store enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "ram_int4_resident") return PleStoreMode::RAM_INT4_RESIDENT;
        if (s == "direct_nvme_cache") return PleStoreMode::DIRECT_NVME_CACHE;
        throw std::invalid_argument("unknown ple_store: " + v.str);
    }
    throw std::invalid_argument("metadata field 'ple_store' must be string or int");
}

inline LayerFfnType parse_layer_ffn_type(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, "layer_ffn_types[]");
        if (iv >= 0 && iv <= static_cast<int>(LayerFfnType::MOE)) {
            return static_cast<LayerFfnType>(iv);
        }
        throw std::invalid_argument("unknown layer_ffn_type enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "default") return LayerFfnType::DEFAULT;
        if (s == "none") return LayerFfnType::NONE;
        if (s == "dense") return LayerFfnType::DENSE;
        if (s == "moe") return LayerFfnType::MOE;
        throw std::invalid_argument("unknown layer_ffn_type: " + v.str);
    }
    throw std::invalid_argument("layer_ffn_types elements must be string or int");
}

inline QuantFormat parse_quant_format(const JsonVal& v, const char* field) {
    if (v.kind == JsonVal::JNum) {
        const int iv = parse_meta_int(v, field);
        if (iv >= 0 && iv <= static_cast<int>(QuantFormat::EXL3_MCG)) {
            return static_cast<QuantFormat>(iv);
        }
        throw std::invalid_argument(std::string("unknown ") + field + " enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = ascii_lower(v.str);
        if (s == "bf16") return QuantFormat::BF16;
        if (s == "fp32") return QuantFormat::FP32;
        if (s == "nvfp4" || s == "nvfp4_ue4m3_g16" || s == "mxf4_1t") return QuantFormat::NVFP4_UE4M3_G16;
        if (s == "h64_int6" || s == "h64_int6_g64") return QuantFormat::H64_INT6_G64;
        if (s == "int6_g32") return QuantFormat::INT6_G32;
        if (s == "int8_scaled") return QuantFormat::INT8_SCALED;
        if (s == "int4_ple") return QuantFormat::INT4_PLE;
        if (s == "h64_int8" || s == "h64_int8_g64") return QuantFormat::H64_INT8_G64;
        if (s == "int8_row") return QuantFormat::INT8_ROW;
        if (s == "fp8_e4m3") return QuantFormat::FP8_E4M3;
        if (s == "exl3_mul1") return QuantFormat::EXL3_MUL1;
        if (s == "fp16") return QuantFormat::FP16;
        if (s == "mxfp4" || s == "mxfp4_ue8m0_g32") return QuantFormat::MXFP4_UE8M0_G32;
        if (s == "mxfp8" || s == "mxfp8_u8") return QuantFormat::MXFP8_U8;
        if (s == "exl3_mcg") return QuantFormat::EXL3_MCG;
        throw std::invalid_argument(std::string("unknown ") + field + ": " + v.str);
    }
    throw std::invalid_argument(std::string("metadata field '") + field + "' must be string or int");
}

inline ParsedModelMeta parse_legacy_v1_metadata(const std::string& meta_json) {
    ParsedModelMeta out;
    out.schema_version = 1;
    if (meta_json.find("qwen4_mini_m6") != std::string::npos || meta_json.find("qwen4_mini_m8") != std::string::npos) {
        const bool is_m8 = (meta_json.find("qwen4_mini_m8") != std::string::npos);
        ModelShape s;
        s.name = is_m8 ? "Qwen4-Exact-M8" : "Qwen4-Mini-M6";
        s.n_layers = 4;
        s.hidden_size = 256;
        s.vocab_size = 512;
        s.hc_count = 4;
        s.hc_lowrank = 64;
        s.n_experts = 16;
        s.moe_intermediate = 64;
        s.shared_intermediate = 64;
        s.gdn_k_heads = 2;
        s.gdn_v_heads = 4;
        s.gdn_head_dim = 128;
        s.qsa_q_heads = 4;
        s.qsa_kv_heads = 2;
        s.qsa_head_dim = 256;
        s.idx_n_heads = 4;
        s.idx_head_dim = 128;
        s.idx_budget = is_m8 ? 16 : 2048;
        s.ple_layer_idx = 1;
        s.ple_embed_dim = 128;
        for (int i = 0; i < 4; ++i) {
            s.layer_types[i] = (i == 3) ? LayerType::QSA : LayerType::GDN;
            s.layer_top_k[i] = (i < 2) ? 6 : 4;
        }
        s.validate();
        out.shape = std::move(s);
        out.default_arena_bytes = 128ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 512;
        return out;
    }
    if (meta_json.find("flash_next") != std::string::npos) {
        out.shape = ModelShape::flash_next_125b();
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 4096;
        return out;
    }
    out.shape = ModelShape::qwen4_35b_a3b(true);
    out.default_arena_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    out.default_max_ctx = 16384;
    return out;
}

} // namespace detail

inline const char* arch_family_name(ArchFamily af) {
    switch (af) {
        case ArchFamily::QWEN4_EXP:            return "qwen4_exp";
        case ArchFamily::DENSE_HYBRID:         return "dense_hybrid";
        case ArchFamily::NEMOCHONK_LATENT_MOE: return "nemochonk_latent_moe";
        case ArchFamily::FLASH_NEXT_EXL3:      return "flash_next_exl3";
        case ArchFamily::INKLING2_LOOP:        return "inkling2_loop";
        case ArchFamily::AFMOE:                return "afmoe";
        case ArchFamily::MINIMAX_M2:           return "minimax_m2";
    }
    return "qwen4_exp";
}

inline const char* layer_type_name(LayerType lt) {
    switch (lt) {
        case LayerType::GDN:         return "GDN";
        case LayerType::QSA:         return "QSA";
        case LayerType::SWA:         return "SWA";
        case LayerType::GLOBAL_NOPE: return "GLOBAL_NOPE";
        case LayerType::GDP:         return "GDP";
        case LayerType::GQA:         return "GQA";
    }
    return "GDN";
}

inline const char* norm_type_name(NormType nt) {
    switch (nt) {
        case NormType::ONE_PLUS_W: return "one_plus_w";
        case NormType::STANDARD_W: return "standard_w";
    }
    return "one_plus_w";
}

inline const char* act_type_name(ActType at) {
    switch (at) {
        case ActType::SWIGLU:        return "swiglu";
        case ActType::CLAMPED_RELU2: return "clamped_relu2";
    }
    return "swiglu";
}

inline const char* layer_ffn_type_name(LayerFfnType ft) {
    switch (ft) {
        case LayerFfnType::DEFAULT: return "default";
        case LayerFfnType::NONE:    return "none";
        case LayerFfnType::DENSE:   return "dense";
        case LayerFfnType::MOE:     return "moe";
    }
    return "default";
}

inline const char* quant_format_name(QuantFormat qf) {
    switch (qf) {
        case QuantFormat::BF16:            return "bf16";
        case QuantFormat::FP32:            return "fp32";
        case QuantFormat::NVFP4_UE4M3_G16: return "nvfp4_ue4m3_g16";
        case QuantFormat::H64_INT6_G64:    return "h64_int6_g64";
        case QuantFormat::INT6_G32:        return "int6_g32";
        case QuantFormat::INT8_SCALED:     return "int8_scaled";
        case QuantFormat::INT4_PLE:        return "int4_ple";
        case QuantFormat::H64_INT8_G64:    return "h64_int8_g64";
        case QuantFormat::INT8_ROW:        return "int8_row";
        case QuantFormat::FP8_E4M3:        return "fp8_e4m3";
        case QuantFormat::EXL3_MUL1:       return "exl3_mul1";
        case QuantFormat::FP16:            return "fp16";
        case QuantFormat::MXFP4_UE8M0_G32: return "mxfp4_ue8m0_g32";
        case QuantFormat::MXFP8_U8:        return "mxfp8_u8";
        case QuantFormat::EXL3_MCG:        return "exl3_mcg";
    }
    return "bf16";
}

inline const char* output_gate_name(OutputGateType og) {
    switch (og) {
        case OutputGateType::SIGMOID: return "sigmoid";
        case OutputGateType::SILU:    return "silu";
    }
    return "silu";
}

inline LastKvPrevChunkMode parse_lastkv_prev_chunk_mode(const JsonVal& v) {
    if (v.kind == JsonVal::JNum) {
        const int iv = detail::parse_meta_int(v, "lastkv.prev_chunk_mode");
        if (iv == 0) return LastKvPrevChunkMode::BLEND;
        if (iv == 1) return LastKvPrevChunkMode::SLIDING_1C;
        if (iv == 2) return LastKvPrevChunkMode::SLIDING_1C_BLEND_1C;
        throw std::invalid_argument("unknown lastkv.prev_chunk_mode enum value: " + std::to_string(iv));
    }
    if (v.kind == JsonVal::JStr) {
        const std::string s = detail::ascii_lower(v.str);
        if (s == "blend") return LastKvPrevChunkMode::BLEND;
        if (s == "sliding_1c") return LastKvPrevChunkMode::SLIDING_1C;
        if (s == "sliding_1c_blend_1c") return LastKvPrevChunkMode::SLIDING_1C_BLEND_1C;
        throw std::invalid_argument("unknown lastkv.prev_chunk_mode: " + v.str);
    }
    throw std::invalid_argument("metadata field 'lastkv.prev_chunk_mode' must be string or int");
}

inline ParsedModelMeta parse_jane_metadata(const std::string& meta_json) {
    JsonVal root;
    if (!parse_json_root_public(meta_json, root) || root.kind != JsonVal::JObj) {
        return detail::parse_legacy_v1_metadata(meta_json);
    }

    const JsonVal* sv_node = root.get("schema_version");
    if (!sv_node) {
        return detail::parse_legacy_v1_metadata(meta_json);
    }

    const int sv = detail::parse_meta_int(*sv_node, "schema_version");
    if (sv <= 1) {
        if (sv < 1) {
            throw std::invalid_argument("invalid schema_version: " + std::to_string(sv));
        }
        return detail::parse_legacy_v1_metadata(meta_json);
    }
    if (sv > 2) {
        throw std::invalid_argument("unsupported schema_version: " + std::to_string(sv));
    }

    const JsonVal* ms = root.get("model_shape");
    if (!ms || ms->kind != JsonVal::JObj) {
        throw std::invalid_argument("schema_version=2 metadata requires a 'model_shape' JSON object");
    }

    auto get_field = [&](const char* key) -> const JsonVal* {
        if (const JsonVal* v = ms->get(key)) return v;
        return nullptr;
    };
    auto get_field_or_root = [&](const char* key) -> const JsonVal* {
        if (const JsonVal* v = ms->get(key)) return v;
        return root.get(key);
    };

    ModelShape s;

    if (const JsonVal* af = get_field_or_root("arch_family")) {
        s.arch_family = detail::parse_arch_family(*af);
    }

    // Apply clean arch-family defaults for omitted fields before reading explicit fields
    if (s.arch_family == ArchFamily::DENSE_HYBRID) {
        s.tokenizer_type = "muse_bpe";
        s.chat_template = "muse";
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 0;
        s.moe_intermediate = 0;
        s.shared_intermediate = 0;
        s.gdn_k_heads = 0;
        s.gdn_v_heads = 0;
        s.gdn_head_dim = 0;
        s.idx_n_heads = 0;
        s.idx_head_dim = 0;
        s.idx_compress_ratio = 0;
        s.idx_budget = 0;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.norm_type = NormType::ONE_PLUS_W;
        s.rms_norm_eps = 1e-5f;
        s.post_norm_eps = 1e-8f;
        s.sandwich_norms = true;
        s.embed_norm_scaleless = true;
        s.qk_scale_factor = 3.87f;
        s.output_multiplier = 0.19611613513818404f;
        s.final_logit_softcapping = 20.0f;
        s.dense_quant = QuantFormat::NVFP4_UE4M3_G16;
        s.lm_head_quant = QuantFormat::NVFP4_UE4M3_G16;
    } else if (s.arch_family == ArchFamily::NEMOCHONK_LATENT_MOE) {
        s.tokenizer_type = "tekken";
        s.chat_template = "mistral_tekken";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::CLAMPED_RELU2;
        s.hc_count = 3;
        s.hc_lowrank = 0;
        s.rms_norm_eps = 1e-5f;
        s.post_norm_eps = 1e-6f;
        s.rope_rot_dim = 0;
        s.rope_theta = 10000.0f;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.idx_compress_ratio = 1;
        s.moe_routed_scale = 3.16f;
        s.gdp_num_householder = 3;
        s.gdp_v_head_dim = 64;
        s.wide_residual_max_forget = 0.1f;
        s.relu2_clamp_scale = 16.0f;
        s.expert_quant = QuantFormat::EXL3_MUL1;
        s.dense_quant = QuantFormat::EXL3_MUL1;
        s.lm_head_quant = QuantFormat::EXL3_MUL1;
    } else if (s.arch_family == ArchFamily::FLASH_NEXT_EXL3) {
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "qwen4";
        s.norm_type = NormType::ONE_PLUS_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 48;
        s.hidden_size = 2560;
        s.vocab_size = 248320;
        s.hc_count = 4;
        s.hc_lowrank = 320;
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
        s.ple_layer_idx = 1;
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
        s.drafter_mask_token_id = 248077;
        s.eos_token_ids = {248046, 248044};
        s.expert_tier = ExpertTierMode::VRAM_RESIDENT;
        s.ple_store = PleStoreMode::DIRECT_NVME_CACHE;
        s.expert_quant = QuantFormat::EXL3_MUL1;
        s.dense_quant = QuantFormat::EXL3_MUL1;
        s.lm_head_quant = QuantFormat::EXL3_MUL1;
        s.max_context_tokens = 262144;
    } else if (s.arch_family == ArchFamily::INKLING2_LOOP) {
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "inkling2";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 24;
        s.hidden_size = 2304;
        s.vocab_size = 201024;
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 128;
        s.moe_intermediate = 1152;
        s.shared_intermediate = 0;
        s.moe_routed_scale = 8.0f;
        s.gdn_k_heads = 0;
        s.gdn_v_heads = 0;
        s.gdn_head_dim = 0;
        s.qsa_q_heads = 24;
        s.qsa_kv_heads = 8;
        s.qsa_head_dim = 128;
        s.swa_window = 1024;
        s.idx_n_heads = 0;
        s.idx_head_dim = 0;
        s.idx_compress_ratio = 0;
        s.idx_budget = 0;
        s.rope_rot_dim = 0;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.rms_norm_eps = 1e-6f;
        s.final_logit_softcapping = 30.0f;
        s.eos_token_ids = {200006, 200010, 199999};
        s.expert_quant = QuantFormat::NVFP4_UE4M3_G16;
        s.dense_quant = QuantFormat::FP8_E4M3;
        s.lm_head_quant = QuantFormat::FP8_E4M3;
        s.max_context_tokens = 262144;
        for (int i = 0; i < 24; ++i) {
            s.layer_types[i] = ((i + 1) % 6 == 0) ? LayerType::GLOBAL_NOPE : LayerType::SWA;
            s.layer_top_k[i] = 8;
        }
    } else if (s.arch_family == ArchFamily::AFMOE) {
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "qwen4";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 40;
        s.hidden_size = 1920;
        s.vocab_size = 200192;
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 512;
        s.moe_intermediate = 1920;
        s.shared_intermediate = 1920;
        s.dense_intermediate = 7680;
        s.moe_routed_scale = 2.448f;
        s.gdn_k_heads = 0;
        s.gdn_v_heads = 0;
        s.gdn_head_dim = 0;
        s.qsa_q_heads = 32;
        s.qsa_kv_heads = 8;
        s.qsa_head_dim = 128;
        s.swa_window = 128;
        s.idx_n_heads = 0;
        s.idx_head_dim = 0;
        s.idx_compress_ratio = 0;
        s.idx_budget = 0;
        s.rope_rot_dim = 128;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.rms_norm_eps = 1e-5f;
        s.final_logit_softcapping = 0.0f;
        s.eos_token_ids = {200003};
        s.expert_tier = ExpertTierMode::PINNED_RAM_ROTATION;
        s.expert_quant = QuantFormat::EXL3_MUL1;
        s.dense_quant = QuantFormat::FP8_E4M3;
        s.lm_head_quant = QuantFormat::FP8_E4M3;
        s.max_context_tokens = 524288;
        for (int i = 0; i < 40; ++i) {
            s.layer_types[i] = ((i + 1) % 8 == 0) ? LayerType::GLOBAL_NOPE : LayerType::SWA;
            s.layer_ffn_types[i] = (i < 4) ? LayerFfnType::DENSE : LayerFfnType::MOE;
            s.layer_top_k[i] = (i < 4) ? 0 : 4;
        }
    } else if (s.arch_family == ArchFamily::MINIMAX_M2) {
        s.tokenizer_type = "qwen4_bpe";
        s.chat_template = "minimax_m2";
        s.norm_type = NormType::STANDARD_W;
        s.act_type = ActType::SWIGLU;
        s.n_layers = 62;
        s.hidden_size = 3072;
        s.vocab_size = 200064;
        s.hc_count = 1;
        s.hc_lowrank = 0;
        s.n_experts = 256;
        s.moe_intermediate = 1536;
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
        s.rope_rot_dim = 64;
        s.rope_theta = 5000000.0f;
        s.ple_layer_idx = -1;
        s.ple_embed_dim = 0;
        s.rms_norm_eps = 1e-6f;
        s.final_logit_softcapping = 0.0f;
        s.bos_token_id = 200034;
        s.eos_token_ids = {200020};
        s.expert_tier = ExpertTierMode::PINNED_RAM_ROTATION;
        s.expert_quant = QuantFormat::EXL3_MCG;
        s.dense_quant = QuantFormat::EXL3_MCG;
        s.lm_head_quant = QuantFormat::EXL3_MCG;
        s.max_context_tokens = 204800;
        for (int i = 0; i < 62; ++i) {
            s.layer_types[i] = LayerType::GQA;
            s.layer_ffn_types[i] = LayerFfnType::MOE;
            s.layer_ffn_is_moe[i] = 1;
            s.layer_top_k[i] = 8;
        }
    }

    if (const JsonVal* v = get_field("name")) s.name = detail::parse_meta_string(*v, "name");
    else if (const JsonVal* a = root.get("arch"); a && a->kind == JsonVal::JStr) s.name = a->str;

    if (const JsonVal* v = get_field_or_root("tokenizer_type")) s.tokenizer_type = detail::parse_meta_string(*v, "tokenizer_type");
    if (const JsonVal* v = get_field_or_root("chat_template"))  s.chat_template  = detail::parse_meta_string(*v, "chat_template");
    if (const JsonVal* v = get_field("norm_type"))              s.norm_type      = detail::parse_norm_type(*v);
    if (const JsonVal* v = get_field("act_type"))               s.act_type       = detail::parse_act_type(*v);

    if (const JsonVal* v = get_field("n_layers"))            s.n_layers            = detail::parse_meta_int(*v, "n_layers");
    if (const JsonVal* v = get_field("hidden_size"))         s.hidden_size         = detail::parse_meta_int(*v, "hidden_size");
    if (const JsonVal* v = get_field("vocab_size"))          s.vocab_size          = detail::parse_meta_int(*v, "vocab_size");
    if (const JsonVal* v = get_field("hc_count"))            s.hc_count            = detail::parse_meta_int(*v, "hc_count");
    else if (const JsonVal* v2 = get_field("hc_streams"))    s.hc_count            = detail::parse_meta_int(*v2, "hc_streams");
    if (const JsonVal* v = get_field("hc_lowrank"))          s.hc_lowrank          = detail::parse_meta_int(*v, "hc_lowrank");
    else if (const JsonVal* v2 = get_field("hc_rank"))       s.hc_lowrank          = detail::parse_meta_int(*v2, "hc_rank");
    if (const JsonVal* v = get_field("n_experts"))           s.n_experts           = detail::parse_meta_int(*v, "n_experts");
    if (const JsonVal* v = get_field("moe_intermediate"))    s.moe_intermediate    = detail::parse_meta_int(*v, "moe_intermediate");
    if (const JsonVal* v = get_field("shared_intermediate")) s.shared_intermediate = detail::parse_meta_int(*v, "shared_intermediate");
    if (const JsonVal* v = get_field("dense_intermediate"))  s.dense_intermediate  = detail::parse_meta_int(*v, "dense_intermediate");
    if (const JsonVal* v = get_field("moe_latent_dim"))      s.moe_latent_dim      = detail::parse_meta_int(*v, "moe_latent_dim");
    if (const JsonVal* v = get_field("moe_routed_scale"))    s.moe_routed_scale    = detail::parse_meta_float(*v, "moe_routed_scale");

    if (const JsonVal* v = get_field("gdn_k_heads"))         s.gdn_k_heads         = detail::parse_meta_int(*v, "gdn_k_heads");
    if (const JsonVal* v = get_field("gdn_v_heads"))         s.gdn_v_heads         = detail::parse_meta_int(*v, "gdn_v_heads");
    if (const JsonVal* v = get_field("gdn_head_dim"))        s.gdn_head_dim        = detail::parse_meta_int(*v, "gdn_head_dim");
    if (const JsonVal* v = get_field("gdp_num_householder")) s.gdp_num_householder = detail::parse_meta_int(*v, "gdp_num_householder");
    if (const JsonVal* v = get_field("gdp_v_head_dim"))      s.gdp_v_head_dim      = detail::parse_meta_int(*v, "gdp_v_head_dim");
    if (const JsonVal* v = get_field("qsa_q_heads"))         s.qsa_q_heads         = detail::parse_meta_int(*v, "qsa_q_heads");
    if (const JsonVal* v = get_field("qsa_kv_heads"))        s.qsa_kv_heads        = detail::parse_meta_int(*v, "qsa_kv_heads");
    if (const JsonVal* v = get_field("qsa_head_dim"))        s.qsa_head_dim        = detail::parse_meta_int(*v, "qsa_head_dim");
    if (const JsonVal* v = get_field("swa_window"))          s.swa_window          = detail::parse_meta_int(*v, "swa_window");
    if (const JsonVal* v = get_field("qk_norm_scaleless"))   s.qk_norm_scaleless   = detail::parse_meta_bool(*v, "qk_norm_scaleless");
    if (const JsonVal* v = get_field("attn_output_gate"))    s.attn_output_gate    = detail::parse_meta_bool(*v, "attn_output_gate");

    if (const JsonVal* v = get_field("idx_n_heads"))         s.idx_n_heads         = detail::parse_meta_int(*v, "idx_n_heads");
    if (const JsonVal* v = get_field("idx_head_dim"))        s.idx_head_dim        = detail::parse_meta_int(*v, "idx_head_dim");
    if (const JsonVal* v = get_field("idx_compress_ratio"))  s.idx_compress_ratio  = detail::parse_meta_int(*v, "idx_compress_ratio");
    if (const JsonVal* v = get_field("idx_budget"))          s.idx_budget          = detail::parse_meta_int(*v, "idx_budget");
    if (const JsonVal* v = get_field("rope_rot_dim"))        s.rope_rot_dim        = detail::parse_meta_int(*v, "rope_rot_dim");
    if (const JsonVal* v = get_field("rope_theta")) {
        s.rope_theta = detail::parse_meta_float(*v, "rope_theta");
        if (s.rope_theta <= 0.0f) {
            throw std::invalid_argument("metadata field 'rope_theta' must be > 0");
        }
    }
    if (const JsonVal* v = get_field_or_root("rope_factor")) {
        s.rope_factor = detail::parse_meta_float(*v, "rope_factor");
        if (!std::isfinite(s.rope_factor) || s.rope_factor < 1.0f) {
            throw std::invalid_argument("metadata field 'rope_factor' must be finite and >= 1.0");
        }
    }
    if (const JsonVal* v = get_field_or_root("rope_orig_max_pos")) {
        s.rope_orig_max_pos = detail::parse_meta_int(*v, "rope_orig_max_pos");
        if (s.rope_orig_max_pos < 0) {
            throw std::invalid_argument("metadata field 'rope_orig_max_pos' must be >= 0");
        }
    }
    if (s.rope_factor > 1.0f && s.rope_orig_max_pos <= 0) {
        throw std::invalid_argument("metadata field 'rope_orig_max_pos' must be > 0 when 'rope_factor' > 1.0");
    }

    if (const JsonVal* v = get_field("output_gate"))         s.output_gate         = detail::parse_output_gate(*v);
    if (const JsonVal* v = get_field("hnorm_scope"))         s.hnorm_scope         = detail::parse_hnorm_scope(*v);
    if (const JsonVal* v = get_field("rms_norm_eps"))        s.rms_norm_eps        = detail::parse_meta_float(*v, "rms_norm_eps");
    if (const JsonVal* v = get_field("post_norm_eps"))       s.post_norm_eps       = detail::parse_meta_float(*v, "post_norm_eps");
    if (const JsonVal* v = get_field("sandwich_norms"))      s.sandwich_norms      = detail::parse_meta_bool(*v, "sandwich_norms");
    if (const JsonVal* v = get_field("embed_norm_scaleless")) s.embed_norm_scaleless = detail::parse_meta_bool(*v, "embed_norm_scaleless");
    if (const JsonVal* v = get_field("qk_scale_factor"))     s.qk_scale_factor     = detail::parse_meta_float(*v, "qk_scale_factor");
    if (const JsonVal* v = get_field("output_multiplier"))   s.output_multiplier   = detail::parse_meta_float(*v, "output_multiplier");
    if (const JsonVal* v = get_field("final_logit_softcapping")) s.final_logit_softcapping = detail::parse_meta_float(*v, "final_logit_softcapping");
    if (const JsonVal* v = get_field("wide_residual_max_forget")) s.wide_residual_max_forget = detail::parse_meta_float(*v, "wide_residual_max_forget");
    if (const JsonVal* v = get_field("relu2_clamp_scale"))       s.relu2_clamp_scale       = detail::parse_meta_float(*v, "relu2_clamp_scale");
    if (const JsonVal* v = get_field("ple_layer_idx"))       s.ple_layer_idx       = detail::parse_meta_int(*v, "ple_layer_idx");
    if (const JsonVal* v = get_field("ple_embed_dim"))       s.ple_embed_dim       = detail::parse_meta_int(*v, "ple_embed_dim");
    if (const JsonVal* v = get_field("ple_conv_dilation"))   s.ple_conv_dilation   = detail::parse_meta_int(*v, "ple_conv_dilation");
    if (const JsonVal* v = get_field("ple_ngram_size"))      s.ple_ngram_size      = detail::parse_meta_int(*v, "ple_ngram_size");
    if (const JsonVal* v = get_field("ple_heads_per_ngram")) s.ple_heads_per_ngram = detail::parse_meta_int(*v, "ple_heads_per_ngram");
    const bool has_ple_ng3_heads = (get_field("ple_ng3_heads") != nullptr);
    const bool has_ple_ng3_head_dim = (get_field("ple_ng3_head_dim") != nullptr);
    const bool has_ple_ng3_row_bytes = (get_field("ple_ng3_row_bytes") != nullptr);
    if (const JsonVal* v = get_field("ple_ng3_heads"))       s.ple_ng3_heads       = detail::parse_meta_int(*v, "ple_ng3_heads");
    if (const JsonVal* v = get_field("ple_ng3_head_dim"))    s.ple_ng3_head_dim    = detail::parse_meta_int(*v, "ple_ng3_head_dim");
    if (const JsonVal* v = get_field("ple_ng3_row_bytes"))   s.ple_ng3_row_bytes   = detail::parse_meta_int(*v, "ple_ng3_row_bytes");
    if (s.arch_family == ArchFamily::FLASH_NEXT_EXL3) {
        if ((s.ple_layer_idx < 0 || s.ple_embed_dim <= 0) &&
            !has_ple_ng3_heads && !has_ple_ng3_head_dim && !has_ple_ng3_row_bytes) {
            s.ple_ng3_heads = 0;
            s.ple_ng3_head_dim = 0;
            s.ple_ng3_row_bytes = 0;
        } else if (!has_ple_ng3_head_dim && s.ple_embed_dim > 0 && s.ple_ng3_heads > 0 &&
                   s.ple_ng3_heads * s.ple_ng3_head_dim != s.ple_embed_dim) {
            if ((s.ple_embed_dim % s.ple_ng3_heads) == 0) {
                s.ple_ng3_head_dim = s.ple_embed_dim / s.ple_ng3_heads;
            } else if (!has_ple_ng3_heads) {
                s.ple_ng3_heads = 0;
                s.ple_ng3_head_dim = 0;
            }
        }
    }

    if (const JsonVal* v = get_field("drafter_layers"))      s.drafter_layers      = detail::parse_meta_int(*v, "drafter_layers");
    if (const JsonVal* v = get_field("drafter_hidden"))      s.drafter_hidden      = detail::parse_meta_int(*v, "drafter_hidden");
    if (const JsonVal* v = get_field("drafter_n_experts"))   s.drafter_n_experts   = detail::parse_meta_int(*v, "drafter_n_experts");
    if (const JsonVal* v = get_field("drafter_mask_token_id")) s.drafter_mask_token_id = static_cast<int32_t>(detail::parse_meta_int(*v, "drafter_mask_token_id"));
    if (const JsonVal* nr_arr = get_field("drafter_no_rope_layers")) {
        if (nr_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("model_shape.drafter_no_rope_layers must be an array");
        }
        s.drafter_no_rope_layers.clear();
        s.drafter_no_rope_layers.reserve(nr_arr->arr.size());
        for (const auto& item : nr_arr->arr) {
            s.drafter_no_rope_layers.push_back(detail::parse_meta_int(item, "drafter_no_rope_layers[]"));
        }
    }

    if (const JsonVal* v = get_field("expert_tier"))         s.expert_tier         = detail::parse_expert_tier(*v);
    if (const JsonVal* v = get_field("ple_store"))           s.ple_store           = detail::parse_ple_store(*v);
    if (const JsonVal* v = get_field("expert_quant"))        s.expert_quant        = detail::parse_quant_format(*v, "expert_quant");
    if (const JsonVal* v = get_field_or_root("dense_quant")) s.dense_quant         = detail::parse_quant_format(*v, "dense_quant");
    if (const JsonVal* v = get_field("lm_head_quant"))       s.lm_head_quant       = detail::parse_quant_format(*v, "lm_head_quant");
    if (const JsonVal* v = get_field("residual_x_dtype"))    s.residual_x_dtype    = detail::parse_quant_format(*v, "residual_x_dtype");

    if (const JsonVal* v = get_field("kv_page_tokens"))      s.kv_page_tokens      = detail::parse_meta_int(*v, "kv_page_tokens");
    if (const JsonVal* v = get_field("max_context_tokens"))  s.max_context_tokens  = detail::parse_meta_int(*v, "max_context_tokens");

    const JsonVal* hlp_v = get_field("hybrid_layer_pattern");
    const bool has_explicit_n_layers = (get_field("n_layers") != nullptr);
    const int explicit_n_layers = s.n_layers;
    if (hlp_v) {
        const std::string pat = detail::parse_meta_string(*hlp_v, "hybrid_layer_pattern");
        if (!pat.empty()) {
            s.apply_hybrid_layer_pattern(pat, /*moe_top_k=*/0);
            if (has_explicit_n_layers && s.n_layers != explicit_n_layers) {
                throw std::invalid_argument("hybrid_layer_pattern block count does not match n_layers");
            }
        }
    }

    if (s.n_layers <= 0 || s.n_layers > kMaxLayers) {
        throw std::invalid_argument("n_layers out of range: " + std::to_string(s.n_layers));
    }

    const JsonVal* lt_arr = get_field("layer_types");
    if (lt_arr) {
        if (lt_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("model_shape.layer_types must be an array");
        }
        if (lt_arr->arr.size() != static_cast<size_t>(s.n_layers)) {
            throw std::invalid_argument("model_shape.layer_types length must match n_layers");
        }
        for (int i = 0; i < s.n_layers; ++i) {
            s.layer_types[i] = detail::parse_layer_type(lt_arr->arr[static_cast<size_t>(i)]);
        }
    } else if (s.hybrid_layer_pattern.empty()) {
        throw std::invalid_argument("schema_version=2 metadata requires 'model_shape.layer_types' array");
    }

    if (const JsonVal* ft_arr = get_field("layer_ffn_types")) {
        if (ft_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("model_shape.layer_ffn_types must be an array");
        }
        if (!ft_arr->arr.empty()) {
            if (ft_arr->arr.size() != static_cast<size_t>(s.n_layers)) {
                throw std::invalid_argument("model_shape.layer_ffn_types length must match n_layers");
            }
            for (int i = 0; i < s.n_layers; ++i) {
                s.layer_ffn_types[i] = detail::parse_layer_ffn_type(ft_arr->arr[static_cast<size_t>(i)]);
                if (s.layer_ffn_types[i] != LayerFfnType::DEFAULT) {
                    s.layer_ffn_is_moe[i] = (s.layer_ffn_types[i] == LayerFfnType::MOE) ? 1 : 0;
                }
            }
        }
    }

    if (const JsonVal* fm_arr = get_field("layer_ffn_is_moe")) {
        if (fm_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("model_shape.layer_ffn_is_moe must be an array");
        }
        if (!fm_arr->arr.empty()) {
            if (fm_arr->arr.size() != static_cast<size_t>(s.n_layers)) {
                throw std::invalid_argument("model_shape.layer_ffn_is_moe length must match n_layers");
            }
            for (int i = 0; i < s.n_layers; ++i) {
                const auto& elem = fm_arr->arr[static_cast<size_t>(i)];
                uint8_t flag = 0;
                if (elem.kind == JsonVal::JBool) {
                    flag = elem.b ? 1 : 0;
                } else {
                    const int iv = detail::parse_meta_int(elem, "layer_ffn_is_moe[]");
                    if (iv != 0 && iv != 1) {
                        throw std::invalid_argument("layer_ffn_is_moe[] must be bool or 0/1");
                    }
                    flag = static_cast<uint8_t>(iv);
                }
                s.layer_ffn_is_moe[i] = flag;
            }
        }
    }

    const JsonVal* tk_arr = get_field_or_root("layer_top_k");
    if (s.n_experts > 0) {
        if (!tk_arr || tk_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("schema_version=2 MoE metadata requires 'layer_top_k' array");
        }
        if (tk_arr->arr.size() != static_cast<size_t>(s.n_layers)) {
            throw std::invalid_argument("layer_top_k length must match n_layers");
        }
        for (int i = 0; i < s.n_layers; ++i) {
            const int tk = detail::parse_meta_int(tk_arr->arr[static_cast<size_t>(i)], "layer_top_k[]");
            if (tk < 0 || tk > 255) {
                throw std::invalid_argument("layer_top_k value out of uint8 range at layer " + std::to_string(i));
            }
            s.layer_top_k[i] = static_cast<uint8_t>(tk);
        }
    } else if (tk_arr) {
        if (tk_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("layer_top_k must be an array");
        }
        if (!tk_arr->arr.empty()) {
            if (tk_arr->arr.size() != static_cast<size_t>(s.n_layers)) {
                throw std::invalid_argument("layer_top_k length must match n_layers");
            }
            for (int i = 0; i < s.n_layers; ++i) {
                const int tk = detail::parse_meta_int(tk_arr->arr[static_cast<size_t>(i)], "layer_top_k[]");
                if (tk != 0) {
                    throw std::invalid_argument("layer_top_k must be 0 when n_experts == 0");
                }
                s.layer_top_k[i] = 0;
            }
        }
    }

    const JsonVal* tl_arr = get_field("tap_layers");
    if (!tl_arr) tl_arr = get_field("dflash2_taps");
    if (tl_arr) {
        if (tl_arr->kind != JsonVal::JArr) {
            throw std::invalid_argument("model_shape.tap_layers must be an array");
        }
        s.tap_layers.clear();
        s.tap_layers.reserve(tl_arr->arr.size());
        for (const auto& item : tl_arr->arr) {
            s.tap_layers.push_back(detail::parse_meta_int(item, "tap_layers[]"));
        }
    } else if (s.arch_family == ArchFamily::FLASH_NEXT_EXL3 && s.n_layers == 48) {
        s.tap_layers = {5, 15, 25, 35, 45};
    }

    if (const JsonVal* v = get_field_or_root("bos_token_id")) {
        s.bos_token_id = static_cast<int32_t>(detail::parse_meta_int(*v, "bos_token_id"));
    }
    if (const JsonVal* v = get_field_or_root("pad_token_id")) {
        s.pad_token_id = static_cast<int32_t>(detail::parse_meta_int(*v, "pad_token_id"));
    }
    if (const JsonVal* eos_v = get_field_or_root("eos_token_ids")) {
        s.eos_token_ids.clear();
        if (eos_v->kind == JsonVal::JArr) {
            s.eos_token_ids.reserve(eos_v->arr.size());
            for (const auto& item : eos_v->arr) {
                s.eos_token_ids.push_back(static_cast<int32_t>(detail::parse_meta_int(item, "eos_token_ids[]")));
            }
        } else if (eos_v->kind == JsonVal::JNum) {
            s.eos_token_ids.push_back(static_cast<int32_t>(detail::parse_meta_int(*eos_v, "eos_token_ids")));
        } else {
            throw std::invalid_argument("eos_token_ids must be an int or array of ints");
        }
    }

    // Optional Cross-Layer KV Sharing (LastKV) metadata block
    if (const JsonVal* lkv = get_field_or_root("lastkv")) {
        if (lkv->kind != JsonVal::JObj) {
            throw std::invalid_argument("metadata field 'lastkv' must be an object");
        }
        bool en = true;
        if (const JsonVal* v = lkv->get("enabled")) {
            en = detail::parse_meta_bool(*v, "lastkv.enabled");
        }
        s.lastkv.enabled = en;
        if (en) {
            if (const JsonVal* v = lkv->get("chunk_size")) {
                s.lastkv.chunk_size = detail::parse_meta_int(*v, "lastkv.chunk_size");
            }
            if (const JsonVal* v = lkv->get("sink_tokens")) {
                s.lastkv.sink_tokens = detail::parse_meta_int(*v, "lastkv.sink_tokens");
            }
            if (const JsonVal* v = lkv->get("prev_chunk_mode")) {
                s.lastkv.prev_chunk_mode = parse_lastkv_prev_chunk_mode(*v);
            }
            if (const JsonVal* v = lkv->get("keep_own_indexer")) {
                s.lastkv.keep_own_indexer = detail::parse_meta_bool(*v, "lastkv.keep_own_indexer");
            }
            if (const JsonVal* v = lkv->get("use_cross_head_dual_donor")) {
                s.lastkv.use_cross_head_dual_donor = detail::parse_meta_bool(*v, "lastkv.use_cross_head_dual_donor");
            }
            if (const JsonVal* v = lkv->get("use_dyn_adapter")) {
                s.lastkv.use_dyn_adapter = detail::parse_meta_bool(*v, "lastkv.use_dyn_adapter");
            }
            if (const JsonVal* v = lkv->get("dyn_rank")) {
                s.lastkv.dyn_rank = detail::parse_meta_int(*v, "lastkv.dyn_rank");
            }
            if (const JsonVal* dl = lkv->get("donor_layers")) {
                if (dl->kind != JsonVal::JArr) {
                    throw std::invalid_argument("lastkv.donor_layers must be an array");
                }
                s.lastkv.donor_layers.clear();
                std::array<uint8_t, kMaxLayers> d_seen{};
                for (const auto& item : dl->arr) {
                    const int d_idx = detail::parse_meta_int(item, "lastkv.donor_layers[]");
                    if (d_idx < 0 || d_idx >= kMaxLayers) {
                        throw std::invalid_argument("invalid donor index in lastkv.donor_layers: " + std::to_string(d_idx));
                    }
                    if (d_seen[static_cast<size_t>(d_idx)]) {
                        throw std::invalid_argument("duplicate donor index in lastkv.donor_layers: " + std::to_string(d_idx));
                    }
                    d_seen[static_cast<size_t>(d_idx)] = 1;
                    s.lastkv.donor_layers.push_back(d_idx);
                }
                std::sort(s.lastkv.donor_layers.begin(), s.lastkv.donor_layers.end());
            }
            if (const JsonVal* c2d = lkv->get("consumer_to_donor")) {
                if (c2d->kind != JsonVal::JObj) {
                    throw std::invalid_argument("lastkv.consumer_to_donor must be an object");
                }
                s.lastkv.consumer_to_donor.fill(-1);
                s.lastkv.consumer_layers.clear();
                for (const auto& kv : c2d->obj) {
                    char* endp = nullptr;
                    const long c_idx = std::strtol(kv.first.c_str(), &endp, 10);
                    if (!endp || *endp != '\0' || c_idx < 0 || c_idx >= kMaxLayers) {
                        throw std::invalid_argument("invalid layer key in lastkv.consumer_to_donor: " + kv.first);
                    }
                    if (s.lastkv.consumer_to_donor[static_cast<size_t>(c_idx)] >= 0) {
                        throw std::invalid_argument("duplicate layer key in lastkv.consumer_to_donor: " + kv.first);
                    }
                    const int d_idx = detail::parse_meta_int(kv.second, "lastkv.consumer_to_donor[]");
                    if (d_idx < 0 || d_idx >= kMaxLayers) {
                        throw std::invalid_argument("invalid donor index in lastkv.consumer_to_donor: " + std::to_string(d_idx));
                    }
                    s.lastkv.consumer_to_donor[static_cast<size_t>(c_idx)] = static_cast<int8_t>(d_idx);
                    s.lastkv.consumer_layers.push_back(static_cast<int>(c_idx));
                }
                std::sort(s.lastkv.consumer_layers.begin(), s.lastkv.consumer_layers.end());
            }
        }
    }

    s.validate();

    ParsedModelMeta out;
    out.schema_version = sv;
    // Derive sensible defaults matching legacy sizing, allowing explicit v2 override
    if (s.n_layers <= 4 && s.hidden_size <= 512) {
        out.default_arena_bytes = 128ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 512;
    } else if (s.arch_family == ArchFamily::FLASH_NEXT_EXL3) {
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 65536;
    } else if (s.arch_family == ArchFamily::QWEN4_EXP && s.n_layers >= 48) {
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 4096;
    } else if (s.arch_family == ArchFamily::DENSE_HYBRID) {
        out.default_arena_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 65536;
    } else if (s.arch_family == ArchFamily::NEMOCHONK_LATENT_MOE) {
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 32768;
    } else if (s.arch_family == ArchFamily::INKLING2_LOOP) {
        out.default_arena_bytes = 22ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 131072;
    } else if (s.arch_family == ArchFamily::AFMOE) {
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 131072;
    } else if (s.arch_family == ArchFamily::MINIMAX_M2) {
        out.default_arena_bytes = 28ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 32768;
    } else {
        out.default_arena_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
        out.default_max_ctx = 16384;
    }

    if (const JsonVal* ab = get_field_or_root("default_arena_bytes")) {
        const uint64_t val = detail::parse_meta_u64(*ab, "default_arena_bytes");
        if (val == 0) throw std::invalid_argument("default_arena_bytes must be > 0");
        out.default_arena_bytes = static_cast<size_t>(val);
    }
    if (const JsonVal* mc = get_field_or_root("default_max_ctx")) {
        const int val = detail::parse_meta_int(*mc, "default_max_ctx");
        if (val <= 0) throw std::invalid_argument("default_max_ctx must be > 0");
        out.default_max_ctx = val;
    }
    if (const JsonVal* of = get_field_or_root("tiered_opme_file")) {
        const std::string fname = detail::parse_meta_string(*of, "tiered_opme_file");
        if (!fname.empty()) {
            if (fname.find('/') != std::string::npos || fname.find('\\') != std::string::npos ||
                fname.find("..") != std::string::npos || fname.find(':') != std::string::npos) {
                throw std::invalid_argument("metadata field 'tiered_opme_file' must be a bare sibling filename");
            }
            out.tiered_opme_file = fname;
        }
    }

    out.shape = std::move(s);
    return out;
}

inline std::string serialize_model_shape_v2_json(
    const ModelShape& s,
    size_t default_arena_bytes = 0,
    int default_max_ctx = 0)
{
    std::ostringstream oss;
    oss << "{\"schema_version\":2"
        << ",\"arch_family\":\"" << arch_family_name(s.arch_family) << "\""
        << ",\"tokenizer_type\":\"" << json_escape(s.tokenizer_type) << "\""
        << ",\"chat_template\":\"" << json_escape(s.chat_template) << "\"";
    if (default_arena_bytes > 0) {
        oss << ",\"default_arena_bytes\":" << static_cast<uint64_t>(default_arena_bytes);
    }
    if (default_max_ctx > 0) {
        oss << ",\"default_max_ctx\":" << default_max_ctx;
    }
    oss << ",\"model_shape\":{"
        << "\"name\":\"" << json_escape(s.name) << "\""
        << ",\"arch_family\":\"" << arch_family_name(s.arch_family) << "\""
        << ",\"tokenizer_type\":\"" << json_escape(s.tokenizer_type) << "\""
        << ",\"chat_template\":\"" << json_escape(s.chat_template) << "\""
        << ",\"norm_type\":\"" << norm_type_name(s.norm_type) << "\""
        << ",\"act_type\":\"" << act_type_name(s.act_type) << "\""
        << ",\"n_layers\":" << s.n_layers
        << ",\"hidden_size\":" << s.hidden_size
        << ",\"vocab_size\":" << s.vocab_size
        << ",\"hc_count\":" << s.hc_count
        << ",\"hc_lowrank\":" << s.hc_lowrank
        << ",\"n_experts\":" << s.n_experts
        << ",\"moe_intermediate\":" << s.moe_intermediate
        << ",\"shared_intermediate\":" << s.shared_intermediate
        << ",\"dense_intermediate\":" << s.dense_intermediate
        << ",\"moe_latent_dim\":" << s.moe_latent_dim
        << ",\"moe_routed_scale\":" << std::setprecision(9) << s.moe_routed_scale
        << ",\"gdn_k_heads\":" << s.gdn_k_heads
        << ",\"gdn_v_heads\":" << s.gdn_v_heads
        << ",\"gdn_head_dim\":" << s.gdn_head_dim
        << ",\"gdp_num_householder\":" << s.gdp_num_householder
        << ",\"gdp_v_head_dim\":" << s.gdp_v_head_dim
        << ",\"qsa_q_heads\":" << s.qsa_q_heads
        << ",\"qsa_kv_heads\":" << s.qsa_kv_heads
        << ",\"qsa_head_dim\":" << s.qsa_head_dim
        << ",\"swa_window\":" << s.swa_window
        << ",\"qk_norm_scaleless\":" << (s.qk_norm_scaleless ? "true" : "false")
        << ",\"attn_output_gate\":" << (s.attn_output_gate ? "true" : "false")
        << ",\"idx_n_heads\":" << s.idx_n_heads
        << ",\"idx_head_dim\":" << s.idx_head_dim
        << ",\"idx_compress_ratio\":" << s.idx_compress_ratio
        << ",\"idx_budget\":" << s.idx_budget
        << ",\"rope_rot_dim\":" << s.rope_rot_dim
        << ",\"rope_theta\":" << s.rope_theta
        << ",\"rope_factor\":" << s.rope_factor
        << ",\"rope_orig_max_pos\":" << s.rope_orig_max_pos
        << ",\"output_gate\":\"" << output_gate_name(s.output_gate) << "\""
        << ",\"hnorm_scope\":" << static_cast<int>(s.hnorm_scope)
        << std::setprecision(9)
        << ",\"rms_norm_eps\":" << s.rms_norm_eps
        << ",\"post_norm_eps\":" << s.post_norm_eps
        << ",\"sandwich_norms\":" << (s.sandwich_norms ? "true" : "false")
        << ",\"embed_norm_scaleless\":" << (s.embed_norm_scaleless ? "true" : "false")
        << ",\"qk_scale_factor\":" << s.qk_scale_factor
        << ",\"output_multiplier\":" << s.output_multiplier
        << ",\"final_logit_softcapping\":" << s.final_logit_softcapping
        << ",\"wide_residual_max_forget\":" << s.wide_residual_max_forget
        << ",\"relu2_clamp_scale\":" << s.relu2_clamp_scale
        << ",\"ple_layer_idx\":" << s.ple_layer_idx
        << ",\"ple_embed_dim\":" << s.ple_embed_dim
        << ",\"ple_conv_dilation\":" << s.ple_conv_dilation
        << ",\"ple_ngram_size\":" << s.ple_ngram_size
        << ",\"ple_heads_per_ngram\":" << s.ple_heads_per_ngram
        << ",\"ple_ng3_heads\":" << s.ple_ng3_heads
        << ",\"ple_ng3_head_dim\":" << s.ple_ng3_head_dim
        << ",\"ple_ng3_row_bytes\":" << s.ple_ng3_row_bytes
        << ",\"drafter_layers\":" << s.drafter_layers
        << ",\"drafter_hidden\":" << s.drafter_hidden
        << ",\"drafter_n_experts\":" << s.drafter_n_experts
        << ",\"drafter_mask_token_id\":" << s.drafter_mask_token_id
        << ",\"drafter_no_rope_layers\":[";
    for (size_t i = 0; i < s.drafter_no_rope_layers.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.drafter_no_rope_layers[i];
    }
    oss << "]"
        << ",\"expert_tier\":" << static_cast<int>(s.expert_tier)
        << ",\"ple_store\":" << static_cast<int>(s.ple_store)
        << ",\"expert_quant\":\"" << quant_format_name(s.expert_quant) << "\""
        << ",\"dense_quant\":\"" << quant_format_name(s.dense_quant) << "\""
        << ",\"lm_head_quant\":\"" << quant_format_name(s.lm_head_quant) << "\""
        << ",\"residual_x_dtype\":\"" << quant_format_name(s.residual_x_dtype) << "\""
        << ",\"kv_page_tokens\":" << s.kv_page_tokens
        << ",\"max_context_tokens\":" << s.max_context_tokens
        << ",\"hybrid_layer_pattern\":\"" << json_escape(s.hybrid_layer_pattern) << "\""
        << ",\"layer_types\":[";
    for (int i = 0; i < s.n_layers; ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << layer_type_name(s.layer_types[i]) << "\"";
    }
    oss << "],\"layer_ffn_types\":[";
    for (int i = 0; i < s.n_layers; ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << layer_ffn_type_name(s.layer_ffn_types[i]) << "\"";
    }
    oss << "],\"layer_ffn_is_moe\":[";
    for (int i = 0; i < s.n_layers; ++i) {
        if (i > 0) oss << ",";
        oss << static_cast<int>(s.layer_ffn_is_moe[i]);
    }
    oss << "],\"layer_top_k\":[";
    for (int i = 0; i < s.n_layers; ++i) {
        if (i > 0) oss << ",";
        oss << static_cast<int>(s.layer_top_k[i]);
    }
    oss << "],\"tap_layers\":[";
    for (size_t i = 0; i < s.tap_layers.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.tap_layers[i];
    }
    oss << "],\"bos_token_id\":" << s.bos_token_id
        << ",\"pad_token_id\":" << s.pad_token_id
        << ",\"eos_token_ids\":[";
    for (size_t i = 0; i < s.eos_token_ids.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.eos_token_ids[i];
    }
    oss << "]";
    if (s.lastkv.enabled) {
        oss << ",\"lastkv\":{"
            << "\"enabled\":true"
            << ",\"chunk_size\":" << s.lastkv.chunk_size
            << ",\"sink_tokens\":" << s.lastkv.sink_tokens
            << ",\"prev_chunk_mode\":\"" << lastkv_prev_chunk_mode_name(s.lastkv.prev_chunk_mode) << "\""
            << ",\"keep_own_indexer\":" << (s.lastkv.keep_own_indexer ? "true" : "false")
            << ",\"use_cross_head_dual_donor\":" << (s.lastkv.use_cross_head_dual_donor ? "true" : "false")
            << ",\"use_dyn_adapter\":" << (s.lastkv.use_dyn_adapter ? "true" : "false")
            << ",\"dyn_rank\":" << s.lastkv.dyn_rank
            << ",\"donor_layers\":[";
        for (size_t i = 0; i < s.lastkv.donor_layers.size(); ++i) {
            if (i > 0) oss << ",";
            oss << s.lastkv.donor_layers[i];
        }
        oss << "],\"consumer_to_donor\":{";
        bool first_c = true;
        for (int c : s.lastkv.consumer_layers) {
            if (!first_c) oss << ",";
            first_c = false;
            oss << "\"" << c << "\":" << static_cast<int>(s.lastkv.consumer_to_donor[static_cast<size_t>(c)]);
        }
        oss << "}}";
    }
    oss << "}}";
    return oss.str();
}

} // namespace optc
