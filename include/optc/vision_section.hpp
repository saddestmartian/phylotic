#pragma once
// Pluggable `.jane` Vision Section Reader & Metadata Contract (`vision_section.hpp`)
// Pure C++20 header — ZERO CUDA headers.
// Supports standalone `--section vision=<path>` `.jane` containers ("section": "vision")
// as well as main `.jane` containers with embedded `vision.*` tensors.

#include "container.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

#ifndef OPTC_VISION_ARCH_DEFINED
#define OPTC_VISION_ARCH_DEFINED
enum class VisionArch : uint8_t {
    UNKNOWN     = 0,
    MUSE_VISION = 1, // SigLIP / Muse Vision ViT
    PIXTRAL     = 2, // Mistral / Pixtral 2D-RoPE ViT
    QWEN_VL     = 3, // Qwen-VL / Qwen3.8 / Qwen4 2D-RoPE + 2x2 spatial merger ViT
};

inline const char* vision_arch_name(VisionArch a) noexcept {
    switch (a) {
        case VisionArch::MUSE_VISION: return "muse_vision";
        case VisionArch::PIXTRAL:     return "pixtral";
        case VisionArch::QWEN_VL:     return "qwen_vl";
        default:                      return "unknown";
    }
}

inline bool parse_vision_arch(const std::string& s, VisionArch& out) noexcept {
    std::string low;
    low.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') low.push_back(static_cast<char>(c - 'A' + 'a'));
        else if (c == '-') low.push_back('_');
        else low.push_back(c);
    }
    if (low == "muse_vision" || low == "muse" || low == "muse_vit" ||
        low == "siglip" || low == "siglip_vision_model" || low == "siglip2") {
        out = VisionArch::MUSE_VISION;
        return true;
    }
    if (low == "pixtral" || low == "pixtral_vision" || low == "mistral_vision" ||
        low == "mistral3_vision" || low == "nemochonk_vision") {
        out = VisionArch::PIXTRAL;
        return true;
    }
    if (low == "qwen_vl" || low == "qwen2_vl" || low == "qwen2_5_vl" ||
        low == "qwen3_vl" || low == "qwen3_5_vl" || low == "qwen3_8_vl" ||
        low == "qwen4_vl" || low == "qwen_vl_vision") {
        out = VisionArch::QWEN_VL;
        return true;
    }
    out = VisionArch::UNKNOWN;
    return false;
}
#endif // OPTC_VISION_ARCH_DEFINED

namespace vision_detail {

inline bool starts_with(const std::string& s, const char* prefix) noexcept {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

inline std::string bounded_tensor_name(const char (&buf)[128]) {
    size_t len = 0;
    while (len < 128 && buf[len] != '\0') ++len;
    return std::string(buf, len);
}

inline uint64_t vision_elem_bytes(QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::BF16: return 2;
        case QuantFormat::FP16: return 2;
        case QuantFormat::FP32: return 4;
        default:                return 0;
    }
}

inline bool is_weight_float_format(QuantFormat fmt) noexcept {
    return fmt == QuantFormat::BF16 || fmt == QuantFormat::FP16;
}

inline bool is_any_float_format(QuantFormat fmt) noexcept {
    return fmt == QuantFormat::BF16 || fmt == QuantFormat::FP16 || fmt == QuantFormat::FP32;
}

inline bool json_get_i32(const JsonVal& obj, const char* key, int32_t& out, bool& found, std::string& err) {
    found = false;
    const JsonVal* v = obj.get(key);
    if (!v || v->kind == JsonVal::JNull) return true;
    if (v->kind != JsonVal::JNum || !std::isfinite(v->num)) {
        err = std::string("vision_config.") + key + " must be a finite integer";
        return false;
    }
    const double t = std::trunc(v->num);
    if (t != v->num ||
        v->num < static_cast<double>((std::numeric_limits<int32_t>::min)()) ||
        v->num > static_cast<double>((std::numeric_limits<int32_t>::max)())) {
        err = std::string("vision_config.") + key + " must fit in int32";
        return false;
    }
    out = static_cast<int32_t>(v->num);
    found = true;
    return true;
}

inline bool json_get_f32(const JsonVal& obj, const char* key, float& out, bool& found, std::string& err) {
    found = false;
    const JsonVal* v = obj.get(key);
    if (!v || v->kind == JsonVal::JNull) return true;
    if (v->kind != JsonVal::JNum || !std::isfinite(v->num)) {
        err = std::string("vision_config.") + key + " must be a finite number";
        return false;
    }
    out = static_cast<float>(v->num);
    found = true;
    return true;
}

inline bool json_get_bool(const JsonVal& obj, const char* key, bool& out, bool& found, std::string& err) {
    found = false;
    const JsonVal* v = obj.get(key);
    if (!v || v->kind == JsonVal::JNull) return true;
    if (v->kind != JsonVal::JBool) {
        err = std::string("vision_config.") + key + " must be a boolean";
        return false;
    }
    out = v->b;
    found = true;
    return true;
}

inline bool json_get_str(const JsonVal& obj, const char* key, std::string& out, bool& found, std::string& err) {
    found = false;
    const JsonVal* v = obj.get(key);
    if (!v || v->kind == JsonVal::JNull) return true;
    if (v->kind != JsonVal::JStr) {
        err = std::string("vision_config.") + key + " must be a string";
        return false;
    }
    out = v->str;
    found = true;
    return true;
}

inline bool json_get_f32_3(const JsonVal& obj, const char* key, float out[3], bool& found, std::string& err) {
    found = false;
    const JsonVal* v = obj.get(key);
    if (!v || v->kind == JsonVal::JNull) return true;
    if (v->kind != JsonVal::JArr || v->arr.size() != 3) {
        err = std::string("vision_config.") + key + " must be a 3-element numeric array";
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (v->arr[i].kind != JsonVal::JNum || !std::isfinite(v->arr[i].num)) {
            err = std::string("vision_config.") + key + "[" + std::to_string(i) + "] must be a finite number";
            return false;
        }
        out[i] = static_cast<float>(v->arr[i].num);
    }
    found = true;
    return true;
}

} // namespace vision_detail

struct VisionSectionConfig {
    VisionArch arch = VisionArch::UNKNOWN;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_attention_heads = 0;
    int32_t patch_size = 0;
    int32_t image_size = 0;
    int32_t in_channels = 3;
    int32_t spatial_merge_size = 1;
    int32_t temporal_patch_size = 1;
    int32_t text_hidden_size = 0;
    float   layer_norm_eps = 1e-6f;
    float   rope_theta = 10000.0f;
    bool    use_rms_norm = false;
    bool    use_swiglu = false;
    bool    use_2d_rope = false;
    bool    use_abs_pos_embed = false;
    float   mean[3] = {0.5f, 0.5f, 0.5f};
    float   std[3]  = {0.5f, 0.5f, 0.5f};
    std::string image_placeholder_token;
    int32_t image_token_id = -1;
    std::string arch_raw;
    QuantFormat weight_dtype = QuantFormat::BF16;

    int32_t head_dim() const noexcept {
        return (num_attention_heads > 0) ? (hidden_size / num_attention_heads) : 0;
    }

    int32_t patch_dim() const noexcept {
        if (in_channels <= 0 || patch_size <= 0) return 0;
        const int64_t v = static_cast<int64_t>(in_channels) *
                          static_cast<int64_t>(patch_size) *
                          static_cast<int64_t>(patch_size);
        if (v > (std::numeric_limits<int32_t>::max)()) return 0;
        return static_cast<int32_t>(v);
    }

    int32_t merged_hidden_size() const noexcept {
        if (hidden_size <= 0 || spatial_merge_size <= 0) return 0;
        const int64_t v = static_cast<int64_t>(hidden_size) *
                          static_cast<int64_t>(spatial_merge_size) *
                          static_cast<int64_t>(spatial_merge_size);
        if (v > (std::numeric_limits<int32_t>::max)()) return 0;
        return static_cast<int32_t>(v);
    }

    bool validate(std::string& err_out) const {
        if (arch == VisionArch::UNKNOWN) {
            err_out = "vision_config.arch is UNKNOWN";
            return false;
        }
        if (hidden_size <= 0 || hidden_size > 32768) {
            err_out = "vision_config.hidden_size out of range: " + std::to_string(hidden_size);
            return false;
        }
        if (intermediate_size <= 0 || intermediate_size > 131072) {
            err_out = "vision_config.intermediate_size out of range: " + std::to_string(intermediate_size);
            return false;
        }
        if (num_hidden_layers <= 0 || num_hidden_layers > 128) {
            err_out = "vision_config.num_hidden_layers out of range: " + std::to_string(num_hidden_layers);
            return false;
        }
        if (num_attention_heads <= 0 || (hidden_size % num_attention_heads) != 0) {
            err_out = "vision_config.num_attention_heads must be >0 and divide hidden_size";
            return false;
        }
        if (patch_size <= 0 || patch_size > 128) {
            err_out = "vision_config.patch_size out of range: " + std::to_string(patch_size);
            return false;
        }
        if (in_channels <= 0 || in_channels > 4) {
            err_out = "vision_config.in_channels out of range: " + std::to_string(in_channels);
            return false;
        }
        if (spatial_merge_size < 1 || spatial_merge_size > 8) {
            err_out = "vision_config.spatial_merge_size out of range: " + std::to_string(spatial_merge_size);
            return false;
        }
        if (temporal_patch_size < 1 || temporal_patch_size > 8) {
            err_out = "vision_config.temporal_patch_size out of range: " + std::to_string(temporal_patch_size);
            return false;
        }
        if (text_hidden_size <= 0 || text_hidden_size > 65536) {
            err_out = "vision_config.text_hidden_size out of range: " + std::to_string(text_hidden_size);
            return false;
        }
        if (image_size < 0 || image_size > 8192) {
            err_out = "vision_config.image_size out of range (max 8192): " + std::to_string(image_size);
            return false;
        }
        if (arch == VisionArch::MUSE_VISION && image_size > 0 && (image_size % patch_size) != 0) {
            err_out = "muse_vision image_size must be a multiple of patch_size";
            return false;
        }
        if (!std::isfinite(layer_norm_eps) || layer_norm_eps <= 0.0f) {
            err_out = "vision_config.layer_norm_eps must be finite and > 0";
            return false;
        }
        if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
            err_out = "vision_config.rope_theta must be finite and > 0";
            return false;
        }
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(mean[c])) {
                err_out = "vision_config.mean contains non-finite value";
                return false;
            }
            if (!std::isfinite(std[c]) || std[c] <= 0.0f) {
                err_out = "vision_config.std must be finite and > 0";
                return false;
            }
        }
        if (!vision_detail::is_weight_float_format(weight_dtype)) {
            err_out = "vision_config.weight_dtype must be BF16 or FP16";
            return false;
        }
        if (patch_dim() <= 0 || merged_hidden_size() <= 0) {
            err_out = "vision_config derived dimensions overflowed or <= 0";
            return false;
        }
        return true;
    }

    static bool parse_from_json(const JsonVal& obj, VisionSectionConfig& out, std::string& err_out) {
        if (obj.kind != JsonVal::JObj) {
            err_out = "vision_config must be a JSON object";
            return false;
        }
        VisionSectionConfig cfg{};
        bool found = false;

        std::string arch_str;
        if (!vision_detail::json_get_str(obj, "arch", arch_str, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_str(obj, "model_type", arch_str, found, err_out)) return false;
        }
        if (!found || !parse_vision_arch(arch_str, cfg.arch)) {
            err_out = "vision_config.arch missing or unsupported: '" + arch_str + "'";
            return false;
        }

        // Apply family defaults before overriding from JSON fields
        switch (cfg.arch) {
            case VisionArch::MUSE_VISION:
                cfg.use_rms_norm = false;
                cfg.use_swiglu = false;
                cfg.use_2d_rope = false;
                cfg.use_abs_pos_embed = true;
                cfg.spatial_merge_size = 1;
                cfg.image_placeholder_token = "<|image|>";
                break;
            case VisionArch::PIXTRAL:
                cfg.use_rms_norm = true;
                cfg.use_swiglu = true;
                cfg.use_2d_rope = true;
                cfg.use_abs_pos_embed = false;
                cfg.spatial_merge_size = 1;
                cfg.mean[0] = 0.48145466f; cfg.mean[1] = 0.4578275f; cfg.mean[2] = 0.40821073f;
                cfg.std[0]  = 0.26862954f; cfg.std[1]  = 0.26130258f; cfg.std[2]  = 0.27577711f;
                cfg.image_placeholder_token = "[IMG]";
                break;
            case VisionArch::QWEN_VL:
                cfg.use_rms_norm = false;
                cfg.use_swiglu = false;
                cfg.use_2d_rope = true;
                cfg.use_abs_pos_embed = true;
                cfg.spatial_merge_size = 2;
                cfg.temporal_patch_size = 2;
                cfg.image_placeholder_token = "<|image_pad|>";
                break;
            default:
                break;
        }

        if (!vision_detail::json_get_str(obj, "arch_raw", cfg.arch_raw, found, err_out)) return false;
        if (!found) cfg.arch_raw = arch_str;

        if (!vision_detail::json_get_i32(obj, "hidden_size", cfg.hidden_size, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "intermediate_size", cfg.intermediate_size, found, err_out)) return false;

        if (!vision_detail::json_get_i32(obj, "num_hidden_layers", cfg.num_hidden_layers, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_i32(obj, "depth", cfg.num_hidden_layers, found, err_out)) return false;
        }

        if (!vision_detail::json_get_i32(obj, "num_attention_heads", cfg.num_attention_heads, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_i32(obj, "num_heads", cfg.num_attention_heads, found, err_out)) return false;
        }

        if (!vision_detail::json_get_i32(obj, "patch_size", cfg.patch_size, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "image_size", cfg.image_size, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "in_channels", cfg.in_channels, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "spatial_merge_size", cfg.spatial_merge_size, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "temporal_patch_size", cfg.temporal_patch_size, found, err_out)) return false;

        if (!vision_detail::json_get_i32(obj, "text_hidden_size", cfg.text_hidden_size, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_i32(obj, "out_hidden_size", cfg.text_hidden_size, found, err_out)) return false;
        }

        if (!vision_detail::json_get_f32(obj, "layer_norm_eps", cfg.layer_norm_eps, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_f32(obj, "rms_norm_eps", cfg.layer_norm_eps, found, err_out)) return false;
        }
        if (!vision_detail::json_get_f32(obj, "rope_theta", cfg.rope_theta, found, err_out)) return false;

        if (!vision_detail::json_get_bool(obj, "use_rms_norm", cfg.use_rms_norm, found, err_out)) return false;
        if (!vision_detail::json_get_bool(obj, "use_swiglu", cfg.use_swiglu, found, err_out)) return false;
        if (!vision_detail::json_get_bool(obj, "use_2d_rope", cfg.use_2d_rope, found, err_out)) return false;
        if (!vision_detail::json_get_bool(obj, "use_abs_pos_embed", cfg.use_abs_pos_embed, found, err_out)) return false;

        if (!vision_detail::json_get_f32_3(obj, "mean", cfg.mean, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_f32_3(obj, "image_mean", cfg.mean, found, err_out)) return false;
        }
        if (!vision_detail::json_get_f32_3(obj, "std", cfg.std, found, err_out)) return false;
        if (!found) {
            if (!vision_detail::json_get_f32_3(obj, "image_std", cfg.std, found, err_out)) return false;
        }

        if (!vision_detail::json_get_str(obj, "image_placeholder_token", cfg.image_placeholder_token, found, err_out)) return false;
        if (!vision_detail::json_get_i32(obj, "image_token_id", cfg.image_token_id, found, err_out)) return false;

        std::string dtype_str;
        if (!vision_detail::json_get_str(obj, "weight_dtype", dtype_str, found, err_out)) return false;
        if (found) {
            std::string dl;
            for (char c : dtype_str) dl.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
            if (dl == "bf16" || dl == "bfloat16") {
                cfg.weight_dtype = QuantFormat::BF16;
            } else if (dl == "fp16" || dl == "float16") {
                cfg.weight_dtype = QuantFormat::FP16;
            } else {
                err_out = "vision_config.weight_dtype unsupported: '" + dtype_str + "'";
                return false;
            }
        }

        if (!cfg.validate(err_out)) return false;
        out = std::move(cfg);
        return true;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::setprecision(9);
        os << "{"
           << "\"arch\":\"" << vision_arch_name(arch) << "\","
           << "\"arch_raw\":\"" << json_escape(arch_raw) << "\","
           << "\"hidden_size\":" << hidden_size << ","
           << "\"intermediate_size\":" << intermediate_size << ","
           << "\"num_hidden_layers\":" << num_hidden_layers << ","
           << "\"num_attention_heads\":" << num_attention_heads << ","
           << "\"patch_size\":" << patch_size << ","
           << "\"image_size\":" << image_size << ","
           << "\"in_channels\":" << in_channels << ","
           << "\"spatial_merge_size\":" << spatial_merge_size << ","
           << "\"temporal_patch_size\":" << temporal_patch_size << ","
           << "\"text_hidden_size\":" << text_hidden_size << ","
           << "\"layer_norm_eps\":" << layer_norm_eps << ","
           << "\"rope_theta\":" << rope_theta << ","
           << "\"use_rms_norm\":" << (use_rms_norm ? "true" : "false") << ","
           << "\"use_swiglu\":" << (use_swiglu ? "true" : "false") << ","
           << "\"use_2d_rope\":" << (use_2d_rope ? "true" : "false") << ","
           << "\"use_abs_pos_embed\":" << (use_abs_pos_embed ? "true" : "false") << ","
           << "\"mean\":[" << mean[0] << "," << mean[1] << "," << mean[2] << "],"
           << "\"std\":[" << std[0] << "," << std[1] << "," << std[2] << "],"
           << "\"image_placeholder_token\":\"" << json_escape(image_placeholder_token) << "\","
           << "\"image_token_id\":" << image_token_id << ","
           << "\"weight_dtype\":\"" << (weight_dtype == QuantFormat::FP16 ? "fp16" : "bf16") << "\""
           << "}";
        return os.str();
    }
};

class VisionSectionReader {
public:
    explicit VisionSectionReader(const std::string& path)
        : reader_(path) {
        parse_metadata();
    }

    VisionSectionReader(const VisionSectionReader&) = delete;
    VisionSectionReader& operator=(const VisionSectionReader&) = delete;
    VisionSectionReader(VisionSectionReader&&) noexcept = default;

    bool has_vision() const noexcept { return has_vision_; }
    bool is_standalone_section() const noexcept { return is_standalone_section_; }
    const VisionSectionConfig& config() const noexcept { return cfg_; }
    const OptcReader& reader() const noexcept { return reader_; }
    const std::string& parse_error() const noexcept { return parse_error_; }

    bool has_tensor(const std::string& name) const {
        return reader_.has(name);
    }

    const OptcTensorEntry& tensor_entry(const std::string& name) const {
        return reader_.entry(name);
    }

    std::vector<uint8_t> read_tensor(const std::string& name, bool verify_checksum = true) const {
        return reader_.read_tensor(name, verify_checksum);
    }

    void read_tensor_into(const std::string& name, void* dst, bool verify_checksum = true) const {
        reader_.read_tensor_into(name, dst, verify_checksum);
    }

    std::vector<std::string> vision_tensor_names() const {
        std::vector<std::string> out;
        for (const auto& e : reader_.entries()) {
            const std::string name = vision_detail::bounded_tensor_name(e.name);
            if (vision_detail::starts_with(name, "vision.")) {
                out.push_back(name);
            }
        }
        return out;
    }

    uint64_t total_vision_bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& e : reader_.entries()) {
            if (std::strncmp(e.name, "vision.", 7) == 0) {
                total += e.nbytes;
            }
        }
        return total;
    }

    bool validate_against_text_hidden(int32_t model_hidden, std::string& err_out) const {
        if (!has_vision_) {
            err_out = "container has no vision section or embedded vision tensors";
            return false;
        }
        if (!parse_error_.empty()) {
            err_out = parse_error_;
            return false;
        }
        if (model_hidden <= 0) {
            err_out = "invalid active text model_hidden: " + std::to_string(model_hidden);
            return false;
        }
        if (cfg_.text_hidden_size <= 0) {
            err_out = "vision_config.text_hidden_size is unset or invalid: " + std::to_string(cfg_.text_hidden_size);
            return false;
        }
        if (cfg_.text_hidden_size != model_hidden) {
            err_out = "vision text_hidden_size mismatch: vision section produces " +
                      std::to_string(cfg_.text_hidden_size) + " but active text model expects " +
                      std::to_string(model_hidden);
            return false;
        }
        const std::string out_proj = (cfg_.arch == VisionArch::QWEN_VL)
            ? "vision.merger.fc2.weight"
            : "vision.projector.fc2.weight";
        if (!reader_.has(out_proj)) {
            err_out = "missing final vision output projection tensor: " + out_proj;
            return false;
        }
        const auto& e = reader_.entry(out_proj);
        if (e.ndim != 2 || static_cast<int32_t>(e.shape[0]) != model_hidden) {
            err_out = "final vision projection " + out_proj + " output dim (" +
                      std::to_string(e.shape[0]) + ") does not match active text model hidden_size (" +
                      std::to_string(model_hidden) + ")";
            return false;
        }
        return true;
    }

    bool validate_tensors(std::string& err_out) const {
        if (!has_vision_) {
            err_out = "container does not contain a vision section";
            return false;
        }
        if (!parse_error_.empty()) {
            err_out = parse_error_;
            return false;
        }
        if (!cfg_.validate(err_out)) {
            return false;
        }

        const uint64_t total_file_bytes = reader_.header().total_file_bytes;
        const uint64_t data_section_off = reader_.header().data_offset;

        auto check_tensor = [&](const std::string& name,
                                uint8_t expect_ndim,
                                const std::vector<uint32_t>& expect_shape,
                                bool is_2d_weight,
                                bool required) -> bool {
            if (!reader_.has(name)) {
                if (!required) return true;
                err_out = "missing required vision tensor: " + name;
                return false;
            }
            const auto& e = reader_.entry(name);
            const auto fmt = static_cast<QuantFormat>(e.format);
            if (is_2d_weight) {
                if (!vision_detail::is_weight_float_format(fmt)) {
                    err_out = "vision weight tensor '" + name + "' must be BF16 or FP16 (got format=" +
                              std::to_string(e.format) + ")";
                    return false;
                }
            } else {
                if (!vision_detail::is_any_float_format(fmt)) {
                    err_out = "vision norm/bias tensor '" + name + "' must be FP32/BF16/FP16 (got format=" +
                              std::to_string(e.format) + ")";
                    return false;
                }
            }
            if (e.ndim != expect_ndim) {
                err_out = "vision tensor '" + name + "' expected ndim=" + std::to_string(expect_ndim) +
                          ", got ndim=" + std::to_string(e.ndim);
                return false;
            }
            uint64_t elems = 1;
            for (uint8_t d = 0; d < expect_ndim; ++d) {
                if (e.shape[d] == 0) {
                    err_out = "vision tensor '" + name + "' has zero dim at axis " + std::to_string(d);
                    return false;
                }
                if (expect_shape[d] != 0 && e.shape[d] != expect_shape[d]) {
                    err_out = "vision tensor '" + name + "' shape mismatch at axis " + std::to_string(d) +
                              ": expected " + std::to_string(expect_shape[d]) +
                              ", got " + std::to_string(e.shape[d]);
                    return false;
                }
                if (elems > (std::numeric_limits<uint64_t>::max)() / e.shape[d]) {
                    err_out = "vision tensor '" + name + "' element count overflow";
                    return false;
                }
                elems *= e.shape[d];
            }
            const uint64_t eb = vision_detail::vision_elem_bytes(fmt);
            if (eb == 0 || elems > (std::numeric_limits<uint64_t>::max)() / eb) {
                err_out = "vision tensor '" + name + "' byte size overflow";
                return false;
            }
            const uint64_t expect_bytes = elems * eb;
            if (e.nbytes != expect_bytes) {
                err_out = "vision tensor '" + name + "' nbytes mismatch: expected " +
                          std::to_string(expect_bytes) + ", got " + std::to_string(e.nbytes);
                return false;
            }
            if (e.data_offset < data_section_off || e.data_offset > total_file_bytes ||
                e.nbytes > total_file_bytes - e.data_offset) {
                err_out = "vision tensor '" + name + "' data range out of container data section bounds";
                return false;
            }
            return true;
        };

        const uint32_t H_v    = static_cast<uint32_t>(cfg_.hidden_size);
        const uint32_t I_v    = static_cast<uint32_t>(cfg_.intermediate_size);
        const uint32_t P_dim  = static_cast<uint32_t>(cfg_.patch_dim());
        const uint32_t M_in   = static_cast<uint32_t>(cfg_.merged_hidden_size());
        const uint32_t H_text = static_cast<uint32_t>(cfg_.text_hidden_size);

        // 1) Patch embedding
        if (!check_tensor("vision.patch_embed.weight", 2, {H_v, P_dim}, true, true)) return false;
        if (!check_tensor("vision.patch_embed.bias",   1, {H_v},        false, false)) return false;

        // 2) Absolute position embedding
        if (!check_tensor("vision.pos_embed.weight", 2, {0u, H_v}, true, cfg_.use_abs_pos_embed)) return false;
        if (reader_.has("vision.pos_embed.weight")) {
            const uint32_t n_pos = reader_.entry("vision.pos_embed.weight").shape[0];
            if (cfg_.arch == VisionArch::MUSE_VISION && cfg_.image_size > 0) {
                const uint32_t grid = static_cast<uint32_t>(cfg_.image_size / cfg_.patch_size);
                const uint32_t n_patches = grid * grid;
                if (n_pos != n_patches) {
                    err_out = "muse_vision pos_embed rows (" + std::to_string(n_pos) +
                              ") must equal exact grid^2 (" + std::to_string(n_patches) +
                              ", CLS row not supported)";
                    return false;
                }
            } else {
                const uint32_t g = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(n_pos))));
                if (g == 0 || g * g != n_pos) {
                    err_out = "vision.pos_embed.weight rows (" + std::to_string(n_pos) +
                              ") must form a perfect square grid";
                    return false;
                }
            }
        }

        // 3) Optional pre-norm (Pixtral ln_pre)
        if (!check_tensor("vision.pre_norm.weight", 1, {H_v}, false, false)) return false;
        if (!check_tensor("vision.pre_norm.bias",   1, {H_v}, false, false)) return false;

        // 4) Transformer blocks
        const bool need_norm_bias = !cfg_.use_rms_norm;
        for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const std::string pfx = "vision.blocks." + std::to_string(i) + ".";
            if (!check_tensor(pfx + "norm1.weight",     1, {H_v},         false, true)) return false;
            if (!check_tensor(pfx + "norm1.bias",       1, {H_v},         false, need_norm_bias)) return false;
            if (!check_tensor(pfx + "attn.qkv.weight",  2, {3u * H_v, H_v}, true, true)) return false;
            if (!check_tensor(pfx + "attn.qkv.bias",    1, {3u * H_v},    false, false)) return false;
            if (!check_tensor(pfx + "attn.proj.weight", 2, {H_v, H_v},    true,  true)) return false;
            if (!check_tensor(pfx + "attn.proj.bias",   1, {H_v},         false, false)) return false;
            if (!check_tensor(pfx + "norm2.weight",     1, {H_v},         false, true)) return false;
            if (!check_tensor(pfx + "norm2.bias",       1, {H_v},         false, need_norm_bias)) return false;

            if (cfg_.use_swiglu) {
                if (!check_tensor(pfx + "mlp.gate_up.weight", 2, {2u * I_v, H_v}, true,  true)) return false;
                if (!check_tensor(pfx + "mlp.gate_up.bias",   1, {2u * I_v},      false, false)) return false;
                if (!check_tensor(pfx + "mlp.down.weight",    2, {H_v, I_v},      true,  true)) return false;
                if (!check_tensor(pfx + "mlp.down.bias",      1, {H_v},           false, false)) return false;
            } else {
                if (!check_tensor(pfx + "mlp.fc1.weight", 2, {I_v, H_v}, true,  true)) return false;
                if (!check_tensor(pfx + "mlp.fc1.bias",   1, {I_v},      false, false)) return false;
                if (!check_tensor(pfx + "mlp.fc2.weight", 2, {H_v, I_v}, true,  true)) return false;
                if (!check_tensor(pfx + "mlp.fc2.bias",   1, {H_v},      false, false)) return false;
            }
        }

        // 5) Optional post-ViT norm
        if (!check_tensor("vision.post_norm.weight", 1, {H_v}, false, false)) return false;
        if (!check_tensor("vision.post_norm.bias",   1, {H_v}, false, false)) return false;

        // 6) Multimodal Merger (Qwen-VL) or Projector (Muse Vision / Pixtral)
        if (cfg_.arch == VisionArch::QWEN_VL) {
            if (!check_tensor("vision.merger.norm.weight", 1, {0u}, false, true)) return false;
            const uint32_t mn_dim = reader_.entry("vision.merger.norm.weight").shape[0];
            if (mn_dim != H_v && mn_dim != M_in) {
                err_out = "vision.merger.norm.weight dim (" + std::to_string(mn_dim) +
                          ") must equal hidden_size (" + std::to_string(H_v) +
                          ") or merged_hidden_size (" + std::to_string(M_in) + ")";
                return false;
            }
            if (!check_tensor("vision.merger.norm.bias", 1, {mn_dim}, false, false)) return false;
            if (!check_tensor("vision.merger.fc1.weight", 2, {0u, M_in}, true, true)) return false;
            const uint32_t p_mid = reader_.entry("vision.merger.fc1.weight").shape[0];
            if (!check_tensor("vision.merger.fc1.bias",   1, {p_mid},          false, false)) return false;
            if (!check_tensor("vision.merger.fc2.weight", 2, {H_text, p_mid},  true,  true)) return false;
            if (!check_tensor("vision.merger.fc2.bias",   1, {H_text},         false, false)) return false;
        } else {
            if (reader_.has("vision.projector.norm.weight")) {
                if (!check_tensor("vision.projector.norm.weight", 1, {0u}, false, true)) return false;
                const uint32_t pn_dim = reader_.entry("vision.projector.norm.weight").shape[0];
                if (pn_dim != H_v && pn_dim != M_in) {
                    err_out = "vision.projector.norm.weight dim (" + std::to_string(pn_dim) +
                              ") must equal hidden_size (" + std::to_string(H_v) +
                              ") or merged_hidden_size (" + std::to_string(M_in) + ")";
                    return false;
                }
                if (!check_tensor("vision.projector.norm.bias", 1, {pn_dim}, false, false)) return false;
            }
            uint32_t fc1_in = M_in;
            if (reader_.has("vision.projector.patch_merge.weight")) {
                if (!check_tensor("vision.projector.patch_merge.weight", 2, {H_v, M_in}, true, true)) return false;
                fc1_in = H_v;
            }
            if (!check_tensor("vision.projector.fc1.weight", 2, {0u, fc1_in}, true, true)) return false;
            const uint32_t p_mid = reader_.entry("vision.projector.fc1.weight").shape[0];
            if (!check_tensor("vision.projector.fc1.bias",   1, {p_mid},         false, false)) return false;
            if (!check_tensor("vision.projector.fc2.weight", 2, {H_text, p_mid}, true,  true)) return false;
            if (!check_tensor("vision.projector.fc2.bias",   1, {H_text},        false, false)) return false;
        }

        return true;
    }

    bool verify_checksums(std::string& err_out) const {
        if (!has_vision_) {
            err_out = "container does not contain a vision section";
            return false;
        }
        constexpr size_t kChunk = 4ULL << 20; // 4 MiB streaming buffer
        std::vector<uint8_t> buf;
        const uint64_t total_file_bytes = reader_.header().total_file_bytes;
        const uint64_t data_section_off = reader_.header().data_offset;

        for (const auto& e : reader_.entries()) {
            const std::string name = vision_detail::bounded_tensor_name(e.name);
            if (!vision_detail::starts_with(name, "vision.")) continue;
            if (e.data_offset < data_section_off || e.data_offset > total_file_bytes ||
                e.nbytes > total_file_bytes - e.data_offset) {
                err_out = "vision tensor '" + name + "' exceeds container data section bounds during checksum check";
                return false;
            }
            if (e.fnv1a_64 == 0 && e.nbytes > 0) {
                err_out = "vision tensor '" + name + "' is missing FNV-1a-64 checksum (fnv1a_64 == 0)";
                return false;
            }
            if (e.nbytes == 0) continue;
            const size_t want_buf = static_cast<size_t>(std::min<uint64_t>(e.nbytes, kChunk));
            if (buf.size() < want_buf) buf.resize(want_buf);

            uint64_t h = 14695981039346656037ULL;
            uint64_t done = 0;
            while (done < e.nbytes) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(e.nbytes - done, kChunk));
                try {
                    reader_.read_at(e.data_offset + done, buf.data(), take, "verify:" + name);
                } catch (const std::exception& ex) {
                    err_out = std::string("I/O error verifying '") + name + "': " + ex.what();
                    return false;
                }
                h = fnv1a_64_update(h, buf.data(), take);
                done += take;
            }
            if (h != e.fnv1a_64) {
                err_out = "FNV-1a-64 checksum mismatch for vision tensor '" + name + "'";
                return false;
            }
        }
        return true;
    }

private:
    void parse_metadata() {
        bool has_vis_tensors = false;
        for (const auto& e : reader_.entries()) {
            if (std::strncmp(e.name, "vision.", 7) == 0) {
                has_vis_tensors = true;
                break;
            }
        }

        const std::string& meta_str = reader_.metadata_json();
        JsonVal root;
        if (!meta_str.empty()) {
            if (!parse_json_root_public(meta_str, root) || root.kind != JsonVal::JObj) {
                if (has_vis_tensors) {
                    has_vision_ = true;
                    parse_error_ = "malformed metadata JSON in container with vision.* tensors";
                }
                return;
            }
        }

        const JsonVal* sec = (root.kind == JsonVal::JObj) ? root.get("section") : nullptr;
        if (sec && sec->kind == JsonVal::JStr && sec->str == "vision") {
            is_standalone_section_ = true;
        }

        const JsonVal* vc = (root.kind == JsonVal::JObj) ? root.get("vision_config") : nullptr;
        if (is_standalone_section_) {
            has_vision_ = true;
            if (!vc) {
                throw std::runtime_error("standalone vision .jane missing 'vision_config' metadata object");
            }
            std::string err;
            if (!VisionSectionConfig::parse_from_json(*vc, cfg_, err)) {
                throw std::runtime_error("invalid standalone vision .jane metadata: " + err);
            }
            return;
        }

        if (vc && vc->kind == JsonVal::JObj) {
            has_vision_ = true;
            std::string err;
            if (!VisionSectionConfig::parse_from_json(*vc, cfg_, err)) {
                parse_error_ = "invalid embedded vision_config metadata: " + err;
            }
            return;
        }

        if (has_vis_tensors) {
            has_vision_ = true;
            parse_error_ = "embedded vision.* tensors detected but metadata lacks 'vision_config'";
        }
    }

    OptcReader reader_;
    bool has_vision_ = false;
    bool is_standalone_section_ = false;
    VisionSectionConfig cfg_{};
    std::string parse_error_;
};

} // namespace optc
