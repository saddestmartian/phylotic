// Track D4 — Blackwell sm_120a CUDA Vision Encoder Implementation (`vision_encoder.cu`)
// Implements `CudaVisionEncoder : public IVisionEncoder` and `create_cuda_vision_encoder(...)`
// supporting all 3 multimodal ViT architectures (`muse_vision`, `pixtral`, `qwen_vl`)
// loaded from canonical `JANEv001` vision section binaries.

#include "optc/vision_encoder.hpp"
#include "optc/container.hpp"
#include "optc/json_mini.hpp"
#include "vision_vit_ops.cuh"

#if __has_include("optc/vision_section.hpp")
#include "optc/vision_section.hpp"
#define OPTC_HAS_VISION_SECTION_HPP 1
#else
#define OPTC_HAS_VISION_SECTION_HPP 0
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace optc {

namespace {

// ============================================================================
// Self-contained fallback for `VisionSectionConfig` + `VisionSectionReader`
// used ONLY when compiling standalone before `include/optc/vision_section.hpp`
// is merged. Matches the exact #101/#112 contract 1:1.
// ============================================================================
#if !OPTC_HAS_VISION_SECTION_HPP
struct VisionSectionConfig {
    VisionArch  arch                = VisionArch::UNKNOWN;
    int32_t     hidden_size         = 0;
    int32_t     intermediate_size   = 0;
    int32_t     num_hidden_layers   = 0;
    int32_t     num_attention_heads = 0;
    int32_t     patch_size          = 14;
    int32_t     image_size          = 384;
    int32_t     in_channels         = 3;
    int32_t     spatial_merge_size  = 1;
    int32_t     temporal_patch_size = 1;
    int32_t     text_hidden_size    = 0;
    float       layer_norm_eps      = 1e-6f;
    float       rope_theta          = 10000.0f;
    bool        use_rms_norm        = false;
    bool        use_swiglu          = false;
    bool        use_2d_rope         = false;
    bool        use_abs_pos_embed   = false;
    float       mean[3]             = {0.5f, 0.5f, 0.5f};
    float       std[3]              = {0.5f, 0.5f, 0.5f};
    std::string image_placeholder_token;
    int32_t     image_token_id      = -1;
    std::string arch_raw;
    QuantFormat weight_dtype        = QuantFormat::BF16;
};

class VisionSectionReader {
public:
    explicit VisionSectionReader(const std::string& path) : reader_(path) {
        parse_metadata();
    }

    bool has_vision() const noexcept { return has_vision_; }
    const VisionSectionConfig& config() const noexcept { return cfg_; }

    bool validate_against_text_hidden(int32_t model_hidden, std::string& err_out) const {
        err_out.clear();
        if (model_hidden <= 0) {
            err_out = "invalid active text model_hidden: " + std::to_string(model_hidden);
            return false;
        }
        if (cfg_.text_hidden_size <= 0) {
            err_out = "Vision section missing text_hidden_size";
            return false;
        }
        if (cfg_.text_hidden_size != model_hidden) {
            err_out = "Vision section text_hidden_size (" + std::to_string(cfg_.text_hidden_size) +
                      ") does not match active text model hidden_size (" + std::to_string(model_hidden) + ")";
            return false;
        }
        return true;
    }

    bool validate_tensors(std::string& err_out) const {
        err_out.clear();
        if (!has_vision_) {
            err_out = "Container does not contain a vision section";
            return false;
        }
        if (cfg_.arch == VisionArch::UNKNOWN || cfg_.hidden_size <= 0 ||
            cfg_.num_hidden_layers <= 0 || cfg_.num_attention_heads <= 0 ||
            (cfg_.hidden_size % cfg_.num_attention_heads) != 0) {
            err_out = "Invalid VisionSectionConfig dimensions/arch";
            return false;
        }
        if (!has_tensor("vision.patch_embed.weight")) {
            err_out = "Missing required tensor: vision.patch_embed.weight";
            return false;
        }
        if (cfg_.use_abs_pos_embed && !has_tensor("vision.pos_embed.weight")) {
            err_out = "Missing required tensor: vision.pos_embed.weight";
            return false;
        }
        for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const std::string p = "vision.blocks." + std::to_string(i) + ".";
            if (!has_tensor(p + "norm1.weight") || !has_tensor(p + "attn.qkv.weight") ||
                !has_tensor(p + "attn.proj.weight") || !has_tensor(p + "norm2.weight")) {
                err_out = "Missing required attention/norm tensor in " + p;
                return false;
            }
            if (cfg_.use_swiglu) {
                if (!has_tensor(p + "mlp.gate_up.weight") || !has_tensor(p + "mlp.down.weight")) {
                    err_out = "Missing required SwiGLU MLP tensor in " + p;
                    return false;
                }
            } else {
                if (!has_tensor(p + "mlp.fc1.weight") || !has_tensor(p + "mlp.fc2.weight")) {
                    err_out = "Missing required MLP tensor in " + p;
                    return false;
                }
            }
        }
        return true;
    }

    bool has_tensor(const std::string& name) const {
        return reader_.has(name);
    }

    const OptcTensorEntry& tensor_entry(const std::string& name) const {
        return reader_.entry(name);
    }

    std::vector<uint8_t> read_tensor(const std::string& name, bool verify = true) const {
        return reader_.read_tensor(name, verify);
    }

    bool verify_checksums(std::string& err_out) const {
        err_out.clear();
        if (!has_vision_) {
            err_out = "Container does not contain a vision section";
            return false;
        }
        for (const auto& e : reader_.entries()) {
            const size_t nlen = ::strnlen(e.name, sizeof(e.name));
            std::string name(e.name, nlen);
            if (name.rfind("vision.", 0) != 0) continue;
            if (e.fnv1a_64 == 0 && e.nbytes > 0) {
                err_out = "Vision tensor '" + name + "' is missing FNV-1a-64 checksum (fnv1a_64 == 0)";
                return false;
            }
            if (e.nbytes == 0) continue;
            try {
                auto buf = reader_.read_tensor(name, true);
                if (fnv1a_64(buf.data(), buf.size()) != e.fnv1a_64) {
                    err_out = "FNV-1a-64 checksum mismatch for vision tensor '" + name + "'";
                    return false;
                }
            } catch (const std::exception& ex) {
                err_out = ex.what();
                return false;
            }
        }
        return true;
    }

private:
    static int32_t get_i32(const JsonVal* obj, const char* k, int32_t def_v) {
        if (!obj) return def_v;
        const JsonVal* v = obj->get(k);
        return (v && v->kind == JsonVal::JNum) ? static_cast<int32_t>(v->num) : def_v;
    }
    static float get_f32(const JsonVal* obj, const char* k, float def_v) {
        if (!obj) return def_v;
        const JsonVal* v = obj->get(k);
        return (v && v->kind == JsonVal::JNum) ? static_cast<float>(v->num) : def_v;
    }
    static bool get_bool(const JsonVal* obj, const char* k, bool def_v) {
        if (!obj) return def_v;
        const JsonVal* v = obj->get(k);
        return (v && v->kind == JsonVal::JBool) ? v->b : def_v;
    }
    static std::string get_str(const JsonVal* obj, const char* k, const std::string& def_v = "") {
        if (!obj) return def_v;
        const JsonVal* v = obj->get(k);
        return (v && v->kind == JsonVal::JStr) ? v->str : def_v;
    }

    void parse_metadata() {
        JsonVal root;
        if (!parse_json_root_public(reader_.metadata_json(), root) || root.kind != JsonVal::JObj) {
            return;
        }
        const std::string sec = get_str(&root, "section");
        standalone_ = (sec == "vision");
        const JsonVal* vc = root.get("vision_config");
        if (!vc || vc->kind != JsonVal::JObj) {
            return;
        }
        has_vision_ = true;
        cfg_.arch_raw = get_str(vc, "arch");
        if (cfg_.arch_raw.empty()) cfg_.arch_raw = get_str(vc, "arch_raw");
        parse_vision_arch(cfg_.arch_raw, cfg_.arch);

        cfg_.hidden_size         = get_i32(vc, "hidden_size", 0);
        cfg_.intermediate_size   = get_i32(vc, "intermediate_size", 0);
        cfg_.num_hidden_layers   = get_i32(vc, "num_hidden_layers", 0);
        cfg_.num_attention_heads = get_i32(vc, "num_attention_heads", 0);
        cfg_.patch_size          = get_i32(vc, "patch_size", 14);
        cfg_.image_size          = get_i32(vc, "image_size", 384);
        cfg_.in_channels         = get_i32(vc, "in_channels", 3);
        cfg_.spatial_merge_size  = get_i32(vc, "spatial_merge_size", 1);
        cfg_.temporal_patch_size = get_i32(vc, "temporal_patch_size", 1);
        cfg_.text_hidden_size    = get_i32(vc, "text_hidden_size", 0);
        cfg_.layer_norm_eps      = get_f32(vc, "layer_norm_eps", 1e-6f);
        cfg_.rope_theta          = get_f32(vc, "rope_theta", 10000.0f);
        cfg_.use_rms_norm        = get_bool(vc, "use_rms_norm", cfg_.arch == VisionArch::PIXTRAL);
        cfg_.use_swiglu          = get_bool(vc, "use_swiglu", cfg_.arch == VisionArch::PIXTRAL);
        cfg_.use_2d_rope         = get_bool(vc, "use_2d_rope", cfg_.arch != VisionArch::MUSE_VISION);
        cfg_.use_abs_pos_embed   = get_bool(vc, "use_abs_pos_embed", cfg_.arch == VisionArch::MUSE_VISION);
        cfg_.image_placeholder_token = get_str(vc, "image_placeholder_token");
        cfg_.image_token_id      = get_i32(vc, "image_token_id", -1);

        if (const JsonVal* m = vc->get("mean"); m && m->kind == JsonVal::JArr && m->arr.size() >= 3) {
            for (int i = 0; i < 3; ++i) {
                if (m->arr[i].kind == JsonVal::JNum) cfg_.mean[i] = static_cast<float>(m->arr[i].num);
            }
        }
        if (const JsonVal* s = vc->get("std"); s && s->kind == JsonVal::JArr && s->arr.size() >= 3) {
            for (int i = 0; i < 3; ++i) {
                if (s->arr[i].kind == JsonVal::JNum) cfg_.std[i] = static_cast<float>(s->arr[i].num);
            }
        }
        const std::string dt = get_str(vc, "weight_dtype");
        if (dt == "fp16" || dt == "FP16") cfg_.weight_dtype = QuantFormat::FP16;
        else cfg_.weight_dtype = QuantFormat::BF16;
    }

    OptcReader reader_;
    VisionSectionConfig cfg_{};
    bool has_vision_ = false;
    bool standalone_ = false;
};
#endif // !OPTC_HAS_VISION_SECTION_HPP

// ============================================================================
// Device Buffer RAII Helpers
// ============================================================================
struct DevBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&&) = delete;

    void reset() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    bool ensure(size_t need_bytes, std::string& err_out, cudaEvent_t sync_ev = nullptr) {
        if (need_bytes <= bytes && ptr != nullptr) return true;
        if (ptr != nullptr && sync_ev != nullptr) {
            const cudaError_t sync_st = cudaEventSynchronize(sync_ev);
            if (sync_st != cudaSuccess) {
                err_out = std::string("cudaEventSynchronize failed before buffer realloc: ") +
                          cudaGetErrorString(sync_st);
                return false;
            }
        }
        reset();
        if (need_bytes == 0) return true;
        const cudaError_t st = cudaMalloc(&ptr, need_bytes);
        if (st != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            err_out = std::string("cudaMalloc failed (") + std::to_string(need_bytes) +
                      " B): " + cudaGetErrorString(st);
            return false;
        }
        bytes = need_bytes;
        return true;
    }

    template <typename T>
    T* as() const noexcept { return static_cast<T*>(ptr); }
};

struct DevWeight2D {
    DevBuf   buf;
    int32_t  rows    = 0;
    int32_t  cols    = 0;
    bool     is_fp16 = false;
    bool     valid() const noexcept { return buf.ptr != nullptr; }
};

struct DevVecF32 {
    DevBuf  buf;
    int32_t len = 0;
    bool    valid() const noexcept { return buf.ptr != nullptr; }
    const float* ptr() const noexcept { return buf.as<const float>(); }
};

struct VitBlockWeights {
    DevVecF32   norm1_w, norm1_b;
    DevWeight2D qkv_w;
    DevVecF32   qkv_b;
    DevWeight2D proj_w;
    DevVecF32   proj_b;
    DevVecF32   norm2_w, norm2_b;
    // GELU MLP (!use_swiglu)
    DevWeight2D fc1_w;
    DevVecF32   fc1_b;
    DevWeight2D fc2_w;
    DevVecF32   fc2_b;
    // SwiGLU MLP (use_swiglu)
    DevWeight2D gate_up_w;
    DevVecF32   gate_up_b;
    DevWeight2D down_w;
    DevVecF32   down_b;
};

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            // Subnormal
            float f = static_cast<float>(man) * (1.0f / 16777216.0f);
            return (h & 0x8000u) ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline bool upload_weight_2d(
    const VisionSectionReader& vr,
    const std::string& name,
    DevWeight2D& dst,
    std::string& err_out)
{
    if (!vr.has_tensor(name)) {
        err_out = "Missing required 2D vision tensor: " + name;
        return false;
    }
    const auto& e = vr.tensor_entry(name);
    if (e.ndim != 2) {
        err_out = "Expected 2D tensor for " + name + " (got ndim=" + std::to_string(e.ndim) + ")";
        return false;
    }
    std::vector<uint8_t> raw = vr.read_tensor(name, true);
    const auto fmt = static_cast<QuantFormat>(e.format);
    dst.rows = static_cast<int32_t>(e.shape[0]);
    dst.cols = static_cast<int32_t>(e.shape[1]);
    const size_t nelem = static_cast<size_t>(dst.rows) * static_cast<size_t>(dst.cols);

    if (fmt == QuantFormat::BF16 || fmt == QuantFormat::FP16) {
        if (raw.size() != nelem * 2) {
            err_out = "Byte size mismatch for " + name;
            return false;
        }
        dst.is_fp16 = (fmt == QuantFormat::FP16);
        if (!dst.buf.ensure(raw.size(), err_out)) return false;
        const cudaError_t st = cudaMemcpy(dst.buf.ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        if (st != cudaSuccess) {
            err_out = "cudaMemcpy failed for " + name + ": " + cudaGetErrorString(st);
            return false;
        }
        return true;
    }
    if (fmt == QuantFormat::FP32) {
        if (raw.size() != nelem * 4) {
            err_out = "Byte size mismatch for FP32 tensor " + name;
            return false;
        }
        std::vector<uint16_t> bf16(nelem);
        const auto* fptr = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < nelem; ++i) bf16[i] = float_to_bf16_bits(fptr[i]);
        dst.is_fp16 = false;
        if (!dst.buf.ensure(bf16.size() * 2, err_out)) return false;
        const cudaError_t st = cudaMemcpy(dst.buf.ptr, bf16.data(), bf16.size() * 2, cudaMemcpyHostToDevice);
        if (st != cudaSuccess) {
            err_out = "cudaMemcpy failed for " + name + ": " + cudaGetErrorString(st);
            return false;
        }
        return true;
    }
    err_out = "Unsupported weight QuantFormat for " + name + " (expected BF16, FP16, or FP32)";
    return false;
}

inline bool upload_vec_f32(
    const VisionSectionReader& vr,
    const std::string& name,
    bool required,
    DevVecF32& dst,
    std::string& err_out)
{
    if (!vr.has_tensor(name)) {
        if (required) {
            err_out = "Missing required 1D vision tensor: " + name;
            return false;
        }
        return true;
    }
    const auto& e = vr.tensor_entry(name);
    if (e.ndim != 1) {
        err_out = "Expected 1D tensor for " + name;
        return false;
    }
    std::vector<uint8_t> raw = vr.read_tensor(name, true);
    const size_t n = static_cast<size_t>(e.shape[0]);
    const auto fmt = static_cast<QuantFormat>(e.format);
    std::vector<float> f32(n, 0.0f);

    if (fmt == QuantFormat::FP32) {
        if (raw.size() != n * 4) { err_out = "Size mismatch for FP32 " + name; return false; }
        std::memcpy(f32.data(), raw.data(), n * 4);
    } else if (fmt == QuantFormat::BF16) {
        if (raw.size() != n * 2) { err_out = "Size mismatch for BF16 " + name; return false; }
        const auto* u16 = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) f32[i] = bf16_bits_to_float(u16[i]);
    } else if (fmt == QuantFormat::FP16) {
        if (raw.size() != n * 2) { err_out = "Size mismatch for FP16 " + name; return false; }
        const auto* u16 = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) f32[i] = fp16_bits_to_f32_host(u16[i]);
    } else {
        err_out = "Unsupported 1D tensor format for " + name;
        return false;
    }

    dst.len = static_cast<int32_t>(n);
    if (!dst.buf.ensure(n * sizeof(float), err_out)) return false;
    const cudaError_t st = cudaMemcpy(dst.buf.ptr, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
        err_out = "cudaMemcpy failed for " + name + ": " + cudaGetErrorString(st);
        return false;
    }
    return true;
}

inline void dispatch_linear(
    const __nv_bfloat16* X,
    const DevWeight2D& W,
    const DevVecF32& bias,
    const __nv_bfloat16* res,
    __nv_bfloat16* Y,
    int32_t M,
    kernels::VitActMode act,
    bool add_residual,
    cudaStream_t stream)
{
    const float* b_ptr = bias.valid() ? bias.ptr() : nullptr;
    if (W.is_fp16) {
        kernels::launch_vit_linear<__half>(
            X, W.buf.as<const __half>(), b_ptr, res, Y, M, W.rows, W.cols, act, add_residual, stream);
    } else {
        kernels::launch_vit_linear<__nv_bfloat16>(
            X, W.buf.as<const __nv_bfloat16>(), b_ptr, res, Y, M, W.rows, W.cols, act, add_residual, stream);
    }
}

// ============================================================================
// CudaVisionEncoder Implementation
// ============================================================================
class CudaVisionEncoder final : public IVisionEncoder {
public:
    CudaVisionEncoder() = default;
    ~CudaVisionEncoder() override {
        if (done_ev_ != nullptr) {
            if (done_ev_recorded_) {
                cudaEventSynchronize(done_ev_);
            }
            cudaEventDestroy(done_ev_);
            done_ev_ = nullptr;
        }
    }

    bool init_from_jane(
        const std::string& vision_jane_path,
        int32_t expected_text_hidden_size,
        std::string& err_out)
    {
        err_out.clear();
        try {
            if (done_ev_ == nullptr) {
                const cudaError_t ev_st = cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming);
                if (ev_st != cudaSuccess) {
                    err_out = std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(ev_st);
                    return false;
                }
            }

            VisionSectionReader vr(vision_jane_path);
            if (!vr.has_vision()) {
                err_out = "No vision section found in: " + vision_jane_path;
                return false;
            }
            if (!vr.validate_tensors(err_out)) return false;
            const int32_t check_hidden = (expected_text_hidden_size > 0)
                ? expected_text_hidden_size
                : vr.config().text_hidden_size;
            if (!vr.validate_against_text_hidden(check_hidden, err_out)) return false;
            if (!vr.verify_checksums(err_out)) return false;

            cfg_ = vr.config();
            const int32_t H_v = cfg_.hidden_size;
            const int32_t D   = (cfg_.num_attention_heads > 0) ? (H_v / cfg_.num_attention_heads) : 0;
            if (D <= 0 || D > 256 || (H_v % cfg_.num_attention_heads) != 0) {
                err_out = "Unsupported ViT head_dim=" + std::to_string(D) + " (supported: 1..256)";
                return false;
            }
            if (cfg_.use_2d_rope && (D % 4) != 0) {
                err_out = "2D RoPE requires head_dim divisible by 4 (got " + std::to_string(D) + ")";
                return false;
            }

            // 1. Patch embedding
            if (!upload_weight_2d(vr, "vision.patch_embed.weight", patch_embed_w_, err_out)) return false;
            if (!upload_vec_f32(vr, "vision.patch_embed.bias", false, patch_embed_b_, err_out)) return false;

            const int32_t base_patch_dim = cfg_.in_channels * cfg_.patch_size * cfg_.patch_size;
            if (patch_embed_w_.rows != H_v || base_patch_dim <= 0 || (patch_embed_w_.cols % base_patch_dim) != 0) {
                err_out = "vision.patch_embed.weight shape mismatch [" +
                          std::to_string(patch_embed_w_.rows) + "," + std::to_string(patch_embed_w_.cols) + "]";
                return false;
            }
            // Detect whether patch_embed expects single-frame [C*P*P] or temporal-stacked [C*T*P*P]
            const int32_t eff_t_patch = patch_embed_w_.cols / base_patch_dim;

            // Build preprocess config
            prep_cfg_.arch                = cfg_.arch;
            prep_cfg_.patch_size          = cfg_.patch_size;
            prep_cfg_.image_size          = cfg_.image_size;
            prep_cfg_.spatial_merge_size  = std::max<int32_t>(1, cfg_.spatial_merge_size);
            prep_cfg_.temporal_patch_size = std::max<int32_t>(1, eff_t_patch);
            prep_cfg_.in_channels         = cfg_.in_channels;
            prep_cfg_.max_image_size      = (cfg_.image_size > 0) ? cfg_.image_size : 1024;
            for (int c = 0; c < 3; ++c) {
                prep_cfg_.mean[c] = cfg_.mean[c];
                prep_cfg_.std[c]  = cfg_.std[c];
            }

            // 2. Optional 2D absolute pos embed (Muse Vision / SigLIP)
            if (cfg_.use_abs_pos_embed) {
                if (!upload_weight_2d(vr, "vision.pos_embed.weight", pos_embed_w_, err_out)) return false;
                if (pos_embed_w_.cols != H_v || pos_embed_w_.rows <= 0) {
                    err_out = "vision.pos_embed.weight shape mismatch";
                    return false;
                }
                pos_grid_src_ = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(pos_embed_w_.rows))));
                if (pos_grid_src_ * pos_grid_src_ != pos_embed_w_.rows) {
                    err_out = "vision.pos_embed.weight rows (" + std::to_string(pos_embed_w_.rows) +
                              ") must be a perfect square grid";
                    return false;
                }
            }

            // 3. Optional pre-norm (Pixtral ln_pre)
            if (!upload_vec_f32(vr, "vision.pre_norm.weight", false, pre_norm_w_, err_out)) return false;
            if (!upload_vec_f32(vr, "vision.pre_norm.bias",   false, pre_norm_b_, err_out)) return false;

            // 4. Transformer blocks
            blocks_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
            for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
                const std::string p = "vision.blocks." + std::to_string(i) + ".";
                auto& b = blocks_[static_cast<size_t>(i)];

                if (!upload_vec_f32(vr, p + "norm1.weight", true, b.norm1_w, err_out)) return false;
                if (!upload_vec_f32(vr, p + "norm1.bias", !cfg_.use_rms_norm, b.norm1_b, err_out)) return false;
                if (!upload_weight_2d(vr, p + "attn.qkv.weight", b.qkv_w, err_out)) return false;
                if (!upload_vec_f32(vr, p + "attn.qkv.bias", false, b.qkv_b, err_out)) return false;
                if (!upload_weight_2d(vr, p + "attn.proj.weight", b.proj_w, err_out)) return false;
                if (!upload_vec_f32(vr, p + "attn.proj.bias", false, b.proj_b, err_out)) return false;
                if (!upload_vec_f32(vr, p + "norm2.weight", true, b.norm2_w, err_out)) return false;
                if (!upload_vec_f32(vr, p + "norm2.bias", !cfg_.use_rms_norm, b.norm2_b, err_out)) return false;

                if (b.qkv_w.rows != 3 * H_v || b.qkv_w.cols != H_v ||
                    b.proj_w.rows != H_v || b.proj_w.cols != H_v) {
                    err_out = "Attention projection shape mismatch at block " + std::to_string(i);
                    return false;
                }

                if (cfg_.use_swiglu) {
                    if (!upload_weight_2d(vr, p + "mlp.gate_up.weight", b.gate_up_w, err_out)) return false;
                    if (!upload_vec_f32(vr, p + "mlp.gate_up.bias", false, b.gate_up_b, err_out)) return false;
                    if (!upload_weight_2d(vr, p + "mlp.down.weight", b.down_w, err_out)) return false;
                    if (!upload_vec_f32(vr, p + "mlp.down.bias", false, b.down_b, err_out)) return false;
                    if (b.gate_up_w.cols != H_v || (b.gate_up_w.rows % 2) != 0 ||
                        b.down_w.rows != H_v || b.down_w.cols != b.gate_up_w.rows / 2) {
                        err_out = "SwiGLU MLP shape mismatch at block " + std::to_string(i);
                        return false;
                    }
                    mlp_inter_ = std::max(mlp_inter_, b.down_w.cols);
                } else {
                    if (!upload_weight_2d(vr, p + "mlp.fc1.weight", b.fc1_w, err_out)) return false;
                    if (!upload_vec_f32(vr, p + "mlp.fc1.bias", false, b.fc1_b, err_out)) return false;
                    if (!upload_weight_2d(vr, p + "mlp.fc2.weight", b.fc2_w, err_out)) return false;
                    if (!upload_vec_f32(vr, p + "mlp.fc2.bias", false, b.fc2_b, err_out)) return false;
                    if (b.fc1_w.cols != H_v || b.fc2_w.rows != H_v || b.fc2_w.cols != b.fc1_w.rows) {
                        err_out = "MLP shape mismatch at block " + std::to_string(i);
                        return false;
                    }
                    mlp_inter_ = std::max(mlp_inter_, b.fc1_w.rows);
                }
            }

            // 5. Optional post-norm (Muse post_layernorm)
            if (!upload_vec_f32(vr, "vision.post_norm.weight", false, post_norm_w_, err_out)) return false;
            if (!upload_vec_f32(vr, "vision.post_norm.bias",   false, post_norm_b_, err_out)) return false;

            // 6. Projector / Merger
            const std::string primary = (cfg_.arch == VisionArch::QWEN_VL) ? "vision.merger." : "vision.projector.";
            const std::string fallback = (cfg_.arch == VisionArch::QWEN_VL) ? "vision.projector." : "vision.merger.";
            const std::string pp = vr.has_tensor(primary + "fc1.weight") ? primary : fallback;

            if (!upload_vec_f32(vr, pp + "norm.weight", false, proj_norm_w_, err_out)) return false;
            if (!upload_vec_f32(vr, pp + "norm.bias",   false, proj_norm_b_, err_out)) return false;
            if (vr.has_tensor(pp + "patch_merge.weight")) {
                if (!upload_weight_2d(vr, pp + "patch_merge.weight", proj_patch_merge_w_, err_out)) return false;
                if (!upload_vec_f32(vr, pp + "patch_merge.bias", false, proj_patch_merge_b_, err_out)) return false;
            }
            if (!upload_weight_2d(vr, pp + "fc1.weight", proj_fc1_w_, err_out)) return false;
            if (!upload_vec_f32(vr, pp + "fc1.bias", false, proj_fc1_b_, err_out)) return false;
            if (!upload_weight_2d(vr, pp + "fc2.weight", proj_fc2_w_, err_out)) return false;
            if (!upload_vec_f32(vr, pp + "fc2.bias", false, proj_fc2_b_, err_out)) return false;

            const int32_t merge = std::max<int32_t>(1, cfg_.spatial_merge_size);
            const int32_t M_in  = H_v * merge * merge;
            if (proj_patch_merge_w_.valid()) {
                if (proj_patch_merge_w_.cols != M_in || proj_fc1_w_.cols != proj_patch_merge_w_.rows) {
                    err_out = "Projector patch_merge / fc1 shape mismatch";
                    return false;
                }
            } else {
                if (proj_fc1_w_.cols != M_in) {
                    err_out = "Projector fc1 input dim (" + std::to_string(proj_fc1_w_.cols) +
                              ") != expected merged_hidden_size (" + std::to_string(M_in) + ")";
                    return false;
                }
            }
            if (proj_fc2_w_.cols != proj_fc1_w_.rows || proj_fc2_w_.rows != cfg_.text_hidden_size) {
                err_out = "Projector fc2 shape mismatch [" + std::to_string(proj_fc2_w_.rows) + "," +
                          std::to_string(proj_fc2_w_.cols) + "] vs text_hidden_size=" +
                          std::to_string(cfg_.text_hidden_size);
                return false;
            }
            if (proj_norm_w_.valid() && proj_norm_w_.len != H_v && proj_norm_w_.len != M_in) {
                err_out = "Projector norm dim (" + std::to_string(proj_norm_w_.len) +
                          ") matches neither H_v (" + std::to_string(H_v) + ") nor M_in (" +
                          std::to_string(M_in) + ")";
                return false;
            }
            return true;
        } catch (const std::exception& ex) {
            err_out = std::string("Exception loading vision section: ") + ex.what();
            return false;
        }
    }

    VisionArch arch() const noexcept override { return cfg_.arch; }
    const char* arch_name() const noexcept override { return vision_arch_name(cfg_.arch); }
    int32_t text_hidden_size() const noexcept override { return cfg_.text_hidden_size; }
    int32_t max_images_per_request() const noexcept override { return kVisionMaxImagesPerRequest; }

    bool encode_images(
        const std::vector<ImageInput>& images,
        void* cuda_stream,
        VisionEncodeOutput& out,
        std::string& err_out) override
    {
        std::lock_guard<std::mutex> lock(mu_);
        out = VisionEncodeOutput{};
        err_out.clear();

        PreprocessedBatch batch;
        if (!preprocess_image_inputs_batch(images, prep_cfg_, batch, err_out, max_images_per_request())) {
            return false;
        }

        const int32_t N_tok    = batch.total_patches;
        const int32_t N_vis    = batch.total_vis_tokens;
        const int32_t N_img    = batch.num_images;
        const int32_t P_dim    = batch.patch_dim;
        const int32_t H_v      = cfg_.hidden_size;
        const int32_t H_text   = cfg_.text_hidden_size;
        const int32_t n_heads  = cfg_.num_attention_heads;
        const int32_t head_dim = H_v / n_heads;
        const int32_t P_mid    = proj_fc1_w_.rows;
        const int32_t merge    = std::max<int32_t>(1, cfg_.spatial_merge_size);
        const int32_t M_in     = H_v * merge * merge;

        if (P_dim != patch_embed_w_.cols) {
            err_out = "Preprocessed patch_dim (" + std::to_string(P_dim) +
                      ") != patch_embed cols (" + std::to_string(patch_embed_w_.cols) + ")";
            return false;
        }

        int32_t max_seqlen = 0;
        for (int32_t i = 0; i < N_img; ++i) {
            max_seqlen = std::max(max_seqlen, batch.cu_seqlens[static_cast<size_t>(i + 1)] -
                                              batch.cu_seqlens[static_cast<size_t>(i)]);
        }

        cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
        if (done_ev_ != nullptr && done_ev_recorded_) {
            const cudaError_t wait_st = cudaStreamWaitEvent(stream, done_ev_, 0);
            if (wait_st != cudaSuccess) {
                err_out = std::string("cudaStreamWaitEvent failed: ") + cudaGetErrorString(wait_st);
                return false;
            }
        }

        // Lazy grow-only scratch VRAM allocations (0 B idle before first multimodal request!)
        // Synchronize `done_ev_` BEFORE any `DevBuf::ensure()` `cudaFree` realloc!
        const cudaEvent_t sync_ev = done_ev_recorded_ ? done_ev_ : nullptr;
        const size_t mlp_buf_cols = cfg_.use_swiglu ? static_cast<size_t>(2 * mlp_inter_) : static_cast<size_t>(mlp_inter_);
        if (!d_patches_.ensure(static_cast<size_t>(N_tok) * P_dim * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_pos_hw_.ensure(static_cast<size_t>(N_tok) * 2 * sizeof(int32_t), err_out, sync_ev) ||
            !d_cu_seqlens_.ensure(static_cast<size_t>(N_img + 1) * sizeof(int32_t), err_out, sync_ev) ||
            !d_grid_thw_.ensure(static_cast<size_t>(N_img) * 3 * sizeof(int32_t), err_out, sync_ev) ||
            !d_x_.ensure(static_cast<size_t>(N_tok) * H_v * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_norm_.ensure(static_cast<size_t>(N_tok) * H_v * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_qkv_.ensure(static_cast<size_t>(N_tok) * 3 * H_v * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_attn_out_.ensure(static_cast<size_t>(N_tok) * H_v * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_mlp_mid_.ensure(static_cast<size_t>(N_tok) * mlp_buf_cols * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_mlp_act_.ensure(static_cast<size_t>(N_tok) * mlp_inter_ * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_proj_tmp_.ensure(static_cast<size_t>(N_vis) * std::max(H_v, M_in) * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_proj_mid_.ensure(static_cast<size_t>(N_vis) * P_mid * sizeof(__nv_bfloat16), err_out, sync_ev) ||
            !d_out_embeds_.ensure(static_cast<size_t>(N_vis) * H_text * sizeof(__nv_bfloat16), err_out, sync_ev)) {
            return false;
        }

        // Persist host staging arrays across async H2D copies
        h_patches_    = std::move(batch.patches_bf16);
        h_pos_hw_     = std::move(batch.pos_hw);
        h_cu_seqlens_ = std::move(batch.cu_seqlens);
        h_grid_thw_   = std::move(batch.grid_thw);

        auto h2d = [&](void* dst, const void* src, size_t nbytes) -> bool {
            if (nbytes == 0) return true;
            const cudaError_t st = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream);
            if (st != cudaSuccess) {
                err_out = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(st);
                return false;
            }
            return true;
        };

        if (!h2d(d_patches_.ptr,    h_patches_.data(),    h_patches_.size() * sizeof(uint16_t)) ||
            !h2d(d_pos_hw_.ptr,     h_pos_hw_.data(),     h_pos_hw_.size() * sizeof(int32_t)) ||
            !h2d(d_cu_seqlens_.ptr, h_cu_seqlens_.data(), h_cu_seqlens_.size() * sizeof(int32_t)) ||
            !h2d(d_grid_thw_.ptr,   h_grid_thw_.data(),   h_grid_thw_.size() * sizeof(int32_t))) {
            return false;
        }

        auto* x_buf        = d_x_.as<__nv_bfloat16>();
        auto* norm_buf     = d_norm_.as<__nv_bfloat16>();
        auto* qkv_buf      = d_qkv_.as<__nv_bfloat16>();
        auto* attn_out_buf = d_attn_out_.as<__nv_bfloat16>();
        auto* mlp_mid_buf  = d_mlp_mid_.as<__nv_bfloat16>();
        auto* mlp_act_buf  = d_mlp_act_.as<__nv_bfloat16>();
        auto* proj_tmp_buf = d_proj_tmp_.as<__nv_bfloat16>();
        auto* proj_mid_buf = d_proj_mid_.as<__nv_bfloat16>();
        auto* out_buf      = d_out_embeds_.as<__nv_bfloat16>();

        auto run_norm = [&](const __nv_bfloat16* in_p, const DevVecF32& w, const DevVecF32& b,
                            __nv_bfloat16* out_p, int32_t rows, int32_t dim) {
            if (cfg_.use_rms_norm) {
                kernels::vit_rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(
                    in_p, w.ptr(), out_p, rows, dim, cfg_.layer_norm_eps);
            } else {
                kernels::vit_layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(
                    in_p, w.ptr(), b.valid() ? b.ptr() : nullptr, out_p, rows, dim, cfg_.layer_norm_eps);
            }
        };

        // Step 1: Patch embedding [N_tok, P_dim] -> [N_tok, H_v]
        dispatch_linear(d_patches_.as<const __nv_bfloat16>(), patch_embed_w_, patch_embed_b_,
                        nullptr, x_buf, N_tok, kernels::VitActMode::NONE, false, stream);

        // Step 2: Optional 2D bilinear-interpolated absolute pos embed (Muse Vision / SigLIP)
        if (cfg_.use_abs_pos_embed && pos_embed_w_.valid()) {
            dim3 pe_grid(max_seqlen, N_img);
            if (pos_embed_w_.is_fp16) {
                kernels::vit_add_2d_abs_pos_embed_kernel<__half><<<pe_grid, 256, 0, stream>>>(
                    x_buf, pos_embed_w_.buf.as<const __half>(),
                    d_cu_seqlens_.as<const int32_t>(), d_grid_thw_.as<const int32_t>(),
                    d_pos_hw_.as<const int32_t>(), pos_grid_src_, H_v, N_img);
            } else {
                kernels::vit_add_2d_abs_pos_embed_kernel<__nv_bfloat16><<<pe_grid, 256, 0, stream>>>(
                    x_buf, pos_embed_w_.buf.as<const __nv_bfloat16>(),
                    d_cu_seqlens_.as<const int32_t>(), d_grid_thw_.as<const int32_t>(),
                    d_pos_hw_.as<const int32_t>(), pos_grid_src_, H_v, N_img);
            }
        }

        // Step 3: Optional pre-norm (Pixtral ln_pre)
        if (pre_norm_w_.valid()) {
            run_norm(x_buf, pre_norm_w_, pre_norm_b_, x_buf, N_tok, H_v);
        }

        const kernels::VitRopeMode rope_mode = (cfg_.arch == VisionArch::PIXTRAL)
            ? kernels::VitRopeMode::PIXTRAL_INTERLEAVED
            : kernels::VitRopeMode::QWEN_VL_SPLIT;
        const kernels::VitActMode mlp_gelu_act = (cfg_.arch == VisionArch::MUSE_VISION)
            ? kernels::VitActMode::GELU_TANH
            : kernels::VitActMode::GELU_EXACT;
        const kernels::VitActMode proj_act = (cfg_.arch == VisionArch::MUSE_VISION)
            ? kernels::VitActMode::GELU_TANH
            : kernels::VitActMode::GELU_EXACT;

        // Step 4: Transformer layers
        for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& blk = blocks_[static_cast<size_t>(i)];

            // 4a. Norm1 -> QKV -> optional 2D RoPE -> Bidirectional Varlen Flash Attn -> Proj + Res
            run_norm(x_buf, blk.norm1_w, blk.norm1_b, norm_buf, N_tok, H_v);
            dispatch_linear(norm_buf, blk.qkv_w, blk.qkv_b, nullptr, qkv_buf,
                            N_tok, kernels::VitActMode::NONE, false, stream);

            if (cfg_.use_2d_rope) {
                kernels::vit_apply_2d_rope_qkv_kernel<<<N_tok, 256, 0, stream>>>(
                    qkv_buf, d_pos_hw_.as<const int32_t>(),
                    N_tok, n_heads, head_dim, cfg_.rope_theta, static_cast<int32_t>(rope_mode));
            }

            if (!kernels::launch_vit_flash_attn_varlen(
                    qkv_buf, d_cu_seqlens_.as<const int32_t>(), attn_out_buf,
                    n_heads, head_dim, N_img, max_seqlen, stream)) {
                err_out = "Failed launching vit_flash_attn_varlen";
                return false;
            }

            dispatch_linear(attn_out_buf, blk.proj_w, blk.proj_b, x_buf, x_buf,
                            N_tok, kernels::VitActMode::NONE, true, stream);

            // 4b. Norm2 -> MLP (GELU or SwiGLU) + Res
            run_norm(x_buf, blk.norm2_w, blk.norm2_b, norm_buf, N_tok, H_v);
            if (cfg_.use_swiglu) {
                dispatch_linear(norm_buf, blk.gate_up_w, blk.gate_up_b, nullptr, mlp_mid_buf,
                                N_tok, kernels::VitActMode::NONE, false, stream);
                kernels::launch_vit_swiglu_gate_up(mlp_mid_buf, mlp_act_buf, N_tok, blk.down_w.cols, stream);
                dispatch_linear(mlp_act_buf, blk.down_w, blk.down_b, x_buf, x_buf,
                                N_tok, kernels::VitActMode::NONE, true, stream);
            } else {
                dispatch_linear(norm_buf, blk.fc1_w, blk.fc1_b, nullptr, mlp_mid_buf,
                                N_tok, mlp_gelu_act, false, stream);
                dispatch_linear(mlp_mid_buf, blk.fc2_w, blk.fc2_b, x_buf, x_buf,
                                N_tok, kernels::VitActMode::NONE, true, stream);
            }
        }

        // Step 5: Optional post-norm (Muse post_layernorm)
        if (post_norm_w_.valid()) {
            run_norm(x_buf, post_norm_w_, post_norm_b_, x_buf, N_tok, H_v);
        }

        // Step 6: Multimodal Projector / Spatial Merger -> BF16 [N_vis, H_text]
        // Note: patches are already arranged in merge*merge spatial block order by image_preprocess.hpp,
        // so `[N_tok, H_v]` is directly a contiguous `[N_vis, H_v * merge^2]` view!
        const __nv_bfloat16* proj_in = x_buf;
        if (proj_norm_w_.valid()) {
            if (proj_norm_w_.len == H_v) {
                // Pre-merge norm on [N_tok, H_v]
                run_norm(x_buf, proj_norm_w_, proj_norm_b_, norm_buf, N_tok, H_v);
                proj_in = norm_buf;
            } else {
                // Post-merge norm on [N_vis, M_in]
                run_norm(x_buf, proj_norm_w_, proj_norm_b_, proj_tmp_buf, N_vis, M_in);
                proj_in = proj_tmp_buf;
            }
        }
        if (proj_patch_merge_w_.valid()) {
            // Optional Pixtral/Mistral3 spatial patch_merge linear [N_vis, M_in] -> [N_vis, H_v]
            __nv_bfloat16* pm_out = (proj_in == proj_tmp_buf) ? norm_buf : proj_tmp_buf;
            dispatch_linear(proj_in, proj_patch_merge_w_, proj_patch_merge_b_, nullptr, pm_out,
                            N_vis, kernels::VitActMode::NONE, false, stream);
            proj_in = pm_out;
        }
        dispatch_linear(proj_in, proj_fc1_w_, proj_fc1_b_, nullptr, proj_mid_buf,
                        N_vis, proj_act, false, stream);
        dispatch_linear(proj_mid_buf, proj_fc2_w_, proj_fc2_b_, nullptr, out_buf,
                        N_vis, kernels::VitActMode::NONE, false, stream);

        const cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) {
            err_out = std::string("CUDA error during ViT forward: ") + cudaGetErrorString(launch_err);
            return false;
        }
        if (done_ev_ != nullptr) {
            const cudaError_t rec_err = cudaEventRecord(done_ev_, stream);
            if (rec_err != cudaSuccess) {
                err_out = std::string("cudaEventRecord failed: ") + cudaGetErrorString(rec_err);
                return false;
            }
            done_ev_recorded_ = true;
        }

        out.d_embeds         = out_buf;
        out.total_vis_tokens = N_vis;
        out.text_hidden_size = H_text;
        out.tokens_per_image = std::move(batch.tokens_per_image);
        out.grid_thw         = h_grid_thw_;
        return true;
    }

private:
    std::mutex mu_;
    cudaEvent_t done_ev_          = nullptr;
    bool        done_ev_recorded_ = false;
    VisionSectionConfig   cfg_{};
    ImagePreprocessConfig prep_cfg_{};
    int32_t pos_grid_src_ = 0;
    int32_t mlp_inter_    = 0;

    // Weights
    DevWeight2D patch_embed_w_;
    DevVecF32   patch_embed_b_;
    DevWeight2D pos_embed_w_;
    DevVecF32   pre_norm_w_, pre_norm_b_;
    std::vector<VitBlockWeights> blocks_;
    DevVecF32   post_norm_w_, post_norm_b_;
    DevVecF32   proj_norm_w_, proj_norm_b_;
    DevWeight2D proj_patch_merge_w_;
    DevVecF32   proj_patch_merge_b_;
    DevWeight2D proj_fc1_w_;
    DevVecF32   proj_fc1_b_;
    DevWeight2D proj_fc2_w_;
    DevVecF32   proj_fc2_b_;

    // Lazy grow-only scratch VRAM (0 B idle before first multimodal request)
    DevBuf d_patches_;
    DevBuf d_pos_hw_;
    DevBuf d_cu_seqlens_;
    DevBuf d_grid_thw_;
    DevBuf d_x_;
    DevBuf d_norm_;
    DevBuf d_qkv_;
    DevBuf d_attn_out_;
    DevBuf d_mlp_mid_;
    DevBuf d_mlp_act_;
    DevBuf d_proj_tmp_;
    DevBuf d_proj_mid_;
    DevBuf d_out_embeds_;

    // Host staging buffers
    std::vector<uint16_t> h_patches_;
    std::vector<int32_t>  h_pos_hw_;
    std::vector<int32_t>  h_cu_seqlens_;
    std::vector<int32_t>  h_grid_thw_;
};

} // namespace

std::unique_ptr<IVisionEncoder> create_cuda_vision_encoder(
    const std::string& vision_jane_path,
    int32_t expected_text_hidden_size,
    std::string& err_out)
{
    err_out.clear();
    if (vision_jane_path.empty()) {
        err_out = "Empty vision section path";
        return nullptr;
    }
    auto enc = std::make_unique<CudaVisionEncoder>();
    if (!enc->init_from_jane(vision_jane_path, expected_text_hidden_size, err_out)) {
        return nullptr;
    }
    return enc;
}

} // namespace optc
