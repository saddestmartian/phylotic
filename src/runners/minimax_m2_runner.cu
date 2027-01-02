// Phylotic Runner #7 — MiniMax-M2 (`MiniMaxM2ForCausalLM`, e.g. MiniMax-M2.7 228.7B-A10B)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2) — 0 B stack/spills, clean RunnerBase subclass.
//
// Architecture (`minimax_m2`, 100% parity with `MiniMaxAI/MiniMax-M2.7`):
//   - 62 identical pre-norm decoder layers (`H=3072, I_moe=1536, E=256, top-8, 0 shared experts, 0 dense layers`)
//   - Pure Full Causal GQA (`48 Q / 8 KV / D=128`, `scale=1/sqrt(128)`) with:
//       * Full-projection per-layer QK-Norm (`q_norm[n_q*D=6144]`, `k_norm[n_kv*D=1024]`) BEFORE head reshape
//       * 50% partial neox RoPE (`rotary_dim=64`, `rope_theta=5000000.0`, pass-through `[64..127]`)
//       * Default `K8v8` FP8-E4M3 KV cache (`4.00 GiB @ 32K` incl. FP32 scales -> leaves `~22 GiB` VRAM for hot experts!) or `BF16` KV
//   - Sigmoid Top-8 router (`gate[256, 3072]` + `e_score_correction_bias[256]`, normalized weights `+1e-20`)
//   - M5 Tiered-MoE routed experts (`OPMEv001`):
//       * `EXL3_MCG` (`0xCBAC1FED`) — ready-made `NeuroSenko/MiniMax-M2.7-exl3@2.0bpw` (`55.14 GiB` -> 100% 2-Tier 0-SSD!)
//       * `EXL3_MUL1` (`0x83DCD12D`) — custom ExLlamaV3 `mul1` checkpoints
//       * `MXFP4_G32` (`4.25 bpw`) — BF16/FP8-origin 3-Tier NVMe packs
//   - Dense attention (`q/k/v/o_proj`) & `lm_head` transparently support `EXL3_MCG`, `EXL3_MUL1`, and `FP8_E4M3`!

#include "optc/minimax_m2_runner.hpp"
#include "optc/container.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/generic_sam_spec.hpp"
#include "optc/model_metadata.hpp"
#include "optc/session_sam.hpp"
#include "optc/tiered_moe_cache.hpp"

#include "minimax_m2_ops.cuh"
#include "shared_d128_kv_codecs.cuh"
#include "afmoe_tiered_moe.cuh"
#include "tiered_moe_dispatch.cuh"
#include "token_mask.cuh"
#include "exl3_mcg_ops.hpp"

#if defined(PHYLOTIC_ENABLE_QWEN4) && PHYLOTIC_ENABLE_QWEN4
namespace optc::shared_fp8_sampler {
void fp8_e4m3_gemm_decode(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream);
void fp8_e4m3_gemm_prefill(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream, uint8_t* x_fp8, float* x_sc, bool x_already_fp8);
void argmax_248k(
    const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok,
    int T, int V, cudaStream_t stream);
void sample_radix_topk64(
    const float* logits, float* blk_val, int32_t* blk_idx, const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts,
    float presence_penalty, float frequency_penalty, float repetition_penalty);
void increment_token_counts(int32_t* counts, const int32_t* tok, int n, int V, cudaStream_t stream);
} // namespace optc::shared_fp8_sampler
#else
#include "fp8_e4m3_gemm.cuh"
#include "sampler.cuh"
namespace optc::shared_fp8_sampler {
inline void fp8_e4m3_gemm_decode(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream)
{
    optc::kernels::launch_fp8_e4m3_gemm_decode(X, W_fp8, W_sc, Y, T, N, K, stream, nullptr, nullptr);
}
inline void fp8_e4m3_gemm_prefill(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream, uint8_t* x_fp8, float* x_sc, bool x_already_fp8)
{
    optc::kernels::launch_fp8_e4m3_gemm_prefill(X, W_fp8, W_sc, Y, T, N, K, stream, x_fp8, x_sc, x_already_fp8);
}
inline void argmax_248k(
    const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok,
    int T, int V, cudaStream_t stream)
{
    optc::kernels::launch_argmax_248k(logits, blk_val, blk_idx, out_tok, T, V, stream);
}
inline void sample_radix_topk64(
    const float* logits, float* blk_val, int32_t* blk_idx, const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts,
    float presence_penalty, float frequency_penalty, float repetition_penalty)
{
    optc::kernels::launch_sample_radix_topk64(
        logits, blk_val, blk_idx, pos_ids, out_tok,
        T, V, top_k, temperature, top_p, min_p, seed, stream,
        token_counts, nullptr, presence_penalty, frequency_penalty, 0, repetition_penalty);
}
inline void increment_token_counts(int32_t* counts, const int32_t* tok, int n, int V, cudaStream_t stream) {
    optc::kernels::increment_token_counts_kernel<<<1, 1, 0, stream>>>(counts, tok, n, V);
}
} // namespace optc::shared_fp8_sampler
#endif

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {
namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("MinimaxM2Runner CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline void ck_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("MinimaxM2Runner cuBLAS error in ") + what + ": code=" + std::to_string(static_cast<int>(st)));
    }
}

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline int json_opt_int(const JsonVal& obj, const char* key, int fallback) {
    if (const JsonVal* v = obj.get(key); v && v->kind == JsonVal::JNum && std::isfinite(v->num)) {
        return static_cast<int>(std::llround(v->num));
    }
    return fallback;
}

inline float json_opt_float(const JsonVal& obj, const char* key, float fallback) {
    if (const JsonVal* v = obj.get(key); v && v->kind == JsonVal::JNum && std::isfinite(v->num)) {
        return static_cast<float>(v->num);
    }
    return fallback;
}

inline int parse_env_int_strict(const char* env_name, const char* raw, int min_val, int max_val) {
    errno = 0;
    char* endp = nullptr;
    const long long val = std::strtoll(raw, &endp, 10);
    if (errno != 0 || endp == raw || (endp && *endp != '\0') || val < min_val || val > max_val) {
        throw std::invalid_argument(
            std::string("MinimaxM2Runner: invalid ") + env_name + "='" + raw +
            "' (expected integer in [" + std::to_string(min_val) + ", " + std::to_string(max_val) + "])");
    }
    return static_cast<int>(val);
}

inline bool parse_env_bool_strict(const char* env_name, const char* raw) {
    std::string s(raw);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    throw std::invalid_argument(
        std::string("MinimaxM2Runner: invalid boolean ") + env_name + "='" + raw + "'");
}

std::string query_gpu_label() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return "CUDA GPU";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "CUDA GPU";
    return std::string(prop.name);
}

uint64_t file_size_or_zero(const std::string& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

enum class DenseLinearFmt : uint8_t {
    FP8_E4M3  = 0,
    EXL3_MUL1 = 1,
    EXL3_MCG  = 2,
};

struct DenseLinearW {
    DenseLinearFmt  fmt      = DenseLinearFmt::FP8_E4M3;
    // FP8_E4M3
    const uint8_t*  fp8      = nullptr;
    const float*    sc       = nullptr;
    // EXL3_MUL1 / EXL3_MCG
    const uint16_t* trellis  = nullptr;
    const half*     suh      = nullptr;
    const half*     svh      = nullptr;
    int             bits_x2  = 0;
};

struct MinimaxLayerW {
    const float* input_norm     = nullptr; // [H]
    const float* post_attn_norm = nullptr; // [H]
    const float* q_norm         = nullptr; // [n_q * D] full-projection per-layer Q norm!
    const float* k_norm         = nullptr; // [n_kv * D] full-projection per-layer K norm!

    DenseLinearW wq, wk, wv, wo;

    const float* router_w    = nullptr; // [E, H] FP32
    const float* expert_bias = nullptr; // [E] FP32 (e_score_correction_bias; optional nullptr => 0)
};

struct MinimaxKvSlice {
    int    cap  = 0;
    void*  K    = nullptr;
    void*  K_sc = nullptr; // float* (K8V8/K4V4), __half* (DEFECT), or nullptr (BF16)
    void*  V    = nullptr;
    void*  V_sc = nullptr;
};

inline optc::d128_kv::YarnD128Config parse_minimax_yarn_config(
    const JsonVal& mroot, const ModelShape& sh
) {
    optc::d128_kv::YarnD128Config cfg{};
    cfg.factor       = sh.rope_factor;
    cfg.orig_max_pos = sh.rope_orig_max_pos;
    if (const JsonVal* rs = mroot.get("rope_scaling"); rs && rs->kind == JsonVal::JObj) {
        std::string rtype;
        if (const JsonVal* t = rs->get("rope_type"); t && t->kind == JsonVal::JStr) rtype = t->str;
        else if (const JsonVal* t2 = rs->get("type"); t2 && t2->kind == JsonVal::JStr) rtype = t2->str;
        for (char& c : rtype) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (rtype.empty() || rtype == "yarn") {
            cfg.factor         = json_opt_float(*rs, "factor", cfg.factor);
            cfg.orig_max_pos   = json_opt_int(*rs, "original_max_position_embeddings", cfg.orig_max_pos);
            cfg.beta_fast      = json_opt_float(*rs, "beta_fast", cfg.beta_fast);
            cfg.beta_slow      = json_opt_float(*rs, "beta_slow", cfg.beta_slow);
            cfg.mscale         = json_opt_float(*rs, "mscale", cfg.mscale);
            cfg.mscale_all_dim = json_opt_float(*rs, "mscale_all_dim", cfg.mscale_all_dim);
        }
    }
    const int default_orig = (sh.max_context_tokens > 0) ? sh.max_context_tokens : 204800;
    return optc::d128_kv::resolve_yarn_env_overrides(cfg, default_orig);
}

RunnerInitParams make_minimax_init_params(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    RunnerInitParams p;
    p.cfg                     = cfg;
    if (effective_requested_kv_mode(p.cfg) == RequestedKvMode::K4v4 &&
        optc::d128_kv::optc_d128_k4v2_env_enabled()) {
        apply_requested_kv_mode(p.cfg, RequestedKvMode::K4v2);
    }
    p.tokenizer               = std::move(tok);
    p.finish_tok_load         = std::move(finish_tok_load);
    p.chat_template           = std::move(chat_tmpl);
    p.parsed_meta             = parsed_meta;
    if (p.parsed_meta.shape.hidden_size <= 0) {
        p.parsed_meta.shape.hidden_size = 3072;
    }
    p.arch_key                = kMinimaxM2ArchKey;
    p.supported_kv_modes      = {
        RequestedKvMode::K8v8,
        RequestedKvMode::Bf16,
        RequestedKvMode::K4v4,
        RequestedKvMode::K4v2,
        RequestedKvMode::Defect,
    };
    p.default_kv_mode         = RequestedKvMode::K8v8;
    p.supports_vision_section = false;
    p.is_gpu_engine           = true;
    p.gpu_label               = query_gpu_label();
    const GenericSamSpecConfig sc = resolve_generic_sam_spec_config(
        cfg,
        "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
        "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K",
        /*default_sam_max_k=*/4, /*default_sam_min_match=*/4);
    p.drafter_label           = sc.drafter_label();
    p.prefix_chunk_tokens     = 1;
    p.default_prefix_ram_mb   = 256;
    p.model_file_size_bytes   = file_size_or_zero(cfg.model_path);
    return p;
}

class MinimaxM2Runner final : public RunnerBase {
public:
    static constexpr int kDefaultPrefillChunk = 1024;
    static constexpr int kMinPrefillChunk     = 256;
    static constexpr int kMaxPrefillChunk     = 2048;
    static constexpr int kMaxVerifyTokens     = kGenericMaxVerifyTokens;

    MinimaxM2Runner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta)
        : RunnerBase(make_minimax_init_params(
              cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta))
    {
      try {
        const auto t_boot0 = std::chrono::steady_clock::now();
        spec_cfg_ = resolve_generic_sam_spec_config(
            cfg_,
            "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
            "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K",
            /*default_sam_max_k=*/4, /*default_sam_min_match=*/4);
        {
            for (int32_t eid : parsed_meta_.shape.eos_token_ids) {
                if (std::find(runner_eos_ids_.begin(), runner_eos_ids_.end(), eid) == runner_eos_ids_.end()) {
                    runner_eos_ids_.push_back(eid);
                }
            }
            for (int32_t eid : tok_->eos_token_ids()) {
                if (std::find(runner_eos_ids_.begin(), runner_eos_ids_.end(), eid) == runner_eos_ids_.end()) {
                    runner_eos_ids_.push_back(eid);
                }
            }
        }
        switch (active_kv_mode_) {
            case RequestedKvMode::Bf16:   kv_codec_ = optc::d128_kv::KvCodecKind::BF16;   break;
            case RequestedKvMode::K4v4:   kv_codec_ = optc::d128_kv::KvCodecKind::K4V4;   break;
            case RequestedKvMode::K4v2:   kv_codec_ = optc::d128_kv::KvCodecKind::K4V2;   break;
            case RequestedKvMode::Defect: kv_codec_ = optc::d128_kv::KvCodecKind::DEFECT; break;
            case RequestedKvMode::K8v8:
            default:                      kv_codec_ = optc::d128_kv::KvCodecKind::K8V8;   break;
        }
        use_fp8_kv_        = (kv_codec_ == optc::d128_kv::KvCodecKind::K8V8);
        tiered_opme_meta_  = parsed_meta.tiered_opme_file;

        ck_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        ck_cublas(cublasCreate(&cublas_), "cublasCreate");
        ck_cublas(cublasSetStream(cublas_, stream_), "cublasSetStream");

        // 1) Open backbone .jane container & read validated MiniMax-M2 geometry
        OptcReader rd(cfg_.model_path);
        const std::string& mjson = rd.metadata_json();
        JsonVal mroot{};
        if (!parse_json_root_public(mjson, mroot) || mroot.kind != JsonVal::JObj) {
            throw std::runtime_error("MinimaxM2Runner: invalid JSON metadata in .jane container");
        }
        const auto& sh = parsed_meta.shape;
        n_layers_      = sh.n_layers;
        H_             = sh.hidden_size;
        V_             = sh.vocab_size;
        n_q_           = sh.qsa_q_heads;
        n_kv_          = sh.qsa_kv_heads;
        D_             = sh.qsa_head_dim;
        moe_I_         = (sh.moe_intermediate > 0) ? sh.moe_intermediate : json_opt_int(mroot, "intermediate_size", 1536);
        n_exp_         = sh.n_experts;
        top_k_         = (n_layers_ > 0 && sh.layer_top_k[0] > 0)
            ? static_cast<int>(sh.layer_top_k[0])
            : json_opt_int(mroot, "num_experts_per_tok", 8);
        rotary_dim_    = (sh.rope_rot_dim >= 0) ? sh.rope_rot_dim : json_opt_int(mroot, "rotary_dim", 64);
        rope_theta_    = json_opt_float(mroot, "rope_theta", (sh.rope_theta > 0.0f) ? sh.rope_theta : 5000000.0f);
        eps_           = (sh.rms_norm_eps > 0.0f) ? sh.rms_norm_eps : json_opt_float(mroot, "rms_norm_eps", 1e-6f);

        if (n_layers_ <= 0 || n_layers_ > kMaxLayers ||
            H_ <= 0 || (H_ % 64) != 0 || D_ != 128 ||
            n_q_ <= 0 || n_kv_ <= 0 || (n_q_ % n_kv_) != 0 ||
            V_ <= 0 || rotary_dim_ < 0 || rotary_dim_ > D_ || (rotary_dim_ & 1) != 0 ||
            n_exp_ <= 0 || n_exp_ > 512 || top_k_ <= 0 || top_k_ > 16 || top_k_ > n_exp_ ||
            moe_I_ <= 0 || (moe_I_ % 32) != 0) {
            throw std::runtime_error("MinimaxM2Runner: invalid MiniMax-M2 geometry in .jane metadata");
        }
        for (int li = 0; li < n_layers_; ++li) {
            if (static_cast<int>(sh.layer_top_k[li]) != top_k_) {
                throw std::runtime_error("MinimaxM2Runner: uniform layer_top_k required across all layers");
            }
        }
        max_ctx_ = std::max(256, info_.max_context);

        // Configure HF-Exact YaRN RoPE scaling from .jane metadata (`rope_scaling`/`rope_factor`) or `OPTC_YARN_FACTOR`
        yarn_cfg_    = parse_minimax_yarn_config(mroot, sh);
        yarn_params_ = optc::d128_kv::compute_yarn_d128_params(
            rope_theta_, rotary_dim_, yarn_cfg_.factor, yarn_cfg_.orig_max_pos,
            yarn_cfg_.beta_fast, yarn_cfg_.beta_slow, yarn_cfg_.mscale, yarn_cfg_.mscale_all_dim);
        yarn_active_ = (yarn_params_.active != 0);
        if ((kv_codec_ == optc::d128_kv::KvCodecKind::K4V4 ||
             kv_codec_ == optc::d128_kv::KvCodecKind::K4V2 ||
             kv_codec_ == optc::d128_kv::KvCodecKind::DEFECT || yarn_active_) &&
            !(rotary_dim_ == 0 || rotary_dim_ == 8 || rotary_dim_ == 16 ||
              rotary_dim_ == 32 || rotary_dim_ == 64 || rotary_dim_ == 128)) {
            throw std::runtime_error(
                "MinimaxM2Runner: K4V4/K4V2/DEFECT/YaRN requires rotary_dim in {0,8,16,32,64,128}, got " +
                std::to_string(rotary_dim_));
        }

        // 2) Bulk-upload backbone .jane tensors into a single 256B-aligned VRAM slab
        struct EntryInfo {
            size_t   offset  = 0;
            uint64_t nbytes  = 0;
            uint32_t format  = 0;
        };
        std::unordered_map<std::string, EntryInfo> entries_map;
        entries_map.reserve(rd.entries().size() * 2);
        size_t w_slab_bytes = 0;
        for (const auto& e : rd.entries()) {
            w_slab_bytes = align256(w_slab_bytes);
            EntryInfo info{};
            info.offset = w_slab_bytes;
            info.nbytes = e.nbytes;
            info.format = e.format;
            entries_map[std::string(e.name)] = info;
            w_slab_bytes += static_cast<size_t>(e.nbytes);
        }
        w_slab_bytes = align256(w_slab_bytes);
        ck_cuda(cudaMalloc(&d_weights_slab_, w_slab_bytes), "cudaMalloc(backbone)");

        std::vector<OptcTensorUploadJob> jobs;
        jobs.reserve(rd.entries().size());
        for (const auto& e : rd.entries()) {
            OptcTensorUploadJob j;
            j.file_offset = e.data_offset;
            j.nbytes      = e.nbytes;
            j.d_dst       = static_cast<uint8_t*>(d_weights_slab_) + entries_map.at(std::string(e.name)).offset;
            j.fnv1a_64    = e.fnv1a_64;
            j.name        = std::string(e.name);
            jobs.push_back(std::move(j));
        }
        const auto up_stats = OptcCudaBulkUploader::upload_all(rd, std::move(jobs), /*verify_checksum=*/false, stream_);

        auto ptr_of = [&](const std::string& name) -> const void* {
            auto it = entries_map.find(name);
            if (it == entries_map.end()) {
                throw std::runtime_error("MinimaxM2Runner: missing required tensor '" + name + "' in .jane");
            }
            return static_cast<const uint8_t*>(d_weights_slab_) + it->second.offset;
        };
        auto opt_ptr_of = [&](const std::string& name) -> const void* {
            auto it = entries_map.find(name);
            if (it == entries_map.end()) return nullptr;
            return static_cast<const uint8_t*>(d_weights_slab_) + it->second.offset;
        };

        auto bind_dense = [&](const std::string& p, int K, int N, DenseLinearW& dst) {
            auto it_t = entries_map.find(p + ".trellis");
            if (it_t != entries_map.end()) {
                const EntryInfo& te = it_t->second;
                if ((K % 128) != 0 || (N % 128) != 0) {
                    throw std::runtime_error("MinimaxM2Runner: EXL3 dense proj '" + p + "' requires K,N % 128 == 0");
                }
                const uint64_t unit = static_cast<uint64_t>(K / 16) * static_cast<uint64_t>(N / 16) * 16ULL;
                if (unit == 0 || (te.nbytes % unit) != 0) {
                    throw std::runtime_error("MinimaxM2Runner: invalid EXL3 trellis size for '" + p + "'");
                }
                const int bx2 = static_cast<int>(te.nbytes / unit);
                if (!optc::tiered_moe::is_supported_exl3_bits_x2(bx2)) {
                    throw std::runtime_error("MinimaxM2Runner: unsupported EXL3 bits_x2=" + std::to_string(bx2) + " for '" + p + "'");
                }
                if (te.format == static_cast<uint32_t>(QuantFormat::EXL3_MCG)) {
                    dst.fmt = DenseLinearFmt::EXL3_MCG;
                    any_exl3_dense_ = true;
                } else if (te.format == static_cast<uint32_t>(QuantFormat::EXL3_MUL1)) {
                    dst.fmt = DenseLinearFmt::EXL3_MUL1;
                    any_exl3_dense_ = true;
                } else {
                    throw std::runtime_error("MinimaxM2Runner: unexpected trellis format for '" + p + "'");
                }
                dst.trellis = static_cast<const uint16_t*>(ptr_of(p + ".trellis"));
                dst.suh     = static_cast<const half*>(opt_ptr_of(p + ".suh"));
                dst.svh     = static_cast<const half*>(opt_ptr_of(p + ".svh"));
                dst.bits_x2 = bx2;
                return;
            }
            dst.fmt = DenseLinearFmt::FP8_E4M3;
            dst.fp8 = static_cast<const uint8_t*>(ptr_of(p + ".fp8"));
            dst.sc  = static_cast<const float*>(ptr_of(p + ".sc"));
        };

        // 3) Bind top-level & per-layer backbone weights
        w_embed_      = static_cast<const __nv_bfloat16*>(ptr_of("embed.weight"));
        w_final_norm_ = static_cast<const float*>(ptr_of("norm.weight"));
        bind_dense("lm_head", H_, V_, w_lm_head_);

        layers_.resize(static_cast<size_t>(n_layers_));
        for (int li = 0; li < n_layers_; ++li) {
            auto& L = layers_[static_cast<size_t>(li)];
            const std::string op = "layers." + std::to_string(li);
            L.input_norm     = static_cast<const float*>(ptr_of(op + ".input_norm"));
            L.post_attn_norm = static_cast<const float*>(ptr_of(op + ".post_attn_norm"));
            L.q_norm         = static_cast<const float*>(ptr_of(op + ".attn.q_norm"));
            L.k_norm         = static_cast<const float*>(ptr_of(op + ".attn.k_norm"));

            bind_dense(op + ".attn.wq", H_,        n_q_ * D_,  L.wq);
            bind_dense(op + ".attn.wk", H_,        n_kv_ * D_, L.wk);
            bind_dense(op + ".attn.wv", H_,        n_kv_ * D_, L.wv);
            bind_dense(op + ".attn.wo", n_q_ * D_, H_,         L.wo);

            L.router_w    = static_cast<const float*>(ptr_of(op + ".mlp.router_w"));
            L.expert_bias = static_cast<const float*>(opt_ptr_of(op + ".mlp.expert_bias"));
        }

        // 4) Allocate KV cache & activation scratch FIRST so we know exact free VRAM for Tier-0 hot experts!
        allocate_kv_slab();
        select_prefill_chunk();
        allocate_scratch_slab();

        // 5) Open companion `OPMEv001` routed expert pack (EXL3_MCG / EXL3_MUL1 / MXFP4_G32)
        init_tiered_moe_experts();

        const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const char* qkind_str = (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MCG) ? "EXL3-MCG"
                              : (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) ? "EXL3-MUL1"
                              : "MXFP4";
        char yarn_tag[48] = "";
        if (yarn_active_) {
            std::snprintf(yarn_tag, sizeof(yarn_tag), " yarn=%.2fx", yarn_cfg_.factor);
        }
        std::fprintf(stderr,
            "[MINIMAX-M2] Loaded %s (%zu backbone tensors %.2f GiB, KV %.2f GiB [%s max_ctx=%d%s], "
            "chunk=%d (scratch %.1f MiB), %dL GQA %dQ/%dKV D=%d rot=%d + %dE top-%d, M5 %s [hot=%d/%d/L VRAM %.2f GiB, "
            "ram=%d slots %.2f GiB (pinned=%d/%d %.2f GiB, chunks=%d), nvme=%d, zipf=%d]) "
            "in %.2fs | VRAM %.2f / %.2f GiB\n",
            info_.model_id.c_str(),
            up_stats.tensor_count,
            static_cast<double>(w_slab_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(kv_slab_bytes_) / (1024.0 * 1024.0 * 1024.0),
            kv_mode_name(active_kv_mode_),
            max_ctx_,
            yarn_tag,
            prefill_chunk_,
            static_cast<double>(scratch_slab_bytes_) / (1024.0 * 1024.0),
            n_layers_, n_q_, n_kv_, D_, rotary_dim_, n_exp_, top_k_,
            qkind_str,
            tier0_pool_.slots_per_layer(), n_exp_,
            static_cast<double>(tier0_pool_.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
            tier1_ram_.capacity_slots(),
            static_cast<double>(tier1_ram_.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
            tier1_ram_.cuda_pinned_slots(), tier1_ram_.capacity_slots(),
            static_cast<double>(tier1_ram_.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
            tier1_ram_.num_chunks(),
            tier2_nvme_.is_open() ? 1 : 0,
            zipf_swaps_enabled_ ? 1 : 0,
            boot_s,
            static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stderr);
      } catch (...) {
        release_resources();
        throw;
      }
    }

    ~MinimaxM2Runner() override {
        release_resources();
    }

    void release_resources() noexcept {
        if (stream_) (void)cudaStreamSynchronize(stream_);
        fsm_mask_buf_.release();
        exl3_mcg_disp_.release();
        exl3_mul1_disp_.release();
        mxfp4_runner_.release();
        mxfp4_cpu_exec_.reset();
        tier0_pool_.release();
        tier1_ram_.release();
        tier2_nvme_.close();
        if (cublas_) { (void)cublasDestroy(cublas_); cublas_ = nullptr; }
        if (h_out_tok_) { (void)cudaFreeHost(h_out_tok_); h_out_tok_ = nullptr; }
        if (h_pos_ids_) { (void)cudaFreeHost(h_pos_ids_); h_pos_ids_ = nullptr; }
        if (h_step_args_) { (void)cudaFreeHost(h_step_args_); h_step_args_ = nullptr; }
        if (d_exl3_dense_ws_) { (void)cudaFree(d_exl3_dense_ws_); d_exl3_dense_ws_ = nullptr; }
        if (d_scratch_slab_) { (void)cudaFree(d_scratch_slab_); d_scratch_slab_ = nullptr; }
        if (d_kv_slab_) { (void)cudaFree(d_kv_slab_); d_kv_slab_ = nullptr; }
        if (d_weights_slab_) { (void)cudaFree(d_weights_slab_); d_weights_slab_ = nullptr; }
        if (stream_) { (void)cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    BatchCapabilities batch_capabilities() const override {
        BatchCapabilities caps = RunnerBase::batch_capabilities();
        caps.supports_response_format = true;
        return caps;
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, total_b = 0;
        double used_mib = 0.0, total_mib = 0.0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            used_mib  = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
            total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
        }
        const char* qkind = (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MCG) ? "exl3_mcg"
                          : (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) ? "exl3_mul1"
                          : "mxfp4_g32";
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"supports_vision\":false,"
            "\"moe_quant\":\"%s\",\"moe_bits_x2\":%d,\"m5_hot_slots_per_layer\":%d,\"m5_num_experts\":%d,"
            "\"m5_ram_slots\":%d,\"m5_ram_pinned_slots\":%d,\"m5_ram_pinned_gib\":%.2f,"
            "\"m5_hot_hits\":%llu,\"m5_cold_streams\":%llu,\"m5_nvme_faults\":%llu,"
            "\"m5_zipf_swaps\":%llu,\"m5_bidir_swaps\":%llu,\"m5_prefill_zipf_swaps\":%llu,\"yarn_factor\":%.3f,\"prefill_chunk\":%d,"
            "\"sam_enabled\":%s,\"sam_max_k\":%d,\"sam_min_match\":%d,\"n5_enabled\":%s,"
            "\"spec_rounds\":%llu,\"sam_rounds\":%llu,\"n5_rounds\":%llu,"
            "\"spec_drafted\":%llu,\"spec_accepted\":%llu,\"mean_accept\":%.3f",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            info_.max_context,
            used_mib, total_mib,
            qkind,
            moe_shape_.exl3_bits_x2,
            tier0_pool_.slots_per_layer(), n_exp_,
            tier1_ram_.capacity_slots(),
            tier1_ram_.cuda_pinned_slots(),
            static_cast<double>(tier1_ram_.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
            static_cast<unsigned long long>(total_hot_hits_),
            static_cast<unsigned long long>(total_cold_streams_),
            static_cast<unsigned long long>(total_nvme_faults_),
            static_cast<unsigned long long>(tier0_pool_.swaps_committed()),
            static_cast<unsigned long long>(tier0_pool_.bidir_swaps_committed()),
            static_cast<unsigned long long>(total_prefill_zipf_swaps_),
            yarn_active_ ? yarn_cfg_.factor : 1.0f,
            prefill_chunk_,
            spec_cfg_.sam_enabled ? "true" : "false",
            spec_cfg_.sam_enabled ? spec_cfg_.sam_max_k : 0,
            spec_cfg_.sam_min_match,
            spec_cfg_.n5_enabled ? "true" : "false",
            static_cast<unsigned long long>(spec_stats_.spec_rounds),
            static_cast<unsigned long long>(spec_stats_.sam_rounds),
            static_cast<unsigned long long>(spec_stats_.n5_rounds),
            static_cast<unsigned long long>(spec_stats_.spec_drafted),
            static_cast<unsigned long long>(spec_stats_.spec_accepted),
            spec_stats_.mean_accept());
        return std::string(buf);
    }

    // Debug/verification helper: runs `forward_verify_batch(tokens, K, pos_start)` and copies `[K, V]` FP32 logits.
    void debug_forward_verify_logits(
        const int32_t* h_tokens, int K, int pos_start, std::vector<float>& out_logits)
    {
        std::lock_guard<std::mutex> lk(gen_mu_);
        if (K <= 0 || K > kMaxVerifyTokens) {
            throw std::invalid_argument("debug_forward_verify_logits: K out of [1..16]");
        }
        resident_tokens_.clear();
        forward_verify_batch(h_tokens, K, pos_start);
        out_logits.resize(static_cast<size_t>(K) * static_cast<size_t>(V_));
        ck_cuda(cudaMemcpyAsync(
            out_logits.data(), d_logits_,
            out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H debug verify logits");
        ck_cuda(cudaStreamSynchronize(stream_), "debug verify sync");
    }

protected:
    GenerateStats on_generate(const RunnerGenerateContext& ctx) override {
        std::lock_guard<std::mutex> lk(gen_mu_);
        GenerateStats st;
        const auto& prompt_ids = ctx.prompt_tokens;
        const int prompt_len = static_cast<int>(prompt_ids.size());
        st.prompt_tokens = prompt_len;
        if (prompt_len <= 0) {
            st.finish_reason = "stop";
            return st;
        }
        if (prompt_len >= max_ctx_) {
            throw std::runtime_error(
                "MinimaxM2Runner: prompt length " + std::to_string(prompt_len) +
                " meets/exceeds max_ctx=" + std::to_string(max_ctx_));
        }
        for (int i = 0; i < prompt_len; ++i) {
            if (prompt_ids[i] < 0 || prompt_ids[i] >= V_) {
                throw std::invalid_argument(
                    "MinimaxM2Runner: prompt token ID out of range [0, " + std::to_string(V_) + ")");
            }
        }

        // Exact multi-turn LCP KV reuse (all 62 layers are pure causal full GQA -> any prefix is intact!)
        int cached_n = 0;
        if (!resident_tokens_.empty()) {
            const int res_len = static_cast<int>(resident_tokens_.size());
            const int max_lcp = std::min(res_len, prompt_len - 1);
            int lcp = 0;
            while (lcp < max_lcp && resident_tokens_[static_cast<size_t>(lcp)] == prompt_ids[static_cast<size_t>(lcp)]) {
                ++lcp;
            }
            if (lcp > 0) {
                cached_n = lcp;
                if ((prompt_len - cached_n) >= 256 && cached_n * 2 < prompt_len) {
                    // New long document sharing only a small boilerplate/chat-template prefix:
                    // reset EMA tracker (keeping resident VRAM mappings) so prefill Zipf ranks this document!
                    tier0_pool_.reset_conversation(/*clear_resident_mappings=*/false);
                }
            } else {
                tier0_pool_.reset_conversation(/*clear_resident_mappings=*/false);
            }
        }
        resident_tokens_.clear();
        struct StateGuard {
            std::vector<int32_t>& toks;
            bool committed = false;
            ~StateGuard() { if (!committed) toks.clear(); }
        } state_guard{resident_tokens_};

        st.cache_n = cached_n;
        ctx.hooks.emit_prefill(prompt_len, cached_n);

        const auto t_pf0 = std::chrono::steady_clock::now();
        int pos = cached_n;
        while (pos < prompt_len) {
            const int chunk = std::min(prefill_chunk_, prompt_len - pos);
            const bool is_last = (pos + chunk == prompt_len);
            forward_chunk(prompt_ids.data() + pos, chunk, pos, /*compute_logits=*/is_last);
            pos += chunk;
        }
        ck_cuda(cudaStreamSynchronize(stream_), "prefill sync");
        // Lever #2: Prefill-tracked Zipf bulk promotion so decode immediately starts domain-hot!
        const int new_prefill_tokens = prompt_len - cached_n;
        if (zipf_swaps_enabled_ && new_prefill_tokens >= 256) {
            const auto t_zp0 = std::chrono::steady_clock::now();
            const int pf_swaps = optc::tiered_moe::promote_prefill_hot_experts(
                n_layers_, tier0_pool_, tier1_ram_, stream_, /*max_swaps_per_layer=*/32);
            const double zp_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_zp0).count();
            if (pf_swaps > 0) {
                total_prefill_zipf_swaps_ += static_cast<uint64_t>(pf_swaps);
            }
            std::fprintf(stderr,
                "[MINIMAX-M2] Prefill Zipf promotion: %d swaps in %.1f ms (new_tokens=%d)\n",
                pf_swaps, zp_ms, new_prefill_tokens);
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        resident_tokens_.assign(prompt_ids.begin(), prompt_ids.end());

        const auto& req = ctx.request;
        std::unique_ptr<JsonSchemaFsm> solo_fsm;
        if (req.response_format.active()) {
            std::string fsm_err;
            solo_fsm = create_configured_fsm(
                req.response_format, *tok_, fsm_vocab_cache_, kMinimaxM2ArchKey,
                req.enable_thinking, req.use_raw_prompt, &fsm_err, &runner_eos_ids_);
            if (!solo_fsm) {
                throw std::invalid_argument(
                    "MinimaxM2Runner: invalid response_format: " + fsm_err);
            }
        }

        const bool need_penalties =
            (req.presence_penalty != 0.0f || req.frequency_penalty != 0.0f ||
             (req.repetition_penalty != 0.0f && req.repetition_penalty != 1.0f));
        if (need_penalties) {
            ck_cuda(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), stream_),
                    "memset token_counts");
        }

        const int max_gen = (req.max_tokens > 0)
            ? std::min(req.max_tokens, max_ctx_ - prompt_len)
            : std::min(4096, max_ctx_ - prompt_len);
        if (max_gen <= 0) {
            state_guard.committed = true;
            st.finish_reason = "length";
            return st;
        }
        const uint64_t base_seed = (req.seed != 0) ? static_cast<uint64_t>(req.seed) : 42ULL;

        const bool sam_feed = spec_cfg_.sam_enabled && !need_penalties && !req.logprobs;
        if (sam_feed) {
            sync_session_sam_prompt(session_sam_, prompt_ids);
        }

        std::vector<float> h_logits_tmp;
        if (req.logprobs) {
            h_logits_tmp.resize(static_cast<size_t>(V_));
            st.token_logprobs.reserve(static_cast<size_t>(max_gen));
        }

        const auto t_dec0 = std::chrono::steady_clock::now();
        std::string utf8_carry;
        std::string accum_text;
        st.finish_reason = "length";

        auto emit_non_eos_token = [&](int32_t tok) -> bool {
            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            ++st.completion_tokens;
            ctx.hooks.emit_tokens(1);
            if (!piece.empty()) {
                if (!req.stop.empty()) {
                    accum_text += piece;
                    bool hit_stop = false;
                    for (const auto& s : req.stop) {
                        if (!s.empty() && accum_text.size() >= s.size() &&
                            accum_text.compare(accum_text.size() - s.size(), s.size(), s) == 0) {
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) {
                        st.finish_reason = "stop";
                        return false;
                    }
                }
                if (ctx.callback && !ctx.callback(piece)) {
                    st.finish_reason = "stop";
                    return false;
                }
            }
            return true;
        };

        // Step 0: sample first token from prefill logits (`d_logits_[0..V-1]`) at `abs_pos = pos`
        if (solo_fsm) {
            const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, stream_);
            optc::kernels::launch_apply_token_bitmask(d_logits_, d_mask, V_, stream_);
        }
        int32_t cur_tok = 0;
        sample_tokens_batch(req, 1, pos, base_seed, need_penalties, &cur_tok);

        if (req.logprobs) {
            ck_cuda(cudaMemcpyAsync(
                h_logits_tmp.data(), d_logits_, static_cast<size_t>(V_) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_), "D2H logits");
            ck_cuda(cudaStreamSynchronize(stream_), "logits sync");
            RunnerServiceKit::record_token_logprob_from_logits(
                req, *tok_, h_logits_tmp.data(), V_, cur_tok, st);
        }

        bool done = false;
        if (is_eos_token_id(cur_tok)) {
            st.finish_reason = "stop";
            done = true;
        } else if (!emit_non_eos_token(cur_tok)) {
            done = true;
        } else {
            if (solo_fsm) (void)solo_fsm->advance_token(cur_tok);
            if (sam_feed) session_sam_.push_token(cur_tok);
            if (need_penalties) {
                optc::shared_fp8_sampler::increment_token_counts(d_token_counts_, d_out_tok_, 1, V_, stream_);
            }
        }

        // Main Decode Loop: Unified TVD=0 SAM Suffix Automaton + N5 Grammar-Collapsed Speculation
        const bool allow_spec = !need_penalties && !req.logprobs;
        std::array<int32_t, kMaxVerifyTokens> batch_toks{};
        std::array<int32_t, kMaxVerifyTokens> batch_preds{};

        while (!done && st.completion_tokens < max_gen && pos + 1 < max_ctx_) {
            if (solo_fsm && (solo_fsm->is_dead() || solo_fsm->is_finished())) {
                st.finish_reason = "stop";
                break;
            }
            const int max_k_budget = allow_spec
                ? std::min(max_gen - st.completion_tokens - 1, (max_ctx_ - 1) - pos)
                : 0;
            const GenericSpecProposal prop = (max_k_budget >= 1)
                ? propose_generic_spec_step(spec_cfg_, session_sam_, solo_fsm.get(), max_k_budget)
                : GenericSpecProposal{};

            if (prop.k_draft <= 0) {
                // Plain T=1 decode step (with exact FSM masking when constrained)
                forward_verify_batch(&cur_tok, 1, pos);
                resident_tokens_.push_back(cur_tok);
                ++pos;

                if (solo_fsm) {
                    (void)cudaStreamQuery(stream_);
                    const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, stream_);
                    optc::kernels::launch_apply_token_bitmask(d_logits_, d_mask, V_, stream_);
                }
                int32_t next_tok = 0;
                sample_tokens_batch(req, 1, pos, base_seed, need_penalties, &next_tok);

                if (req.logprobs) {
                    ck_cuda(cudaMemcpyAsync(
                        h_logits_tmp.data(), d_logits_, static_cast<size_t>(V_) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_), "D2H logits");
                    ck_cuda(cudaStreamSynchronize(stream_), "logits sync");
                    RunnerServiceKit::record_token_logprob_from_logits(
                        req, *tok_, h_logits_tmp.data(), V_, next_tok, st);
                }

                if (is_eos_token_id(next_tok)) {
                    st.finish_reason = "stop";
                    break;
                }
                if (!emit_non_eos_token(next_tok)) {
                    break;
                }
                if (solo_fsm) (void)solo_fsm->advance_token(next_tok);
                if (sam_feed) session_sam_.push_token(next_tok);
                if (need_penalties) {
                    optc::shared_fp8_sampler::increment_token_counts(d_token_counts_, d_out_tok_, 1, V_, stream_);
                }
                cur_tok = next_tok;
                continue;
            }

            // Speculative Multi-Token Verify Step (`T = K + 1 <= 16`, exact TVD=0!)
            const int K = prop.k_draft;
            const int T = K + 1;
            batch_toks[0] = cur_tok;
            for (int i = 0; i < K; ++i) {
                batch_toks[static_cast<size_t>(1 + i)] = prop.draft_tokens[static_cast<size_t>(i)];
            }

            forward_verify_batch(batch_toks.data(), T, pos);
            if (solo_fsm) {
                // Flush WDDM so 62-layer GPU forward runs while CPU computes K+1 FSM bitmasks!
                (void)cudaStreamQuery(stream_);
                const FsmGpuMaskBuffer::BatchUpload fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                    *solo_fsm, prop.grammar_plan.row_states, V_, stream_, static_cast<size_t>(T));
                if (fsm_up.n_active_rows > 0) {
                    optc::kernels::launch_apply_token_bitmask_batch(
                        d_logits_, fsm_up.d_masks, T, V_,
                        static_cast<size_t>(V_), fsm_up.mask_row_stride, fsm_up.d_active, stream_);
                }
            }

            sample_tokens_batch(req, T, pos + 1, base_seed, /*use_penalties=*/false, batch_preds.data());

            const GenericVerifyOutcome vo = verify_flat_coupled_chain(
                prop.draft_tokens.data(), K, batch_preds.data(),
                [&](int32_t tok) { return is_eos_token_id(tok); });

            st.spec_rounds   += 1;
            st.spec_drafted  += K;
            st.spec_accepted += vo.n_accepted;
            spec_stats_.spec_rounds   += 1ULL;
            spec_stats_.spec_drafted  += static_cast<uint64_t>(K);
            spec_stats_.spec_accepted += static_cast<uint64_t>(vo.n_accepted);
            if (prop.source == GenericSpecSource::SAM) {
                st.sam_rounds          += 1;
                spec_stats_.sam_rounds += 1ULL;
            } else if (prop.source == GenericSpecSource::N5) {
                spec_stats_.n5_rounds  += 1ULL;
            }

            // Commit `cur_tok` (`pos`) and accepted drafts (`pos + 1 .. pos + vo.n_accepted`);
            // rejected KV entries (`> pos + vo.n_accepted`) are automatically overwritten on next step!
            resident_tokens_.push_back(cur_tok);
            ++pos;
            bool stop_now = false;
            int round_emitted = 0;
            int32_t last_live_tok = cur_tok;

            for (int j = 0; j < vo.n_commit; ++j) {
                const int32_t tok = batch_preds[static_cast<size_t>(j)];
                if (j > 0) {
                    resident_tokens_.push_back(batch_preds[static_cast<size_t>(j - 1)]);
                    ++pos;
                }
                if (is_eos_token_id(tok)) {
                    st.finish_reason = "stop";
                    stop_now = true;
                    break;
                }
                if (!emit_non_eos_token(tok)) {
                    stop_now = true;
                    break;
                }
                ++round_emitted;
                last_live_tok = tok;
                if (solo_fsm) (void)solo_fsm->advance_token(tok);
                if (sam_feed) session_sam_.push_token(tok);
                if (st.completion_tokens >= max_gen) {
                    stop_now = true;
                    break;
                }
            }
            st.spec_emitted += round_emitted;
            if (stop_now) break;
            cur_tok = last_live_tok;
        }
        if (!utf8_carry.empty() && ctx.callback) {
            (void)ctx.callback(utf8_carry);
        }
        ck_cuda(cudaStreamSynchronize(stream_), "decode end sync");
        state_guard.committed = true;
        const auto t_dec1 = std::chrono::steady_clock::now();
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        return st;
    }

private:
    std::string resolve_opme_path() const {
        if (auto it = cfg_.sections.find("moe_pack"); it != cfg_.sections.end() && !it->second.empty()) {
            return it->second;
        }
        if (const char* env_p = std::getenv("OPTC_MINIMAX_OPME_PATH"); env_p && *env_p) {
            return std::string(env_p);
        }
        std::filesystem::path mp(cfg_.model_path);
        if (!tiered_opme_meta_.empty()) {
            if (tiered_opme_meta_.find('/') != std::string::npos ||
                tiered_opme_meta_.find('\\') != std::string::npos ||
                tiered_opme_meta_.find("..") != std::string::npos ||
                tiered_opme_meta_.find(':') != std::string::npos) {
                throw std::invalid_argument(
                    "MinimaxM2Runner: unsafe tiered_opme_file metadata '" + tiered_opme_meta_ + "'");
            }
            std::filesystem::path meta_p = mp.parent_path() / tiered_opme_meta_;
            if (std::filesystem::exists(meta_p)) return meta_p.string();
        }
        std::filesystem::path sib = mp;
        sib.replace_extension(".opme");
        if (std::filesystem::exists(sib)) return sib.string();
        std::filesystem::path alt = mp.parent_path() / (mp.stem().string() + "-experts.opme");
        if (std::filesystem::exists(alt)) return alt.string();
        throw std::runtime_error(
            "MinimaxM2Runner: could not find companion .opme expert pack (expected '" +
            sib.string() + "' or --section moe_pack=<path> or OPTC_MINIMAX_OPME_PATH)");
    }

    void allocate_kv_slab() {
        kv_slices_.resize(static_cast<size_t>(n_layers_));
        size_t off = 0;
        const size_t k_data_ht = optc::d128_kv::kv_k_data_bytes_per_head_token(kv_codec_);
        const size_t v_data_ht = optc::d128_kv::kv_v_data_bytes_per_head_token(kv_codec_);
        const size_t k_sc_ht   = optc::d128_kv::kv_k_scale_bytes_per_head_token(kv_codec_);
        const size_t v_sc_ht   = optc::d128_kv::kv_v_scale_bytes_per_head_token(kv_codec_);
        const bool   has_k_sc  = (k_sc_ht > 0ULL);
        const bool   has_v_sc  = (v_sc_ht > 0ULL);
        struct OffRec { size_t k, ksc, v, vsc; };
        std::vector<OffRec> recs(static_cast<size_t>(n_layers_));

        for (int li = 0; li < n_layers_; ++li) {
            auto& kv = kv_slices_[static_cast<size_t>(li)];
            kv.cap = max_ctx_;
            const size_t k_data_b = static_cast<size_t>(kv.cap) * static_cast<size_t>(n_kv_) * k_data_ht;
            const size_t v_data_b = static_cast<size_t>(kv.cap) * static_cast<size_t>(n_kv_) * v_data_ht;
            const size_t k_sc_b   = has_k_sc ? (static_cast<size_t>(kv.cap) * static_cast<size_t>(n_kv_) * k_sc_ht) : 0ULL;
            const size_t v_sc_b   = has_v_sc ? (static_cast<size_t>(kv.cap) * static_cast<size_t>(n_kv_) * v_sc_ht) : 0ULL;

            off = align256(off); recs[static_cast<size_t>(li)].k = off; off += k_data_b;
            if (has_k_sc) { off = align256(off); recs[static_cast<size_t>(li)].ksc = off; off += k_sc_b; }
            off = align256(off); recs[static_cast<size_t>(li)].v = off; off += v_data_b;
            if (has_v_sc) { off = align256(off); recs[static_cast<size_t>(li)].vsc = off; off += v_sc_b; }
        }
        kv_slab_bytes_ = align256(off);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && kv_slab_bytes_ + (512ULL << 20) > free_b) {
            throw std::runtime_error(
                "MinimaxM2Runner: requested KV cache (" +
                std::to_string(kv_slab_bytes_ / (1024ULL * 1024ULL)) + " MiB for max_ctx=" +
                std::to_string(max_ctx_) + ", kv_mode=" + kv_mode_name(active_kv_mode_) +
                ") exceeds available VRAM (" + std::to_string(free_b / (1024ULL * 1024ULL)) +
                " MiB free). Lower --max-ctx or use --kv-mode k4v4 / k4v2 / defect.");
        }
        ck_cuda(cudaMalloc(&d_kv_slab_, kv_slab_bytes_), "cudaMalloc(kv_slab)");
        uint8_t* base = static_cast<uint8_t*>(d_kv_slab_);
        for (int li = 0; li < n_layers_; ++li) {
            auto& kv = kv_slices_[static_cast<size_t>(li)];
            kv.K = base + recs[static_cast<size_t>(li)].k;
            kv.V = base + recs[static_cast<size_t>(li)].v;
            if (has_k_sc) kv.K_sc = base + recs[static_cast<size_t>(li)].ksc;
            if (has_v_sc) kv.V_sc = base + recs[static_cast<size_t>(li)].vsc;
        }
    }

    size_t estimate_chunk_vram_bytes(int chunk) const noexcept {
        const size_t T = static_cast<size_t>(chunk);
        const int max_qkv_dim = std::max(H_, n_q_ * D_);
        // Exact activation scratch slab proportional bytes + fixed head/vocab buffers
        size_t scratch =
            T * (static_cast<size_t>(H_) * 2ULL * 3ULL +
                 static_cast<size_t>(n_q_ * D_) * 2ULL * 2ULL +
                 static_cast<size_t>(n_kv_ * D_) * 2ULL * 2ULL +
                 static_cast<size_t>(H_) * 4ULL +
                 static_cast<size_t>(n_exp_) * 4ULL +
                 static_cast<size_t>(top_k_) * 8ULL +
                 static_cast<size_t>(top_k_) * static_cast<size_t>(H_) * 4ULL +
                 static_cast<size_t>(max_qkv_dim) + 8ULL)
            + static_cast<size_t>(kMaxVerifyTokens) * static_cast<size_t>(V_) * 4ULL
            + static_cast<size_t>(V_) * 4ULL
            + (32ULL << 20);
        if (any_exl3_dense_) {
            const int lm_max_sk      = ((V_ >> 7) >= 170) ? 1 : 16;
            const size_t need_dec_lm = optc::exl3_mcg::decode_workspace_bytes(kMaxVerifyTokens, H_, V_, lm_max_sk);
            const size_t need_dec_d  = optc::exl3_mcg::decode_workspace_bytes(64, max_qkv_dim, max_qkv_dim, 16);
            const size_t need_pf_d   = optc::exl3_mcg::prefill_workspace_bytes(chunk, max_qkv_dim, std::min(max_qkv_dim, 2048));
            scratch += align256(std::max({need_dec_lm, need_dec_d, need_pf_d, (8ULL << 20)}));
        }
        // Conservative upper bound for EXL3_MCG/MUL1 MoE dispatcher workspace + d_mid
        const size_t max_d = static_cast<size_t>(std::max(H_, moe_I_));
        const size_t max_slots = T * static_cast<size_t>(top_k_);
        const size_t disp_ws = std::max<size_t>(
            64ULL << 20,
            2ULL * max_slots * max_d * sizeof(half) + (8ULL << 20));
        const size_t disp_mid = max_slots * static_cast<size_t>(moe_I_) * sizeof(__nv_bfloat16);
        return scratch + disp_ws + disp_mid + (16ULL << 20);
    }

    void select_prefill_chunk() {
        size_t free_b = 0, total_b = 0;
        const bool have_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);

        if (const char* env_c = std::getenv("OPTC_MINIMAX_PREFILL_CHUNK"); env_c && *env_c) {
            prefill_chunk_ = parse_env_int_strict(
                "OPTC_MINIMAX_PREFILL_CHUNK", env_c, kMinPrefillChunk, kMaxPrefillChunk);
            return;
        }
        if (cfg_.prefill_chunk_override > 0) {
            prefill_chunk_ = std::clamp(cfg_.prefill_chunk_override, kMinPrefillChunk, kMaxPrefillChunk);
            return;
        }
        // Default 1024 when VRAM headroom allows (>= 2.0 GiB left for reserve + Tier-0 hot experts);
        // gracefully step down 1024 -> 512 -> 256 on tight VRAM budgets.
        prefill_chunk_ = kDefaultPrefillChunk;
        if (have_mem) {
            constexpr size_t kMinHeadroomFor1024 = 2048ULL << 20;
            constexpr size_t kMinHeadroomFor512  = 1536ULL << 20;
            if (estimate_chunk_vram_bytes(1024) + kMinHeadroomFor1024 > free_b) {
                prefill_chunk_ = (estimate_chunk_vram_bytes(512) + kMinHeadroomFor512 <= free_b) ? 512 : 256;
            }
        }
    }

    void allocate_scratch_slab() {
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            off = align256(off);
            const size_t p = off;
            off += bytes;
            return p;
        };
        const size_t T = static_cast<size_t>(prefill_chunk_);
        const int max_qkv_dim = std::max(H_, n_q_ * D_);

        const size_t o_h          = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_norm       = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_Q          = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_K          = reserve(T * static_cast<size_t>(n_kv_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_V          = reserve(T * static_cast<size_t>(n_kv_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_attn_out   = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_sub_out    = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_rtr_f32    = reserve(T * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_rtr_log    = reserve(T * static_cast<size_t>(n_exp_) * sizeof(float));
        const size_t o_top_idx    = reserve(T * static_cast<size_t>(top_k_) * sizeof(int32_t));
        const size_t o_top_w      = reserve(T * static_cast<size_t>(top_k_) * sizeof(float));
        const size_t o_moe_slots  = reserve(T * static_cast<size_t>(top_k_) * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_x_fp8      = reserve(T * static_cast<size_t>(max_qkv_dim));
        const size_t o_x_sc       = reserve(T * sizeof(float));
        const size_t kMaxSplits   = static_cast<size_t>(std::max(
            optc::shared_gqa_d128::kGqaDecodeMaxSplits, optc::d128_kv::kDefaultCodecSplits));
        const size_t part_slots   = std::max(
            static_cast<size_t>(n_q_) * kMaxSplits,
            static_cast<size_t>(kMaxVerifyTokens) * static_cast<size_t>(n_q_) *
                static_cast<size_t>(optc::shared_gqa_d128::kGqaVerifyMaxSplits));
        const size_t o_part_m     = reserve(part_slots * sizeof(float));
        const size_t o_part_l     = reserve(part_slots * sizeof(float));
        const size_t o_part_o     = reserve(part_slots * static_cast<size_t>(D_) * sizeof(float));
        const size_t o_yarn       = reserve(sizeof(optc::d128_kv::YarnD128Params));
        const size_t o_logits     = reserve(static_cast<size_t>(kMaxVerifyTokens) * static_cast<size_t>(V_) * sizeof(float));
        const size_t o_tok_ids    = reserve(T * sizeof(int32_t));
        const size_t o_pos_ids    = reserve(static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t));
        const size_t o_out_tok    = reserve(static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t));
        const size_t o_blk_val    = reserve(static_cast<size_t>(kMaxVerifyTokens) * 64ULL * 64ULL * sizeof(float));
        const size_t o_blk_idx    = reserve(static_cast<size_t>(kMaxVerifyTokens) * 64ULL * 64ULL * sizeof(int32_t));
        const size_t o_tok_counts = reserve(static_cast<size_t>(V_) * sizeof(int32_t));
        const size_t o_step_args  = reserve(4ULL * sizeof(int32_t));

        scratch_slab_bytes_ = align256(off);
        ck_cuda(cudaMalloc(&d_scratch_slab_, scratch_slab_bytes_), "cudaMalloc(scratch)");
        uint8_t* p = static_cast<uint8_t*>(d_scratch_slab_);

        d_h_              = reinterpret_cast<__nv_bfloat16*>(p + o_h);
        d_norm_           = reinterpret_cast<__nv_bfloat16*>(p + o_norm);
        d_Q_              = reinterpret_cast<__nv_bfloat16*>(p + o_Q);
        d_K_              = reinterpret_cast<__nv_bfloat16*>(p + o_K);
        d_V_              = reinterpret_cast<__nv_bfloat16*>(p + o_V);
        d_attn_out_       = reinterpret_cast<__nv_bfloat16*>(p + o_attn_out);
        d_sub_out_        = reinterpret_cast<__nv_bfloat16*>(p + o_sub_out);
        d_rtr_f32_        = reinterpret_cast<float*>(p + o_rtr_f32);
        d_rtr_logits_     = reinterpret_cast<float*>(p + o_rtr_log);
        d_top_idx_        = reinterpret_cast<int32_t*>(p + o_top_idx);
        d_top_w_          = reinterpret_cast<float*>(p + o_top_w);
        d_moe_slots_f32_  = reinterpret_cast<float*>(p + o_moe_slots);
        d_moe_slots_bf16_ = reinterpret_cast<__nv_bfloat16*>(p + o_moe_slots);
        d_x_fp8_          = p + o_x_fp8;
        d_x_sc_           = reinterpret_cast<float*>(p + o_x_sc);
        d_part_m_         = reinterpret_cast<float*>(p + o_part_m);
        d_part_l_         = reinterpret_cast<float*>(p + o_part_l);
        d_part_o_         = reinterpret_cast<float*>(p + o_part_o);
        d_yarn_params_    = reinterpret_cast<optc::d128_kv::YarnD128Params*>(p + o_yarn);
        ck_cuda(cudaMemcpyAsync(d_yarn_params_, &yarn_params_, sizeof(yarn_params_),
                                cudaMemcpyHostToDevice, stream_), "H2D yarn_params");
        d_logits_         = reinterpret_cast<float*>(p + o_logits);
        d_tok_ids_        = reinterpret_cast<int32_t*>(p + o_tok_ids);
        d_pos_ids_        = reinterpret_cast<int32_t*>(p + o_pos_ids);
        d_out_tok_        = reinterpret_cast<int32_t*>(p + o_out_tok);
        d_blk_val_        = reinterpret_cast<float*>(p + o_blk_val);
        d_blk_idx_        = reinterpret_cast<int32_t*>(p + o_blk_idx);
        d_token_counts_   = reinterpret_cast<int32_t*>(p + o_tok_counts);
        d_step_args_      = reinterpret_cast<int32_t*>(p + o_step_args);

        if (any_exl3_dense_) {
            const int lm_max_sk      = ((V_ >> 7) >= 170) ? 1 : 16;
            const size_t need_dec_lm = optc::exl3_mcg::decode_workspace_bytes(kMaxVerifyTokens, H_, V_, lm_max_sk);
            const size_t need_dec_d  = optc::exl3_mcg::decode_workspace_bytes(64, max_qkv_dim, max_qkv_dim, 16);
            const size_t need_pf_d   = optc::exl3_mcg::prefill_workspace_bytes(prefill_chunk_, max_qkv_dim, std::min(max_qkv_dim, 2048));
            exl3_dense_ws_bytes_     = align256(std::max({need_dec_lm, need_dec_d, need_pf_d, (8ULL << 20)}));
            ck_cuda(cudaMalloc(&d_exl3_dense_ws_, exl3_dense_ws_bytes_), "cudaMalloc(exl3_dense_ws)");
        }

        ck_cuda(cudaHostAlloc(&h_out_tok_, static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t), cudaHostAllocDefault),
                "cudaHostAlloc(out_tok)");
        ck_cuda(cudaHostAlloc(&h_pos_ids_, static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t), cudaHostAllocDefault),
                "cudaHostAlloc(pos_ids)");
        ck_cuda(cudaHostAlloc(&h_step_args_, 4 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc(step)");
    }

    void init_tiered_moe_experts() {
        using namespace optc::tiered_moe;
        const std::string opme_path = resolve_opme_path();
        if (!tier2_nvme_.open(opme_path)) {
            throw std::runtime_error("MinimaxM2Runner: failed to open OPMEv001 expert pack '" + opme_path + "'");
        }
        const auto& hdr = tier2_nvme_.header();
        moe_shape_.num_layers   = n_layers_;
        moe_shape_.num_experts  = n_exp_;
        moe_shape_.top_k        = top_k_;
        moe_shape_.hidden_dim   = H_;
        moe_shape_.inter_dim    = moe_I_;
        moe_shape_.act          = MoeActivationKind::SWIGLU;
        moe_shape_.quant_kind   = static_cast<SlabQuantKind>(hdr.quant_kind);
        moe_shape_.exl3_bits_x2 = static_cast<int>(hdr.exl3_bits_x2);

        if (!moe_shape_.valid()) {
            throw std::runtime_error("MinimaxM2Runner: OPMEv001 header incompatible with MiniMax-M2 geometry");
        }
        moe_layout_ = ExpertSlotLayout::compute(moe_shape_);
        if (!tier2_nvme_.matches_shape(moe_shape_, moe_layout_)) {
            throw std::runtime_error("MinimaxM2Runner: OPMEv001 geometry/slab mismatch with backbone .jane");
        }

        // Compute VRAM hot-slot budget accurately including dispatcher workspace & scratch!
        size_t free_b = 0, total_b = 0;
        ck_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int cold_scratch_slots = 32; // 2x16 ping-pong cold scratch slots
        size_t disp_est_bytes = 0;
        if (moe_shape_.quant_kind == SlabQuantKind::EXL3_MCG) {
            disp_est_bytes = optc::exl3_mcg::tiered_moe_workspace_bytes(moe_shape_, prefill_chunk_)
                           + static_cast<size_t>(prefill_chunk_) * static_cast<size_t>(top_k_) * static_cast<size_t>(moe_I_) * sizeof(__nv_bfloat16)
                           + (16ULL << 20);
        } else if (moe_shape_.quant_kind == SlabQuantKind::EXL3_MUL1) {
            disp_est_bytes = optc::afmoe::TieredExl3MoeDispatcher::workspace_bytes(moe_shape_, prefill_chunk_)
                           + static_cast<size_t>(prefill_chunk_) * static_cast<size_t>(top_k_) * static_cast<size_t>(moe_I_) * sizeof(__nv_bfloat16)
                           + (16ULL << 20);
        }
        const size_t reserve_vram = (1536ULL << 20)
            + static_cast<size_t>(cold_scratch_slots) * static_cast<size_t>(moe_layout_.slab_bytes)
            + disp_est_bytes;
        const size_t usable_vram = (free_b > reserve_vram) ? (free_b - reserve_vram) : 0ULL;
        const size_t per_slot_all_layers = static_cast<size_t>(n_layers_) * static_cast<size_t>(moe_layout_.slab_bytes);

        int vram_slots_per_layer = (per_slot_all_layers > 0)
            ? static_cast<int>(std::min<size_t>(static_cast<size_t>(n_exp_), usable_vram / per_slot_all_layers))
            : 0;
        if (const char* v = std::getenv("OPTC_MINIMAX_VRAM_SLOTS"); v && *v) {
            vram_slots_per_layer = parse_env_int_strict("OPTC_MINIMAX_VRAM_SLOTS", v, 0, n_exp_);
        }

        if (!tier0_pool_.allocate(moe_shape_, moe_layout_, vram_slots_per_layer, cold_scratch_slots, /*allocate_gpu=*/true)) {
            throw std::runtime_error("MinimaxM2Runner: Tier0VramExpertPool allocation failed");
        }

        // Tier-1 Pinned Host RAM: hold ALL remaining cold experts in pinned RAM (<= 32 GiB auto cap on 48 GB host!)
        const int total_experts = n_layers_ * n_exp_;
        const int cold_needed   = total_experts - (n_layers_ * vram_slots_per_layer);
        int ram_slots = (cold_needed > 0) ? std::max(cold_needed, std::min(total_experts, 64)) : 0;
        if (const char* v = std::getenv("OPTC_MINIMAX_RAM_SLOTS"); v && *v) {
            const int min_ram = (cold_needed > 0) ? top_k_ : 0;
            ram_slots = parse_env_int_strict("OPTC_MINIMAX_RAM_SLOTS", v, min_ram, total_experts);
        } else if (ram_slots > 0) {
            const size_t max_auto_ram_bytes = 32ULL << 30;
            const int max_auto_slots = std::max(32, static_cast<int>(max_auto_ram_bytes / static_cast<size_t>(moe_layout_.slab_bytes)));
            ram_slots = std::min(ram_slots, max_auto_slots);
        }
        ram_slots = std::min(ram_slots, total_experts);

        bool use_cuda_pinned = true;
        if (const char* v = std::getenv("OPTC_MINIMAX_RAM_PINNED"); v && *v) {
            use_cuda_pinned = parse_env_bool_strict("OPTC_MINIMAX_RAM_PINNED", v);
        }
        if (ram_slots > 0) {
            if (tier1_ram_.allocate(moe_shape_, moe_layout_, ram_slots, use_cuda_pinned)) {
                ram_pinned_ = tier1_ram_.is_cuda_pinned();
                if (use_cuda_pinned && !tier1_ram_.is_fully_pinned()) {
                    std::fprintf(stderr,
                        "[MINIMAX-M2] INFO: Tier-1 chunked pinned RAM pinned %d/%d slots (%.2f / %.2f GiB across %d chunks); "
                        "remaining overflow slots use 4 KiB-aligned pageable RAM (set OPTC_M5_PINNED_BUDGET_MB to tune).\n",
                        tier1_ram_.cuda_pinned_slots(), tier1_ram_.capacity_slots(),
                        static_cast<double>(tier1_ram_.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(tier1_ram_.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        tier1_ram_.num_chunks());
                }
            } else {
                if (!tier1_ram_.allocate(moe_shape_, moe_layout_, ram_slots, false)) {
                    throw std::runtime_error("MinimaxM2Runner: Tier1HostExpertStore allocation failed");
                }
                ram_pinned_ = false;
                std::fprintf(stderr,
                    "[MINIMAX-M2] WARNING: Tier-1 pinned host RAM allocation (%.2f GiB) failed; fell back to pageable RAM. "
                    "Set OPTC_MINIMAX_RAM_SLOTS lower to keep Tier-1 pinned.\n",
                    static_cast<double>(tier1_ram_.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0));
            }
        }

        // Lossless 2-Tier VRAM<->RAM Zipf swap (default ON via OPTC_M5_2TIER_ZIPF=1, =0 exact rollback!):
        // Swaps VRAM victims cleanly into freed Tier-1 RAM slots (0 NVMe faults, 0-ULP bit-exact!).
        const bool mirror_hot_in_ram = (tier1_ram_.capacity_slots() >= total_experts);
        const bool two_tier_zipf     = m5_2tier_zipf_enabled() &&
                                       (vram_slots_per_layer > 0) &&
                                       (vram_slots_per_layer < n_exp_) &&
                                       (tier1_ram_.capacity_slots() > 0);
        zipf_swaps_enabled_ = mirror_hot_in_ram || two_tier_zipf || (tier1_ram_.capacity_slots() < cold_needed);
        if (const char* v = std::getenv("OPTC_MINIMAX_ZIPF_SWAPS"); v && *v) {
            zipf_swaps_enabled_ = parse_env_bool_strict("OPTC_MINIMAX_ZIPF_SWAPS", v);
        }

        uint8_t* stage_4k = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(moe_layout_.slab_bytes)));
        if (!stage_4k) throw std::bad_alloc();
        struct StageGuard { uint8_t* p; ~StageGuard() { aligned_free_4k(p); } } stage_guard{stage_4k};

        int ram_loaded = 0;
        for (int ml = 0; ml < n_layers_; ++ml) {
            for (int e = 0; e < n_exp_; ++e) {
                if (e < vram_slots_per_layer) {
                    uint8_t* src_buf = stage_4k;
                    if (mirror_hot_in_ram) {
                        int t1_slot = -1;
                        uint8_t* dst = tier1_ram_.bind_or_alloc_slot(ml, e, &t1_slot);
                        if (dst != nullptr) {
                            src_buf = dst;
                            ++ram_loaded;
                        }
                    }
                    if (!tier2_nvme_.read_expert_sync(ml, e, src_buf, nullptr)) {
                        throw std::runtime_error("MinimaxM2Runner: failed to preload hot expert from OPMEv001");
                    }
                    if (!tier0_pool_.preload_expert_sync(ml, e, e, src_buf)) {
                        throw std::runtime_error("MinimaxM2Runner: preload_expert_sync failed");
                    }
                } else if (ram_loaded < tier1_ram_.capacity_slots()) {
                    int t1_slot = -1;
                    uint8_t* dst = tier1_ram_.bind_or_alloc_slot(ml, e, &t1_slot);
                    if (dst != nullptr) {
                        if (!tier2_nvme_.read_expert_sync(ml, e, dst, nullptr)) {
                            throw std::runtime_error("MinimaxM2Runner: failed to preload cold expert into Tier-1 RAM");
                        }
                        ++ram_loaded;
                    }
                }
            }
        }

        if (moe_shape_.quant_kind == SlabQuantKind::EXL3_MCG) {
            exl3_mcg_disp_.init(moe_shape_, moe_layout_, prefill_chunk_, cold_scratch_slots);
        } else if (moe_shape_.quant_kind == SlabQuantKind::EXL3_MUL1) {
            exl3_mul1_disp_.init(moe_shape_, moe_layout_, prefill_chunk_, cold_scratch_slots);
        } else {
            if (!mxfp4_runner_.allocate(moe_shape_, /*max_T=*/1)) {
                throw std::runtime_error("MinimaxM2Runner: TieredMoeLayerRunner allocate failed");
            }
            mxfp4_cpu_exec_ = std::make_unique<CpuColdMxfp4Executor>(/*num_threads=*/0);
            mxfp4_cold_strategy_ = ColdExecutionStrategy::PCIE_ASYNC_STREAM;
            if (const char* v = std::getenv("OPTC_MINIMAX_MXFP4_COLD"); v && std::string(v) == "cpu") {
                mxfp4_cold_strategy_ = ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2;
            }
        }
    }

    void run_dense_linear(
        const __nv_bfloat16* X, const DenseLinearW& W, __nv_bfloat16* Y,
        int T, int N, int K, bool x_already_fp8 = false)
    {
        if (W.fmt == DenseLinearFmt::EXL3_MCG) {
            ck_cuda(optc::exl3_mcg::gemm_bf16(
                X, W.trellis, W.suh, W.svh, Y, T, K, N, W.bits_x2,
                d_exl3_dense_ws_, exl3_dense_ws_bytes_, stream_), "exl3_mcg dense");
        } else if (W.fmt == DenseLinearFmt::EXL3_MUL1) {
            ck_cuda(optc::kernels::exl3::exl3_mul1_gemm<__nv_bfloat16, __nv_bfloat16>(
                X, W.trellis, W.suh, W.svh, Y, T, K, N, W.bits_x2,
                d_exl3_dense_ws_, exl3_dense_ws_bytes_, stream_), "exl3_mul1 dense");
        } else {
            if (T <= 16) {
                optc::shared_fp8_sampler::fp8_e4m3_gemm_decode(X, W.fp8, W.sc, Y, T, N, K, stream_);
            } else {
                optc::shared_fp8_sampler::fp8_e4m3_gemm_prefill(
                    X, W.fp8, W.sc, Y, T, N, K, stream_, d_x_fp8_, d_x_sc_, x_already_fp8);
            }
        }
    }

    void run_router(const __nv_bfloat16* x, const MinimaxLayerW& L, int T) {
        using namespace optc::minimax_m2;
        if (T <= 8) {
            minimax_router_dot_kernel<<<dim3(n_exp_, T), 128, 0, stream_>>>(
                x, L.router_w, d_rtr_logits_, T, H_, n_exp_);
        } else {
            const int n = T * H_;
            minimax_bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(x, d_rtr_f32_, n);
            const float alpha = 1.0f, beta = 0.0f;
            ck_cublas(cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                n_exp_, T, H_,
                &alpha,
                L.router_w, H_,
                d_rtr_f32_, H_,
                &beta,
                d_rtr_logits_, n_exp_), "minimax_router_sgemm");
        }
        minimax_router_topk_kernel<<<T, 32, 0, stream_>>>(
            d_rtr_logits_, L.expert_bias, d_top_idx_, d_top_w_, n_exp_, top_k_);
    }

    void run_layer(int li, int T, int pos_offset, bool use_dev_pos) {
        using namespace optc::minimax_m2;
        const auto& L  = layers_[static_cast<size_t>(li)];
        const auto& kv = kv_slices_[static_cast<size_t>(li)];
        const int32_t* d_pos_ptr = use_dev_pos ? (d_step_args_ + 1) : nullptr;

        // 1) Self-Attention (Pre-Norm + Full-Proj QK-Norm + Partial Neox RoPE + Causal GQA + Residual Add)
        minimax_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_, L.input_norm, d_norm_, H_, eps_);

        run_dense_linear(d_norm_, L.wq, d_Q_, T, n_q_ * D_,  H_, false);
        run_dense_linear(d_norm_, L.wk, d_K_, T, n_kv_ * D_, H_, (L.wq.fmt == DenseLinearFmt::FP8_E4M3));
        run_dense_linear(d_norm_, L.wv, d_V_, T, n_kv_ * D_, H_, (L.wq.fmt == DenseLinearFmt::FP8_E4M3));

        // CRITICAL MiniMax-M2 spec: full-projection QK-Norm BEFORE head reshape!
        minimax_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_Q_, L.q_norm, d_Q_, n_q_ * D_,  eps_);
        minimax_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_K_, L.k_norm, d_K_, n_kv_ * D_, eps_);

        // Always pass d_yarn_params_ to d128_rope_kv_store_kernel so native non-YaRN 64K-204.8K
        // RoPE uses exact precomputed FP64 inv_freq + FP64 phase reduction (active==0 => attn_scale=1.0).
        if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V4) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K4V4, false>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, nullptr, nullptr,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    /*is_ring=*/false, rotary_dim_, rope_theta_, eps_, d_yarn_params_);
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V2) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K4V2, false>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, nullptr, nullptr,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    /*is_ring=*/false, rotary_dim_, rope_theta_, eps_, d_yarn_params_);
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::DEFECT) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::DEFECT, false>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, nullptr, nullptr,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    /*is_ring=*/false, rotary_dim_, rope_theta_, eps_, d_yarn_params_);
        } else if (yarn_active_) {
            if (use_fp8_kv_) {
                optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K8V8, false>
                    <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                        d_Q_, d_K_, d_V_, nullptr, nullptr,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                        /*is_ring=*/false, rotary_dim_, rope_theta_, eps_, d_yarn_params_);
            } else {
                optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::BF16, false>
                    <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                        d_Q_, d_K_, d_V_, nullptr, nullptr,
                        kv.K, nullptr, kv.V, nullptr,
                        d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                        /*is_ring=*/false, rotary_dim_, rope_theta_, eps_, d_yarn_params_);
            }
        } else if (use_fp8_kv_) {
            minimax_partial_rope_kv_store_kernel<true><<<dim3(T, n_q_ + n_kv_), 64, 0, stream_>>>(
                d_Q_, d_K_, d_V_, kv.K, reinterpret_cast<float*>(kv.K_sc),
                kv.V, reinterpret_cast<float*>(kv.V_sc),
                d_pos_ptr, pos_offset, n_q_, n_kv_, rotary_dim_, rope_theta_);
        } else {
            minimax_partial_rope_kv_store_kernel<false><<<dim3(T, n_q_ + n_kv_), 64, 0, stream_>>>(
                d_Q_, d_K_, d_V_, kv.K, nullptr, kv.V, nullptr,
                d_pos_ptr, pos_offset, n_q_, n_kv_, rotary_dim_, rope_theta_);
        }

        const bool use_codec_verify_split =
            (T >= 2 && T <= kMaxVerifyTokens &&
             pos_offset >= optc::shared_gqa_d128::optc_gqa_verify_split_min_ctx() &&
             optc::shared_gqa_d128::optc_gqa_verify_split_enabled());
        if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V4) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V4>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V4>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::K4V4>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            }
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V2) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V2>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V2>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::K4V2>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            }
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::DEFECT) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::DEFECT>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::DEFECT>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::DEFECT>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, /*window_size=*/0, /*is_ring=*/false, stream_);
            }
        } else if (use_dev_pos && T == 1) {
            if (use_fp8_kv_) {
                launch_minimax_attn_decode_t1<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc),
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            } else {
                launch_minimax_attn_decode_t1<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            }
        } else if (T >= 2 && T <= kMaxVerifyTokens) {
            if (use_fp8_kv_) {
                launch_minimax_attn_verify<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc),
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            } else {
                launch_minimax_attn_verify<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            }
        } else {
            if (use_fp8_kv_) {
                launch_minimax_attn_prefill<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc), d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            } else {
                launch_minimax_attn_prefill<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, stream_);
            }
        }

        run_dense_linear(d_attn_out_, L.wo, d_sub_out_, T, H_, n_q_ * D_, false);
        const int n_th = T * H_;
        const int add_threads = ((n_th & 3) == 0) ? (n_th >> 2) : n_th;
        minimax_res_add_bf16_kernel<<<(add_threads + 255) / 256, 256, 0, stream_>>>(d_h_, d_sub_out_, n_th);

        // 2) Sparse MoE Block (Pre-Norm + Sigmoid Top-K Router + M5 Tiered Routed Experts + Residual Add)
        minimax_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_, L.post_attn_norm, d_norm_, H_, eps_);
        run_router(d_norm_, L, T);

        optc::tiered_moe::TieredMoeStepStats step_st{};
        const bool do_zipf = (T <= kMaxVerifyTokens) && zipf_swaps_enabled_;
        if (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MCG) {
            exl3_mcg_disp_.run_layer(
                li, T, d_norm_, d_top_idx_, nullptr, d_moe_slots_bf16_,
                tier0_pool_, tier1_ram_, tier2_nvme_.is_open() ? &tier2_nvme_ : nullptr,
                stream_, do_zipf, &step_st);
            minimax_moe_reduce_add_res_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_moe_slots_bf16_, d_top_w_, d_h_, H_, top_k_);
        } else if (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) {
            exl3_mul1_disp_.run_layer(
                li, T, d_norm_, d_top_idx_, nullptr, d_moe_slots_bf16_,
                tier0_pool_, tier1_ram_, tier2_nvme_.is_open() ? &tier2_nvme_ : nullptr,
                stream_, do_zipf, &step_st);
            minimax_moe_reduce_add_res_bf16_kernel<<<T, 256, 0, stream_>>>(
                d_moe_slots_bf16_, d_top_w_, d_h_, H_, top_k_);
        } else {
            const size_t n_slots = static_cast<size_t>(T * top_k_);
            if (h_mxfp4_idx_.size() < n_slots) h_mxfp4_idx_.resize(n_slots);
            if (h_mxfp4_w_.size() < n_slots)   h_mxfp4_w_.resize(n_slots);
            ck_cuda(cudaMemcpyAsync(h_mxfp4_idx_.data(), d_top_idx_, n_slots * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_), "D2H mxfp4 idx");
            ck_cuda(cudaMemcpyAsync(h_mxfp4_w_.data(), d_top_w_, n_slots * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_), "D2H mxfp4 w");
            ck_cuda(cudaStreamSynchronize(stream_), "sync mxfp4 router");
            for (int t = 0; t < T; ++t) {
                optc::tiered_moe::TieredMoeStepStats tok_st{};
                optc::kernels::tiered_moe::TieredMoeDispatchParams dp{};
                dp.layer              = li;
                dp.d_X                = d_norm_ + static_cast<size_t>(t) * H_;
                dp.T                  = 1;
                dp.topk_ids           = h_mxfp4_idx_.data() + static_cast<size_t>(t) * top_k_;
                dp.topk_wts           = h_mxfp4_w_.data() + static_cast<size_t>(t) * top_k_;
                dp.strategy           = mxfp4_cold_strategy_;
                dp.d_Y_out_f32        = d_moe_slots_f32_ + static_cast<size_t>(t) * H_;
                dp.st_compute         = stream_;
                dp.tier2_opt          = tier2_nvme_.is_open() ? &tier2_nvme_ : nullptr;
                dp.enable_async_swap  = do_zipf;
                dp.max_swaps_per_step = 2;
                dp.sync_end           = false;
                dp.out_stats          = &tok_st;
                if (!mxfp4_runner_.dispatch_layer(dp, tier0_pool_, tier1_ram_, *mxfp4_cpu_exec_)) {
                    throw std::runtime_error("MinimaxM2Runner: MXFP4 TieredMoeLayerRunner dispatch_layer failed");
                }
                step_st.hot_count   += tok_st.hot_count;
                step_st.cold_pcie   += tok_st.cold_pcie + tok_st.cold_cpu;
                step_st.nvme_faults += tok_st.nvme_faults;
            }
            minimax_moe_reduce_add_res_f32_kernel<<<T, 256, 0, stream_>>>(
                d_moe_slots_f32_, nullptr, d_h_, H_, 1);
        }
        total_hot_hits_     += static_cast<uint64_t>(step_st.hot_count);
        total_cold_streams_ += static_cast<uint64_t>(step_st.cold_pcie);
        total_nvme_faults_  += static_cast<uint64_t>(step_st.nvme_faults);
    }

    void run_lm_head(const __nv_bfloat16* h_in, int n_rows) {
        using namespace optc::minimax_m2;
        minimax_rmsnorm_kernel<<<n_rows, 256, 0, stream_>>>(h_in, w_final_norm_, d_norm_, H_, eps_);
        if (w_lm_head_.fmt == DenseLinearFmt::EXL3_MCG) {
            ck_cuda(optc::exl3_mcg::gemm_bf16_to_f32(
                d_norm_, w_lm_head_.trellis, w_lm_head_.suh, w_lm_head_.svh, d_logits_,
                n_rows, H_, V_, w_lm_head_.bits_x2, d_exl3_dense_ws_, exl3_dense_ws_bytes_, stream_),
                "exl3_mcg lm_head");
        } else if (w_lm_head_.fmt == DenseLinearFmt::EXL3_MUL1) {
            ck_cuda(optc::kernels::exl3::exl3_mul1_gemm<__nv_bfloat16, float>(
                d_norm_, w_lm_head_.trellis, w_lm_head_.suh, w_lm_head_.svh, d_logits_,
                n_rows, H_, V_, w_lm_head_.bits_x2, d_exl3_dense_ws_, exl3_dense_ws_bytes_, stream_),
                "exl3_mul1 lm_head");
        } else if (n_rows == 1) {
            minimax_lm_head_fp8_kernel<<<(V_ + 3) / 4, 128, 0, stream_>>>(
                d_norm_, w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_, H_);
        } else {
            minimax_lm_head_fp8_batch_kernel<<<dim3((V_ + 3) / 4, n_rows), 128, 0, stream_>>>(
                d_norm_, w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_, H_);
        }
    }

    void forward_chunk(const int32_t* host_toks, int T, int pos_offset, bool compute_logits) {
        using namespace optc::minimax_m2;
        const bool use_dev_pos = (T == 1);
        const int32_t* tok_dev = nullptr;
        if (use_dev_pos) {
            h_step_args_[0] = host_toks[0];
            h_step_args_[1] = static_cast<int32_t>(pos_offset);
            ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D step_args");
            tok_dev = d_step_args_;
        } else {
            ck_cuda(cudaMemcpyAsync(d_tok_ids_, host_toks, static_cast<size_t>(T) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D tok_ids");
            tok_dev = d_tok_ids_;
        }

        minimax_embed_kernel<<<T, 256, 0, stream_>>>(tok_dev, w_embed_, d_h_, H_);
        for (int li = 0; li < n_layers_; ++li) {
            run_layer(li, T, pos_offset, use_dev_pos);
        }
        if (compute_logits) {
            run_lm_head(d_h_ + static_cast<size_t>(T - 1) * H_, 1);
        }
    }

    // Multi-Token Verify Forward Path (`1 <= K <= 16`):
    // Runs ONE 62-layer pass on `h_tokens[0..K-1]` at positions `[pos_start..pos_start+K-1]`
    // and computes ALL `K` FP32 logit rows (`d_logits_[0..K*V-1]`) in one batch!
    void forward_verify_batch(const int32_t* h_tokens, int K, int pos_start) {
        using namespace optc::minimax_m2;
        if (K <= 0 || K > kMaxVerifyTokens) {
            throw std::invalid_argument("MinimaxM2Runner::forward_verify_batch: K must be in [1..16]");
        }
        const bool use_dev_pos = (K == 1);
        const int32_t* tok_dev = nullptr;
        if (use_dev_pos) {
            h_step_args_[0] = h_tokens[0];
            h_step_args_[1] = static_cast<int32_t>(pos_start);
            ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D step_args");
            tok_dev = d_step_args_;
        } else {
            ck_cuda(cudaMemcpyAsync(d_tok_ids_, h_tokens, static_cast<size_t>(K) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D verify tok_ids");
            tok_dev = d_tok_ids_;
        }

        minimax_embed_kernel<<<K, 256, 0, stream_>>>(tok_dev, w_embed_, d_h_, H_);
        for (int li = 0; li < n_layers_; ++li) {
            run_layer(li, K, pos_start, use_dev_pos);
        }
        run_lm_head(d_h_, K);
    }

    void sample_tokens_batch(
        const GenerateRequest& req, int T, int pos_first, uint64_t seed,
        bool use_penalties, int32_t* out_host)
    {
        if (req.temperature <= 0.0f || req.top_k == 1) {
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_, d_blk_val_, d_blk_idx_, d_out_tok_, T, V_, stream_);
        } else {
            for (int t = 0; t < T; ++t) {
                h_pos_ids_[t] = static_cast<int32_t>(pos_first + t);
            }
            ck_cuda(cudaMemcpyAsync(d_pos_ids_, h_pos_ids_, static_cast<size_t>(T) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D pos_ids");
            optc::shared_fp8_sampler::sample_radix_topk64(
                d_logits_, d_blk_val_, d_blk_idx_, d_pos_ids_, d_out_tok_,
                T, V_,
                (req.top_k > 0) ? req.top_k : 64,
                req.temperature, req.top_p, req.min_p, seed, stream_,
                use_penalties ? d_token_counts_ : nullptr,
                req.presence_penalty, req.frequency_penalty, req.repetition_penalty);
        }
        ck_cuda(cudaMemcpyAsync(h_out_tok_, d_out_tok_, static_cast<size_t>(T) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_), "D2H out_tok");
        ck_cuda(cudaStreamSynchronize(stream_), "sample sync");
        std::memcpy(out_host, h_out_tok_, static_cast<size_t>(T) * sizeof(int32_t));
    }

    // Geometry
    int   n_layers_   = 62;
    int   H_          = 3072;
    int   V_          = 200064;
    int   n_q_        = 48;
    int   n_kv_       = 8;
    int   D_          = 128;
    int   moe_I_      = 1536;
    int   n_exp_      = 256;
    int   top_k_      = 8;
    int   rotary_dim_ = 64;
    int   max_ctx_    = 32768;
    int   prefill_chunk_ = kDefaultPrefillChunk;
    float rope_theta_ = 5000000.0f;
    float eps_        = 1e-6f;
    optc::d128_kv::KvCodecKind    kv_codec_    = optc::d128_kv::KvCodecKind::K8V8;
    optc::d128_kv::YarnD128Config yarn_cfg_{};
    optc::d128_kv::YarnD128Params yarn_params_{};
    bool  yarn_active_ = false;
    bool  use_fp8_kv_ = true;
    bool  any_exl3_dense_ = false;
    bool  ram_pinned_ = false;
    bool  zipf_swaps_enabled_ = false;
    std::string tiered_opme_meta_;

    // CUDA & GPU slabs
    cudaStream_t   stream_              = nullptr;
    cublasHandle_t cublas_              = nullptr;
    void*          d_weights_slab_      = nullptr;
    void*          d_kv_slab_           = nullptr;
    size_t         kv_slab_bytes_       = 0;
    void*          d_scratch_slab_      = nullptr;
    size_t         scratch_slab_bytes_  = 0;
    void*          d_exl3_dense_ws_     = nullptr;
    size_t         exl3_dense_ws_bytes_ = 0;
    int32_t*       h_out_tok_           = nullptr;
    int32_t*       h_pos_ids_           = nullptr;
    int32_t*       h_step_args_         = nullptr;

    // Backbone weights
    const __nv_bfloat16*        w_embed_      = nullptr;
    const float*                w_final_norm_ = nullptr;
    DenseLinearW                w_lm_head_{};
    std::vector<MinimaxLayerW>  layers_;
    std::vector<MinimaxKvSlice> kv_slices_;

    // Scratch pointers
    __nv_bfloat16* d_h_              = nullptr;
    __nv_bfloat16* d_norm_           = nullptr;
    __nv_bfloat16* d_Q_              = nullptr;
    __nv_bfloat16* d_K_              = nullptr;
    __nv_bfloat16* d_V_              = nullptr;
    __nv_bfloat16* d_attn_out_       = nullptr;
    __nv_bfloat16* d_sub_out_        = nullptr;
    float*         d_rtr_f32_        = nullptr;
    float*         d_rtr_logits_     = nullptr;
    int32_t*       d_top_idx_        = nullptr;
    float*         d_top_w_          = nullptr;
    float*         d_moe_slots_f32_  = nullptr;
    __nv_bfloat16* d_moe_slots_bf16_ = nullptr;
    uint8_t*       d_x_fp8_          = nullptr;
    float*         d_x_sc_           = nullptr;
    float*         d_part_m_         = nullptr;
    float*         d_part_l_         = nullptr;
    float*         d_part_o_         = nullptr;
    optc::d128_kv::YarnD128Params* d_yarn_params_ = nullptr;
    float*         d_logits_         = nullptr;
    int32_t*       d_tok_ids_        = nullptr;
    int32_t*       d_pos_ids_        = nullptr;
    int32_t*       d_out_tok_        = nullptr;
    float*         d_blk_val_        = nullptr;
    int32_t*       d_blk_idx_        = nullptr;
    int32_t*       d_token_counts_   = nullptr;
    int32_t*       d_step_args_      = nullptr;

    // M5 Tiered-MoE Subsystem (EXL3_MCG / EXL3_MUL1 / MXFP4_G32)
    optc::tiered_moe::TieredMoeShape           moe_shape_{};
    optc::tiered_moe::ExpertSlotLayout         moe_layout_{};
    optc::tiered_moe::Tier0VramExpertPool      tier0_pool_;
    optc::tiered_moe::Tier1HostExpertStore     tier1_ram_;
    optc::tiered_moe::Tier2NvmeExpertStore     tier2_nvme_;
    optc::exl3_mcg::TieredExl3McgDispatcher    exl3_mcg_disp_;
    optc::afmoe::TieredExl3MoeDispatcher       exl3_mul1_disp_;
    optc::kernels::tiered_moe::TieredMoeLayerRunner mxfp4_runner_;
    std::unique_ptr<optc::tiered_moe::CpuColdMxfp4Executor> mxfp4_cpu_exec_;
    optc::tiered_moe::ColdExecutionStrategy    mxfp4_cold_strategy_ =
        optc::tiered_moe::ColdExecutionStrategy::PCIE_ASYNC_STREAM;

    uint64_t total_hot_hits_           = 0;
    uint64_t total_cold_streams_       = 0;
    uint64_t total_nvme_faults_        = 0;
    uint64_t total_prefill_zipf_swaps_ = 0;

    // Lever #5: SAM Suffix Automaton + N5 Zero-Sync Grammar-Collapsed Speculation
    GenericSamSpecConfig       spec_cfg_{};
    GenericSpecCumulativeStats spec_stats_{};
    SessionSam                 session_sam_;
    FsmVocabCache              fsm_vocab_cache_;
    FsmGpuMaskBuffer           fsm_mask_buf_;
    std::vector<int32_t>       runner_eos_ids_;

    std::vector<int32_t> h_mxfp4_idx_;
    std::vector<float>   h_mxfp4_w_;
    std::vector<int32_t> resident_tokens_;
    std::mutex           gen_mu_;
};

} // namespace

std::unique_ptr<IModelRunner> create_minimax_m2_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<MinimaxM2Runner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

void minimax_m2_debug_forward_verify_logits(
    IModelRunner& runner,
    const int32_t* h_tokens,
    int K,
    int pos_start,
    std::vector<float>& out_logits)
{
    auto* mm2 = dynamic_cast<MinimaxM2Runner*>(&runner);
    if (!mm2) {
        throw std::invalid_argument("minimax_m2_debug_forward_verify_logits: runner is not MinimaxM2Runner");
    }
    mm2->debug_forward_verify_logits(h_tokens, K, pos_start, out_logits);
}

PHYLOTIC_REGISTER_RUNNER(g_minimax_m2_runner_reg, RunnerDescriptor{
    kMinimaxM2ArchKey,
    "MiniMax-M2 Runner #7 (M5 Tiered-EXL3-MCG / EXL3-MUL1 / MXFP4)",
    {RequestedKvMode::K8v8, RequestedKvMode::Bf16, RequestedKvMode::K4v4, RequestedKvMode::K4v2, RequestedKvMode::Defect},
    "minimax_m2",
    "qwen4_bpe",
    /*supports_vision_section=*/false,
    &create_minimax_m2_runner,
});

bool minimax_m2_runner_registered() noexcept {
    return g_minimax_m2_runner_reg.registered &&
           RunnerRegistry::instance().contains(kMinimaxM2ArchKey);
}

} // namespace optc
