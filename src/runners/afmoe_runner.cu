// Phylotic Runner #6 — Arcee AFMoE (`AfmoeForCausalLM`) GPU Inference Runner (`src/runners/afmoe_runner.cu`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2) — 0 B stack/spills, clean RunnerBase subclass.
//
// Architecture (`afmoe`, e.g. Arcee Neo-Lite 206B-A4B & Trinity-Large):
//   - Dual-norm decoder blocks (`input_layernorm`, `post_attention_layernorm`,
//     `pre_mlp_layernorm`, `post_mlp_layernorm`), optional muP embedding scaling (`* sqrt(H)`).
//   - Hybrid GQA Attention: local `sliding_attention` (Q/K RMSNorm + neox RoPE + SWA ring KV)
//     and global `full_attention` (Q/K RMSNorm + pure NoPE + linear KV) with sigmoid output gate.
//   - Dense SwiGLU MLP on layers `[0 .. num_dense_layers-1]`, Sparse MoE on `[num_dense_layers .. L-1]`:
//     sigmoid top-K router (`E <= 512`, `expert_bias`, `route_norm`, `route_scale`), shared SwiGLU expert,
//     and M5 Tiered-MoE routed experts backed by `OPMEv001` (`v2` EXL3_MUL1 or `v1` MXFP4_G32):
//       * Path A (2-Tier VRAM + Pinned Host RAM EXL3): zero SSD paging, double-buffered async PCIe H2D
//         overlapped with hot VRAM compute + async verify/token-boundary Zipf promotion!
//       * Path B (All-VRAM): `slots_per_layer == E` zero-PCIe fast path for REAP-pruned checkpoints!
//       * Path C (3-Tier VRAM + RAM + NVMe IOCP): streams overflow experts from `OPMEv001` on disk!

#include "optc/afmoe_runner.hpp"
#include "optc/container.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/generic_sam_spec.hpp"
#include "optc/model_metadata.hpp"
#include "optc/session_sam.hpp"
#include "optc/tiered_moe_cache.hpp"

#include "afmoe_ops.cuh"
#include "shared_d128_kv_codecs.cuh"
#include "afmoe_tiered_moe.cuh"
#include "tiered_moe_dispatch.cuh"
#include "token_mask.cuh"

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
            std::string("AfmoeRunner CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline void ck_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("AfmoeRunner cuBLAS error in ") + what + ": code=" + std::to_string(static_cast<int>(st)));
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

inline bool json_opt_bool(const JsonVal& obj, const char* key, bool fallback) {
    if (const JsonVal* v = obj.get(key); v && v->kind == JsonVal::JBool) {
        return v->b;
    }
    return fallback;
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

struct Fp8LinearW {
    const uint8_t* fp8 = nullptr;
    const float*   sc  = nullptr;
};

struct AfmoeLayerW {
    bool is_local = true;  // sliding_attention => true (RoPE + SWA ring), full_attention => false (NoPE + linear)
    bool is_moe   = false; // layer_idx >= num_dense_layers
    int  moe_idx  = -1;    // 0 .. n_moe_layers - 1

    const float* input_norm     = nullptr;
    const float* post_attn_norm = nullptr;
    const float* pre_mlp_norm   = nullptr;
    const float* post_mlp_norm  = nullptr;
    const float* q_norm         = nullptr;
    const float* k_norm         = nullptr;

    Fp8LinearW wq, wk, wv, wo, wgate;

    // Dense MLP (when !is_moe) or Shared Expert (when is_moe)
    Fp8LinearW mlp_gate, mlp_up, mlp_down;

    // Router (when is_moe)
    const float* router_w    = nullptr; // [E, H] FP32
    const float* expert_bias = nullptr; // [E] FP32
};

struct AfmoeKvSlice {
    bool   is_local = true;
    int    cap      = 128;
    void*  K        = nullptr;
    void*  K_sc     = nullptr; // float* (K8V8/K4V4), __half* (DEFECT), or nullptr (BF16)
    void*  V        = nullptr;
    void*  V_sc     = nullptr;
};

inline optc::d128_kv::YarnD128Config parse_afmoe_yarn_config(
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
    const int default_orig = (sh.max_context_tokens > 0) ? sh.max_context_tokens : 131072;
    return optc::d128_kv::resolve_yarn_env_overrides(cfg, default_orig);
}

RunnerInitParams make_afmoe_init_params(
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
        p.parsed_meta.shape.hidden_size = 1920;
    }
    p.arch_key                = kAfmoeArchKey;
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
        "OPTC_AFMOE_SAM", "OPTC_AFMOE_SAM_MAX_K", "OPTC_AFMOE_SAM_MIN_MATCH",
        "OPTC_AFMOE_N5", "OPTC_AFMOE_N5_MAX_K",
        /*default_sam_max_k=*/8, /*default_sam_min_match=*/3);
    p.drafter_label           = sc.drafter_label();
    p.prefix_chunk_tokens     = 1;
    p.default_prefix_ram_mb   = 256;
    p.model_file_size_bytes   = file_size_or_zero(cfg.model_path);
    return p;
}

class AfmoeRunner final : public RunnerBase {
public:
    static constexpr int kMaxChunk        = 512;
    static constexpr int kMaxVerifyTokens = kGenericMaxVerifyTokens;

    AfmoeRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta)
        : RunnerBase(make_afmoe_init_params(
              cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta))
    {
      try {
        const auto t_boot0 = std::chrono::steady_clock::now();
        spec_cfg_ = resolve_generic_sam_spec_config(
            cfg_,
            "OPTC_AFMOE_SAM", "OPTC_AFMOE_SAM_MAX_K", "OPTC_AFMOE_SAM_MIN_MATCH",
            "OPTC_AFMOE_N5", "OPTC_AFMOE_N5_MAX_K",
            /*default_sam_max_k=*/8, /*default_sam_min_match=*/3);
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
        switch (active_kv_mode_) {
            case RequestedKvMode::Bf16:   kv_codec_ = optc::d128_kv::KvCodecKind::BF16;   break;
            case RequestedKvMode::K4v4:   kv_codec_ = optc::d128_kv::KvCodecKind::K4V4;   break;
            case RequestedKvMode::K4v2:   kv_codec_ = optc::d128_kv::KvCodecKind::K4V2;   break;
            case RequestedKvMode::Defect: kv_codec_ = optc::d128_kv::KvCodecKind::DEFECT; break;
            case RequestedKvMode::K8v8:
            default:                      kv_codec_ = optc::d128_kv::KvCodecKind::K8V8;   break;
        }
        use_fp8_kv_ = (kv_codec_ == optc::d128_kv::KvCodecKind::K8V8);

        ck_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        ck_cublas(cublasCreate(&cublas_), "cublasCreate");
        ck_cublas(cublasSetStream(cublas_, stream_), "cublasSetStream");

        // 1) Open backbone .jane container & parse AFMoE geometry from validated `parsed_meta.shape`
        //    plus RFC 8259 root JSON for AFMoE-specific scalars (no raw substring scans!)
        OptcReader rd(cfg_.model_path);
        const std::string& mjson = rd.metadata_json();
        JsonVal mroot{};
        if (!parse_json_root_public(mjson, mroot) || mroot.kind != JsonVal::JObj) {
            throw std::runtime_error("AfmoeRunner: invalid JSON metadata in .jane container");
        }
        const auto& sh  = parsed_meta.shape;
        n_layers_       = sh.n_layers;
        H_              = sh.hidden_size;
        V_              = sh.vocab_size;
        n_q_            = sh.qsa_q_heads;
        n_kv_           = sh.qsa_kv_heads;
        D_              = sh.qsa_head_dim;
        dense_I_        = (sh.dense_intermediate > 0) ? sh.dense_intermediate : json_opt_int(mroot, "intermediate_size", 7680);
        moe_I_          = (sh.moe_intermediate > 0) ? sh.moe_intermediate : json_opt_int(mroot, "moe_intermediate_size", 1920);
        shared_I_       = std::max(0, sh.shared_intermediate);
        n_exp_          = sh.n_experts;
        swa_win_        = (sh.swa_window > 0) ? sh.swa_window : json_opt_int(mroot, "sliding_window", 128);
        eps_            = (sh.rms_norm_eps > 0.0f) ? sh.rms_norm_eps : json_opt_float(mroot, "rms_norm_eps", 1e-5f);
        route_scale_    = (sh.moe_routed_scale > 0.0f) ? sh.moe_routed_scale : json_opt_float(mroot, "route_scale", 2.448f);
        // Derive `n_dense_layers_` & `top_k_` from validated `layer_ffn_types`/`layer_top_k` with root JSON fallback
        int derived_dense = 0;
        int derived_topk  = 0;
        for (int li = 0; li < n_layers_; ++li) {
            if (sh.layer_ffn_types[li] == LayerFfnType::DENSE) {
                ++derived_dense;
            } else if (derived_topk == 0 && sh.layer_top_k[li] > 0) {
                derived_topk = sh.layer_top_k[li];
            }
        }
        n_dense_layers_ = json_opt_int(mroot, "num_dense_layers", derived_dense);
        top_k_          = (derived_topk > 0) ? derived_topk : json_opt_int(mroot, "num_experts_per_tok", 4);
        n_shared_       = json_opt_int(mroot, "num_shared_experts", (moe_I_ > 0 && shared_I_ > 0) ? (shared_I_ / moe_I_) : 0);
        global_every_   = json_opt_int(mroot, "global_attn_every_n_layers", 8);
        // Match HuggingFace AfmoeConfig defaults (`mup_enabled=false`, `route_norm=true`)
        mup_enabled_    = json_opt_bool(mroot, "mup_enabled", false);
        route_norm_     = json_opt_bool(mroot, "route_norm", true);
        // Prefer explicit root/model_shape `rope_theta`; avoid silently falling back to Qwen4's 1e6 default
        rope_theta_     = json_opt_float(mroot, "rope_theta", (sh.rope_theta > 0.0f) ? sh.rope_theta : 10000.0f);
        embed_scale_    = mup_enabled_ ? std::sqrt(static_cast<float>(H_)) : 1.0f;

        if (n_layers_ <= 0 || n_layers_ > kMaxLayers || n_dense_layers_ < 0 || n_dense_layers_ > n_layers_ ||
            H_ <= 0 || (H_ % 64) != 0 || D_ != 128 || n_q_ <= 0 || n_kv_ <= 0 || (n_q_ % n_kv_) != 0 ||
            V_ <= 0 || swa_win_ <= 0 || global_every_ <= 0 ||
            n_exp_ <= 0 || n_exp_ > 512 || top_k_ <= 0 || top_k_ > 16 || top_k_ > n_exp_ ||
            dense_I_ <= 0 || (dense_I_ % 64) != 0 || moe_I_ <= 0 || (moe_I_ % 32) != 0) {
            throw std::runtime_error("AfmoeRunner: invalid AFMoE geometry in .jane metadata");
        }
        n_moe_layers_ = n_layers_ - n_dense_layers_;
        max_ctx_      = std::max(256, info_.max_context);

        // Configure HF-Exact YaRN RoPE scaling for AFMoE SWA layers (`rotary_dim=128`; Global layers are NoPE!)
        yarn_cfg_    = parse_afmoe_yarn_config(mroot, sh);
        yarn_params_ = optc::d128_kv::compute_yarn_d128_params(
            rope_theta_, D_, yarn_cfg_.factor, yarn_cfg_.orig_max_pos,
            yarn_cfg_.beta_fast, yarn_cfg_.beta_slow, yarn_cfg_.mscale, yarn_cfg_.mscale_all_dim);
        yarn_active_ = (yarn_params_.active != 0);

        // 2) Bulk-upload backbone .jane tensors into a single 256B-aligned VRAM slab
        std::unordered_map<std::string, size_t> offsets;
        offsets.reserve(rd.entries().size() * 2);
        size_t w_slab_bytes = 0;
        for (const auto& e : rd.entries()) {
            w_slab_bytes = align256(w_slab_bytes);
            offsets[std::string(e.name)] = w_slab_bytes;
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
            j.d_dst       = static_cast<uint8_t*>(d_weights_slab_) + offsets.at(std::string(e.name));
            j.fnv1a_64    = e.fnv1a_64;
            j.name        = std::string(e.name);
            jobs.push_back(std::move(j));
        }
        const auto up_stats = OptcCudaBulkUploader::upload_all(rd, std::move(jobs), /*verify_checksum=*/false, stream_);

        auto ptr_of = [&](const std::string& name) -> const void* {
            auto it = offsets.find(name);
            if (it == offsets.end()) {
                throw std::runtime_error("AfmoeRunner: missing required tensor '" + name + "' in .jane");
            }
            return static_cast<const uint8_t*>(d_weights_slab_) + it->second;
        };

        // 3) Bind top-level & per-layer backbone weights
        w_embed_       = static_cast<const __nv_bfloat16*>(ptr_of("embed.weight"));
        w_final_norm_  = static_cast<const float*>(ptr_of("norm.weight"));
        w_lm_head_.fp8 = static_cast<const uint8_t*>(ptr_of("lm_head.fp8"));
        w_lm_head_.sc  = static_cast<const float*>(ptr_of("lm_head.sc"));

        layers_.resize(static_cast<size_t>(n_layers_));
        int moe_cursor = 0;
        for (int li = 0; li < n_layers_; ++li) {
            auto& L = layers_[static_cast<size_t>(li)];
            const std::string op = "layers." + std::to_string(li);
            // Match shape.layer_types when parsed from v2 metadata, else cadence `((li+1) % global_every == 0)`
            if (li < parsed_meta.shape.n_layers) {
                L.is_local = (parsed_meta.shape.layer_types[li] == LayerType::SWA);
            } else {
                L.is_local = (((li + 1) % global_every_) != 0);
            }
            L.is_moe = (li >= n_dense_layers_);
            if (L.is_moe) L.moe_idx = moe_cursor++;

            L.input_norm     = static_cast<const float*>(ptr_of(op + ".input_norm"));
            L.post_attn_norm = static_cast<const float*>(ptr_of(op + ".post_attn_norm"));
            L.pre_mlp_norm   = static_cast<const float*>(ptr_of(op + ".pre_mlp_norm"));
            L.post_mlp_norm  = static_cast<const float*>(ptr_of(op + ".post_mlp_norm"));
            L.q_norm         = static_cast<const float*>(ptr_of(op + ".attn.q_norm"));
            L.k_norm         = static_cast<const float*>(ptr_of(op + ".attn.k_norm"));

            auto bind_fp8 = [&](const std::string& p, Fp8LinearW& dst) {
                dst.fp8 = static_cast<const uint8_t*>(ptr_of(p + ".fp8"));
                dst.sc  = static_cast<const float*>(ptr_of(p + ".sc"));
            };
            bind_fp8(op + ".attn.wq",   L.wq);
            bind_fp8(op + ".attn.wk",   L.wk);
            bind_fp8(op + ".attn.wv",   L.wv);
            bind_fp8(op + ".attn.wo",   L.wo);
            bind_fp8(op + ".attn.gate", L.wgate);

            if (!L.is_moe) {
                bind_fp8(op + ".mlp.gate", L.mlp_gate);
                bind_fp8(op + ".mlp.up",   L.mlp_up);
                bind_fp8(op + ".mlp.down", L.mlp_down);
            } else {
                if (shared_I_ > 0) {
                    bind_fp8(op + ".mlp.shared.gate", L.mlp_gate);
                    bind_fp8(op + ".mlp.shared.up",   L.mlp_up);
                    bind_fp8(op + ".mlp.shared.down", L.mlp_down);
                }
                L.router_w    = static_cast<const float*>(ptr_of(op + ".mlp.router_w"));
                L.expert_bias = static_cast<const float*>(ptr_of(op + ".mlp.expert_bias"));
            }
        }

        // 4) Allocate KV cache & activation scratch FIRST so we know exact free VRAM for Tier-0 hot experts!
        allocate_kv_slab();
        allocate_scratch_slab();

        // 5) Open companion `OPMEv001` routed expert pack (Path A EXL3 2-Tier / Path B All-VRAM / Path C MXFP4 3-Tier)
        if (n_moe_layers_ > 0) {
            init_tiered_moe_experts();
        }

        const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        char yarn_tag[48] = "";
        if (yarn_active_) {
            std::snprintf(yarn_tag, sizeof(yarn_tag), " yarn=%.2fx", yarn_cfg_.factor);
        }
        std::fprintf(stderr,
            "[AFMOE] Loaded %s (%zu backbone tensors %.2f GiB, KV %.2f GiB [%s max_ctx=%d%s], "
            "%dL [%d dense + %d MoE %dE top-%d], M5 %s [hot=%d/%d/L VRAM %.2f GiB, "
            "ram=%d slots %.2f GiB (pinned=%d/%d %.2f GiB, chunks=%d), nvme=%d, zipf=%d]) "
            "in %.2fs | VRAM %.2f / %.2f GiB\n",
            info_.model_id.c_str(),
            up_stats.tensor_count,
            static_cast<double>(w_slab_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(kv_slab_bytes_) / (1024.0 * 1024.0 * 1024.0),
            kv_mode_name(active_kv_mode_),
            max_ctx_,
            yarn_tag,
            n_layers_, n_dense_layers_, n_moe_layers_, n_exp_, top_k_,
            (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) ? "EXL3" : "MXFP4",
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

    ~AfmoeRunner() override {
        release_resources();
    }

    void release_resources() noexcept {
        if (stream_) (void)cudaStreamSynchronize(stream_);
        fsm_mask_buf_.release();
        exl3_disp_.release();
        mxfp4_runner_.release();
        mxfp4_cpu_exec_.reset();
        tier0_pool_.release();
        tier1_ram_.release();
        tier2_nvme_.close();
        if (cublas_) { (void)cublasDestroy(cublas_); cublas_ = nullptr; }
        if (h_out_tok_) { (void)cudaFreeHost(h_out_tok_); h_out_tok_ = nullptr; }
        if (h_pos_ids_) { (void)cudaFreeHost(h_pos_ids_); h_pos_ids_ = nullptr; }
        if (h_step_args_) { (void)cudaFreeHost(h_step_args_); h_step_args_ = nullptr; }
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
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"supports_vision\":false,"
            "\"moe_quant\":\"%s\",\"moe_bits_x2\":%d,\"m5_hot_slots_per_layer\":%d,\"m5_num_experts\":%d,"
            "\"m5_ram_slots\":%d,\"m5_ram_pinned_slots\":%d,\"m5_ram_pinned_gib\":%.2f,"
            "\"m5_hot_hits\":%llu,\"m5_cold_streams\":%llu,\"m5_nvme_faults\":%llu,"
            "\"m5_zipf_swaps\":%llu,\"m5_bidir_swaps\":%llu,\"yarn_factor\":%.3f,"
            "\"sam_enabled\":%s,\"sam_max_k\":%d,\"sam_min_match\":%d,\"n5_enabled\":%s,"
            "\"spec_rounds\":%llu,\"sam_rounds\":%llu,\"n5_rounds\":%llu,"
            "\"spec_drafted\":%llu,\"spec_accepted\":%llu,\"mean_accept\":%.3f",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            info_.max_context,
            used_mib, total_mib,
            (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) ? "exl3_mul1" : "mxfp4_g32",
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
            yarn_active_ ? yarn_cfg_.factor : 1.0f,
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
                "AfmoeRunner: prompt length " + std::to_string(prompt_len) +
                " meets/exceeds max_ctx=" + std::to_string(max_ctx_));
        }
        for (int i = 0; i < prompt_len; ++i) {
            if (prompt_ids[i] < 0 || prompt_ids[i] >= V_) {
                throw std::invalid_argument(
                    "AfmoeRunner: prompt token ID out of range [0, " + std::to_string(V_) + ")");
            }
        }

        // Exact multi-turn Longest-Common-Prefix (LCP) KV reuse!
        // For Global NoPE layers, any prefix `[0..lcp-1]` is causally intact.
        // For SWA layers with ring capacity `swa_win_ + kMaxChunk`, positions `[lcp - swa_win_ .. lcp - 1]`
        // are guaranteed un-overwritten iff `(resident_len - lcp) <= kMaxChunk`!
        int cached_n = 0;
        if (!resident_tokens_.empty()) {
            const int res_len = static_cast<int>(resident_tokens_.size());
            const int max_lcp = std::min(res_len, prompt_len - 1);
            int lcp = 0;
            while (lcp < max_lcp && resident_tokens_[static_cast<size_t>(lcp)] == prompt_ids[static_cast<size_t>(lcp)]) {
                ++lcp;
            }
            if (lcp > 0 && (res_len - lcp) <= kMaxChunk) {
                cached_n = lcp;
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

        // Prefill prompt in chunks of kMaxChunk
        const auto t_pf0 = std::chrono::steady_clock::now();
        int pos = cached_n;
        while (pos < prompt_len) {
            const int chunk = std::min(kMaxChunk, prompt_len - pos);
            const bool is_last = (pos + chunk == prompt_len);
            forward_chunk(prompt_ids.data() + pos, chunk, pos, /*compute_logits=*/is_last);
            pos += chunk;
        }
        ck_cuda(cudaStreamSynchronize(stream_), "prefill sync");
        // Lever #2: Prefill-tracked Zipf bulk promotion so decode immediately starts ~75-85% hot!
        if (zipf_swaps_enabled_ && (prompt_len - cached_n) > 1) {
            (void)optc::tiered_moe::promote_prefill_hot_experts(
                n_moe_layers_, tier0_pool_, tier1_ram_, stream_, /*max_swaps_per_layer=*/32);
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        resident_tokens_.assign(prompt_ids.begin(), prompt_ids.end());

        const auto& req = ctx.request;
        std::unique_ptr<JsonSchemaFsm> solo_fsm;
        if (req.response_format.active()) {
            std::string fsm_err;
            solo_fsm = create_configured_fsm(
                req.response_format, *tok_, fsm_vocab_cache_, kAfmoeArchKey,
                req.enable_thinking, req.use_raw_prompt, &fsm_err, &runner_eos_ids_);
            if (!solo_fsm) {
                throw std::invalid_argument(
                    "AfmoeRunner: invalid response_format: " + fsm_err);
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

            const int K = prop.k_draft;
            const int T = K + 1;
            batch_toks[0] = cur_tok;
            for (int i = 0; i < K; ++i) {
                batch_toks[static_cast<size_t>(1 + i)] = prop.draft_tokens[static_cast<size_t>(i)];
            }

            forward_verify_batch(batch_toks.data(), T, pos);
            if (solo_fsm) {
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
        if (const char* env_p = std::getenv("OPTC_AFMOE_OPME_PATH"); env_p && *env_p) {
            return std::string(env_p);
        }
        std::filesystem::path mp(cfg_.model_path);
        std::filesystem::path sib = mp;
        sib.replace_extension(".opme");
        if (std::filesystem::exists(sib)) return sib.string();
        std::filesystem::path alt = mp.parent_path() / (mp.stem().string() + "-experts.opme");
        if (std::filesystem::exists(alt)) return alt.string();
        throw std::runtime_error(
            "AfmoeRunner: could not find companion .opme expert pack (expected '" +
            sib.string() + "' or --section moe_pack=<path> or OPTC_AFMOE_OPME_PATH)");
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
            kv.is_local = layers_[static_cast<size_t>(li)].is_local;
            // Ring capacity >= swa_win + kMaxChunk guarantees zero slot collisions across an entire prefill chunk
            kv.cap      = kv.is_local ? (swa_win_ + kMaxChunk) : max_ctx_;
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
                "AfmoeRunner: requested KV cache (" +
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

    void allocate_scratch_slab() {
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            off = align256(off);
            const size_t p = off;
            off += bytes;
            return p;
        };
        const size_t T = static_cast<size_t>(kMaxChunk);
        const size_t max_mlp_i = static_cast<size_t>(std::max(dense_I_, std::max(shared_I_, moe_I_)));

        const size_t o_h          = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_norm       = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_Q          = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_K          = reserve(T * static_cast<size_t>(n_kv_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_V          = reserve(T * static_cast<size_t>(n_kv_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_gate       = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_attn_out   = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16));
        const size_t o_sub_out    = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_mlp_g      = reserve(T * max_mlp_i * sizeof(__nv_bfloat16));
        const size_t o_mlp_u      = reserve(T * max_mlp_i * sizeof(__nv_bfloat16));
        const size_t o_shared_out = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_rtr_f32    = reserve(T * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_rtr_log    = reserve(T * static_cast<size_t>(n_exp_) * sizeof(float));
        const size_t o_top_idx    = reserve(T * static_cast<size_t>(top_k_) * sizeof(int32_t));
        const size_t o_top_w      = reserve(T * static_cast<size_t>(top_k_) * sizeof(float));
        const size_t o_moe_slots  = reserve(T * static_cast<size_t>(top_k_) * static_cast<size_t>(H_) * sizeof(float)); // enough for BF16 or FP32
        const size_t o_x_fp8      = reserve(T * static_cast<size_t>(std::max(H_, std::max(n_q_ * D_, static_cast<int>(max_mlp_i)))));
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

        ck_cuda(cudaMalloc(&d_scratch_slab_, align256(off)), "cudaMalloc(scratch)");
        uint8_t* p = static_cast<uint8_t*>(d_scratch_slab_);

        d_h_            = reinterpret_cast<__nv_bfloat16*>(p + o_h);
        d_norm_         = reinterpret_cast<__nv_bfloat16*>(p + o_norm);
        d_Q_            = reinterpret_cast<__nv_bfloat16*>(p + o_Q);
        d_K_            = reinterpret_cast<__nv_bfloat16*>(p + o_K);
        d_V_            = reinterpret_cast<__nv_bfloat16*>(p + o_V);
        d_gate_         = reinterpret_cast<__nv_bfloat16*>(p + o_gate);
        d_attn_out_     = reinterpret_cast<__nv_bfloat16*>(p + o_attn_out);
        d_sub_out_      = reinterpret_cast<__nv_bfloat16*>(p + o_sub_out);
        d_mlp_g_        = reinterpret_cast<__nv_bfloat16*>(p + o_mlp_g);
        d_mlp_u_        = reinterpret_cast<__nv_bfloat16*>(p + o_mlp_u);
        d_shared_out_   = reinterpret_cast<__nv_bfloat16*>(p + o_shared_out);
        d_rtr_f32_      = reinterpret_cast<float*>(p + o_rtr_f32);
        d_rtr_logits_   = reinterpret_cast<float*>(p + o_rtr_log);
        d_top_idx_      = reinterpret_cast<int32_t*>(p + o_top_idx);
        d_top_w_        = reinterpret_cast<float*>(p + o_top_w);
        d_moe_slots_f32_ = reinterpret_cast<float*>(p + o_moe_slots);
        d_moe_slots_bf16_ = reinterpret_cast<__nv_bfloat16*>(p + o_moe_slots);
        d_x_fp8_        = p + o_x_fp8;
        d_x_sc_         = reinterpret_cast<float*>(p + o_x_sc);
        d_part_m_       = reinterpret_cast<float*>(p + o_part_m);
        d_part_l_       = reinterpret_cast<float*>(p + o_part_l);
        d_part_o_       = reinterpret_cast<float*>(p + o_part_o);
        d_yarn_params_  = reinterpret_cast<optc::d128_kv::YarnD128Params*>(p + o_yarn);
        ck_cuda(cudaMemcpyAsync(d_yarn_params_, &yarn_params_, sizeof(yarn_params_),
                                cudaMemcpyHostToDevice, stream_), "H2D yarn_params");
        d_logits_       = reinterpret_cast<float*>(p + o_logits);
        d_tok_ids_      = reinterpret_cast<int32_t*>(p + o_tok_ids);
        d_pos_ids_      = reinterpret_cast<int32_t*>(p + o_pos_ids);
        d_out_tok_      = reinterpret_cast<int32_t*>(p + o_out_tok);
        d_blk_val_      = reinterpret_cast<float*>(p + o_blk_val);
        d_blk_idx_      = reinterpret_cast<int32_t*>(p + o_blk_idx);
        d_token_counts_ = reinterpret_cast<int32_t*>(p + o_tok_counts);
        d_step_args_    = reinterpret_cast<int32_t*>(p + o_step_args);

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
            throw std::runtime_error("AfmoeRunner: failed to open OPMEv001 expert pack '" + opme_path + "'");
        }
        const auto& hdr = tier2_nvme_.header();
        moe_shape_.num_layers   = n_moe_layers_;
        moe_shape_.num_experts  = n_exp_;
        moe_shape_.top_k        = top_k_;
        moe_shape_.hidden_dim   = H_;
        moe_shape_.inter_dim    = moe_I_;
        moe_shape_.act          = MoeActivationKind::SWIGLU;
        moe_shape_.quant_kind   = static_cast<SlabQuantKind>(hdr.quant_kind);
        moe_shape_.exl3_bits_x2 = static_cast<int>(hdr.exl3_bits_x2);

        if (!moe_shape_.valid()) {
            throw std::runtime_error("AfmoeRunner: OPMEv001 header incompatible with AFMoE geometry");
        }
        moe_layout_ = ExpertSlotLayout::compute(moe_shape_);
        if (!tier2_nvme_.matches_shape(moe_shape_, moe_layout_)) {
            throw std::runtime_error("AfmoeRunner: OPMEv001 geometry/slab mismatch with backbone .jane");
        }

        // Compute VRAM hot-slot budget (default: auto-fit leaving >= 1.5 GiB headroom for workspace & CUDA runtime)
        size_t free_b = 0, total_b = 0;
        ck_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int cold_scratch_slots = 32; // 2x16 ping-pong cold scratch slots
        const size_t reserve_vram = (1536ULL << 20) +
            static_cast<size_t>(cold_scratch_slots) * static_cast<size_t>(moe_layout_.slab_bytes);
        const size_t usable_vram = (free_b > reserve_vram) ? (free_b - reserve_vram) : 0ULL;
        const size_t per_slot_all_layers = static_cast<size_t>(n_moe_layers_) * static_cast<size_t>(moe_layout_.slab_bytes);

        int vram_slots_per_layer = (per_slot_all_layers > 0)
            ? static_cast<int>(std::min<size_t>(static_cast<size_t>(n_exp_), usable_vram / per_slot_all_layers))
            : 0;
        if (const char* v = std::getenv("OPTC_AFMOE_VRAM_SLOTS"); v && *v) {
            vram_slots_per_layer = std::clamp(std::atoi(v), 0, n_exp_);
        }

        // Allocate Tier-0 VRAM Hot Pool + Cold Scratch Ring
        if (!tier0_pool_.allocate(moe_shape_, moe_layout_, vram_slots_per_layer, cold_scratch_slots, /*allocate_gpu=*/true)) {
            throw std::runtime_error("AfmoeRunner: Tier0VramExpertPool allocation failed");
        }

        // Allocate Tier-1 Pinned Host RAM Store (Path A default: hold ALL remaining cold experts in pinned RAM!)
        const int total_experts = n_moe_layers_ * n_exp_;
        const int cold_needed   = total_experts - (n_moe_layers_ * vram_slots_per_layer);
        int ram_slots = std::max(cold_needed, std::min(total_experts, 64));
        if (const char* v = std::getenv("OPTC_AFMOE_RAM_SLOTS"); v && *v) {
            ram_slots = std::max(top_k_, std::atoi(v));
        }
        // Cap automatic pinned RAM allocation to <= 26 GiB (falls back smoothly to Tier-2 NVMe paging on overflow!)
        const size_t max_auto_ram_bytes = 26ULL << 30;
        const int max_auto_slots = std::max(32, static_cast<int>(max_auto_ram_bytes / static_cast<size_t>(moe_layout_.slab_bytes)));
        if (std::getenv("OPTC_AFMOE_RAM_SLOTS") == nullptr) {
            ram_slots = std::min(ram_slots, max_auto_slots);
        }
        ram_slots = std::min(ram_slots, total_experts);
        bool use_cuda_pinned = true;
        if (const char* v = std::getenv("OPTC_AFMOE_RAM_PINNED"); v && std::string(v) == "0") {
            use_cuda_pinned = false;
        }
        if (ram_slots > 0) {
            if (tier1_ram_.allocate(moe_shape_, moe_layout_, ram_slots, use_cuda_pinned)) {
                if (use_cuda_pinned && !tier1_ram_.is_fully_pinned()) {
                    std::fprintf(stderr,
                        "[AFMOE] INFO: Tier-1 chunked pinned RAM pinned %d/%d slots (%.2f / %.2f GiB across %d chunks); "
                        "remaining overflow slots use 4 KiB-aligned pageable RAM.\n",
                        tier1_ram_.cuda_pinned_slots(), tier1_ram_.capacity_slots(),
                        static_cast<double>(tier1_ram_.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(tier1_ram_.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        tier1_ram_.num_chunks());
                }
            } else {
                // Fallback cleanly to pageable 4 KiB-aligned RAM if pinned allocation exceeds OS limit
                if (!tier1_ram_.allocate(moe_shape_, moe_layout_, ram_slots, false)) {
                    throw std::runtime_error("AfmoeRunner: Tier1HostExpertStore allocation failed");
                }
            }
        }

        // Preload initial hot experts `[0 .. vram_slots_per_layer-1]` into Tier-0 VRAM.
        // Enable lossless 2-Tier VRAM<->RAM Zipf swap when OPTC_M5_2TIER_ZIPF=1 (default ON, =0 exact rollback).
        const bool mirror_hot_in_ram = (tier1_ram_.capacity_slots() >= total_experts);
        const bool two_tier_zipf     = m5_2tier_zipf_enabled() &&
                                       (vram_slots_per_layer > 0) &&
                                       (vram_slots_per_layer < n_exp_) &&
                                       (tier1_ram_.capacity_slots() > 0);
        zipf_swaps_enabled_ = mirror_hot_in_ram || two_tier_zipf || (tier1_ram_.capacity_slots() < cold_needed);
        zipf_swaps_enabled_ = parse_m5_env_flag("OPTC_AFMOE_ZIPF_SWAPS", zipf_swaps_enabled_);
        uint8_t* stage_4k = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(moe_layout_.slab_bytes)));
        if (!stage_4k) throw std::bad_alloc();
        struct StageGuard { uint8_t* p; ~StageGuard() { aligned_free_4k(p); } } stage_guard{stage_4k};

        int ram_loaded = 0;
        for (int ml = 0; ml < n_moe_layers_; ++ml) {
            for (int e = 0; e < n_exp_; ++e) {
                const bool go_vram = (e < vram_slots_per_layer);
                if (go_vram) {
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
                        throw std::runtime_error("AfmoeRunner: failed to preload hot expert from OPMEv001");
                    }
                    if (!tier0_pool_.preload_expert_sync(ml, e, e, src_buf)) {
                        throw std::runtime_error("AfmoeRunner: preload_expert_sync failed");
                    }
                } else if (ram_loaded < tier1_ram_.capacity_slots()) {
                    int t1_slot = -1;
                    uint8_t* dst = tier1_ram_.bind_or_alloc_slot(ml, e, &t1_slot);
                    if (dst != nullptr) {
                        if (!tier2_nvme_.read_expert_sync(ml, e, dst, nullptr)) {
                            throw std::runtime_error("AfmoeRunner: failed to preload cold expert into Tier-1 RAM");
                        }
                        ++ram_loaded;
                    }
                }
            }
        }

        // Initialize the appropriate backend dispatcher (Path A/B EXL3 vs Path C MXFP4)
        if (moe_shape_.quant_kind == SlabQuantKind::EXL3_MUL1) {
            exl3_disp_.init(moe_shape_, moe_layout_, kMaxChunk, cold_scratch_slots);
        } else {
            if (!mxfp4_runner_.allocate(moe_shape_, /*max_T=*/1)) {
                throw std::runtime_error("AfmoeRunner: TieredMoeLayerRunner allocate failed");
            }
            mxfp4_cpu_exec_ = std::make_unique<CpuColdMxfp4Executor>(/*num_threads=*/0);
            mxfp4_cold_strategy_ = ColdExecutionStrategy::PCIE_ASYNC_STREAM;
            if (const char* v = std::getenv("OPTC_AFMOE_MXFP4_COLD"); v && std::string(v) == "cpu") {
                mxfp4_cold_strategy_ = ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2;
            }
        }
    }

    void run_fp8_linear(
        const __nv_bfloat16* X, const Fp8LinearW& W, __nv_bfloat16* Y,
        int T, int N, int K, bool x_already_fp8 = false)
    {
        if (T <= 16) {
            optc::shared_fp8_sampler::fp8_e4m3_gemm_decode(X, W.fp8, W.sc, Y, T, N, K, stream_);
        } else {
            optc::shared_fp8_sampler::fp8_e4m3_gemm_prefill(
                X, W.fp8, W.sc, Y, T, N, K, stream_, d_x_fp8_, d_x_sc_, x_already_fp8);
        }
    }

    void run_router(const __nv_bfloat16* x, const AfmoeLayerW& L, int T) {
        using namespace optc::afmoe;
        if (T <= 8) {
            afmoe_router_dot_kernel<<<dim3(n_exp_, T), 128, 0, stream_>>>(
                x, L.router_w, d_rtr_logits_, T, H_, n_exp_);
        } else {
            const int n = T * H_;
            afmoe_bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(x, d_rtr_f32_, n);
            const float alpha = 1.0f, beta = 0.0f;
            ck_cublas(cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                n_exp_, T, H_,
                &alpha,
                L.router_w, H_,
                d_rtr_f32_, H_,
                &beta,
                d_rtr_logits_, n_exp_), "afmoe_router_sgemm");
        }
        afmoe_router_topk_kernel<<<T, 32, 0, stream_>>>(
            d_rtr_logits_, L.expert_bias, d_top_idx_, d_top_w_, n_exp_, top_k_, route_norm_, route_scale_);
    }

    void run_layer(int li, int T, int pos_offset, bool use_dev_pos) {
        using namespace optc::afmoe;
        const auto& L  = layers_[static_cast<size_t>(li)];
        const auto& kv = kv_slices_[static_cast<size_t>(li)];
        const int32_t* d_pos_ptr = use_dev_pos ? (d_step_args_ + 1) : nullptr;

        // 1) Self-Attention with Dual Normalization
        afmoe_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_, L.input_norm, d_norm_, H_, eps_);

        run_fp8_linear(d_norm_, L.wq,    d_Q_,    T, n_q_ * D_,  H_, false);
        run_fp8_linear(d_norm_, L.wgate, d_gate_, T, n_q_ * D_,  H_, true);
        run_fp8_linear(d_norm_, L.wk,    d_K_,    T, n_kv_ * D_, H_, true);
        run_fp8_linear(d_norm_, L.wv,    d_V_,    T, n_kv_ * D_, H_, true);

        const int layer_rot_dim = kv.is_local ? D_ : 0;
        // Pass d_yarn_params_ for SWA RoPE layers (even when active==0, uses precomputed FP64 inv_freq!)
        const optc::d128_kv::YarnD128Params* d_rope_table = kv.is_local ? d_yarn_params_ : nullptr;
        if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V4) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K4V4, true>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    kv.is_local, layer_rot_dim, rope_theta_, eps_, d_rope_table);
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V2) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K4V2, true>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    kv.is_local, layer_rot_dim, rope_theta_, eps_, d_rope_table);
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::DEFECT) {
            optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::DEFECT, true>
                <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                    d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                    kv.is_local, layer_rot_dim, rope_theta_, eps_, d_rope_table);
        } else if (kv.is_local && yarn_active_) {
            if (use_fp8_kv_) {
                optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::K8V8, true>
                    <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                        d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                        kv.is_local, layer_rot_dim, rope_theta_, eps_, d_rope_table);
            } else {
                optc::d128_kv::d128_rope_kv_store_kernel<optc::d128_kv::KvCodecKind::BF16, true>
                    <<<dim3(T, n_q_ + n_kv_), 32, 0, stream_>>>(
                        d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                        kv.K, nullptr, kv.V, nullptr,
                        d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                        kv.is_local, layer_rot_dim, rope_theta_, eps_, d_rope_table);
            }
        } else if (use_fp8_kv_) {
            afmoe_qk_norm_rope_store_kernel<true><<<dim3(T, n_q_ + n_kv_), 64, 0, stream_>>>(
                d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                kv.K, reinterpret_cast<float*>(kv.K_sc), kv.V, reinterpret_cast<float*>(kv.V_sc),
                d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                kv.is_local, /*apply_rope=*/kv.is_local, rope_theta_, eps_);
        } else {
            afmoe_qk_norm_rope_store_kernel<false><<<dim3(T, n_q_ + n_kv_), 64, 0, stream_>>>(
                d_Q_, d_K_, d_V_, L.q_norm, L.k_norm,
                kv.K, nullptr, kv.V, nullptr,
                d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap,
                kv.is_local, /*apply_rope=*/kv.is_local, rope_theta_, eps_);
        }

        const int layer_win = kv.is_local ? swa_win_ : 0;
        const int eff_kv_len = (layer_win > 0 && pos_offset >= layer_win) ? layer_win : pos_offset;
        const bool use_codec_verify_split =
            (T >= 2 && T <= kMaxVerifyTokens &&
             eff_kv_len >= optc::shared_gqa_d128::optc_gqa_verify_split_min_ctx() &&
             optc::shared_gqa_d128::optc_gqa_verify_split_enabled());
        if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V4) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V4>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V4>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::K4V4>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::K4V2) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V2>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::K4V2>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::K4V2>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        } else if (kv_codec_ == optc::d128_kv::KvCodecKind::DEFECT) {
            if (T == 1) {
                optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::DEFECT>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else if (use_codec_verify_split) {
                const size_t q_stride = static_cast<size_t>(n_q_) * static_cast<size_t>(D_);
                for (int t = 0; t < T; ++t) {
                    optc::d128_kv::launch_d128_kv_codec_decode_t1<optc::d128_kv::KvCodecKind::DEFECT>(
                        d_Q_ + static_cast<size_t>(t) * q_stride,
                        kv.K, kv.K_sc, kv.V, kv.V_sc,
                        d_part_m_, d_part_l_, d_part_o_,
                        d_attn_out_ + static_cast<size_t>(t) * q_stride,
                        nullptr, pos_offset + t, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
                }
            } else {
                optc::d128_kv::launch_d128_kv_codec_prefill<optc::d128_kv::KvCodecKind::DEFECT>(
                    d_Q_, kv.K, kv.K_sc, kv.V, kv.V_sc, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        } else if (use_dev_pos && T == 1) {
            if (use_fp8_kv_) {
                launch_afmoe_attn_decode_t1<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc),
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else {
                launch_afmoe_attn_decode_t1<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    d_pos_ptr, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        } else if (T >= 2 && T <= kMaxVerifyTokens) {
            if (use_fp8_kv_) {
                launch_afmoe_attn_verify<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc),
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else {
                launch_afmoe_attn_verify<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr,
                    d_part_m_, d_part_l_, d_part_o_, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        } else {
            if (use_fp8_kv_) {
                launch_afmoe_attn_prefill<true>(
                    d_Q_, kv.K, reinterpret_cast<const float*>(kv.K_sc),
                    kv.V, reinterpret_cast<const float*>(kv.V_sc), d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            } else {
                launch_afmoe_attn_prefill<false>(
                    d_Q_, kv.K, nullptr, kv.V, nullptr, d_attn_out_,
                    T, pos_offset, n_q_, n_kv_, kv.cap, layer_win, kv.is_local, stream_);
            }
        }

        const int n_cat = T * n_q_ * D_;
        afmoe_sigmoid_gate_mul_kernel<<<(n_cat + 255) / 256, 256, 0, stream_>>>(d_attn_out_, d_gate_, n_cat);
        run_fp8_linear(d_attn_out_, L.wo, d_sub_out_, T, H_, n_q_ * D_, false);
        afmoe_post_norm_res_add_kernel<<<T, 256, 0, stream_>>>(d_sub_out_, L.post_attn_norm, d_h_, H_, eps_);

        // 2) FFN (Dense MLP on L0..num_dense-1, or Sparse MoE + Shared Expert on Lnum_dense..L-1)
        afmoe_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_, L.pre_mlp_norm, d_norm_, H_, eps_);

        if (!L.is_moe) {
            run_fp8_linear(d_norm_, L.mlp_gate, d_mlp_g_, T, dense_I_, H_, false);
            run_fp8_linear(d_norm_, L.mlp_up,   d_mlp_u_, T, dense_I_, H_, true);
            const int n_ti = T * dense_I_;
            afmoe_swiglu_kernel<<<(n_ti + 255) / 256, 256, 0, stream_>>>(d_mlp_g_, d_mlp_u_, d_mlp_g_, n_ti);
            run_fp8_linear(d_mlp_g_, L.mlp_down, d_sub_out_, T, H_, dense_I_, false);
        } else {
            // Shared expert (always active)
            const __nv_bfloat16* shared_ptr = nullptr;
            if (shared_I_ > 0) {
                run_fp8_linear(d_norm_, L.mlp_gate, d_mlp_g_, T, shared_I_, H_, false);
                run_fp8_linear(d_norm_, L.mlp_up,   d_mlp_u_, T, shared_I_, H_, true);
                const int n_ti = T * shared_I_;
                afmoe_swiglu_kernel<<<(n_ti + 255) / 256, 256, 0, stream_>>>(d_mlp_g_, d_mlp_u_, d_mlp_g_, n_ti);
                run_fp8_linear(d_mlp_g_, L.mlp_down, d_shared_out_, T, H_, shared_I_, false);
                shared_ptr = d_shared_out_;
            }

            // Sigmoid Top-K router + M5 Tiered-MoE routed experts
            run_router(d_norm_, L, T);

            optc::tiered_moe::TieredMoeStepStats step_st{};
            const bool do_zipf = (T <= kMaxVerifyTokens) && zipf_swaps_enabled_;
            if (moe_shape_.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MUL1) {
                exl3_disp_.run_layer(
                    L.moe_idx, T, d_norm_, d_top_idx_, nullptr, d_moe_slots_bf16_,
                    tier0_pool_, tier1_ram_, tier2_nvme_.is_open() ? &tier2_nvme_ : nullptr,
                    stream_, /*allow_zipf_swaps=*/do_zipf, &step_st);
                afmoe_moe_slot_reduce_bf16_kernel<<<T, 256, 0, stream_>>>(
                    d_moe_slots_bf16_, d_top_w_, shared_ptr, d_sub_out_, H_, top_k_);
            } else {
                // Path C MXFP4 3-tier: execute per-token via TieredMoeLayerRunner into d_moe_slots_f32_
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
                    dp.layer              = L.moe_idx;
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
                        throw std::runtime_error("AfmoeRunner: MXFP4 TieredMoeLayerRunner dispatch_layer failed");
                    }
                    step_st.hot_count   += tok_st.hot_count;
                    step_st.cold_pcie   += tok_st.cold_pcie + tok_st.cold_cpu;
                    step_st.nvme_faults += tok_st.nvme_faults;
                }
                // `mxfp4_runner_` already weighted & reduced each token into `d_moe_slots_f32_[t, H]`;
                // pass `top_w = nullptr` for unit-weight BF16 rounding + shared_out add (zero H2D!).
                afmoe_moe_slot_reduce_f32_kernel<<<T, 256, 0, stream_>>>(
                    d_moe_slots_f32_, nullptr, shared_ptr, d_sub_out_, H_, 1);
            }
            total_hot_hits_     += static_cast<uint64_t>(step_st.hot_count);
            total_cold_streams_ += static_cast<uint64_t>(step_st.cold_pcie);
            total_nvme_faults_  += static_cast<uint64_t>(step_st.nvme_faults);
        }

        afmoe_post_norm_res_add_kernel<<<T, 256, 0, stream_>>>(d_sub_out_, L.post_mlp_norm, d_h_, H_, eps_);
    }

    void run_lm_head(const __nv_bfloat16* h_in, int n_rows) {
        using namespace optc::afmoe;
        afmoe_rmsnorm_kernel<<<n_rows, 256, 0, stream_>>>(h_in, w_final_norm_, d_norm_, H_, eps_);
        if (n_rows == 1) {
            afmoe_lm_head_fp8_kernel<<<(V_ + 3) / 4, 128, 0, stream_>>>(
                d_norm_, w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_, H_);
        } else {
            afmoe_lm_head_fp8_batch_kernel<<<dim3((V_ + 3) / 4, n_rows), 128, 0, stream_>>>(
                d_norm_, w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_, H_);
        }
    }

    void forward_chunk(const int32_t* host_toks, int T, int pos_offset, bool compute_logits) {
        using namespace optc::afmoe;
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

        afmoe_embed_mup_kernel<<<T, 256, 0, stream_>>>(tok_dev, w_embed_, d_h_, H_, embed_scale_);
        for (int li = 0; li < n_layers_; ++li) {
            run_layer(li, T, pos_offset, use_dev_pos);
        }
        if (compute_logits) {
            run_lm_head(d_h_ + static_cast<size_t>(T - 1) * H_, 1);
        }
    }

    void forward_verify_batch(const int32_t* h_tokens, int K, int pos_start) {
        using namespace optc::afmoe;
        if (K <= 0 || K > kMaxVerifyTokens) {
            throw std::invalid_argument("AfmoeRunner::forward_verify_batch: K must be in [1..16]");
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

        afmoe_embed_mup_kernel<<<K, 256, 0, stream_>>>(tok_dev, w_embed_, d_h_, H_, embed_scale_);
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
    int   n_layers_       = 40;
    int   n_dense_layers_ = 4;
    int   n_moe_layers_   = 36;
    int   H_              = 1920;
    int   V_              = 200192;
    int   n_q_            = 32;
    int   n_kv_           = 8;
    int   D_              = 128;
    int   dense_I_        = 7680;
    int   moe_I_          = 1920;
    int   n_shared_       = 1;
    int   shared_I_       = 1920;
    int   n_exp_          = 512;
    int   top_k_          = 4;
    int   swa_win_        = 128;
    int   global_every_   = 8;
    int   max_ctx_        = 131072;
    bool  mup_enabled_    = true;
    bool  route_norm_     = true;
    float route_scale_    = 2.448f;
    float rope_theta_     = 10000.0f;
    float eps_            = 1e-5f;
    float embed_scale_    = 1.0f;
    optc::d128_kv::KvCodecKind    kv_codec_    = optc::d128_kv::KvCodecKind::K8V8;
    optc::d128_kv::YarnD128Config yarn_cfg_{};
    optc::d128_kv::YarnD128Params yarn_params_{};
    bool  yarn_active_    = false;
    bool  use_fp8_kv_     = true;
    bool  zipf_swaps_enabled_ = false;

    // CUDA & GPU slabs
    cudaStream_t   stream_         = nullptr;
    cublasHandle_t cublas_         = nullptr;
    void*          d_weights_slab_ = nullptr;
    void*          d_kv_slab_      = nullptr;
    size_t         kv_slab_bytes_  = 0;
    void*          d_scratch_slab_ = nullptr;
    int32_t*       h_out_tok_      = nullptr;
    int32_t*       h_pos_ids_      = nullptr;
    int32_t*       h_step_args_    = nullptr;

    // Backbone weights
    const __nv_bfloat16* w_embed_      = nullptr;
    const float*         w_final_norm_ = nullptr;
    Fp8LinearW           w_lm_head_;
    std::vector<AfmoeLayerW>  layers_;
    std::vector<AfmoeKvSlice> kv_slices_;

    // Scratch pointers
    __nv_bfloat16* d_h_              = nullptr;
    __nv_bfloat16* d_norm_           = nullptr;
    __nv_bfloat16* d_Q_              = nullptr;
    __nv_bfloat16* d_K_              = nullptr;
    __nv_bfloat16* d_V_              = nullptr;
    __nv_bfloat16* d_gate_           = nullptr;
    __nv_bfloat16* d_attn_out_       = nullptr;
    __nv_bfloat16* d_sub_out_        = nullptr;
    __nv_bfloat16* d_mlp_g_          = nullptr;
    __nv_bfloat16* d_mlp_u_          = nullptr;
    __nv_bfloat16* d_shared_out_     = nullptr;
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

    // M5 Tiered-MoE Subsystem (Path A EXL3 2-Tier / Path B All-VRAM / Path C MXFP4 3-Tier)
    optc::tiered_moe::TieredMoeShape           moe_shape_{};
    optc::tiered_moe::ExpertSlotLayout         moe_layout_{};
    optc::tiered_moe::Tier0VramExpertPool      tier0_pool_;
    optc::tiered_moe::Tier1HostExpertStore     tier1_ram_;
    optc::tiered_moe::Tier2NvmeExpertStore     tier2_nvme_;
    optc::afmoe::TieredExl3MoeDispatcher       exl3_disp_;
    optc::kernels::tiered_moe::TieredMoeLayerRunner mxfp4_runner_;
    std::unique_ptr<optc::tiered_moe::CpuColdMxfp4Executor> mxfp4_cpu_exec_;
    optc::tiered_moe::ColdExecutionStrategy    mxfp4_cold_strategy_ =
        optc::tiered_moe::ColdExecutionStrategy::PCIE_ASYNC_STREAM;

    uint64_t total_hot_hits_     = 0;
    uint64_t total_cold_streams_ = 0;
    uint64_t total_nvme_faults_  = 0;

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

std::unique_ptr<IModelRunner> create_afmoe_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<AfmoeRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

PHYLOTIC_REGISTER_RUNNER(g_afmoe_runner_reg, RunnerDescriptor{
    kAfmoeArchKey,
    "Arcee AFMoE Runner #6 (M5 Tiered-EXL3 / MXFP4)",
    {RequestedKvMode::K8v8, RequestedKvMode::Bf16, RequestedKvMode::K4v4, RequestedKvMode::K4v2, RequestedKvMode::Defect},
    "qwen4",
    "qwen4_bpe",
    /*supports_vision_section=*/false,
    &create_afmoe_runner,
});

bool afmoe_runner_registered() noexcept {
    return g_afmoe_runner_reg.registered &&
           RunnerRegistry::instance().contains(kAfmoeArchKey);
}

} // namespace optc
