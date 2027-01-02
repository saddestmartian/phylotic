// Phylotic Runner #5 — Inkling-2-Mini (Looped MoE) GPU Inference Runner (`src/runners/inkling2_runner.cu`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2) — 0B spills, clean RunnerBase SDK subclass.
//
// Architecture (`inkling2_loop`):
//   - 24 physical layers (`H=2304`, `24Q/8KV D=128`, `128E top-8`, `moe_I=1152`)
//   - Native 3-pass middle-layer looping (`core 6..18 x 3` -> 48 effective layers: 40 SWA-1024 + 8 Full!)
//   - Block Attention Residuals (`AttnRes`, 6 layers/block) + Cross-Pass MessageGate controllers (`rank=64`)
//   - Static (SWA) & Dynamic (Full) Causal Short Convolutions (`k=4`, persistent `[C, 3]` ring states)
//   - Zero-RoPE RelPosBias (`d_rel=16, rel_extent=1024`) + per-token sink logit + Scaled L2 Clip + LogScale
//   - Native ModelOpt NVFP4 (`L0..19`) + MXFP8 (`L20..23`) MoE with `SiTU-GLU` (`4*tanh(g/4)*sig(g) * 25*tanh(u/25)`)
//   - Blackwell FP8-E4M3 dense attention projections (`launch_fp8_e4m3_gemm_{decode,prefill}`) & unpadded `lm_head` (`V_unpad=200058`)

#include "optc/inkling2_runner.hpp"
#include "optc/container.hpp"
#include "optc/model_metadata.hpp"

#include "inkling2_dspark_ops.cuh"
#include "inkling2_ops.cuh"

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
void verify_greedy_spec(
    const int32_t* target_argmax, const int32_t* verify_toks,
    int32_t* accept_toks, int32_t* n_accept, int B, cudaStream_t stream);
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
inline void verify_greedy_spec(
    const int32_t* target_argmax, const int32_t* verify_toks,
    int32_t* accept_toks, int32_t* n_accept, int B, cudaStream_t stream)
{
    optc::kernels::launch_verify_greedy_spec(target_argmax, verify_toks, accept_toks, n_accept, B, stream);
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
#include <sstream>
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
            std::string("Inkling2Runner CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline void ck_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("Inkling2Runner cuBLAS error in ") + what + ": code=" + std::to_string(static_cast<int>(st)));
    }
}

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline int extract_json_int_after(const std::string& json, const std::string& key, int fallback) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    const size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    const char* p = json.c_str() + colon + 1;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    return (endp != p) ? static_cast<int>(v) : fallback;
}

inline float extract_json_float_after(const std::string& json, const std::string& key, float fallback) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    const size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    const char* p = json.c_str() + colon + 1;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    char* endp = nullptr;
    const double v = std::strtod(p, &endp);
    return (endp != p) ? static_cast<float>(v) : fallback;
}

struct Fp8LinearW {
    const uint8_t* fp8 = nullptr;
    const float*   sc  = nullptr;
};

struct MessageGateW {
    const __nv_bfloat16* down   = nullptr; // [R, 2*H]
    const float*         forget = nullptr; // [H, R]
    const float*         gain   = nullptr; // [H, R]
};

struct LayerWeights {
    bool is_full  = false;
    bool is_loop  = false;
    bool is_nvfp4 = true;

    const float* attn_res_q = nullptr; // [H] (SWA) or [3*H] (FULL), nullptr for L0
    const float* mlp_res_q  = nullptr; // [H]

    const float* attn_norm    = nullptr; // SWA
    const float* q_input_norm = nullptr; // FULL
    const float* k_input_norm = nullptr; // FULL
    const float* v_input_norm = nullptr; // FULL
    const float* mlp_norm     = nullptr;

    MessageGateW ctrl_q;
    MessageGateW ctrl_k;
    MessageGateW ctrl_v;
    MessageGateW ctrl_mlp;

    Fp8LinearW wq;
    Fp8LinearW wk;
    Fp8LinearW wv;
    Fp8LinearW wr;
    Fp8LinearW gate;
    Fp8LinearW wo;

    const float*         q_scale   = nullptr; // [24, 128]
    const float*         rel_scale = nullptr; // [24, 16]
    const __nv_bfloat16* rel_proj  = nullptr; // [16, 1024]
    const float*         sink_proj = nullptr; // [24, H]

    // Short convolutions
    const float* k_sconv_w        = nullptr; // [1024, 4] (SWA)
    const float* v_sconv_w        = nullptr; // [1024, 4] (SWA)
    const float* k_sconv_static_w = nullptr; // [4, 1024] (FULL)
    const float* k_sconv_wproj    = nullptr; // [32, H]   (FULL)
    const float* v_sconv_static_w = nullptr; // [4, 1024] (FULL)
    const float* v_sconv_wproj    = nullptr; // [32, H]   (FULL)
    const float* attn_sconv_w     = nullptr; // [H, 4]
    const float* mlp_sconv_w      = nullptr; // [H, 4]

    // Router
    const float* router_w = nullptr; // [E, H]
    const float* router_b = nullptr; // [E]

    // Routed experts: NVFP4 (L0..19) or MXFP8 (L20..23)
    const uint8_t* w13_q4     = nullptr;
    const uint8_t* w13_s1     = nullptr;
    const float*   w13_s2     = nullptr;
    const uint8_t* w2_q4      = nullptr;
    const uint8_t* w2_s1      = nullptr;
    const float*   w2_s2      = nullptr;

    const uint8_t* w13_mx8    = nullptr;
    const uint8_t* w13_mx8_sc = nullptr;
    const uint8_t* w2_mx8     = nullptr;
    const uint8_t* w2_mx8_sc  = nullptr;
};

struct KvSlice {
    bool   is_full = false;
    int    cap     = 1024;
    void*  K       = nullptr;
    float* K_sc    = nullptr;
    void*  V       = nullptr;
    float* V_sc    = nullptr;
};

struct ConvSlice {
    float* k_state    = nullptr; // [1024, 3]
    float* v_state    = nullptr; // [1024, 3]
    float* attn_state = nullptr; // [H, 3]
    float* mlp_state  = nullptr; // [H, 3]
};

struct DSparkLayerW {
    bool is_local = false;
    const float* input_norm     = nullptr;
    const float* post_attn_norm = nullptr;
    const float* dflare_norm    = nullptr;
    const float* q_norm         = nullptr;
    const float* k_norm         = nullptr;
    const float* k_norm_ctx     = nullptr;
    Fp8LinearW   wq, wk, wv, wo, wk_ctx, wv_ctx;
    Fp8LinearW   w_gate, w_up, w_down;
};

struct DSparkKvSlice {
    bool           is_local = false;
    int            cap      = 1040;
    __nv_bfloat16* K        = nullptr;
    __nv_bfloat16* V        = nullptr;
};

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

RunnerInitParams make_inkling2_init_params(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    RunnerInitParams p;
    p.cfg                     = cfg;
    p.tokenizer               = std::move(tok);
    p.finish_tok_load         = std::move(finish_tok_load);
    p.chat_template           = std::move(chat_tmpl);
    p.parsed_meta             = parsed_meta;
    if (p.parsed_meta.shape.hidden_size <= 0) {
        p.parsed_meta.shape.hidden_size = 2304;
    }
    p.arch_key                = kInkling2ArchKey;
    p.supported_kv_modes      = {RequestedKvMode::K8v8, RequestedKvMode::Bf16};
    p.default_kv_mode         = RequestedKvMode::K8v8;
    p.supports_vision_section = false;
    p.is_gpu_engine           = true;
    p.gpu_label               = query_gpu_label();
    p.drafter_label           = "OFF";
    p.prefix_chunk_tokens     = 1;
    p.default_prefix_ram_mb   = 256;
    p.model_file_size_bytes   = file_size_or_zero(cfg.model_path);
    return p;
}

class Inkling2Runner final : public RunnerBase {
public:
    static constexpr int kMaxChunk    = 1024;
    static constexpr int kMaxMoeTiles = 1152; // 128 + (1024 * 8) / 8 = 1152 max tile_m=8 tiles even if moe_tc_min_t_ > kMaxChunk
    static constexpr int kDsparkBlock = 8;
    static constexpr int kDsparkSpec  = 7;
    static constexpr int kDsparkRank  = 256;

    Inkling2Runner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta)
        : RunnerBase(make_inkling2_init_params(
              cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta))
    {
      try {
        const auto t_boot0 = std::chrono::steady_clock::now();
        use_fp8_kv_ = (active_kv_mode_ == RequestedKvMode::K8v8);
        trace_enabled_ = (std::getenv("OPTC_INKLING2_TRACE") != nullptr &&
                          std::string(std::getenv("OPTC_INKLING2_TRACE")) == "1");
        profile_enabled_ = (std::getenv("OPTC_INKLING2_PROFILE") != nullptr &&
                            std::string(std::getenv("OPTC_INKLING2_PROFILE")) == "1");

        ck_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        ck_cublas(cublasCreate(&cublas_), "cublasCreate");
        ck_cublas(cublasSetStream(cublas_, stream_), "cublasSetStream");

        // 1) Open .jane container & parse Inkling-2-Mini dimensions
        OptcReader rd(cfg_.model_path);
        const std::string& mjson = rd.metadata_json();
        n_layers_      = extract_json_int_after(mjson, "n_layers", 24);
        H_             = extract_json_int_after(mjson, "hidden_size", 2304);
        V_             = extract_json_int_after(mjson, "vocab_size", 201024);
        V_unpad_       = extract_json_int_after(mjson, "unpadded_vocab_size", 200058);
        n_q_           = extract_json_int_after(mjson, "num_attention_heads", 24);
        n_kv_          = extract_json_int_after(mjson, "num_key_value_heads", 8);
        D_             = extract_json_int_after(mjson, "head_dim", 128);
        d_rel_         = extract_json_int_after(mjson, "d_rel", 16);
        rel_ext_       = extract_json_int_after(mjson, "rel_extent", 1024);
        swa_win_       = extract_json_int_after(mjson, "sliding_window_size", 1024);
        n_blk_layers_  = extract_json_int_after(mjson, "n_layers_per_attn_res_block", 6);
        n_exp_         = extract_json_int_after(mjson, "n_routed_experts", 128);
        top_k_         = extract_json_int_after(mjson, "num_experts_per_tok", 8);
        moe_I_         = extract_json_int_after(mjson, "moe_intermediate_size", 1152);
        loop_start_    = extract_json_int_after(mjson, "loop_core_start", 6);
        loop_end_      = extract_json_int_after(mjson, "loop_core_end", 18);
        loop_passes_   = extract_json_int_after(mjson, "loop_num_passes", 3);
        loop_rank_     = extract_json_int_after(mjson, "loop_gate_rank", 64);

        gate_beta_     = extract_json_float_after(mjson, "mlp_gate_softcap", 4.0f);
        up_beta_       = extract_json_float_after(mjson, "mlp_up_softcap", 25.0f);
        route_scale_   = extract_json_float_after(mjson, "route_scale", 8.0f);
        final_softcap_ = extract_json_float_after(mjson, "final_logit_softcapping", 30.0f);
        qk_clip_       = extract_json_float_after(mjson, "qk_l2_clip_threshold", 22.627416997969522f);
        rel_clip_      = extract_json_float_after(mjson, "rel_l2_clip_threshold", 8.0f);
        log_n_floor_   = extract_json_float_after(mjson, "log_scaling_n_floor", 8192.0f);
        log_alpha_     = extract_json_float_after(mjson, "log_scaling_alpha", 0.1f);
        eps_           = extract_json_float_after(mjson, "rms_norm_eps", 1e-6f);

        if (n_q_ != 24 || n_kv_ != 8 || D_ != 128 || d_rel_ != 16 || rel_ext_ != 1024 || top_k_ != 8 ||
            H_ <= 0 || (H_ % 64) != 0 || moe_I_ <= 0 || (moe_I_ % 64) != 0 ||
            n_exp_ < top_k_ || n_exp_ > 128 || loop_rank_ <= 0 || loop_rank_ > 64 || (loop_rank_ % 4) != 0 ||
            n_blk_layers_ <= 0 || (n_layers_ / n_blk_layers_) > 5 ||
            loop_start_ < 0 || loop_end_ <= loop_start_ || loop_end_ > n_layers_ || loop_passes_ < 1 ||
            V_ <= 0 || V_unpad_ <= 0 || V_unpad_ > V_ || swa_win_ <= 0 || log_n_floor_ <= 0.0f) {
            throw std::runtime_error(
                "Inkling2Runner: invalid/unsupported model geometry in .jane metadata");
        }
        n_loop_ = loop_end_ - loop_start_;
        n_eff_layers_ = n_layers_ + (loop_passes_ - 1) * n_loop_;
        max_ctx_ = std::max(1024, info_.max_context);

        // 2) Compute single 256B-aligned GPU slab for all container tensors & bulk-upload via Direct I/O
        std::unordered_map<std::string, size_t> offsets;
        offsets.reserve(rd.entries().size() * 2);
        size_t w_slab_bytes = 0;
        for (const auto& e : rd.entries()) {
            const std::string tname(e.name);
            w_slab_bytes = align256(w_slab_bytes);
            offsets[tname] = w_slab_bytes;
            w_slab_bytes += static_cast<size_t>(e.nbytes);
        }
        w_slab_bytes = align256(w_slab_bytes);
        ck_cuda(cudaMalloc(&d_weights_slab_, w_slab_bytes), "cudaMalloc(weights)");

        std::vector<OptcTensorUploadJob> jobs;
        jobs.reserve(rd.entries().size());
        for (const auto& e : rd.entries()) {
            const std::string tname(e.name);
            OptcTensorUploadJob j;
            j.file_offset = e.data_offset;
            j.nbytes      = e.nbytes;
            j.d_dst       = static_cast<uint8_t*>(d_weights_slab_) + offsets.at(tname);
            j.fnv1a_64    = e.fnv1a_64;
            j.name        = tname;
            jobs.push_back(std::move(j));
        }
        const auto up_stats = OptcCudaBulkUploader::upload_all(rd, std::move(jobs), /*verify_checksum=*/false, stream_);

        auto ptr_of = [&](const std::string& name) -> const void* {
            auto it = offsets.find(name);
            if (it == offsets.end()) {
                throw std::runtime_error("Inkling2Runner: missing required tensor '" + name + "' in .jane");
            }
            return static_cast<const uint8_t*>(d_weights_slab_) + it->second;
        };

        // 3) Bind top-level & per-layer pointers
        w_embed_      = static_cast<const __nv_bfloat16*>(ptr_of("embed.weight"));
        w_embed_norm_ = static_cast<const float*>(ptr_of("embed_norm.weight"));
        w_final_norm_ = static_cast<const float*>(ptr_of("norm.weight"));
        w_out_res_q_  = static_cast<const float*>(ptr_of("attn_res.output_query"));
        w_msg_q_      = static_cast<const float*>(ptr_of("message_input.query"));
        w_lm_head_.fp8 = static_cast<const uint8_t*>(ptr_of("lm_head.fp8"));
        w_lm_head_.sc  = static_cast<const float*>(ptr_of("lm_head.sc"));

        layers_.resize(static_cast<size_t>(n_layers_));
        for (int li = 0; li < n_layers_; ++li) {
            auto& L = layers_[static_cast<size_t>(li)];
            const std::string op = "layers." + std::to_string(li);
            L.is_full  = rd.has(op + ".q_input_norm");
            L.is_loop  = (li >= loop_start_ && li < loop_end_);
            L.is_nvfp4 = rd.has(op + ".mlp.w13.q4");

            if (li > 0) L.attn_res_q = static_cast<const float*>(ptr_of(op + ".attn_res_q"));
            L.mlp_res_q = static_cast<const float*>(ptr_of(op + ".mlp_res_q"));

            if (L.is_full) {
                L.q_input_norm = static_cast<const float*>(ptr_of(op + ".q_input_norm"));
                L.k_input_norm = static_cast<const float*>(ptr_of(op + ".k_input_norm"));
                L.v_input_norm = static_cast<const float*>(ptr_of(op + ".v_input_norm"));
            } else {
                L.attn_norm = static_cast<const float*>(ptr_of(op + ".attn_norm"));
            }
            L.mlp_norm = static_cast<const float*>(ptr_of(op + ".mlp_norm"));

            if (L.is_loop) {
                auto bind_ctrl = [&](const char* cname, MessageGateW& dst) {
                    const std::string cp = op + ".ctrl." + cname;
                    dst.down   = static_cast<const __nv_bfloat16*>(ptr_of(cp + ".down"));
                    dst.forget = static_cast<const float*>(ptr_of(cp + ".forget"));
                    dst.gain   = static_cast<const float*>(ptr_of(cp + ".gain"));
                };
                bind_ctrl("q_gate",   L.ctrl_q);
                bind_ctrl("k_gate",   L.ctrl_k);
                bind_ctrl("v_gate",   L.ctrl_v);
                bind_ctrl("mlp_gate", L.ctrl_mlp);
            }

            auto bind_fp8 = [&](const char* pname, Fp8LinearW& dst) {
                const std::string pp = op + ".attn." + pname;
                dst.fp8 = static_cast<const uint8_t*>(ptr_of(pp + ".fp8"));
                dst.sc  = static_cast<const float*>(ptr_of(pp + ".sc"));
            };
            bind_fp8("wq",   L.wq);
            bind_fp8("wk",   L.wk);
            bind_fp8("wv",   L.wv);
            bind_fp8("wr",   L.wr);
            bind_fp8("gate", L.gate);
            bind_fp8("wo",   L.wo);

            L.q_scale   = static_cast<const float*>(ptr_of(op + ".attn.q_scale"));
            L.rel_scale = static_cast<const float*>(ptr_of(op + ".attn.rel_scale"));
            L.rel_proj  = static_cast<const __nv_bfloat16*>(ptr_of(op + ".attn.rel_proj"));
            L.sink_proj = static_cast<const float*>(ptr_of(op + ".attn.sink_proj"));

            if (L.is_full) {
                L.k_sconv_static_w = static_cast<const float*>(ptr_of(op + ".attn.k_sconv.static_w"));
                L.k_sconv_wproj    = static_cast<const float*>(ptr_of(op + ".attn.k_sconv.weight_proj"));
                L.v_sconv_static_w = static_cast<const float*>(ptr_of(op + ".attn.v_sconv.static_w"));
                L.v_sconv_wproj    = static_cast<const float*>(ptr_of(op + ".attn.v_sconv.weight_proj"));
            } else {
                L.k_sconv_w = static_cast<const float*>(ptr_of(op + ".attn.k_sconv"));
                L.v_sconv_w = static_cast<const float*>(ptr_of(op + ".attn.v_sconv"));
            }
            L.attn_sconv_w = static_cast<const float*>(ptr_of(op + ".attn_sconv"));
            L.mlp_sconv_w  = static_cast<const float*>(ptr_of(op + ".mlp_sconv"));

            L.router_w = static_cast<const float*>(ptr_of(op + ".mlp.router_w"));
            L.router_b = static_cast<const float*>(ptr_of(op + ".mlp.router_b"));

            if (L.is_nvfp4) {
                L.w13_q4 = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w13.q4"));
                L.w13_s1 = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w13.s1"));
                L.w13_s2 = static_cast<const float*>(ptr_of(op + ".mlp.w13.s2"));
                L.w2_q4  = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w2.q4"));
                L.w2_s1  = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w2.s1"));
                L.w2_s2  = static_cast<const float*>(ptr_of(op + ".mlp.w2.s2"));
            } else {
                L.w13_mx8    = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w13.mx8"));
                L.w13_mx8_sc = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w13.mx8_sc"));
                L.w2_mx8     = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w2.mx8"));
                L.w2_mx8_sc  = static_cast<const uint8_t*>(ptr_of(op + ".mlp.w2.mx8_sc"));
            }
        }

        // 4) Allocate 48 effective KV cache slices (40 SWA-1024 + 8 Full max_ctx) & 48 short-conv states
        allocate_kv_and_conv_slabs();
        allocate_scratch_slab();

        // 5) Optional 3-Layer DSpark Block-8 Markov Speculative Drafter (`--drafter <dspark.jane>`)
        dspark_block_ = kDsparkBlock;
        if (const char* v = std::getenv("OPTC_INKLING2_DSPARK_BLOCK"); v && *v) {
            const int b = std::atoi(v);
            if (b >= 2 && b <= kDsparkBlock) dspark_block_ = b;
        }
        const std::string dspark_path = !cfg_.drafter_path.empty()
            ? cfg_.drafter_path
            : cfg_.drafter_dmtp_path;
        if (!dspark_path.empty()) {
            load_dspark_drafter(dspark_path);
        }
        moe_tc_min_t_ = 17;
        if (const char* v = std::getenv("OPTC_INKLING2_MOE_TC_MIN_T"); v && *v) {
            const int parsed = std::atoi(v);
            if (parsed >= 1) moe_tc_min_t_ = std::min(parsed, kMaxChunk + 1);
        }

        const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr,
            "[INKLING2] Loaded %s (%zu tensors, %.2f GiB weights, %.2f GiB KV [%s max_ctx=%d], "
            "48 eff layers: 40 SWA-1024 + 8 FULL) in %.2fs | VRAM %.2f / %.2f GiB (direct_io=%d)\n",
            info_.model_id.c_str(),
            up_stats.tensor_count,
            static_cast<double>(w_slab_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(kv_slab_bytes_) / (1024.0 * 1024.0 * 1024.0),
            use_fp8_kv_ ? "k8v8" : "bf16",
            max_ctx_,
            boot_s,
            static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
            up_stats.used_direct_io ? 1 : 0);
        std::fflush(stderr);
      } catch (...) {
        release_resources();
        throw;
      }
    }

    ~Inkling2Runner() override {
        release_resources();
    }

    void release_resources() noexcept {
        if (stream_) cudaStreamSynchronize(stream_);
        if (dspark_round_graph_exec_) { cudaGraphExecDestroy(dspark_round_graph_exec_); dspark_round_graph_exec_ = nullptr; }
        if (dspark_round_graph_) { cudaGraphDestroy(dspark_round_graph_); dspark_round_graph_ = nullptr; }
        if (verify_graph_exec_) { cudaGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
        if (verify_graph_) { cudaGraphDestroy(verify_graph_); verify_graph_ = nullptr; }
        if (t1_dspark_graph_exec_) { cudaGraphExecDestroy(t1_dspark_graph_exec_); t1_dspark_graph_exec_ = nullptr; }
        if (t1_dspark_graph_) { cudaGraphDestroy(t1_dspark_graph_); t1_dspark_graph_ = nullptr; }
        if (t1_graph_exec_) { cudaGraphExecDestroy(t1_graph_exec_); t1_graph_exec_ = nullptr; }
        if (t1_graph_) { cudaGraphDestroy(t1_graph_); t1_graph_ = nullptr; }
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        if (h_accept_buf_) { cudaFreeHost(h_accept_buf_); h_accept_buf_ = nullptr; }
        if (h_step_args_) { cudaFreeHost(h_step_args_); h_step_args_ = nullptr; }
        if (h_out_tok_) { cudaFreeHost(h_out_tok_); h_out_tok_ = nullptr; }
        if (d_dspark_scratch_) { cudaFree(d_dspark_scratch_); d_dspark_scratch_ = nullptr; }
        if (d_dspark_kv_slab_) { cudaFree(d_dspark_kv_slab_); d_dspark_kv_slab_ = nullptr; }
        if (d_dspark_weights_) { cudaFree(d_dspark_weights_); d_dspark_weights_ = nullptr; }
        if (d_verify_conv_hist_) { cudaFree(d_verify_conv_hist_); d_verify_conv_hist_ = nullptr; }
        if (d_conv_backup_) { cudaFree(d_conv_backup_); d_conv_backup_ = nullptr; }
        if (d_scratch_slab_) { cudaFree(d_scratch_slab_); d_scratch_slab_ = nullptr; }
        if (d_conv_slab_) { cudaFree(d_conv_slab_); d_conv_slab_ = nullptr; }
        if (d_kv_slab_) { cudaFree(d_kv_slab_); d_kv_slab_ = nullptr; }
        if (d_weights_slab_) { cudaFree(d_weights_slab_); d_weights_slab_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, total_b = 0;
        double used_mib = 0.0, total_mib = 0.0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            used_mib  = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
            total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
        }
        const RadixPrefixPoolStats ps = prefix_kit_.stats();
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"supports_vision\":false,\"vision_arch\":\"\","
            "\"prefix_hits\":%llu,\"prefix_misses\":%llu,\"prefix_nodes\":%llu,"
            "\"loop_passes\":%d,\"effective_layers\":%d",
            json_escape(info_.gpu_label).c_str(),
            json_escape(info_.kv_label).c_str(),
            json_escape(info_.drafter_label).c_str(),
            info_.max_context,
            used_mib, total_mib,
            static_cast<unsigned long long>(ps.hits),
            static_cast<unsigned long long>(ps.misses),
            static_cast<unsigned long long>(ps.node_count),
            loop_passes_, n_eff_layers_);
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
                "Prompt length " + std::to_string(prompt_len) +
                " meets/exceeds max_ctx=" + std::to_string(max_ctx_));
        }
        for (int i = 0; i < prompt_len; ++i) {
            if (prompt_ids[i] < 0 || prompt_ids[i] >= V_) {
                throw std::invalid_argument(
                    "Inkling2Runner: prompt token ID out of range [0, " + std::to_string(V_) + ")");
            }
        }

        // Exact multi-turn prefix reuse (only when entire resident sequence is a strict prefix
        // of the new prompt so short-conv ring states at `cached_pos` are 100% bit-exact!).
        int cached_n = 0;
        if (!resident_tokens_.empty() &&
            static_cast<int>(resident_tokens_.size()) < prompt_len &&
            std::equal(resident_tokens_.begin(), resident_tokens_.end(), prompt_ids.begin()))
        {
            cached_n = static_cast<int>(resident_tokens_.size());
        } else {
            reset_state_gpu();
        }
        // Invalidate resident_tokens_ before mutating GPU state so any mid-prefill/decode throw leaves clean state
        resident_tokens_.clear();
        struct StateClearGuard {
            std::vector<int32_t>& toks;
            bool committed = false;
            ~StateClearGuard() { if (!committed) toks.clear(); }
        } state_guard{resident_tokens_};
        st.cache_n = cached_n;
        ctx.hooks.emit_prefill(prompt_len, cached_n);

        // Prefill remaining prompt tokens in chunks of kMaxChunk
        const auto t_pf0 = std::chrono::steady_clock::now();
        int pos = cached_n;
        int last_chunk = 0;
        while (pos < prompt_len) {
            const int chunk = std::min(kMaxChunk, prompt_len - pos);
            const bool is_last = (pos + chunk == prompt_len);
            forward_chunk(prompt_ids.data() + pos, chunk, pos, /*compute_logits=*/is_last, /*capture_taps=*/dspark_loaded_);
            if (dspark_loaded_) {
                dspark_store_context_kv(chunk, pos);
            }
            pos += chunk;
            last_chunk = chunk;
        }
        if (dspark_loaded_ && last_chunk > 0) {
            dspark_update_f_rnn(last_chunk - 1);
        }
        ck_cuda(cudaStreamSynchronize(stream_), "prefill sync");
        const auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        resident_tokens_.assign(prompt_ids.begin(), prompt_ids.end());

        // Optional penalty token counter reset
        const auto& req = ctx.request;
        const bool need_penalties =
            (req.presence_penalty != 0.0f || req.frequency_penalty != 0.0f ||
             (req.repetition_penalty != 0.0f && req.repetition_penalty != 1.0f));
        if (need_penalties) {
            ck_cuda(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_unpad_) * sizeof(int32_t), stream_),
                    "memset token_counts");
        }

        const int max_gen = (req.max_tokens > 0)
            ? std::min(req.max_tokens, max_ctx_ - prompt_len)
            : std::min(4096, max_ctx_ - prompt_len);
        const uint64_t base_seed = (req.seed != 0) ? static_cast<uint64_t>(req.seed) : 42ULL;

        std::vector<float> h_logits_tmp;
        if (req.logprobs) {
            h_logits_tmp.resize(static_cast<size_t>(V_unpad_));
            st.token_logprobs.reserve(static_cast<size_t>(max_gen));
        }

        const auto t_dec0 = std::chrono::steady_clock::now();
        std::string utf8_carry;
        std::string accum_text;
        st.finish_reason = "length";

        auto emit_one_token = [&](int32_t tok) -> bool {
            if (is_eos_token_id(tok)) {
                st.finish_reason = "stop";
                return false;
            }
            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            ++st.completion_tokens;
            ctx.hooks.emit_tokens(1);
            if (!piece.empty()) {
                if (!req.stop.empty()) {
                    accum_text += piece;
                    for (const auto& s : req.stop) {
                        if (!s.empty() && accum_text.size() >= s.size() &&
                            accum_text.compare(accum_text.size() - s.size(), s.size(), s) == 0) {
                            st.finish_reason = "stop";
                            return false;
                        }
                    }
                }
                if (ctx.callback && !ctx.callback(piece)) {
                    st.finish_reason = "stop";
                    return false;
                }
            }
            return st.completion_tokens < max_gen;
        };

        // Fast-path: 3-Layer DSpark Block-8 Markov Speculative Decode (strict TVD=0 greedy!)
        const bool dspark_dbg = (std::getenv("OPTC_INKLING2_DSPARK_DEBUG") != nullptr &&
                                 std::string(std::getenv("OPTC_INKLING2_DSPARK_DEBUG")) == "1");
        const bool use_dspark = dspark_loaded_ && !req.logprobs && !need_penalties &&
                                (req.temperature <= 0.0f || req.top_k == 1) &&
                                !trace_enabled_ && !profile_enabled_ && max_gen > 1;
        if (use_dspark) {
            const int B = dspark_block_;
            const int n_spec = B - 1;
            const bool adaptive = (std::getenv("OPTC_INKLING2_DSPARK_ADAPTIVE") == nullptr ||
                                   std::string(std::getenv("OPTC_INKLING2_DSPARK_ADAPTIVE")) != "0");
            float ema_emit = static_cast<float>(B) * 0.55f;
            int plain_cooldown = 0;

            int32_t cur_tok = sample_next_token(req, pos, base_seed, false);
            bool keep_going = emit_one_token(cur_tok);
            while (keep_going && pos + B <= max_ctx_) {
                if (adaptive && plain_cooldown > 0) {
                    // Adaptive T=1 graphed decode with exact DSpark tap-sync (~6.6 ms/tok = ~151 t/s)
                    // Protects prose against low-acceptance DSpark overhead while keeping DSpark KV 100% live!
                    const int32_t next_tok = forward_t1_dspark_graphed(cur_tok, pos);
                    resident_tokens_.push_back(cur_tok);
                    ++pos;
                    --plain_cooldown;
                    st.spec_rounds    += 1;
                    st.spec_emitted   += 1;
                    st.t1_tail_rounds += 1;
                    cur_tok = next_tok;
                    keep_going = emit_one_token(cur_tok);
                    if (plain_cooldown == 0) {
                        ema_emit = 2.60f; // Re-probe DSpark with fresh window
                    }
                    continue;
                }

                const auto tr0 = std::chrono::steady_clock::now();
                std::chrono::steady_clock::time_point tr1 = tr0, tr2 = tr0;
                if (dspark_dbg) {
                    // Debug path: separate ungraphed propose + graphed verify for stage timing breakdown
                    dspark_propose_block(cur_tok, pos, B);
                    ck_cuda(cudaStreamSynchronize(stream_), "dbg sync1");
                    tr1 = std::chrono::steady_clock::now();
                    verify_b_graphed(pos, B);
                    ck_cuda(cudaStreamSynchronize(stream_), "dbg sync2");
                    tr2 = std::chrono::steady_clock::now();
                } else {
                    // Single unified CUDA Graph for entire propose + verify round
                    dspark_round_graphed(cur_tok, pos, B);
                }

                ck_cuda(cudaMemcpyAsync(h_accept_buf_, d_n_accept_, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_), "D2H n_accept");
                ck_cuda(cudaMemcpyAsync(h_accept_buf_ + 1, d_accept_toks_, B * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_), "D2H accept_toks");
                ck_cuda(cudaMemcpyAsync(h_accept_buf_ + 1 + kDsparkBlock, d_verify_toks_, B * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_), "D2H verify_toks");
                ck_cuda(cudaStreamSynchronize(stream_), "dspark verify sync");
                const auto tr3 = std::chrono::steady_clock::now();

                const int k = std::clamp(static_cast<int>(h_accept_buf_[0]), 1, B);
                const int32_t* acc_toks = h_accept_buf_ + 1;
                const int32_t* ver_toks = h_accept_buf_ + 1 + kDsparkBlock;

                // 3) 1-kernel exact rollback of target conv_states to committed depth k, commit DSpark KV + f_rnn
                if (k < B) {
                    rollback_verify_conv_states(k);
                }
                dspark_store_context_kv(k, pos);
                dspark_update_f_rnn(k - 1);
                if (dspark_dbg) {
                    ck_cuda(cudaStreamSynchronize(stream_), "dbg sync4");
                    const auto tr4 = std::chrono::steady_clock::now();
                    std::fprintf(stderr,
                        "[DSPARK_DBG B=%d pos=%d k=%d] draft=%.2fms verify=%.2fms d2h=%.2fms commit=%.2fms\n",
                        B, pos, k,
                        std::chrono::duration<double, std::milli>(tr1 - tr0).count(),
                        std::chrono::duration<double, std::milli>(tr2 - tr1).count(),
                        std::chrono::duration<double, std::milli>(tr3 - tr2).count(),
                        std::chrono::duration<double, std::milli>(tr4 - tr3).count());
                    std::fflush(stderr);
                }

                for (int i = 0; i < k; ++i) {
                    resident_tokens_.push_back(ver_toks[i]);
                }
                pos += k;
                st.spec_rounds   += 1;
                st.spec_drafted  += n_spec;
                st.spec_accepted += (k - 1);
                st.spec_emitted  += k;

                // Update adaptive gate: calibrated for fast round_ms (~12ms / ~6.6ms = 1.85 break-even)
                ema_emit = 0.65f * ema_emit + 0.35f * static_cast<float>(k);
                const float gate_thr = (B >= 7) ? 2.00f : 1.75f;
                if (adaptive && ema_emit < gate_thr && k == 1) {
                    plain_cooldown = 16;
                }

                // 4) Emit all k verified tokens (stop cleanly if EOS/stop/max_gen hit mid-block)
                for (int i = 0; i < k; ++i) {
                    keep_going = emit_one_token(acc_toks[i]);
                    if (!keep_going) {
                        if (i + 1 < k) resident_tokens_.clear();
                        break;
                    }
                }
                cur_tok = acc_toks[k - 1];
            }
            // Fallback tail if near max_ctx_ (keep DSpark KV + f_rnn 100% synced with resident_tokens_!)
            while (keep_going && pos < max_ctx_) {
                const int32_t next_tok = forward_t1_dspark_graphed(cur_tok, pos);
                resident_tokens_.push_back(cur_tok);
                ++pos;
                st.spec_rounds    += 1;
                st.spec_emitted   += 1;
                st.t1_tail_rounds += 1;
                cur_tok = next_tok;
                keep_going = emit_one_token(cur_tok);
            }
            if (!utf8_carry.empty() && ctx.callback) {
                (void)ctx.callback(utf8_carry);
            }
            ck_cuda(cudaStreamSynchronize(stream_), "dspark end sync");
            state_guard.committed = true;
            const auto t_dec1 = std::chrono::steady_clock::now();
            st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            return st;
        }

        for (int step = 0; step < max_gen; ++step) {
            const int32_t next_tok = sample_next_token(req, pos, base_seed, need_penalties);

            if (req.logprobs) {
                ck_cuda(cudaMemcpyAsync(
                    h_logits_tmp.data(), d_logits_, static_cast<size_t>(V_unpad_) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_), "D2H logits");
                ck_cuda(cudaStreamSynchronize(stream_), "logits sync");
                RunnerServiceKit::record_token_logprob_from_logits(
                    req, *tok_, h_logits_tmp.data(), V_unpad_, next_tok, st);
            }

            if (!emit_one_token(next_tok)) {
                break;
            }

            if (need_penalties) {
                optc::shared_fp8_sampler::increment_token_counts(
                    d_token_counts_, d_out_tok_, 1, V_unpad_, stream_);
            }

            // Advance 1 token if more steps remain
            if (step + 1 < max_gen && pos < max_ctx_) {
                if (!trace_enabled_ && !profile_enabled_ && !dspark_loaded_) {
                    forward_t1_graphed(next_tok, pos);
                } else {
                    forward_chunk(&next_tok, 1, pos, /*compute_logits=*/true, /*capture_taps=*/dspark_loaded_);
                    if (dspark_loaded_) {
                        dspark_store_context_kv(1, pos);
                        dspark_update_f_rnn(0);
                    }
                }
                resident_tokens_.push_back(next_tok);
                ++pos;
            }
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

    void on_clear_caches() override {
        std::lock_guard<std::mutex> lk(gen_mu_);
        reset_state_gpu();
    }

    RunnerDiagnostics on_diagnostics() override {
        RunnerDiagnostics d;
        d.k8v8_or_k4v4_only = use_fp8_kv_;
        d.leaked_bf16_snapshot_bytes = 0;
        return d;
    }

    std::string on_health_extra_json() const override {
        const std::string da = dspark_loaded_
            ? ("dspark_3l_b" + std::to_string(dspark_block_))
            : "none";
        return "\"inkling2_loop\":true,\"loop_passes\":" + std::to_string(loop_passes_) +
               ",\"effective_layers\":" + std::to_string(n_eff_layers_) +
               ",\"drafter_dspark\":" + (dspark_loaded_ ? "true" : "false") +
               ",\"drafter_arch\":\"" + da + "\"";
    }

private:
    struct StreamCaptureGuard {
        cudaStream_t stream = nullptr;
        bool active = false;
        explicit StreamCaptureGuard(cudaStream_t s) : stream(s), active(true) {}
        void release() noexcept { active = false; }
        ~StreamCaptureGuard() {
            if (active && stream) {
                cudaGraph_t tmp = nullptr;
                if (cudaStreamEndCapture(stream, &tmp) == cudaSuccess && tmp) {
                    cudaGraphDestroy(tmp);
                }
            }
        }
    };

    int phys_layer_for_eff(int eff_li) const noexcept {
        if (eff_li < n_layers_) return eff_li;
        const int rem = eff_li - n_layers_;
        return loop_start_ + (rem % n_loop_);
    }

    void allocate_kv_and_conv_slabs() {
        kv_slices_.resize(static_cast<size_t>(n_eff_layers_));
        conv_slices_.resize(static_cast<size_t>(n_eff_layers_));

        // Layout KV slab: SWA layers carry `kMaxChunk` wrap-around headroom so multi-token
        // prefill chunks (T<=1024) and speculative verify blocks (B<=8) NEVER overwrite live
        // historical window slots before attention reads them!
        size_t kv_off = 0;
        for (int eff = 0; eff < n_eff_layers_; ++eff) {
            const int li = phys_layer_for_eff(eff);
            const bool is_full = layers_[static_cast<size_t>(li)].is_full;
            const int cap = is_full ? max_ctx_ : (swa_win_ + kMaxChunk);
            kv_slices_[static_cast<size_t>(eff)].is_full = is_full;
            kv_slices_[static_cast<size_t>(eff)].cap     = cap;

            const size_t elem_b = use_fp8_kv_ ? 1ULL : 2ULL;
            const size_t kv_b   = static_cast<size_t>(cap) * n_kv_ * D_ * elem_b;
            const size_t sc_b   = use_fp8_kv_ ? (static_cast<size_t>(cap) * n_kv_ * sizeof(float)) : 0ULL;
            kv_off = align256(kv_off) + align256(kv_b); // K
            kv_off = align256(kv_off) + align256(kv_b); // V
            if (use_fp8_kv_) {
                kv_off = align256(kv_off) + align256(sc_b); // K_sc
                kv_off = align256(kv_off) + align256(sc_b); // V_sc
            }
        }
        kv_slab_bytes_ = align256(kv_off);
        ck_cuda(cudaMalloc(&d_kv_slab_, kv_slab_bytes_), "cudaMalloc(kv_slab)");

        uint8_t* kp = static_cast<uint8_t*>(d_kv_slab_);
        kv_off = 0;
        for (int eff = 0; eff < n_eff_layers_; ++eff) {
            auto& s = kv_slices_[static_cast<size_t>(eff)];
            const size_t elem_b = use_fp8_kv_ ? 1ULL : 2ULL;
            const size_t kv_b   = static_cast<size_t>(s.cap) * n_kv_ * D_ * elem_b;
            const size_t sc_b   = use_fp8_kv_ ? (static_cast<size_t>(s.cap) * n_kv_ * sizeof(float)) : 0ULL;
            kv_off = align256(kv_off); s.K = kp + kv_off; kv_off += align256(kv_b);
            kv_off = align256(kv_off); s.V = kp + kv_off; kv_off += align256(kv_b);
            if (use_fp8_kv_) {
                kv_off = align256(kv_off); s.K_sc = reinterpret_cast<float*>(kp + kv_off); kv_off += align256(sc_b);
                kv_off = align256(kv_off); s.V_sc = reinterpret_cast<float*>(kp + kv_off); kv_off += align256(sc_b);
            }
        }

        // Layout Conv state slab
        const size_t c_kv   = static_cast<size_t>(n_kv_ * D_) * 3ULL * sizeof(float);
        const size_t c_h    = static_cast<size_t>(H_) * 3ULL * sizeof(float);
        const size_t per_sl = align256(c_kv) * 2ULL + align256(c_h) * 2ULL;
        conv_slab_bytes_ = per_sl * static_cast<size_t>(n_eff_layers_);
        ck_cuda(cudaMalloc(&d_conv_slab_, conv_slab_bytes_), "cudaMalloc(conv_slab)");
        ck_cuda(cudaMemset(d_conv_slab_, 0, conv_slab_bytes_), "cudaMemset(conv_slab)");

        uint8_t* cp = static_cast<uint8_t*>(d_conv_slab_);
        for (int eff = 0; eff < n_eff_layers_; ++eff) {
            auto& cs = conv_slices_[static_cast<size_t>(eff)];
            uint8_t* base = cp + static_cast<size_t>(eff) * per_sl;
            cs.k_state    = reinterpret_cast<float*>(base);
            cs.v_state    = reinterpret_cast<float*>(base + align256(c_kv));
            cs.attn_state = reinterpret_cast<float*>(base + align256(c_kv) * 2ULL);
            cs.mlp_state  = reinterpret_cast<float*>(base + align256(c_kv) * 2ULL + align256(c_h));
        }
    }

    void allocate_scratch_slab() {
        const size_t T = kMaxChunk;
        const size_t bf_TH = T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
        const size_t bf_TQ = T * static_cast<size_t>(n_q_ * D_) * sizeof(__nv_bfloat16);
        const size_t bf_TK = T * static_cast<size_t>(n_kv_ * D_) * sizeof(__nv_bfloat16);
        const size_t bf_TR = T * static_cast<size_t>(n_q_ * d_rel_) * sizeof(__nv_bfloat16);

        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            off = align256(off);
            const size_t cur = off;
            off += align256(bytes);
            return cur;
        };

        const size_t o_blk_states = reserve(5ULL * bf_TH);
        const size_t o_prev_blk   = reserve(2ULL * bf_TH);
        const size_t o_h          = reserve(bf_TH);
        const size_t o_pre_h      = reserve(bf_TH);
        const size_t o_prev_h     = reserve(bf_TH);
        const size_t o_res_mid    = reserve(bf_TH);
        const size_t o_attn_out   = reserve(bf_TH);
        const size_t o_mlp_out    = reserve(bf_TH);
        const size_t o_q_in       = reserve(bf_TH);
        const size_t o_k_in       = reserve(bf_TH);
        const size_t o_v_in       = reserve(bf_TH);
        const size_t o_h_mlp      = reserve(bf_TH);
        const size_t o_mlp_in     = reserve(bf_TH);
        const size_t o_msgs       = reserve(4ULL * bf_TH);
        const size_t o_mixed      = reserve(3ULL * bf_TH);
        const size_t o_Q          = reserve(bf_TQ);
        const size_t o_gate       = reserve(bf_TQ);
        const size_t o_attn_cat   = reserve(bf_TQ);
        const size_t o_K          = reserve(bf_TK);
        const size_t o_V          = reserve(bf_TK);
        const size_t o_R          = reserve(bf_TR);
        const size_t o_dyn_k      = reserve(T * 32ULL * sizeof(float));
        const size_t o_dyn_v      = reserve(T * 32ULL * sizeof(float));
        const size_t o_sinks      = reserve(T * static_cast<size_t>(n_q_) * sizeof(float));
        const size_t o_top_idx    = reserve(T * 8ULL * sizeof(int32_t));
        const size_t o_top_w      = reserve(T * 8ULL * sizeof(float));
        const size_t o_moe_mid    = reserve(T * 8ULL * static_cast<size_t>(moe_I_) * sizeof(__nv_bfloat16));
        const size_t o_x_fp8      = reserve(T * static_cast<size_t>(n_q_ * D_) * sizeof(uint8_t));
        const size_t o_x_sc       = reserve(T * sizeof(float));
        const size_t o_logits     = reserve(static_cast<size_t>(V_unpad_) * sizeof(float));
        const size_t o_tok_ids    = reserve(T * sizeof(int32_t));
        const size_t o_pos_ids    = reserve(sizeof(int32_t));
        const size_t o_out_tok    = reserve(sizeof(int32_t));
        const size_t o_blk_val    = reserve(256ULL * 64ULL * sizeof(float));
        const size_t o_blk_idx    = reserve(256ULL * 64ULL * sizeof(int32_t));
        const size_t o_tok_counts = reserve(static_cast<size_t>(V_unpad_) * sizeof(int32_t));
        // Pass-1 high-throughput scratch (MessageGate, Router, Split-KV, Grouped TC MoE, T=1 Graph args)
        const size_t o_mg_cat     = reserve(T * static_cast<size_t>(2 * H_) * sizeof(__nv_bfloat16));
        const size_t o_mg_mid     = reserve(T * static_cast<size_t>(loop_rank_) * sizeof(float));
        const size_t o_mg_fg      = reserve(T * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_mg_mg      = reserve(T * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_tmp_h      = reserve(T * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_rtr_f32    = reserve(T * static_cast<size_t>(H_) * sizeof(float));
        const size_t o_rtr_log    = reserve(T * static_cast<size_t>(n_exp_) * sizeof(float));
        const size_t o_part_m     = reserve(static_cast<size_t>(kDsparkBlock) * static_cast<size_t>(n_q_) * 8ULL * sizeof(float));
        const size_t o_part_l     = reserve(static_cast<size_t>(kDsparkBlock) * static_cast<size_t>(n_q_) * 8ULL * sizeof(float));
        const size_t o_part_o     = reserve(static_cast<size_t>(kDsparkBlock) * static_cast<size_t>(n_q_) * 8ULL * static_cast<size_t>(D_) * sizeof(float));
        const size_t o_sorted_tk  = reserve(T * 8ULL * sizeof(int32_t));
        const size_t o_tk_to_slot = reserve(T * 8ULL * sizeof(int32_t));
        const size_t o_moe_tiles  = reserve(static_cast<size_t>(kMaxMoeTiles) * sizeof(optc::inkling2::MoeTileDesc));
        const size_t o_num_tiles  = reserve(sizeof(int32_t));
        const size_t o_x_sorted   = reserve(T * 8ULL * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_out_sorted = reserve(T * 8ULL * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_step_args  = reserve(4ULL * sizeof(int32_t));

        ck_cuda(cudaMalloc(&d_scratch_slab_, off), "cudaMalloc(scratch)");
        uint8_t* p = static_cast<uint8_t*>(d_scratch_slab_);

        d_block_states_ = reinterpret_cast<__nv_bfloat16*>(p + o_blk_states);
        d_prev_blk_     = reinterpret_cast<__nv_bfloat16*>(p + o_prev_blk);
        d_h_            = reinterpret_cast<__nv_bfloat16*>(p + o_h);
        d_pre_h_        = reinterpret_cast<__nv_bfloat16*>(p + o_pre_h);
        d_prev_h_       = reinterpret_cast<__nv_bfloat16*>(p + o_prev_h);
        d_res_mid_      = reinterpret_cast<__nv_bfloat16*>(p + o_res_mid);
        d_attn_out_     = reinterpret_cast<__nv_bfloat16*>(p + o_attn_out);
        d_mlp_out_      = reinterpret_cast<__nv_bfloat16*>(p + o_mlp_out);
        d_q_in_         = reinterpret_cast<__nv_bfloat16*>(p + o_q_in);
        d_k_in_         = reinterpret_cast<__nv_bfloat16*>(p + o_k_in);
        d_v_in_         = reinterpret_cast<__nv_bfloat16*>(p + o_v_in);
        d_h_mlp_        = reinterpret_cast<__nv_bfloat16*>(p + o_h_mlp);
        d_mlp_in_       = reinterpret_cast<__nv_bfloat16*>(p + o_mlp_in);
        d_msgs_         = reinterpret_cast<__nv_bfloat16*>(p + o_msgs);
        d_mixed_        = reinterpret_cast<__nv_bfloat16*>(p + o_mixed);
        d_Q_            = reinterpret_cast<__nv_bfloat16*>(p + o_Q);
        d_gate_         = reinterpret_cast<__nv_bfloat16*>(p + o_gate);
        d_attn_cat_     = reinterpret_cast<__nv_bfloat16*>(p + o_attn_cat);
        d_K_            = reinterpret_cast<__nv_bfloat16*>(p + o_K);
        d_V_            = reinterpret_cast<__nv_bfloat16*>(p + o_V);
        d_R_            = reinterpret_cast<__nv_bfloat16*>(p + o_R);
        d_dyn_k_        = reinterpret_cast<float*>(p + o_dyn_k);
        d_dyn_v_        = reinterpret_cast<float*>(p + o_dyn_v);
        d_sinks_        = reinterpret_cast<float*>(p + o_sinks);
        d_top_idx_      = reinterpret_cast<int32_t*>(p + o_top_idx);
        d_top_w_        = reinterpret_cast<float*>(p + o_top_w);
        d_moe_mid_      = reinterpret_cast<__nv_bfloat16*>(p + o_moe_mid);
        d_x_fp8_        = reinterpret_cast<uint8_t*>(p + o_x_fp8);
        d_x_sc_         = reinterpret_cast<float*>(p + o_x_sc);
        d_logits_       = reinterpret_cast<float*>(p + o_logits);
        d_tok_ids_      = reinterpret_cast<int32_t*>(p + o_tok_ids);
        d_pos_ids_      = reinterpret_cast<int32_t*>(p + o_pos_ids);
        d_out_tok_      = reinterpret_cast<int32_t*>(p + o_out_tok);
        d_blk_val_      = reinterpret_cast<float*>(p + o_blk_val);
        d_blk_idx_      = reinterpret_cast<int32_t*>(p + o_blk_idx);
        d_token_counts_ = reinterpret_cast<int32_t*>(p + o_tok_counts);
        d_mg_cat_       = reinterpret_cast<__nv_bfloat16*>(p + o_mg_cat);
        d_mg_mid_       = reinterpret_cast<float*>(p + o_mg_mid);
        d_mg_fg_        = reinterpret_cast<float*>(p + o_mg_fg);
        d_mg_mg_        = reinterpret_cast<float*>(p + o_mg_mg);
        d_tmp_h_        = reinterpret_cast<__nv_bfloat16*>(p + o_tmp_h);
        d_rtr_f32_      = reinterpret_cast<float*>(p + o_rtr_f32);
        d_rtr_logits_   = reinterpret_cast<float*>(p + o_rtr_log);
        d_attn_part_m_  = reinterpret_cast<float*>(p + o_part_m);
        d_attn_part_l_  = reinterpret_cast<float*>(p + o_part_l);
        d_attn_part_o_  = reinterpret_cast<float*>(p + o_part_o);
        d_sorted_tk_    = reinterpret_cast<int32_t*>(p + o_sorted_tk);
        d_tk_to_slot_   = reinterpret_cast<int32_t*>(p + o_tk_to_slot);
        d_moe_tiles_    = reinterpret_cast<optc::inkling2::MoeTileDesc*>(p + o_moe_tiles);
        d_num_tiles_    = reinterpret_cast<int32_t*>(p + o_num_tiles);
        d_x_sorted_     = reinterpret_cast<__nv_bfloat16*>(p + o_x_sorted);
        d_out_sorted_   = reinterpret_cast<__nv_bfloat16*>(p + o_out_sorted);
        d_step_args_    = reinterpret_cast<int32_t*>(p + o_step_args);

        ck_cuda(cudaHostAlloc(&h_out_tok_, sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc");
        ck_cuda(cudaHostAlloc(&h_step_args_, 2 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc(step)");
    }

    void reset_state_gpu() {
        resident_tokens_.clear();
        ck_cuda(cudaMemsetAsync(d_conv_slab_, 0, conv_slab_bytes_, stream_), "reset conv_slab");
    }

    void run_fp8_linear(
        const __nv_bfloat16* X, const Fp8LinearW& W, __nv_bfloat16* Y,
        int T, int N, int K, bool x_already_fp8 = false)
    {
        if (T < moe_tc_min_t_) {
            optc::shared_fp8_sampler::fp8_e4m3_gemm_decode(
                X, W.fp8, W.sc, Y, T, N, K, stream_);
        } else {
            optc::shared_fp8_sampler::fp8_e4m3_gemm_prefill(
                X, W.fp8, W.sc, Y, T, N, K, stream_, d_x_fp8_, d_x_sc_, x_already_fp8);
        }
    }

    float debug_last_tok_l2(const __nv_bfloat16* buf, int T) {
        ck_cuda(cudaStreamSynchronize(stream_), "trace sync");
        std::vector<uint16_t> row(static_cast<size_t>(H_));
        ck_cuda(cudaMemcpy(row.data(), buf + static_cast<size_t>(T - 1) * H_,
                           static_cast<size_t>(H_) * sizeof(uint16_t), cudaMemcpyDeviceToHost), "trace D2H");
        double ss = 0.0;
        for (uint16_t bits : row) {
            uint32_t u = static_cast<uint32_t>(bits) << 16;
            float v;
            std::memcpy(&v, &u, sizeof(v));
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(ss));
    }

    void run_message_gate_norm(
        const __nv_bfloat16* h_in,
        const __nv_bfloat16* m_in,
        const MessageGateW&  ctrl,
        const float*         norm_w,
        __nv_bfloat16*       out,
        int T)
    {
        using namespace optc::inkling2;
        inkling2_msg_gate_prep_cat_kernel<<<T, 256, 0, stream_>>>(h_in, m_in, d_mg_cat_, H_, eps_);
        if (T == 1) {
            inkling2_msg_gate_down_t1_kernel<<<loop_rank_, 128, 0, stream_>>>(
                d_mg_cat_, ctrl.down, d_mg_mid_, 2 * H_, loop_rank_);
            inkling2_msg_gate_up_apply_t1_kernel<<<(H_ + 15) / 16, 128, 0, stream_>>>(
                h_in, m_in, d_mg_mid_, ctrl.forget, ctrl.gain, d_tmp_h_, H_, loop_rank_);
            inkling2_rmsnorm_kernel<<<1, 256, 0, stream_>>>(d_tmp_h_, norm_w, out, H_, eps_);
        } else if (T <= kDsparkBlock) {
            // 512-CTA 4-warp cooperative down + 1-read up_apply
            inkling2_msg_gate_down_batch_kernel<<<dim3(loop_rank_, T), 128, 0, stream_>>>(
                d_mg_cat_, ctrl.down, d_mg_mid_, T, 2 * H_, loop_rank_);
            inkling2_msg_gate_up_apply_batch_kernel<kDsparkBlock><<<(H_ + 15) / 16, 128, 0, stream_>>>(
                h_in, m_in, d_mg_mid_, ctrl.forget, ctrl.gain, d_tmp_h_, T, H_, loop_rank_);
            inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_tmp_h_, norm_w, out, H_, eps_);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            ck_cublas(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                loop_rank_, T, 2 * H_,
                &alpha,
                ctrl.down, CUDA_R_16BF, 2 * H_,
                d_mg_cat_, CUDA_R_16BF, 2 * H_,
                &beta,
                d_mg_mid_, CUDA_R_32F, loop_rank_,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "mg_down");
            ck_cublas(cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                H_, T, loop_rank_,
                &alpha,
                ctrl.forget, loop_rank_,
                d_mg_mid_,   loop_rank_,
                &beta,
                d_mg_fg_, H_), "mg_forget");
            ck_cublas(cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                H_, T, loop_rank_,
                &alpha,
                ctrl.gain, loop_rank_,
                d_mg_mid_, loop_rank_,
                &beta,
                d_mg_mg_, H_), "mg_gain");
            inkling2_msg_gate_combine_rmsnorm_kernel<<<T, 256, 0, stream_>>>(
                h_in, m_in, d_mg_fg_, d_mg_mg_, norm_w, out, H_, eps_);
        }
    }

    void run_static_sconv(__nv_bfloat16* x_buf, float* conv_state, const float* w, int T, int C) {
        using namespace optc::inkling2;
        if (T < moe_tc_min_t_) {
            inkling2_static_sconv_kernel<<<(C + 255) / 256, 256, 0, stream_>>>(x_buf, conv_state, w, T, C);
        } else {
            inkling2_static_sconv_prefill_kernel<<<dim3((C + 255) / 256, T), 256, 0, stream_>>>(
                x_buf, conv_state, w, d_tmp_h_, T, C);
            inkling2_sconv_update_state_kernel<<<(C + 255) / 256, 256, 0, stream_>>>(x_buf, conv_state, T, C);
            ck_cuda(cudaMemcpyAsync(x_buf, d_tmp_h_, static_cast<size_t>(T) * C * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_), "sconv copy back");
        }
    }

    void run_dynamic_sconv(
        __nv_bfloat16* x_buf, float* conv_state, const float* static_w, const float* dyn_w,
        int T, int C, int head_dim)
    {
        using namespace optc::inkling2;
        if (T < moe_tc_min_t_) {
            inkling2_dynamic_sconv_kernel<<<(C + 255) / 256, 256, 0, stream_>>>(
                x_buf, conv_state, static_w, dyn_w, T, C, head_dim);
        } else {
            inkling2_dynamic_sconv_prefill_kernel<<<dim3((C + 255) / 256, T), 256, 0, stream_>>>(
                x_buf, conv_state, static_w, dyn_w, d_tmp_h_, T, C, head_dim);
            inkling2_sconv_update_state_kernel<<<(C + 255) / 256, 256, 0, stream_>>>(x_buf, conv_state, T, C);
            ck_cuda(cudaMemcpyAsync(x_buf, d_tmp_h_, static_cast<size_t>(T) * C * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_), "dyn sconv copy back");
        }
    }

    void run_router(const __nv_bfloat16* x, const LayerWeights& L, int T) {
        using namespace optc::inkling2;
        if (T == 1) {
            inkling2_router_dot_t1_kernel<<<n_exp_, 32, 0, stream_>>>(
                x, L.router_w, d_rtr_logits_, H_, n_exp_);
        } else if (T <= kDsparkBlock) {
            // 1024-CTA 4-warp cooperative router dot
            inkling2_router_dot_batch_kernel<<<dim3(n_exp_, T), 128, 0, stream_>>>(
                x, L.router_w, d_rtr_logits_, T, H_, n_exp_);
        } else {
            const int n = T * H_;
            inkling2_bf16_to_fp32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(x, d_rtr_f32_, n);
            const float alpha = 1.0f, beta = 0.0f;
            ck_cublas(cublasSgemm(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                n_exp_, T, H_,
                &alpha,
                L.router_w, H_,
                d_rtr_f32_, H_,
                &beta,
                d_rtr_logits_, n_exp_), "router_sgemm");
        }
        inkling2_router_pick8_kernel<<<T, 32, 0, stream_>>>(
            d_rtr_logits_, L.router_b, d_top_idx_, d_top_w_, n_exp_, route_scale_);
    }

    void run_layer(
        int li, int eff_li, int T, int pos_offset, bool use_dev_pos,
        int& n_blk, const __nv_bfloat16* msgs_4TH, bool record_verify_conv = false)
    {
        using namespace optc::inkling2;
        const bool do_prof = profile_enabled_ && !use_dev_pos;
        auto mark = [&](double& accum) {
            if (!do_prof) return;
            cudaStreamSynchronize(stream_);
            const auto now = std::chrono::steady_clock::now();
            accum += std::chrono::duration<double, std::milli>(now - prof_t_).count();
            prof_t_ = now;
        };
        if (do_prof) {
            cudaStreamSynchronize(stream_);
            prof_t_ = std::chrono::steady_clock::now();
        }
        const auto& L = layers_[static_cast<size_t>(li)];
        const auto& kv = kv_slices_[static_cast<size_t>(eff_li)];
        const auto& cv = conv_slices_[static_cast<size_t>(eff_li)];
        const bool is_boundary = (li % n_blk_layers_ == 0);
        const size_t TH_bytes = static_cast<size_t>(T) * H_ * sizeof(__nv_bfloat16);
        const int32_t* d_pos_ptr = d_step_args_ + 1;

        // 1) AttnRes input mixing -> q_h, k_h, v_h
        const __nv_bfloat16* q_h = d_h_;
        const __nv_bfloat16* k_h = d_h_;
        const __nv_bfloat16* v_h = d_h_;
        if (li > 0) {
            if (L.is_full) {
                inkling2_attn_res_mix_kernel<<<dim3(T, 3), 256, 0, stream_>>>(
                    d_block_states_, 0, n_blk, kMaxChunk, d_h_, L.attn_res_q, d_mixed_, T, H_, 3, eps_);
                q_h = d_mixed_;
                k_h = d_mixed_ + static_cast<size_t>(T) * H_;
                v_h = d_mixed_ + static_cast<size_t>(2 * T) * H_;
            } else {
                inkling2_attn_res_mix_kernel<<<dim3(T, 1), 256, 0, stream_>>>(
                    d_block_states_, 0, n_blk, kMaxChunk, d_h_, L.attn_res_q, d_mixed_, T, H_, 1, eps_);
                q_h = k_h = v_h = d_mixed_;
            }
        }

        // 2) Loop Message Gates + Pre-Attn RMSNorm (170-SM parallel T=1 / cuBLAS T>1!)
        bool shared_qkv_in = false;
        const __nv_bfloat16* q_in = d_q_in_;
        const __nv_bfloat16* k_in = d_k_in_;
        const __nv_bfloat16* v_in = d_v_in_;

        if (!L.is_full) {
            if (msgs_4TH == nullptr) {
                inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(q_h, L.attn_norm, d_q_in_, H_, eps_);
                k_in = v_in = d_q_in_;
                shared_qkv_in = true;
            } else {
                const __nv_bfloat16* mq = msgs_4TH;
                const __nv_bfloat16* mk = msgs_4TH + static_cast<size_t>(T) * H_;
                const __nv_bfloat16* mv = msgs_4TH + static_cast<size_t>(2 * T) * H_;
                run_message_gate_norm(q_h, mq, L.ctrl_q, L.attn_norm, d_q_in_, T);
                run_message_gate_norm(k_h, mk, L.ctrl_k, L.attn_norm, d_k_in_, T);
                run_message_gate_norm(v_h, mv, L.ctrl_v, L.attn_norm, d_v_in_, T);
            }
        } else {
            if (msgs_4TH == nullptr) {
                inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(q_h, L.q_input_norm, d_q_in_, H_, eps_);
                inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(k_h, L.k_input_norm, d_k_in_, H_, eps_);
                inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(v_h, L.v_input_norm, d_v_in_, H_, eps_);
            } else {
                const __nv_bfloat16* mq = msgs_4TH;
                const __nv_bfloat16* mk = msgs_4TH + static_cast<size_t>(T) * H_;
                const __nv_bfloat16* mv = msgs_4TH + static_cast<size_t>(2 * T) * H_;
                run_message_gate_norm(q_h, mq, L.ctrl_q, L.q_input_norm, d_q_in_, T);
                run_message_gate_norm(k_h, mk, L.ctrl_k, L.k_input_norm, d_k_in_, T);
                run_message_gate_norm(v_h, mv, L.ctrl_v, L.v_input_norm, d_v_in_, T);
            }
        }

        // 3) Attention projections (Blackwell FP8-E4M3 GEMV / m16n8k32 TC!)
        mark(prof_.attn_res_and_gate_ms);
        run_fp8_linear(q_in, L.wq,   d_Q_,    T, n_q_ * D_,     H_, /*x_already_fp8=*/false);
        run_fp8_linear(q_in, L.gate, d_gate_, T, n_q_ * D_,     H_, /*x_already_fp8=*/true);
        run_fp8_linear(q_in, L.wr,   d_R_,    T, n_q_ * d_rel_, H_, /*x_already_fp8=*/true);
        run_fp8_linear(k_in, L.wk,   d_K_,    T, n_kv_ * D_,    H_, /*x_already_fp8=*/shared_qkv_in);
        run_fp8_linear(v_in, L.wv,   d_V_,    T, n_kv_ * D_,    H_, /*x_already_fp8=*/shared_qkv_in);
        mark(prof_.dense_qkv_ms);

        // Scaled L2 Clip (+ LogScale on Full layers) for Q and R
        const int clip_blks = (T * n_q_ + 3) / 4;
        if (use_dev_pos && T == 1) {
            inkling2_scaled_l2_clip_t1_dev_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_Q_, L.q_scale, d_pos_ptr, n_q_, D_, qk_clip_, L.is_full, log_n_floor_, log_alpha_);
            inkling2_scaled_l2_clip_t1_dev_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_R_, L.rel_scale, d_pos_ptr, n_q_, d_rel_, rel_clip_, L.is_full, log_n_floor_, log_alpha_);
        } else if (use_dev_pos) {
            inkling2_scaled_l2_clip_batch_dev_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_Q_, L.q_scale, d_pos_ptr, T, n_q_, D_, qk_clip_, L.is_full, log_n_floor_, log_alpha_);
            inkling2_scaled_l2_clip_batch_dev_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_R_, L.rel_scale, d_pos_ptr, T, n_q_, d_rel_, rel_clip_, L.is_full, log_n_floor_, log_alpha_);
        } else {
            inkling2_scaled_l2_clip_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_Q_, L.q_scale, T, n_q_, D_, qk_clip_, pos_offset, L.is_full, log_n_floor_, log_alpha_);
            inkling2_scaled_l2_clip_kernel<<<clip_blks, 128, 0, stream_>>>(
                d_R_, L.rel_scale, T, n_q_, d_rel_, rel_clip_, pos_offset, L.is_full, log_n_floor_, log_alpha_);
        }

        // K & V causal short-convolutions (fused record on verify, 2D parallel on prefill!)
        const int C_kv = n_kv_ * D_;
        if (L.is_full) {
            const int dw_blks = (T * 32 + 3) / 4;
            inkling2_small_fp32_proj_kernel<<<dw_blks, 128, 0, stream_>>>(k_in, L.k_sconv_wproj, d_dyn_k_, T, 32, H_);
            inkling2_small_fp32_proj_kernel<<<dw_blks, 128, 0, stream_>>>(v_in, L.v_sconv_wproj, d_dyn_v_, T, 32, H_);
            if (record_verify_conv) {
                inkling2_dynamic_sconv_record_kernel<<<(C_kv + 255) / 256, 256, 0, stream_>>>(
                    d_K_, cv.k_state, L.k_sconv_static_w, d_dyn_k_, verify_conv_hist_ptr(eff_li, 0), T, C_kv, D_);
                inkling2_dynamic_sconv_record_kernel<<<(C_kv + 255) / 256, 256, 0, stream_>>>(
                    d_V_, cv.v_state, L.v_sconv_static_w, d_dyn_v_, verify_conv_hist_ptr(eff_li, 1), T, C_kv, D_);
            } else {
                run_dynamic_sconv(d_K_, cv.k_state, L.k_sconv_static_w, d_dyn_k_, T, C_kv, D_);
                run_dynamic_sconv(d_V_, cv.v_state, L.v_sconv_static_w, d_dyn_v_, T, C_kv, D_);
            }
        } else {
            if (record_verify_conv) {
                inkling2_static_sconv_record_kernel<<<(C_kv + 255) / 256, 256, 0, stream_>>>(
                    d_K_, cv.k_state, L.k_sconv_w, verify_conv_hist_ptr(eff_li, 0), T, C_kv);
                inkling2_static_sconv_record_kernel<<<(C_kv + 255) / 256, 256, 0, stream_>>>(
                    d_V_, cv.v_state, L.v_sconv_w, verify_conv_hist_ptr(eff_li, 1), T, C_kv);
            } else {
                run_static_sconv(d_K_, cv.k_state, L.k_sconv_w, T, C_kv);
                run_static_sconv(d_V_, cv.v_state, L.v_sconv_w, T, C_kv);
            }
        }

        // K L2-Clip + V RMSNorm + Store into KV cache
        const int kv_blks = (T * n_kv_ + 3) / 4;
        if (use_dev_pos && T == 1) {
            if (use_fp8_kv_) {
                inkling2_kv_norm_store_fp8_t1_dev_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<uint8_t*>(kv.K), kv.K_sc,
                    static_cast<uint8_t*>(kv.V), kv.V_sc,
                    d_pos_ptr, n_kv_, D_, kv.cap, !L.is_full, qk_clip_, eps_);
            } else {
                inkling2_kv_norm_store_bf16_t1_dev_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<__nv_bfloat16*>(kv.K),
                    static_cast<__nv_bfloat16*>(kv.V),
                    d_pos_ptr, n_kv_, D_, kv.cap, !L.is_full, qk_clip_, eps_);
            }
        } else if (use_dev_pos) {
            if (use_fp8_kv_) {
                inkling2_kv_norm_store_fp8_batch_dev_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<uint8_t*>(kv.K), kv.K_sc,
                    static_cast<uint8_t*>(kv.V), kv.V_sc,
                    d_pos_ptr, T, n_kv_, D_, kv.cap, !L.is_full, qk_clip_, eps_);
            } else {
                inkling2_kv_norm_store_bf16_batch_dev_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<__nv_bfloat16*>(kv.K),
                    static_cast<__nv_bfloat16*>(kv.V),
                    d_pos_ptr, T, n_kv_, D_, kv.cap, !L.is_full, qk_clip_, eps_);
            }
        } else {
            if (use_fp8_kv_) {
                inkling2_kv_norm_store_fp8_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<uint8_t*>(kv.K), kv.K_sc,
                    static_cast<uint8_t*>(kv.V), kv.V_sc,
                    T, n_kv_, D_, pos_offset, kv.cap, !L.is_full, qk_clip_, eps_);
            } else {
                inkling2_kv_norm_store_bf16_kernel<<<kv_blks, 128, 0, stream_>>>(
                    d_K_, d_V_,
                    static_cast<__nv_bfloat16*>(kv.K),
                    static_cast<__nv_bfloat16*>(kv.V),
                    T, n_kv_, D_, pos_offset, kv.cap, !L.is_full, qk_clip_, eps_);
            }
        }

        // Per-token attention sink logits
        inkling2_small_fp32_proj_kernel<<<(T * n_q_ + 3) / 4, 128, 0, stream_>>>(
            q_in, L.sink_proj, d_sinks_, T, n_q_, H_);

        // GQA Attention (FlashDecoding 8-split T=1, FlashAttn2 TC T>16, device-pos batch T=2..8!)
        mark(prof_.sconv_kv_ms);
        if (use_dev_pos && T == 1) {
            constexpr int kSplits = 8;
            if (use_fp8_kv_) {
                inkling2_attn_split_t1_dev_kernel<true, kSplits><<<dim3(kSplits, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_attn_part_m_, d_attn_part_l_, d_attn_part_o_,
                    d_pos_ptr, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            } else {
                inkling2_attn_split_t1_dev_kernel<false, kSplits><<<dim3(kSplits, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, kv.K, nullptr, kv.V, nullptr,
                    d_attn_part_m_, d_attn_part_l_, d_attn_part_o_,
                    d_pos_ptr, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            }
            inkling2_attn_split_reduce_t1_kernel<kSplits><<<n_q_, 128, 0, stream_>>>(
                d_attn_part_m_, d_attn_part_l_, d_attn_part_o_, d_sinks_, d_attn_cat_);
        } else if (use_dev_pos && T <= kDsparkBlock) {
            // Shared-KV Split-KV Batch Attention (8x less KV HBM + 8-way long-context split)
            constexpr int kSplits = 8;
            if (use_fp8_kv_) {
                inkling2_attn_split_batch_dev_kernel<true, kSplits, kDsparkBlock><<<dim3(kSplits, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_attn_part_m_, d_attn_part_l_, d_attn_part_o_,
                    d_pos_ptr, T, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            } else {
                inkling2_attn_split_batch_dev_kernel<false, kSplits, kDsparkBlock><<<dim3(kSplits, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, kv.K, nullptr, kv.V, nullptr,
                    d_attn_part_m_, d_attn_part_l_, d_attn_part_o_,
                    d_pos_ptr, T, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            }
            inkling2_attn_split_reduce_batch_kernel<kSplits><<<dim3(T, n_q_), 128, 0, stream_>>>(
                d_attn_part_m_, d_attn_part_l_, d_attn_part_o_, d_sinks_, d_attn_cat_);
        } else if (T > 16) {
            const dim3 grid((T + 63) / 64, n_q_);
            if (use_fp8_kv_) {
                inkling2_attn_prefill_tc_kernel<true><<<grid, 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, d_sinks_,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_attn_cat_, T, pos_offset, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            } else {
                inkling2_attn_prefill_tc_kernel<false><<<grid, 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, d_sinks_,
                    kv.K, nullptr, kv.V, nullptr,
                    d_attn_cat_, T, pos_offset, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            }
        } else {
            if (use_fp8_kv_) {
                inkling2_attn_forward_kernel<true><<<dim3(T, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, d_sinks_,
                    kv.K, kv.K_sc, kv.V, kv.V_sc,
                    d_attn_cat_, T, pos_offset, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            } else {
                inkling2_attn_forward_kernel<false><<<dim3(T, n_q_), 128, 0, stream_>>>(
                    d_Q_, d_R_, L.rel_proj, d_sinks_,
                    kv.K, nullptr, kv.V, nullptr,
                    d_attn_cat_, T, pos_offset, kv.cap, L.is_full ? 0 : swa_win_, !L.is_full);
            }
        }
        mark(prof_.attn_ms);

        // Sigmoid attention gate + Wo projection + post-attn static sconv
        const int n_cat = T * n_q_ * D_;
        inkling2_sigmoid_gate_mul_kernel<<<(n_cat + 255) / 256, 256, 0, stream_>>>(d_attn_cat_, d_gate_, n_cat);
        run_fp8_linear(d_attn_cat_, L.wo, d_attn_out_, T, H_, n_q_ * D_, /*x_already_fp8=*/false);
        if (record_verify_conv) {
            inkling2_static_sconv_record_kernel<<<(H_ + 255) / 256, 256, 0, stream_>>>(
                d_attn_out_, cv.attn_state, L.attn_sconv_w, verify_conv_hist_ptr(eff_li, 2), T, H_);
        } else {
            run_static_sconv(d_attn_out_, cv.attn_state, L.attn_sconv_w, T, H_);
        }
        mark(prof_.wo_sconv_ms);

        // Block boundary residual update (EXACT match to inkling2_ref_oracle.py!)
        const __nv_bfloat16* res_mid_ptr = nullptr;
        int n_blk_mid = n_blk;
        if (is_boundary) {
            ck_cuda(cudaMemcpyAsync(
                d_block_states_ + static_cast<size_t>(n_blk) * kMaxChunk * H_,
                d_h_, TH_bytes, cudaMemcpyDeviceToDevice, stream_), "boundary block save");
            n_blk_mid = n_blk + 1;
            res_mid_ptr = d_attn_out_;
        } else {
            const int n_th = T * H_;
            inkling2_add_bf16_kernel<<<(n_th + 255) / 256, 256, 0, stream_>>>(d_h_, d_attn_out_, d_res_mid_, n_th);
            res_mid_ptr = d_res_mid_;
        }

        // 4) MLP AttnRes + optional MessageGate + RMSNorm
        inkling2_attn_res_mix_kernel<<<dim3(T, 1), 256, 0, stream_>>>(
            d_block_states_, 0, n_blk_mid, kMaxChunk, res_mid_ptr, L.mlp_res_q, d_h_mlp_, T, H_, 1, eps_);
        if (msgs_4TH != nullptr) {
            const __nv_bfloat16* m_mlp = msgs_4TH + static_cast<size_t>(3 * T) * H_;
            run_message_gate_norm(d_h_mlp_, m_mlp, L.ctrl_mlp, L.mlp_norm, d_mlp_in_, T);
        } else {
            inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_mlp_, L.mlp_norm, d_mlp_in_, H_, eps_);
        }

        // 5) Parallel Sigmoid Top-8 Router + NVFP4 (L0..19) / MXFP8 (L20..23) SiTU-GLU MoE
        mark(prof_.mlp_res_gate_ms);
        run_router(d_mlp_in_, L, T);
        mark(prof_.router_ms);

        if (T == 1) {
            if (L.is_nvfp4) {
                inkling2_moe_nvfp4_w13_situ_kernel<<<dim3((moe_I_ + 3) / 4, 8), 128, 0, stream_>>>(
                    d_mlp_in_, d_top_idx_, L.w13_q4, L.w13_s1, L.w13_s2, d_moe_mid_,
                    1, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_nvfp4_w13_ms);
                inkling2_moe_nvfp4_w2_reduce_kernel<<<dim3((H_ + 3) / 4, 1), 128, 0, stream_>>>(
                    d_moe_mid_, d_top_idx_, d_top_w_, L.w2_q4, L.w2_s1, L.w2_s2, d_mlp_out_, 1, H_, moe_I_);
                mark(prof_.moe_nvfp4_w2_ms);
            } else {
                inkling2_moe_mxfp8_w13_situ_kernel<<<dim3((moe_I_ + 3) / 4, 8), 128, 0, stream_>>>(
                    d_mlp_in_, d_top_idx_, L.w13_mx8, L.w13_mx8_sc, d_moe_mid_,
                    1, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_mxfp8_w13_ms);
                inkling2_moe_mxfp8_w2_reduce_kernel<<<dim3((H_ + 3) / 4, 1), 128, 0, stream_>>>(
                    d_moe_mid_, d_top_idx_, d_top_w_, L.w2_mx8, L.w2_mx8_sc, d_mlp_out_, 1, H_, moe_I_);
                mark(prof_.moe_mxfp8_w2_ms);
            }
        } else if (T < moe_tc_min_t_) {
            // Expert-grouped LDG.128 MoE (`tile_m=8`, half-warp w2, m=1/2 fast paths)
            const int total_tk  = T * 8;
            const int max_tiles = (T <= 8)
                ? std::min(kMaxMoeTiles, std::min(n_exp_, total_tk))
                : std::min(kMaxMoeTiles, std::min(n_exp_, total_tk) + total_tk / 8);
            inkling2_moe_bucket_prep_kernel<<<1, 256, 0, stream_>>>(
                d_top_idx_, d_sorted_tk_, d_tk_to_slot_, d_moe_tiles_, d_num_tiles_, total_tk, n_exp_, max_tiles, 8);
            if (L.is_nvfp4) {
                inkling2_moe_nvfp4_grouped_w13_situ_kernel<<<dim3((moe_I_ + 3) / 4, max_tiles), 128, 0, stream_>>>(
                    d_mlp_in_, d_sorted_tk_, d_moe_tiles_, d_num_tiles_,
                    L.w13_q4, L.w13_s1, L.w13_s2, d_moe_mid_, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_nvfp4_w13_ms);
                inkling2_moe_nvfp4_grouped_w2_kernel<<<dim3((H_ + 7) / 8, max_tiles), 128, 0, stream_>>>(
                    d_moe_mid_, d_moe_tiles_, d_num_tiles_,
                    L.w2_q4, L.w2_s1, L.w2_s2, d_out_sorted_, H_, moe_I_);
                inkling2_moe_scatter_reduce_kernel<<<T, 256, 0, stream_>>>(
                    d_out_sorted_, d_tk_to_slot_, d_top_w_, d_mlp_out_, H_);
                mark(prof_.moe_nvfp4_w2_ms);
            } else {
                inkling2_moe_mxfp8_grouped_w13_situ_kernel<<<dim3((moe_I_ + 3) / 4, max_tiles), 128, 0, stream_>>>(
                    d_mlp_in_, d_sorted_tk_, d_moe_tiles_, d_num_tiles_,
                    L.w13_mx8, L.w13_mx8_sc, d_moe_mid_, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_mxfp8_w13_ms);
                inkling2_moe_mxfp8_grouped_w2_kernel<<<dim3((H_ + 3) / 4, max_tiles), 128, 0, stream_>>>(
                    d_moe_mid_, d_moe_tiles_, d_num_tiles_,
                    L.w2_mx8, L.w2_mx8_sc, d_out_sorted_, H_, moe_I_);
                inkling2_moe_scatter_reduce_kernel<<<T, 256, 0, stream_>>>(
                    d_out_sorted_, d_tk_to_slot_, d_top_w_, d_mlp_out_, H_);
                mark(prof_.moe_mxfp8_w2_ms);
            }
        } else {
            // Grouped Blackwell FP16 TC MoE (`BM=64, BN=32, BK=32`, 2x less HBM weight traffic)
            const int total_tk  = T * 8;
            const int max_tiles = std::min(kMaxMoeTiles, n_exp_ + total_tk / 64 + 1);
            inkling2_moe_bucket_prep_kernel<<<1, 256, 0, stream_>>>(
                d_top_idx_, d_sorted_tk_, d_tk_to_slot_, d_moe_tiles_, d_num_tiles_, total_tk, n_exp_, max_tiles, 64);
            inkling2_moe_gather_x_kernel<<<total_tk, 256, 0, stream_>>>(
                d_mlp_in_, d_sorted_tk_, d_x_sorted_, H_);
            if (L.is_nvfp4) {
                inkling2_moe_nvfp4_tc_w13_situ_kernel<<<dim3(moe_I_ / 32, max_tiles), 128, 0, stream_>>>(
                    d_x_sorted_, d_moe_tiles_, d_num_tiles_, L.w13_q4, L.w13_s1, L.w13_s2,
                    d_moe_mid_, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_nvfp4_w13_ms);
                inkling2_moe_nvfp4_tc_w2_kernel<<<dim3(H_ / 32, max_tiles), 128, 0, stream_>>>(
                    d_moe_mid_, d_moe_tiles_, d_num_tiles_, L.w2_q4, L.w2_s1, L.w2_s2,
                    d_out_sorted_, H_, moe_I_);
                inkling2_moe_scatter_reduce_kernel<<<T, 256, 0, stream_>>>(
                    d_out_sorted_, d_tk_to_slot_, d_top_w_, d_mlp_out_, H_);
                mark(prof_.moe_nvfp4_w2_ms);
            } else {
                inkling2_moe_mxfp8_tc_w13_situ_kernel<<<dim3(moe_I_ / 32, max_tiles), 128, 0, stream_>>>(
                    d_x_sorted_, d_moe_tiles_, d_num_tiles_, L.w13_mx8, L.w13_mx8_sc,
                    d_moe_mid_, H_, moe_I_, gate_beta_, up_beta_);
                mark(prof_.moe_mxfp8_w13_ms);
                inkling2_moe_mxfp8_tc_w2_kernel<<<dim3(H_ / 32, max_tiles), 128, 0, stream_>>>(
                    d_moe_mid_, d_moe_tiles_, d_num_tiles_, L.w2_mx8, L.w2_mx8_sc,
                    d_out_sorted_, H_, moe_I_);
                inkling2_moe_scatter_reduce_kernel<<<T, 256, 0, stream_>>>(
                    d_out_sorted_, d_tk_to_slot_, d_top_w_, d_mlp_out_, H_);
                mark(prof_.moe_mxfp8_w2_ms);
            }
        }

        // Post-MLP static sconv + residual add -> d_h_
        if (record_verify_conv) {
            inkling2_static_sconv_record_kernel<<<(H_ + 255) / 256, 256, 0, stream_>>>(
                d_mlp_out_, cv.mlp_state, L.mlp_sconv_w, verify_conv_hist_ptr(eff_li, 3), T, H_);
        } else {
            run_static_sconv(d_mlp_out_, cv.mlp_state, L.mlp_sconv_w, T, H_);
        }

        const int n_th = T * H_;
        inkling2_add_bf16_kernel<<<(n_th + 255) / 256, 256, 0, stream_>>>(res_mid_ptr, d_mlp_out_, d_h_, n_th);
        mark(prof_.post_mlp_ms);
        n_blk = n_blk_mid;
    }

    void forward_body_on_stream(
        const int32_t* tok_ids_dev, int T, int pos_offset, bool use_dev_pos, bool compute_logits,
        bool capture_taps = false, bool record_verify_conv = false)
    {
        using namespace optc::inkling2;
        const size_t TH_bytes = static_cast<size_t>(T) * H_ * sizeof(__nv_bfloat16);

        // Embed + RMSNorm
        inkling2_embed_rmsnorm_kernel<<<T, 256, 0, stream_>>>(
            tok_ids_dev, w_embed_, w_embed_norm_, d_h_, H_, eps_);

        const bool do_trace = trace_enabled_ && !use_dev_pos && (pos_offset == 0) && compute_logits;
        if (do_trace) {
            std::fprintf(stderr, "[INKLING2_TRACE] embed_l2=%.6f\n", debug_last_tok_l2(d_h_, T));
        }

        auto maybe_capture_tap = [&](int visit) {
            if (!capture_taps) return;
            for (int k = 0; k < 3; ++k) {
                if (visit == dspark_tap_ids_[k]) {
                    ck_cuda(cudaMemcpyAsync(
                        d_taps_ + static_cast<size_t>(k) * kMaxChunk * H_,
                        d_h_, TH_bytes, cudaMemcpyDeviceToDevice, stream_), "capture tap");
                    break;
                }
            }
        };

        int n_blk = 0;
        int visit = 0;

        // 1) Pre-loop L0..5 (visits 0..5, eff 0..5)
        for (int li = 0; li < loop_start_; ++li, ++visit) {
            maybe_capture_tap(visit);
            run_layer(li, li, T, pos_offset, use_dev_pos, n_blk, nullptr, record_verify_conv);
            if (do_trace && (li == 0 || li == loop_start_ - 1)) {
                std::fprintf(stderr, "[INKLING2_TRACE] after_L%d_l2=%.6f\n", li, debug_last_tok_l2(d_h_, T));
            }
        }
        ck_cuda(cudaMemcpyAsync(d_pre_h_, d_h_, TH_bytes, cudaMemcpyDeviceToDevice, stream_), "save pre_h");
        const int n_pre_blk = n_blk;

        // 2) Loop Pass 0 (L6..17, visits 6..17, eff 6..17)
        for (int li = loop_start_; li < loop_end_; ++li, ++visit) {
            maybe_capture_tap(visit);
            run_layer(li, li, T, pos_offset, use_dev_pos, n_blk, nullptr, record_verify_conv);
        }
        if (do_trace) {
            std::fprintf(stderr, "[INKLING2_TRACE] after_pass0_l2=%.6f\n", debug_last_tok_l2(d_h_, T));
        }

        // 3) Loop Passes 1..loop_passes-1 (L6..17, visits 18..41, eff 24..35 and 36..47)
        for (int lp = 1; lp < loop_passes_; ++lp) {
            const int prev_blk_start = n_pre_blk + 1;
            const int n_prev_blk     = std::max(0, n_blk - prev_blk_start);
            for (int b = 0; b < n_prev_blk; ++b) {
                ck_cuda(cudaMemcpyAsync(
                    d_prev_blk_ + static_cast<size_t>(b) * kMaxChunk * H_,
                    d_block_states_ + static_cast<size_t>(prev_blk_start + b) * kMaxChunk * H_,
                    TH_bytes, cudaMemcpyDeviceToDevice, stream_), "copy prev_blk");
            }
            ck_cuda(cudaMemcpyAsync(d_prev_h_, d_h_, TH_bytes, cudaMemcpyDeviceToDevice, stream_), "copy prev_h");
            ck_cuda(cudaMemcpyAsync(d_h_, d_pre_h_, TH_bytes, cudaMemcpyDeviceToDevice, stream_), "restore pre_h");
            n_blk = n_pre_blk;

            for (int l_off = 0; l_off < n_loop_; ++l_off, ++visit) {
                maybe_capture_tap(visit);
                const int li     = loop_start_ + l_off;
                const int eff_li = n_layers_ + (lp - 1) * n_loop_ + l_off;
                const float* q4  = w_msg_q_ + static_cast<size_t>(l_off) * 4ULL * H_;
                inkling2_attn_res_mix_kernel<<<dim3(T, 4), 256, 0, stream_>>>(
                    d_prev_blk_, 0, n_prev_blk, kMaxChunk, d_prev_h_, q4, d_msgs_, T, H_, 4, eps_);
                run_layer(li, eff_li, T, pos_offset, use_dev_pos, n_blk, d_msgs_, record_verify_conv);
            }
            if (do_trace) {
                std::fprintf(stderr, "[INKLING2_TRACE] after_pass%d_l2=%.6f\n", lp, debug_last_tok_l2(d_h_, T));
            }
        }

        // 4) Post-loop L18..23 (visits 42..47, eff 18..23)
        for (int li = loop_end_; li < n_layers_; ++li, ++visit) {
            maybe_capture_tap(visit);
            run_layer(li, li, T, pos_offset, use_dev_pos, n_blk, nullptr, record_verify_conv);
        }
        if (do_trace) {
            std::fprintf(stderr, "[INKLING2_TRACE] after_L23_l2=%.6f\n", debug_last_tok_l2(d_h_, T));
        }

        // 5) Final AttnRes + RMSNorm (+ Tap 3 capture = visit 48) + Unpadded FP8 LM Head + Softcap
        if (compute_logits || capture_taps) {
            inkling2_attn_res_mix_kernel<<<dim3(T, 1), 256, 0, stream_>>>(
                d_block_states_, 0, n_blk, kMaxChunk, d_h_, w_out_res_q_, d_h_mlp_, T, H_, 1, eps_);
            if (capture_taps) {
                __nv_bfloat16* tap3 = d_taps_ + static_cast<size_t>(3) * kMaxChunk * H_;
                inkling2_rmsnorm_kernel<<<T, 256, 0, stream_>>>(d_h_mlp_, w_final_norm_, tap3, H_, eps_);
                if (compute_logits) {
                    if (record_verify_conv && T <= kDsparkBlock) {
                        inkling2_lm_head_fp8_batch_kernel<kDsparkBlock><<<(V_unpad_ + 3) / 4, 128, 0, stream_>>>(
                            tap3, w_lm_head_.fp8, w_lm_head_.sc, d_logits_8_, T, V_unpad_, H_, final_softcap_);
                    } else {
                        inkling2_lm_head_fp8_softcap_kernel<<<(V_unpad_ + 3) / 4, 128, 0, stream_>>>(
                            tap3 + static_cast<size_t>(T - 1) * H_,
                            w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_unpad_, H_, final_softcap_);
                    }
                }
            } else {
                inkling2_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
                    d_h_mlp_ + static_cast<size_t>(T - 1) * H_, w_final_norm_, d_mlp_in_, H_, eps_);
                if (do_trace) {
                    std::fprintf(stderr, "[INKLING2_TRACE] final_h_l2=%.6f\n", debug_last_tok_l2(d_mlp_in_, 1));
                }
                inkling2_lm_head_fp8_softcap_kernel<<<(V_unpad_ + 3) / 4, 128, 0, stream_>>>(
                    d_mlp_in_, w_lm_head_.fp8, w_lm_head_.sc, d_logits_, V_unpad_, H_, final_softcap_);
            }
            if (do_trace) {
                ck_cuda(cudaStreamSynchronize(stream_), "trace logits sync");
                std::vector<float> hl(static_cast<size_t>(V_unpad_));
                ck_cuda(cudaMemcpy(hl.data(), d_logits_, hl.size() * sizeof(float), cudaMemcpyDeviceToHost), "trace logits D2H");
                std::vector<int> idx(5, -1);
                std::vector<float> val(5, -1e30f);
                for (int v = 0; v < V_unpad_; ++v) {
                    if (hl[v] > val[4]) {
                        val[4] = hl[v]; idx[4] = v;
                        for (int j = 4; j > 0 && val[j] > val[j - 1]; --j) {
                            std::swap(val[j], val[j - 1]);
                            std::swap(idx[j], idx[j - 1]);
                        }
                    }
                }
                std::fprintf(stderr, "[INKLING2_TRACE] top5: (%d:%.4f) (%d:%.4f) (%d:%.4f) (%d:%.4f) (%d:%.4f)\n",
                             idx[0], val[0], idx[1], val[1], idx[2], val[2], idx[3], val[3], idx[4], val[4]);
                std::fflush(stderr);
            }
        }
    }

    // ========================================================================
    // 3-Layer DSpark Block-8 Markov Speculative Drafter Implementation
    // ========================================================================
    __nv_bfloat16* verify_conv_hist_ptr(int eff_li, int which) const noexcept {
        const size_t c_kv = static_cast<size_t>(n_kv_ * D_) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t c_h  = static_cast<size_t>(H_) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t per_eff = align256(c_kv) * 2ULL + align256(c_h) * 2ULL;
        uint8_t* base = static_cast<uint8_t*>(d_verify_conv_hist_) + static_cast<size_t>(eff_li) * per_eff;
        if (which == 0) return reinterpret_cast<__nv_bfloat16*>(base);
        if (which == 1) return reinterpret_cast<__nv_bfloat16*>(base + align256(c_kv));
        if (which == 2) return reinterpret_cast<__nv_bfloat16*>(base + align256(c_kv) * 2ULL);
        return reinterpret_cast<__nv_bfloat16*>(base + align256(c_kv) * 2ULL + align256(c_h));
    }

    void rollback_verify_conv_states(int n_accept) {
        using namespace optc::inkling2;
        const int C_kv = n_kv_ * D_;
        const size_t c_kv_b = static_cast<size_t>(C_kv) * 3ULL * sizeof(float);
        const size_t c_h_b  = static_cast<size_t>(H_) * 3ULL * sizeof(float);
        const size_t per_c  = align256(c_kv_b) * 2ULL + align256(c_h_b) * 2ULL;

        const size_t h_kv_b = static_cast<size_t>(C_kv) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t h_h_b  = static_cast<size_t>(H_) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t per_h  = align256(h_kv_b) * 2ULL + align256(h_h_b) * 2ULL;

        const int max_c = std::max(C_kv, H_);
        inkling2_sconv_verify_rollback_all_kernel<<<dim3((max_c + 255) / 256, n_eff_layers_ * 4), 256, 0, stream_>>>(
            static_cast<const uint8_t*>(d_conv_backup_),
            static_cast<const uint8_t*>(d_verify_conv_hist_),
            static_cast<uint8_t*>(d_conv_slab_),
            n_accept, n_eff_layers_, C_kv, H_,
            per_c, align256(c_kv_b), align256(c_kv_b) * 2ULL, align256(c_kv_b) * 2ULL + align256(c_h_b),
            per_h, align256(h_kv_b), align256(h_kv_b) * 2ULL, align256(h_kv_b) * 2ULL + align256(h_h_b));
    }

    void verify_b_graphed(int pos, int B) {
        h_step_args_[1] = static_cast<int32_t>(pos);
        ck_cuda(cudaMemcpyAsync(d_step_args_ + 1, h_step_args_ + 1, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D verify pos");
        if (!verify_graph_exec_ || verify_graph_b_ != B) {
            if (verify_graph_exec_) { cudaGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
            if (verify_graph_)      { cudaGraphDestroy(verify_graph_); verify_graph_ = nullptr; }
            ck_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "BeginCapture(verify)");
            StreamCaptureGuard cap_guard(stream_);
            ck_cuda(cudaMemcpyAsync(d_conv_backup_, d_conv_slab_, conv_slab_bytes_,
                                    cudaMemcpyDeviceToDevice, stream_), "backup conv");
            forward_body_on_stream(
                d_verify_toks_, B, 0,
                /*use_dev_pos=*/true, /*compute_logits=*/true,
                /*capture_taps=*/true, /*record_verify_conv=*/true);
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_8_, d_blk_val_, d_blk_idx_, d_target_argmax_, B, V_unpad_, stream_);
            optc::shared_fp8_sampler::verify_greedy_spec(
                d_target_argmax_, d_verify_toks_, d_accept_toks_, d_n_accept_, B, stream_);
            ck_cuda(cudaStreamEndCapture(stream_, &verify_graph_), "EndCapture(verify)");
            cap_guard.release();
            ck_cuda(cudaGraphInstantiate(&verify_graph_exec_, verify_graph_, nullptr, nullptr, 0), "GraphInst(verify)");
            verify_graph_b_ = B;
        }
        ck_cuda(cudaGraphLaunch(verify_graph_exec_, stream_), "GraphLaunch(verify)");
    }

    void load_dspark_drafter(const std::string& path) {
        const auto t0 = std::chrono::steady_clock::now();
        OptcReader rd(path);
        const std::string& mjson = rd.metadata_json();
        dspark_n_layers_   = extract_json_int_after(mjson, "n_layers", 3);
        dspark_I_          = extract_json_int_after(mjson, "intermediate_size", 9216);
        dspark_swa_win_    = extract_json_int_after(mjson, "sliding_window_size", 1024);
        dspark_rope_theta_ = extract_json_float_after(mjson, "rope_theta", 1000000.0f);
        const int ds_h     = extract_json_int_after(mjson, "hidden_size", H_);
        const int ds_nq    = extract_json_int_after(mjson, "num_attention_heads", n_q_);
        const int ds_nkv   = extract_json_int_after(mjson, "num_key_value_heads", n_kv_);
        const int ds_d     = extract_json_int_after(mjson, "head_dim", D_);
        const int ds_rank  = extract_json_int_after(mjson, "markov_rank", kDsparkRank);
        if (dspark_n_layers_ != 3 || ds_h != H_ || ds_nq != n_q_ || ds_nkv != n_kv_ ||
            ds_d != D_ || ds_rank != kDsparkRank || dspark_I_ <= 0 || (dspark_I_ % 16) != 0) {
            throw std::runtime_error(
                "Inkling2Runner DSpark: drafter metadata geometry mismatch with target model");
        }

        // Single 256B-aligned GPU slab for all DSpark weights
        std::unordered_map<std::string, size_t> offs;
        size_t w_bytes = 0;
        for (const auto& e : rd.entries()) {
            w_bytes = align256(w_bytes);
            offs[std::string(e.name)] = w_bytes;
            w_bytes += static_cast<size_t>(e.nbytes);
        }
        w_bytes = align256(w_bytes);
        ck_cuda(cudaMalloc(&d_dspark_weights_, w_bytes), "cudaMalloc(dspark_weights)");

        std::vector<OptcTensorUploadJob> jobs;
        jobs.reserve(rd.entries().size());
        for (const auto& e : rd.entries()) {
            OptcTensorUploadJob j;
            j.file_offset = e.data_offset;
            j.nbytes      = e.nbytes;
            j.d_dst       = static_cast<uint8_t*>(d_dspark_weights_) + offs.at(std::string(e.name));
            j.fnv1a_64    = e.fnv1a_64;
            j.name        = std::string(e.name);
            jobs.push_back(std::move(j));
        }
        (void)OptcCudaBulkUploader::upload_all(rd, std::move(jobs), false, stream_);

        auto ptr_of = [&](const std::string& name) -> const void* {
            auto it = offs.find(name);
            if (it == offs.end()) {
                throw std::runtime_error("Inkling2Runner DSpark: missing tensor '" + name + "'");
            }
            return static_cast<const uint8_t*>(d_dspark_weights_) + it->second;
        };

        ds_fuse_alpha_   = static_cast<const float*>(ptr_of("dspark.fuse_alpha"));
        ds_mask_embed_   = static_cast<const __nv_bfloat16*>(ptr_of("dspark.mask_embed"));
        ds_norm_         = static_cast<const float*>(ptr_of("dspark.norm"));
        ds_mk_dflare_    = static_cast<const float*>(ptr_of("dspark.markov.dflare_norm"));
        ds_mk_w1_        = static_cast<const __nv_bfloat16*>(ptr_of("dspark.markov.w1"));
        ds_mk_rnn_w_     = static_cast<const __nv_bfloat16*>(ptr_of("dspark.markov.rnn_w"));
        ds_mk_rnn_b_     = static_cast<const float*>(ptr_of("dspark.markov.rnn_b"));
        ds_mk_fold_w_.fp8 = static_cast<const uint8_t*>(ptr_of("dspark.markov.fold_w.fp8"));
        ds_mk_fold_w_.sc  = static_cast<const float*>(ptr_of("dspark.markov.fold_w.sc"));
        ds_mk_fold_b_     = static_cast<const float*>(ptr_of("dspark.markov.fold_b"));

        ds_layers_.resize(static_cast<size_t>(dspark_n_layers_));
        for (int li = 0; li < dspark_n_layers_; ++li) {
            auto& dl = ds_layers_[static_cast<size_t>(li)];
            const std::string p = "dspark.layers." + std::to_string(li);
            dl.is_local       = (li == 0 || li == 2); // local_layer_ids = [0, 2]
            dl.input_norm     = static_cast<const float*>(ptr_of(p + ".input_norm"));
            dl.post_attn_norm = static_cast<const float*>(ptr_of(p + ".post_attn_norm"));
            dl.dflare_norm    = static_cast<const float*>(ptr_of(p + ".dflare_norm"));
            dl.q_norm         = static_cast<const float*>(ptr_of(p + ".q_norm"));
            dl.k_norm         = static_cast<const float*>(ptr_of(p + ".k_norm"));
            dl.k_norm_ctx     = static_cast<const float*>(ptr_of(p + ".k_norm_ctx"));
            auto bind_fp8 = [&](const char* nm, Fp8LinearW& dst) {
                dst.fp8 = static_cast<const uint8_t*>(ptr_of(p + "." + nm + ".fp8"));
                dst.sc  = static_cast<const float*>(ptr_of(p + "." + nm + ".sc"));
            };
            bind_fp8("wq",     dl.wq);
            bind_fp8("wk",     dl.wk);
            bind_fp8("wv",     dl.wv);
            bind_fp8("wo",     dl.wo);
            bind_fp8("wk_ctx", dl.wk_ctx);
            bind_fp8("wv_ctx", dl.wv_ctx);
            bind_fp8("w_gate", dl.w_gate);
            bind_fp8("w_up",   dl.w_up);
            bind_fp8("w_down", dl.w_down);
        }

        // Allocate 3-layer DSpark BF16 KV cache (L0 & L2: SWA ring 1040; L1: Full max_ctx + 8)
        ds_kv_.resize(static_cast<size_t>(dspark_n_layers_));
        size_t kv_off = 0;
        for (int li = 0; li < dspark_n_layers_; ++li) {
            const bool is_loc = ds_layers_[static_cast<size_t>(li)].is_local;
            const int cap = is_loc ? (dspark_swa_win_ + kDsparkBlock + 8) : (max_ctx_ + kDsparkBlock);
            ds_kv_[static_cast<size_t>(li)].is_local = is_loc;
            ds_kv_[static_cast<size_t>(li)].cap      = cap;
            const size_t bytes = static_cast<size_t>(cap) * n_kv_ * D_ * sizeof(__nv_bfloat16);
            kv_off = align256(kv_off) + align256(bytes);
            kv_off = align256(kv_off) + align256(bytes);
        }
        ck_cuda(cudaMalloc(&d_dspark_kv_slab_, align256(kv_off)), "cudaMalloc(dspark_kv)");
        uint8_t* kp = static_cast<uint8_t*>(d_dspark_kv_slab_);
        kv_off = 0;
        for (int li = 0; li < dspark_n_layers_; ++li) {
            auto& s = ds_kv_[static_cast<size_t>(li)];
            const size_t bytes = static_cast<size_t>(s.cap) * n_kv_ * D_ * sizeof(__nv_bfloat16);
            kv_off = align256(kv_off); s.K = reinterpret_cast<__nv_bfloat16*>(kp + kv_off); kv_off += align256(bytes);
            kv_off = align256(kv_off); s.V = reinterpret_cast<__nv_bfloat16*>(kp + kv_off); kv_off += align256(bytes);
        }

        // Allocate DSpark scratch + 4-tap buffer + verify logits[8, V_unpad] + verify conv backup/hist
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            off = align256(off);
            const size_t cur = off;
            off += align256(bytes);
            return cur;
        };
        const size_t o_taps     = reserve(4ULL * kMaxChunk * H_ * sizeof(__nv_bfloat16));
        const size_t o_f_rnn    = reserve(static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_ds_x     = reserve(kDsparkBlock * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_ds_res   = reserve(kDsparkBlock * static_cast<size_t>(H_) * sizeof(__nv_bfloat16));
        const size_t o_ds_mlp_g = reserve(kDsparkBlock * static_cast<size_t>(dspark_I_) * sizeof(__nv_bfloat16));
        const size_t o_ds_mlp_u = reserve(kDsparkBlock * static_cast<size_t>(dspark_I_) * sizeof(__nv_bfloat16));
        const size_t o_ds_ctx   = reserve(kDsparkSpec * 3ULL * kDsparkRank * sizeof(float));
        const size_t o_ds_state = reserve(2ULL * kDsparkRank * sizeof(__nv_bfloat16)); // ping-pong [0..R-1], [R..2R-1]
        const size_t o_ds_lat   = reserve(kDsparkRank * sizeof(__nv_bfloat16));
        const size_t o_base_log = reserve(kDsparkSpec * static_cast<size_t>(V_unpad_) * sizeof(float));
        const size_t o_logits_8 = reserve(kDsparkBlock * static_cast<size_t>(V_unpad_) * sizeof(float));
        const size_t o_ver_toks = reserve(kDsparkBlock * sizeof(int32_t));
        const size_t o_tgt_argm = reserve(kDsparkBlock * sizeof(int32_t));
        const size_t o_acc_toks = reserve(kDsparkBlock * sizeof(int32_t));
        const size_t o_n_acc    = reserve(sizeof(int32_t));

        ck_cuda(cudaMalloc(&d_dspark_scratch_, off), "cudaMalloc(dspark_scratch)");
        uint8_t* sp = static_cast<uint8_t*>(d_dspark_scratch_);
        d_taps_          = reinterpret_cast<__nv_bfloat16*>(sp + o_taps);
        d_f_rnn_         = reinterpret_cast<__nv_bfloat16*>(sp + o_f_rnn);
        d_ds_x_          = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_x);
        d_ds_res_        = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_res);
        d_ds_mlp_g_      = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_mlp_g);
        d_ds_mlp_u_      = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_mlp_u);
        d_ds_mk_ctx_     = reinterpret_cast<float*>(sp + o_ds_ctx);
        d_ds_mk_state_   = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_state);
        d_ds_mk_lat_     = reinterpret_cast<__nv_bfloat16*>(sp + o_ds_lat);
        d_ds_base_logits_= reinterpret_cast<float*>(sp + o_base_log);
        d_logits_8_      = reinterpret_cast<float*>(sp + o_logits_8);
        d_verify_toks_   = reinterpret_cast<int32_t*>(sp + o_ver_toks);
        d_target_argmax_ = reinterpret_cast<int32_t*>(sp + o_tgt_argm);
        d_accept_toks_   = reinterpret_cast<int32_t*>(sp + o_acc_toks);
        d_n_accept_      = reinterpret_cast<int32_t*>(sp + o_n_acc);

        // Verify conv backup + pre-conv input history (8 tokens x 48 eff layers = 5.1 MiB)
        ck_cuda(cudaMalloc(&d_conv_backup_, conv_slab_bytes_), "cudaMalloc(conv_backup)");
        const size_t c_kv = static_cast<size_t>(n_kv_ * D_) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t c_h  = static_cast<size_t>(H_) * kDsparkBlock * sizeof(__nv_bfloat16);
        const size_t hist_bytes = (align256(c_kv) * 2ULL + align256(c_h) * 2ULL) * static_cast<size_t>(n_eff_layers_);
        ck_cuda(cudaMalloc(&d_verify_conv_hist_, hist_bytes), "cudaMalloc(verify_conv_hist)");
        ck_cuda(cudaHostAlloc(&h_accept_buf_, (1 + 2 * kDsparkBlock) * sizeof(int32_t), cudaHostAllocDefault),
                "cudaHostAlloc(accept_buf)");

        dspark_loaded_ = true;
        info_.drafter_label = "DSpark-3L-B" + std::to_string(dspark_block_);

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[INKLING2] Loaded 3L DSpark Drafter (%s, %.1f MiB weights, %.1f MiB KV, block=%d, taps=[%d,%d,%d,%d]) in %.2fs\n",
            path.c_str(),
            static_cast<double>(w_bytes) / (1024.0 * 1024.0),
            static_cast<double>(kv_off) / (1024.0 * 1024.0),
            kDsparkBlock, dspark_tap_ids_[0], dspark_tap_ids_[1], dspark_tap_ids_[2], dspark_tap_ids_[3], dt);
        std::fflush(stderr);
    }

    void dspark_store_context_kv(int T, int pos_offset) {
        using namespace optc::inkling2;
        if (!dspark_loaded_ || T <= 0) return;
        for (int li = 0; li < dspark_n_layers_; ++li) {
            const auto& dl = ds_layers_[static_cast<size_t>(li)];
            const auto& kv = ds_kv_[static_cast<size_t>(li)];
            // Mix 4 target taps -> d_q_in_[T, H] BF16
            dspark_mix_rmsnorm_kernel<<<T, 256, 0, stream_>>>(
                d_taps_, kMaxChunk, 0, ds_fuse_alpha_ + li * 4, dl.dflare_norm, d_q_in_, H_, eps_);
            run_fp8_linear(d_q_in_, dl.wk_ctx, d_K_, T, n_kv_ * D_, H_, /*x_already_fp8=*/false);
            run_fp8_linear(d_q_in_, dl.wv_ctx, d_V_, T, n_kv_ * D_, H_, /*x_already_fp8=*/true);
            dspark_k_ctx_norm_rope_store_kernel<<<dim3(T, n_kv_), 64, 0, stream_>>>(
                d_K_, d_V_, dl.k_norm_ctx, kv.K, kv.V, pos_offset, kv.cap, kv.is_local, dspark_rope_theta_, eps_);
        }
    }

    void dspark_update_f_rnn(int tap_idx) {
        using namespace optc::inkling2;
        if (!dspark_loaded_) return;
        dspark_mix_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
            d_taps_, kMaxChunk, tap_idx, ds_fuse_alpha_ + dspark_n_layers_ * 4, ds_mk_dflare_, d_f_rnn_, H_, eps_);
    }

    int32_t forward_t1_dspark_graphed(int32_t tok_id, int pos) {
        using namespace optc::inkling2;
        h_step_args_[0] = tok_id;
        h_step_args_[1] = static_cast<int32_t>(pos);
        ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D t1_ds args");
        if (!t1_dspark_graph_exec_) {
            ck_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "BeginCapture(t1_ds)");
            StreamCaptureGuard cap_guard(stream_);
            forward_body_on_stream(d_step_args_, 1, 0, /*use_dev_pos=*/true, /*compute_logits=*/true,
                                   /*capture_taps=*/true, /*record_verify_conv=*/false);
            for (int li = 0; li < dspark_n_layers_; ++li) {
                const auto& dl = ds_layers_[static_cast<size_t>(li)];
                const auto& kv = ds_kv_[static_cast<size_t>(li)];
                dspark_mix_rmsnorm_kernel<<<1, 256, 0, stream_>>>(
                    d_taps_, kMaxChunk, 0, ds_fuse_alpha_ + li * 4, dl.dflare_norm, d_q_in_, H_, eps_);
                run_fp8_linear(d_q_in_, dl.wk_ctx, d_K_, 1, n_kv_ * D_, H_, /*x_already_fp8=*/false);
                run_fp8_linear(d_q_in_, dl.wv_ctx, d_V_, 1, n_kv_ * D_, H_, /*x_already_fp8=*/true);
                dspark_k_ctx_norm_rope_store_t1_dev_kernel<<<n_kv_, 64, 0, stream_>>>(
                    d_K_, d_V_, dl.k_norm_ctx, kv.K, kv.V, d_step_args_ + 1,
                    kv.cap, kv.is_local, dspark_rope_theta_, eps_);
            }
            dspark_update_f_rnn(0);
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_, d_blk_val_, d_blk_idx_, d_out_tok_, 1, V_unpad_, stream_);
            ck_cuda(cudaStreamEndCapture(stream_, &t1_dspark_graph_), "EndCapture(t1_ds)");
            cap_guard.release();
            ck_cuda(cudaGraphInstantiate(&t1_dspark_graph_exec_, t1_dspark_graph_, nullptr, nullptr, 0),
                    "GraphInst(t1_ds)");
        }
        ck_cuda(cudaGraphLaunch(t1_dspark_graph_exec_, stream_), "GraphLaunch(t1_ds)");
        ck_cuda(cudaMemcpyAsync(h_out_tok_, d_out_tok_, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_), "D2H t1_ds tok");
        ck_cuda(cudaStreamSynchronize(stream_), "sync t1_ds");
        return *h_out_tok_;
    }

    void dspark_propose_body_on_stream(int B, const int32_t* d_pos_ptr) {
        using namespace optc::inkling2;
        const int n_spec = B - 1;

        // 1) Embed block: row 0 = embed_norm(embed[d_verify_toks_[0]]), rows 1..7 = mask_embed
        dspark_embed_block_dev_kernel<<<B, 256, 0, stream_>>>(
            d_verify_toks_, w_embed_, w_embed_norm_, ds_mask_embed_, d_ds_res_, H_, eps_);

        // 2) 3 dense DSpark layers (bidirectional block attention over [ctx_kv || block_kv])
        for (int li = 0; li < dspark_n_layers_; ++li) {
            const auto& dl = ds_layers_[static_cast<size_t>(li)];
            const auto& kv = ds_kv_[static_cast<size_t>(li)];
            if (li == 0) {
                inkling2_rmsnorm_kernel<<<B, 256, 0, stream_>>>(d_ds_res_, dl.input_norm, d_ds_x_, H_, eps_);
            } else {
                dspark_add_rmsnorm_kernel<<<B, 256, 0, stream_>>>(d_ds_x_, d_ds_res_, dl.input_norm, d_ds_x_, H_, eps_);
            }
            run_fp8_linear(d_ds_x_, dl.wq, d_Q_, B, n_q_ * D_,  H_, false);
            run_fp8_linear(d_ds_x_, dl.wk, d_K_, B, n_kv_ * D_, H_, false);
            run_fp8_linear(d_ds_x_, dl.wv, d_V_, B, n_kv_ * D_, H_, false);

            dspark_qk_norm_rope_store_block_dev_kernel<<<dim3(B, n_q_ + n_kv_), 64, 0, stream_>>>(
                d_Q_, d_K_, d_V_, dl.q_norm, dl.k_norm, kv.K, kv.V,
                d_pos_ptr, kv.cap, kv.is_local, dspark_rope_theta_, eps_);

            constexpr int kSplits = 8;
            dspark_block_attn_split_dev_kernel<kSplits, kDsparkBlock><<<dim3(kSplits, n_q_), 128, 0, stream_>>>(
                d_Q_, kv.K, kv.V, d_attn_part_m_, d_attn_part_l_, d_attn_part_o_,
                d_pos_ptr, B, kv.cap, dspark_swa_win_, kv.is_local);
            dspark_block_attn_split_reduce_kernel<kSplits><<<dim3(B, n_q_), 128, 0, stream_>>>(
                d_attn_part_m_, d_attn_part_l_, d_attn_part_o_, d_attn_cat_);

            run_fp8_linear(d_attn_cat_, dl.wo, d_ds_x_, B, H_, n_q_ * D_, false);

            // Residual += attn_out, post_attn_norm -> d_ds_x_
            dspark_add_rmsnorm_kernel<<<B, 256, 0, stream_>>>(d_ds_x_, d_ds_res_, dl.post_attn_norm, d_ds_x_, H_, eps_);

            // SwiGLU MLP (I = 9216) -> d_ds_x_
            run_fp8_linear(d_ds_x_, dl.w_gate, d_ds_mlp_g_, B, dspark_I_, H_, false);
            run_fp8_linear(d_ds_x_, dl.w_up,   d_ds_mlp_u_, B, dspark_I_, H_, false);
            const int n_bi = B * dspark_I_;
            dspark_swiglu_kernel<<<(n_bi + 255) / 256, 256, 0, stream_>>>(d_ds_mlp_g_, d_ds_mlp_u_, d_ds_mlp_g_, n_bi);
            run_fp8_linear(d_ds_mlp_g_, dl.w_down, d_ds_x_, B, H_, dspark_I_, false);
        }
        // Final residual add + norm -> head_hidden in d_ds_x_[B, H]
        dspark_add_rmsnorm_kernel<<<B, 256, 0, stream_>>>(d_ds_x_, d_ds_res_, ds_norm_, d_ds_x_, H_, eps_);

        // 3) Base logits for all n_spec mask positions [1..B-1] in ONE 440 MB lm_head read (no softcap yet!)
        inkling2_lm_head_fp8_batch_kernel<kDsparkSpec><<<(V_unpad_ + 3) / 4, 128, 0, stream_>>>(
            d_ds_x_ + H_, w_lm_head_.fp8, w_lm_head_.sc, d_ds_base_logits_, n_spec, V_unpad_, H_, 0.0f);

        // 4) Precompute Markov context[0..n_spec-1, 3*R]
        dspark_markov_context_kernel<<<dim3((3 * kDsparkRank + 3) / 4, n_spec), 128, 0, stream_>>>(
            d_ds_x_, d_f_rnn_, ds_mk_rnn_w_, ds_mk_rnn_b_, d_ds_mk_ctx_, n_spec, H_, kDsparkRank);

        // 5) n_spec sequential Markov RNN steps (ZERO host syncs -> writes d_verify_toks_[1..B-1] directly on GPU!)
        ck_cuda(cudaMemsetAsync(d_ds_mk_state_, 0, kDsparkRank * sizeof(__nv_bfloat16), stream_), "zero mk state");
        for (int s = 0; s < n_spec; ++s) {
            const int32_t* prev_ptr = d_verify_toks_ + s;
            const __nv_bfloat16* st_in  = d_ds_mk_state_ + ((s & 1) ? kDsparkRank : 0);
            __nv_bfloat16*       st_out = d_ds_mk_state_ + ((s & 1) ? 0 : kDsparkRank);
            dspark_markov_step_rnn_fast_kernel<<<(kDsparkRank + 3) / 4, 128, 0, stream_>>>(
                st_in, st_out, prev_ptr, ds_mk_w1_, ds_mk_rnn_w_,
                d_ds_mk_ctx_ + static_cast<size_t>(s) * (3 * kDsparkRank),
                d_ds_mk_lat_, H_, kDsparkRank);
            dspark_markov_logits_fp8_kernel<<<(V_unpad_ + 3) / 4, 128, 0, stream_>>>(
                d_ds_base_logits_ + static_cast<size_t>(s) * V_unpad_,
                d_ds_mk_lat_, ds_mk_fold_w_.fp8, ds_mk_fold_w_.sc, ds_mk_fold_b_,
                d_logits_, V_unpad_);
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_, d_blk_val_, d_blk_idx_, d_out_tok_, 1, V_unpad_, stream_);
            dspark_store_draft_tok_kernel<<<1, 1, 0, stream_>>>(d_out_tok_, d_verify_toks_, s + 1);
        }
    }

    void dspark_propose_block(int32_t anchor_tok, int anchor_pos, int B) {
        h_step_args_[0] = anchor_tok;
        h_step_args_[1] = static_cast<int32_t>(anchor_pos);
        ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D propose args");
        ck_cuda(cudaMemcpyAsync(d_verify_toks_, d_step_args_, sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream_), "D2D anchor");
        dspark_propose_body_on_stream(B, d_step_args_ + 1);
    }

    void dspark_round_graphed(int32_t anchor_tok, int anchor_pos, int B) {
        h_step_args_[0] = anchor_tok;
        h_step_args_[1] = static_cast<int32_t>(anchor_pos);
        ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D round args");
        if (!dspark_round_graph_exec_ || dspark_round_graph_b_ != B) {
            if (dspark_round_graph_exec_) { cudaGraphExecDestroy(dspark_round_graph_exec_); dspark_round_graph_exec_ = nullptr; }
            if (dspark_round_graph_)      { cudaGraphDestroy(dspark_round_graph_); dspark_round_graph_ = nullptr; }
            ck_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "BeginCapture(dspark_round)");
            StreamCaptureGuard cap_guard(stream_);
            ck_cuda(cudaMemcpyAsync(d_verify_toks_, d_step_args_, sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, stream_), "D2D anchor");
            dspark_propose_body_on_stream(B, d_step_args_ + 1);
            ck_cuda(cudaMemcpyAsync(d_conv_backup_, d_conv_slab_, conv_slab_bytes_,
                                    cudaMemcpyDeviceToDevice, stream_), "backup conv");
            forward_body_on_stream(
                d_verify_toks_, B, 0,
                /*use_dev_pos=*/true, /*compute_logits=*/true,
                /*capture_taps=*/true, /*record_verify_conv=*/true);
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_8_, d_blk_val_, d_blk_idx_, d_target_argmax_, B, V_unpad_, stream_);
            optc::shared_fp8_sampler::verify_greedy_spec(
                d_target_argmax_, d_verify_toks_, d_accept_toks_, d_n_accept_, B, stream_);
            ck_cuda(cudaStreamEndCapture(stream_, &dspark_round_graph_), "EndCapture(dspark_round)");
            cap_guard.release();
            ck_cuda(cudaGraphInstantiate(&dspark_round_graph_exec_, dspark_round_graph_, nullptr, nullptr, 0),
                    "GraphInst(dspark_round)");
            dspark_round_graph_b_ = B;
        }
        ck_cuda(cudaGraphLaunch(dspark_round_graph_exec_, stream_), "GraphLaunch(dspark_round)");
    }

    void forward_t1_graphed(int32_t tok_id, int pos) {
        h_step_args_[0] = tok_id;
        h_step_args_[1] = static_cast<int32_t>(pos);
        ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_), "H2D step_args");
        if (!t1_graph_exec_) {
            ck_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "BeginCapture");
            StreamCaptureGuard cap_guard(stream_);
            forward_body_on_stream(d_step_args_, 1, 0, /*use_dev_pos=*/true, /*compute_logits=*/true);
            ck_cuda(cudaStreamEndCapture(stream_, &t1_graph_), "EndCapture");
            cap_guard.release();
            ck_cuda(cudaGraphInstantiate(&t1_graph_exec_, t1_graph_, nullptr, nullptr, 0), "GraphInstantiate");
        }
        ck_cuda(cudaGraphLaunch(t1_graph_exec_, stream_), "GraphLaunch(T=1)");
    }

    void forward_chunk(const int32_t* host_toks, int T, int pos_offset, bool compute_logits, bool capture_taps = false) {
        if (profile_enabled_) prof_ = ProfAccum{};
        if (T == 1) {
            h_step_args_[0] = host_toks[0];
            h_step_args_[1] = static_cast<int32_t>(pos_offset);
            ck_cuda(cudaMemcpyAsync(d_step_args_, h_step_args_, 2 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D step_args");
            forward_body_on_stream(d_step_args_, 1, pos_offset, /*use_dev_pos=*/true, compute_logits, capture_taps);
        } else {
            ck_cuda(cudaMemcpyAsync(d_tok_ids_, host_toks, static_cast<size_t>(T) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_), "H2D tok_ids");
            forward_body_on_stream(d_tok_ids_, T, pos_offset, /*use_dev_pos=*/false, compute_logits, capture_taps);
        }
        if (profile_enabled_ && compute_logits) {
            cudaStreamSynchronize(stream_);
            if (T >= 128 || (T == 1 && (pos_offset % 32 == 0))) {
                std::fprintf(stderr,
                    "[INKLING2_PROF T=%d pos=%d] res_gate=%.2f qkv=%.2f sconv=%.2f attn=%.2f wo=%.2f "
                    "mlp_rg=%.2f rtr=%.2f nv4_13=%.2f nv4_2=%.2f mx8_13=%.2f mx8_2=%.2f post=%.2f ms\n",
                    T, pos_offset,
                    prof_.attn_res_and_gate_ms, prof_.dense_qkv_ms, prof_.sconv_kv_ms,
                    prof_.attn_ms, prof_.wo_sconv_ms, prof_.mlp_res_gate_ms, prof_.router_ms,
                    prof_.moe_nvfp4_w13_ms, prof_.moe_nvfp4_w2_ms,
                    prof_.moe_mxfp8_w13_ms, prof_.moe_mxfp8_w2_ms, prof_.post_mlp_ms);
                std::fflush(stderr);
            }
        }
    }

    int32_t sample_next_token(const GenerateRequest& req, int abs_pos, uint64_t seed, bool use_penalties) {
        if (req.temperature <= 0.0f || req.top_k == 1) {
            optc::shared_fp8_sampler::argmax_248k(
                d_logits_, d_blk_val_, d_blk_idx_, d_out_tok_, 1, V_unpad_, stream_);
        } else {
            h_step_args_[1] = static_cast<int32_t>(abs_pos);
            ck_cuda(cudaMemcpyAsync(d_pos_ids_, h_step_args_ + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D pos");
            optc::shared_fp8_sampler::sample_radix_topk64(
                d_logits_, d_blk_val_, d_blk_idx_, d_pos_ids_, d_out_tok_,
                1, V_unpad_,
                (req.top_k > 0) ? req.top_k : 64,
                req.temperature, req.top_p, req.min_p, seed, stream_,
                use_penalties ? d_token_counts_ : nullptr,
                req.presence_penalty, req.frequency_penalty, req.repetition_penalty);
        }
        ck_cuda(cudaMemcpyAsync(h_out_tok_, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H out_tok");
        ck_cuda(cudaStreamSynchronize(stream_), "sample sync");
        return *h_out_tok_;
    }

    // Geometry & config
    int   n_layers_      = 24;
    int   H_             = 2304;
    int   V_             = 201024;
    int   V_unpad_       = 200058;
    int   n_q_           = 24;
    int   n_kv_          = 8;
    int   D_             = 128;
    int   d_rel_         = 16;
    int   rel_ext_       = 1024;
    int   swa_win_       = 1024;
    int   n_blk_layers_  = 6;
    int   n_exp_         = 128;
    int   top_k_         = 8;
    int   moe_I_         = 1152;
    int   loop_start_    = 6;
    int   loop_end_      = 18;
    int   loop_passes_   = 3;
    int   loop_rank_     = 64;
    int   n_loop_        = 12;
    int   n_eff_layers_  = 48;
    int   max_ctx_       = 131072;
    float gate_beta_     = 4.0f;
    float up_beta_       = 25.0f;
    float route_scale_   = 8.0f;
    float final_softcap_ = 30.0f;
    float qk_clip_       = 22.627416997969522f;
    float rel_clip_      = 8.0f;
    float log_n_floor_   = 8192.0f;
    float log_alpha_     = 0.1f;
    float eps_           = 1e-6f;
    bool  use_fp8_kv_    = true;
    bool  trace_enabled_ = false;
    bool  profile_enabled_ = false;

    struct ProfAccum {
        double attn_res_and_gate_ms = 0;
        double dense_qkv_ms         = 0;
        double sconv_kv_ms          = 0;
        double attn_ms              = 0;
        double wo_sconv_ms          = 0;
        double mlp_res_gate_ms      = 0;
        double router_ms            = 0;
        double moe_nvfp4_w13_ms     = 0;
        double moe_nvfp4_w2_ms      = 0;
        double moe_mxfp8_w13_ms     = 0;
        double moe_mxfp8_w2_ms      = 0;
        double post_mlp_ms          = 0;
    };
    ProfAccum prof_{};
    std::chrono::steady_clock::time_point prof_t_{};

    // GPU slabs, cuBLAS, CUDA Graph & stream
    cudaStream_t    stream_          = nullptr;
    cublasHandle_t  cublas_          = nullptr;
    cudaGraph_t     t1_graph_          = nullptr;
    cudaGraphExec_t t1_graph_exec_     = nullptr;
    cudaGraph_t     t1_dspark_graph_   = nullptr;
    cudaGraphExec_t t1_dspark_graph_exec_ = nullptr;
    cudaGraph_t     verify_graph_      = nullptr;
    cudaGraphExec_t verify_graph_exec_ = nullptr;
    int             verify_graph_b_  = 0;
    cudaGraph_t     dspark_round_graph_      = nullptr;
    cudaGraphExec_t dspark_round_graph_exec_ = nullptr;
    int             dspark_round_graph_b_    = 0;
    int             dspark_block_    = kDsparkBlock;
    void*           d_weights_slab_  = nullptr;
    void*           d_kv_slab_       = nullptr;
    size_t          kv_slab_bytes_   = 0;
    void*           d_conv_slab_     = nullptr;
    size_t          conv_slab_bytes_ = 0;
    void*           d_scratch_slab_  = nullptr;
    int32_t*        h_out_tok_       = nullptr;
    int32_t*        h_step_args_     = nullptr;

    // Weights
    const __nv_bfloat16* w_embed_      = nullptr;
    const float*         w_embed_norm_ = nullptr;
    const float*         w_final_norm_ = nullptr;
    const float*         w_out_res_q_  = nullptr;
    const float*         w_msg_q_      = nullptr;
    Fp8LinearW           w_lm_head_;
    std::vector<LayerWeights> layers_;

    // KV & conv slices (48 effective layers)
    std::vector<KvSlice>   kv_slices_;
    std::vector<ConvSlice> conv_slices_;

    // Scratch pointers (inside d_scratch_slab_)
    __nv_bfloat16* d_block_states_ = nullptr;
    __nv_bfloat16* d_prev_blk_     = nullptr;
    __nv_bfloat16* d_h_            = nullptr;
    __nv_bfloat16* d_pre_h_        = nullptr;
    __nv_bfloat16* d_prev_h_       = nullptr;
    __nv_bfloat16* d_res_mid_      = nullptr;
    __nv_bfloat16* d_attn_out_     = nullptr;
    __nv_bfloat16* d_mlp_out_      = nullptr;
    __nv_bfloat16* d_q_in_         = nullptr;
    __nv_bfloat16* d_k_in_         = nullptr;
    __nv_bfloat16* d_v_in_         = nullptr;
    __nv_bfloat16* d_h_mlp_        = nullptr;
    __nv_bfloat16* d_mlp_in_       = nullptr;
    __nv_bfloat16* d_msgs_         = nullptr;
    __nv_bfloat16* d_mixed_        = nullptr;
    __nv_bfloat16* d_Q_            = nullptr;
    __nv_bfloat16* d_gate_         = nullptr;
    __nv_bfloat16* d_attn_cat_     = nullptr;
    __nv_bfloat16* d_K_            = nullptr;
    __nv_bfloat16* d_V_            = nullptr;
    __nv_bfloat16* d_R_            = nullptr;
    float*         d_dyn_k_        = nullptr;
    float*         d_dyn_v_        = nullptr;
    float*         d_sinks_        = nullptr;
    int32_t*       d_top_idx_      = nullptr;
    float*         d_top_w_        = nullptr;
    __nv_bfloat16* d_moe_mid_      = nullptr;
    uint8_t*       d_x_fp8_        = nullptr;
    float*         d_x_sc_         = nullptr;
    float*         d_logits_       = nullptr;
    int32_t*       d_tok_ids_      = nullptr;
    int32_t*       d_pos_ids_      = nullptr;
    int32_t*       d_out_tok_      = nullptr;
    float*         d_blk_val_      = nullptr;
    int32_t*       d_blk_idx_      = nullptr;
    int32_t*       d_token_counts_ = nullptr;
    __nv_bfloat16* d_mg_cat_       = nullptr;
    float*         d_mg_mid_       = nullptr;
    float*         d_mg_fg_        = nullptr;
    float*         d_mg_mg_        = nullptr;
    __nv_bfloat16* d_tmp_h_        = nullptr;
    float*         d_rtr_f32_      = nullptr;
    float*         d_rtr_logits_   = nullptr;
    float*         d_attn_part_m_  = nullptr;
    float*         d_attn_part_l_  = nullptr;
    float*         d_attn_part_o_  = nullptr;
    int32_t*       d_sorted_tk_    = nullptr;
    int32_t*       d_tk_to_slot_   = nullptr;
    optc::inkling2::MoeTileDesc* d_moe_tiles_ = nullptr;
    int32_t*       d_num_tiles_    = nullptr;
    __nv_bfloat16* d_x_sorted_     = nullptr;
    __nv_bfloat16* d_out_sorted_   = nullptr;
    int32_t*       d_step_args_    = nullptr;

    // 3L DSpark Block-8 Markov Drafter state & weights
    bool   dspark_loaded_     = false;
    int    dspark_n_layers_   = 3;
    int    dspark_I_          = 9216;
    int    dspark_swa_win_    = 1024;
    float  dspark_rope_theta_ = 1000000.0f;
    int    dspark_tap_ids_[4] = {5, 23, 41, 48};
    int    moe_tc_min_t_      = 17;

    void*    d_dspark_weights_   = nullptr;
    void*    d_dspark_kv_slab_   = nullptr;
    void*    d_dspark_scratch_   = nullptr;
    void*    d_conv_backup_      = nullptr;
    void*    d_verify_conv_hist_ = nullptr;
    int32_t* h_accept_buf_       = nullptr;

    const float*         ds_fuse_alpha_ = nullptr;
    const __nv_bfloat16* ds_mask_embed_ = nullptr;
    const float*         ds_norm_       = nullptr;
    const float*         ds_mk_dflare_  = nullptr;
    const __nv_bfloat16* ds_mk_w1_      = nullptr;
    const __nv_bfloat16* ds_mk_rnn_w_   = nullptr;
    const float*         ds_mk_rnn_b_   = nullptr;
    Fp8LinearW           ds_mk_fold_w_;
    const float*         ds_mk_fold_b_  = nullptr;
    std::vector<DSparkLayerW>  ds_layers_;
    std::vector<DSparkKvSlice> ds_kv_;

    __nv_bfloat16* d_taps_           = nullptr;
    __nv_bfloat16* d_f_rnn_          = nullptr;
    __nv_bfloat16* d_ds_x_           = nullptr;
    __nv_bfloat16* d_ds_res_         = nullptr;
    __nv_bfloat16* d_ds_mlp_g_       = nullptr;
    __nv_bfloat16* d_ds_mlp_u_       = nullptr;
    float*         d_ds_mk_ctx_      = nullptr;
    __nv_bfloat16* d_ds_mk_state_    = nullptr;
    __nv_bfloat16* d_ds_mk_lat_      = nullptr;
    float*         d_ds_base_logits_ = nullptr;
    float*         d_logits_8_       = nullptr;
    int32_t*       d_verify_toks_    = nullptr;
    int32_t*       d_target_argmax_  = nullptr;
    int32_t*       d_accept_toks_    = nullptr;
    int32_t*       d_n_accept_       = nullptr;

    // Sequence state
    std::mutex           gen_mu_;
    std::vector<int32_t> resident_tokens_;
};

} // namespace

std::unique_ptr<IModelRunner> create_inkling2_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<Inkling2Runner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

PHYLOTIC_REGISTER_RUNNER(g_inkling2_runner_reg, RunnerDescriptor{
    kInkling2ArchKey,
    "Inkling-2-Mini Looped MoE Runner #5 (Blackwell NVFP4+MXFP8)",
    {RequestedKvMode::K8v8, RequestedKvMode::Bf16},
    "inkling2",
    "qwen4_bpe",
    /*supports_vision_section=*/false,
    &create_inkling2_runner,
});

bool inkling2_runner_registered() noexcept {
    return g_inkling2_runner_reg.registered &&
           RunnerRegistry::instance().contains(kInkling2ArchKey);
}

} // namespace optc
