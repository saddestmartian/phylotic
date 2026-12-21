#pragma once
// Pure C++20 Model Runner Seam (`model_runner.hpp`) — ZERO CUDA headers!
// Defines the request/lifecycle boundary (`IModelRunner`), CLI configuration (`ServerConfig`),
// metadata/diagnostics structs, and RAII warmup guard (`RunnerWarmupGuard`).

#include "http_server.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace optc {

inline constexpr uint64_t kWave8BHcNvfp42TMask12L = 0x001fc0000003fULL;
inline constexpr int kServerTreeVerifyMaxNodes = 32;
inline constexpr int kServerMaxFastChainDepth = 16;

struct ServerConfig {
    std::string model_path;
    std::string drafter_path;
    std::string drafter_v3_path;
    std::string drafter_dmtp_path;
    std::string solospec_lora_path;
    std::string solospec_mode; // "1p_duallane" | "2p_tree32" | "auto" | "off"
    bool solospec_mode_explicit = false;
    int solospec_min_ctx = 2048;
    int solospec_attn_mode = 0; // 0=row0_only, 1=all_ver, 2=causal_pos
    bool solospec_litetree_opt = true;
    bool solospec_litetree_explicit = false;
    bool solospec_soft_carry = true;
    int solospec_shared_topk = 0;
    bool solospec_greedy_only = false;
    bool solospec_supertree = false;
    int solospec_supertree_depth = 3;
    float solospec_supertree_alpha = 0.65f;
    std::string ple_path;
    std::string ple_df11_path;
    bool ple_int4 = true;
    size_t ple_vram_cache_mb = 0;
    size_t ple_cache_mb = 0;       // Direct NVMe CLOCK cache budget in MiB (0 = default 2048 MiB)
    std::string reasoning_effort;  // Optional Qwen4/Flash-Next reasoning effort ("xhigh" | "medium" | "low")
    bool sam_enabled = false;
    bool no_sam = false;
    bool sam_tail_only = false;
    int sam_k = 8;
    bool sam_k_explicit = false;
    int sam_max_k = 15;
    bool sam_max_k_explicit = false;
    int sam_min_match = 3;
    bool sam_min_match_explicit = false;
    int sam_max_ext = 4;
    int sam_prefix_min_match = 4;
    bool sam_prefix_min_match_explicit = false;
    int spec_tree_size = 16;
    bool spec_tree_size_explicit = false;
    int v3_max_depth = 10;
    int v3_beam_width = 4;
    int v3_max_nodes = 16;
    bool v3_max_nodes_explicit = false;
    int v3_min_k = 2;
    float v3_conf_thresh = 0.35f;
    bool v3_overlap_ingest = true;
    bool v3_gpu_tree = true;
    bool v3_greedy_only = false;
    bool v3_archb_chain_env = true;
    int v3_archb_depth = 6;
    bool v3_stoch_chain = true;
    float v3_archb_draft_temp = 0.0f;
    float v3_archb_conf_thresh = 0.0f;
    int prefill_skip_head_override = -1;
    int prefill_idx_group_override = 0;
    bool hc_nvfp4_2t_mask_override_set = false;
    uint64_t hc_nvfp4_2t_mask_override = 0;
    std::string tok_path = "tokenizer.json";
    bool tok_path_explicit = false;
    std::string host = "127.0.0.1";
    int port = 8099;
    int max_ctx_override = 0;
    int vram_mb_override = 0;
    int prefill_chunk_override = 0;
    bool k8v8_only_kv = false;
    bool k8v8_only_explicit_off = false;
    bool k4v4_only_kv = false;
    bool nvfp4_kv = false;
    bool cold_kv_enabled = false;
    int cold_kv_hot_blocks = 0;
    bool lsa_indexer_enabled = false;
    std::string defect_kidx_codebook_path;
    bool smoke_test = false;
    int k_draft_override = 0;
    float default_temperature = 0.70f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    float default_presence_penalty = 0.0f;
    float default_frequency_penalty = 0.0f;
    float default_repetition_penalty = 1.0f;
    std::string answer_room_mode = "auto"; // "auto" | "0" | "<N>"
    int thinking_loop_tokens = 384;        // 0 = off
    std::string loop_dir;
    int loop_depth = 1;
    bool loop_depth_explicit = false;
    std::string model_id_override;
    std::string kv_cache_dir;
    size_t kv_cache_max_gb = 32;
};

struct RunnerInfo {
    std::string model_id;
    std::string arch_family;
    int max_context = 0;
    int vocab_size = 0;
    bool is_gpu_engine = false;
    std::string gpu_label;
    std::string kv_label;
    std::string drafter_label;
};

struct RunnerDiagnostics {
    bool k8v8_or_k4v4_only = false;
    size_t leaked_bf16_snapshot_bytes = 0;
};

struct LiveTelemetryHooks {
    void* ctx = nullptr;
    void (*note_prefill)(void* ctx, int prompt_n, int cache_n) = nullptr;
    void (*add_tokens)(void* ctx, int n_tokens) = nullptr;

    void emit_prefill(int prompt_n, int cache_n) const noexcept {
        if (note_prefill) note_prefill(ctx, prompt_n, cache_n);
    }

    void emit_tokens(int n_tokens) const noexcept {
        if (add_tokens) add_tokens(ctx, n_tokens);
    }
};

class IModelRunner {
public:
    virtual ~IModelRunner() = default;

    virtual RunnerInfo info() const = 0;
    virtual GenerateStats generate(const GenerateRequest& req, TokenCallback cb) = 0;
    virtual std::string health_extra_json() const { return ""; }
    virtual std::string telemetry_extra_json() const = 0;
    virtual void set_live_telemetry_hooks(LiveTelemetryHooks hooks) { (void)hooks; }
    virtual void clear_caches_and_reset_sampling() = 0;
    virtual RunnerDiagnostics diagnostics() = 0;
    virtual bool verify_graph_determinism(int steps, int replays, std::string& err_out) = 0;
    virtual void start_background_warmup() = 0;
    virtual void stop_background_warmup() = 0;
    virtual size_t flush_prefix_cache_to_disk() { return 0; }
    virtual size_t warm_prefix_cache_from_disk() { return 0; }
};

// RAII guard ensuring any background warmup thread is always cleanly stopped on scope exit (P2-3).
struct RunnerWarmupGuard {
    IModelRunner* runner = nullptr;

    explicit RunnerWarmupGuard(IModelRunner* r, bool auto_start = true) : runner(r) {
        if (runner && auto_start) {
            runner->start_background_warmup();
        }
    }

    RunnerWarmupGuard(const RunnerWarmupGuard&) = delete;
    RunnerWarmupGuard& operator=(const RunnerWarmupGuard&) = delete;

    void stop() {
        if (runner) {
            runner->stop_background_warmup();
            runner = nullptr;
        }
    }

    ~RunnerWarmupGuard() {
        stop();
    }
};

} // namespace optc
