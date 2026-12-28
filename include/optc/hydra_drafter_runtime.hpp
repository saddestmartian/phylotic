#pragma once
// ============================================================================
// Pure C++20 Runtime Loader & CUDA-Graphed Chain Drafter for `hydra_eagle_archc_v1`
// Shared across Mistral 5 Nano 95B (`nemochonk_runner.cpp`),
// Qwen 3.8 Flash-Next 125B (`flash_next_runner.cpp`), and
// Muse-Glimmer 30B (`dense_hybrid_runner.cpp`).
//
// Zero `kernels/*.cuh` includes — all CUDA launches route through
// `optc::hydra_launch::*` compiled in `src/runners/hydra_drafter_kernels.cu`.
// ============================================================================

#include "optc/arena.hpp"
#include "optc/container.hpp"
#include "optc/json_mini.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace optc {

namespace hydra_launch {

static constexpr int kMaxHydraHeads = 8;
static constexpr int kHydraHeadBlkRows = 32;

cudaError_t step(
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* embed_table,
    const int32_t* d_prev_tok,
    const float* norm_w,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* W_down,
    const float* final_nw,
    const __nv_bfloat16* lm_head,
    const int32_t* draft_vocab_ids,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* h_next,
    float* d_blk_val,
    int32_t* d_blk_idx,
    int32_t* d_out_tok,
    int H, int R, int V_draft, int V_target,
    cudaStream_t stream,
    float eps
);

cudaError_t select_row_bf16(
    const __nv_bfloat16* d_src,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

cudaError_t extract_hc4_mean_row_bf16(
    const __nv_bfloat16* d_x_hc4,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

cudaError_t extract_wide_res_row_bf16(
    const float* d_streams,
    const float* d_readout_logit,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
);

} // namespace hydra_launch

struct HydraEagleArchCConfig {
    int hidden_size = 0;
    int rank = 0;
    int n_heads = 0;
    int active_k = 0;
    int draft_vocab_size = 0;
    int target_vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    std::string target_family;
    std::string tap_mode;
};

struct HydraHeadWeights {
    const float*         norm_w = nullptr; // [H] FP32
    const __nv_bfloat16* w_gate = nullptr; // [R, H] BF16
    const __nv_bfloat16* w_up   = nullptr; // [R, H] BF16
    const __nv_bfloat16* w_down = nullptr; // [H, R] BF16
};

inline bool is_hydra_archc_metadata(const std::string& meta_json) {
    if (meta_json.empty()) return false;
    JsonVal root;
    if (parse_json_root_public(meta_json, root) && root.kind == JsonVal::JObj) {
        if (const auto* av = root.get("arch"); av && av->kind == JsonVal::JStr) {
            return av->str == "hydra_eagle_archc_v1";
        }
        return false;
    }
    return false;
}

class HydraEagleArchCRuntime {
public:
    using Embed1TokFn = std::function<void(const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st)>;

    HydraEagleArchCRuntime() = default;
    ~HydraEagleArchCRuntime() { release(); }

    HydraEagleArchCRuntime(const HydraEagleArchCRuntime&) = delete;
    HydraEagleArchCRuntime& operator=(const HydraEagleArchCRuntime&) = delete;

    void destroy_graph() noexcept {
        if (draft_graph_exec_) {
            (void)cudaGraphExecDestroy(draft_graph_exec_);
            draft_graph_exec_ = nullptr;
        }
        captured_embed_ptr_ = nullptr;
        captured_used_cb_   = false;
        captured_stream_    = nullptr;
    }

    void release() {
        destroy_graph();
        if (ev_draft_done_) {
            (void)cudaEventDestroy(ev_draft_done_);
            ev_draft_done_ = nullptr;
        }
        if (h_pinned_io_) {
            (void)cudaFreeHost(h_pinned_io_);
            h_pinned_io_ = nullptr;
            h_anchor_tok_ = nullptr;
            h_out_toks_ = nullptr;
        }
        scratch_arena_.reset();
        weight_arena_.reset();
        loaded_ = false;
        h0_valid_ = false;
        graph_capture_failed_ = false;
    }

    void load(
        const OptcReader& rd,
        int expected_H,
        int expected_V,
        const std::string& expected_tap_mode = "",
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL,
        size_t contiguous_payload_bytes = 0ULL,
        cudaStream_t st = nullptr
    ) {
        release();
        JsonVal root;
        if (!parse_json_root_public(rd.metadata_json(), root) || root.kind != JsonVal::JObj) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid metadata JSON");
        }
        const auto* arch_v = root.get("arch");
        if (!arch_v || arch_v->kind != JsonVal::JStr || arch_v->str != "hydra_eagle_archc_v1") {
            throw std::runtime_error("HydraEagleArchCRuntime: expected arch='hydra_eagle_archc_v1'");
        }
        auto jint = [&](const char* k, int def) -> int {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JNum) {
                if (!std::isfinite(v->num) || v->num < 0.0 || v->num > static_cast<double>(INT_MAX)) {
                    throw std::runtime_error(std::string("HydraEagleArchCRuntime: out-of-range integer for ") + k);
                }
                return static_cast<int>(v->num);
            }
            return def;
        };
        auto jdbl = [&](const char* k, double def) -> double {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JNum) return v->num;
            return def;
        };
        auto jstr = [&](const char* k, const std::string& def) -> std::string {
            if (const auto* v = root.get(k); v && v->kind == JsonVal::JStr) return v->str;
            return def;
        };

        cfg_.hidden_size       = jint("hidden_size", 0);
        cfg_.rank              = jint("rank", 0);
        cfg_.n_heads           = jint("n_heads", 0);
        cfg_.draft_vocab_size  = jint("draft_vocab_size", 0);
        cfg_.target_vocab_size = expected_V;
        cfg_.rms_norm_eps      = static_cast<float>(jdbl("rms_norm_eps", 1e-6));
        cfg_.target_family     = jstr("target_family", "");
        cfg_.tap_mode          = jstr("tap_mode", "");

        if (cfg_.hidden_size <= 0 || cfg_.hidden_size != expected_H || (cfg_.hidden_size & 7) != 0 || cfg_.hidden_size > 12288) {
            throw std::runtime_error(
                "HydraEagleArchCRuntime: hidden_size mismatch or invalid (" +
                std::to_string(cfg_.hidden_size) + " vs expected " + std::to_string(expected_H) + ")");
        }
        if (expected_V <= 0) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid expected_V " + std::to_string(expected_V));
        }
        if (cfg_.rank <= 0 || (cfg_.rank & 7) != 0 || cfg_.rank > 12288) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid rank " + std::to_string(cfg_.rank));
        }
        if (cfg_.n_heads <= 0 || cfg_.n_heads > hydra_launch::kMaxHydraHeads) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid n_heads " + std::to_string(cfg_.n_heads));
        }
        if (cfg_.draft_vocab_size <= 0) {
            throw std::runtime_error("HydraEagleArchCRuntime: invalid draft_vocab_size");
        }
        if (!(cfg_.rms_norm_eps > 0.0f) || !std::isfinite(cfg_.rms_norm_eps)) {
            cfg_.rms_norm_eps = 1e-6f;
        }
        if (!expected_tap_mode.empty() && !cfg_.tap_mode.empty()) {
            const bool tap_ok = (cfg_.tap_mode == expected_tap_mode) ||
                (expected_tap_mode == "block_readout" && cfg_.tap_mode == "readout");
            if (!tap_ok) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tap_mode mismatch ('" + cfg_.tap_mode +
                    "' vs expected '" + expected_tap_mode + "')");
            }
        }

        // Configurable active chain depth via OPTC_HYDRA_K (default min(n_heads, 4))
        int eff_k = (std::min)(cfg_.n_heads, 4);
        if (const char* env_k = std::getenv("OPTC_HYDRA_K"); env_k && *env_k) {
            char* endp = nullptr;
            const long parsed = std::strtol(env_k, &endp, 10);
            if (endp != env_k && *endp == '\0' && parsed >= 1) {
                eff_k = (std::min)(cfg_.n_heads, static_cast<int>(parsed));
            }
        }
        cfg_.active_k = eff_k;
        use_graph_ = (std::getenv("OPTC_HYDRA_NO_GRAPH") == nullptr);

        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t R = static_cast<size_t>(cfg_.rank);
        const size_t V = static_cast<size_t>(cfg_.draft_vocab_size);

        std::vector<std::string> req_names;
        req_names.reserve(static_cast<size_t>(cfg_.n_heads) * 4ULL + 3ULL);
        for (int k = 0; k < cfg_.n_heads; ++k) {
            const std::string p = "hydra.head." + std::to_string(k);
            req_names.push_back(p + ".norm.weight");
            req_names.push_back(p + ".w_gate.weight");
            req_names.push_back(p + ".w_up.weight");
            req_names.push_back(p + ".w_down.weight");
        }
        req_names.push_back("hydra.final_norm.weight");
        req_names.push_back("hydra.lm_head.weight");
        const bool has_vocab_ids = rd.has("hydra.draft_vocab_ids");
        if (has_vocab_ids) {
            req_names.push_back("hydra.draft_vocab_ids");
        } else if (cfg_.draft_vocab_size > expected_V) {
            throw std::runtime_error(
                "HydraEagleArchCRuntime: identity draft_vocab_size exceeds target vocab_size");
        }

        size_t total_w_bytes = 4096ULL;
        size_t max_tensor_bytes = 0ULL;
        for (const auto& nm : req_names) {
            if (!rd.has(nm)) {
                throw std::runtime_error("HydraEagleArchCRuntime: missing tensor '" + nm + "'");
            }
            const auto& e = rd.entry(nm);
            total_w_bytes += ((static_cast<size_t>(e.nbytes) + 255ULL) & ~255ULL);
            if (static_cast<size_t>(e.nbytes) > max_tensor_bytes) max_tensor_bytes = static_cast<size_t>(e.nbytes);
        }

        // Validate every `hydra.draft_vocab_ids` entry against `[0, expected_V)` before GPU use!
        if (has_vocab_ids) {
            const auto& ve = rd.entry("hydra.draft_vocab_ids");
            if (ve.format != static_cast<uint8_t>(QuantFormat::FP32)) {
                throw std::runtime_error("HydraEagleArchCRuntime: hydra.draft_vocab_ids must use FMT_FP32 tag");
            }
            if (static_cast<size_t>(ve.nbytes) != V * sizeof(int32_t)) {
                throw std::runtime_error("HydraEagleArchCRuntime: hydra.draft_vocab_ids byte size mismatch");
            }
            std::vector<int32_t> h_vids(V);
            rd.read_tensor_into("hydra.draft_vocab_ids", h_vids.data(), /*verify_checksum=*/false);
            for (size_t i = 0; i < V; ++i) {
                if (h_vids[i] < 0 || h_vids[i] >= expected_V) {
                    throw std::runtime_error(
                        "HydraEagleArchCRuntime: hydra.draft_vocab_ids[" + std::to_string(i) +
                        "]=" + std::to_string(h_vids[i]) + " out of target vocab [0, " +
                        std::to_string(expected_V) + ")");
                }
            }
        }

        std::vector<uint8_t> host_stage;
        if (!contiguous_base) {
            weight_arena_ = std::make_unique<StaticVramArena>(total_w_bytes);
            host_stage.resize(max_tensor_bytes);
        }

        auto bind_tensor = [&](const std::string& nm, size_t expected_bytes, QuantFormat expected_fmt) -> void* {
            const auto& e = rd.entry(nm);
            if (e.format != static_cast<uint8_t>(expected_fmt)) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tensor '" + nm + "' unexpected format " + std::to_string(e.format));
            }
            if (static_cast<size_t>(e.nbytes) != expected_bytes) {
                throw std::runtime_error(
                    "HydraEagleArchCRuntime: tensor '" + nm + "' nbytes=" +
                    std::to_string(e.nbytes) + " != expected " + std::to_string(expected_bytes));
            }
            if (contiguous_base) {
                if (e.data_offset < contiguous_fstart) {
                    throw std::runtime_error("HydraEagleArchCRuntime: tensor offset before contiguous_fstart: " + nm);
                }
                const uint64_t rel = e.data_offset - contiguous_fstart;
                if (contiguous_payload_bytes > 0ULL &&
                    (rel > contiguous_payload_bytes || expected_bytes > contiguous_payload_bytes - rel)) {
                    throw std::runtime_error("HydraEagleArchCRuntime: tensor exceeds contiguous_payload_bytes: " + nm);
                }
                return contiguous_base + rel;
            }
            uint8_t* dst = weight_arena_->alloc_typed<uint8_t>(static_cast<size_t>(e.nbytes));
            rd.read_tensor_into(nm, host_stage.data(), /*verify_checksum=*/false);
            const cudaError_t err = cudaMemcpy(dst, host_stage.data(), static_cast<size_t>(e.nbytes), cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("HydraEagleArchCRuntime: cudaMemcpy failed for ") + nm + ": " + cudaGetErrorString(err));
            }
            return dst;
        };

        for (int k = 0; k < cfg_.n_heads; ++k) {
            const std::string p = "hydra.head." + std::to_string(k);
            heads_[static_cast<size_t>(k)].norm_w =
                static_cast<const float*>(bind_tensor(p + ".norm.weight", H * sizeof(float), QuantFormat::FP32));
            heads_[static_cast<size_t>(k)].w_gate =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_gate.weight", R * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
            heads_[static_cast<size_t>(k)].w_up =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_up.weight", R * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
            heads_[static_cast<size_t>(k)].w_down =
                static_cast<const __nv_bfloat16*>(bind_tensor(p + ".w_down.weight", H * R * sizeof(__nv_bfloat16), QuantFormat::BF16));
        }
        d_final_norm_w_ = static_cast<const float*>(bind_tensor("hydra.final_norm.weight", H * sizeof(float), QuantFormat::FP32));
        d_lm_head_      = static_cast<const __nv_bfloat16*>(bind_tensor("hydra.lm_head.weight", V * H * sizeof(__nv_bfloat16), QuantFormat::BF16));
        if (has_vocab_ids) {
            // Packed as int32 payload under FMT_FP32 tag (4 bytes/elem)
            d_draft_vocab_ids_ = static_cast<const int32_t*>(bind_tensor("hydra.draft_vocab_ids", V * sizeof(int32_t), QuantFormat::FP32));
        } else {
            d_draft_vocab_ids_ = nullptr;
        }

        // Allocate compact runtime scratch arena (<1 MiB)
        const int n_blks = (cfg_.draft_vocab_size + hydra_launch::kHydraHeadBlkRows - 1) / hydra_launch::kHydraHeadBlkRows;
        const size_t scratch_bytes =
            (4ULL * H + R) * sizeof(__nv_bfloat16) +
            static_cast<size_t>(n_blks) * (sizeof(float) + sizeof(int32_t)) +
            (hydra_launch::kMaxHydraHeads + 4ULL) * sizeof(int32_t) +
            8192ULL;
        scratch_arena_  = std::make_unique<StaticVramArena>(scratch_bytes);
        d_h0_bf16_      = scratch_arena_->alloc_typed<__nv_bfloat16>(H);
        d_h_a_          = scratch_arena_->alloc_typed<__nv_bfloat16>(H);
        d_h_b_          = scratch_arena_->alloc_typed<__nv_bfloat16>(H);
        d_emb_row_bf16_ = scratch_arena_->alloc_typed<__nv_bfloat16>(H);
        d_mid_          = scratch_arena_->alloc_typed<__nv_bfloat16>(R);
        d_blk_val_      = scratch_arena_->alloc_typed<float>(static_cast<size_t>(n_blks));
        d_blk_idx_      = scratch_arena_->alloc_typed<int32_t>(static_cast<size_t>(n_blks));
        d_zero_idx_     = scratch_arena_->alloc_typed<int32_t>(1);
        d_anchor_tok_   = scratch_arena_->alloc_typed<int32_t>(1);
        d_out_toks_     = scratch_arena_->alloc_typed<int32_t>(static_cast<size_t>(hydra_launch::kMaxHydraHeads));

        // Pinned host I/O: slot 0 = anchor_tok H2D, slots 1..K = drafted tokens D2H
        const size_t pinned_elems = static_cast<size_t>(hydra_launch::kMaxHydraHeads) + 1ULL;
        check_cuda(cudaHostAlloc(&h_pinned_io_, pinned_elems * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc");
        h_anchor_tok_ = h_pinned_io_;
        h_out_toks_   = h_pinned_io_ + 1;
        *h_anchor_tok_ = 0;

        check_cuda(cudaMemcpyAsync(d_zero_idx_, h_anchor_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, st), "init d_zero_idx");
        check_cuda(cudaMemsetAsync(d_h0_bf16_, 0, H * sizeof(__nv_bfloat16), st), "init d_h0_bf16");
        check_cuda(st ? cudaStreamSynchronize(st) : cudaDeviceSynchronize(), "init sync");

        check_cuda(cudaEventCreateWithFlags(&ev_draft_done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");

        loaded_ = true;
        h0_valid_ = false;
        vram_bytes_ = total_w_bytes + scratch_bytes;

        std::printf(
            "[HYDRA-ARCHC] Loaded hydra_eagle_archc_v1 (family=%s H=%d R=%d K=%d/%d V=%d/%d eps=%.1e vram=%.1f MiB)\n",
            cfg_.target_family.c_str(), cfg_.hidden_size, cfg_.rank,
            cfg_.active_k, cfg_.n_heads, cfg_.draft_vocab_size, cfg_.target_vocab_size,
            cfg_.rms_norm_eps, static_cast<double>(vram_bytes_) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    // Run K sequential token-conditioned Hydra heads on GPU (captured into 1 CUDA Graph when possible!)
    // and return K target-vocab-remapped candidate token IDs in `out_cands[0..out_k-1]`.
    void draft_chain_to_host(
        int32_t anchor_tok,
        int32_t* out_cands,
        int& out_k,
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        cudaStream_t st
    ) {
        out_k = 0;
        if (!loaded_ || !h0_valid_ || !out_cands) return;
        if (anchor_tok < 0 || anchor_tok >= cfg_.target_vocab_size) return;
        const bool used_cb = (d_embed_table == nullptr);
        if (used_cb && !decode_embed_1tok) {
            throw std::runtime_error("HydraEagleArchCRuntime: neither dense embed_table nor decode_embed_1tok provided");
        }

        const int K = cfg_.active_k;
        *h_anchor_tok_ = anchor_tok;
        check_cuda(
            cudaMemcpyAsync(d_anchor_tok_, h_anchor_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "H2D anchor_tok");

        // Invalidate cached CUDA Graph if caller changes embedding source or stream
        if (draft_graph_exec_ &&
            (captured_embed_ptr_ != d_embed_table || captured_used_cb_ != used_cb || captured_stream_ != st)) {
            destroy_graph();
            graph_capture_failed_ = false;
        }

        if (use_graph_ && !draft_graph_exec_ && !graph_capture_failed_) {
            const cudaError_t beg_err = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (beg_err == cudaSuccess) {
                bool capture_active = true;
                cudaGraph_t graph = nullptr;
                try {
                    enqueue_chain_kernels(d_embed_table, decode_embed_1tok, st);
                    const cudaError_t end_err = cudaStreamEndCapture(st, &graph);
                    capture_active = false;
                    if (end_err == cudaSuccess && graph != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        const cudaError_t inst_err = cudaGraphInstantiate(&draft_graph_exec_, graph, 0);
#else
                        const cudaError_t inst_err = cudaGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
#endif
                        (void)cudaGraphDestroy(graph);
                        if (inst_err == cudaSuccess) {
                            captured_embed_ptr_ = d_embed_table;
                            captured_used_cb_   = used_cb;
                            captured_stream_    = st;
                        } else {
                            draft_graph_exec_ = nullptr;
                            graph_capture_failed_ = true;
                        }
                    } else {
                        if (graph) (void)cudaGraphDestroy(graph);
                        graph_capture_failed_ = true;
                    }
                } catch (...) {
                    if (capture_active) {
                        cudaGraph_t discard_g = nullptr;
                        (void)cudaStreamEndCapture(st, &discard_g);
                        if (discard_g) (void)cudaGraphDestroy(discard_g);
                    }
                    throw;
                }
            } else {
                graph_capture_failed_ = true;
            }
        }

        if (draft_graph_exec_) {
            check_cuda(cudaGraphLaunch(draft_graph_exec_, st), "cudaGraphLaunch");
        } else {
            enqueue_chain_kernels(d_embed_table, decode_embed_1tok, st);
        }

        check_cuda(
            cudaMemcpyAsync(h_out_toks_, d_out_toks_, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
            "D2H out_toks");
        check_cuda(cudaEventRecord(ev_draft_done_, st), "cudaEventRecord");
        wddm_safe_wait(ev_draft_done_);

        int valid_k = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t tid = h_out_toks_[k];
            if (tid < 0 || tid >= cfg_.target_vocab_size) break;
            out_cands[valid_k++] = tid;
        }
        out_k = valid_k;
    }

    bool is_loaded() const noexcept { return loaded_; }
    bool h0_valid() const noexcept { return h0_valid_; }
    void set_h0_valid(bool v) noexcept { h0_valid_ = v; }
    void invalidate_h0() noexcept { h0_valid_ = false; }

    __nv_bfloat16* d_h0_bf16() noexcept { return d_h0_bf16_; }
    const HydraEagleArchCConfig& config() const noexcept { return cfg_; }
    int active_k() const noexcept { return cfg_.active_k; }
    int block_size() const noexcept { return cfg_.active_k + 1; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }
    std::string label() const {
        return "Hydra-ArchC-K" + std::to_string(cfg_.active_k) + "(R=" + std::to_string(cfg_.rank) +
               ",V=" + std::to_string(cfg_.draft_vocab_size) + ")";
    }

private:
    static void check_cuda(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("HydraEagleArchCRuntime: ") + what + " failed: " + cudaGetErrorString(err));
        }
    }

    static void wddm_safe_wait(cudaEvent_t ev) {
        for (int spin = 0; spin < 2000; ++spin) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) check_cuda(q, "cudaEventQuery");
        }
        while (true) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) check_cuda(q, "cudaEventQuery");
            std::this_thread::yield();
        }
    }

    void enqueue_chain_kernels(
        const __nv_bfloat16* d_embed_table,
        const Embed1TokFn& decode_embed_1tok,
        cudaStream_t st
    ) {
        const int K = cfg_.active_k;
        const int H = cfg_.hidden_size;
        const int R = cfg_.rank;
        const int V = cfg_.draft_vocab_size;
        const int V_tgt = cfg_.target_vocab_size;
        const float eps = cfg_.rms_norm_eps;

        for (int k = 0; k < K; ++k) {
            const auto& hw = heads_[static_cast<size_t>(k)];
            const __nv_bfloat16* h_in = (k == 0) ? d_h0_bf16_ : ((k & 1) ? d_h_a_ : d_h_b_);
            __nv_bfloat16*       h_out = (k & 1) ? d_h_b_ : d_h_a_;
            const int32_t*       prev_tok = (k == 0) ? d_anchor_tok_ : (d_out_toks_ + (k - 1));

            const __nv_bfloat16* emb_ptr = d_embed_table;
            const int32_t*       idx_ptr = prev_tok;
            int step_v_tgt = V_tgt;
            if (!emb_ptr) {
                decode_embed_1tok(prev_tok, d_emb_row_bf16_, st);
                emb_ptr = d_emb_row_bf16_;
                idx_ptr = d_zero_idx_;
                step_v_tgt = 1;
            }

            check_cuda(
                hydra_launch::step(
                    h_in, emb_ptr, idx_ptr,
                    hw.norm_w, hw.w_gate, hw.w_up, hw.w_down,
                    d_final_norm_w_, d_lm_head_, d_draft_vocab_ids_,
                    d_mid_, h_out, d_blk_val_, d_blk_idx_, d_out_toks_ + k,
                    H, R, V, step_v_tgt, st, eps),
                "hydra_launch::step");
        }
    }

    HydraEagleArchCConfig cfg_{};
    std::array<HydraHeadWeights, hydra_launch::kMaxHydraHeads> heads_{};
    const float*         d_final_norm_w_    = nullptr;
    const __nv_bfloat16* d_lm_head_         = nullptr;
    const int32_t*       d_draft_vocab_ids_ = nullptr;

    std::unique_ptr<StaticVramArena> weight_arena_;
    std::unique_ptr<StaticVramArena> scratch_arena_;
    __nv_bfloat16* d_h0_bf16_      = nullptr;
    __nv_bfloat16* d_h_a_          = nullptr;
    __nv_bfloat16* d_h_b_          = nullptr;
    __nv_bfloat16* d_emb_row_bf16_ = nullptr;
    __nv_bfloat16* d_mid_          = nullptr;
    float*         d_blk_val_      = nullptr;
    int32_t*       d_blk_idx_      = nullptr;
    int32_t*       d_zero_idx_     = nullptr;
    int32_t*       d_anchor_tok_   = nullptr;
    int32_t*       d_out_toks_     = nullptr;
    int32_t*       h_pinned_io_    = nullptr;
    int32_t*       h_anchor_tok_   = nullptr;
    int32_t*       h_out_toks_     = nullptr;

    cudaEvent_t          ev_draft_done_        = nullptr;
    cudaGraphExec_t      draft_graph_exec_     = nullptr;
    const __nv_bfloat16* captured_embed_ptr_   = nullptr;
    bool                 captured_used_cb_     = false;
    cudaStream_t         captured_stream_      = nullptr;
    bool                 use_graph_            = true;
    bool                 graph_capture_failed_ = false;
    bool                 loaded_               = false;
    bool                 h0_valid_             = false;
    size_t               vram_bytes_           = 0;
};

} // namespace optc
