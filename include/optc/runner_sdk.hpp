#pragma once
// Phylotic Track E10 — Modular Runner SDK (`include/optc/runner_sdk.hpp`)
// Pure C++20 — ZERO CUDA headers!
//
// Composes all shared cross-runner boilerplate behind `RunnerBase : public IModelRunner`
// and `RunnerServiceKit` (`RunnerPrefixKit`, KV validation, telemetry/health JSON,
// `IVisionEncoder` attachment, `logprobs` emission, and `0 B` idle VRAM lifecycle) so a new
// frontier Runner #5+ only implements model weights and forward execution.

#include "chat_template.hpp"
#include "disk_kv_cache.hpp"
#include "model_metadata.hpp"
#include "model_runner.hpp"
#include "radix_prefix_pool.hpp"
#include "runner_registry.hpp"
#include "tokenizer.hpp"

#if defined(__has_include)
#  if __has_include("optc/vision_encoder.hpp")
#    include "optc/vision_encoder.hpp"
#    define PHYLOTIC_INCLUDED_VISION_ENCODER_HPP 1
#  endif
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace optc {

#if !defined(OPTC_VISION_ARCH_DEFINED) && !defined(PHYLOTIC_INCLUDED_VISION_ENCODER_HPP)
#define OPTC_VISION_ARCH_DEFINED
enum class VisionArch : uint8_t {
    UNKNOWN     = 0,
    MUSE_VISION = 1,
    PIXTRAL     = 2,
    QWEN_VL     = 3,
};

inline const char* vision_arch_name(VisionArch a) noexcept {
    switch (a) {
        case VisionArch::MUSE_VISION: return "muse_vision";
        case VisionArch::PIXTRAL:     return "pixtral";
        case VisionArch::QWEN_VL:     return "qwen_vl";
        case VisionArch::UNKNOWN:
        default:                      return "unknown";
    }
}

inline bool parse_vision_arch(const std::string& s, VisionArch& out) noexcept {
    std::string lo = s;
    for (char& c : lo) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (lo == "muse_vision" || lo == "muse" || lo == "siglip") {
        out = VisionArch::MUSE_VISION;
        return true;
    }
    if (lo == "pixtral" || lo == "mistral_vision") {
        out = VisionArch::PIXTRAL;
        return true;
    }
    if (lo == "qwen_vl" || lo == "qwen_vision" || lo == "qwen3_vl") {
        out = VisionArch::QWEN_VL;
        return true;
    }
    return false;
}
#endif

#if !defined(OPTC_IVISION_ENCODER_DEFINED) && !defined(PHYLOTIC_INCLUDED_VISION_ENCODER_HPP)
#define OPTC_IVISION_ENCODER_DEFINED
struct VisionEncodeOutput {
    void*                d_embeds         = nullptr;
    int32_t              total_vis_tokens = 0;
    int32_t              text_hidden_size = 0;
    std::vector<int32_t> tokens_per_image;
    std::vector<int32_t> grid_thw;
};

class IVisionEncoder {
public:
    virtual ~IVisionEncoder() = default;
    virtual VisionArch arch() const noexcept = 0;
    virtual const char* arch_name() const noexcept = 0;
    virtual int32_t text_hidden_size() const noexcept = 0;
    virtual int32_t max_images_per_request() const noexcept = 0;
    virtual bool encode_images(
        const std::vector<ImageInput>& images,
        void* cuda_stream,
        VisionEncodeOutput& out,
        std::string& err_out) = 0;
};
#endif

namespace detail {

inline constexpr size_t kRunnerSdkBytesPerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kRunnerSdkBytesPerGiB = 1024ULL * 1024ULL * 1024ULL;

inline constexpr size_t mb_to_bytes_clamped(size_t mb) noexcept {
    constexpr size_t kMaxSizeT = (std::numeric_limits<size_t>::max)();
    if (mb > kMaxSizeT / kRunnerSdkBytesPerMiB) {
        return kMaxSizeT;
    }
    return mb * kRunnerSdkBytesPerMiB;
}

inline constexpr uint64_t gb_to_bytes_clamped(size_t gb) noexcept {
    constexpr uint64_t kMaxU64 = (std::numeric_limits<uint64_t>::max)();
    const uint64_t g = static_cast<uint64_t>((std::max)(static_cast<size_t>(1), gb));
    if (g > kMaxU64 / kRunnerSdkBytesPerGiB) {
        return kMaxU64;
    }
    return g * kRunnerSdkBytesPerGiB;
}

} // namespace detail

// Shared prefix-cache lifecycle helper composing `RadixPrefixPool<PayloadT>` + `DiskKvCache`
// with automatic RAM budgeting, deterministic disk envelopes, and strict `0 B` idle VRAM contract.
template <typename PayloadT = std::vector<uint8_t>>
class RunnerPrefixKit {
public:
    using Pool        = RadixPrefixPool<PayloadT>;
    using NodeId      = typename Pool::NodeId;
    using MatchResult = typename Pool::MatchResult;

    static constexpr char kEnvelopeMagic[4] = {'S', 'D', 'K', 'P'};

    explicit RunnerPrefixKit(size_t chunk_tokens = 1, size_t max_ram_bytes = 256ULL << 20)
        : pool_(chunk_tokens), max_ram_bytes_(max_ram_bytes) {}

    void set_ram_budget_bytes(size_t max_ram_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_ram_bytes_ = max_ram_bytes;
    }

    size_t max_ram_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return max_ram_bytes_;
    }

    void configure_disk(
        const std::string& cache_dir,
        size_t max_gb,
        std::string model_fingerprint,
        std::string kv_mode_tag)
    {
        std::lock_guard<std::mutex> lk(mu_);
        model_fingerprint_ = std::move(model_fingerprint);
        kv_mode_tag_       = std::move(kv_mode_tag);
        if (cache_dir.empty()) {
            disk_.reset();
            return;
        }
        disk_ = std::make_unique<DiskKvCache>(
            std::filesystem::path(cache_dir),
            detail::gb_to_bytes_clamped(max_gb));
    }

    bool disk_enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_ != nullptr;
    }
    const std::string& model_fingerprint() const noexcept { return model_fingerprint_; }
    const std::string& kv_mode_tag() const noexcept { return kv_mode_tag_; }

    Pool& pool() noexcept { return pool_; }
    const Pool& pool() const noexcept { return pool_; }
    DiskKvCache* disk_cache() noexcept { return disk_.get(); }
    const DiskKvCache* disk_cache() const noexcept { return disk_.get(); }

    RadixPrefixPoolStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.stats();
    }

    MatchResult match_longest(std::span<const int32_t> tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.match_longest(tokens);
    }

    NodeId store_prefix(
        std::span<const int32_t> tokens,
        PayloadT payload,
        size_t ram_bytes,
        size_t vram_bytes = 0,
        int32_t kv_page_id = -1)
    {
        std::lock_guard<std::mutex> lk(mu_);
        return store_prefix_locked(tokens, std::move(payload), ram_bytes, vram_bytes, kv_page_id);
    }

    bool pin(NodeId id) {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.pin(id);
    }
    bool unpin(NodeId id) {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.unpin(id);
    }

    // Releases all weak VRAM handles across live radix nodes (enforcing `0 B` idle VRAM).
    size_t release_idle_vram() {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.release_all_vram_handles([](const typename Pool::Node&) {});
    }

    template <typename ReleaseFn>
    size_t release_idle_vram(ReleaseFn&& on_release) {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.release_all_vram_handles(std::forward<ReleaseFn>(on_release));
    }

    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        return pool_.clear();
    }

    // Persists all live payload-bearing radix nodes to `DiskKvCache` with token-sequence envelopes.
    template <typename SerializeFn>
    size_t flush_to_disk_custom(SerializeFn&& serialize_payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_ || model_fingerprint_.empty()) return 0;
        size_t flushed = 0;
        const size_t cap = pool_.arena_capacity();
        for (size_t idx = 1; idx < cap; ++idx) {
            const NodeId id = static_cast<NodeId>(idx);
            const auto* node = pool_.get_node(id);
            if (!node || !node->payload.has_value()) continue;
            const std::vector<int32_t> tokens = pool_.reconstruct_tokens(id);
            if (tokens.empty()) continue;

            std::vector<uint8_t> raw_payload;
            if (!serialize_payload(*node->payload, raw_payload)) continue;

            const std::vector<uint8_t> env = pack_envelope(tokens, raw_payload);
            const std::string hash = node->disk_hash.empty()
                ? DiskKvCache::hash_tokens_hex(tokens, 32)
                : node->disk_hash;
            if (disk_->put(
                    model_fingerprint_,
                    hash,
                    kv_mode_tag_,
                    static_cast<uint64_t>(tokens.size()),
                    env.data(),
                    env.size()) == DiskKvStatus::kOk)
            {
                ++flushed;
            }
        }
        return flushed;
    }

    // Restores persisted entries for `(model_fingerprint_, kv_mode_tag_)` from `DiskKvCache`
    // back into the radix tree up to `max_ram_bytes_`.
    template <typename DeserializeFn>
    size_t warm_from_disk_custom(DeserializeFn&& deserialize_payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_ || model_fingerprint_.empty()) return 0;
        const auto entries = disk_->list_entries(model_fingerprint_);
        size_t warmed = 0;
        for (const auto& meta : entries) {
            if (meta.kv_mode != kv_mode_tag_) continue;
            std::vector<uint8_t> env;
            uint64_t token_count = 0;
            if (disk_->get(model_fingerprint_, meta.prefix_hash_hex, kv_mode_tag_, env, &token_count) !=
                DiskKvStatus::kOk)
            {
                continue;
            }
            std::vector<int32_t> tokens;
            std::vector<uint8_t> raw_payload;
            if (!unpack_envelope(env, tokens, raw_payload)) continue;
            if (tokens.empty()) continue;
            if (max_ram_bytes_ > 0 && raw_payload.size() > max_ram_bytes_) continue;

            PayloadT obj{};
            size_t ram_bytes = 0;
            if (!deserialize_payload(raw_payload, obj, ram_bytes)) continue;
            if (max_ram_bytes_ > 0 && ram_bytes > max_ram_bytes_) continue;
            if (store_prefix_locked(tokens, std::move(obj), ram_bytes, /*vram_bytes=*/0, /*kv_page_id=*/-1) !=
                Pool::kInvalidNode)
            {
                ++warmed;
            }
        }
        return warmed;
    }

    // Convenience byte-vector overloads when `PayloadT` is `std::vector<uint8_t>`.
    size_t flush_to_disk() requires std::same_as<PayloadT, std::vector<uint8_t>> {
        return flush_to_disk_custom([](const std::vector<uint8_t>& src, std::vector<uint8_t>& dst) {
            dst = src;
            return true;
        });
    }

    size_t warm_from_disk() requires std::same_as<PayloadT, std::vector<uint8_t>> {
        return warm_from_disk_custom([](const std::vector<uint8_t>& raw, std::vector<uint8_t>& out, size_t& ram_bytes) {
            out = raw;
            ram_bytes = out.size();
            return true;
        });
    }

private:
    NodeId store_prefix_locked(
        std::span<const int32_t> tokens,
        PayloadT payload,
        size_t ram_bytes,
        size_t vram_bytes,
        int32_t kv_page_id)
    {
        const size_t aligned = (tokens.size() / pool_.chunk_tokens()) * pool_.chunk_tokens();
        if (aligned == 0) {
            return Pool::kInvalidNode;
        }
        if (max_ram_bytes_ > 0 && ram_bytes > max_ram_bytes_) {
            return Pool::kInvalidNode;
        }
        const std::string disk_hash = DiskKvCache::hash_tokens_hex(tokens.data(), aligned, 32);
        const NodeId id = pool_.insert(
            tokens.first(aligned),
            std::optional<PayloadT>(std::move(payload)),
            ram_bytes,
            vram_bytes,
            kv_page_id,
            disk_hash);
        if (id != Pool::kInvalidNode && max_ram_bytes_ > 0) {
            pool_.evict_to_budget(max_ram_bytes_, (std::numeric_limits<size_t>::max)());
            if (!pool_.is_alive(id)) {
                return Pool::kInvalidNode;
            }
        }
        return id;
    }

    static std::vector<uint8_t> pack_envelope(
        const std::vector<int32_t>& tokens,
        const std::vector<uint8_t>& payload)
    {
        const size_t tok_bytes = tokens.size() * sizeof(int32_t);
        std::vector<uint8_t> out(8u + tok_bytes + payload.size());
        std::memcpy(out.data(), kEnvelopeMagic, 4);
        const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
        detail::put_u32_le(out.data() + 4, n_tok);
        if (tok_bytes > 0) {
            std::memcpy(out.data() + 8, tokens.data(), tok_bytes);
        }
        if (!payload.empty()) {
            std::memcpy(out.data() + 8 + tok_bytes, payload.data(), payload.size());
        }
        return out;
    }

    static bool unpack_envelope(
        const std::vector<uint8_t>& env,
        std::vector<int32_t>& out_tokens,
        std::vector<uint8_t>& out_payload)
    {
        if (env.size() < 8u) return false;
        if (std::memcmp(env.data(), kEnvelopeMagic, 4) != 0) return false;
        const uint32_t n_tok = detail::get_u32_le(env.data() + 4);
        const size_t tok_bytes = static_cast<size_t>(n_tok) * sizeof(int32_t);
        if (tok_bytes > env.size() - 8u) return false;
        out_tokens.resize(n_tok);
        if (tok_bytes > 0) {
            std::memcpy(out_tokens.data(), env.data() + 8, tok_bytes);
        }
        const size_t pay_off = 8u + tok_bytes;
        out_payload.assign(env.begin() + static_cast<std::ptrdiff_t>(pay_off), env.end());
        return true;
    }

    mutable std::mutex           mu_;
    Pool                         pool_;
    size_t                       max_ram_bytes_ = 256ULL << 20;
    std::unique_ptr<DiskKvCache> disk_;
    std::string                  model_fingerprint_;
    std::string                  kv_mode_tag_;
};

// Shared service utilities usable both by `RunnerBase` subclasses and standalone custom runners.
struct RunnerServiceKit {
    static void apply_default_sampling(const ServerConfig& cfg, GenerateRequest& req) noexcept {
        if (!req.has_temperature)        req.temperature        = cfg.default_temperature;
        if (!req.has_top_p)              req.top_p              = cfg.default_top_p;
        if (!req.has_top_k)              req.top_k              = cfg.default_top_k;
        if (!req.has_presence_penalty)   req.presence_penalty   = cfg.default_presence_penalty;
        if (!req.has_frequency_penalty)  req.frequency_penalty  = cfg.default_frequency_penalty;
        if (!req.has_repetition_penalty) req.repetition_penalty = cfg.default_repetition_penalty;
    }

    static std::string format_request_prompt(
        const GenerateRequest& req,
        const IChatTemplate& chat_tmpl)
    {
        if (req.use_raw_prompt) {
            return req.raw_prompt;
        }
        return chat_tmpl.format_prompt(req.messages, req.enable_thinking, req.tools_json);
    }

    static void record_token_logprob_from_logits(
        const GenerateRequest& req,
        const ITokenizer& tok,
        const float* logits,
        int vocab_size,
        int32_t chosen_id,
        GenerateStats& stats)
    {
        if (!req.logprobs) return;
        const int top_k = (std::max)(0, (std::min)(req.top_logprobs, kMaxTopLogprobs));
        TokenLogprobStep step = compute_token_logprob_step_from_logits(
            logits, vocab_size, chosen_id, top_k,
            [&](int32_t tid) { return tok.decode_token(tid); });
        if (req.on_token_logprob) {
            req.on_token_logprob(step);
        }
        stats.token_logprobs.push_back(std::move(step));
    }

    // Extracts `req.images` when `GenerateRequest::images` is present (post-D4 merge),
    // returning an empty span safely when compiled against pre-D4 `http_server.hpp`.
    template <typename ReqT>
    static std::span<const ImageInput> request_images_view(const ReqT& req) noexcept {
        if constexpr (requires { req.images; }) {
            return std::span<const ImageInput>(req.images.data(), req.images.size());
        } else {
            (void)req;
            return {};
        }
    }
};

struct RunnerInitParams {
    ServerConfig                         cfg;
    std::shared_ptr<ITokenizer>          tokenizer;
    std::function<void()>                finish_tok_load;
    std::shared_ptr<const IChatTemplate> chat_template;
    ParsedModelMeta                      parsed_meta;
    std::string                          arch_key;
    std::vector<RequestedKvMode>         supported_kv_modes;
    RequestedKvMode                      default_kv_mode         = RequestedKvMode::Bf16;
    bool                                 supports_vision_section = false;
    bool                                 is_gpu_engine           = false;
    std::string                          gpu_label               = "CPU";
    std::string                          drafter_label           = "OFF";
    size_t                               prefix_chunk_tokens     = 1;
    size_t                               default_prefix_ram_mb   = 256;
    uint64_t                             model_file_size_bytes   = 0;
};

struct RunnerGenerateContext {
    GenerateRequest             request;
    std::string                 prompt_text;
    std::vector<int32_t>        prompt_tokens;
    TokenCallback               callback;
    LiveTelemetryHooks          hooks;
    std::shared_ptr<IVisionEncoder> vision_encoder;
};

// Reusable base class for Runner #5+ implementing the shared `IModelRunner` lifecycle,
// KV-mode validation, `RadixPrefixPool` + `DiskKvCache` (`0 B` idle VRAM), telemetry/health JSON,
// and `IVisionEncoder` attachment so new runners only implement model weights + `on_generate(...)`.
class RunnerBase : public IModelRunner {
public:
    explicit RunnerBase(RunnerInitParams params)
        : cfg_(std::move(params.cfg)),
          parsed_meta_(std::move(params.parsed_meta)),
          tok_(std::move(params.tokenizer)),
          chat_tmpl_(std::move(params.chat_template)),
          arch_key_(RunnerRegistry::normalize_key(
              params.arch_key.empty() ? parsed_meta_.shape.name : params.arch_key)),
          supported_kv_modes_(std::move(params.supported_kv_modes)),
          supports_vision_section_(params.supports_vision_section),
          expected_text_hidden_size_(parsed_meta_.shape.hidden_size),
          prefix_kit_(
              params.prefix_chunk_tokens,
              detail::mb_to_bytes_clamped(
                  (cfg_.prefix_ram_mb > 0) ? cfg_.prefix_ram_mb : params.default_prefix_ram_mb))
    {
        if (params.finish_tok_load) {
            params.finish_tok_load();
        }
        if (!tok_) {
            throw std::invalid_argument("RunnerBase requires a non-null ITokenizer");
        }
        if (!chat_tmpl_) {
            const std::string& tmpl_name = parsed_meta_.shape.chat_template.empty()
                ? std::string("plain")
                : parsed_meta_.shape.chat_template;
            chat_tmpl_ = create_chat_template(tmpl_name);
        }
        if (arch_key_.empty()) {
            arch_key_ = detail::kv_arch_family_name(parsed_meta_.shape.arch_family);
        }
        if (supported_kv_modes_.empty()) {
            supported_kv_modes_ = RunnerRegistry::instance().supported_kv_modes_for_arch_key(arch_key_);
        }
        if (supported_kv_modes_.empty()) {
            supported_kv_modes_.push_back(params.default_kv_mode);
        }

        // Fail-closed KV mode validation.
        const RequestedKvMode req_kv = effective_requested_kv_mode(cfg_);
        if (req_kv == RequestedKvMode::Auto) {
            bool def_supported = false;
            for (RequestedKvMode m : supported_kv_modes_) {
                if (m == params.default_kv_mode) {
                    def_supported = true;
                    break;
                }
            }
            active_kv_mode_ = def_supported ? params.default_kv_mode : supported_kv_modes_.front();
        } else {
            bool found = false;
            for (RequestedKvMode m : supported_kv_modes_) {
                if (m == req_kv) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::string list;
                for (size_t i = 0; i < supported_kv_modes_.size(); ++i) {
                    if (i > 0) list += ", ";
                    list += kv_mode_name(supported_kv_modes_[i]);
                }
                throw std::invalid_argument(
                    std::string("Unsupported KV mode '") + kv_mode_name(req_kv) +
                    "' for runner '" + arch_key_ + "'. Supported modes: " + list + ".");
            }
            active_kv_mode_ = req_kv;
        }

        // Populate RunnerInfo.
        if (!cfg_.model_id_override.empty()) {
            info_.model_id = cfg_.model_id_override;
        } else if (!parsed_meta_.shape.name.empty()) {
            info_.model_id = parsed_meta_.shape.name;
        } else {
            info_.model_id = arch_key_;
        }
        info_.arch_family = arch_key_;
        if (cfg_.max_ctx_override > 0) {
            info_.max_context = cfg_.max_ctx_override;
        } else if (parsed_meta_.default_max_ctx > 0) {
            info_.max_context = parsed_meta_.default_max_ctx;
        } else {
            info_.max_context = (parsed_meta_.shape.max_context_tokens > 0)
                ? parsed_meta_.shape.max_context_tokens
                : 16384;
        }
        const int tok_vocab = static_cast<int>(tok_->vocab_size());
        info_.vocab_size    = (tok_vocab > 0) ? tok_vocab : parsed_meta_.shape.vocab_size;
        info_.is_gpu_engine = params.is_gpu_engine;
        info_.gpu_label     = params.gpu_label.empty() ? "CPU" : params.gpu_label;
        info_.kv_label      = kv_mode_name(active_kv_mode_);
        info_.drafter_label = params.drafter_label.empty() ? "OFF" : params.drafter_label;
        info_.supported_kv_modes.reserve(supported_kv_modes_.size());
        for (RequestedKvMode m : supported_kv_modes_) {
            info_.supported_kv_modes.emplace_back(kv_mode_name(m));
        }
        info_.supports_vision = false;
        info_.vision_arch.clear();

        // Configure optional NVMe DiskKvCache.
        if (!cfg_.kv_cache_dir.empty()) {
            const std::string fp = DiskKvCache::make_model_fingerprint(
                info_.model_id, info_.arch_family, params.model_file_size_bytes);
            prefix_kit_.configure_disk(
                cfg_.kv_cache_dir, cfg_.kv_cache_max_gb, fp, kv_mode_name(active_kv_mode_));
        }
    }

    ~RunnerBase() override = default;

    RunnerInfo info() const override {
        std::lock_guard<std::mutex> lk(vision_mu_);
        return info_;
    }

    int32_t expected_text_hidden_size() const noexcept { return expected_text_hidden_size_; }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        RunnerGenerateContext ctx;
        ctx.request = raw_req;
        RunnerServiceKit::apply_default_sampling(cfg_, ctx.request);
        ctx.prompt_text   = RunnerServiceKit::format_request_prompt(ctx.request, *chat_tmpl_);
        ctx.prompt_tokens = tok_->encode(ctx.prompt_text);
        ctx.callback      = std::move(cb);
        ctx.hooks         = hooks_;
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            ctx.vision_encoder = vision_encoder_;
        }

        // Enforce `0 B` idle VRAM guarantee on scope exit even if `on_generate` throws.
        struct IdleVramGuard {
            RunnerBase* self;
            ~IdleVramGuard() {
                try {
                    self->prefix_kit_.release_idle_vram(
                        [this](const RadixPrefixPool<std::vector<uint8_t>>::Node& node) {
                            self->on_release_vram_node(node);
                        });
                    self->on_idle_vram_release();
                } catch (...) {
                }
            }
        } idle_guard{this};

        return on_generate(ctx);
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        try {
            const std::string prompt = RunnerServiceKit::format_request_prompt(req, *chat_tmpl_);
            out_tokens = tok_->encode(prompt);
            return true;
        } catch (const std::exception& e) {
            err_out = e.what();
            return false;
        }
    }

    bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const override
    {
        out_piece = tok_->decode_stream_piece(token_id, utf8_carry);
        return true;
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        for (int32_t eos : parsed_meta_.shape.eos_token_ids) {
            if (eos == token_id) return true;
        }
        const auto tok_eos = tok_->eos_token_ids();
        for (int32_t eos : tok_eos) {
            if (eos == token_id) return true;
        }
        return false;
    }

    bool attach_vision_encoder(std::shared_ptr<IVisionEncoder> enc, std::string& err_out) override {
        err_out.clear();
        if (!supports_vision_section_) {
            err_out = "Runner '" + arch_key_ + "' does not support pluggable vision sections";
            return false;
        }
        if (!enc) {
            err_out = "Cannot attach null IVisionEncoder";
            return false;
        }
        if (enc->arch() == VisionArch::UNKNOWN) {
            err_out = "Cannot attach IVisionEncoder with VisionArch::UNKNOWN";
            return false;
        }
        const int32_t enc_hidden = enc->text_hidden_size();
        if (enc_hidden <= 0) {
            err_out = "IVisionEncoder reported invalid text_hidden_size=" + std::to_string(enc_hidden);
            return false;
        }
        if (expected_text_hidden_size_ <= 0) {
            err_out = "Runner '" + arch_key_ +
                      "' cannot attach vision encoder without positive expected_text_hidden_size (got " +
                      std::to_string(expected_text_hidden_size_) + ")";
            return false;
        }
        if (enc_hidden != expected_text_hidden_size_) {
            err_out = "Vision encoder text_hidden_size mismatch: encoder=" +
                      std::to_string(enc_hidden) + ", model=" +
                      std::to_string(expected_text_hidden_size_);
            return false;
        }
        if (!on_vision_encoder_attached(enc, err_out)) {
            if (err_out.empty()) {
                err_out = "Runner rejected vision encoder during attachment";
            }
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            vision_encoder_       = std::move(enc);
            info_.supports_vision = true;
            const char* aname     = vision_encoder_->arch_name();
            info_.vision_arch     = (aname && aname[0] != '\0')
                ? std::string(aname)
                : std::string(vision_arch_name(vision_encoder_->arch()));
        }
        prefix_kit_.clear();
        on_vision_encoder_changed();
        return true;
    }

    void detach_vision_encoder() {
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            vision_encoder_.reset();
            info_.supports_vision = false;
            info_.vision_arch.clear();
        }
        prefix_kit_.clear();
        on_vision_encoder_changed();
    }

    bool has_vision_encoder() const {
        std::lock_guard<std::mutex> lk(vision_mu_);
        return vision_encoder_ != nullptr;
    }
    std::shared_ptr<IVisionEncoder> vision_encoder() const {
        std::lock_guard<std::mutex> lk(vision_mu_);
        return vision_encoder_;
    }

    // Helper for subclasses using an explicitly snapshotted `IVisionEncoder` (e.g. `ctx.vision_encoder`).
    bool encode_images(
        const std::shared_ptr<IVisionEncoder>& enc,
        const std::vector<ImageInput>& images,
        void* cuda_stream,
        VisionEncodeOutput& out,
        std::string& err_out) const
    {
        err_out.clear();
        if (images.empty()) {
            out = VisionEncodeOutput{};
            return true;
        }
        if (!enc) {
            err_out = "Images provided but no IVisionEncoder is attached to runner '" + arch_key_ + "'";
            return false;
        }
        const int32_t cap = enc->max_images_per_request();
        if (cap > 0 && static_cast<int32_t>(images.size()) > cap) {
            err_out = "Image count " + std::to_string(images.size()) +
                      " exceeds max_images_per_request=" + std::to_string(cap);
            return false;
        }
        return enc->encode_images(images, cuda_stream, out, err_out);
    }

    // Helper for subclasses or direct tests to encode images through the currently attached vision encoder.
    bool encode_images(
        const std::vector<ImageInput>& images,
        void* cuda_stream,
        VisionEncodeOutput& out,
        std::string& err_out) const
    {
        std::shared_ptr<IVisionEncoder> enc;
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            enc = vision_encoder_;
        }
        return encode_images(enc, images, cuda_stream, out, err_out);
    }

    std::string health_extra_json() const override {
        const RadixPrefixPoolStats ps = prefix_kit_.stats();
        bool supports_vis = false;
        std::string vis_arch;
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            supports_vis = info_.supports_vision;
            vis_arch     = info_.vision_arch;
        }
        std::ostringstream oss;
        oss << "\"runner_sdk\":\"e10_v1\""
            << ",\"arch_family\":\"" << json_escape(info_.arch_family) << "\""
            << ",\"kv_mode\":\"" << json_escape(info_.kv_label) << "\""
            << ",\"supports_vision\":" << (supports_vis ? "true" : "false")
            << ",\"vision_arch\":\"" << json_escape(vis_arch) << "\""
            << ",\"prefix_radix_nodes\":" << ps.node_count
            << ",\"prefix_ram_bytes\":" << ps.total_ram_bytes
            << ",\"prefix_vram_bytes\":" << ps.total_vram_bytes
            << ",\"disk_kv_enabled\":" << (prefix_kit_.disk_enabled() ? "true" : "false");
        const std::string extra = on_health_extra_json();
        if (!extra.empty()) {
            oss << "," << extra;
        }
        return oss.str();
    }

    std::string telemetry_extra_json() const override {
        const RadixPrefixPoolStats ps = prefix_kit_.stats();
        bool supports_vis = false;
        std::string vis_arch;
        {
            std::lock_guard<std::mutex> lk(vision_mu_);
            supports_vis = info_.supports_vision;
            vis_arch     = info_.vision_arch;
        }
        std::ostringstream oss;
        oss << "\"gpu_name\":\"" << json_escape(info_.gpu_label) << "\""
            << ",\"kv_mode\":\"" << json_escape(info_.kv_label) << "\""
            << ",\"drafter_mode\":\"" << json_escape(info_.drafter_label) << "\""
            << ",\"max_ctx\":" << info_.max_context
            << ",\"vram_used_mib\":0.0,\"vram_total_mib\":0.0"
            << ",\"supports_vision\":" << (supports_vis ? "true" : "false")
            << ",\"vision_arch\":\"" << json_escape(vis_arch) << "\""
            << ",\"prefix_hits\":" << ps.hits
            << ",\"prefix_misses\":" << ps.misses
            << ",\"prefix_nodes\":" << ps.node_count
            << ",\"prefix_ram_bytes\":" << ps.total_ram_bytes
            << ",\"prefix_vram_bytes\":" << ps.total_vram_bytes;
        const std::string extra = on_telemetry_extra_json();
        if (!extra.empty()) {
            oss << "," << extra;
        }
        return oss.str();
    }

    void clear_caches_and_reset_sampling() override {
        prefix_kit_.clear();
        on_clear_caches();
    }

    RunnerDiagnostics diagnostics() override {
        return on_diagnostics();
    }

    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        return on_verify_graph_determinism(steps, replays, err_out);
    }

    void start_background_warmup() override { on_start_background_warmup(); }
    void stop_background_warmup() override { on_stop_background_warmup(); }

    size_t flush_prefix_cache_to_disk() override { return prefix_kit_.flush_to_disk(); }
    size_t warm_prefix_cache_from_disk() override { return prefix_kit_.warm_from_disk(); }

    RequestedKvMode active_kv_mode() const noexcept { return active_kv_mode_; }
    const RunnerPrefixKit<std::vector<uint8_t>>& prefix_kit() const noexcept { return prefix_kit_; }
    RunnerPrefixKit<std::vector<uint8_t>>& prefix_kit() noexcept { return prefix_kit_; }

protected:
    // --- Mandatory Override Point for Runner #5+ ---
    virtual GenerateStats on_generate(const RunnerGenerateContext& ctx) = 0;

    // --- Optional Lifecycle Override Points ---
    virtual void on_clear_caches() {}
    virtual RunnerDiagnostics on_diagnostics() { return RunnerDiagnostics{}; }
    virtual bool on_verify_graph_determinism(int /*steps*/, int /*replays*/, std::string& /*err_out*/) {
        return true;
    }
    virtual bool on_vision_encoder_attached(
        const std::shared_ptr<IVisionEncoder>& /*enc*/,
        std::string& /*err_out*/)
    {
        return true;
    }
    virtual void on_vision_encoder_changed() {}
    virtual void on_release_vram_node(const RadixPrefixPool<std::vector<uint8_t>>::Node& /*node*/) {}
    virtual void on_idle_vram_release() {}
    virtual std::string on_health_extra_json() const { return ""; }
    virtual std::string on_telemetry_extra_json() const { return ""; }
    virtual void on_start_background_warmup() {}
    virtual void on_stop_background_warmup() {}

    ServerConfig                          cfg_;
    ParsedModelMeta                       parsed_meta_;
    std::shared_ptr<ITokenizer>           tok_;
    std::shared_ptr<const IChatTemplate>  chat_tmpl_;
    std::string                           arch_key_;
    std::vector<RequestedKvMode>          supported_kv_modes_;
    RequestedKvMode                       active_kv_mode_ = RequestedKvMode::Bf16;
    bool                                  supports_vision_section_ = false;
    int32_t                               expected_text_hidden_size_ = 0;
    RunnerInfo                            info_;
    LiveTelemetryHooks                    hooks_;
    mutable std::mutex                    vision_mu_;
    std::shared_ptr<IVisionEncoder>       vision_encoder_;
    RunnerPrefixKit<std::vector<uint8_t>> prefix_kit_;
};

} // namespace optc
