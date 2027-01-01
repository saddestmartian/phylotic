#pragma once
// Option C Milestone M5 — Zero-Dependency C++20 OpenAI + Anthropic HTTP/SSE Inference Server (`http_server.hpp`)
// Pure Winsock2 (Windows) / POSIX sockets — ZERO external dependencies, llama-swap / OpenCode / Claude Code ready!
// Supports:
//   - GET  /health
//   - GET  /v1/models
//   - POST /v1/chat/completions  (OpenAI JSON + SSE streaming + Qwen4 chat template + <think> reasoning split)
//   - POST /v1/messages          (Anthropic Messages API JSON + SSE streaming for Claude Code!)

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <intrin.h>
#endif
#pragma comment(lib, "ws2_32.lib")
using optc_sock_t = SOCKET;
static inline void optc_close_sock(optc_sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#include <fstream>
using optc_sock_t = int;
static constexpr optc_sock_t INVALID_SOCKET = -1;
static inline void optc_close_sock(optc_sock_t s) { close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include "chat_template.hpp"
#include "dashboard_html.hpp"
#include "json_mini.hpp"
#include "json_schema_fsm.hpp"

namespace optc {

inline constexpr int kMaxTopLogprobs = 20;

struct TopLogprobEntry {
    int32_t     token_id = -1;
    std::string token;
    float       logprob  = 0.0f;
};

struct TokenLogprobStep {
    int32_t                      token_id = -1;
    std::string                  token;
    float                        logprob  = 0.0f;
    std::vector<TopLogprobEntry> top_logprobs;
};

using LogprobCallback = std::function<void(const TokenLogprobStep&)>;
using TokenizeFn      = std::function<std::vector<int32_t>(const std::string&)>;
using EmbedExtractFn  = std::function<bool(const std::vector<int32_t>&, std::string& out_bin, std::string& err_out)>;
using TapExtractFn    = std::function<bool(const std::vector<int32_t>&, const std::vector<int32_t>&,
                                           const std::vector<int>&, const std::string&,
                                           std::string& out_bin, std::string& err_out)>;

struct GenerateRequest {
    std::vector<ChatMessage> messages;
    std::vector<std::string> tools_json;
    int max_tokens = 8192;
    float temperature = 0.70f;
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 0;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    bool has_temperature = false;
    bool has_top_p = false;
    bool has_top_k = false;
    bool has_presence_penalty = false;
    bool has_frequency_penalty = false;
    bool has_repetition_penalty = false;
    bool enable_thinking = true;
    bool preserve_thinking = true; // UD3.5 default: preserve multi-turn assistant thinking
    std::string reasoning_effort;  // Optional per-request reasoning_effort ("off"|"none"|"low"|"medium"|"high"|"xhigh")
    bool has_thinkingless_scale = false;
    float thinkingless_scale = 0.0f; // Optional per-request Rank-1 steering scale override
    bool stream = false;
    std::vector<std::string> stop;
    std::string model = "Qwen4-35B-A3B-MDD";
    float min_p = 0.0f;
    bool has_min_p = false;
    bool has_seed = false;
    // Raw prompt bypass for POST /v1/completions (bypasses chat template cleanly when true)
    bool use_raw_prompt = false;
    std::string raw_prompt;
    bool echo = false;
    // OpenAI logprobs & top_logprobs (Track D5; zero overhead when logprobs == false)
    bool logprobs = false;
    int top_logprobs = 0; // clamped to 0..20
    LogprobCallback on_token_logprob;
    // OpenAI response_format / json_schema structured outputs (Track D5; zero overhead when kind == Text)
    ResponseFormatSpec response_format;
    // Multimodal image inputs parsed in exact request order (Track D4; empty for text-only requests)
    std::vector<ImageInput> images;
};

struct GenerateStats {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cache_n = 0;
    int spec_rounds = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    int spec_emitted = 0;
    int dmtp_rounds = 0;
    int sam_rounds = 0;
    int t1_tail_rounds = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop";
    std::vector<TokenLogprobStep> token_logprobs; // Populated ONLY when req.logprobs == true
};

using TokenCallback = std::function<bool(const std::string& text_piece)>;
using GenerateFn = std::function<GenerateStats(const GenerateRequest&, TokenCallback)>;

inline constexpr const char* kPhyloticRepoUrl = "https://github.com/saddestmartian/phylotic";

struct HostHardwareInfo {
    std::string gpu_name;
    double vram_gib = 0.0;
    std::string cpu_name;
    double ram_gib = 0.0;
    std::string cuda_version;
    std::string driver_version;
};

struct ActiveModelLimits {
    int         max_slots                    = 1;
    int         effective_max_slots          = 1;
    int         context_pool_tokens          = 0;
    int         max_queue                    = 128;
    int         queue_timeout_s              = 300;
    std::string kv_floor                     = "off";
    bool        supports_continuous_batching = false;
};

struct ActiveModelCapabilities {
    bool supports_sam      = true;
    bool supports_drafter  = true;
    bool supports_k4v4     = true;
    bool supports_thinking = true;
    int  max_ctx           = 0;
    // Appended AFTER max_ctx with default initializer so aggregate init
    // `ActiveModelCapabilities{true, true, true, true, 524288}` remains 100% valid!
    ActiveModelLimits limits{};
    bool        supports_vision = false;
    std::string vision_arch;
};

enum class IngressRejectKind : uint8_t {
    kNone             = 0,
    kContextKvRoom400 = 1, // HTTP 400: prompt (+ kv_floor) exceeds empty shared context/KV pool
    kQueueFull429     = 2, // HTTP 429: waiting queue >= --max-queue (Retry-After)
    kQueueTimeout503  = 3, // HTTP 503: waited > --queue-timeout seconds in queue
    kDraining503      = 4, // HTTP 503: hot-swap or shutdown draining
    kCancelled499     = 5, // Client socket disconnected while queued/prefilling/streaming
    kInternalError500 = 6, // Unexpected runtime error
};

// Per-request progress & cancellation state — eliminates global `live_prompt_n_`/`live_cache_n_`
// race in Anthropic SSE `ensure_message_start()` under concurrent requests!
struct RequestProgress {
    std::atomic<int>  prompt_n{0};
    std::atomic<int>  cache_n{0};
    std::atomic<bool> prefill_noted{false};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> stop_matched{false};
};

struct IngressSubmitOutcome {
    IngressRejectKind reject       = IngressRejectKind::kNone;
    int               http_status  = 200;
    std::string       error_code;     // "context_kv_room" | "queue_full" | "queue_timeout" | "draining" | "cancelled" | "internal_error"
    std::string       error_message;
    int               retry_after_s = 0;
    GenerateStats     stats;
};

struct BatchSlotTelemetry {
    int         id       = 0;
    std::string phase;     // "solo" | "queued" | "prefill" | "decode"
    int         prompt_n = 0;
    int         cache_n  = 0;
    int         gen_n    = 0;
    double      ttft_ms  = 0.0;
    double      itl_ms   = 0.0;
};

struct BatchTelemetrySnapshot {
    std::string batch_mode          = "solo"; // "idle" | "solo" | "batch" | "draining"
    int         active_slots        = 0;
    int         queued_requests     = 0;
    int         max_slots           = 1;
    int         max_queue           = 128;
    int         kv_pages_used       = 0;
    int         kv_pages_total      = 0;
    int         kv_pages_committed  = 0;
    double      agg_decode_tps      = 0.0;
    double      agg_prefill_tps     = 0.0;
    int         spec_policy_b       = 1;
    uint64_t    batch_spec_rounds   = 0;
    uint64_t    batch_spec_drafted  = 0;
    uint64_t    batch_spec_accepted = 0;
    std::vector<BatchSlotTelemetry> slots;

    // Aggregate accepted draft tokens per speculated round (`spec_accepted / spec_rounds`,
    // summed across all speculated slots participating in each round).
    double batch_spec_mean_accept() const noexcept {
        return (batch_spec_rounds > 0)
            ? (static_cast<double>(batch_spec_accepted) / static_cast<double>(batch_spec_rounds))
            : 0.0;
    }

    // Fraction of drafted tokens accepted across all speculated slots (`spec_accepted / spec_drafted`).
    double batch_spec_accept_rate() const noexcept {
        return (batch_spec_drafted > 0)
            ? (static_cast<double>(batch_spec_accepted) / static_cast<double>(batch_spec_drafted))
            : 0.0;
    }

    // Shared JSON field emitter used by both `to_json()` and live `/v1/telemetry` so the two stay in parity.
    template <typename EmitFn>
    void emit_json_fields(EmitFn&& emit, bool include_max_queue = true) const {
        char buf[64];
        auto fmt2 = [&](double v) -> std::string {
            std::snprintf(buf, sizeof(buf), "%.2f", v);
            return std::string(buf);
        };
        auto fmt3 = [&](double v) -> std::string {
            std::snprintf(buf, sizeof(buf), "%.3f", v);
            return std::string(buf);
        };
        emit("batch_mode", "\"" + json_escape(batch_mode) + "\"");
        emit("active_slots", std::to_string(active_slots));
        emit("queued_requests", std::to_string(queued_requests));
        emit("max_slots", std::to_string(max_slots));
        if (include_max_queue) {
            emit("max_queue", std::to_string(max_queue));
        }
        emit("kv_pages_used", std::to_string(kv_pages_used));
        emit("kv_pages_total", std::to_string(kv_pages_total));
        emit("kv_pages_committed", std::to_string(kv_pages_committed));
        emit("agg_decode_tps", fmt2(agg_decode_tps));
        emit("agg_prefill_tps", fmt2(agg_prefill_tps));
        emit("spec_policy_b", std::to_string(spec_policy_b));
        emit("batch_spec_rounds", std::to_string(batch_spec_rounds));
        emit("batch_spec_drafted", std::to_string(batch_spec_drafted));
        emit("batch_spec_accepted", std::to_string(batch_spec_accepted));
        emit("batch_spec_mean_accept", fmt3(batch_spec_mean_accept()));
        emit("batch_spec_accept_rate", fmt3(batch_spec_accept_rate()));

        std::ostringstream sl_oss;
        sl_oss << "[";
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& sl = slots[i];
            if (i > 0) sl_oss << ",";
            sl_oss << "{\"id\":" << sl.id
                   << ",\"phase\":\"" << json_escape(sl.phase) << "\""
                   << ",\"prompt_n\":" << sl.prompt_n
                   << ",\"cache_n\":" << sl.cache_n
                   << ",\"gen_n\":" << sl.gen_n
                   << ",\"ttft_ms\":" << fmt2(sl.ttft_ms)
                   << ",\"itl_ms\":" << fmt2(sl.itl_ms)
                   << "}";
        }
        sl_oss << "]";
        emit("slots", sl_oss.str());
    }

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{";
        bool first = true;
        emit_json_fields([&](const char* key, const std::string& raw_val) {
            if (!first) oss << ",";
            first = false;
            oss << "\"" << key << "\":" << raw_val;
        }, /*include_max_queue=*/true);
        oss << "}";
        return oss.str();
    }
};

// Called periodically while a request is waiting in the admission queue (`queue_pos >= 1`).
// Returning false signals client disconnect and immediately cancels the queued request.
using QueueHeartbeatCallback = std::function<bool(int queue_pos)>;

inline const char* classify_bad_request_code(const char* msg) noexcept {
    if (!msg) return "invalid_request_error";
    auto contains_ci = [](const char* haystack, const char* needle) noexcept -> bool {
        const size_t nlen = std::strlen(needle);
        if (nlen == 0) return true;
        for (const char* p = haystack; *p != '\0'; ++p) {
            size_t i = 0;
            while (i < nlen && p[i] != '\0') {
                char c = p[i];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != needle[i]) break;
                ++i;
            }
            if (i == nlen) return true;
        }
        return false;
    };
    if (contains_ci(msg, "context") ||
        contains_ci(msg, "length") ||
        contains_ci(msg, "kv") ||
        contains_ci(msg, "room")) {
        return "context_kv_room";
    }
    return "invalid_request_error";
}

class IBatchIngress {
public:
    virtual ~IBatchIngress() = default;

    virtual IngressSubmitOutcome execute_request(
        const GenerateRequest& req,
        RequestProgress& progress,
        TokenCallback on_piece,
        QueueHeartbeatCallback on_queued_heartbeat) = 0;

    virtual BatchTelemetrySnapshot telemetry_snapshot() const = 0;
    virtual void begin_drain_and_wait() = 0;
    virtual void end_drain() = 0;
};

struct ActiveModelMeta {
    std::string model_id;
    std::string model_family = "qwen4";
    std::string arch = "qwen4_exp";
    std::string quant_recipe;
    std::string hf_repo_url;
    std::string repo_url = kPhyloticRepoUrl;
    std::string kv_mode;
    std::string drafter_mode;
    ActiveModelCapabilities capabilities;
};

// Pure-CPU host hardware probe:
// - Windows x86_64: uses compiler intrinsic __cpuid(0x80000002..0x80000004) (ZERO extra DLLs; NEVER ADVAPI32!)
//   and GlobalMemoryStatusEx (KERNEL32.dll ONLY!).
// - Linux: reads /proc/cpuinfo + sysinfo().
inline std::string probe_host_cpu_name() {
    std::string raw;
#if defined(_WIN32) && (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, static_cast<int>(0x80000000u));
    const unsigned int max_ext = static_cast<unsigned int>(regs[0]);
    if (max_ext >= 0x80000004u) {
        char brand[49];
        std::memset(brand, 0, sizeof(brand));
        for (unsigned int leaf = 0; leaf < 3u; ++leaf) {
            __cpuid(regs, static_cast<int>(0x80000002u + leaf));
            std::memcpy(brand + leaf * 16u, regs, 16u);
        }
        brand[48] = '\0';
        raw = brand;
    }
#elif !defined(_WIN32)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                raw = line.substr(colon + 1);
                break;
            }
        }
    }
#endif
    // Trim leading/trailing whitespace and collapse consecutive spaces
    std::string out;
    out.reserve(raw.size());
    bool prev_space = true;
    for (unsigned char ch : raw) {
        if (ch < 32 || ch > 126) continue;
        if (ch == ' ' || ch == '\t') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(ch));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out.empty() ? "Unknown CPU" : out;
}

inline double probe_host_ram_gib() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<double>(ms.ullTotalPhys) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        const double total_bytes = static_cast<double>(si.totalram) * static_cast<double>(si.mem_unit);
        return total_bytes / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
#endif
}

inline HostHardwareInfo probe_host_hardware_cpu() {
    HostHardwareInfo hw;
    hw.cpu_name = probe_host_cpu_name();
    hw.ram_gib = probe_host_ram_gib();
    return hw;
}

inline std::string format_cuda_version_int(int v) {
    if (v <= 0) return "";
    const int major = v / 1000;
    const int minor = (v % 1000) / 10;
    return std::to_string(major) + "." + std::to_string(minor);
}

namespace detail {

// Computes longest proper suffix of `buf` that matches a prefix of `tag`.
// Guarded for empty/1-byte tags so `tlen - 1` can NEVER underflow to SIZE_MAX (P0-4).
inline size_t tail_prefix_len(const std::string& buf, const std::string& tag) noexcept {
    const size_t tlen = tag.size();
    if (tlen <= 1 || buf.empty()) return 0;
    const size_t max_k = (std::min)(buf.size(), tlen - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, tag.data(), k) == 0) return k;
    }
    return 0;
}

struct NonStreamSplitResult {
    std::string reasoning;
    std::string content;
    std::vector<ToolCallSpec> tool_calls;
};

// Unified non-streaming thinking/tool tag splitter shared by OpenAI & Anthropic handlers (P0-4).
inline NonStreamSplitResult split_non_stream_output(
    const IChatTemplate& tmpl,
    bool req_enable_thinking,
    const std::string& full,
    const std::string& finish_reason)
{
    SplitResponseResult custom;
    if (tmpl.split_response(req_enable_thinking, full, finish_reason, custom)) {
        NonStreamSplitResult out;
        out.reasoning = std::move(custom.reasoning);
        out.content = std::move(custom.content);
        out.tool_calls = std::move(custom.tool_calls);
        return out;
    }

    const ChatTemplateTags& tags = tmpl.tags();
    const bool use_think = req_enable_thinking && tags.supports_thinking && !tags.think_close.empty();
    const bool use_tools = !tags.tool_open.empty();

    NonStreamSplitResult out;
    out.content = full;

    if (use_think) {
        const size_t end_th = full.find(tags.think_close);
        if (end_th != std::string::npos) {
            out.reasoning = full.substr(0, end_th);
            if (!tags.think_open.empty() && out.reasoning.rfind(tags.think_open, 0) == 0) {
                out.reasoning.erase(0, tags.think_open.size());
            }
            out.content = full.substr(end_th + tags.think_close.size());
            const size_t first_non_nl = out.content.find_first_not_of("\r\n");
            if (first_non_nl != std::string::npos) out.content = out.content.substr(first_non_nl);
            else out.content.clear();
        } else if (finish_reason == "stop") {
            std::string cleaned = full;
            if (!tags.think_open.empty() && cleaned.rfind(tags.think_open, 0) == 0) {
                cleaned.erase(0, tags.think_open.size());
            }
            const size_t first_non_nl = cleaned.find_first_not_of("\r\n");
            if (first_non_nl != std::string::npos) cleaned = cleaned.substr(first_non_nl);
            else cleaned.clear();
            out.content = std::move(cleaned);
            out.reasoning.clear();
        } else {
            out.reasoning = full;
            out.content.clear();
        }
    }

    if (use_tools && out.content.find(tags.tool_open) != std::string::npos) {
        std::string clean_content;
        std::vector<ToolCallSpec> calls;
        if (tmpl.parse_tool_calls(out.content, clean_content, calls) && !calls.empty()) {
            out.content = std::move(clean_content);
            out.tool_calls = std::move(calls);
        }
    }
    return out;
}

// Unified stateful SSE streaming splitter shared by OpenAI & Anthropic handlers (P0-4).
class StreamTagSplitter {
public:
    StreamTagSplitter(const IChatTemplate& tmpl, bool req_enable_thinking)
        : tmpl_(tmpl),
          tags_(tmpl.tags()),
          custom_(tmpl.create_stream_splitter(req_enable_thinking)),
          use_think_(req_enable_thinking && tags_.supports_thinking && !tags_.think_close.empty()),
          use_tools_(!tags_.tool_open.empty()),
          in_think_(use_think_),
          saw_first_piece_(!use_think_ || tags_.think_open.empty()) {}

    template <typename OnThinking, typename OnThinkEnd, typename OnContent>
    bool push(const std::string& piece, OnThinking&& on_thinking, OnThinkEnd&& on_think_end, OnContent&& on_content) {
        if (custom_) {
            return custom_->push(piece, on_thinking, on_think_end, on_content);
        }
        if (in_tool_buf_) {
            tool_raw_ += piece;
            return true;
        }
        pending_ += piece;
        if (!saw_first_piece_) {
            const size_t open_len = tags_.think_open.size();
            if (pending_.size() >= open_len) {
                saw_first_piece_ = true;
                if (pending_.compare(0, open_len, tags_.think_open) == 0) {
                    pending_.erase(0, open_len);
                }
            } else if (tags_.think_open.compare(0, pending_.size(), pending_) == 0) {
                return true; // wait to strip optional leading think_open
            } else {
                saw_first_piece_ = true;
            }
        }
        while (!pending_.empty()) {
            if (in_think_) {
                const size_t close_pos = pending_.find(tags_.think_close);
                if (close_pos != std::string::npos) {
                    if (close_pos > 0 && !on_thinking(pending_.substr(0, close_pos))) return false;
                    if (!on_think_end()) return false;
                    pending_.erase(0, close_pos + tags_.think_close.size());
                    while (!pending_.empty() && (pending_[0] == '\r' || pending_[0] == '\n')) pending_.erase(0, 1);
                    in_think_ = false;
                    continue;
                }
                const size_t keep = tail_prefix_len(pending_, tags_.think_close);
                if (pending_.size() > keep) {
                    if (!on_thinking(pending_.substr(0, pending_.size() - keep))) return false;
                    pending_.erase(0, pending_.size() - keep);
                }
                break;
            } else if (use_tools_) {
                const size_t tc_pos = pending_.find(tags_.tool_open);
                if (tc_pos != std::string::npos) {
                    if (tc_pos > 0 && !on_content(pending_.substr(0, tc_pos))) return false;
                    tool_raw_ = pending_.substr(tc_pos);
                    pending_.clear();
                    in_tool_buf_ = true;
                    break;
                }
                const size_t keep = tail_prefix_len(pending_, tags_.tool_open);
                if (pending_.size() > keep) {
                    if (!on_content(pending_.substr(0, pending_.size() - keep))) return false;
                    pending_.erase(0, pending_.size() - keep);
                }
                break;
            } else {
                if (!on_content(pending_)) return false;
                pending_.clear();
                break;
            }
        }
        return true;
    }

    template <typename OnThinking, typename OnContent>
    bool finish(OnThinking&& on_thinking, OnContent&& on_content, std::vector<ToolCallSpec>& out_calls) {
        if (custom_) {
            return custom_->finish(on_thinking, on_content, out_calls);
        }
        out_calls.clear();
        if (!pending_.empty()) {
            if (in_think_) on_thinking(pending_);
            else on_content(pending_);
            pending_.clear();
        }
        if (in_tool_buf_ && !tool_raw_.empty()) {
            std::string extra_text;
            if (tmpl_.parse_tool_calls(tool_raw_, extra_text, out_calls) && !out_calls.empty()) {
                if (!extra_text.empty()) on_content(extra_text);
                return true;
            }
            on_content(tool_raw_);
        }
        return false;
    }

private:
    const IChatTemplate& tmpl_;
    const ChatTemplateTags& tags_;
    std::unique_ptr<IResponseStreamSplitter> custom_;
    bool use_think_ = false;
    bool use_tools_ = false;
    bool in_think_ = false;
    bool in_tool_buf_ = false;
    bool saw_first_piece_ = true;
    std::string pending_;
    std::string tool_raw_;
};

// Streaming stop-sequence filter with cross-piece boundary buffering.
// Zero-copy pass-through when `stops` is empty.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stops) {
        for (const auto& s : stops) {
            if (!s.empty()) {
                stops_.push_back(s);
            }
        }
    }

    bool active() const noexcept { return !stops_.empty(); }
    bool matched() const noexcept { return matched_; }

    template <typename EmitFn>
    bool push(const std::string& piece, EmitFn&& emit) {
        if (matched_) return false;
        if (stops_.empty()) {
            return emit(piece);
        }
        if (piece.empty()) return true;
        buf_ += piece;

        size_t best_pos = std::string::npos;
        for (const auto& st : stops_) {
            const size_t p = buf_.find(st);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                if (!emit(buf_.substr(0, best_pos))) {
                    buf_.clear();
                    return false;
                }
            }
            buf_.clear();
            matched_ = true;
            return false;
        }

        size_t keep = 0;
        for (const auto& st : stops_) {
            const size_t k = tail_prefix_len(buf_, st);
            if (k > keep) keep = k;
        }
        if (buf_.size() > keep) {
            const size_t emit_len = buf_.size() - keep;
            std::string safe = buf_.substr(0, emit_len);
            buf_.erase(0, emit_len);
            return emit(safe);
        }
        return true;
    }

    template <typename EmitFn>
    bool flush(EmitFn&& emit) {
        if (matched_ || buf_.empty()) return true;
        std::string rem = std::move(buf_);
        buf_.clear();
        return emit(rem);
    }

private:
    std::vector<std::string> stops_;
    std::string buf_;
    bool matched_ = false;
};

} // namespace detail

class OptcHttpServer {
public:
    OptcHttpServer(
        std::string model_id,
        GenerateFn gen_fn,
        std::string arch = "qwen4_35b_a3b",
        std::shared_ptr<const IChatTemplate> chat_template = nullptr)
        : model_id_(std::move(model_id)),
          escaped_model_id_(json_escape(model_id_)),
          gen_fn_(std::move(gen_fn)),
          arch_(std::move(arch)),
          escaped_arch_(json_escape(arch_)),
          chat_template_(chat_template ? std::move(chat_template) : create_chat_template("qwen4"))
    {
        hw_info_ = probe_host_hardware_cpu();
        active_meta_.model_id = model_id_;
        active_meta_.arch = arch_;
        active_meta_.repo_url = kPhyloticRepoUrl;
    }

    void set_chat_template(std::shared_ptr<const IChatTemplate> tmpl) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        chat_template_ = tmpl ? std::move(tmpl) : create_chat_template("qwen4");
    }

    std::shared_ptr<const IChatTemplate> chat_template() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return chat_template_;
    }

    void set_health_extra_json(std::string extra_fields) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        health_extra_json_ = std::move(extra_fields);
    }

    void set_telemetry_extra_cb(std::function<std::string()> cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        telemetry_extra_cb_ = std::move(cb);
    }

    void set_host_hardware(const HostHardwareInfo& hw) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        hw_info_ = hw;
    }

    void set_active_model_meta(const ActiveModelMeta& meta) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        active_meta_ = meta;
        if (active_meta_.model_id.empty()) active_meta_.model_id = model_id_;
        if (active_meta_.arch.empty()) active_meta_.arch = arch_;
        if (active_meta_.repo_url.empty()) active_meta_.repo_url = kPhyloticRepoUrl;
    }

    void set_live_vram_cb(std::function<std::pair<double, double>()> cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        live_vram_cb_ = std::move(cb);
    }

    void set_catalog_cb(std::function<std::string()> cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        catalog_cb_ = std::move(cb);
    }

    void set_switch_model_cb(std::function<std::pair<int, std::string>(const std::string&)> cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        switch_model_cb_ = std::move(cb);
    }

    void set_switch_status_cb(std::function<std::string()> cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        switch_status_cb_ = std::move(cb);
    }

    void set_tokenize_cb(TokenizeFn cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        tokenize_cb_ = std::move(cb);
    }

    void set_tap_extract_cbs(bool enabled, EmbedExtractFn embed_cb, TapExtractFn tap_cb) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        tap_extract_enabled_ = enabled;
        embed_extract_cb_ = std::move(embed_cb);
        tap_extract_cb_ = std::move(tap_cb);
    }

    ~OptcHttpServer() {
        stop();
    }

    void set_batch_ingress(IBatchIngress* ingress) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        batch_ingress_.store(ingress, std::memory_order_release);
    }

    // Non-blocking peer disconnect probe: WSAPoll (WS2_32.dll ONLY on Windows) / poll on POSIX.
    // On Windows, WSAPoll sets POLLHUP on peer half-close (SD_SEND / TCP FIN) even while the
    // client is still reading the HTTP response, so check strictly POLLERR | POLLNVAL on _WIN32
    // (and POLLHUP | POLLERR | POLLNVAL on POSIX). For streaming clients, send_all() detects peer
    // close immediately on write.
    static bool is_socket_disconnected(optc_sock_t s) noexcept {
        if (s == INVALID_SOCKET) return true;
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd = s;
        pfd.events = POLLRDNORM;
        pfd.revents = 0;
        const int pr = WSAPoll(&pfd, 1, 0);
        if (pr < 0) return true;
        return (pr > 0) && ((pfd.revents & (POLLERR | POLLNVAL)) != 0);
#else
        pollfd pfd{};
        pfd.fd = s;
        pfd.events = 0;
        pfd.revents = 0;
        const int pr = poll(&pfd, 1, 0);
        if (pr < 0) return (errno != EINTR);
        return (pr > 0) && ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0);
#endif
    }

    // RAII drain guard for exception-safe hot-swap / shutdown draining.
    struct GenDrainGuard {
        OptcHttpServer* server = nullptr;
        std::unique_lock<std::mutex> lock;
        bool drained = false;

        GenDrainGuard() = default;
        GenDrainGuard(OptcHttpServer* srv, std::unique_lock<std::mutex> lk, bool did_drain)
            : server(srv), lock(std::move(lk)), drained(did_drain) {}

        GenDrainGuard(const GenDrainGuard&) = delete;
        GenDrainGuard& operator=(const GenDrainGuard&) = delete;

        GenDrainGuard(GenDrainGuard&& o) noexcept
            : server(o.server), lock(std::move(o.lock)), drained(o.drained) {
            o.server = nullptr;
            o.drained = false;
        }

        GenDrainGuard& operator=(GenDrainGuard&& o) noexcept {
            if (this != &o) {
                unlock();
                server = o.server;
                lock = std::move(o.lock);
                drained = o.drained;
                o.server = nullptr;
                o.drained = false;
            }
            return *this;
        }

        void unlock() {
            if (drained && server) {
                drained = false;
                if (server->ingress_drained_.exchange(false, std::memory_order_acq_rel)) {
                    if (IBatchIngress* ing = server->batch_ingress_.load(std::memory_order_acquire)) {
                        ing->end_drain();
                    }
                }
                server->drain_owned_by_guard_.store(false, std::memory_order_release);
            }
            if (lock.owns_lock()) {
                lock.unlock();
            }
        }

        ~GenDrainGuard() {
            unlock();
        }
    };

    // Drain barrier: acquire gen_mu_ and drain any active batch ingress slots.
    // Note: callers with an IBatchIngress bound should prefer `acquire_drain_guard()` for
    // RAII drain-ownership safety (guarantees `end_drain()` on unwind and prevents premature release).
    std::unique_lock<std::mutex> acquire_gen_lock() {
        std::unique_lock<std::mutex> lk(gen_mu_);
        if (IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire)) {
            ing->begin_drain_and_wait();
            ingress_drained_.store(true, std::memory_order_release);
        }
        return lk;
    }

    GenDrainGuard acquire_drain_guard() {
        std::unique_lock<std::mutex> lk(gen_mu_);
        bool did_drain = false;
        if (IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire)) {
            drain_owned_by_guard_.store(true, std::memory_order_release);
            try {
                ing->begin_drain_and_wait();
            } catch (...) {
                drain_owned_by_guard_.store(false, std::memory_order_release);
                throw;
            }
            ingress_drained_.store(true, std::memory_order_release);
            did_drain = true;
        }
        return GenDrainGuard(this, std::move(lk), did_drain);
    }

    void set_response_format_supported(bool enabled) noexcept {
        response_format_supported_.store(enabled, std::memory_order_release);
    }

    bool response_format_supported() const noexcept {
        return response_format_supported_.load(std::memory_order_acquire);
    }

    void set_vision_capability(bool supports_vision, std::string vision_arch = "") {
        std::lock_guard<std::mutex> lk(meta_mu_);
        active_meta_.capabilities.supports_vision = supports_vision;
        active_meta_.capabilities.vision_arch = std::move(vision_arch);
    }

    template <typename RunnerInfoLike>
    void set_vision_capability_from_runner_info(const RunnerInfoLike& rinfo) {
        set_vision_capability(rinfo.supports_vision, rinfo.vision_arch);
    }

    bool supports_vision() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return active_meta_.capabilities.supports_vision;
    }

    std::string vision_arch() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return active_meta_.capabilities.vision_arch;
    }

    void set_switching(bool active, std::string state = "idle", int progress = 0) {
        switching_.store(active, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            switch_state_ = std::move(state);
            switch_progress_ = progress;
        }
        if (!active && !drain_owned_by_guard_.load(std::memory_order_acquire) &&
            ingress_drained_.exchange(false, std::memory_order_acq_rel)) {
            if (IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire)) {
                ing->end_drain();
            }
        }
    }

    // Safely detach runner-owned telemetry callback before destroying the active IModelRunner!
    void detach_runner_callbacks() {
        response_format_supported_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(meta_mu_);
        telemetry_extra_cb_ = nullptr;
        tokenize_cb_ = nullptr;
        tap_extract_enabled_ = false;
        embed_extract_cb_ = nullptr;
        tap_extract_cb_ = nullptr;
        health_extra_json_.clear();
        active_meta_.capabilities.supports_vision = false;
        active_meta_.capabilities.vision_arch.clear();
    }

    // Atomically swap active model identity, chat template, metadata, and callbacks.
    void update_active_model(
        std::string model_id,
        std::string arch,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        ActiveModelMeta meta,
        std::string health_extra,
        std::function<std::string()> telemetry_cb)
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        model_id_ = std::move(model_id);
        escaped_model_id_ = json_escape(model_id_);
        arch_ = std::move(arch);
        escaped_arch_ = json_escape(arch_);
        chat_template_ = chat_tmpl ? std::move(chat_tmpl) : create_chat_template("qwen4");
        active_meta_ = std::move(meta);
        if (active_meta_.model_id.empty()) active_meta_.model_id = model_id_;
        if (active_meta_.arch.empty()) active_meta_.arch = arch_;
        if (active_meta_.repo_url.empty()) active_meta_.repo_url = kPhyloticRepoUrl;
        health_extra_json_ = std::move(health_extra);
        telemetry_extra_cb_ = std::move(telemetry_cb);
    }

    // Reset rolling telemetry medians, sparklines, round/token counters, and history without touching GPU weights.
    void reset_telemetry() {
        std::lock_guard<std::mutex> lk(status_mu_);
        history_.clear();
        session_dec_tps_.clear();
        session_pp_tps_.clear();
        total_requests_ = 0;
        total_tokens_generated_ = 0;
        peak_decode_tps_ = 0.0;
        peak_prefill_tps_ = 0.0;
        best_warm_ttft_ms_ = 0.0;
        best_agentic_cache_pct_ = 0.0;
        last_timings_json_ = "{}";
        if (!active_gen_.load(std::memory_order_relaxed)) {
            live_exact_tokens_.store(false, std::memory_order_relaxed);
            live_tokens_.store(0, std::memory_order_relaxed);
            live_start_us_.store(0, std::memory_order_relaxed);
            live_prompt_n_.store(0, std::memory_order_relaxed);
            live_cache_n_.store(0, std::memory_order_relaxed);
        }
    }

    // Lock-free live telemetry hooks called by the inference engine during generation.
    void note_live_prefill(int prompt_n, int cache_n) {
        live_prompt_n_.store(prompt_n, std::memory_order_relaxed);
        live_cache_n_.store(cache_n, std::memory_order_relaxed);
        live_exact_tokens_.store(false, std::memory_order_relaxed);
        live_tokens_.store(0, std::memory_order_relaxed);
        live_start_us_.store(now_us(), std::memory_order_relaxed);
    }

    void add_live_tokens(int n_tokens) {
        if (n_tokens <= 0) return;
        if (!live_exact_tokens_.exchange(true, std::memory_order_relaxed)) {
            live_tokens_.store(0, std::memory_order_relaxed);
        }
        int64_t expected = 0;
        live_start_us_.compare_exchange_strong(expected, now_us(), std::memory_order_relaxed);
        live_tokens_.fetch_add(n_tokens, std::memory_order_relaxed);
    }

    bool bind_and_listen(const std::string& host, int port) {
#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
        listen_sock_ = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_sock_ == INVALID_SOCKET) return false;
        int opt = 1;
        setsockopt(listen_sock_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(listen_sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            optc_close_sock(listen_sock_);
            listen_sock_ = INVALID_SOCKET;
            return false;
        }
        if (listen(listen_sock_, SOMAXCONN) != 0) {
            optc_close_sock(listen_sock_);
            listen_sock_ = INVALID_SOCKET;
            return false;
        }
        // Query bound port (supports port=0 ephemeral bind!)
        socklen_t alen = sizeof(addr);
        if (getsockname(listen_sock_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            bound_port_ = ntohs(addr.sin_port);
        } else {
            bound_port_ = port;
        }
        running_.store(true, std::memory_order_release);
        return true;
    }

    int bound_port() const { return bound_port_; }

    static constexpr int kDefaultMaxConcurrentClients = 256;
    static constexpr int kControlPlaneClientReserve   = 32;
    static constexpr int kMaxConcurrentClients        = kDefaultMaxConcurrentClients;

    void set_max_concurrent_clients(int n) {
        max_concurrent_clients_.store((std::max)(1, n), std::memory_order_release);
    }

    int max_concurrent_clients() const noexcept {
        return max_concurrent_clients_.load(std::memory_order_acquire);
    }

    void serve_forever() {
        optc_sock_t ls = INVALID_SOCKET;
        {
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            ls = listen_sock_;
        }
        while (running_.load(std::memory_order_acquire)) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            optc_sock_t client = accept(ls, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (client == INVALID_SOCKET) {
                if (!running_.load(std::memory_order_acquire)) break;
                continue;
            }
            reap_finished_client_threads();
            // Disable Nagle's algorithm immediately to eliminate ~40-200ms Windows/POSIX
            // Nagle + Delayed-ACK spikes on small per-token SSE frames!
            int nodelay = 1;
            setsockopt(client, IPPROTO_TCP, TCP_NODELAY,
                       reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            // Bound send blocking so a stalled/non-reading peer can never hang a worker forever.
#ifdef _WIN32
            DWORD snd_ms = 10000;
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO,
                       reinterpret_cast<const char*>(&snd_ms), sizeof(snd_ms));
#else
            timeval stv{10, 0};
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO,
                       reinterpret_cast<const char*>(&stv), sizeof(stv));
#endif

            // Bounded client admission with +32 control-plane reserve so /health and /v1/telemetry
            // remain responsive even when inference connections reach max_concurrent_clients_.
            const int base_cap = max_concurrent_clients_.load(std::memory_order_acquire);
            const int hard_cap = base_cap + kControlPlaneClientReserve;
            int prev_clients = active_clients_.load(std::memory_order_relaxed);
            bool admitted = false;
            while (prev_clients < hard_cap) {
                if (active_clients_.compare_exchange_weak(
                        prev_clients, prev_clients + 1,
                        std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    admitted = true;
                    break;
                }
            }
            if (!admitted) {
                send_json_retry(
                    client, 503, "Service Unavailable",
                    "{\"error\":{\"code\":\"server_busy\",\"message\":\"Maximum concurrent HTTP connections reached; retry shortly\"}}",
                    1);
                optc_close_sock(client);
                continue;
            }
            const bool in_control_reserve = (prev_clients >= base_cap);

            // Track spawned client threads cleanly (no detached UAF on stop()).
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            if (!running_.load(std::memory_order_acquire)) {
                active_clients_.fetch_sub(1, std::memory_order_acq_rel);
                optc_close_sock(client);
                break;
            }
            auto slot = std::make_unique<ClientThreadSlot>();
            slot->sock.store(client, std::memory_order_release);
            ClientThreadSlot* raw_slot = slot.get();
            slot->thr = std::thread([this, client, raw_slot, in_control_reserve]() {
                struct ClientSlotGuard {
                    OptcHttpServer* self;
                    ClientThreadSlot* s;
                    ~ClientSlotGuard() {
                        optc_sock_t closing = INVALID_SOCKET;
                        {
                            std::lock_guard<std::mutex> glk(self->client_threads_mu_);
                            closing = s->sock.exchange(INVALID_SOCKET, std::memory_order_acq_rel);
                        }
                        if (closing != INVALID_SOCKET) {
                            optc_close_sock(closing);
                        }
                        self->active_clients_.fetch_sub(1, std::memory_order_acq_rel);
                        s->finished.store(true, std::memory_order_release);
                    }
                } guard{this, raw_slot};
                try {
                    handle_client(client, in_control_reserve);
                } catch (...) {
                }
            });
            client_threads_.push_back(std::move(slot));
        }
        join_all_client_threads();
    }

    void stop() {
        optc_sock_t ls = INVALID_SOCKET;
        {
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            running_.store(false, std::memory_order_release);
            ls = listen_sock_;
            listen_sock_ = INVALID_SOCKET;
            // Interrupt all active client sockets so stalled streaming/reading peers unblock
            // immediately instead of hanging join_all_client_threads() or drain barriers.
            for (auto& slot : client_threads_) {
                if (!slot) continue;
                const optc_sock_t cs = slot->sock.load(std::memory_order_acquire);
                if (cs != INVALID_SOCKET) {
#ifdef _WIN32
                    shutdown(cs, SD_BOTH);
#else
                    shutdown(cs, SHUT_RDWR);
#endif
                }
            }
        }
        if (ls != INVALID_SOCKET) {
#ifdef _WIN32
            shutdown(ls, SD_BOTH);
#else
            shutdown(ls, SHUT_RDWR);
#endif
            optc_close_sock(ls);
        }
        join_all_client_threads();
    }

    static constexpr size_t kMaxBodyBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB DoS cap (accommodates <=32 MiB base64 images + JSON framing)
    static constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL;
    static constexpr int    kMaxJsonDepth = ::optc::kMaxJsonDepth;

    using JsonVal = ::optc::JsonVal;

    static std::string flatten_content_blocks(const JsonVal& v) {
        if (v.kind == JsonVal::JStr) return v.str;
        if (v.kind == JsonVal::JArr) {
            std::string out;
            for (const auto& item : v.arr) {
                if (item.kind == JsonVal::JStr) {
                    out += item.str;
                } else if (item.kind == JsonVal::JObj) {
                    const JsonVal* tp = item.get("type");
                    const JsonVal* tx = item.get("text");
                    if (tx && tx->kind == JsonVal::JStr) {
                        if (!tp || tp->kind != JsonVal::JStr || tp->str == "text") {
                            out += tx->str;
                        }
                    }
                }
            }
            return out;
        }
        return "";
    }

    static bool parse_openai_image_url_block(
        const JsonVal& blk,
        int32_t part_idx,
        ImageInput& out_img,
        std::string& err_out)
    {
        const JsonVal* iu = blk.get("image_url");
        if (!iu) {
            err_out = "Missing 'image_url' field in image_url content block";
            return false;
        }
        std::string url;
        std::string detail;
        if (iu->kind == JsonVal::JStr) {
            url = iu->str;
        } else if (iu->kind == JsonVal::JObj) {
            const JsonVal* u = iu->get("url");
            if (!u || u->kind != JsonVal::JStr) {
                err_out = "Missing or non-string 'image_url.url' field";
                return false;
            }
            url = u->str;
            if (const JsonVal* det = iu->get("detail")) {
                if (det->kind != JsonVal::JStr) {
                    err_out = "Invalid 'image_url.detail' field (expected string: auto|low|high)";
                    return false;
                }
                if (!det->str.empty() && det->str != "auto" && det->str != "low" && det->str != "high") {
                    err_out = "Invalid 'image_url.detail' value '" + det->str + "' (expected auto|low|high)";
                    return false;
                }
                detail = det->str;
            }
        } else {
            err_out = "Invalid 'image_url' field (expected object {url,detail} or data URI string)";
            return false;
        }

        ImageInput img;
        if (!parse_data_image_uri(url, img.media_type, img.data_base64, err_out)) {
            return false;
        }
        img.detail = std::move(detail);
        img.part_index = part_idx;
        out_img = std::move(img);
        return true;
    }

    static bool parse_anthropic_image_block(
        const JsonVal& blk,
        int32_t part_idx,
        ImageInput& out_img,
        std::string& err_out)
    {
        const JsonVal* src = blk.get("source");
        if (!src || src->kind != JsonVal::JObj) {
            err_out = "Missing or invalid 'source' object in Anthropic image block";
            return false;
        }
        const JsonVal* st = src->get("type");
        if (!st || st->kind != JsonVal::JStr) {
            err_out = "Missing or non-string 'source.type' in Anthropic image block";
            return false;
        }
        if (st->str == "url") {
            err_out = "Unsupported Anthropic image source type 'url': remote image URLs are rejected for SSRF protection; use 'base64' source";
            return false;
        }
        if (st->str != "base64") {
            err_out = "Unsupported Anthropic image source type '" + st->str + "' (only 'base64' is supported)";
            return false;
        }
        const JsonVal* mt = src->get("media_type");
        const JsonVal* dt = src->get("data");
        if (!mt || mt->kind != JsonVal::JStr) {
            err_out = "Missing or non-string 'source.media_type' in Anthropic image block";
            return false;
        }
        if (!dt || dt->kind != JsonVal::JStr) {
            err_out = "Missing or non-string 'source.data' in Anthropic image block";
            return false;
        }
        ImageInput img;
        if (!validate_image_base64_input(mt->str, dt->str, img.media_type, img.data_base64, err_out)) {
            return false;
        }
        img.part_index = part_idx;
        out_img = std::move(img);
        return true;
    }

    static bool parse_request_json_checked(
        const std::string& body,
        const std::string& def_model,
        GenerateRequest& req,
        std::string& err_out)
    {
        err_out.clear();
        req = GenerateRequest{};
        req.model = def_model;
        JsonVal root;
        size_t pos = 0;
        if (!parse_json_value(body, pos, root, 0) || root.kind != JsonVal::JObj) {
            err_out = "Invalid JSON request body";
            return false;
        }
        skip_ws(body, pos);
        if (pos != body.size()) {
            err_out = "Trailing characters after JSON request body";
            return false;
        }
        if (const auto* m = root.get("model"); m && m->kind == JsonVal::JStr && !m->str.empty()) {
            req.model = m->str;
        }
        if (const auto* st = root.get("stream"); st && st->kind == JsonVal::JBool) {
            req.stream = st->b;
        }
        if (const auto* lp = root.get("logprobs")) {
            if (lp->kind == JsonVal::JBool) {
                req.logprobs = lp->b;
            } else if (lp->kind == JsonVal::JNum && std::isfinite(lp->num) && lp->num >= 0.0) {
                req.logprobs = true;
                const double clamped = (std::max)(0.0, (std::min)(static_cast<double>(kMaxTopLogprobs), lp->num));
                req.top_logprobs = static_cast<int>(clamped);
            }
        }
        if (const auto* tlp = root.get("top_logprobs"); tlp && tlp->kind == JsonVal::JNum && std::isfinite(tlp->num)) {
            const double clamped = (std::max)(0.0, (std::min)(static_cast<double>(kMaxTopLogprobs), tlp->num));
            req.top_logprobs = static_cast<int>(clamped);
        }
        if (const auto* rf = root.get("response_format")) {
            if (rf->kind == JsonVal::JNull) {
                // Explicit null treated as omitted -> default Text
            } else if (rf->kind != JsonVal::JObj) {
                return false;
            } else {
                const JsonVal* rtype = rf->get("type");
                if (!rtype || rtype->kind != JsonVal::JStr) {
                    return false;
                }
                if (rtype->str == "text") {
                    req.response_format = ResponseFormatSpec{};
                    req.response_format.kind = ResponseFormatKind::Text;
                } else if (rtype->str == "json_object") {
                    req.response_format = ResponseFormatSpec{};
                    req.response_format.kind = ResponseFormatKind::JsonObject;
                } else if (rtype->str == "json_schema") {
                    const JsonVal* js_obj = rf->get("json_schema");
                    if (!js_obj || js_obj->kind != JsonVal::JObj) {
                        return false;
                    }
                    const JsonVal* schema = js_obj->get("schema");
                    if (!schema || schema->kind != JsonVal::JObj) {
                        return false;
                    }
                    ResponseFormatSpec spec;
                    spec.kind = ResponseFormatKind::JsonSchema;
                    if (const JsonVal* nm = js_obj->get("name")) {
                        if (nm->kind != JsonVal::JStr) return false;
                        spec.schema_name = nm->str;
                    }
                    if (const JsonVal* st_flag = js_obj->get("strict")) {
                        if (st_flag->kind != JsonVal::JBool) return false;
                        spec.strict = st_flag->b;
                    }
                    spec.schema_json = json_val_to_string(*schema);
                    std::string compile_err;
                    if (!JsonSchemaFsm::compile(spec, nullptr, &compile_err)) {
                        return false;
                    }
                    req.response_format = std::move(spec);
                } else {
                    return false;
                }
            }
        }
        if (const auto* ec = root.get("echo"); ec && ec->kind == JsonVal::JBool) {
            req.echo = ec->b;
        }
        if (const auto* mt = root.get("max_tokens"); mt && mt->kind == JsonVal::JNum && mt->num > 0) {
            req.max_tokens = static_cast<int>(mt->num);
        }
        if (const auto* mct = root.get("max_completion_tokens"); mct && mct->kind == JsonVal::JNum && mct->num > 0) {
            req.max_tokens = static_cast<int>(mct->num);
        }
        if (const auto* tp = root.get("temperature"); tp && tp->kind == JsonVal::JNum) {
            req.temperature = static_cast<float>(tp->num);
            req.has_temperature = true;
        }
        if (const auto* pp = root.get("top_p"); pp && pp->kind == JsonVal::JNum) {
            req.top_p = static_cast<float>(pp->num);
            req.has_top_p = true;
        }
        if (const auto* tk = root.get("top_k"); tk && tk->kind == JsonVal::JNum) {
            req.top_k = static_cast<int>(tk->num);
            req.has_top_k = true;
        }
        if (const auto* mp = root.get("min_p"); mp && mp->kind == JsonVal::JNum) {
            float v = static_cast<float>(mp->num);
            req.min_p = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
            req.has_min_p = true;
        }
        if (const auto* sd = root.get("seed"); sd && sd->kind == JsonVal::JNum) {
            req.seed = sd->u64;
            req.has_seed = true;
        }
        if (const auto* pp_pen = root.get("presence_penalty"); pp_pen && pp_pen->kind == JsonVal::JNum) {
            float v = static_cast<float>(pp_pen->num);
            req.presence_penalty = (v < -2.0f) ? -2.0f : ((v > 2.0f) ? 2.0f : v);
            req.has_presence_penalty = true;
        }
        if (const auto* fp_pen = root.get("frequency_penalty"); fp_pen && fp_pen->kind == JsonVal::JNum) {
            float v = static_cast<float>(fp_pen->num);
            req.frequency_penalty = (v < -2.0f) ? -2.0f : ((v > 2.0f) ? 2.0f : v);
            req.has_frequency_penalty = true;
        }
        if (const auto* rp_pen = root.get("repetition_penalty"); rp_pen && rp_pen->kind == JsonVal::JNum) {
            float v = static_cast<float>(rp_pen->num);
            req.repetition_penalty = (v < 0.5f) ? 0.5f : ((v > 2.0f) ? 2.0f : v);
            req.has_repetition_penalty = true;
        }
        if (const auto* et = root.get("enable_thinking"); et && et->kind == JsonVal::JBool) {
            req.enable_thinking = et->b;
        }
        if (const auto* pt = root.get("preserve_thinking"); pt && pt->kind == JsonVal::JBool) {
            req.preserve_thinking = pt->b;
        }
        if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->kind == JsonVal::JObj) {
            if (const auto* et = ctk->get("enable_thinking"); et && et->kind == JsonVal::JBool) {
                req.enable_thinking = et->b;
            }
            if (const auto* pt = ctk->get("preserve_thinking"); pt && pt->kind == JsonVal::JBool) {
                req.preserve_thinking = pt->b;
            }
            if (const auto* re = ctk->get("reasoning_effort"); re && re->kind == JsonVal::JStr) {
                if (re->str == "off" || re->str == "none") {
                    req.enable_thinking = false;
                    req.reasoning_effort = re->str;
                } else if (re->str == "xhigh" || re->str == "high" || re->str == "medium" || re->str == "low") {
                    req.enable_thinking = true;
                    req.reasoning_effort = re->str;
                }
            }
            if (const auto* tls = ctk->get("thinkingless_scale"); tls && tls->kind == JsonVal::JNum && std::isfinite(tls->num)) {
                const float sf = static_cast<float>(tls->num);
                if (std::isfinite(sf)) {
                    req.has_thinkingless_scale = true;
                    req.thinkingless_scale = sf;
                }
            }
        }
        if (const auto* re = root.get("reasoning_effort"); re && re->kind == JsonVal::JStr) {
            if (re->str == "off" || re->str == "none") {
                req.enable_thinking = false;
                req.reasoning_effort = re->str;
            } else if (re->str == "xhigh" || re->str == "high" || re->str == "medium" || re->str == "low") {
                req.enable_thinking = true;
                req.reasoning_effort = re->str;
            }
        }
        if (const auto* vx = root.get("vllm_xargs"); vx && vx->kind == JsonVal::JObj) {
            if (const auto* tls = vx->get("thinkingless_scale"); tls && tls->kind == JsonVal::JNum && std::isfinite(tls->num)) {
                const float sf = static_cast<float>(tls->num);
                if (std::isfinite(sf)) {
                    req.has_thinkingless_scale = true;
                    req.thinkingless_scale = sf;
                }
            }
        }
        if (const auto* eb = root.get("extra_body"); eb && eb->kind == JsonVal::JObj) {
            if (const auto* tls = eb->get("thinkingless_scale"); tls && tls->kind == JsonVal::JNum && std::isfinite(tls->num)) {
                const float sf = static_cast<float>(tls->num);
                if (std::isfinite(sf)) {
                    req.has_thinkingless_scale = true;
                    req.thinkingless_scale = sf;
                }
            }
        }
        if (const auto* tls = root.get("thinkingless_scale"); tls && tls->kind == JsonVal::JNum && std::isfinite(tls->num)) {
            const float sf = static_cast<float>(tls->num);
            if (std::isfinite(sf)) {
                req.has_thinkingless_scale = true;
                req.thinkingless_scale = sf;
            }
        }
        if (const auto* th = root.get("thinking"); th && th->kind == JsonVal::JObj) {
            if (const auto* tp = th->get("type"); tp && tp->kind == JsonVal::JStr) {
                if (tp->str == "disabled") {
                    req.enable_thinking = false;
                    req.reasoning_effort = "off";
                } else if (tp->str == "enabled" || tp->str == "adaptive") {
                    req.enable_thinking = true;
                }
            }
        }
        if (const auto* tools = root.get("tools"); tools && tools->kind == JsonVal::JArr) {
            for (const auto& t : tools->arr) {
                if (t.kind != JsonVal::JObj) continue;
                const auto* nm = t.get("name");
                const auto* schema = t.get("input_schema");
                const auto* fn = t.get("function");
                if (!fn && nm && nm->kind == JsonVal::JStr && !nm->str.empty() && schema && schema->kind == JsonVal::JObj) {
                    std::string wrapped = "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(nm->str) + "\"";
                    if (const auto* desc = t.get("description"); desc && desc->kind == JsonVal::JStr) {
                        wrapped += ",\"description\":\"" + json_escape(desc->str) + "\"";
                    }
                    wrapped += ",\"parameters\":" + json_val_to_string(*schema) + "}}";
                    req.tools_json.push_back(std::move(wrapped));
                } else {
                    req.tools_json.push_back(json_val_to_string(t));
                }
            }
        }
        if (const auto* stp = root.get("stop")) {
            if (stp->kind == JsonVal::JStr && !stp->str.empty()) {
                req.stop.push_back(stp->str);
            } else if (stp->kind == JsonVal::JArr) {
                for (const auto& item : stp->arr) {
                    if (item.kind == JsonVal::JStr && !item.str.empty()) req.stop.push_back(item.str);
                }
            }
        }
        if (const auto* stps = root.get("stop_sequences"); stps && stps->kind == JsonVal::JArr) {
            for (const auto& item : stps->arr) {
                if (item.kind == JsonVal::JStr && !item.str.empty()) req.stop.push_back(item.str);
            }
        }
        // Optional Anthropic top-level "system" (string OR content-block array!)
        if (const auto* sys = root.get("system")) {
            if (sys->kind == JsonVal::JArr) {
                for (const auto& sblk : sys->arr) {
                    if (sblk.kind == JsonVal::JObj) {
                        const auto* stp = sblk.get("type");
                        if (stp && stp->kind == JsonVal::JStr &&
                            (stp->str == "image" || stp->str == "image_url")) {
                            err_out = "Image content parts are only supported on 'user' and 'tool' messages";
                            return false;
                        }
                    }
                }
            }
            std::string sc = flatten_content_blocks(*sys);
            if (!sc.empty()) req.messages.push_back({"system", std::move(sc)});
        }
        // Parse "messages": OpenAI strings/arrays (incl. image_url) AND Anthropic content blocks (text, image, thinking, tool_use, tool_result)
        size_t total_images_seen = 0;
        size_t total_image_b64_bytes = 0;
        auto accept_parsed_image = [&](const JsonVal& blk, bool is_anthropic, int32_t part_idx,
                                       std::vector<ImageInput>& target_msg_images,
                                       std::vector<ChatContentPart>& target_parts) -> bool {
            if (total_images_seen >= kMaxImagesPerRequest) {
                err_out = "Too many images in request (max 16 images per request)";
                return false;
            }
            if (total_image_b64_bytes >= kMaxTotalImageBase64Bytes) {
                err_out = "Total image base64 payload exceeds 64 MiB aggregate request limit";
                return false;
            }
            ImageInput img;
            const bool ok = is_anthropic
                ? parse_anthropic_image_block(blk, part_idx, img, err_out)
                : parse_openai_image_url_block(blk, part_idx, img, err_out);
            if (!ok) return false;
            if (img.data_base64.size() > kMaxTotalImageBase64Bytes ||
                total_image_b64_bytes > kMaxTotalImageBase64Bytes - img.data_base64.size()) {
                err_out = "Total image base64 payload exceeds 64 MiB aggregate request limit";
                return false;
            }
            ++total_images_seen;
            total_image_b64_bytes += img.data_base64.size();
            const int32_t local_idx = static_cast<int32_t>(target_msg_images.size());
            target_msg_images.push_back(std::move(img));
            target_parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", local_idx});
            return true;
        };
        auto push_message_with_images = [&](ChatMessage&& msg) {
            const int32_t midx = static_cast<int32_t>(req.messages.size());
            for (auto& img : msg.images) {
                img.msg_index = midx;
                ImageInput full_img;
                full_img.media_type  = img.media_type;
                full_img.data_base64 = std::move(img.data_base64);
                full_img.detail      = img.detail;
                full_img.msg_index   = midx;
                full_img.part_index  = img.part_index;
                // Keep lightweight metadata-only entry on msg.images so RAM is never doubled!
                img.data_base64.clear();
                img.data_base64.shrink_to_fit();
                req.images.push_back(std::move(full_img));
            }
            req.messages.push_back(std::move(msg));
        };
        if (const auto* msgs = root.get("messages"); msgs && msgs->kind == JsonVal::JArr) {
            for (const auto& item : msgs->arr) {
                if (item.kind != JsonVal::JObj) continue;
                const auto* rp = item.get("role");
                const auto* cp = item.get("content");
                if (!rp || rp->kind != JsonVal::JStr) continue;
                ChatMessage cm;
                cm.role = (rp->str == "developer") ? "system" : rp->str;
                if (const auto* rc = item.get("reasoning_content"); rc && rc->kind == JsonVal::JStr) {
                    cm.reasoning_content = rc->str;
                }
                if (const auto* tcid = item.get("tool_call_id"); tcid && tcid->kind == JsonVal::JStr) {
                    cm.tool_call_id = tcid->str;
                }
                if (const auto* tcs = item.get("tool_calls"); tcs && tcs->kind == JsonVal::JArr) {
                    for (const auto& tc : tcs->arr) {
                        if (tc.kind != JsonVal::JObj) continue;
                        ToolCallSpec spec;
                        if (const auto* idv = tc.get("id"); idv && idv->kind == JsonVal::JStr) spec.id = idv->str;
                        const JsonVal* fn = tc.get("function");
                        const JsonVal* src = (fn && fn->kind == JsonVal::JObj) ? fn : &tc;
                        if (const auto* nm = src->get("name"); nm && nm->kind == JsonVal::JStr) spec.name = nm->str;
                        if (const auto* arg = src->get("arguments")) {
                            if (arg->kind == JsonVal::JStr) spec.arguments_json = arg->str;
                            else if (arg->kind == JsonVal::JObj) spec.arguments_json = json_val_to_string(*arg);
                        }
                        if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
                    }
                }
                if (cp && cp->kind == JsonVal::JArr) {
                    std::vector<ChatMessage> tool_results;
                    std::string text_accum;
                    std::vector<ChatContentPart> ordered_parts;
                    for (size_t part_i = 0; part_i < cp->arr.size(); ++part_i) {
                        const auto& blk = cp->arr[part_i];
                        if (blk.kind == JsonVal::JStr) {
                            text_accum += blk.str;
                            if (!blk.str.empty()) {
                                ordered_parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, blk.str, -1});
                            }
                            continue;
                        }
                        if (blk.kind != JsonVal::JObj) continue;
                        const auto* tp = blk.get("type");
                        const std::string btype = (tp && tp->kind == JsonVal::JStr) ? tp->str : "";
                        if (btype == "thinking") {
                            if (const auto* th = blk.get("thinking"); th && th->kind == JsonVal::JStr && !th->str.empty()) {
                                if (!cm.reasoning_content.empty()) cm.reasoning_content += "\n";
                                cm.reasoning_content += th->str;
                            }
                        } else if (btype == "tool_use") {
                            ToolCallSpec spec;
                            if (const auto* idv = blk.get("id"); idv && idv->kind == JsonVal::JStr) spec.id = idv->str;
                            if (const auto* nm = blk.get("name"); nm && nm->kind == JsonVal::JStr) spec.name = nm->str;
                            if (const auto* inp = blk.get("input")) {
                                if (inp->kind == JsonVal::JObj) spec.arguments_json = json_val_to_string(*inp);
                                else if (inp->kind == JsonVal::JStr) spec.arguments_json = inp->str;
                            }
                            if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
                        } else if (btype == "tool_result") {
                            ChatMessage tr;
                            tr.role = "tool";
                            if (const auto* tuid = blk.get("tool_use_id"); tuid && tuid->kind == JsonVal::JStr) {
                                tr.tool_call_id = tuid->str;
                            }
                            if (const auto* trc = blk.get("content")) {
                                if (trc->kind == JsonVal::JArr) {
                                    std::string tr_text;
                                    std::vector<ChatContentPart> tr_parts;
                                    for (size_t tr_pi = 0; tr_pi < trc->arr.size(); ++tr_pi) {
                                        const auto& tb = trc->arr[tr_pi];
                                        if (tb.kind == JsonVal::JStr) {
                                            tr_text += tb.str;
                                            if (!tb.str.empty()) {
                                                tr_parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, tb.str, -1});
                                            }
                                        } else if (tb.kind == JsonVal::JObj) {
                                            const auto* ttp = tb.get("type");
                                            const std::string tbt = (ttp && ttp->kind == JsonVal::JStr) ? ttp->str : "";
                                            if (tbt == "image" || tbt == "image_url") {
                                                if (!accept_parsed_image(tb, tbt == "image", static_cast<int32_t>(tr_pi), tr.images, tr_parts)) {
                                                    return false;
                                                }
                                            } else if (tbt.empty() || tbt == "text") {
                                                if (const auto* ttx = tb.get("text"); ttx && ttx->kind == JsonVal::JStr) {
                                                    tr_text += ttx->str;
                                                    if (!ttx->str.empty()) {
                                                        tr_parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, ttx->str, -1});
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    tr.content = std::move(tr_text);
                                    if (!tr.images.empty()) {
                                        tr.parts = std::move(tr_parts);
                                    }
                                } else {
                                    tr.content = flatten_content_blocks(*trc);
                                }
                            }
                            tool_results.push_back(std::move(tr));
                        } else if (btype == "image_url" || btype == "image") {
                            if (cm.role != "user" && cm.role != "tool") {
                                err_out = "Image content parts are only supported on 'user' and 'tool' messages";
                                return false;
                            }
                            if (!accept_parsed_image(blk, btype == "image", static_cast<int32_t>(part_i), cm.images, ordered_parts)) {
                                return false;
                            }
                        } else if (btype.empty() || btype == "text") {
                            if (const auto* tx = blk.get("text"); tx && tx->kind == JsonVal::JStr) {
                                text_accum += tx->str;
                                if (!tx->str.empty()) {
                                    ordered_parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, tx->str, -1});
                                }
                            }
                        }
                    }
                    cm.content = std::move(text_accum);
                    if (!cm.images.empty()) {
                        cm.parts = std::move(ordered_parts);
                    }
                    if (!tool_results.empty()) {
                        for (auto& tr : tool_results) push_message_with_images(std::move(tr));
                        if (!cm.content.empty() || !cm.reasoning_content.empty() || !cm.tool_calls.empty() || !cm.images.empty()) {
                            push_message_with_images(std::move(cm));
                        }
                        continue;
                    }
                } else {
                    cm.content = cp ? flatten_content_blocks(*cp) : "";
                }
                push_message_with_images(std::move(cm));
            }
        }
        if (!req.preserve_thinking) {
            strip_historical_thinking(req.messages);
        }
        return true;
    }

    static bool parse_request_json_checked(const std::string& body, const std::string& def_model, GenerateRequest& req) {
        std::string unused_err;
        return parse_request_json_checked(body, def_model, req, unused_err);
    }

    static bool parse_completions_request_json_checked(
        const std::string& body,
        const std::string& def_model,
        GenerateRequest& req,
        std::string& err_out)
    {
        if (!parse_request_json_checked(body, def_model, req, err_out)) {
            return false;
        }
        if (!req.images.empty()) {
            err_out = "Image inputs are not supported on /v1/completions; use /v1/chat/completions or /v1/messages";
            return false;
        }
        JsonVal root;
        if (!parse_json_root_public(body, root) || root.kind != JsonVal::JObj) {
            err_out = "Invalid JSON request body";
            return false;
        }
        const JsonVal* p = root.get("prompt");
        if (!p) {
            err_out = "Missing required 'prompt' field";
            return false;
        }
        if (p->kind == JsonVal::JStr) {
            req.raw_prompt = p->str;
        } else if (p->kind == JsonVal::JArr && p->arr.size() == 1 && p->arr[0].kind == JsonVal::JStr) {
            req.raw_prompt = p->arr[0].str;
        } else {
            err_out = "Invalid 'prompt' field (expected string or single-element string array)";
            return false;
        }
        req.use_raw_prompt = true;
        req.enable_thinking = false;
        return true;
    }

    static bool parse_completions_request_json_checked(
        const std::string& body,
        const std::string& def_model,
        GenerateRequest& req)
    {
        std::string unused_err;
        return parse_completions_request_json_checked(body, def_model, req, unused_err);
    }

    static bool parse_json_root_public(const std::string& s, JsonVal& out) {
        return ::optc::parse_json_root_public(s, out);
    }

    static std::string json_val_to_string(const JsonVal& v) {
        return ::optc::json_val_to_string(v);
    }

    static GenerateRequest parse_request_json(const std::string& body, const std::string& def_model) {
        GenerateRequest req;
        parse_request_json_checked(body, def_model, req);
        return req;
    }

private:
    mutable std::mutex meta_mu_;
    std::string model_id_;
    std::string escaped_model_id_;
    GenerateFn gen_fn_;
    std::string arch_ = "qwen4_35b_a3b";
    std::string escaped_arch_;
    std::shared_ptr<const IChatTemplate> chat_template_;
    HostHardwareInfo hw_info_;
    ActiveModelMeta active_meta_;
    std::string switch_state_ = "idle";
    int switch_progress_ = 0;
    std::atomic<bool> switching_{false};
    optc_sock_t listen_sock_ = INVALID_SOCKET;
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<IBatchIngress*> batch_ingress_{nullptr};
    std::atomic<bool> ingress_drained_{false};
    std::atomic<bool> drain_owned_by_guard_{false};
    std::atomic<int> max_concurrent_clients_{kDefaultMaxConcurrentClients};
    std::atomic<int> active_clients_{0};
    struct ClientThreadSlot {
        std::thread thr;
        std::atomic<optc_sock_t> sock{INVALID_SOCKET};
        std::atomic<bool> finished{false};
    };
    std::mutex client_threads_mu_;
    std::vector<std::unique_ptr<ClientThreadSlot>> client_threads_;
    std::mutex gen_mu_;
    std::mutex status_mu_;
    std::string last_timings_json_ = "{}";
    std::string health_extra_json_;
    std::function<std::string()> telemetry_extra_cb_;
    std::function<std::pair<double, double>()> live_vram_cb_;
    std::function<std::string()> catalog_cb_;
    std::function<std::pair<int, std::string>(const std::string&)> switch_model_cb_;
    std::function<std::string()> switch_status_cb_;
    TokenizeFn tokenize_cb_;
    bool tap_extract_enabled_ = false;
    EmbedExtractFn embed_extract_cb_;
    TapExtractFn tap_extract_cb_;

    // Live mid-generation & rolling session telemetry (zero GPU sync overhead)
    std::atomic<bool> response_format_supported_{false};
    std::atomic<bool> active_gen_{false};
    std::atomic<int> active_gen_count_{0};
    std::atomic<bool> live_exact_tokens_{false};
    std::atomic<int64_t> live_tokens_{0};
    std::atomic<int64_t> live_start_us_{0};
    std::atomic<int> live_prompt_n_{0};
    std::atomic<int> live_cache_n_{0};

    struct ReqTelemetry {
        int id = 0;
        int prompt_n = 0;
        int cache_n = 0;
        int predicted_n = 0;
        int dmtp_rounds = 0;
        int sam_rounds = 0;
        int t1_tail_rounds = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        double prompt_per_second = 0.0;
        double predicted_per_second = 0.0;
        double ms_per_round = 0.0;
        double spec_emit_per_round = 0.0;
    };
    std::deque<ReqTelemetry> history_;
    int total_requests_ = 0;
    int64_t total_tokens_generated_ = 0;
    double peak_decode_tps_ = 0.0;
    double peak_prefill_tps_ = 0.0;
    double best_warm_ttft_ms_ = 0.0;
    double best_agentic_cache_pct_ = 0.0;
    std::vector<double> session_dec_tps_;
    std::vector<double> session_pp_tps_;

    static double compute_median(std::vector<double> v) {
        if (v.empty()) return 0.0;
        const size_t n = v.size();
        const size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        if (n % 2 == 1) return v[mid];
        double hi = v[mid];
        double lo = *std::max_element(v.begin(), v.begin() + mid);
        return 0.5 * (lo + hi);
    }

    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void reap_finished_client_threads() {
        std::vector<std::unique_ptr<ClientThreadSlot>> done;
        {
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            size_t write_idx = 0;
            for (size_t i = 0; i < client_threads_.size(); ++i) {
                if (client_threads_[i] && client_threads_[i]->finished.load(std::memory_order_acquire)) {
                    done.push_back(std::move(client_threads_[i]));
                } else {
                    if (write_idx != i) {
                        client_threads_[write_idx] = std::move(client_threads_[i]);
                    }
                    ++write_idx;
                }
            }
            client_threads_.resize(write_idx);
        }
        for (auto& slot : done) {
            if (slot && slot->thr.joinable()) {
                slot->thr.join();
            }
        }
    }

    void join_all_client_threads() {
        std::vector<std::unique_ptr<ClientThreadSlot>> pending;
        {
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            pending.swap(client_threads_);
        }
        for (auto& slot : pending) {
            if (slot && slot->thr.joinable()) {
                slot->thr.join();
            }
        }
    }

    IngressSubmitOutcome run_gen_ingress(
        IBatchIngress* ing,
        const GenerateRequest& req,
        RequestProgress& progress,
        TokenCallback on_piece,
        QueueHeartbeatCallback on_heartbeat)
    {
        bool counted_active = false;
        auto mark_active = [&]() {
            if (counted_active) return;
            counted_active = true;
            const int prev = active_gen_count_.fetch_add(1, std::memory_order_acq_rel);
            if (prev == 0) {
                if (!progress.prefill_noted.load(std::memory_order_acquire)) {
                    live_exact_tokens_.store(false, std::memory_order_relaxed);
                    live_tokens_.store(0, std::memory_order_relaxed);
                    live_start_us_.store(now_us(), std::memory_order_relaxed);
                }
                active_gen_.store(true, std::memory_order_release);
            } else {
                // Overlapping execution start: reset scalar live counters unless exact SOLO
                // token hooks are active so overlapping requests never carry stale counts/start_us.
                if (!live_exact_tokens_.load(std::memory_order_relaxed)) {
                    live_tokens_.store(0, std::memory_order_relaxed);
                    live_start_us_.store(now_us(), std::memory_order_relaxed);
                }
            }
        };
        struct ActiveGenScope {
            OptcHttpServer* self;
            bool* counted;
            ~ActiveGenScope() {
                if (*counted && self->active_gen_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    self->active_gen_.store(false, std::memory_order_release);
                    self->live_exact_tokens_.store(false, std::memory_order_relaxed);
                    self->live_tokens_.store(0, std::memory_order_relaxed);
                    self->live_start_us_.store(0, std::memory_order_relaxed);
                }
            }
        } scope{this, &counted_active};

        IngressSubmitOutcome out = ing->execute_request(
            req,
            progress,
            [&](const std::string& piece) -> bool {
                mark_active();
                int64_t expected = 0;
                live_start_us_.compare_exchange_strong(expected, now_us(), std::memory_order_relaxed);
                if (!live_exact_tokens_.load(std::memory_order_relaxed)) {
                    live_tokens_.fetch_add(1, std::memory_order_relaxed);
                }
                return on_piece(piece);
            },
            std::move(on_heartbeat));

        if (out.reject == IngressRejectKind::kNone) {
            record_completed(out.stats);
        }
        return out;
    }

    static const char* classify_bad_request_code(const char* what_msg) noexcept {
        return ::optc::classify_bad_request_code(what_msg);
    }

    static std::string format_capabilities_json(const ActiveModelCapabilities& caps) {
        std::ostringstream cap;
        cap << "{\"supports_sam\":" << (caps.supports_sam ? "true" : "false")
            << ",\"supports_drafter\":" << (caps.supports_drafter ? "true" : "false")
            << ",\"supports_k4v4\":" << (caps.supports_k4v4 ? "true" : "false")
            << ",\"supports_thinking\":" << (caps.supports_thinking ? "true" : "false")
            << ",\"supports_vision\":" << (caps.supports_vision ? "true" : "false")
            << ",\"vision_arch\":\"" << json_escape(caps.vision_arch) << "\""
            << ",\"max_ctx\":" << caps.max_ctx
            << ",\"limits\":{"
            << "\"max_slots\":" << caps.limits.max_slots
            << ",\"effective_max_slots\":" << caps.limits.effective_max_slots
            << ",\"context_pool_tokens\":" << caps.limits.context_pool_tokens
            << ",\"max_queue\":" << caps.limits.max_queue
            << ",\"queue_timeout_s\":" << caps.limits.queue_timeout_s
            << ",\"kv_floor\":\"" << json_escape(caps.limits.kv_floor) << "\""
            << ",\"supports_continuous_batching\":" << (caps.limits.supports_continuous_batching ? "true" : "false")
            << "}}";
        return cap.str();
    }

    static std::string format_ingress_error_json(const IngressSubmitOutcome& out) {
        const std::string code = out.error_code.empty() ? "internal_error" : out.error_code;
        const std::string msg  = out.error_message.empty() ? code : out.error_message;
        return "{\"error\":{\"code\":\"" + json_escape(code) +
               "\",\"message\":\"" + json_escape(msg) + "\"}}";
    }

    GenerateStats run_gen_tracked(const GenerateRequest& req, TokenCallback cb) {
        std::lock_guard<std::mutex> glk(gen_mu_);
        active_gen_.store(true, std::memory_order_relaxed);
        live_exact_tokens_.store(false, std::memory_order_relaxed);
        live_tokens_.store(0, std::memory_order_relaxed);
        live_start_us_.store(0, std::memory_order_relaxed);
        live_prompt_n_.store(0, std::memory_order_relaxed);
        live_cache_n_.store(0, std::memory_order_relaxed);
        GenerateStats st;
        try {
            st = gen_fn_(req, [&](const std::string& piece) -> bool {
                int64_t expected = 0;
                live_start_us_.compare_exchange_strong(expected, now_us(), std::memory_order_relaxed);
                if (!live_exact_tokens_.load(std::memory_order_relaxed)) {
                    live_tokens_.fetch_add(1, std::memory_order_relaxed);
                }
                return cb(piece);
            });
        } catch (...) {
            active_gen_.store(false, std::memory_order_relaxed);
            throw;
        }
        active_gen_.store(false, std::memory_order_relaxed);
        record_completed(st);
        return st;
    }

    void record_completed(const GenerateStats& st) {
        const std::string tj = format_timings_json(st);
        const int uncached_n = (std::max)(0, st.prompt_tokens - st.cache_n);
        const double pp_tps = (st.prefill_ms > 0.0 && uncached_n > 0)
            ? (1000.0 * static_cast<double>(uncached_n) / st.prefill_ms) : 0.0;
        const double dec_tps = (st.decode_ms > 0.0 && st.completion_tokens > 0)
            ? (1000.0 * static_cast<double>(st.completion_tokens) / st.decode_ms) : 0.0;
        const int eff_em = (st.spec_emitted > 0) ? st.spec_emitted : (st.spec_accepted + st.spec_rounds);
        const double emit_r = (st.spec_rounds > 0)
            ? (static_cast<double>(eff_em) / static_cast<double>(st.spec_rounds)) : 0.0;
        const double ms_r = (st.spec_rounds > 0 && st.decode_ms > 0.0)
            ? (st.decode_ms / static_cast<double>(st.spec_rounds)) : 0.0;

        std::lock_guard<std::mutex> lk(status_mu_);
        last_timings_json_ = tj;
        ++total_requests_;
        total_tokens_generated_ += st.completion_tokens;
        if (dec_tps > peak_decode_tps_) peak_decode_tps_ = dec_tps;
        if (dec_tps > 0.0) session_dec_tps_.push_back(dec_tps);
        if (uncached_n >= 64 && pp_tps > peak_prefill_tps_) peak_prefill_tps_ = pp_tps;
        if (uncached_n >= 64 && pp_tps > 0.0) session_pp_tps_.push_back(pp_tps);
        if (st.cache_n > 0 && st.prompt_tokens > 0) {
            const double pct = (std::min)(100.0,
                100.0 * static_cast<double>(st.cache_n) / static_cast<double>(st.prompt_tokens));
            if (pct > best_agentic_cache_pct_) best_agentic_cache_pct_ = pct;
            if (st.prefill_ms > 0.0 && (uncached_n == 0 || (st.cache_n >= 512 && pct >= 80.0))) {
                if (best_warm_ttft_ms_ <= 0.0 || st.prefill_ms < best_warm_ttft_ms_) {
                    best_warm_ttft_ms_ = st.prefill_ms;
                }
            }
        }
        ReqTelemetry rt;
        rt.id = total_requests_;
        rt.prompt_n = st.prompt_tokens;
        rt.cache_n = st.cache_n;
        rt.predicted_n = st.completion_tokens;
        const int eff_draft_rounds = (st.dmtp_rounds > 0)
            ? st.dmtp_rounds
            : (std::max)(0, st.spec_rounds - st.sam_rounds - st.t1_tail_rounds);
        rt.dmtp_rounds = eff_draft_rounds;
        rt.sam_rounds = st.sam_rounds;
        rt.t1_tail_rounds = st.t1_tail_rounds;
        rt.prompt_ms = st.prefill_ms;
        rt.decode_ms = st.decode_ms;
        rt.prompt_per_second = pp_tps;
        rt.predicted_per_second = dec_tps;
        rt.ms_per_round = ms_r;
        rt.spec_emit_per_round = emit_r;
        history_.push_back(rt);
        if (history_.size() > 40) history_.pop_front();
    }

    static std::string fmt_fixed(double v, int prec) {
        char buf[64];
        if (!std::isfinite(v)) v = 0.0;
        std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
        return std::string(buf);
    }

    static std::string fmt_logprob(float v) {
        if (!std::isfinite(v)) v = -100.0f;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
        return std::string(buf);
    }

    static std::string format_chat_logprob_item_json(const TokenLogprobStep& step) {
        std::ostringstream oss;
        oss << "{\"token\":\"" << json_escape(step.token)
            << "\",\"logprob\":" << fmt_logprob(step.logprob)
            << ",\"top_logprobs\":[";
        for (size_t i = 0; i < step.top_logprobs.size(); ++i) {
            if (i > 0) oss << ",";
            const auto& e = step.top_logprobs[i];
            oss << "{\"token\":\"" << json_escape(e.token)
                << "\",\"logprob\":" << fmt_logprob(e.logprob) << "}";
        }
        oss << "]}";
        return oss.str();
    }

    static std::string format_chat_logprobs_obj_json(const std::vector<TokenLogprobStep>& steps) {
        std::ostringstream oss;
        oss << "{\"content\":[";
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i > 0) oss << ",";
            oss << format_chat_logprob_item_json(steps[i]);
        }
        oss << "]}";
        return oss.str();
    }

    static std::string format_text_completion_logprobs_json(
        const std::vector<TokenLogprobStep>& steps,
        size_t base_offset = 0)
    {
        std::ostringstream oss;
        oss << "{\"tokens\":[";
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(steps[i].token) << "\"";
        }
        oss << "],\"token_logprobs\":[";
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i > 0) oss << ",";
            oss << fmt_logprob(steps[i].logprob);
        }
        oss << "],\"top_logprobs\":[";
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{";
            for (size_t j = 0; j < steps[i].top_logprobs.size(); ++j) {
                if (j > 0) oss << ",";
                const auto& e = steps[i].top_logprobs[j];
                oss << "\"" << json_escape(e.token) << "\":" << fmt_logprob(e.logprob);
            }
            oss << "}";
        }
        oss << "],\"text_offset\":[";
        size_t off = base_offset;
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i > 0) oss << ",";
            oss << off;
            off += steps[i].token.size();
        }
        oss << "]}";
        return oss.str();
    }

    std::string build_telemetry_json() {
        const bool is_active = active_gen_.load(std::memory_order_relaxed);
        const bool is_switching = switching_.load(std::memory_order_acquire);
        const int64_t ltok = live_tokens_.load(std::memory_order_relaxed);
        const int64_t lstart = live_start_us_.load(std::memory_order_relaxed);
        const int lprompt = live_prompt_n_.load(std::memory_order_relaxed);
        const int lcache = live_cache_n_.load(std::memory_order_relaxed);
        double live_tps = 0.0;
        if (is_active && ltok > 1 && lstart > 0) {
            const double dt_s = static_cast<double>(now_us() - lstart) * 1e-6;
            if (dt_s > 1e-4) live_tps = static_cast<double>(ltok) / dt_s;
        }

        std::string esc_model, esc_arch, health_extra, sw_state;
        int sw_prog = 0;
        HostHardwareInfo hw;
        ActiveModelMeta am;
        std::function<std::string()> tel_cb;
        std::function<std::pair<double, double>()> vram_cb;
        {
            std::lock_guard<std::mutex> mlk(meta_mu_);
            esc_model = escaped_model_id_;
            esc_arch = escaped_arch_;
            health_extra = health_extra_json_;
            sw_state = switch_state_;
            sw_prog = switch_progress_;
            hw = hw_info_;
            am = active_meta_;
            tel_cb = telemetry_extra_cb_;
            vram_cb = live_vram_cb_;
        }

        std::string runner_tel_extra;
        if (tel_cb) {
            runner_tel_extra = tel_cb();
        }

        // Parse runner fragments so duplicate keys (e.g. dense_hybrid emitting arch/kv_mode twice)
        // are cleanly deduplicated and authoritative hardware/model metadata is always present.
        std::vector<std::pair<std::string, std::string>> merged_kv;
        std::unordered_set<std::string> seen_keys;
        auto add_raw = [&](const std::string& k, const std::string& raw_val) {
            if (seen_keys.insert(k).second) {
                merged_kv.emplace_back(k, raw_val);
            }
        };
        auto add_str = [&](const std::string& k, const std::string& s) {
            add_raw(k, "\"" + json_escape(s) + "\"");
        };

        auto parse_fragment_map = [](const std::string& frag) -> std::vector<std::pair<std::string, std::string>> {
            std::vector<std::pair<std::string, std::string>> out;
            if (frag.empty()) return out;
            JsonVal root;
            if (parse_json_root_public("{" + frag + "}", root) && root.kind == JsonVal::JObj) {
                out.reserve(root.obj.size());
                for (const auto& kv : root.obj) {
                    out.emplace_back(kv.first, json_val_to_string(kv.second));
                }
            }
            return out;
        };
        const auto tel_pairs = parse_fragment_map(runner_tel_extra);
        const auto health_pairs = parse_fragment_map(health_extra);

        auto find_pair_str = [&](const std::vector<std::pair<std::string, std::string>>& pairs, const char* key) -> std::string {
            for (const auto& kv : pairs) {
                if (kv.first == key) {
                    JsonVal jv;
                    if (parse_json_root_public(kv.second, jv) && jv.kind == JsonVal::JStr) return jv.str;
                }
            }
            return "";
        };

        // Prefer live runner values where non-empty, else authoritative host/model metadata.
        std::string eff_gpu = !hw.gpu_name.empty() ? hw.gpu_name : find_pair_str(tel_pairs, "gpu_name");
        if (eff_gpu.empty()) eff_gpu = "CPU";
        std::string eff_kv = find_pair_str(tel_pairs, "kv_mode");
        if (eff_kv.empty()) eff_kv = find_pair_str(health_pairs, "kv_mode");
        if (eff_kv.empty()) eff_kv = am.kv_mode;
        std::string eff_drafter = find_pair_str(tel_pairs, "drafter_mode");
        if (eff_drafter.empty()) eff_drafter = am.drafter_mode;

        double live_used_mib = 0.0;
        double live_tot_mib = 0.0;
        bool has_vram_mib = false;
        for (const auto& kv : tel_pairs) {
            if (kv.first == "vram_total_mib") {
                JsonVal jv;
                if (parse_json_root_public(kv.second, jv) && jv.kind == JsonVal::JNum && jv.num > 0.0) {
                    live_tot_mib = jv.num;
                    has_vram_mib = true;
                }
            } else if (kv.first == "vram_used_mib") {
                JsonVal jv;
                if (parse_json_root_public(kv.second, jv) && jv.kind == JsonVal::JNum) {
                    live_used_mib = jv.num;
                }
            }
        }
        if ((!has_vram_mib || live_tot_mib <= 0.0) && vram_cb) {
            auto vm = vram_cb();
            if (vm.second > 0.0) {
                live_used_mib = vm.first;
                live_tot_mib = vm.second;
                has_vram_mib = true;
            }
        }
        const double eff_vram_gib = (hw.vram_gib > 0.0)
            ? hw.vram_gib
            : (live_tot_mib > 0.0 ? (live_tot_mib / 1024.0) : 0.0);

        add_raw("status", "\"ok\"");
        add_raw("engine", "\"phylotic\"");
        add_raw("model_id", "\"" + esc_model + "\"");
        add_str("model_family", am.model_family);
        add_raw("arch", "\"" + esc_arch + "\"");
        add_raw("sm", "\"sm_120a\"");
        add_str("quant_recipe", am.quant_recipe);
        add_str("hf_repo_url", am.hf_repo_url);
        add_str("repo_url", am.repo_url.empty() ? std::string(kPhyloticRepoUrl) : am.repo_url);
        add_str("gpu_name", eff_gpu);
        add_raw("vram_gib", fmt_fixed(eff_vram_gib, 2));
        add_str("cpu_name", hw.cpu_name);
        add_raw("ram_gib", fmt_fixed(hw.ram_gib, 1));
        add_str("cuda_version", hw.cuda_version);
        add_str("driver_version", hw.driver_version);
        if (!eff_kv.empty()) add_str("kv_mode", eff_kv);
        if (!eff_drafter.empty()) add_str("drafter_mode", eff_drafter);
        if (has_vram_mib) {
            add_raw("vram_used_mib", fmt_fixed(live_used_mib, 1));
            add_raw("vram_total_mib", fmt_fixed(live_tot_mib, 1));
        }

        // Merge extra runner fields (telemetry_extra first so live fields take precedence, then health_extra)
        for (const auto& kv : tel_pairs) add_raw(kv.first, kv.second);
        for (const auto& kv : health_pairs) add_raw(kv.first, kv.second);
        if (am.capabilities.max_ctx > 0) {
            add_raw("max_ctx", std::to_string(am.capabilities.max_ctx));
        }
        add_raw("capabilities", format_capabilities_json(am.capabilities));
        add_raw("switching", is_switching ? "true" : "false");
        add_str("switch_state", sw_state);
        add_raw("switch_progress", std::to_string(sw_prog));

        BatchTelemetrySnapshot bsnap;
        if (IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire)) {
            bsnap = ing->telemetry_snapshot();
        } else {
            bsnap.batch_mode = is_switching ? "draining" : (is_active ? "solo" : "idle");
            bsnap.active_slots = is_active ? 1 : 0;
            bsnap.queued_requests = 0;
            bsnap.max_slots = (am.capabilities.limits.effective_max_slots > 0)
                ? am.capabilities.limits.effective_max_slots : 1;
            bsnap.max_queue = am.capabilities.limits.max_queue;
            bsnap.kv_pages_used = 0;
            bsnap.kv_pages_total = 0;
            bsnap.kv_pages_committed = 0;
            bsnap.agg_decode_tps = live_tps;
            bsnap.agg_prefill_tps = 0.0;
            bsnap.spec_policy_b = 1;
        }
        const bool eff_active = is_active || (bsnap.active_slots > 0);
        if (eff_active && live_tps == 0.0 && ltok > 1 && lstart > 0) {
            const double dt_s = static_cast<double>(now_us() - lstart) * 1e-6;
            if (dt_s > 1e-4) live_tps = static_cast<double>(ltok) / dt_s;
        }

        std::ostringstream oss;
        oss << "{";
        for (size_t i = 0; i < merged_kv.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(merged_kv[i].first) << "\":" << merged_kv[i].second;
        }
        std::lock_guard<std::mutex> lk(status_mu_);
        oss << ",\"active_generation\":" << (eff_active ? "true" : "false")
            << ",\"live_tokens\":" << ltok
            << ",\"live_tps\":" << live_tps
            << ",\"live_prompt_n\":" << lprompt
            << ",\"live_cache_n\":" << lcache
            << ",\"total_requests\":" << total_requests_
            << ",\"total_tokens_generated\":" << total_tokens_generated_
            << ",\"peak_decode_tps\":" << peak_decode_tps_
            << ",\"median_decode_tps\":" << compute_median(session_dec_tps_)
            << ",\"peak_prefill_tps\":" << peak_prefill_tps_
            << ",\"median_prefill_tps\":" << compute_median(session_pp_tps_)
            << ",\"best_warm_ttft_ms\":" << best_warm_ttft_ms_
            << ",\"best_agentic_cache_pct\":" << best_agentic_cache_pct_
            << ",\"last_timings\":" << last_timings_json_
            << ",\"history\":[";
        for (size_t i = 0; i < history_.size(); ++i) {
            const auto& h = history_[i];
            if (i > 0) oss << ",";
            char b[512];
            std::snprintf(b, sizeof(b),
                "{\"id\":%d,\"prompt_n\":%d,\"cache_n\":%d,\"predicted_n\":%d,\"prompt_ms\":%.2f,"
                "\"prompt_per_second\":%.1f,\"predicted_per_second\":%.2f,"
                "\"ms_per_round\":%.2f,\"spec_emit_per_round\":%.3f,"
                "\"dmtp_rounds\":%d,\"sam_rounds\":%d,\"t1_tail_rounds\":%d}",
                h.id, h.prompt_n, h.cache_n, h.predicted_n, h.prompt_ms,
                h.prompt_per_second, h.predicted_per_second,
                h.ms_per_round, h.spec_emit_per_round,
                h.dmtp_rounds, h.sam_rounds, h.t1_tail_rounds);
            oss << b;
        }
        oss << "]";
        bsnap.emit_json_fields([&](const char* key, const std::string& raw_val) {
            if (seen_keys.insert(key).second) {
                oss << ",\"" << key << "\":" << raw_val;
            }
        }, /*include_max_queue=*/false);
        oss << "}";
        return oss.str();
    }

    static std::string format_timings_json(const GenerateStats& st) {
        const int uncached_n = (std::max)(0, st.prompt_tokens - st.cache_n);
        const double prompt_tps = (st.prefill_ms > 0.0 && uncached_n > 0)
            ? (1000.0 * static_cast<double>(uncached_n) / st.prefill_ms) : 0.0;
        const double pred_tps = (st.decode_ms > 0.0 && st.completion_tokens > 0)
            ? (1000.0 * static_cast<double>(st.completion_tokens) / st.decode_ms) : 0.0;
        const int eff_emitted = (st.spec_emitted > 0) ? st.spec_emitted : (st.spec_accepted + st.spec_rounds);
        const double emit_per_rd = (st.spec_rounds > 0)
            ? (static_cast<double>(eff_emitted) / static_cast<double>(st.spec_rounds)) : 0.0;
        const double ms_per_rd = (st.spec_rounds > 0 && st.decode_ms > 0.0)
            ? (st.decode_ms / static_cast<double>(st.spec_rounds)) : 0.0;
        const int eff_draft_rounds = (st.dmtp_rounds > 0)
            ? st.dmtp_rounds
            : (std::max)(0, st.spec_rounds - st.sam_rounds - st.t1_tail_rounds);
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,\"cache_n\":%d,"
            "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"decode_ms\":%.3f,\"predicted_per_second\":%.2f,"
            "\"ms_per_round\":%.3f,\"draft_n\":%d,\"draft_n_accepted\":%d,\"draft_rounds\":%d,"
            "\"spec_rounds\":%d,\"spec_accepted\":%d,\"spec_emit_per_round\":%.3f,"
            "\"dmtp_rounds\":%d,\"sam_rounds\":%d,\"t1_tail_rounds\":%d}",
            st.prompt_tokens, st.prefill_ms, prompt_tps, st.cache_n,
            st.completion_tokens, st.decode_ms, st.decode_ms, pred_tps,
            ms_per_rd, st.spec_drafted, st.spec_accepted, st.spec_rounds,
            st.spec_rounds, st.spec_accepted, emit_per_rd,
            eff_draft_rounds, st.sam_rounds, st.t1_tail_rounds);
        return std::string(buf);
    }

    static bool send_all(optc_sock_t s, const std::string& data) {
        size_t sent = 0;
#ifdef MSG_NOSIGNAL
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif
        while (sent < data.size()) {
            const int chunk = static_cast<int>((std::min<size_t>)(data.size() - sent, 16ULL * 1024ULL * 1024ULL));
            int n = send(s, data.data() + sent, chunk, kSendFlags);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static void send_json(optc_sock_t s, int code, const std::string& status, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_all(s, oss.str());
    }

    static void send_binary(optc_sock_t s, int code, const std::string& status, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: application/octet-stream\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n";
        if (send_all(s, oss.str()) && !body.empty()) {
            send_all(s, body);
        }
    }

    static void send_json_retry(optc_sock_t s, int code, const std::string& status,
                                const std::string& body, int retry_after_s) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: application/json\r\n";
        if (retry_after_s > 0) {
            oss << "Retry-After: " << retry_after_s << "\r\n";
        }
        oss << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_all(s, oss.str());
    }

    static void send_html(optc_sock_t s, int code, const std::string& status, const char* body) {
        const size_t len = std::strlen(body);
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: text/html; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Content-Length: " << len << "\r\n"
            << "Connection: close\r\n\r\n";
        send_all(s, oss.str());
        send_all(s, std::string(body, len));
    }

    static void send_html_parts(optc_sock_t s, int code, const std::string& status,
                                const char* const* parts, size_t count) {
        size_t total_len = 0;
        for (size_t i = 0; i < count; ++i) total_len += std::strlen(parts[i]);
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: text/html; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Content-Length: " << total_len << "\r\n"
            << "Connection: close\r\n\r\n";
        if (!send_all(s, oss.str())) return;
        for (size_t i = 0; i < count; ++i) {
            if (!send_all(s, std::string(parts[i]))) return;
        }
    }

    static const char* http_status_text(int code) {
        switch (code) {
            case 200: return "OK";
            case 202: return "Accepted";
            case 400: return "Bad Request";
            case 404: return "Not Found";
            case 409: return "Conflict";
            case 429: return "Too Many Requests";
            case 501: return "Not Implemented";
            case 503: return "Service Unavailable";
            default:  return "Internal Server Error";
        }
    }

    static bool send_sse_headers(optc_sock_t s) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        return send_all(s, hdr);
    }

    void handle_client(optc_sock_t s, bool in_control_reserve = false) {
#ifdef _WIN32
        DWORD rcv_ms = 30000;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
        DWORD snd_ms = 10000;
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_ms), sizeof(snd_ms));
#else
        timeval tv{30, 0};
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        timeval stv{10, 0};
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&stv), sizeof(stv));
#endif
        std::string raw;
        char buf[16384];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        bool is_chunked = false;
        bool timed_out = false;
        while (true) {
            int n = recv(s, buf, sizeof(buf), 0);
            if (n <= 0) {
#ifdef _WIN32
                if (n < 0 && WSAGetLastError() == WSAETIMEDOUT) timed_out = true;
#else
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) timed_out = true;
#endif
                break;
            }
            raw.append(buf, n);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
                    send_json(s, 431, "Request Header Fields Too Large", "{\"error\":\"HTTP headers exceed 64 KiB limit\"}");
                    return;
                }
                if (header_end != std::string::npos) {
                    // Line-anchored header scan: prevents x-content-length / x-transfer-encoding collisions!
                    size_t line_start = raw.find("\r\n");
                    if (line_start != std::string::npos) line_start += 2;
                    while (line_start != std::string::npos && line_start < header_end) {
                        size_t line_end = raw.find("\r\n", line_start);
                        if (line_end == std::string::npos || line_end > header_end) line_end = header_end;
                        size_t colon = raw.find(':', line_start);
                        if (colon != std::string::npos && colon < line_end) {
                            std::string name = raw.substr(line_start, colon - line_start);
                            for (char& ch : name) if (ch >= 'A' && ch <= 'Z') ch += 32;
                            size_t vb = colon + 1;
                            while (vb < line_end && (raw[vb] == ' ' || raw[vb] == '\t')) ++vb;
                            size_t ve = line_end;
                            while (ve > vb && (raw[ve - 1] == ' ' || raw[ve - 1] == '\t')) --ve;
                            std::string val = raw.substr(vb, ve - vb);
                            if (name == "transfer-encoding") {
                                for (char& ch : val) if (ch >= 'A' && ch <= 'Z') ch += 32;
                                if (val.find("chunked") != std::string::npos) is_chunked = true;
                            } else if (name == "content-length") {
                                if (val.empty()) {
                                    send_json(s, 400, "Bad Request", "{\"error\":\"Invalid Content-Length header\"}");
                                    return;
                                }
                                size_t parsed_cl = 0;
                                bool overflow = false;
                                for (char ch : val) {
                                    if (ch < '0' || ch > '9') {
                                        send_json(s, 400, "Bad Request", "{\"error\":\"Invalid Content-Length header\"}");
                                        return;
                                    }
                                    if (parsed_cl > (kMaxBodyBytes - static_cast<size_t>(ch - '0')) / 10) {
                                        overflow = true;
                                    } else {
                                        parsed_cl = parsed_cl * 10 + static_cast<size_t>(ch - '0');
                                    }
                                }
                                if (overflow || parsed_cl > kMaxBodyBytes) {
                                    send_json(s, 413, "Payload Too Large", "{\"error\":\"Request body exceeds 64 MiB limit\"}");
                                    return;
                                }
                                content_len = parsed_cl;
                            }
                        }
                        line_start = (line_end < header_end) ? (line_end + 2) : header_end;
                    }
                    if (is_chunked) {
                        send_json(s, 501, "Not Implemented", "{\"error\":\"Transfer-Encoding: chunked is not supported\"}");
                        return;
                    }
                    if (content_len > 0) {
                        raw.reserve(header_end + 4 + content_len);
                    }
                }
            }
            if (header_end != std::string::npos) {
                if (raw.size() > header_end + 4 + kMaxBodyBytes) {
                    send_json(s, 413, "Payload Too Large", "{\"error\":\"Request body exceeds 64 MiB limit\"}");
                    return;
                }
                if (raw.size() >= header_end + 4 + content_len) break;
            }
        }
        if (header_end == std::string::npos) {
            if (timed_out) send_json(s, 408, "Request Timeout", "{\"error\":\"Timed out reading HTTP headers\"}");
            return;
        }
        if (raw.size() < header_end + 4 + content_len) {
            if (timed_out) send_json(s, 408, "Request Timeout", "{\"error\":\"Timed out reading request body\"}");
            else           send_json(s, 400, "Bad Request", "{\"error\":\"Incomplete request body\"}");
            return;
        }

        std::string req_line = raw.substr(0, raw.find("\r\n"));
        std::string body = raw.substr(header_end + 4, content_len);

        if (in_control_reserve) {
            const bool is_control_route =
                (req_line.rfind("GET /health", 0) == 0 || req_line.rfind("GET /v1/telemetry", 0) == 0);
            if (!is_control_route) {
                send_json_retry(
                    s, 503, "Service Unavailable",
                    "{\"error\":{\"code\":\"server_busy\",\"message\":\"Maximum concurrent HTTP connections reached; control-plane endpoints remain available\"}}",
                    1);
                return;
            }
        }

        if (req_line.rfind("GET / ", 0) == 0 || req_line.rfind("GET /dashboard", 0) == 0) {
            send_html_parts(s, 200, "OK", kPhyloticDashboardHtmlParts, kPhyloticDashboardHtmlPartsCount);
            return;
        }
        if (req_line.rfind("POST /v1/telemetry/reset", 0) == 0) {
            reset_telemetry();
            send_json(s, 200, "OK", "{\"status\":\"ok\",\"reset\":true}");
            return;
        }
        if (req_line.rfind("GET /v1/telemetry", 0) == 0) {
            send_json(s, 200, "OK", build_telemetry_json());
            return;
        }
        if (req_line.rfind("GET /v1/models/catalog", 0) == 0) {
            std::function<std::string()> cb;
            std::string esc_mid, fam, arch;
            ActiveModelCapabilities caps;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cb = catalog_cb_;
                esc_mid = escaped_model_id_;
                fam = active_meta_.model_family;
                arch = escaped_arch_;
                caps = active_meta_.capabilities;
            }
            if (cb) {
                send_json(s, 200, "OK", cb());
            } else {
                std::ostringstream def_cat;
                def_cat << "{\"object\":\"list\",\"models\":[{\"id\":\"" << esc_mid
                        << "\",\"catalog_key\":\"" << esc_mid << "\",\"family\":\"" << json_escape(fam)
                        << "\",\"arch_family\":\"" << arch << "\",\"file_size_bytes\":0,\"file_size_gib\":0.0,"
                        << "\"drafter_paired\":false,\"drafter_file\":\"\",\"ple_paired\":false,\"ple_file\":\"\","
                        << "\"tokenizer_paired\":true,\"tokenizer_file\":\"\",\"active\":true,"
                        << "\"capabilities\":{\"supports_sam\":" << (caps.supports_sam ? "true" : "false")
                        << ",\"supports_drafter\":" << (caps.supports_drafter ? "true" : "false")
                        << ",\"supports_k4v4\":" << (caps.supports_k4v4 ? "true" : "false")
                        << ",\"supports_thinking\":" << (caps.supports_thinking ? "true" : "false")
                        << ",\"supports_vision\":" << (caps.supports_vision ? "true" : "false")
                        << ",\"vision_arch\":\"" << json_escape(caps.vision_arch) << "\""
                        << ",\"max_ctx\":" << caps.max_ctx << "}}]}";
                send_json(s, 200, "OK", def_cat.str());
            }
            return;
        }
        if (req_line.rfind("POST /v1/admin/switch-model", 0) == 0) {
            std::function<std::pair<int, std::string>(const std::string&)> cb;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cb = switch_model_cb_;
            }
            if (!cb) {
                send_json(s, 501, "Not Implemented", "{\"error\":\"Live model switching is not enabled\"}");
                return;
            }
            auto res = cb(body);
            send_json(s, res.first, http_status_text(res.first), res.second);
            return;
        }
        if (req_line.rfind("GET /v1/admin/switch-status", 0) == 0) {
            std::function<std::string()> cb;
            std::string sw_state;
            int sw_prog = 0;
            std::string esc_mid;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cb = switch_status_cb_;
                sw_state = switch_state_;
                sw_prog = switch_progress_;
                esc_mid = escaped_model_id_;
            }
            if (cb) {
                send_json(s, 200, "OK", cb());
            } else {
                send_json(s, 200, "OK",
                    "{\"state\":\"" + json_escape(sw_state) + "\",\"progress\":" + std::to_string(sw_prog) +
                    ",\"active_model_id\":\"" + esc_mid + "\",\"error\":\"\"}");
            }
            return;
        }
        if (req_line.rfind("GET /health", 0) == 0) {
            std::string esc_arch, esc_mid, h_extra, vis_arch;
            bool sup_vis = false;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                esc_arch = escaped_arch_;
                esc_mid = escaped_model_id_;
                h_extra = health_extra_json_;
                sup_vis = active_meta_.capabilities.supports_vision;
                vis_arch = active_meta_.capabilities.vision_arch;
            }
            std::string payload = "{\"status\":\"ok\",\"engine\":\"phylotic\",\"model_id\":\"" + esc_mid +
                                  "\",\"arch\":\"" + esc_arch + "\",\"sm\":\"sm_120a\"";
            if (h_extra.find("\"supports_vision\"") == std::string::npos) {
                payload += ",\"supports_vision\":";
                payload += (sup_vis ? "true" : "false");
            }
            if (h_extra.find("\"vision_arch\"") == std::string::npos) {
                payload += ",\"vision_arch\":\"" + json_escape(vis_arch) + "\"";
            }
            if (!h_extra.empty()) {
                payload += ",";
                payload += h_extra;
            }
            payload += "}";
            send_json(s, 200, "OK", payload);
            return;
        }
        if (req_line.rfind("GET /v1/status", 0) == 0) {
            std::string lt;
            {
                std::lock_guard<std::mutex> lk(status_mu_);
                lt = last_timings_json_;
            }
            std::string esc_arch, esc_mid, h_extra, vis_arch;
            bool sup_vis = false;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                esc_arch = escaped_arch_;
                esc_mid = escaped_model_id_;
                h_extra = health_extra_json_;
                sup_vis = active_meta_.capabilities.supports_vision;
                vis_arch = active_meta_.capabilities.vision_arch;
            }
            std::string payload = "{\"status\":\"ok\",\"engine\":\"phylotic\",\"model_id\":\"" + esc_mid +
                                  "\",\"arch\":\"" + esc_arch + "\",\"sm\":\"sm_120a\"";
            if (h_extra.find("\"supports_vision\"") == std::string::npos) {
                payload += ",\"supports_vision\":";
                payload += (sup_vis ? "true" : "false");
            }
            if (h_extra.find("\"vision_arch\"") == std::string::npos) {
                payload += ",\"vision_arch\":\"" + json_escape(vis_arch) + "\"";
            }
            if (!h_extra.empty()) {
                payload += ",";
                payload += h_extra;
            }
            payload += ",\"last_timings\":" + lt + "}";
            send_json(s, 200, "OK", payload);
            return;
        }
        if (req_line.rfind("GET /v1/models", 0) == 0) {
            std::string esc_mid;
            ActiveModelCapabilities caps;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                esc_mid = escaped_model_id_;
                caps = active_meta_.capabilities;
            }
            send_json(s, 200, "OK",
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + esc_mid +
                "\",\"object\":\"model\",\"owned_by\":\"phylotic\",\"supports_vision\":" +
                (caps.supports_vision ? "true" : "false") +
                ",\"vision_arch\":\"" + json_escape(caps.vision_arch) +
                "\",\"capabilities\":" +
                format_capabilities_json(caps) + "}]}");
            return;
        }
        if (req_line.rfind("POST /v1/internal/embed-rows ", 0) == 0 ||
            req_line.rfind("POST /v1/internal/embed-rows?", 0) == 0) {
            auto drain = acquire_drain_guard();
            if (switching_.load(std::memory_order_acquire)) {
                send_json_retry(s, 503, "Service Unavailable",
                                "{\"error\":\"Model switch in progress; retry once ready\"}", 2);
                return;
            }
            bool enabled = false;
            EmbedExtractFn emb_cb;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                enabled = tap_extract_enabled_;
                emb_cb = embed_extract_cb_;
            }
            if (!enabled || !emb_cb) {
                send_json(s, 403, "Forbidden",
                          "{\"error\":\"Tap extraction disabled; restart server with --enable-tap-extract\"}");
                return;
            }
            JsonVal root;
            if (!parse_json_root_public(body, root) || root.kind != JsonVal::JObj) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Invalid JSON request body\"}");
                return;
            }
            const JsonVal* tids_v = root.get("token_ids");
            if (!tids_v || tids_v->kind != JsonVal::JArr || tids_v->arr.empty() || tids_v->arr.size() > 32768) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-empty 'token_ids' array (1..32768)\"}");
                return;
            }
            std::vector<int32_t> token_ids;
            token_ids.reserve(tids_v->arr.size());
            for (const auto& el : tids_v->arr) {
                if (el.kind != JsonVal::JNum || !el.has_u64 || el.u64 > static_cast<uint64_t>(INT32_MAX)) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-negative 32-bit integer in 'token_ids'\"}");
                    return;
                }
                token_ids.push_back(static_cast<int32_t>(el.u64));
            }
            std::string bin_out, err_out;
            try {
                if (!emb_cb(token_ids, bin_out, err_out)) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(err_out) + "\"}");
                    return;
                }
            } catch (const std::exception& e) {
                send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                return;
            }
            send_binary(s, 200, "OK", bin_out);
            return;
        }
        if (req_line.rfind("POST /v1/internal/extract-taps ", 0) == 0 ||
            req_line.rfind("POST /v1/internal/extract-taps?", 0) == 0) {
            auto drain = acquire_drain_guard();
            if (switching_.load(std::memory_order_acquire)) {
                send_json_retry(s, 503, "Service Unavailable",
                                "{\"error\":\"Model switch in progress; retry once ready\"}", 2);
                return;
            }
            bool enabled = false;
            TapExtractFn tap_cb;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                enabled = tap_extract_enabled_;
                tap_cb = tap_extract_cb_;
            }
            if (!enabled || !tap_cb) {
                send_json(s, 403, "Forbidden",
                          "{\"error\":\"Tap extraction disabled; restart server with --enable-tap-extract\"}");
                return;
            }
            JsonVal root;
            if (!parse_json_root_public(body, root) || root.kind != JsonVal::JObj) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Invalid JSON request body\"}");
                return;
            }
            const JsonVal* tids_v = root.get("token_ids");
            const JsonVal* apos_v = root.get("anchor_positions");
            if (!tids_v || tids_v->kind != JsonVal::JArr || tids_v->arr.empty() || tids_v->arr.size() > 131072) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-empty 'token_ids' array (1..131072)\"}");
                return;
            }
            if (!apos_v || apos_v->kind != JsonVal::JArr || apos_v->arr.empty() || apos_v->arr.size() > 16384) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-empty 'anchor_positions' array (1..16384)\"}");
                return;
            }
            std::vector<int32_t> token_ids, anchor_positions;
            token_ids.reserve(tids_v->arr.size());
            anchor_positions.reserve(apos_v->arr.size());
            for (const auto& el : tids_v->arr) {
                if (el.kind != JsonVal::JNum || !el.has_u64 || el.u64 > static_cast<uint64_t>(INT32_MAX)) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-negative 32-bit integer in 'token_ids'\"}");
                    return;
                }
                token_ids.push_back(static_cast<int32_t>(el.u64));
            }
            for (const auto& el : apos_v->arr) {
                if (el.kind != JsonVal::JNum || !el.has_u64 || el.u64 > static_cast<uint64_t>(INT32_MAX)) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-negative 32-bit integer in 'anchor_positions'\"}");
                    return;
                }
                anchor_positions.push_back(static_cast<int32_t>(el.u64));
            }
            std::vector<int> tap_layers;
            if (const JsonVal* tl_v = root.get("tap_layers")) {
                if (tl_v->kind != JsonVal::JArr || tl_v->arr.size() > 128) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"Invalid 'tap_layers' array\"}");
                    return;
                }
                for (const auto& el : tl_v->arr) {
                    if (el.kind != JsonVal::JNum || !el.has_u64 || el.u64 > static_cast<uint64_t>(INT32_MAX)) {
                        send_json(s, 400, "Bad Request", "{\"error\":\"Expected non-negative integer in 'tap_layers'\"}");
                        return;
                    }
                    tap_layers.push_back(static_cast<int>(el.u64));
                }
            }
            std::string tap_mode;
            if (const JsonVal* tm_v = root.get("tap_mode"); tm_v && tm_v->kind == JsonVal::JStr) {
                tap_mode = tm_v->str;
            }
            std::string bin_out, err_out;
            try {
                if (!tap_cb(token_ids, anchor_positions, tap_layers, tap_mode, bin_out, err_out)) {
                    send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(err_out) + "\"}");
                    return;
                }
            } catch (const std::exception& e) {
                send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                return;
            }
            send_binary(s, 200, "OK", bin_out);
            return;
        }
        if (req_line.rfind("POST /v1/tokenize ", 0) == 0 ||
            req_line.rfind("POST /v1/tokenize?", 0) == 0 ||
            req_line.rfind("POST /tokenize ", 0) == 0 ||
            req_line.rfind("POST /tokenize?", 0) == 0) {
            TokenizeFn tok_cb;
            std::string cur_model_id;
            std::shared_ptr<const IChatTemplate> tmpl;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                tok_cb = tokenize_cb_;
                cur_model_id = model_id_;
                tmpl = chat_template_;
            }
            if (!tok_cb) {
                send_json(s, 501, "Not Implemented", "{\"error\":\"Tokenize endpoint is not configured\"}");
                return;
            }
            JsonVal root;
            if (!parse_json_root_public(body, root) || root.kind != JsonVal::JObj) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Invalid JSON request body\"}");
                return;
            }
            std::string text_to_tok;
            if (const auto* c = root.get("content"); c && c->kind == JsonVal::JStr) {
                text_to_tok = c->str;
            } else if (const auto* p = root.get("prompt"); p && p->kind == JsonVal::JStr) {
                text_to_tok = p->str;
            } else if (const auto* m = root.get("messages"); m && m->kind == JsonVal::JArr) {
                GenerateRequest tmp_req;
                std::string parse_err;
                if (!parse_request_json_checked(body, cur_model_id, tmp_req, parse_err)) {
                    const std::string err_msg = parse_err.empty() ? "Invalid messages payload" : parse_err;
                    send_json(s, 400, "Bad Request",
                              "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"" + json_escape(err_msg) + "\"}}");
                    return;
                }
                text_to_tok = tmpl ? tmpl->format_prompt_with_options(
                                         tmp_req.messages, tmp_req.enable_thinking, tmp_req.tools_json, tmp_req.reasoning_effort, tmp_req.preserve_thinking)
                                   : std::string{};
            } else {
                send_json(s, 400, "Bad Request", "{\"error\":\"Expected 'content' (string), 'prompt' (string), or 'messages' (array)\"}");
                return;
            }
            try {
                const std::vector<int32_t> tokens = tok_cb(text_to_tok);
                std::ostringstream oss;
                oss << "{\"tokens\":[";
                for (size_t i = 0; i < tokens.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << tokens[i];
                }
                oss << "],\"count\":" << tokens.size() << "}";
                send_json(s, 200, "OK", oss.str());
            } catch (const std::exception& e) {
                send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
            }
            return;
        }
        if (req_line.rfind("POST /v1/completions ", 0) == 0 ||
            req_line.rfind("POST /v1/completions?", 0) == 0) {
            if (switching_.load(std::memory_order_acquire)) {
                send_json_retry(s, 503, "Service Unavailable",
                                "{\"error\":\"Model switch in progress; retry once ready\"}", 2);
                return;
            }
            std::string cur_model_id, cur_esc_model_id;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cur_model_id = model_id_;
                cur_esc_model_id = escaped_model_id_;
            }
            GenerateRequest req;
            std::string parse_err;
            if (!parse_completions_request_json_checked(body, cur_model_id, req, parse_err)) {
                const std::string err_msg = parse_err.empty()
                    ? "Invalid JSON request body or missing 'prompt'"
                    : parse_err;
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"" + json_escape(err_msg) + "\"}}");
                return;
            }
            if (!req.images.empty()) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"Image inputs are not supported on /v1/completions; use /v1/chat/completions or /v1/messages\"}}");
                return;
            }
            if (req.response_format.active() && !response_format_supported_.load(std::memory_order_acquire)) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":\"response_format is not yet enabled for the active runner\"}");
                return;
            }
            RequestProgress progress;
            IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire);
            bool sse_started = false;
            auto ensure_sse_started = [&]() -> bool {
                if (sse_started) return true;
                if (!send_sse_headers(s)) {
                    progress.cancelled.store(true, std::memory_order_release);
                    return false;
                }
                sse_started = true;
                return true;
            };
            try {
                if (req.stream) {
                    std::mutex lp_mu;
                    std::vector<TokenLogprobStep> pending_lps;
                    size_t running_text_offset = req.echo ? req.raw_prompt.size() : 0;
                    if (req.logprobs) {
                        req.on_token_logprob = [&](const TokenLogprobStep& step) {
                            std::lock_guard<std::mutex> llk(lp_mu);
                            pending_lps.push_back(step);
                        };
                    }
                    bool echoed_prompt = false;
                    auto ensure_echo_sent = [&]() -> bool {
                        if (!req.echo || echoed_prompt || req.raw_prompt.empty()) {
                            echoed_prompt = true;
                            return true;
                        }
                        if (!ensure_sse_started()) return false;
                        echoed_prompt = true;
                        std::string echo_ev =
                            "data: {\"id\":\"cmpl-phylotic\",\"object\":\"text_completion\",\"model\":\"" +
                            cur_esc_model_id + "\",\"choices\":[{\"text\":\"" + json_escape(req.raw_prompt) +
                            "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                        if (!send_all(s, echo_ev)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto emit_raw_chunk = [&](const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        if (!ensure_echo_sent()) return false;
                        if (!ensure_sse_started()) return false;
                        std::string lp_json = "null";
                        if (req.logprobs) {
                            std::vector<TokenLogprobStep> drained;
                            {
                                std::lock_guard<std::mutex> llk(lp_mu);
                                drained.swap(pending_lps);
                            }
                            if (!drained.empty()) {
                                lp_json = format_text_completion_logprobs_json(drained, running_text_offset);
                                for (const auto& ds : drained) running_text_offset += ds.token.size();
                            }
                        }
                        std::ostringstream ev;
                        ev << "data: {\"id\":\"cmpl-phylotic\",\"object\":\"text_completion\",\"model\":\""
                           << cur_esc_model_id << "\",\"choices\":[{\"text\":\"" << json_escape(txt)
                           << "\",\"index\":0,\"logprobs\":" << lp_json << ",\"finish_reason\":null}]}\n\n";
                        if (!send_all(s, ev.str())) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    detail::StopStringFilter stop_filter(req.stop);
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        if (!stop_filter.push(piece, emit_raw_chunk)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int pos) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        if (!ensure_sse_started()) return false;
                        const std::string hb = ": queued pos=" + std::to_string(pos) + "\n\n";
                        if (!send_all(s, hb) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            const std::string err_json = format_ingress_error_json(out);
                            if (!sse_started) send_json_retry(s, code, http_status_text(code), err_json, out.retry_after_s);
                            else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    if (!ensure_echo_sent()) return;
                    if (!stop_filter.flush(emit_raw_chunk)) return;
                    if (!ensure_sse_started()) return;
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    std::string tail_lp_json = "null";
                    if (req.logprobs) {
                        std::vector<TokenLogprobStep> rem_lps;
                        {
                            std::lock_guard<std::mutex> llk(lp_mu);
                            rem_lps.swap(pending_lps);
                        }
                        if (!rem_lps.empty()) {
                            tail_lp_json = format_text_completion_logprobs_json(rem_lps, running_text_offset);
                        }
                    }
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"cmpl-phylotic\",\"object\":\"text_completion\",\"model\":\""
                        << cur_esc_model_id << "\",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":"
                        << tail_lp_json << ",\"finish_reason\":\"" << json_escape(st.finish_reason)
                        << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}}}\n\ndata: [DONE]\n\n";
                    send_all(s, fin.str());
                } else {
                    std::string full;
                    int64_t last_probe_us = now_us();
                    detail::StopStringFilter stop_filter(req.stop);
                    auto append_safe = [&](const std::string& safe_chunk) -> bool {
                        full += safe_chunk;
                        return true;
                    };
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        const int64_t t_now = now_us();
                        if ((t_now - last_probe_us) >= 50000) {
                            last_probe_us = t_now;
                            if (is_socket_disconnected(s)) {
                                progress.cancelled.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        if (!stop_filter.push(piece, append_safe)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int /*pos*/) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            send_json_retry(s, code, http_status_text(code), format_ingress_error_json(out), out.retry_after_s);
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    (void)stop_filter.flush(append_safe);
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    const std::string timings_json = format_timings_json(st);
                    const std::string out_text = req.echo ? (req.raw_prompt + full) : full;
                    const size_t base_offset = req.echo ? req.raw_prompt.size() : 0;
                    const std::string lp_json = req.logprobs
                        ? format_text_completion_logprobs_json(st.token_logprobs, base_offset)
                        : std::string("null");
                    std::ostringstream oss;
                    oss << "{\"id\":\"cmpl-phylotic\",\"object\":\"text_completion\",\"model\":\"" << cur_esc_model_id
                        << "\",\"choices\":[{\"text\":\"" << json_escape(out_text)
                        << "\",\"index\":0,\"logprobs\":" << lp_json
                        << ",\"finish_reason\":\"" << json_escape(st.finish_reason)
                        << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}},\"timings\":" << timings_json << "}";
                    send_json(s, 200, "OK", oss.str());
                }
            } catch (const std::invalid_argument& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
            } catch (const std::out_of_range& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
            } catch (const std::exception& e) {
                if (!sse_started) send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "data: {\"error\":\"" + json_escape(e.what()) + "\"}\n\ndata: [DONE]\n\n");
            }
            return;
        }
        if (req_line.rfind("POST /v1/chat/completions", 0) == 0) {
            if (switching_.load(std::memory_order_acquire)) {
                send_json_retry(s, 503, "Service Unavailable",
                                "{\"error\":\"Model switch in progress; retry once ready\"}", 2);
                return;
            }
            std::string cur_model_id, cur_esc_model_id;
            std::shared_ptr<const IChatTemplate> tmpl;
            bool cur_supports_vision = false;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cur_model_id = model_id_;
                cur_esc_model_id = escaped_model_id_;
                tmpl = chat_template_;
                cur_supports_vision = active_meta_.capabilities.supports_vision;
            }
            GenerateRequest req;
            std::string parse_err;
            if (!parse_request_json_checked(body, cur_model_id, req, parse_err)) {
                const std::string err_msg = parse_err.empty() ? "Invalid JSON request body" : parse_err;
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"" + json_escape(err_msg) + "\"}}");
                return;
            }
            if (!req.images.empty() && !cur_supports_vision) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"vision_not_supported\",\"message\":\"Image inputs are not supported by the active model/runner (supports_vision=false)\"}}");
                return;
            }
            if (req.response_format.active() && !response_format_supported_.load(std::memory_order_acquire)) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":\"response_format is not yet enabled for the active runner\"}");
                return;
            }
            RequestProgress progress;
            IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire);
            bool sse_started = false;
            auto ensure_sse_started = [&]() -> bool {
                if (sse_started) return true;
                if (!send_sse_headers(s)) {
                    progress.cancelled.store(true, std::memory_order_release);
                    return false;
                }
                sse_started = true;
                return true;
            };
            try {
                if (req.stream) {
                    std::mutex lp_mu;
                    std::vector<TokenLogprobStep> pending_lps;
                    if (req.logprobs) {
                        req.on_token_logprob = [&](const TokenLogprobStep& step) {
                            std::lock_guard<std::mutex> llk(lp_mu);
                            pending_lps.push_back(step);
                        };
                    }
                    const std::string sse_chunk_prefix =
                        "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                        cur_esc_model_id + "\",\"choices\":[{\"index\":0,\"delta\":{\"";
                    std::string sse_buf;
                    sse_buf.reserve(sse_chunk_prefix.size() + 128);
                    auto emit_delta_field = [&](const char* field, const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        if (!ensure_sse_started()) return false;
                        const std::string esc_txt = json_escape(txt);
                        const size_t flen = std::strlen(field);
                        sse_buf.clear();
                        if (!req.logprobs) {
                            sse_buf.reserve(sse_chunk_prefix.size() + flen + esc_txt.size() + 32);
                            sse_buf.append(sse_chunk_prefix);
                            sse_buf.append(field, flen);
                            sse_buf.append("\":\"", 3);
                            sse_buf.append(esc_txt);
                            sse_buf.append("\"},\"finish_reason\":null}]}\n\n", 28);
                        } else {
                            std::vector<TokenLogprobStep> drained;
                            {
                                std::lock_guard<std::mutex> llk(lp_mu);
                                drained.swap(pending_lps);
                            }
                            const std::string lp_json = drained.empty()
                                ? std::string("null")
                                : format_chat_logprobs_obj_json(drained);
                            sse_buf.reserve(sse_chunk_prefix.size() + flen + esc_txt.size() + lp_json.size() + 48);
                            sse_buf.append(sse_chunk_prefix);
                            sse_buf.append(field, flen);
                            sse_buf.append("\":\"", 3);
                            sse_buf.append(esc_txt);
                            sse_buf.append("\"},\"logprobs\":", 14);
                            sse_buf.append(lp_json);
                            sse_buf.append(",\"finish_reason\":null}]}\n\n", 26);
                        }
                        if (!send_all(s, sse_buf)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto emit_thinking = [&](const std::string& txt) -> bool {
                        return emit_delta_field("reasoning_content", txt);
                    };
                    auto emit_content = [&](const std::string& txt) -> bool {
                        return emit_delta_field("content", txt);
                    };
                    auto on_think_end = []() -> bool { return true; };

                    detail::StreamTagSplitter splitter(*tmpl, req.enable_thinking);
                    detail::StopStringFilter stop_filter(req.stop);
                    auto emit_filtered = [&](const std::string& safe_chunk) -> bool {
                        if (!ensure_sse_started()) return false;
                        return splitter.push(safe_chunk, emit_thinking, on_think_end, emit_content);
                    };
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        if (!stop_filter.push(piece, emit_filtered)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int pos) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        if (!ensure_sse_started()) return false;
                        const std::string hb = ": queued pos=" + std::to_string(pos) + "\n\n";
                        if (!send_all(s, hb) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            const std::string err_json = format_ingress_error_json(out);
                            if (!sse_started) send_json_retry(s, code, http_status_text(code), err_json, out.retry_after_s);
                            else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    if (!stop_filter.flush(emit_filtered)) return;
                    if (!ensure_sse_started()) return;
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    std::string final_finish = st.finish_reason;
                    std::vector<ToolCallSpec> calls;
                    if (splitter.finish(emit_thinking, emit_content, calls)) {
                        for (size_t ci = 0; ci < calls.size(); ++ci) {
                            const auto& tc = calls[ci];
                            std::string cid = tc.id.empty() ? ("call_phylotic_" + std::to_string(ci)) : tc.id;
                            std::ostringstream tco;
                            tco << "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\""
                                << cur_esc_model_id << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":"
                                << ci << ",\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments_json)
                                << "\"}}]},\"finish_reason\":null}]}\n\n";
                            send_all(s, tco.str());
                        }
                        final_finish = "tool_calls";
                    }
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\""
                        << cur_esc_model_id << "\",\"choices\":[{\"index\":0,\"delta\":{}";
                    if (req.logprobs) {
                        std::vector<TokenLogprobStep> rem_lps;
                        {
                            std::lock_guard<std::mutex> llk(lp_mu);
                            rem_lps.swap(pending_lps);
                        }
                        fin << ",\"logprobs\":"
                            << (rem_lps.empty() ? std::string("null") : format_chat_logprobs_obj_json(rem_lps));
                    }
                    fin << ",\"finish_reason\":\""
                        << json_escape(final_finish) << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}}}\n\ndata: [DONE]\n\n";
                    send_all(s, fin.str());
                } else {
                    std::string full;
                    int64_t last_probe_us = now_us();
                    detail::StopStringFilter stop_filter(req.stop);
                    auto append_safe = [&](const std::string& safe_chunk) -> bool {
                        full += safe_chunk;
                        return true;
                    };
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        const int64_t t_now = now_us();
                        if ((t_now - last_probe_us) >= 50000) {
                            last_probe_us = t_now;
                            if (is_socket_disconnected(s)) {
                                progress.cancelled.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        if (!stop_filter.push(piece, append_safe)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int /*pos*/) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            send_json_retry(s, code, http_status_text(code), format_ingress_error_json(out), out.retry_after_s);
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    (void)stop_filter.flush(append_safe);
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    const std::string timings_json = format_timings_json(st);
                    auto split = detail::split_non_stream_output(*tmpl, req.enable_thinking, full, st.finish_reason);
                    std::string final_finish = split.tool_calls.empty() ? st.finish_reason : "tool_calls";
                    const bool include_reasoning_field = tmpl->tags().supports_thinking || !split.reasoning.empty();
                    std::ostringstream oss;
                    oss << "{\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion\",\"model\":\"" << cur_esc_model_id
                        << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(split.content) << "\"";
                    if (include_reasoning_field) {
                        oss << ",\"reasoning_content\":\"" << json_escape(split.reasoning) << "\"";
                    }
                    if (!split.tool_calls.empty()) {
                        oss << ",\"tool_calls\":[";
                        for (size_t ci = 0; ci < split.tool_calls.size(); ++ci) {
                            if (ci > 0) oss << ",";
                            const auto& tc = split.tool_calls[ci];
                            std::string cid = tc.id.empty() ? ("call_phylotic_" + std::to_string(ci)) : tc.id;
                            oss << "{\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}";
                        }
                        oss << "]";
                    }
                    oss << "}";
                    if (req.logprobs) {
                        oss << ",\"logprobs\":" << format_chat_logprobs_obj_json(st.token_logprobs);
                    }
                    oss << ",\"finish_reason\":\"" << json_escape(final_finish)
                        << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}},\"timings\":" << timings_json << "}";
                    send_json(s, 200, "OK", oss.str());
                }
            } catch (const std::invalid_argument& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
            } catch (const std::out_of_range& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "data: " + err_json + "\n\ndata: [DONE]\n\n");
            } catch (const std::exception& e) {
                if (!sse_started) send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "data: {\"error\":\"" + json_escape(e.what()) + "\"}\n\ndata: [DONE]\n\n");
            }
            return;
        }
        if (req_line.rfind("POST /v1/messages", 0) == 0) {
            if (switching_.load(std::memory_order_acquire)) {
                send_json_retry(s, 503, "Service Unavailable",
                                "{\"error\":\"Model switch in progress; retry once ready\"}", 2);
                return;
            }
            // Native Anthropic Messages API (Claude Code compatible: thinking + text + tool_use SSE & JSON!)
            std::string cur_model_id, cur_esc_model_id;
            std::shared_ptr<const IChatTemplate> tmpl;
            bool cur_supports_vision = false;
            {
                std::lock_guard<std::mutex> mlk(meta_mu_);
                cur_model_id = model_id_;
                cur_esc_model_id = escaped_model_id_;
                tmpl = chat_template_;
                cur_supports_vision = active_meta_.capabilities.supports_vision;
            }
            GenerateRequest req;
            std::string parse_err;
            if (!parse_request_json_checked(body, cur_model_id, req, parse_err)) {
                const std::string err_msg = parse_err.empty() ? "Invalid JSON request body" : parse_err;
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"" + json_escape(err_msg) + "\"}}");
                return;
            }
            if (!req.images.empty() && !cur_supports_vision) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":{\"code\":\"vision_not_supported\",\"message\":\"Image inputs are not supported by the active model/runner (supports_vision=false)\"}}");
                return;
            }
            if (req.response_format.active() && !response_format_supported_.load(std::memory_order_acquire)) {
                send_json(s, 400, "Bad Request",
                          "{\"error\":\"response_format is not yet enabled for the active runner\"}");
                return;
            }
            RequestProgress progress;
            IBatchIngress* ing = batch_ingress_.load(std::memory_order_acquire);
            bool sse_started = false;
            auto ensure_sse_started = [&]() -> bool {
                if (sse_started) return true;
                if (!send_sse_headers(s)) {
                    progress.cancelled.store(true, std::memory_order_release);
                    return false;
                }
                sse_started = true;
                return true;
            };
            try {
                if (req.stream) {
                    bool sent_msg_start = false;
                    int next_block_idx = 0;
                    int open_block_idx = -1;
                    int open_block_kind = 0; // 0=none, 1=thinking, 2=text

                    auto resolve_live_prompt_cache = [&]() -> std::pair<int, int> {
                        if (progress.prefill_noted.load(std::memory_order_acquire)) {
                            return {
                                progress.prompt_n.load(std::memory_order_acquire),
                                progress.cache_n.load(std::memory_order_acquire)
                            };
                        }
                        if (ing == nullptr) {
                            return {
                                live_prompt_n_.load(std::memory_order_relaxed),
                                live_cache_n_.load(std::memory_order_relaxed)
                            };
                        }
                        return {0, 0};
                    };

                    auto ensure_message_start = [&](int prompt_n, int cache_n) -> bool {
                        if (sent_msg_start) return true;
                        if (!ensure_sse_started()) return false;
                        sent_msg_start = true;
                        const int uncached_in = (std::max)(0, prompt_n - cache_n);
                        std::ostringstream ms;
                        ms << "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_phylotic\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                           << cur_esc_model_id
                           << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                           << uncached_in << ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":"
                           << cache_n << ",\"output_tokens\":0}}}\n\n";
                        if (!send_all(s, ms.str())) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto close_open_block = [&]() -> bool {
                        if (open_block_idx < 0) return true;
                        std::string ev = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                            std::to_string(open_block_idx) + "}\n\n";
                        open_block_idx = -1;
                        open_block_kind = 0;
                        if (!send_all(s, ev)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    std::string anth_ev_buf;
                    anth_ev_buf.reserve(256);
                    auto emit_thinking = [&](const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        const auto pc = resolve_live_prompt_cache();
                        if (!ensure_message_start(pc.first, pc.second)) return false;
                        if (open_block_kind != 1) {
                            if (!close_open_block()) return false;
                            open_block_idx = next_block_idx++;
                            open_block_kind = 1;
                            std::string st_ev = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(open_block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                            if (!send_all(s, st_ev)) {
                                progress.cancelled.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        const std::string esc_txt = json_escape(txt);
                        const std::string idx_s = std::to_string(open_block_idx);
                        anth_ev_buf.clear();
                        anth_ev_buf.reserve(112 + idx_s.size() + esc_txt.size());
                        anth_ev_buf.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                        anth_ev_buf.append(idx_s);
                        anth_ev_buf.append(",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"");
                        anth_ev_buf.append(esc_txt);
                        anth_ev_buf.append("\"}}\n\n");
                        if (!send_all(s, anth_ev_buf)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto emit_text = [&](const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        const auto pc = resolve_live_prompt_cache();
                        if (!ensure_message_start(pc.first, pc.second)) return false;
                        if (open_block_kind != 2) {
                            if (!close_open_block()) return false;
                            open_block_idx = next_block_idx++;
                            open_block_kind = 2;
                            std::string st_ev = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(open_block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                            if (!send_all(s, st_ev)) {
                                progress.cancelled.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        const std::string esc_txt = json_escape(txt);
                        const std::string idx_s = std::to_string(open_block_idx);
                        anth_ev_buf.clear();
                        anth_ev_buf.reserve(104 + idx_s.size() + esc_txt.size());
                        anth_ev_buf.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
                        anth_ev_buf.append(idx_s);
                        anth_ev_buf.append(",\"delta\":{\"type\":\"text_delta\",\"text\":\"");
                        anth_ev_buf.append(esc_txt);
                        anth_ev_buf.append("\"}}\n\n");
                        if (!send_all(s, anth_ev_buf)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_think_end = [&]() -> bool {
                        return (open_block_kind == 1) ? close_open_block() : true;
                    };

                    detail::StreamTagSplitter splitter(*tmpl, req.enable_thinking);
                    detail::StopStringFilter stop_filter(req.stop);
                    auto emit_filtered = [&](const std::string& safe_chunk) -> bool {
                        if (!ensure_sse_started()) return false;
                        return splitter.push(safe_chunk, emit_thinking, on_think_end, emit_text);
                    };
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        if (!stop_filter.push(piece, emit_filtered)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int pos) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        if (!ensure_sse_started()) return false;
                        const std::string hb = ": queued pos=" + std::to_string(pos) + "\n\n";
                        if (!send_all(s, hb) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            if (!sse_started) {
                                send_json_retry(s, code, http_status_text(code), format_ingress_error_json(out), out.retry_after_s);
                            } else {
                                const std::string ec = out.error_code.empty() ? "internal_error" : out.error_code;
                                const std::string em = out.error_message.empty() ? ec : out.error_message;
                                send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"" +
                                         json_escape(ec) + "\",\"message\":\"" + json_escape(em) + "\"}}\n\n");
                            }
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    if (!stop_filter.flush(emit_filtered)) return;
                    if (!ensure_sse_started()) return;
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    ensure_message_start(st.prompt_tokens, st.cache_n);
                    std::string stop_reason = (st.finish_reason == "length") ? "max_tokens" : "end_turn";
                    std::vector<ToolCallSpec> calls;
                    if (splitter.finish(emit_thinking, emit_text, calls)) {
                        close_open_block();
                        for (size_t ci = 0; ci < calls.size(); ++ci) {
                            const auto& tc = calls[ci];
                            const int idx = next_block_idx++;
                            const std::string tid = tc.id.empty() ? ("toolu_phylotic_" + std::to_string(ci)) : tc.id;
                            std::string args_str = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
                            std::ostringstream tco;
                            tco << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                                << idx << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" << json_escape(tid)
                                << "\",\"name\":\"" << json_escape(tc.name) << "\",\"input\":{}}}\n\n"
                                << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                                << idx << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\""
                                << json_escape(args_str) << "\"}}\n\n"
                                << "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":"
                                << idx << "}\n\n";
                            send_all(s, tco.str());
                        }
                        stop_reason = "tool_use";
                    }
                    close_open_block();
                    const int uncached_in = (std::max)(0, st.prompt_tokens - st.cache_n);
                    std::ostringstream end;
                    end << "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                        << json_escape(stop_reason) << "\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":"
                        << uncached_in << ",\"cache_read_input_tokens\":" << st.cache_n
                        << ",\"output_tokens\":" << st.completion_tokens << "}}\n\n"
                        << "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    send_all(s, end.str());
                } else {
                    std::string full;
                    int64_t last_probe_us = now_us();
                    detail::StopStringFilter stop_filter(req.stop);
                    auto append_safe = [&](const std::string& safe_chunk) -> bool {
                        full += safe_chunk;
                        return true;
                    };
                    auto on_piece = [&](const std::string& piece) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire)) return false;
                        const int64_t t_now = now_us();
                        if ((t_now - last_probe_us) >= 50000) {
                            last_probe_us = t_now;
                            if (is_socket_disconnected(s)) {
                                progress.cancelled.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        if (!stop_filter.push(piece, append_safe)) {
                            if (stop_filter.matched()) {
                                progress.stop_matched.store(true, std::memory_order_release);
                                return false;
                            }
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };
                    auto on_heartbeat = [&](int /*pos*/) -> bool {
                        if (progress.cancelled.load(std::memory_order_acquire) || is_socket_disconnected(s)) {
                            progress.cancelled.store(true, std::memory_order_release);
                            return false;
                        }
                        return true;
                    };

                    GenerateStats st;
                    if (ing != nullptr) {
                        IngressSubmitOutcome out = run_gen_ingress(ing, req, progress, on_piece, on_heartbeat);
                        if (out.reject != IngressRejectKind::kNone) {
                            if (out.reject == IngressRejectKind::kCancelled499) return;
                            const int code = (out.http_status > 0) ? out.http_status : 500;
                            send_json_retry(s, code, http_status_text(code), format_ingress_error_json(out), out.retry_after_s);
                            return;
                        }
                        st = std::move(out.stats);
                    } else {
                        st = run_gen_tracked(req, on_piece);
                    }
                    if (progress.cancelled.load(std::memory_order_acquire)) return;
                    (void)stop_filter.flush(append_safe);
                    if (stop_filter.matched()) st.finish_reason = "stop";

                    auto split = detail::split_non_stream_output(*tmpl, req.enable_thinking, full, st.finish_reason);
                    std::string stop_reason = !split.tool_calls.empty()
                        ? "tool_use"
                        : ((st.finish_reason == "length") ? "max_tokens" : "end_turn");
                    const int uncached_in = (std::max)(0, st.prompt_tokens - st.cache_n);
                    std::ostringstream oss;
                    oss << "{\"id\":\"msg_phylotic\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                        << cur_esc_model_id << "\",\"content\":[";
                    bool first_blk = true;
                    if (!split.reasoning.empty()) {
                        oss << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(split.reasoning) << "\"}";
                        first_blk = false;
                    }
                    if (!split.content.empty()) {
                        if (!first_blk) oss << ",";
                        oss << "{\"type\":\"text\",\"text\":\"" << json_escape(split.content) << "\"}";
                        first_blk = false;
                    }
                    for (size_t ci = 0; ci < split.tool_calls.size(); ++ci) {
                        if (!first_blk) oss << ",";
                        first_blk = false;
                        const auto& tc = split.tool_calls[ci];
                        const std::string tid = tc.id.empty() ? ("toolu_phylotic_" + std::to_string(ci)) : tc.id;
                        std::string input_obj = "{}";
                        JsonVal iv;
                        if (!tc.arguments_json.empty() && parse_json_root_public(tc.arguments_json, iv) &&
                            iv.kind == JsonVal::JObj) {
                            input_obj = json_val_to_string(iv);
                        }
                        oss << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tid) << "\",\"name\":\""
                            << json_escape(tc.name) << "\",\"input\":" << input_obj << "}";
                    }
                    oss << "],\"stop_reason\":\"" << json_escape(stop_reason)
                        << "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" << uncached_in
                        << ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":" << st.cache_n
                        << ",\"output_tokens\":" << st.completion_tokens << "}}";
                    send_json(s, 200, "OK", oss.str());
                }
            } catch (const std::invalid_argument& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"" +
                                 std::string(code) + "\",\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            } catch (const std::out_of_range& e) {
                const char* code = classify_bad_request_code(e.what());
                const std::string err_json = "{\"error\":{\"code\":\"" + std::string(code) +
                                             "\",\"message\":\"" + json_escape(e.what()) + "\"}}";
                if (!sse_started) send_json(s, 400, "Bad Request", err_json);
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"" +
                                 std::string(code) + "\",\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            } catch (const std::exception& e) {
                if (!sse_started) send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            }
            return;
        }
        send_json(s, 404, "Not Found", "{\"error\":\"not_found\"}");
    }
};

} // namespace optc
