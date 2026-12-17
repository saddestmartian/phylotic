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
#pragma comment(lib, "ws2_32.lib")
using optc_sock_t = SOCKET;
static inline void optc_close_sock(optc_sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using optc_sock_t = int;
static constexpr optc_sock_t INVALID_SOCKET = -1;
static inline void optc_close_sock(optc_sock_t s) { close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include "dashboard_html.hpp"
#include <thread>
#include <vector>

namespace optc {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json = "{}";
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCallSpec> tool_calls;
};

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
    bool stream = false;
    std::vector<std::string> stop;
    std::string model = "Qwen4-35B-A3B-MDD";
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
};

using TokenCallback = std::function<bool(const std::string& text_piece)>;
using GenerateFn = std::function<GenerateStats(const GenerateRequest&, TokenCallback)>;

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 sequences; replace any malformed/truncated bytes with U+FFFD
        size_t seq_len = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0) == 0x80) {
                cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
                if (cp >= 0x80) seq_len = 2;
            }
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
                if (cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) seq_len = 3;
            }
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                cp = ((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
                if (cp >= 0x10000 && cp <= 0x10FFFF) seq_len = 4;
            }
        }
        if (seq_len > 0) {
            out.append(s, i, seq_len);
            i += seq_len;
        } else {
            out += "\xEF\xBF\xBD"; // UTF-8 U+FFFD replacement char
            ++i;
        }
    }
    return out;
}

inline std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

inline std::string format_qwen4_tool_call_xml(const ToolCallSpec& tc);
inline bool parse_qwen4_tool_calls(const std::string& text, std::string& clean_text, std::vector<ToolCallSpec>& out_calls);

inline std::string format_qwen4_chat_prompt(
    const std::vector<ChatMessage>& msgs,
    bool enable_thinking = true,
    const std::vector<std::string>& tools_json = {})
{
    std::string merged_sys;
    size_t start_idx = 0;
    while (start_idx < msgs.size() && (msgs[start_idx].role == "system" || msgs[start_idx].role == "developer")) {
        if (!msgs[start_idx].content.empty()) {
            if (!merged_sys.empty()) merged_sys += "\n\n";
            merged_sys += msgs[start_idx].content;
        }
        ++start_idx;
    }

    std::string p;
    if (!tools_json.empty()) {
        p += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& tj : tools_json) {
            p += "\n";
            p += tj;
        }
        p += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
             "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
             "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
             "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
             "- Required parameters MUST be specified\n"
             "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
             "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
             "</IMPORTANT>";
        if (!merged_sys.empty()) {
            p += "\n\n";
            p += merged_sys;
        }
        p += "<|im_end|>\n";
    } else if (!merged_sys.empty()) {
        p += "<|im_start|>system\n" + merged_sys + "<|im_end|>\n";
    }

    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "tool") {
            if (i == start_idx || msgs[i - 1].role != "tool") {
                p += "<|im_start|>user";
            }
            p += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") {
                p += "<|im_end|>\n";
            }
        } else if (m.role == "assistant") {
            p += "<|im_start|>assistant\n";
            if (!m.reasoning_content.empty()) {
                p += "<think>\n" + trim_ascii(m.reasoning_content) + "\n</think>\n\n";
            }
            std::string body = trim_ascii(m.content);
            p += body;
            if (!m.tool_calls.empty()) {
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    if (ti == 0) {
                        if (!body.empty()) p += "\n\n";
                    } else {
                        p += "\n";
                    }
                    p += format_qwen4_tool_call_xml(m.tool_calls[ti]);
                }
            }
            p += "<|im_end|>\n";
        } else {
            const std::string role = (m.role == "developer") ? "system" : m.role;
            p += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }

    if (enable_thinking) {
        p += "<|im_start|>assistant\n<think>\n";
    } else {
        p += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return p;
}

class OptcHttpServer {
public:
    OptcHttpServer(std::string model_id, GenerateFn gen_fn, std::string arch = "qwen4_35b_a3b")
        : model_id_(std::move(model_id)), gen_fn_(std::move(gen_fn)), arch_(std::move(arch)) {}

    void set_health_extra_json(std::string extra_fields) {
        health_extra_json_ = std::move(extra_fields);
    }

    void set_telemetry_extra_cb(std::function<std::string()> cb) {
        telemetry_extra_cb_ = std::move(cb);
    }

    // Lock-free live telemetry hooks called by the inference engine during generation.
    void note_live_prefill(int prompt_n, int cache_n) {
        live_prompt_n_.store(prompt_n, std::memory_order_relaxed);
        live_cache_n_.store(cache_n, std::memory_order_relaxed);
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
        if (listen(listen_sock_, 64) != 0) {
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
        running_.store(true);
        return true;
    }

    int bound_port() const { return bound_port_; }

    void serve_forever() {
        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            optc_sock_t client = accept(listen_sock_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (client == INVALID_SOCKET) {
                if (!running_.load()) break;
                continue;
            }
            // Handle each socket on a lightweight thread so GET / and GET /v1/telemetry
            // stay sub-millisecond responsive during active streaming generation!
            std::thread([this, client]() {
                handle_client(client);
                optc_close_sock(client);
            }).detach();
        }
    }

    void stop() {
        running_.store(false);
        if (listen_sock_ != INVALID_SOCKET) {
            optc_close_sock(listen_sock_);
            listen_sock_ = INVALID_SOCKET;
        }
    }

    static constexpr size_t kMaxBodyBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB DoS cap
    static constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL;
    static constexpr int    kMaxJsonDepth = 64;

    struct JsonVal {
        enum Kind { JNull, JBool, JNum, JStr, JArr, JObj } kind = JNull;
        bool b = false;
        double num = 0.0;
        uint64_t u64 = 0;
        std::string str;
        std::vector<JsonVal> arr;
        std::vector<std::pair<std::string, JsonVal>> obj;

        const JsonVal* get(const char* key) const {
            if (kind != JObj) return nullptr;
            for (const auto& kv : obj) {
                if (kv.first == key) return &kv.second;
            }
            return nullptr;
        }
    };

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

    static bool parse_request_json_checked(const std::string& body, const std::string& def_model, GenerateRequest& req) {
        req = GenerateRequest{};
        req.model = def_model;
        JsonVal root;
        size_t pos = 0;
        if (!parse_json_value(body, pos, root, 0) || root.kind != JsonVal::JObj) {
            return false;
        }
        skip_ws(body, pos);
        if (pos != body.size()) {
            return false;
        }
        if (const auto* m = root.get("model"); m && m->kind == JsonVal::JStr && !m->str.empty()) {
            req.model = m->str;
        }
        if (const auto* st = root.get("stream"); st && st->kind == JsonVal::JBool) {
            req.stream = st->b;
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
        if (const auto* sd = root.get("seed"); sd && sd->kind == JsonVal::JNum) {
            req.seed = sd->u64;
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
        if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->kind == JsonVal::JObj) {
            if (const auto* et = ctk->get("enable_thinking"); et && et->kind == JsonVal::JBool) {
                req.enable_thinking = et->b;
            }
        }
        if (const auto* re = root.get("reasoning_effort"); re && re->kind == JsonVal::JStr && (re->str == "off" || re->str == "none")) {
            req.enable_thinking = false;
        }
        if (const auto* th = root.get("thinking"); th && th->kind == JsonVal::JObj) {
            if (const auto* tp = th->get("type"); tp && tp->kind == JsonVal::JStr) {
                if (tp->str == "disabled") req.enable_thinking = false;
                else if (tp->str == "enabled" || tp->str == "adaptive") req.enable_thinking = true;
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
            std::string sc = flatten_content_blocks(*sys);
            if (!sc.empty()) req.messages.push_back({"system", std::move(sc)});
        }
        // Parse "messages": OpenAI strings/arrays AND Anthropic content blocks (text, thinking, tool_use, tool_result)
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
                    for (const auto& blk : cp->arr) {
                        if (blk.kind == JsonVal::JStr) {
                            text_accum += blk.str;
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
                                tr.content = flatten_content_blocks(*trc);
                            }
                            tool_results.push_back(std::move(tr));
                        } else if (btype.empty() || btype == "text") {
                            if (const auto* tx = blk.get("text"); tx && tx->kind == JsonVal::JStr) {
                                text_accum += tx->str;
                            }
                        }
                    }
                    cm.content = std::move(text_accum);
                    if (!tool_results.empty()) {
                        for (auto& tr : tool_results) req.messages.push_back(std::move(tr));
                        if (!cm.content.empty() || !cm.reasoning_content.empty() || !cm.tool_calls.empty()) {
                            req.messages.push_back(std::move(cm));
                        }
                        continue;
                    }
                } else {
                    cm.content = cp ? flatten_content_blocks(*cp) : "";
                }
                req.messages.push_back(std::move(cm));
            }
        }
        return true;
    }

    static bool parse_json_root_public(const std::string& s, JsonVal& out) {
        size_t pos = 0;
        if (!parse_json_value(s, pos, out, 0)) return false;
        skip_ws(s, pos);
        return pos == s.size();
    }

    static std::string json_val_to_string(const JsonVal& v) {
        switch (v.kind) {
            case JsonVal::JNull: return "null";
            case JsonVal::JBool: return v.b ? "true" : "false";
            case JsonVal::JNum:
                if (!v.str.empty()) return v.str;
                {
                    char nb[64];
                    std::snprintf(nb, sizeof(nb), "%.15g", v.num);
                    return std::string(nb);
                }
            case JsonVal::JStr: return "\"" + json_escape(v.str) + "\"";
            case JsonVal::JArr: {
                std::string out = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i > 0) out += ",";
                    out += json_val_to_string(v.arr[i]);
                }
                out += "]";
                return out;
            }
            case JsonVal::JObj: {
                std::string out = "{";
                for (size_t i = 0; i < v.obj.size(); ++i) {
                    if (i > 0) out += ",";
                    out += "\"" + json_escape(v.obj[i].first) + "\":" + json_val_to_string(v.obj[i].second);
                }
                out += "}";
                return out;
            }
        }
        return "null";
    }

    static GenerateRequest parse_request_json(const std::string& body, const std::string& def_model) {
        GenerateRequest req;
        parse_request_json_checked(body, def_model, req);
        return req;
    }

private:
    std::string model_id_;
    GenerateFn gen_fn_;
    std::string arch_ = "qwen4_35b_a3b";
    optc_sock_t listen_sock_ = INVALID_SOCKET;
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::mutex gen_mu_;
    std::mutex status_mu_;
    std::string last_timings_json_ = "{}";
    std::string health_extra_json_;
    std::function<std::string()> telemetry_extra_cb_;

    // Live mid-generation & rolling session telemetry (zero GPU sync overhead)
    std::atomic<bool> active_gen_{false};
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
        if (uncached_n > 0 && pp_tps > 0.0) session_pp_tps_.push_back(pp_tps);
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
        rt.dmtp_rounds = st.dmtp_rounds;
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

    std::string build_telemetry_json() {
        const bool is_active = active_gen_.load(std::memory_order_relaxed);
        const int64_t ltok = live_tokens_.load(std::memory_order_relaxed);
        const int64_t lstart = live_start_us_.load(std::memory_order_relaxed);
        const int lprompt = live_prompt_n_.load(std::memory_order_relaxed);
        const int lcache = live_cache_n_.load(std::memory_order_relaxed);
        double live_tps = 0.0;
        if (is_active && ltok > 1 && lstart > 0) {
            const double dt_s = static_cast<double>(now_us() - lstart) * 1e-6;
            if (dt_s > 1e-4) live_tps = static_cast<double>(ltok) / dt_s;
        }
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"engine\":\"phylotic\",\"model_id\":\"" << json_escape(model_id_)
            << "\",\"arch\":\"" << json_escape(arch_) << "\",\"sm\":\"sm_120a\"";
        if (!health_extra_json_.empty()) oss << "," << health_extra_json_;
        if (telemetry_extra_cb_) {
            std::string ex = telemetry_extra_cb_();
            if (!ex.empty()) oss << "," << ex;
        }
        std::lock_guard<std::mutex> lk(status_mu_);
        oss << ",\"active_generation\":" << (is_active ? "true" : "false")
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
        oss << "]}";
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
            st.dmtp_rounds, st.sam_rounds, st.t1_tail_rounds);
        return std::string(buf);
    }

    static bool send_all(optc_sock_t s, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            int n = send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0);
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

    static bool send_sse_headers(optc_sock_t s) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        return send_all(s, hdr);
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    static void append_utf8_cp(uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    static void skip_ws(const std::string& s, size_t& pos) {
        while (pos < s.size()) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static bool parse_json_str(const std::string& body, size_t& pos, std::string& out) {
        if (pos >= body.size() || body[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < body.size()) {
            char c = body[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < body.size()) {
                char e = body[pos++];
                if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == '"') out.push_back('"');
                else if (e == '\\') out.push_back('\\');
                else if (e == '/') out.push_back('/');
                else if (e == 'u' && pos + 4 <= body.size()) {
                    int h0 = hex_val(body[pos]), h1 = hex_val(body[pos+1]), h2 = hex_val(body[pos+2]), h3 = hex_val(body[pos+3]);
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        uint32_t cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        pos += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= body.size() && body[pos] == '\\' && body[pos+1] == 'u') {
                            int l0 = hex_val(body[pos+2]), l1 = hex_val(body[pos+3]), l2 = hex_val(body[pos+4]), l3 = hex_val(body[pos+5]);
                            if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                                uint32_t lo = static_cast<uint32_t>((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    pos += 6;
                                }
                            }
                        }
                        append_utf8_cp(cp, out);
                    }
                } else out.push_back(e);
            } else out.push_back(c);
        }
        return false;
    }

    static bool parse_json_value(const std::string& s, size_t& pos, JsonVal& out, int depth) {
        if (depth > kMaxJsonDepth) return false;
        skip_ws(s, pos);
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            out.kind = JsonVal::JStr;
            return parse_json_str(s, pos, out.str);
        }
        if (c == '{') {
            out.kind = JsonVal::JObj;
            out.obj.clear();
            ++pos;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            while (pos < s.size()) {
                skip_ws(s, pos);
                std::string key;
                if (!parse_json_str(s, pos, key)) return false;
                skip_ws(s, pos);
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                JsonVal val;
                if (!parse_json_value(s, pos, val, depth + 1)) return false;
                out.obj.emplace_back(std::move(key), std::move(val));
                skip_ws(s, pos);
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.kind = JsonVal::JArr;
            out.arr.clear();
            ++pos;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            while (pos < s.size()) {
                JsonVal elem;
                if (!parse_json_value(s, pos, elem, depth + 1)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws(s, pos);
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(pos, 4, "true") == 0)  { out.kind = JsonVal::JBool; out.b = true;  pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { out.kind = JsonVal::JBool; out.b = false; pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0)  { out.kind = JsonVal::JNull; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.kind = JsonVal::JNum;
            const char* p0 = s.c_str() + pos;
            char* endp = nullptr;
            out.num = std::strtod(p0, &endp);
            if (endp == p0) return false;
            out.str.assign(p0, static_cast<size_t>(endp - p0));
            out.u64 = (c == '-') ? 0ULL : static_cast<uint64_t>(std::strtoull(p0, nullptr, 10));
            pos += static_cast<size_t>(endp - p0);
            return true;
        }
        return false;
    }

    void handle_client(optc_sock_t s) {
#ifdef _WIN32
        DWORD rcv_ms = 30000;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
#else
        timeval tv{30, 0};
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#endif
        std::string raw;
        char buf[4096];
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
                                    send_json(s, 413, "Payload Too Large", "{\"error\":\"Request body exceeds 32 MiB limit\"}");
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
                }
            }
            if (header_end != std::string::npos) {
                if (raw.size() > header_end + 4 + kMaxBodyBytes) {
                    send_json(s, 413, "Payload Too Large", "{\"error\":\"Request body exceeds 32 MiB limit\"}");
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

        if (req_line.rfind("GET / ", 0) == 0 || req_line.rfind("GET /dashboard", 0) == 0) {
            send_html(s, 200, "OK", kPhyloticDashboardHtml);
            return;
        }
        if (req_line.rfind("GET /v1/telemetry", 0) == 0) {
            send_json(s, 200, "OK", build_telemetry_json());
            return;
        }
        if (req_line.rfind("GET /health", 0) == 0) {
            std::string payload = "{\"status\":\"ok\",\"engine\":\"phylotic\",\"arch\":\"" + json_escape(arch_) + "\",\"sm\":\"sm_120a\"";
            if (!health_extra_json_.empty()) {
                payload += ",";
                payload += health_extra_json_;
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
            std::string payload = "{\"status\":\"ok\",\"engine\":\"phylotic\",\"arch\":\"" + json_escape(arch_) + "\",\"sm\":\"sm_120a\"";
            if (!health_extra_json_.empty()) {
                payload += ",";
                payload += health_extra_json_;
            }
            payload += ",\"last_timings\":" + lt + "}";
            send_json(s, 200, "OK", payload);
            return;
        }
        if (req_line.rfind("GET /v1/models", 0) == 0) {
            send_json(s, 200, "OK",
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) + "\",\"object\":\"model\",\"owned_by\":\"phylotic\"}]}");
            return;
        }
        if (req_line.rfind("POST /v1/chat/completions", 0) == 0) {
            GenerateRequest req;
            if (!parse_request_json_checked(body, model_id_, req)) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Invalid JSON request body\"}");
                return;
            }
            bool sse_started = false;
            try {
                if (req.stream) {
                    if (!send_sse_headers(s)) return;
                    sse_started = true;
                    // Stateful SSE splitter: separates <think>...</think> into delta.reasoning_content,
                    // streams visible text into delta.content, and cleanly parses <tool_call>...</tool_call>
                    // into standard OpenAI delta.tool_calls without leaking raw XML tags.
                    bool in_think = req.enable_thinking;
                    bool in_tool_buf = false;
                    bool saw_first_piece = false;
                    std::string pending;
                    std::string tool_raw;
                    auto emit_delta_field = [&](const char* field, const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        std::string chunk = "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                            json_escape(model_id_) + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                            json_escape(txt) + "\"},\"finish_reason\":null}]}\n\n";
                        return send_all(s, chunk);
                    };
                    auto tail_prefix_len = [](const std::string& buf, const char* tag) -> size_t {
                        const size_t tlen = std::strlen(tag);
                        const size_t max_k = (std::min)(buf.size(), tlen - 1);
                        for (size_t k = max_k; k > 0; --k) {
                            if (buf.compare(buf.size() - k, k, tag, k) == 0) return k;
                        }
                        return 0;
                    };
                    auto st = run_gen_tracked(req, [&](const std::string& piece) -> bool {
                        if (in_tool_buf) {
                            tool_raw += piece;
                            return true;
                        }
                        pending += piece;
                        if (!saw_first_piece && req.enable_thinking) {
                            if (pending.size() >= 7) {
                                saw_first_piece = true;
                                if (pending.rfind("<think>", 0) == 0) pending.erase(0, 7);
                            } else if (std::string("<think>").rfind(pending, 0) == 0) {
                                return true; // wait to strip optional leading <think>
                            } else {
                                saw_first_piece = true;
                            }
                        }
                        while (!pending.empty()) {
                            if (in_think) {
                                size_t close_pos = pending.find("</think>");
                                if (close_pos != std::string::npos) {
                                    if (!emit_delta_field("reasoning_content", pending.substr(0, close_pos))) return false;
                                    pending.erase(0, close_pos + 8);
                                    while (!pending.empty() && (pending[0] == '\r' || pending[0] == '\n')) pending.erase(0, 1);
                                    in_think = false;
                                    continue;
                                }
                                size_t keep = tail_prefix_len(pending, "</think>");
                                if (pending.size() > keep) {
                                    if (!emit_delta_field("reasoning_content", pending.substr(0, pending.size() - keep))) return false;
                                    pending.erase(0, pending.size() - keep);
                                }
                                break;
                            } else {
                                size_t tc_pos = pending.find("<tool_call>");
                                if (tc_pos != std::string::npos) {
                                    if (tc_pos > 0) {
                                        if (!emit_delta_field("content", pending.substr(0, tc_pos))) return false;
                                    }
                                    tool_raw = pending.substr(tc_pos);
                                    pending.clear();
                                    in_tool_buf = true;
                                    break;
                                }
                                size_t keep = tail_prefix_len(pending, "<tool_call>");
                                if (pending.size() > keep) {
                                    if (!emit_delta_field("content", pending.substr(0, pending.size() - keep))) return false;
                                    pending.erase(0, pending.size() - keep);
                                }
                                break;
                            }
                        }
                        return true;
                    });
                    if (!pending.empty()) {
                        if (in_think) {
                            emit_delta_field("reasoning_content", pending);
                        } else {
                            emit_delta_field("content", pending);
                        }
                        pending.clear();
                    }
                    std::string final_finish = st.finish_reason;
                    if (in_tool_buf && !tool_raw.empty()) {
                        std::string extra_text;
                        std::vector<ToolCallSpec> calls;
                        if (parse_qwen4_tool_calls(tool_raw, extra_text, calls) && !calls.empty()) {
                            if (!extra_text.empty()) emit_delta_field("content", extra_text);
                            for (size_t ci = 0; ci < calls.size(); ++ci) {
                                const auto& tc = calls[ci];
                                std::string cid = tc.id.empty() ? ("call_phylotic_" + std::to_string(ci)) : tc.id;
                                std::ostringstream tco;
                                tco << "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\""
                                    << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":"
                                    << ci << ",\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                    << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments_json)
                                    << "\"}}]},\"finish_reason\":null}]}\n\n";
                                send_all(s, tco.str());
                            }
                            final_finish = "tool_calls";
                        } else {
                            emit_delta_field("content", tool_raw);
                        }
                    }
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion.chunk\",\"model\":\""
                        << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                        << json_escape(final_finish) << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}}}\n\ndata: [DONE]\n\n";
                    send_all(s, fin.str());
                } else {
                    std::string full;
                    auto st = run_gen_tracked(req, [&](const std::string& piece) -> bool { full += piece; return true; });
                    const std::string timings_json = format_timings_json(st);
                    std::string reasoning;
                    std::string content = full;
                    if (req.enable_thinking) {
                        size_t end_th = full.find("</think>");
                        if (end_th != std::string::npos) {
                            reasoning = full.substr(0, end_th);
                            if (reasoning.rfind("<think>", 0) == 0) reasoning = reasoning.substr(7);
                            content = full.substr(end_th + 8);
                            size_t first_non_nl = content.find_first_not_of("\r\n");
                            if (first_non_nl != std::string::npos) content = content.substr(first_non_nl);
                            else content.clear();
                        } else if (st.finish_reason == "stop") {
                            std::string cleaned = full;
                            if (cleaned.rfind("<think>", 0) == 0) cleaned = cleaned.substr(7);
                            size_t first_non_nl = cleaned.find_first_not_of("\r\n");
                            if (first_non_nl != std::string::npos) cleaned = cleaned.substr(first_non_nl);
                            else cleaned.clear();
                            content = std::move(cleaned);
                            reasoning.clear();
                        } else {
                            reasoning = full;
                            content.clear();
                        }
                    }
                    std::string clean_content = content;
                    std::vector<ToolCallSpec> calls;
                    std::string final_finish = st.finish_reason;
                    if (content.find("<tool_call>") != std::string::npos &&
                        parse_qwen4_tool_calls(content, clean_content, calls) && !calls.empty()) {
                        final_finish = "tool_calls";
                    }
                    std::ostringstream oss;
                    oss << "{\"id\":\"chatcmpl-phylotic\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(model_id_)
                        << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(clean_content)
                        << "\",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
                    if (!calls.empty()) {
                        oss << ",\"tool_calls\":[";
                        for (size_t ci = 0; ci < calls.size(); ++ci) {
                            if (ci > 0) oss << ",";
                            const auto& tc = calls[ci];
                            std::string cid = tc.id.empty() ? ("call_phylotic_" + std::to_string(ci)) : tc.id;
                            oss << "{\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}";
                        }
                        oss << "]";
                    }
                    oss << "},\"finish_reason\":\"" << json_escape(final_finish)
                        << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.completion_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cache_n
                        << "}},\"timings\":" << timings_json << "}";
                    send_json(s, 200, "OK", oss.str());
                }
            } catch (const std::invalid_argument& e) {
                if (!sse_started) send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "data: {\"error\":\"" + json_escape(e.what()) + "\"}\n\ndata: [DONE]\n\n");
            } catch (const std::out_of_range& e) {
                if (!sse_started) send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "data: {\"error\":\"" + json_escape(e.what()) + "\"}\n\ndata: [DONE]\n\n");
            } catch (const std::exception& e) {
                if (!sse_started) send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "data: {\"error\":\"" + json_escape(e.what()) + "\"}\n\ndata: [DONE]\n\n");
            }
            return;
        }
        if (req_line.rfind("POST /v1/messages", 0) == 0) {
            // Native Anthropic Messages API (Claude Code compatible: thinking + text + tool_use SSE & JSON!)
            GenerateRequest req;
            if (!parse_request_json_checked(body, model_id_, req)) {
                send_json(s, 400, "Bad Request", "{\"error\":\"Invalid JSON request body\"}");
                return;
            }
            bool sse_started = false;
            try {
                if (req.stream) {
                    if (!send_sse_headers(s)) return;
                    sse_started = true;
                    bool sent_msg_start = false;
                    int next_block_idx = 0;
                    int open_block_idx = -1;
                    int open_block_kind = 0; // 0=none, 1=thinking, 2=text
                    bool in_think = req.enable_thinking;
                    bool in_tool_buf = false;
                    bool saw_first_piece = false;
                    std::string pending;
                    std::string tool_raw;

                    auto ensure_message_start = [&](int prompt_n, int cache_n) -> bool {
                        if (sent_msg_start) return true;
                        sent_msg_start = true;
                        const int uncached_in = (std::max)(0, prompt_n - cache_n);
                        std::ostringstream ms;
                        ms << "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_phylotic\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                           << json_escape(model_id_)
                           << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                           << uncached_in << ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":"
                           << cache_n << ",\"output_tokens\":0}}}\n\n";
                        return send_all(s, ms.str());
                    };
                    auto close_open_block = [&]() -> bool {
                        if (open_block_idx < 0) return true;
                        std::string ev = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                            std::to_string(open_block_idx) + "}\n\n";
                        open_block_idx = -1;
                        open_block_kind = 0;
                        return send_all(s, ev);
                    };
                    auto emit_thinking = [&](const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        if (!ensure_message_start(live_prompt_n_.load(std::memory_order_relaxed),
                                                  live_cache_n_.load(std::memory_order_relaxed))) return false;
                        if (open_block_kind != 1) {
                            if (!close_open_block()) return false;
                            open_block_idx = next_block_idx++;
                            open_block_kind = 1;
                            std::string st_ev = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(open_block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                            if (!send_all(s, st_ev)) return false;
                        }
                        std::string ev = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(open_block_idx) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" +
                            json_escape(txt) + "\"}}\n\n";
                        return send_all(s, ev);
                    };
                    auto emit_text = [&](const std::string& txt) -> bool {
                        if (txt.empty()) return true;
                        if (!ensure_message_start(live_prompt_n_.load(std::memory_order_relaxed),
                                                  live_cache_n_.load(std::memory_order_relaxed))) return false;
                        if (open_block_kind != 2) {
                            if (!close_open_block()) return false;
                            open_block_idx = next_block_idx++;
                            open_block_kind = 2;
                            std::string st_ev = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(open_block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                            if (!send_all(s, st_ev)) return false;
                        }
                        std::string ev = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(open_block_idx) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                            json_escape(txt) + "\"}}\n\n";
                        return send_all(s, ev);
                    };
                    auto tail_prefix_len = [](const std::string& buf, const char* tag) -> size_t {
                        const size_t tlen = std::strlen(tag);
                        const size_t max_k = (std::min)(buf.size(), tlen - 1);
                        for (size_t k = max_k; k > 0; --k) {
                            if (buf.compare(buf.size() - k, k, tag, k) == 0) return k;
                        }
                        return 0;
                    };

                    auto st = run_gen_tracked(req, [&](const std::string& piece) -> bool {
                        if (in_tool_buf) {
                            tool_raw += piece;
                            return true;
                        }
                        pending += piece;
                        if (!saw_first_piece && req.enable_thinking) {
                            if (pending.size() >= 7) {
                                saw_first_piece = true;
                                if (pending.rfind("<think>", 0) == 0) pending.erase(0, 7);
                            } else if (std::string("<think>").rfind(pending, 0) == 0) {
                                return true;
                            } else {
                                saw_first_piece = true;
                            }
                        }
                        while (!pending.empty()) {
                            if (in_think) {
                                size_t close_pos = pending.find("</think>");
                                if (close_pos != std::string::npos) {
                                    if (!emit_thinking(pending.substr(0, close_pos))) return false;
                                    if (open_block_kind == 1 && !close_open_block()) return false;
                                    pending.erase(0, close_pos + 8);
                                    while (!pending.empty() && (pending[0] == '\r' || pending[0] == '\n')) pending.erase(0, 1);
                                    in_think = false;
                                    continue;
                                }
                                size_t keep = tail_prefix_len(pending, "</think>");
                                if (pending.size() > keep) {
                                    if (!emit_thinking(pending.substr(0, pending.size() - keep))) return false;
                                    pending.erase(0, pending.size() - keep);
                                }
                                break;
                            } else {
                                size_t tc_pos = pending.find("<tool_call>");
                                if (tc_pos != std::string::npos) {
                                    if (tc_pos > 0) {
                                        if (!emit_text(pending.substr(0, tc_pos))) return false;
                                    }
                                    tool_raw = pending.substr(tc_pos);
                                    pending.clear();
                                    in_tool_buf = true;
                                    break;
                                }
                                size_t keep = tail_prefix_len(pending, "<tool_call>");
                                if (pending.size() > keep) {
                                    if (!emit_text(pending.substr(0, pending.size() - keep))) return false;
                                    pending.erase(0, pending.size() - keep);
                                }
                                break;
                            }
                        }
                        return true;
                    });

                    ensure_message_start(st.prompt_tokens, st.cache_n);
                    if (!pending.empty()) {
                        if (in_think) emit_thinking(pending);
                        else emit_text(pending);
                        pending.clear();
                    }
                    std::string stop_reason = (st.finish_reason == "length") ? "max_tokens" : "end_turn";
                    if (in_tool_buf && !tool_raw.empty()) {
                        std::string extra_text;
                        std::vector<ToolCallSpec> calls;
                        if (parse_qwen4_tool_calls(tool_raw, extra_text, calls) && !calls.empty()) {
                            if (!extra_text.empty()) emit_text(extra_text);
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
                        } else {
                            emit_text(tool_raw);
                        }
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
                    auto st = run_gen_tracked(req, [&](const std::string& piece) -> bool { full += piece; return true; });
                    std::string reasoning;
                    std::string content = full;
                    if (req.enable_thinking) {
                        size_t end_th = full.find("</think>");
                        if (end_th != std::string::npos) {
                            reasoning = full.substr(0, end_th);
                            if (reasoning.rfind("<think>", 0) == 0) reasoning = reasoning.substr(7);
                            content = full.substr(end_th + 8);
                            size_t first_non_nl = content.find_first_not_of("\r\n");
                            if (first_non_nl != std::string::npos) content = content.substr(first_non_nl);
                            else content.clear();
                        } else if (st.finish_reason == "stop") {
                            std::string cleaned = full;
                            if (cleaned.rfind("<think>", 0) == 0) cleaned = cleaned.substr(7);
                            size_t first_non_nl = cleaned.find_first_not_of("\r\n");
                            if (first_non_nl != std::string::npos) cleaned = cleaned.substr(first_non_nl);
                            else cleaned.clear();
                            content = std::move(cleaned);
                            reasoning.clear();
                        } else {
                            reasoning = full;
                            content.clear();
                        }
                    }
                    std::string clean_content = content;
                    std::vector<ToolCallSpec> calls;
                    std::string stop_reason = (st.finish_reason == "length") ? "max_tokens" : "end_turn";
                    if (content.find("<tool_call>") != std::string::npos &&
                        parse_qwen4_tool_calls(content, clean_content, calls) && !calls.empty()) {
                        stop_reason = "tool_use";
                    }
                    const int uncached_in = (std::max)(0, st.prompt_tokens - st.cache_n);
                    std::ostringstream oss;
                    oss << "{\"id\":\"msg_phylotic\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                        << json_escape(model_id_) << "\",\"content\":[";
                    bool first_blk = true;
                    if (!reasoning.empty()) {
                        oss << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(reasoning) << "\"}";
                        first_blk = false;
                    }
                    if (!clean_content.empty()) {
                        if (!first_blk) oss << ",";
                        oss << "{\"type\":\"text\",\"text\":\"" << json_escape(clean_content) << "\"}";
                        first_blk = false;
                    }
                    for (size_t ci = 0; ci < calls.size(); ++ci) {
                        if (!first_blk) oss << ",";
                        first_blk = false;
                        const auto& tc = calls[ci];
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
                if (!sse_started) send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            } catch (const std::out_of_range& e) {
                if (!sse_started) send_json(s, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            } catch (const std::exception& e) {
                if (!sse_started) send_json(s, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                else send_all(s, "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\n");
            }
            return;
        }
        send_json(s, 404, "Not Found", "{\"error\":\"not_found\"}");
    }
};

inline std::string format_qwen4_tool_call_xml(const ToolCallSpec& tc) {
    std::string out = "<tool_call>\n<function=" + tc.name + ">\n";
    OptcHttpServer::JsonVal args_v;
    if (!tc.arguments_json.empty() && OptcHttpServer::parse_json_root_public(tc.arguments_json, args_v) &&
        args_v.kind == OptcHttpServer::JsonVal::JObj) {
        for (const auto& kv : args_v.obj) {
            out += "<parameter=" + kv.first + ">\n";
            if (kv.second.kind == OptcHttpServer::JsonVal::JStr) {
                out += kv.second.str;
            } else {
                out += OptcHttpServer::json_val_to_string(kv.second);
            }
            out += "\n</parameter>\n";
        }
    }
    out += "</function>\n</tool_call>";
    return out;
}

inline bool parse_qwen4_tool_calls(const std::string& text, std::string& clean_text, std::vector<ToolCallSpec>& out_calls) {
    out_calls.clear();
    clean_text.clear();
    size_t pos = 0;
    const std::string open_tag = "<tool_call>";
    const std::string close_tag = "</tool_call>";
    while (pos < text.size()) {
        size_t s = text.find(open_tag, pos);
        if (s == std::string::npos) {
            clean_text += text.substr(pos);
            break;
        }
        clean_text += text.substr(pos, s - pos);
        size_t body_start = s + open_tag.size();
        size_t e = text.find(close_tag, body_start);
        std::string inner = (e == std::string::npos) ? text.substr(body_start) : text.substr(body_start, e - body_start);
        std::string trimmed = trim_ascii(inner);

        ToolCallSpec tc;
        bool parsed_one = false;

        // Primary Qwen4 native XML form: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
        size_t fn_pos = trimmed.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_gt = trimmed.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                tc.name = trim_ascii(trimmed.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
                size_t fn_end = trimmed.find("</function>", fn_gt + 1);
                std::string params_str = (fn_end == std::string::npos)
                    ? trimmed.substr(fn_gt + 1)
                    : trimmed.substr(fn_gt + 1, fn_end - (fn_gt + 1));
                std::ostringstream aj;
                aj << "{";
                bool first_p = true;
                size_t pcur = 0;
                while (pcur < params_str.size()) {
                    size_t ps = params_str.find("<parameter=", pcur);
                    if (ps == std::string::npos) break;
                    size_t pgt = params_str.find('>', ps + 11);
                    if (pgt == std::string::npos) break;
                    std::string pkey = trim_ascii(params_str.substr(ps + 11, pgt - (ps + 11)));
                    size_t pe = params_str.find("</parameter>", pgt + 1);
                    std::string pval = (pe == std::string::npos)
                        ? params_str.substr(pgt + 1)
                        : params_str.substr(pgt + 1, pe - (pgt + 1));
                    // Strip single leading/trailing newline added by template around parameter value
                    if (!pval.empty() && pval.front() == '\r') pval.erase(0, 1);
                    if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                    if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                    if (!pval.empty() && pval.back() == '\r') pval.pop_back();
                    if (!first_p) aj << ",";
                    first_p = false;
                    aj << "\"" << json_escape(pkey) << "\":";
                    // Preserve native JSON booleans/numbers/arrays/objects when exact JSON; otherwise quote as string
                    OptcHttpServer::JsonVal pv;
                    std::string ptrim = trim_ascii(pval);
                    if (!ptrim.empty() &&
                        (ptrim == "true" || ptrim == "false" || ptrim == "null" ||
                         ptrim[0] == '{' || ptrim[0] == '[' || ptrim[0] == '-' ||
                         (ptrim[0] >= '0' && ptrim[0] <= '9')) &&
                        OptcHttpServer::parse_json_root_public(ptrim, pv) &&
                        pv.kind != OptcHttpServer::JsonVal::JStr) {
                        aj << OptcHttpServer::json_val_to_string(pv);
                    } else {
                        aj << "\"" << json_escape(pval) << "\"";
                    }
                    pcur = (pe == std::string::npos) ? params_str.size() : (pe + 12);
                }
                aj << "}";
                tc.arguments_json = aj.str();
                parsed_one = !tc.name.empty();
            }
        } else if (!trimmed.empty() && trimmed.front() == '{') {
            // Fallback JSON form: {"name": "...", "arguments": {...}}
            OptcHttpServer::JsonVal jv;
            if (OptcHttpServer::parse_json_root_public(trimmed, jv) && jv.kind == OptcHttpServer::JsonVal::JObj) {
                const auto* nm = jv.get("name");
                const auto* ar = jv.get("arguments");
                if (nm && nm->kind == OptcHttpServer::JsonVal::JStr && !nm->str.empty()) {
                    tc.name = nm->str;
                    if (ar && ar->kind == OptcHttpServer::JsonVal::JObj) tc.arguments_json = OptcHttpServer::json_val_to_string(*ar);
                    else if (ar && ar->kind == OptcHttpServer::JsonVal::JStr) tc.arguments_json = ar->str;
                    else tc.arguments_json = "{}";
                    parsed_one = true;
                }
            }
        }

        if (parsed_one) {
            out_calls.push_back(std::move(tc));
        } else {
            clean_text += (e == std::string::npos) ? text.substr(s) : text.substr(s, (e + close_tag.size()) - s);
        }
        pos = (e == std::string::npos) ? text.size() : (e + close_tag.size());
    }
    clean_text = trim_ascii(clean_text);
    return !out_calls.empty();
}

} // namespace optc
