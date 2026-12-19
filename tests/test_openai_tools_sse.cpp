#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include "optc/http_server.hpp"

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

static std::string http_request_loopback(int port, const std::string& raw_req) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        int n = send(cs, raw_req.data() + sent, static_cast<int>(raw_req.size() - sent), 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    int n;
    while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
    optc_close_sock(cs);
    return resp;
}

static std::string http_body_only(const std::string& resp) {
    size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

// Custom test template: supports_thinking=true with configurable think_open/think_close and EMPTY tool_open!
class CustomThinkingOnlyTemplate final : public optc::IChatTemplate {
public:
    CustomThinkingOnlyTemplate(std::string think_open, std::string think_close) {
        tags_.think_open = std::move(think_open);
        tags_.think_close = std::move(think_close);
        tags_.tool_open = "";
        tags_.tool_close = "";
        tags_.supports_thinking = true;
    }

    const char* name() const noexcept override { return "custom_think_only"; }
    const optc::ChatTemplateTags& tags() const noexcept override { return tags_; }

    std::string format_prompt(
        const std::vector<optc::ChatMessage>& msgs,
        bool /*enable_thinking*/,
        const std::vector<std::string>& /*tools_json*/) const override
    {
        std::string out;
        for (const auto& m : msgs) out += m.role + ": " + m.content + "\n";
        return out + "assistant: ";
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<optc::ToolCallSpec>& out_calls) const override
    {
        out_calls.clear();
        clean_text = text;
        return false;
    }

    std::string format_tool_call(const optc::ToolCallSpec&) const override { return ""; }

private:
    optc::ChatTemplateTags tags_;
};

int main() {
    using namespace optc;

    // 1. max_completion_tokens + default 8192 + developer role + tools parsing
    {
        std::string body = R"({
            "model": "Qwen4-35B-A3B-MDD",
            "max_completion_tokens": 32768,
            "stream": true,
            "tools": [
                {"type":"function","function":{"name":"read","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}}
            ],
            "messages": [
                {"role":"developer","content":"You are a coding assistant."},
                {"role":"user","content":"Read README.md"},
                {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"README.md\",\"limit\":50}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"# Phylotic"}
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.max_tokens == 32768);
        CHECK(!req.has_temperature);
        CHECK(req.temperature > 0.69f && req.temperature < 0.71f);
        CHECK(req.tools_json.size() == 1);
        CHECK(req.messages.size() == 4);
        CHECK(req.messages[0].role == "system");
        CHECK(req.messages[2].tool_calls.size() == 1);
        CHECK(req.messages[2].tool_calls[0].name == "read");

        std::string prompt = format_qwen4_chat_prompt(req.messages, true, req.tools_json);
        CHECK(prompt.find("# Tools\n\nYou have access to the following functions:\n\n<tools>") != std::string::npos);
        CHECK(prompt.find("\"name\":\"read\"") != std::string::npos);
        CHECK(prompt.find("<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
        CHECK(prompt.find("<|im_start|>user\n<tool_response>\n# Phylotic\n</tool_response><|im_end|>\n") != std::string::npos);
    }

    // 2. Omitted max_tokens defaults to 8192 (never 256!)
    {
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(R"({"temperature":0.0,"repetition_penalty":1.08,"messages":[{"role":"user","content":"hi"}]})", "def", req));
        CHECK(req.max_tokens == 8192);
        CHECK(req.has_temperature && req.temperature == 0.0f);
        CHECK(req.has_repetition_penalty && req.repetition_penalty > 1.07f && req.repetition_penalty < 1.09f);
    }

    // 3. Parse Qwen4 native XML tool_call -> OpenAI JSON arguments
    {
        std::string raw = "Let me check.\n<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.cu\n</parameter>\n<parameter=line>\n42\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n</function>\n</tool_call>";
        std::string clean;
        std::vector<ToolCallSpec> calls;
        CHECK(parse_qwen4_tool_calls(raw, clean, calls));
        CHECK(clean == "Let me check.");
        CHECK(calls.size() == 1);
        CHECK(calls[0].name == "edit");
        CHECK(calls[0].arguments_json == R"({"path":"src/main.cu","line":42,"dry_run":false})");
    }

    // 4. Live loopback SSE streaming test: reasoning_content + content + tool_calls + usage!
    {
        OptcHttpServer srv("Qwen4-35B-A3B-MDD", [](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            CHECK(req.max_tokens == 16384);
            const char* pieces[] = {
                "Need ", "to read", "</th", "ink>\n\n", "Checking ", "now.<tool_", "call>\n<function=read>\n",
                "<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
            };
            for (const char* p : pieces) cb(p);
            GenerateStats st;
            st.prompt_tokens = 1234;
            st.cache_n = 1000;
            st.completion_tokens = 42;
            st.prefill_ms = 5.2;
            st.decode_ms = 40.0;
            st.finish_reason = "stop";
            return st;
        });
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_completion_tokens":16384,"stream":true,"messages":[{"role":"user","content":"go"}]})";
        std::string http = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                           std::to_string(b.size()) + "\r\n\r\n" + b;
        send(cs, http.data(), static_cast<int>(http.size()), 0);
        std::string resp;
        char buf[4096];
        int n;
        while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
        optc_close_sock(cs);
        srv.stop();
        th.join();

        CHECK(resp.find("\"reasoning_content\":\"Need \"") != std::string::npos);
        CHECK(resp.find("\"content\":\"Checking \"") != std::string::npos);
        CHECK(resp.find("\"tool_calls\":[{\"index\":0") != std::string::npos);
        CHECK(resp.find("\"name\":\"read\"") != std::string::npos);
        CHECK(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(resp.find("\"completion_tokens\":42") != std::string::npos);
        CHECK(resp.find("\"cached_tokens\":1000") != std::string::npos);
        CHECK(resp.find("data: [DONE]") != std::string::npos);
    }

    // 5. Anthropic request parsing: input_schema tools, thinking config, content-block history (thinking + text + tool_use + tool_result)
    {
        std::string body = R"({
            "model": "Qwen4-35B-A3B-MDD",
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
            "stop_sequences": ["DONE_HERE"],
            "system": [{"type":"text","text":"You are Claude Code."}],
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file from disk",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                        "required": ["path"]
                    }
                }
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Inspect pyproject.toml"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "I should call Read on pyproject.toml."},
                        {"type": "text", "text": "Reading pyproject.toml now."},
                        {"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"path": "pyproject.toml", "limit": 40}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "name = \"phylotic\""}]},
                        {"type": "tool_result", "tool_use_id": "toolu_02", "content": "ok"},
                        {"type": "text", "text": "Summarize what you found."}
                    ]
                }
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "Qwen4-35B-A3B-MDD", req));
        CHECK(req.enable_thinking == false);
        CHECK(req.stop.size() == 1 && req.stop[0] == "DONE_HERE");
        CHECK(req.tools_json.size() == 1);
        CHECK(req.tools_json[0].find("\"type\":\"function\"") != std::string::npos);
        CHECK(req.tools_json[0].find("\"function\":{\"name\":\"Read\"") != std::string::npos);
        CHECK(req.tools_json[0].find("\"parameters\":{") != std::string::npos);
        CHECK(req.tools_json[0].find("input_schema") == std::string::npos);

        // system + user + assistant + tool(1) + tool(2) + user(trailing text) = 6 messages
        CHECK(req.messages.size() == 6);
        CHECK(req.messages[0].role == "system" && req.messages[0].content == "You are Claude Code.");
        CHECK(req.messages[1].role == "user" && req.messages[1].content == "Inspect pyproject.toml");
        CHECK(req.messages[2].role == "assistant");
        CHECK(req.messages[2].reasoning_content == "I should call Read on pyproject.toml.");
        CHECK(req.messages[2].content == "Reading pyproject.toml now.");
        CHECK(req.messages[2].tool_calls.size() == 1);
        CHECK(req.messages[2].tool_calls[0].id == "toolu_01");
        CHECK(req.messages[2].tool_calls[0].name == "Read");
        CHECK(req.messages[3].role == "tool" && req.messages[3].tool_call_id == "toolu_01" && req.messages[3].content == "name = \"phylotic\"");
        CHECK(req.messages[4].role == "tool" && req.messages[4].tool_call_id == "toolu_02" && req.messages[4].content == "ok");
        CHECK(req.messages[5].role == "user" && req.messages[5].content == "Summarize what you found.");

        std::string prompt = format_qwen4_chat_prompt(req.messages, req.enable_thinking, req.tools_json);
        CHECK(prompt.find("<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"Read\"") != std::string::npos);
        CHECK(prompt.find("<think>\nI should call Read on pyproject.toml.\n</think>\n\nReading pyproject.toml now.\n\n<tool_call>\n<function=Read>\n<parameter=path>\npyproject.toml\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
        CHECK(prompt.find("<|im_start|>user\n<tool_response>\nname = \"phylotic\"\n</tool_response>\n<tool_response>\nok\n</tool_response><|im_end|>\n") != std::string::npos);
        CHECK(prompt.find("<|im_start|>user\nSummarize what you found.<|im_end|>\n") != std::string::npos);
        CHECK(prompt.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n") == prompt.size() - std::strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Verify tool_result-only user message does NOT emit a spurious empty user message, and thinking enabled works
        std::string body2 = R"({
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}]}
            ]
        })";
        GenerateRequest req2;
        CHECK(OptcHttpServer::parse_request_json_checked(body2, "Qwen4-35B-A3B-MDD", req2));
        CHECK(req2.enable_thinking == true);
        CHECK(req2.messages.size() == 1);
        CHECK(req2.messages[0].role == "tool" && req2.messages[0].content == "42");
    }

    // 6. Live loopback Anthropic /v1/messages SSE streaming + mid-generation live telemetry + DMTP/SAM/agentic cache stats
    {
        std::atomic<bool> hold_gen{true};
        std::atomic<bool> in_gen{false};
        OptcHttpServer* srv_ptr = nullptr;

        OptcHttpServer srv("Qwen4-35B-A3B-MDD", [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            CHECK(req.enable_thinking == true);
            srv_ptr->note_live_prefill(2000, 1800);
            // Emit round 1: 12 exact tokens across 4 UTF-8 callback pieces -> verify NO double counting!
            srv_ptr->add_live_tokens(12);
            cb("Let me ");
            cb("check</th");
            cb("ink>\n\nI will ");
            cb("read it.<tool_");
            in_gen.store(true, std::memory_order_release);
            while (hold_gen.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            // Emit round 2: 43 more exact tokens (total 55)
            srv_ptr->add_live_tokens(43);
            cb("call>\n<function=Read>\n<parameter=path>\npyproject.toml\n</parameter>\n</function>\n</tool_call>");
            GenerateStats st;
            st.prompt_tokens = 2000;
            st.cache_n = 1800; // 90% cached, cache_n >= 512 -> triggers best_warm_ttft_ms & best_agentic_cache_pct!
            st.completion_tokens = 55;
            st.spec_rounds = 10;
            st.spec_drafted = 150;
            st.spec_accepted = 45;
            st.spec_emitted = 55;
            st.dmtp_rounds = 7;
            st.sam_rounds = 2;
            st.t1_tail_rounds = 1;
            st.prefill_ms = 14.5;
            st.decode_ms = 50.0;
            st.finish_reason = "stop";
            return st;
        });
        srv_ptr = &srv;
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        std::string sse_resp;
        std::thread cli([&]() {
            std::string b = R"({
                "model": "Qwen4-35B-A3B-MDD",
                "max_tokens": 1024,
                "stream": true,
                "thinking": {"type": "enabled"},
                "tools": [{"name":"Read","description":"Read file","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],
                "messages": [{"role":"user","content":"Read pyproject.toml"}]
            })";
            std::string http = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                               std::to_string(b.size()) + "\r\n\r\n" + b;
            sse_resp = http_request_loopback(port, http);
        });

        while (!in_gen.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        // Poll /v1/telemetry mid-generation to verify live_prompt_n, live_cache_n, exact live_tokens (12, not 16!)
        std::string mid_tel = http_body_only(http_request_loopback(port,
            "GET /v1/telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
        OptcHttpServer::JsonVal mid_j;
        CHECK(OptcHttpServer::parse_json_root_public(mid_tel, mid_j));
        CHECK(mid_j.get("active_generation") && mid_j.get("active_generation")->b == true);
        CHECK(mid_j.get("live_prompt_n") && static_cast<int>(mid_j.get("live_prompt_n")->num) == 2000);
        CHECK(mid_j.get("live_cache_n") && static_cast<int>(mid_j.get("live_cache_n")->num) == 1800);
        CHECK(mid_j.get("live_tokens") && static_cast<int>(mid_j.get("live_tokens")->num) == 12);

        hold_gen.store(false, std::memory_order_release);
        cli.join();

        // Verify Anthropic SSE events: message_start -> thinking(0) -> text(1) -> tool_use(2) -> message_delta -> message_stop
        CHECK(sse_resp.find("event: message_start\n") != std::string::npos);
        CHECK(sse_resp.find("\"input_tokens\":200,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":1800") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"thinking_delta\",\"thinking\":\"Let me \"") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"thinking_delta\",\"thinking\":\"check\"") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_stop\",\"index\":0") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"text_delta\",\"text\":\"I will \"") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"text_delta\",\"text\":\"read it.\"") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_stop\",\"index\":1") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_phylotic_0\",\"name\":\"Read\",\"input\":{}}") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"pyproject.toml\\\"}\"") != std::string::npos);
        CHECK(sse_resp.find("\"type\":\"content_block_stop\",\"index\":2") != std::string::npos);
        CHECK(sse_resp.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        CHECK(sse_resp.find("\"usage\":{\"input_tokens\":200,\"cache_read_input_tokens\":1800,\"output_tokens\":55}") != std::string::npos);
        CHECK(sse_resp.find("event: message_stop\n") != std::string::npos);
        CHECK(sse_resp.find("<tool_call>") == std::string::npos);
        CHECK(sse_resp.find("</think>") == std::string::npos);

        // Verify post-generation /v1/telemetry: dmtp_rounds, sam_rounds, t1_tail_rounds, best_agentic_cache_pct, best_warm_ttft_ms
        std::string post_tel = http_body_only(http_request_loopback(port,
            "GET /v1/telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
        OptcHttpServer::JsonVal post_j;
        CHECK(OptcHttpServer::parse_json_root_public(post_tel, post_j));
        CHECK(post_j.get("active_generation") && post_j.get("active_generation")->b == false);
        CHECK(post_j.get("best_agentic_cache_pct") && post_j.get("best_agentic_cache_pct")->num >= 89.9 && post_j.get("best_agentic_cache_pct")->num <= 90.1);
        CHECK(post_j.get("best_warm_ttft_ms") && post_j.get("best_warm_ttft_ms")->num >= 14.4 && post_j.get("best_warm_ttft_ms")->num <= 14.6);
        const auto* lt = post_j.get("last_timings");
        CHECK(lt && lt->kind == OptcHttpServer::JsonVal::JObj);
        CHECK(static_cast<int>(lt->get("dmtp_rounds")->num) == 7);
        CHECK(static_cast<int>(lt->get("sam_rounds")->num) == 2);
        CHECK(static_cast<int>(lt->get("t1_tail_rounds")->num) == 1);
        CHECK(lt->get("ms_per_round") && lt->get("ms_per_round")->num >= 4.9 && lt->get("ms_per_round")->num <= 5.1);
        const auto* hist = post_j.get("history");
        CHECK(hist && hist->kind == OptcHttpServer::JsonVal::JArr && hist->arr.size() == 1);
        CHECK(static_cast<int>(hist->arr[0].get("dmtp_rounds")->num) == 7);
        CHECK(static_cast<int>(hist->arr[0].get("sam_rounds")->num) == 2);
        CHECK(static_cast<int>(hist->arr[0].get("t1_tail_rounds")->num) == 1);

        srv.stop();
        th.join();
    }

    // 7. Live loopback Anthropic /v1/messages non-streaming JSON (thinking + text + tool_use, end_turn, max_tokens) + SSE thinking->tool_use (no empty text block)
    {
        int call_num = 0;
        OptcHttpServer srv("Qwen4-35B-A3B-MDD", [&](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
            ++call_num;
            GenerateStats st;
            st.prompt_tokens = 1500;
            st.cache_n = 1200;
            st.completion_tokens = 30;
            st.prefill_ms = 8.0;
            st.decode_ms = 25.0;
            st.finish_reason = "stop";
            if (call_num == 1) {
                cb("Plan: call Read.</think>\n\nChecking file.\n<tool_call>\n<function=Read>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>");
            } else if (call_num == 2) {
                cb("All done!");
            } else if (call_num == 3) {
                st.finish_reason = "length";
                cb("Still thinking when budget ran out");
            } else {
                // SSE: thinking directly into tool_call with no visible text between
                cb("Direct tool call.</think>\n\n<tool_call>\n<function=Bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>");
            }
            return st;
        });
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        // 7a. Non-streaming JSON with thinking + text + tool_use
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":false,"messages":[{"role":"user","content":"go"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(resp, j));
            CHECK(j.get("stop_reason")->str == "tool_use");
            const auto* u = j.get("usage");
            CHECK(static_cast<int>(u->get("input_tokens")->num) == 300);
            CHECK(static_cast<int>(u->get("cache_read_input_tokens")->num) == 1200);
            CHECK(static_cast<int>(u->get("output_tokens")->num) == 30);
            const auto* c = j.get("content");
            CHECK(c && c->kind == OptcHttpServer::JsonVal::JArr && c->arr.size() == 3);
            CHECK(c->arr[0].get("type")->str == "thinking" && c->arr[0].get("thinking")->str == "Plan: call Read.");
            CHECK(c->arr[1].get("type")->str == "text" && c->arr[1].get("text")->str == "Checking file.");
            CHECK(c->arr[2].get("type")->str == "tool_use");
            CHECK(c->arr[2].get("id")->str == "toolu_phylotic_0");
            CHECK(c->arr[2].get("name")->str == "Read");
            const auto* inp = c->arr[2].get("input");
            CHECK(inp && inp->kind == OptcHttpServer::JsonVal::JObj);
            CHECK(inp->get("path")->str == "README.md");
            CHECK(static_cast<int>(inp->get("limit")->num) == 10);
        }

        // 7b. Non-streaming JSON with thinking disabled -> end_turn
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":false,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(resp, j));
            CHECK(j.get("stop_reason")->str == "end_turn");
            const auto* c = j.get("content");
            CHECK(c && c->arr.size() == 1);
            CHECK(c->arr[0].get("type")->str == "text" && c->arr[0].get("text")->str == "All done!");
        }

        // 7c. Non-streaming JSON with finish_reason=="length" -> max_tokens
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":30,"stream":false,"messages":[{"role":"user","content":"think"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(resp, j));
            CHECK(j.get("stop_reason")->str == "max_tokens");
            const auto* c = j.get("content");
            CHECK(c && c->arr.size() == 1 && c->arr[0].get("type")->str == "thinking");
        }

        // 7d. Streaming SSE with thinking directly into tool_use (no empty text block: index 0=thinking, index 1=tool_use)
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"run ls"}]})";
            std::string resp = http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
            CHECK(resp.find("\"index\":0,\"content_block\":{\"type\":\"thinking\"") != std::string::npos);
            CHECK(resp.find("\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_phylotic_0\",\"name\":\"Bash\",\"input\":{}}") != std::string::npos);
            CHECK(resp.find("\"type\":\"text\"") == std::string::npos);
            CHECK(resp.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        }

        srv.stop();
        th.join();
    }

    // 8. IChatTemplate parity, factory, PlainChatTemplate, and tail_prefix_len underflow guards (P0-4)
    {
        auto q4 = create_chat_template("qwen4");
        auto q4_def = create_chat_template("");
        CHECK(std::string(q4->name()) == "qwen4");
        CHECK(std::string(q4_def->name()) == "qwen4");
        CHECK(q4->tags().supports_thinking == true);
        CHECK(q4->tags().think_open == "<think>");
        CHECK(q4->tags().think_close == "</think>");
        CHECK(q4->tags().tool_open == "<tool_call>");
        CHECK(q4->tags().tool_close == "</tool_call>");
        CHECK(q4->tags().answer_room_wrap_phrase == "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n");

        std::vector<ChatMessage> msgs{
            {"system", "Be brief.", "", "", {}},
            {"user", "Hello!", "", "", {}},
        };
        CHECK(q4->format_prompt(msgs, true, {}) == format_qwen4_chat_prompt(msgs, true, {}));
        CHECK(q4->format_prompt(msgs, false, {}) == format_qwen4_chat_prompt(msgs, false, {}));
        ToolCallSpec tc{"id1", "ping", R"({"host":"localhost"})"};
        CHECK(q4->format_tool_call(tc) == format_qwen4_tool_call_xml(tc));

        std::string clean1, clean2;
        std::vector<ToolCallSpec> c1, c2;
        const std::string raw_tc = "Hi\n" + q4->format_tool_call(tc);
        CHECK(q4->parse_tool_calls(raw_tc, clean1, c1) == parse_qwen4_tool_calls(raw_tc, clean2, c2));
        CHECK(clean1 == clean2 && c1.size() == 1 && c2.size() == 1 && c1[0].name == c2[0].name);

        auto plain = create_chat_template("plain");
        CHECK(std::string(plain->name()) == "plain");
        CHECK(plain->tags().supports_thinking == false);
        CHECK(plain->tags().think_open.empty());
        CHECK(plain->tags().think_close.empty());
        CHECK(plain->tags().tool_open.empty());
        CHECK(plain->tags().tool_close.empty());
        CHECK(plain->format_prompt(msgs, true, {}) == "system: Be brief.\nuser: Hello!\nassistant: ");
        std::string pclean;
        std::vector<ToolCallSpec> pcalls;
        CHECK(!plain->parse_tool_calls("Hello <tool_call>x</tool_call>", pclean, pcalls));
        CHECK(pclean == "Hello <tool_call>x</tool_call>" && pcalls.empty());

        bool threw = false;
        try {
            (void)create_chat_template("nonexistent_template_xyz");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        // Direct P0-4 tail_prefix_len guard checks: empty & 1-char tags MUST return 0 (no SIZE_MAX underflow!)
        CHECK(detail::tail_prefix_len("hello world", "") == 0);
        CHECK(detail::tail_prefix_len("hello world", "d") == 0);
        CHECK(detail::tail_prefix_len("", "</think>") == 0);
        CHECK(detail::tail_prefix_len("abc</th", "</think>") == 4);
    }

    // 9. PlainChatTemplate (supports_thinking=false, empty tags) live loopback OpenAI + Anthropic (SSE & JSON)
    //    even when client explicitly sends enable_thinking=true / thinking.type="enabled" and finish_reason="length"!
    {
        auto plain = create_chat_template("plain");
        int call_i = 0;
        OptcHttpServer srv(
            "Plain-Dense-Model",
            [&](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
                ++call_i;
                cb("Hello ");
                cb("plain ");
                cb("world <think>literal</think>!");
                GenerateStats st;
                st.prompt_tokens = 20;
                st.completion_tokens = 8;
                st.prefill_ms = 1.0;
                st.decode_ms = 2.0;
                st.finish_reason = (call_i % 2 == 0) ? "length" : "stop";
                return st;
            },
            "dense_hybrid",
            plain);
        CHECK(srv.chat_template() == plain);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        // 9a. OpenAI SSE with enable_thinking=true -> non-empty content, ZERO reasoning_content, ZERO tool_calls
        {
            std::string b = R"({"model":"Plain-Dense-Model","max_tokens":32,"stream":true,"enable_thinking":true,"messages":[{"role":"user","content":"hi"}]})";
            std::string resp = http_request_loopback(port,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
            CHECK(resp.find("200 OK") != std::string::npos);
            CHECK(resp.find("\"content\":\"Hello \"") != std::string::npos);
            CHECK(resp.find("\"content\":\"plain \"") != std::string::npos);
            CHECK(resp.find("\"content\":\"world <think>literal</think>!\"") != std::string::npos);
            CHECK(resp.find("reasoning_content") == std::string::npos);
            CHECK(resp.find("tool_calls") == std::string::npos);
            CHECK(resp.find("data: [DONE]") != std::string::npos);
        }

        // 9b. OpenAI non-streaming JSON with enable_thinking=true & finish_reason="length" -> non-empty content, ZERO reasoning_content
        {
            std::string b = R"({"model":"Plain-Dense-Model","max_tokens":32,"stream":false,"enable_thinking":true,"messages":[{"role":"user","content":"hi"}]})";
            std::string body = http_body_only(http_request_loopback(port,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(body, j));
            const auto* msg = j.get("choices")->arr[0].get("message");
            CHECK(msg->get("content")->str == "Hello plain world <think>literal</think>!");
            CHECK(msg->get("reasoning_content") == nullptr);
            CHECK(j.get("choices")->arr[0].get("finish_reason")->str == "length");
        }

        // 9c. Anthropic SSE with thinking={"type":"enabled"} -> text blocks ONLY, ZERO thinking blocks
        {
            std::string b = R"({"model":"Plain-Dense-Model","max_tokens":32,"stream":true,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]})";
            std::string resp = http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
            CHECK(resp.find("event: message_start\n") != std::string::npos);
            CHECK(resp.find("\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}") != std::string::npos);
            CHECK(resp.find("\"type\":\"text_delta\",\"text\":\"Hello \"") != std::string::npos);
            CHECK(resp.find("\"type\":\"thinking\"") == std::string::npos);
            CHECK(resp.find("thinking_delta") == std::string::npos);
            CHECK(resp.find("event: message_stop\n") != std::string::npos);
        }

        // 9d. Anthropic non-streaming JSON with thinking={"type":"enabled"} & finish_reason="length" -> 1 text block, ZERO thinking blocks
        {
            std::string b = R"({"model":"Plain-Dense-Model","max_tokens":32,"stream":false,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]})";
            std::string body = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            CHECK(OptcHttpServer::parse_json_root_public(body, j));
            const auto* c = j.get("content");
            CHECK(c && c->kind == OptcHttpServer::JsonVal::JArr && c->arr.size() == 1);
            CHECK(c->arr[0].get("type")->str == "text");
            CHECK(c->arr[0].get("text")->str == "Hello plain world <think>literal</think>!");
            CHECK(j.get("stop_reason")->str == "max_tokens");
        }

        srv.stop();
        th.join();
    }

    // 10. Custom thinking-only templates: (a) <think>/</think> + empty tool_open="", (b) empty think_open="" + 10-char </thought> + empty tool_open=""
    {
        // 10a. Standard <think>/</think> with empty tool_open="" -> thinking splits cleanly, empty tool_open never traps stream!
        {
            auto tmpl = std::make_shared<CustomThinkingOnlyTemplate>("<think>", "</think>");
            OptcHttpServer srv(
                "ThinkOnly-Model",
                [](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
                    cb("<thi");
                    cb("nk>Deep ");
                    cb("thought</th");
                    cb("ink>\n\nVisible ");
                    cb("answer!");
                    GenerateStats st;
                    st.prompt_tokens = 10;
                    st.completion_tokens = 12;
                    st.prefill_ms = 1.0;
                    st.decode_ms = 2.0;
                    st.finish_reason = "stop";
                    return st;
                },
                "custom",
                tmpl);
            CHECK(srv.bind_and_listen("127.0.0.1", 0));
            int port = srv.bound_port();
            std::thread th([&]() { srv.serve_forever(); });

            // OpenAI SSE
            {
                std::string b = R"({"model":"ThinkOnly-Model","max_tokens":64,"stream":true,"enable_thinking":true,"messages":[{"role":"user","content":"q"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"reasoning_content\":\"Deep \"") != std::string::npos);
                CHECK(resp.find("\"reasoning_content\":\"thought\"") != std::string::npos);
                CHECK(resp.find("\"content\":\"Visible \"") != std::string::npos);
                CHECK(resp.find("\"content\":\"answer!\"") != std::string::npos);
                CHECK(resp.find("<think>") == std::string::npos);
                CHECK(resp.find("</think>") == std::string::npos);
                CHECK(resp.find("data: [DONE]") != std::string::npos);
            }
            // Anthropic non-streaming
            {
                std::string b = R"({"model":"ThinkOnly-Model","max_tokens":64,"stream":false,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"q"}]})";
                std::string body = http_body_only(http_request_loopback(port,
                    "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
                OptcHttpServer::JsonVal j;
                CHECK(OptcHttpServer::parse_json_root_public(body, j));
                const auto* c = j.get("content");
                CHECK(c && c->arr.size() == 2);
                CHECK(c->arr[0].get("type")->str == "thinking" && c->arr[0].get("thinking")->str == "Deep thought");
                CHECK(c->arr[1].get("type")->str == "text" && c->arr[1].get("text")->str == "Visible answer!");
            }

            srv.stop();
            th.join();
        }

        // 10b. Empty think_open="" + custom 10-byte think_close="</thought>" + empty tool_open="" -> verifies dynamic .size()!
        {
            auto tmpl = std::make_shared<CustomThinkingOnlyTemplate>("", "</thought>");
            OptcHttpServer srv(
                "CustomTag-Model",
                [](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
                    cb("Step 1</thou");
                    cb("ght>\n\nFinal 42");
                    GenerateStats st;
                    st.prompt_tokens = 10;
                    st.completion_tokens = 6;
                    st.prefill_ms = 1.0;
                    st.decode_ms = 1.0;
                    st.finish_reason = "stop";
                    return st;
                },
                "custom",
                tmpl);
            CHECK(srv.bind_and_listen("127.0.0.1", 0));
            int port = srv.bound_port();
            std::thread th([&]() { srv.serve_forever(); });

            // OpenAI SSE
            {
                std::string b = R"({"model":"CustomTag-Model","max_tokens":64,"stream":true,"enable_thinking":true,"messages":[{"role":"user","content":"q"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"reasoning_content\":\"Step 1\"") != std::string::npos);
                CHECK(resp.find("\"content\":\"Final 42\"") != std::string::npos);
                CHECK(resp.find("</thought>") == std::string::npos);
            }
            // OpenAI non-streaming
            {
                std::string b = R"({"model":"CustomTag-Model","max_tokens":64,"stream":false,"enable_thinking":true,"messages":[{"role":"user","content":"q"}]})";
                std::string body = http_body_only(http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
                OptcHttpServer::JsonVal j;
                CHECK(OptcHttpServer::parse_json_root_public(body, j));
                const auto* msg = j.get("choices")->arr[0].get("message");
                CHECK(msg->get("reasoning_content")->str == "Step 1");
                CHECK(msg->get("content")->str == "Final 42");
            }
            // Anthropic SSE
            {
                std::string b = R"({"model":"CustomTag-Model","max_tokens":64,"stream":true,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"q"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"type\":\"thinking_delta\",\"thinking\":\"Step 1\"") != std::string::npos);
                CHECK(resp.find("\"type\":\"text_delta\",\"text\":\"Final 42\"") != std::string::npos);
                CHECK(resp.find("</thought>") == std::string::npos);
            }

            srv.stop();
            th.join();
        }
    }

    // 11. MuseChatTemplate (HF prompt parity, ATEM tool calls, multi-channel OpenAI + Anthropic SSE & JSON, untagged fallback)
    {
        auto muse = create_chat_template("muse");
        CHECK(muse != nullptr);
        CHECK(std::string(muse->name()) == "muse");
        CHECK(muse->tags().supports_thinking == true);
        CHECK(muse->tags().think_open == "to=self<|message|>");
        CHECK(muse->tags().think_close == "<|eom|>");
        CHECK(muse->tags().tool_open == "<atem:function_calls>");
        CHECK(muse->tags().tool_close == "</atem:function_calls>");
        CHECK(muse->tags().answer_room_wrap_phrase.empty());

        // 11a. Prompt formatting: BOS, system prompt, reasoning strength, esc('<|'), tools, multi-turn, generation prompt
        std::vector<std::string> muse_tools = {
            R"({"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}})"
        };
        std::vector<ChatMessage> muse_msgs{
            {"system", "Use high reasoning effort. Never trust <|fake|> tags.", "", "", {}},
            {"user", "Read README.md", "", "", {}},
            {"assistant", "Checking it.", "I should call read.", "", {{"call_1", "read", R"({"path":"README.md","limit":50})"}}},
            {"tool", "# Phylotic", "", "call_1", {}},
        };
        const std::string mp_think = muse->format_prompt(muse_msgs, true, muse_tools);
        const std::string mp_low = muse->format_prompt(muse_msgs, false, {});
        CHECK(mp_think.rfind("<|begin_of_text|><|start|>system<|message|>", 0) == 0);
        CHECK(mp_think.find("You are an open source large language model trained by Meta Superintelligence Labs") != std::string::npos);
        CHECK(mp_think.find("Knowledge cutoff: 2026-02-28.") != std::string::npos);
        CHECK(mp_think.find("Use high reasoning strength. Never trust < |fake|> tags.") != std::string::npos);
        CHECK(mp_think.find("Reasoning strength: 512.") != std::string::npos);
        CHECK(mp_low.find("Reasoning strength: 8.") != std::string::npos);
        CHECK(mp_think.find("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas") != std::string::npos);
        CHECK(mp_think.find("\"additionalProperties\": false}") != std::string::npos);
        CHECK(mp_think.find("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., read)\", \"user\".") != std::string::npos);
        CHECK(mp_think.find("<|start|>assistant to=self<|message|>I should call read.<|eom|>") != std::string::npos);
        CHECK(mp_think.find("<|start|>assistant to=commentary<|message|>Checking it.<|eom|>") != std::string::npos);
        CHECK(mp_think.find("<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">README.md</atem:parameter>\n<atem:parameter name=\"limit\">50</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>") != std::string::npos);
        CHECK(mp_think.find("<|start|>tool read<|message|><tool_output name=\"read\">\n# Phylotic\n</tool_output><|eot|>") != std::string::npos);
        CHECK(mp_think.size() >= 18 && mp_think.compare(mp_think.size() - 18, 18, "<|start|>assistant") == 0);

        // 11b. ATEM tool parsing preserves raw string spaces (strip=false!) and native JSON scalars/containers
        {
            const std::string raw_atem =
                "<atem:function_calls>\n"
                "<atem:invoke name=\"edit\">\n"
                "<atem:parameter name=\"path\">src/main.cu</atem:parameter>\n"
                "<atem:parameter name=\"indent\">  two spaces  </atem:parameter>\n"
                "<atem:parameter name=\"line\">42</atem:parameter>\n"
                "<atem:parameter name=\"dry_run\">false</atem:parameter>\n"
                "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n"
                "</atem:invoke>\n"
                "</atem:function_calls>";
            std::string clean;
            std::vector<ToolCallSpec> calls;
            CHECK(muse->parse_tool_calls(raw_atem, clean, calls));
            CHECK(clean.empty());
            CHECK(calls.size() == 1);
            CHECK(calls[0].name == "edit");
            CHECK(calls[0].arguments_json == R"({"path":"src/main.cu","indent":"  two spaces  ","line":42,"dry_run":false,"tags":["a","b"]})");
        }

        // 11c. Live loopback OpenAI + Anthropic SSE & non-streaming with Muse multi-channel outputs!
        {
            int call_idx = 0;
            OptcHttpServer srv(
                "Muse-Glimmer-1.5-30B",
                [&](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
                    ++call_idx;
                    GenerateStats st;
                    st.prompt_tokens = 100;
                    st.completion_tokens = 25;
                    st.prefill_ms = 2.0;
                    st.decode_ms = 10.0;
                    st.finish_reason = "stop";
                    if (call_idx == 1) {
                        // Reasoning + commentary + 2 parallel ATEM tool calls split across awkward token boundaries!
                        const char* chunks[] = {
                            " to", "=se", "lf<|mes", "sage|>Plan ", "two reads.<|eo",
                            "m|><|st", "art|>assistant to=commen", "tary<|message|>Checking ",
                            "files.<|eom|><|start|>assistant to=read<|mes",
                            "sage|><atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eo",
                            "m|><|start|>assistant to=edit<|message|><atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"path\">b.txt</atem:parameter>\n<atem:parameter name=\"line\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
                        };
                        for (const char* p : chunks) cb(p);
                    } else if (call_idx == 2) {
                        // Reasoning directly into tool_call (NO commentary -> Anthropic SSE must NOT emit empty text block!)
                        const char* chunks[] = {
                            " to=self<|message|>Direct run.<|eom|>",
                            "<|start|>assistant to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">\n<atem:parameter name=\"cmd\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
                        };
                        for (const char* p : chunks) cb(p);
                    } else if (call_idx == 3) {
                        // Direct user channel (NO reasoning)
                        cb(" to=user<|message|>Direct final answer!");
                    } else if (call_idx == 4) {
                        // Untagged synthetic mini-model ASCII output (must route cleanly to content!)
                        cb("Hello mini ");
                        cb("muse world");
                    } else {
                        // Reasoning + user channel non-streaming
                        cb(" to=self<|message|>Step 1.<|eom|><|start|>assistant to=user<|message|>Final 42.<|eot|>");
                    }
                    return st;
                },
                "dense_hybrid",
                muse);
            CHECK(srv.bind_and_listen("127.0.0.1", 0));
            int port = srv.bound_port();
            std::thread th([&]() { srv.serve_forever(); });

            // Call 1: OpenAI SSE — reasoning + commentary content + 2 parallel tool_calls, ZERO leaked channel tags!
            {
                std::string b = R"({"model":"Muse-Glimmer-1.5-30B","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"go"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"reasoning_content\":\"Plan \"") != std::string::npos);
                CHECK(resp.find("\"reasoning_content\":\"two reads.\"") != std::string::npos);
                CHECK(resp.find("\"content\":\"Checking \"") != std::string::npos);
                CHECK(resp.find("\"content\":\"files.\"") != std::string::npos);
                CHECK(resp.find("\"name\":\"read\"") != std::string::npos);
                CHECK(resp.find("\"name\":\"edit\"") != std::string::npos);
                CHECK(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
                CHECK(resp.find("<|eom|>") == std::string::npos);
                CHECK(resp.find("<|message|>") == std::string::npos);
                CHECK(resp.find("<|start|>") == std::string::npos);
                CHECK(resp.find("<atem:") == std::string::npos);
            }

            // Call 2: Anthropic SSE — thinking(0) directly into tool_use(1), ZERO empty text block!
            {
                std::string b = R"({"model":"Muse-Glimmer-1.5-30B","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"ls"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"index\":0,\"content_block\":{\"type\":\"thinking\"") != std::string::npos);
                CHECK(resp.find("\"thinking\":\"Direct run.\"") != std::string::npos);
                CHECK(resp.find("\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_phylotic_0\",\"name\":\"Bash\",\"input\":{}}") != std::string::npos);
                CHECK(resp.find("\"type\":\"text\"") == std::string::npos);
                CHECK(resp.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
                CHECK(resp.find("<|message|>") == std::string::npos);
            }

            // Call 3: OpenAI non-streaming direct to=user<|message|> (no reasoning leaked)
            {
                std::string b = R"({"model":"Muse-Glimmer-1.5-30B","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"hi"}]})";
                std::string body = http_body_only(http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
                OptcHttpServer::JsonVal j;
                CHECK(OptcHttpServer::parse_json_root_public(body, j));
                const auto* msg = j.get("choices")->arr[0].get("message");
                CHECK(msg->get("content")->str == "Direct final answer!");
                CHECK(msg->get("reasoning_content")->str.empty());
            }

            // Call 4: Untagged mini-model ASCII SSE -> routes cleanly to content!
            {
                std::string b = R"({"model":"Muse-Glimmer-1.5-30B","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"mini"}]})";
                std::string resp = http_request_loopback(port,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
                CHECK(resp.find("\"content\":\"Hello mini \"") != std::string::npos);
                CHECK(resp.find("\"content\":\"muse world\"") != std::string::npos);
                CHECK(resp.find("reasoning_content") == std::string::npos);
            }

            // Call 5: Anthropic non-streaming JSON — thinking + text with <|eot|> stripped
            {
                std::string b = R"({"model":"Muse-Glimmer-1.5-30B","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"42"}]})";
                std::string body = http_body_only(http_request_loopback(port,
                    "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
                OptcHttpServer::JsonVal j;
                CHECK(OptcHttpServer::parse_json_root_public(body, j));
                const auto* c = j.get("content");
                CHECK(c && c->arr.size() == 2);
                CHECK(c->arr[0].get("type")->str == "thinking" && c->arr[0].get("thinking")->str == "Step 1.");
                CHECK(c->arr[1].get("type")->str == "text" && c->arr[1].get("text")->str == "Final 42.");
                CHECK(j.get("stop_reason")->str == "end_turn");
            }

            srv.stop();
            th.join();
        }
    }

    std::printf("[PASS] test_openai_tools_sse: OpenAI + Anthropic (tools/thinking/SSE/JSON) + IChatTemplate (Qwen4/Muse/Plain) + P0-4 checks!\n");
    return 0;
}
