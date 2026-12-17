#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>
#include "optc/http_server.hpp"

static std::string http_request_loopback(int port, const std::string& raw_req) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    assert(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    assert(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        int n = send(cs, raw_req.data() + sent, static_cast<int>(raw_req.size() - sent), 0);
        assert(n > 0);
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
    assert(p != std::string::npos);
    return resp.substr(p + 4);
}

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
        assert(OptcHttpServer::parse_request_json_checked(body, "def", req));
        assert(req.max_tokens == 32768);
        assert(!req.has_temperature);
        assert(req.temperature > 0.69f && req.temperature < 0.71f);
        assert(req.tools_json.size() == 1);
        assert(req.messages.size() == 4);
        assert(req.messages[0].role == "system");
        assert(req.messages[2].tool_calls.size() == 1);
        assert(req.messages[2].tool_calls[0].name == "read");

        std::string prompt = format_qwen4_chat_prompt(req.messages, true, req.tools_json);
        assert(prompt.find("# Tools\n\nYou have access to the following functions:\n\n<tools>") != std::string::npos);
        assert(prompt.find("\"name\":\"read\"") != std::string::npos);
        assert(prompt.find("<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
        assert(prompt.find("<|im_start|>user\n<tool_response>\n# Phylotic\n</tool_response><|im_end|>\n") != std::string::npos);
    }

    // 2. Omitted max_tokens defaults to 8192 (never 256!)
    {
        GenerateRequest req;
        assert(OptcHttpServer::parse_request_json_checked(R"({"temperature":0.0,"repetition_penalty":1.08,"messages":[{"role":"user","content":"hi"}]})", "def", req));
        assert(req.max_tokens == 8192);
        assert(req.has_temperature && req.temperature == 0.0f);
        assert(req.has_repetition_penalty && req.repetition_penalty > 1.07f && req.repetition_penalty < 1.09f);
    }

    // 3. Parse Qwen4 native XML tool_call -> OpenAI JSON arguments
    {
        std::string raw = "Let me check.\n<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.cu\n</parameter>\n<parameter=line>\n42\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n</function>\n</tool_call>";
        std::string clean;
        std::vector<ToolCallSpec> calls;
        assert(parse_qwen4_tool_calls(raw, clean, calls));
        assert(clean == "Let me check.");
        assert(calls.size() == 1);
        assert(calls[0].name == "edit");
        assert(calls[0].arguments_json == R"({"path":"src/main.cu","line":42,"dry_run":false})");
    }

    // 4. Live loopback SSE streaming test: reasoning_content + content + tool_calls + usage!
    {
        OptcHttpServer srv("Qwen4-35B-A3B-MDD", [](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            assert(req.max_tokens == 16384);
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
        assert(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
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

        assert(resp.find("\"reasoning_content\":\"Need \"") != std::string::npos);
        assert(resp.find("\"content\":\"Checking \"") != std::string::npos);
        assert(resp.find("\"tool_calls\":[{\"index\":0") != std::string::npos);
        assert(resp.find("\"name\":\"read\"") != std::string::npos);
        assert(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        assert(resp.find("\"completion_tokens\":42") != std::string::npos);
        assert(resp.find("\"cached_tokens\":1000") != std::string::npos);
        assert(resp.find("data: [DONE]") != std::string::npos);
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
        assert(OptcHttpServer::parse_request_json_checked(body, "Qwen4-35B-A3B-MDD", req));
        assert(req.enable_thinking == false);
        assert(req.stop.size() == 1 && req.stop[0] == "DONE_HERE");
        assert(req.tools_json.size() == 1);
        assert(req.tools_json[0].find("\"type\":\"function\"") != std::string::npos);
        assert(req.tools_json[0].find("\"function\":{\"name\":\"Read\"") != std::string::npos);
        assert(req.tools_json[0].find("\"parameters\":{") != std::string::npos);
        assert(req.tools_json[0].find("input_schema") == std::string::npos);

        // system + user + assistant + tool(1) + tool(2) + user(trailing text) = 6 messages
        assert(req.messages.size() == 6);
        assert(req.messages[0].role == "system" && req.messages[0].content == "You are Claude Code.");
        assert(req.messages[1].role == "user" && req.messages[1].content == "Inspect pyproject.toml");
        assert(req.messages[2].role == "assistant");
        assert(req.messages[2].reasoning_content == "I should call Read on pyproject.toml.");
        assert(req.messages[2].content == "Reading pyproject.toml now.");
        assert(req.messages[2].tool_calls.size() == 1);
        assert(req.messages[2].tool_calls[0].id == "toolu_01");
        assert(req.messages[2].tool_calls[0].name == "Read");
        assert(req.messages[3].role == "tool" && req.messages[3].tool_call_id == "toolu_01" && req.messages[3].content == "name = \"phylotic\"");
        assert(req.messages[4].role == "tool" && req.messages[4].tool_call_id == "toolu_02" && req.messages[4].content == "ok");
        assert(req.messages[5].role == "user" && req.messages[5].content == "Summarize what you found.");

        std::string prompt = format_qwen4_chat_prompt(req.messages, req.enable_thinking, req.tools_json);
        assert(prompt.find("<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"Read\"") != std::string::npos);
        assert(prompt.find("<think>\nI should call Read on pyproject.toml.\n</think>\n\nReading pyproject.toml now.\n\n<tool_call>\n<function=Read>\n<parameter=path>\npyproject.toml\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
        assert(prompt.find("<|im_start|>user\n<tool_response>\nname = \"phylotic\"\n</tool_response>\n<tool_response>\nok\n</tool_response><|im_end|>\n") != std::string::npos);
        assert(prompt.find("<|im_start|>user\nSummarize what you found.<|im_end|>\n") != std::string::npos);
        assert(prompt.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n") == prompt.size() - std::strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Verify tool_result-only user message does NOT emit a spurious empty user message, and thinking enabled works
        std::string body2 = R"({
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}]}
            ]
        })";
        GenerateRequest req2;
        assert(OptcHttpServer::parse_request_json_checked(body2, "Qwen4-35B-A3B-MDD", req2));
        assert(req2.enable_thinking == true);
        assert(req2.messages.size() == 1);
        assert(req2.messages[0].role == "tool" && req2.messages[0].content == "42");
    }

    // 6. Live loopback Anthropic /v1/messages SSE streaming + mid-generation live telemetry + DMTP/SAM/agentic cache stats
    {
        std::atomic<bool> hold_gen{true};
        std::atomic<bool> in_gen{false};
        OptcHttpServer* srv_ptr = nullptr;

        OptcHttpServer srv("Qwen4-35B-A3B-MDD", [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            assert(req.enable_thinking == true);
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
        assert(srv.bind_and_listen("127.0.0.1", 0));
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
        assert(OptcHttpServer::parse_json_root_public(mid_tel, mid_j));
        assert(mid_j.get("active_generation") && mid_j.get("active_generation")->b == true);
        assert(mid_j.get("live_prompt_n") && static_cast<int>(mid_j.get("live_prompt_n")->num) == 2000);
        assert(mid_j.get("live_cache_n") && static_cast<int>(mid_j.get("live_cache_n")->num) == 1800);
        assert(mid_j.get("live_tokens") && static_cast<int>(mid_j.get("live_tokens")->num) == 12);

        hold_gen.store(false, std::memory_order_release);
        cli.join();

        // Verify Anthropic SSE events: message_start -> thinking(0) -> text(1) -> tool_use(2) -> message_delta -> message_stop
        assert(sse_resp.find("event: message_start\n") != std::string::npos);
        assert(sse_resp.find("\"input_tokens\":200,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":1800") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}") != std::string::npos);
        assert(sse_resp.find("\"type\":\"thinking_delta\",\"thinking\":\"Let me \"") != std::string::npos);
        assert(sse_resp.find("\"type\":\"thinking_delta\",\"thinking\":\"check\"") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_stop\",\"index\":0") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}") != std::string::npos);
        assert(sse_resp.find("\"type\":\"text_delta\",\"text\":\"I will \"") != std::string::npos);
        assert(sse_resp.find("\"type\":\"text_delta\",\"text\":\"read it.\"") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_stop\",\"index\":1") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_phylotic_0\",\"name\":\"Read\",\"input\":{}}") != std::string::npos);
        assert(sse_resp.find("\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"pyproject.toml\\\"}\"") != std::string::npos);
        assert(sse_resp.find("\"type\":\"content_block_stop\",\"index\":2") != std::string::npos);
        assert(sse_resp.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        assert(sse_resp.find("\"usage\":{\"input_tokens\":200,\"cache_read_input_tokens\":1800,\"output_tokens\":55}") != std::string::npos);
        assert(sse_resp.find("event: message_stop\n") != std::string::npos);
        assert(sse_resp.find("<tool_call>") == std::string::npos);
        assert(sse_resp.find("</think>") == std::string::npos);

        // Verify post-generation /v1/telemetry: dmtp_rounds, sam_rounds, t1_tail_rounds, best_agentic_cache_pct, best_warm_ttft_ms
        std::string post_tel = http_body_only(http_request_loopback(port,
            "GET /v1/telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
        OptcHttpServer::JsonVal post_j;
        assert(OptcHttpServer::parse_json_root_public(post_tel, post_j));
        assert(post_j.get("active_generation") && post_j.get("active_generation")->b == false);
        assert(post_j.get("best_agentic_cache_pct") && post_j.get("best_agentic_cache_pct")->num >= 89.9 && post_j.get("best_agentic_cache_pct")->num <= 90.1);
        assert(post_j.get("best_warm_ttft_ms") && post_j.get("best_warm_ttft_ms")->num >= 14.4 && post_j.get("best_warm_ttft_ms")->num <= 14.6);
        const auto* lt = post_j.get("last_timings");
        assert(lt && lt->kind == OptcHttpServer::JsonVal::JObj);
        assert(static_cast<int>(lt->get("dmtp_rounds")->num) == 7);
        assert(static_cast<int>(lt->get("sam_rounds")->num) == 2);
        assert(static_cast<int>(lt->get("t1_tail_rounds")->num) == 1);
        assert(lt->get("ms_per_round") && lt->get("ms_per_round")->num >= 4.9 && lt->get("ms_per_round")->num <= 5.1);
        const auto* hist = post_j.get("history");
        assert(hist && hist->kind == OptcHttpServer::JsonVal::JArr && hist->arr.size() == 1);
        assert(static_cast<int>(hist->arr[0].get("dmtp_rounds")->num) == 7);
        assert(static_cast<int>(hist->arr[0].get("sam_rounds")->num) == 2);
        assert(static_cast<int>(hist->arr[0].get("t1_tail_rounds")->num) == 1);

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
        assert(srv.bind_and_listen("127.0.0.1", 0));
        int port = srv.bound_port();
        std::thread th([&]() { srv.serve_forever(); });

        // 7a. Non-streaming JSON with thinking + text + tool_use
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":false,"messages":[{"role":"user","content":"go"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            assert(OptcHttpServer::parse_json_root_public(resp, j));
            assert(j.get("stop_reason")->str == "tool_use");
            const auto* u = j.get("usage");
            assert(static_cast<int>(u->get("input_tokens")->num) == 300);
            assert(static_cast<int>(u->get("cache_read_input_tokens")->num) == 1200);
            assert(static_cast<int>(u->get("output_tokens")->num) == 30);
            const auto* c = j.get("content");
            assert(c && c->kind == OptcHttpServer::JsonVal::JArr && c->arr.size() == 3);
            assert(c->arr[0].get("type")->str == "thinking" && c->arr[0].get("thinking")->str == "Plan: call Read.");
            assert(c->arr[1].get("type")->str == "text" && c->arr[1].get("text")->str == "Checking file.");
            assert(c->arr[2].get("type")->str == "tool_use");
            assert(c->arr[2].get("id")->str == "toolu_phylotic_0");
            assert(c->arr[2].get("name")->str == "Read");
            const auto* inp = c->arr[2].get("input");
            assert(inp && inp->kind == OptcHttpServer::JsonVal::JObj);
            assert(inp->get("path")->str == "README.md");
            assert(static_cast<int>(inp->get("limit")->num) == 10);
        }

        // 7b. Non-streaming JSON with thinking disabled -> end_turn
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":false,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            assert(OptcHttpServer::parse_json_root_public(resp, j));
            assert(j.get("stop_reason")->str == "end_turn");
            const auto* c = j.get("content");
            assert(c && c->arr.size() == 1);
            assert(c->arr[0].get("type")->str == "text" && c->arr[0].get("text")->str == "All done!");
        }

        // 7c. Non-streaming JSON with finish_reason=="length" -> max_tokens
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":30,"stream":false,"messages":[{"role":"user","content":"think"}]})";
            std::string resp = http_body_only(http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b));
            OptcHttpServer::JsonVal j;
            assert(OptcHttpServer::parse_json_root_public(resp, j));
            assert(j.get("stop_reason")->str == "max_tokens");
            const auto* c = j.get("content");
            assert(c && c->arr.size() == 1 && c->arr[0].get("type")->str == "thinking");
        }

        // 7d. Streaming SSE with thinking directly into tool_use (no empty text block: index 0=thinking, index 1=tool_use)
        {
            std::string b = R"({"model":"Qwen4-35B-A3B-MDD","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"run ls"}]})";
            std::string resp = http_request_loopback(port,
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
            assert(resp.find("\"index\":0,\"content_block\":{\"type\":\"thinking\"") != std::string::npos);
            assert(resp.find("\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_phylotic_0\",\"name\":\"Bash\",\"input\":{}}") != std::string::npos);
            assert(resp.find("\"type\":\"text\"") == std::string::npos);
            assert(resp.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        }

        srv.stop();
        th.join();
    }

    std::printf("[PASS] test_openai_tools_sse: OpenAI + Anthropic /v1/messages (tools/thinking/SSE/JSON) + true-token live telemetry!\n");
    return 0;
}
