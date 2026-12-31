// Quick Hit M6c — UD3.5 `preserve_thinking=True` Multi-Turn Audit & Request Wiring Unit Tests
// Pure CPU C++20 test covering all 4 flagship chat templates:
//   - Qwen4 (`qwen4`)
//   - Muse-Glimmer (`muse`)
//   - Mistral 5 Nano (`mistral_tekken` / `nemochonk`)
//   - Flash-Next (`qwen4_flash_next`, default reasoning_effort="xhigh")
// Plus `OptcHttpServer` `chat_template_kwargs.preserve_thinking` parsing & loopback wiring.

#include "optc/chat_template.hpp"
#include "optc/http_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

static bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

static size_t count_occurrences(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0;
    size_t count = 0;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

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

static std::vector<optc::ChatMessage> make_multiturn_reasoning_msgs() {
    return {
        {"system", "You are a precise coding assistant.", "", "", {}},
        {"user", "What is 17 * 23?", "", "", {}},
        {"assistant", "391.", "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.", "", {}},
        {"user", "Now double it.", "", "", {}},
        {"assistant", "782.", "391 * 2 = 782.", "", {}},
        {"user", "And subtract 82.", "", "", {}},
    };
}

static std::vector<optc::ChatMessage> make_multiturn_tool_msgs() {
    return {
        {"system", "Use tools accurately.", "", "", {}},
        {"user", "Inspect config.json and tell me the model_type.", "", "", {}},
        {
            "assistant",
            "Reading config.json now.",
            "First inspect config.json via read_file before answering.",
            "",
            {{"call_01", "read_file", R"({"path":"config.json"})"}},
        },
        {"tool", R"({"model_type":"qwen4_moe"})", "", "call_01", {}},
        {
            "assistant",
            "The model_type is qwen4_moe.",
            "Tool returned model_type=qwen4_moe; ready to summarize.",
            "",
            {},
        },
        {"user", "Now check tokenizer.json as well.", "", "", {}},
    };
}

static std::vector<std::string> make_sample_tools() {
    return {
        R"({"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})"
    };
}

// 1. Verify strip_thinking_blocks edge cases (empty_only=true vs empty_only=false)
static void test_strip_thinking_blocks_unit() {
    using namespace optc;

    // Non-empty thinking preserved when empty_only=true, stripped when empty_only=false
    CHECK(strip_thinking_blocks("<think>\nStep 1\n</think>\n\nAnswer.", /*empty_only=*/true) ==
          "<think>\nStep 1\n</think>\n\nAnswer.");
    CHECK(strip_thinking_blocks("<think>\nStep 1\n</think>\n\nAnswer.", /*empty_only=*/false) ==
          "Answer.");

    CHECK(strip_thinking_blocks("[THINK]Plan A[/THINK]\nDone.", /*empty_only=*/true) ==
          "[THINK]Plan A[/THINK]\nDone.");
    CHECK(strip_thinking_blocks("[THINK]Plan A[/THINK]\nDone.", /*empty_only=*/false) ==
          "Done.");

    // Empty-think lock-in patterns MUST be stripped even when empty_only=true!
    CHECK(strip_thinking_blocks("<think></think>Answer.", /*empty_only=*/true) == "Answer.");
    CHECK(strip_thinking_blocks("<think>\n\n</think>\n\nAnswer.", /*empty_only=*/true) == "Answer.");
    CHECK(strip_thinking_blocks("[THINK]   \n\t [/THINK]\nAnswer.", /*empty_only=*/true) == "Answer.");

    // Unclosed truncated thinking block: preserved when empty_only=true, stripped when empty_only=false
    CHECK(strip_thinking_blocks("<think>cutoff reasoning", /*empty_only=*/true) == "<think>cutoff reasoning");
    CHECK(strip_thinking_blocks("<think>cutoff reasoning", /*empty_only=*/false) == "");
    CHECK(strip_thinking_blocks("[THINK]cutoff reasoning", /*empty_only=*/false) == "");

    // Multiple blocks and trailing blocks
    CHECK(strip_thinking_blocks("Part 1\n<think>mid</think>\n\nPart 2\n<think>tail</think>", false) ==
          "Part 1\nPart 2");

    // Plain text untouched (fast path)
    CHECK(strip_thinking_blocks("  plain text  ", true) == "  plain text  ");
    CHECK(strip_thinking_blocks("  plain text  ", false) == "  plain text  ");

    std::printf("[PASS] 1/7 strip_thinking_blocks unit & empty-think lock-in neutralization\n");
}

// 2. Qwen4 (`qwen4`) — multi-turn, single-turn, tool-call, inline `<think>`, and empty-think guard
static void test_qwen4_preserve_thinking() {
    using namespace optc;
    auto tmpl = create_chat_template("qwen4");

    // 2a. Single-turn: preserve_thinking=true and false produce identical prompts
    const std::vector<ChatMessage> single = {
        {"user", "Explain <think> tags in markdown.", "", "", {}},
    };
    const std::string s_def = tmpl->format_prompt(single, true, {});
    const std::string s_t   = tmpl->format_prompt_with_options(single, true, {}, {}, true);
    const std::string s_f   = tmpl->format_prompt_with_options(single, true, {}, {}, false);
    CHECK(s_def == s_t);
    CHECK(s_t == s_f);
    CHECK(contains(s_f, "Explain <think> tags in markdown.")); // user text NEVER stripped!

    // 2b. Multi-turn structured reasoning_content
    const auto multi = make_multiturn_reasoning_msgs();
    const std::string m_def = tmpl->format_prompt(multi, true, {});
    const std::string m_t   = tmpl->format_prompt_with_options(multi, true, {}, {}, true);
    const std::string m_f   = tmpl->format_prompt_with_options(multi, true, {}, {}, false);
    CHECK(m_def == m_t);
    // preserve_thinking=true keeps BOTH historical reasoning blocks
    CHECK(contains(m_t, "<think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n</think>\n\n391.<|im_end|>\n"));
    CHECK(contains(m_t, "<think>\n391 * 2 = 782.\n</think>\n\n782.<|im_end|>\n"));
    // Final generation prompt opens `<think>\n` for the new turn
    CHECK(m_t.ends_with("<|im_start|>assistant\n<think>\n"));
    // preserve_thinking=false strips BOTH historical reasoning blocks and injects ZERO empty <think></think>
    CHECK(!contains(m_f, "17 * 20 = 340"));
    CHECK(!contains(m_f, "391 * 2 = 782"));
    CHECK(contains(m_f, "<|im_start|>assistant\n391.<|im_end|>\n"));
    CHECK(contains(m_f, "<|im_start|>assistant\n782.<|im_end|>\n"));
    CHECK(!contains(m_f, "</think>")); // ZERO historical </think> or empty <think></think> lock-in!
    CHECK(m_f.ends_with("<|im_start|>assistant\n<think>\n"));

    // 2c. Inline `<think>...</think>` inside historical assistant content + empty-think / whitespace lock-in guard
    const std::vector<ChatMessage> inline_msgs = {
        {"user", "Turn 1", "", "", {}},
        {"assistant", "<think>\nInline thought 1.\n</think>\n\nVisible reply 1.", "", "", {}},
        {"user", "Turn 2", "", "", {}},
        {"assistant", "<think>\n\n</think>\n\nVisible reply 2.", "   \n\t  ", "", {}},
        {"user", "Turn 3", "", "", {}},
    };
    const std::string in_t = tmpl->format_prompt_with_options(inline_msgs, true, {}, {}, true);
    const std::string in_f = tmpl->format_prompt_with_options(inline_msgs, true, {}, {}, false);
    CHECK(contains(in_t, "<think>\nInline thought 1.\n</think>\n\nVisible reply 1.<|im_end|>\n"));
    // Turn 2 had whitespace-only reasoning_content AND empty <think>\n\n</think> -> MUST emit ZERO empty <think>!
    CHECK(contains(in_t, "<|im_start|>assistant\nVisible reply 2.<|im_end|>\n"));
    CHECK(!contains(in_t, "<think>\n\n</think>"));
    CHECK(!contains(in_t, "<think></think>"));
    // With preserve_thinking=false, Turn 1's inline thinking is also stripped
    CHECK(!contains(in_f, "Inline thought 1."));
    CHECK(contains(in_f, "<|im_start|>assistant\nVisible reply 1.<|im_end|>\n"));
    CHECK(contains(in_f, "<|im_start|>assistant\nVisible reply 2.<|im_end|>\n"));
    CHECK(!contains(in_f, "</think>"));

    // 2d. Multi-turn tool-call turns
    const auto tmsgs = make_multiturn_tool_msgs();
    const auto tools = make_sample_tools();
    const std::string tm_t = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, true);
    const std::string tm_f = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, false);
    CHECK(contains(tm_t, "<think>\nFirst inspect config.json via read_file before answering.\n</think>"));
    CHECK(contains(tm_t, "<think>\nTool returned model_type=qwen4_moe; ready to summarize.\n</think>"));
    CHECK(contains(tm_t, "<function=read_file>"));
    CHECK(!contains(tm_f, "First inspect config.json"));
    CHECK(!contains(tm_f, "Tool returned model_type=qwen4_moe"));
    CHECK(contains(tm_f, "Reading config.json now.\n\n<tool_call>\n<function=read_file>"));
    CHECK(contains(tm_f, "<tool_response>\n{\"model_type\":\"qwen4_moe\"}\n</tool_response>"));
    CHECK(contains(tm_f, "<|im_start|>assistant\nThe model_type is qwen4_moe.<|im_end|>\n"));
    CHECK(!contains(tm_f, "</think>"));

    std::printf("[PASS] 2/7 Qwen4 multi-turn / single-turn / tool-call / empty-think lock-in audit\n");
}

// 3. Flash-Next (`qwen4_flash_next`, default reasoning_effort="xhigh")
static void test_flash_next_preserve_thinking() {
    using namespace optc;
    auto tmpl = create_chat_template("qwen4_flash_next");

    const auto multi = make_multiturn_reasoning_msgs();
    const auto tmsgs = make_multiturn_tool_msgs();
    const auto tools = make_sample_tools();

    // Default uses xhigh effort AND preserve_thinking=true
    const std::string fn_def = tmpl->format_prompt(multi, true, {});
    const std::string fn_t   = tmpl->format_prompt_with_options(multi, true, {}, {}, true);
    const std::string fn_f   = tmpl->format_prompt_with_options(multi, true, {}, {}, false);
    const std::string fn_low_f = tmpl->format_prompt_with_options(multi, true, {}, "low", false);

    CHECK(fn_def == fn_t);
    CHECK(contains(fn_t, "Reasoning effort is set to xhigh."));
    CHECK(contains(fn_t, "<think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n</think>\n\n391.<|im_end|>\n"));
    CHECK(contains(fn_t, "<think>\n391 * 2 = 782.\n</think>\n\n782.<|im_end|>\n"));

    // preserve_thinking=false preserves xhigh/low system effort instructions while stripping historical <think>
    CHECK(contains(fn_f, "Reasoning effort is set to xhigh."));
    CHECK(!contains(fn_f, "17 * 20 = 340"));
    CHECK(!contains(fn_f, "391 * 2 = 782"));
    CHECK(!contains(fn_f, "</think>"));
    CHECK(fn_f.ends_with("<|im_start|>assistant\n<think>\n"));

    CHECK(contains(fn_low_f, "Reasoning effort is set to low."));
    CHECK(!contains(fn_low_f, "17 * 20 = 340"));

    // Tool-call trajectory with Flash-Next
    const std::string fn_tools_t = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, true);
    const std::string fn_tools_f = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, false);
    CHECK(contains(fn_tools_t, "Reasoning effort is set to xhigh."));
    CHECK(contains(fn_tools_t, "First inspect config.json via read_file before answering."));
    CHECK(!contains(fn_tools_f, "First inspect config.json"));
    CHECK(contains(fn_tools_f, "<function=read_file>"));
    CHECK(!contains(fn_tools_f, "</think>"));

    // Single-turn invariance
    const std::vector<ChatMessage> single = {{"user", "Hello Flash-Next", "", "", {}}};
    CHECK(tmpl->format_prompt_with_options(single, true, {}, {}, true) ==
          tmpl->format_prompt_with_options(single, true, {}, {}, false));

    std::printf("[PASS] 3/7 Flash-Next (xhigh/low effort) multi-turn / tool-call preserve_thinking audit\n");
}

// 4. Muse-Glimmer (`muse`) — multi-channel `to=self` / `to=commentary` / `to=user` / `to=<tool>`
static void test_muse_preserve_thinking() {
    using namespace optc;
    auto tmpl = create_chat_template("muse");

    // 4a. Single-turn invariance
    const std::vector<ChatMessage> single = {{"user", "Hello <think>literal</think>", "", "", {}}};
    CHECK(tmpl->format_prompt(single, true, {}) ==
          tmpl->format_prompt_with_options(single, true, {}, {}, false));

    // 4b. Multi-turn reasoning_content -> `to=self` channel
    const auto multi = make_multiturn_reasoning_msgs();
    const std::string m_def = tmpl->format_prompt(multi, true, {});
    const std::string m_t   = tmpl->format_prompt_with_options(multi, true, {}, {}, true);
    const std::string m_f   = tmpl->format_prompt_with_options(multi, true, {}, {}, false);
    CHECK(m_def == m_t);
    CHECK(contains(m_t, "<|start|>assistant to=self<|message|>17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.<|eom|>"));
    CHECK(contains(m_t, "<|start|>assistant to=self<|message|>391 * 2 = 782.<|eom|>"));
    CHECK(contains(m_t, "<|start|>assistant to=user<|message|>391.<|eot|>"));
    CHECK(contains(m_t, "<|start|>assistant to=user<|message|>782.<|eot|>"));

    CHECK(!contains(m_f, "to=self<|message|>"));
    CHECK(!contains(m_f, "17 * 20 = 340"));
    CHECK(!contains(m_f, "391 * 2 = 782"));
    CHECK(contains(m_f, "<|start|>assistant to=user<|message|>391.<|eot|>"));
    CHECK(contains(m_f, "<|start|>assistant to=user<|message|>782.<|eot|>"));

    // 4c. Whitespace-only reasoning_content & empty `<think></think>` never emit empty `to=self` or `<think></think>`
    const std::vector<ChatMessage> ws_msgs = {
        {"user", "Ping", "", "", {}},
        {"assistant", "<think>\n\n</think>\nPong", "   \n ", "", {}},
        {"user", "Again", "", "", {}},
    };
    const std::string ws_t = tmpl->format_prompt_with_options(ws_msgs, true, {}, {}, true);
    CHECK(!contains(ws_t, "to=self<|message|>"));
    CHECK(!contains(ws_t, "<think>"));
    CHECK(contains(ws_t, "<|start|>assistant to=user<|message|>Pong<|eot|>"));

    // 4d. Multi-turn tool-call turns (`to=self` + `to=commentary` + `to=read_file` + `<tool_output>`)
    const auto tmsgs = make_multiturn_tool_msgs();
    const auto tools = make_sample_tools();
    const std::string tm_t = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, true);
    const std::string tm_f = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, false);
    CHECK(contains(tm_t, "<|start|>assistant to=self<|message|>First inspect config.json via read_file before answering.<|eom|>"));
    CHECK(contains(tm_t, "<|start|>assistant to=commentary<|message|>Reading config.json now.<|eom|>"));
    CHECK(contains(tm_t, "<|start|>assistant to=read_file<|message|><atem:function_calls>"));
    CHECK(contains(tm_t, "<|start|>assistant to=self<|message|>Tool returned model_type=qwen4_moe; ready to summarize.<|eom|>"));

    CHECK(!contains(tm_f, "to=self<|message|>"));
    CHECK(!contains(tm_f, "First inspect config.json"));
    CHECK(!contains(tm_f, "Tool returned model_type=qwen4_moe"));
    CHECK(contains(tm_f, "<|start|>assistant to=commentary<|message|>Reading config.json now.<|eom|>"));
    CHECK(contains(tm_f, "<|start|>assistant to=read_file<|message|><atem:function_calls>"));
    CHECK(contains(tm_f, "<|start|>assistant to=user<|message|>The model_type is qwen4_moe.<|eot|>"));

    // 4e. Reasoning-only assistant turn stripped under preserve_thinking=false still emits clean turn delimiter
    const std::vector<ChatMessage> r_only = {
        {"user", "Hi", "", "", {}},
        {"assistant", "", "Silent thought only", "", {}},
        {"user", "Continue", "", "", {}},
    };
    const std::string ro_f = tmpl->format_prompt_with_options(r_only, true, {}, {}, false);
    CHECK(!contains(ro_f, "Silent thought only"));
    CHECK(!contains(ro_f, "to=self<|message|>"));
    CHECK(contains(ro_f, "<|start|>assistant to=user<|message|><|eot|>"));

    std::printf("[PASS] 4/7 Muse-Glimmer multi-turn / tool-call / whitespace-guard preserve_thinking audit\n");
}

// 5. Mistral 5 Nano (`mistral_tekken` / `nemochonk`) — `[THINK]...[/THINK]` & `[TOOL_CALLS]`
static void test_mistral_preserve_thinking() {
    using namespace optc;
    auto tmpl = create_chat_template("mistral_tekken");
    auto tmpl_alias = create_chat_template("nemochonk");

    // 5a. Single-turn invariance
    const std::vector<ChatMessage> single = {{"user", "Quote [THINK] literally.", "", "", {}}};
    CHECK(tmpl->format_prompt(single, true, {}) ==
          tmpl->format_prompt_with_options(single, true, {}, {}, false));
    CHECK(tmpl->format_prompt(single, true, {}) == tmpl_alias->format_prompt(single, true, {}));

    // 5b. Multi-turn reasoning_content -> `[THINK]...[/THINK]`
    const auto multi = make_multiturn_reasoning_msgs();
    const std::string m_def = tmpl->format_prompt(multi, true, {});
    const std::string m_t   = tmpl->format_prompt_with_options(multi, true, {}, {}, true);
    const std::string m_f   = tmpl->format_prompt_with_options(multi, true, {}, {}, false);
    CHECK(m_def == m_t);
    CHECK(contains(m_t, "[THINK]17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.[/THINK]391.</s>"));
    CHECK(contains(m_t, "[THINK]391 * 2 = 782.[/THINK]782.</s>"));

    CHECK(!contains(m_f, "[THINK]"));
    CHECK(!contains(m_f, "[/THINK]"));
    CHECK(!contains(m_f, "17 * 20 = 340"));
    CHECK(!contains(m_f, "391 * 2 = 782"));
    CHECK(contains(m_f, "[/INST]391.</s>[INST]Now double it.[/INST]782.</s>"));

    // 5c. Inline `[THINK]...[/THINK]` & `<think>...</think>` + empty-think lock-in neutralization
    const std::vector<ChatMessage> inline_msgs = {
        {"user", "Q1", "", "", {}},
        {"assistant", "[THINK]Internal step 1[/THINK]Answer 1", "", "", {}},
        {"user", "Q2", "", "", {}},
        {"assistant", "[THINK]  \n [/THINK]Answer 2", "  \t ", "", {}},
        {"user", "Q3", "", "", {}},
    };
    const std::string in_t = tmpl->format_prompt_with_options(inline_msgs, true, {}, {}, true);
    const std::string in_f = tmpl->format_prompt_with_options(inline_msgs, true, {}, {}, false);
    CHECK(contains(in_t, "[THINK]Internal step 1[/THINK]Answer 1</s>"));
    CHECK(contains(in_t, "[/INST]Answer 2</s>"));
    CHECK(count_occurrences(in_t, "[THINK]") == 1); // NO empty [THINK][/THINK] on Q2!
    CHECK(!contains(in_f, "[THINK]"));
    CHECK(contains(in_f, "[/INST]Answer 1</s>"));
    CHECK(contains(in_f, "[/INST]Answer 2</s>"));

    // 5d. Multi-turn tool-call turns
    const auto tmsgs = make_multiturn_tool_msgs();
    const auto tools = make_sample_tools();
    const std::string tm_t = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, true);
    const std::string tm_f = tmpl->format_prompt_with_options(tmsgs, true, tools, {}, false);
    CHECK(contains(tm_t, "[THINK]First inspect config.json via read_file before answering.[/THINK]Reading config.json now.[TOOL_CALLS]read_file[ARGS]{\"path\":\"config.json\"}</s>"));
    CHECK(contains(tm_t, "[THINK]Tool returned model_type=qwen4_moe; ready to summarize.[/THINK]The model_type is qwen4_moe.</s>"));
    CHECK(!contains(tm_f, "[THINK]"));
    CHECK(!contains(tm_f, "First inspect config.json"));
    CHECK(contains(tm_f, "Reading config.json now.[TOOL_CALLS]read_file[ARGS]{\"path\":\"config.json\"}</s>"));
    CHECK(contains(tm_f, "[TOOL_RESULTS]{\"model_type\":\"qwen4_moe\"}[/TOOL_RESULTS]The model_type is qwen4_moe.</s>"));

    std::printf("[PASS] 5/7 Mistral 5 Nano multi-turn / tool-call / empty-think preserve_thinking audit\n");
}

// 6. Request JSON parsing (`chat_template_kwargs.preserve_thinking`, top-level fallback, Anthropic blocks)
static void test_http_request_parsing_preserve_thinking() {
    using namespace optc;

    // 6a. Default (omitted): preserve_thinking MUST default to true!
    {
        const std::string body = R"({
            "model": "Qwen4-35B-A3B-MDD",
            "messages": [
                {"role": "user", "content": "Solve x+2=5"},
                {"role": "assistant", "reasoning_content": "Subtract 2 from 5 -> 3.", "content": "x = 3"},
                {"role": "user", "content": "Check it."}
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.preserve_thinking == true);
        CHECK(req.enable_thinking == true);
        CHECK(req.messages.size() == 3);
        CHECK(req.messages[1].reasoning_content == "Subtract 2 from 5 -> 3.");
        CHECK(req.messages[1].content == "x = 3");
    }

    // 6b. Explicit `chat_template_kwargs.preserve_thinking: false` strips reasoning_content & inline <think>/[THINK]
    {
        const std::string body = R"({
            "model": "Qwen4-35B-A3B-MDD",
            "chat_template_kwargs": {"preserve_thinking": false, "enable_thinking": true},
            "messages": [
                {"role": "user", "content": "Keep <think>literal</think> in user message."},
                {"role": "assistant", "reasoning_content": "Secret reasoning 1", "content": "<think>Inline 1</think>\nFinal 1",
                 "tool_calls": [{"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.cpp\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "file contents"},
                {"role": "assistant", "content": "[THINK]Inline 2[/THINK]\nFinal 2"},
                {"role": "user", "content": "Next step"}
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.preserve_thinking == false);
        CHECK(req.enable_thinking == true);
        CHECK(req.messages.size() == 5);
        // User message untouched
        CHECK(req.messages[0].content == "Keep <think>literal</think> in user message.");
        // Assistant 1: reasoning_content cleared, inline <think> stripped, tool_calls preserved
        CHECK(req.messages[1].reasoning_content.empty());
        CHECK(req.messages[1].content == "Final 1");
        CHECK(req.messages[1].tool_calls.size() == 1 && req.messages[1].tool_calls[0].name == "read");
        // Tool response untouched
        CHECK(req.messages[2].content == "file contents");
        // Assistant 2: inline [THINK] stripped
        CHECK(req.messages[3].reasoning_content.empty());
        CHECK(req.messages[3].content == "Final 2");

        // Verify ALL 4 templates render zero historical thinking when given `req.messages` directly
        for (const char* tname : {"qwen4", "qwen4_flash_next", "muse", "mistral_tekken"}) {
            auto tmpl = create_chat_template(tname);
            const std::string prompt = tmpl->format_prompt(req.messages, req.enable_thinking, req.tools_json);
            CHECK(!contains(prompt, "Secret reasoning 1"));
            CHECK(!contains(prompt, "Inline 1"));
            CHECK(!contains(prompt, "Inline 2"));
            CHECK(contains(prompt, "Final 1"));
            CHECK(contains(prompt, "Final 2"));
            CHECK(contains(prompt, "Keep <think>literal</think> in user message."));
        }
    }

    // 6c. Precedence: `chat_template_kwargs.preserve_thinking: true` overrides top-level `preserve_thinking: false`
    {
        const std::string body = R"({
            "preserve_thinking": false,
            "chat_template_kwargs": {"preserve_thinking": true},
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "reasoning_content": "Keep me!", "content": "Hello"},
                {"role": "user", "content": "Next"}
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.preserve_thinking == true);
        CHECK(req.messages[1].reasoning_content == "Keep me!");
    }

    // 6d. Anthropic `/v1/messages` style `thinking` content block with `chat_template_kwargs.preserve_thinking: false`
    {
        const std::string body = R"({
            "chat_template_kwargs": {"preserve_thinking": false},
            "messages": [
                {"role": "user", "content": "Inspect main.cpp"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Internal Anthropic thinking block"},
                        {"type": "text", "text": "Inspecting main.cpp."}
                    ]
                },
                {"role": "user", "content": "Continue"}
            ]
        })";
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.preserve_thinking == false);
        CHECK(req.messages[1].reasoning_content.empty());
        CHECK(req.messages[1].content == "Inspecting main.cpp.");
    }

    std::printf("[PASS] 6/7 OptcHttpServer chat_template_kwargs.preserve_thinking parsing & runner-transparent wiring\n");
}

// 7. Live loopback HTTP test: `/v1/chat/completions` + `/tokenize` end-to-end
static void test_loopback_http_preserve_thinking() {
    using namespace optc;

    std::string seen_tokenize_text;
    bool last_req_preserve = true;
    std::string last_asst_reasoning;

    auto q4 = create_chat_template("qwen4");
    OptcHttpServer srv(
        "Qwen4-35B-A3B-MDD",
        [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            last_req_preserve = req.preserve_thinking;
            last_asst_reasoning = (req.messages.size() >= 2) ? req.messages[1].reasoning_content : "";
            cb("ok</think>\n\nDone.");
            GenerateStats st;
            st.prompt_tokens = 32;
            st.completion_tokens = 4;
            st.finish_reason = "stop";
            return st;
        },
        "qwen4",
        q4);
    srv.set_tokenize_cb([&](const std::string& text) -> std::vector<int32_t> {
        seen_tokenize_text = text;
        return {1, 2, 3};
    });

    CHECK(srv.bind_and_listen("127.0.0.1", 0));
    const int port = srv.bound_port();
    std::thread th([&]() { srv.serve_forever(); });

    auto post_json = [&](const std::string& path, const std::string& body) -> std::string {
        const std::string http =
            "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        return http_request_loopback(port, http);
    };

    // 7a. Default `/tokenize` preserves historical thinking
    const std::string body_default = R"({
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "reasoning_content": "Historical Chain A", "content": "A1"},
            {"role": "user", "content": "Q2"}
        ]
    })";
    const std::string r1 = post_json("/tokenize", body_default);
    CHECK(contains(r1, "200 OK"));
    CHECK(contains(seen_tokenize_text, "<think>\nHistorical Chain A\n</think>\n\nA1<|im_end|>\n"));

    // 7b. `/tokenize` with `chat_template_kwargs.preserve_thinking: false` strips historical thinking
    const std::string body_strip = R"({
        "chat_template_kwargs": {"preserve_thinking": false},
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "reasoning_content": "Historical Chain A", "content": "A1"},
            {"role": "user", "content": "Q2"}
        ]
    })";
    const std::string r2 = post_json("/tokenize", body_strip);
    CHECK(contains(r2, "200 OK"));
    CHECK(!contains(seen_tokenize_text, "Historical Chain A"));
    CHECK(contains(seen_tokenize_text, "<|im_start|>assistant\nA1<|im_end|>\n"));
    CHECK(!contains(seen_tokenize_text, "</think>"));

    // 7c. `/v1/chat/completions` default vs explicit false
    const std::string r3 = post_json("/v1/chat/completions", body_default);
    CHECK(contains(r3, "200 OK"));
    CHECK(last_req_preserve == true);
    CHECK(last_asst_reasoning == "Historical Chain A");

    const std::string r4 = post_json("/v1/chat/completions", body_strip);
    CHECK(contains(r4, "200 OK"));
    CHECK(last_req_preserve == false);
    CHECK(last_asst_reasoning.empty());

    srv.stop();
    th.join();

    std::printf("[PASS] 7/7 Live loopback HTTP /tokenize & /v1/chat/completions preserve_thinking wiring\n");
}

int main() {
    test_strip_thinking_blocks_unit();
    test_qwen4_preserve_thinking();
    test_flash_next_preserve_thinking();
    test_muse_preserve_thinking();
    test_mistral_preserve_thinking();
    test_http_request_parsing_preserve_thinking();
    test_loopback_http_preserve_thinking();
    std::printf("[ALL PASS] test_ud35_preserve_thinking (7/7 suites passed)\n");
    return 0;
}
