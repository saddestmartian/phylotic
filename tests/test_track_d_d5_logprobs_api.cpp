// Pure C++20 L0 CPU Unit & Loopback Integration Test for Track D5 Server API & `top_logprobs` Enabler
// (`test_track_d_d5_logprobs_api.cpp`) — ZERO CUDA required!
//
// Verifies:
//   1. `compute_token_logprob_step_from_logits()` numerical exactness (FP64 LSE, +1000 overflow shift,
//      NaN/-Inf resilience, top_k=0/5/20/clamped, descending order, tie-break, non-top chosen token)
//   2. `GenerateRequest` JSON parsing for `logprobs`, `top_logprobs`, `echo`, and `/v1/completions` `prompt`
//   3. `POST /v1/chat/completions` non-streaming & SSE streaming with `logprobs: false` (untouched) and
//      `logprobs: true, top_logprobs: K` (exact OpenAI `choices[0].logprobs.content[]` schema)
//   4. `POST /v1/completions` raw prompt bypass (no chat template), `echo`, `stop`, `logprobs`, non-stream & SSE
//   5. `POST /v1/tokenize` and `/tokenize` alias for `content`, `prompt`, and `messages` payloads + 400 guards
//   6. `BatchScheduler` integration (`req.logprobs == true` executes via SOLO path preserving `token_logprobs`)
//   7. Optional `--dump-chat-logprobs <file>` hook to feed real HTTP JSON straight into Python
//      `tools/collect_onpolicy_traces.py::parse_openai_logprobs_trace(..., require_logprobs=True)`

#include "optc/batch_scheduler.hpp"
#include "optc/chat_template.hpp"
#include "optc/http_server.hpp"
#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

// Pure-CPU stubs so `runner_factory.cpp` links with ZERO CUDA dependencies.
namespace optc {
std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error("stub");
}
std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error("stub");
}
std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error("stub");
}
} // namespace optc

static std::string http_request(int port, const std::string& raw_req) {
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
    char buf[8192];
    int n;
    while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
    optc_close_sock(cs);
    return resp;
}

static std::string http_post(int port, const std::string& path, const std::string& body) {
    const std::string req =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    return http_request(port, req);
}

static std::string http_body(const std::string& resp) {
    const size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

static std::vector<std::string> split_sse_data_events(const std::string& body) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) nl = body.size();
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            out.push_back(line.substr(6));
        }
        pos = (nl < body.size()) ? (nl + 1) : body.size();
    }
    return out;
}

static void test_logprob_extractor_math() {
    // 1. Exact log-softmax with large +1000 shift (overflow stability), NaN/-Inf resilience & tie-breaking
    const std::vector<float> logits = {
        1000.0f, // id 0
        1002.0f, // id 1 (tied for #1)
        1002.0f, // id 2 (tied for #1, deterministic tie-break puts id 1 before id 2)
        999.0f,  // id 3
        1001.0f, // id 4 (#3)
        -std::numeric_limits<float>::infinity(), // id 5
        std::numeric_limits<float>::quiet_NaN(), // id 6
        998.0f   // id 7
    };
    auto dec = [](int32_t id) -> std::string { return "tok_" + std::to_string(id); };

    // Reference LSE in FP64
    const double max_v = 1002.0;
    const double sum_exp =
        std::exp(1000.0 - max_v) + std::exp(1002.0 - max_v) + std::exp(1002.0 - max_v) +
        std::exp(999.0 - max_v) + std::exp(1001.0 - max_v) + std::exp(998.0 - max_v);
    const double lse = max_v + std::log(sum_exp);

    // Choose non-top token id=7, request top_k=4
    const TokenLogprobStep s = compute_token_logprob_step_from_logits(
        logits.data(), static_cast<int>(logits.size()), /*chosen_id=*/7, /*top_k=*/4, dec);
    CHECK(s.token_id == 7);
    CHECK(s.token == "tok_7");
    CHECK(std::fabs(static_cast<double>(s.logprob) - (998.0 - lse)) < 1e-5);
    CHECK(s.top_logprobs.size() == 4);
    CHECK(s.top_logprobs[0].token_id == 1 && s.top_logprobs[0].token == "tok_1");
    CHECK(s.top_logprobs[1].token_id == 2 && s.top_logprobs[1].token == "tok_2");
    CHECK(s.top_logprobs[2].token_id == 4 && s.top_logprobs[2].token == "tok_4");
    CHECK(s.top_logprobs[3].token_id == 0 && s.top_logprobs[3].token == "tok_0");
    CHECK(std::fabs(static_cast<double>(s.top_logprobs[0].logprob) - (1002.0 - lse)) < 1e-5);
    CHECK(s.top_logprobs[0].logprob >= s.top_logprobs[1].logprob);
    CHECK(s.top_logprobs[1].logprob > s.top_logprobs[2].logprob);
    CHECK(s.top_logprobs[2].logprob > s.top_logprobs[3].logprob);

    // top_k = 0 -> chosen logprob still computed, top_logprobs empty
    const TokenLogprobStep s0 = compute_token_logprob_step_from_logits(
        logits.data(), static_cast<int>(logits.size()), /*chosen_id=*/1, /*top_k=*/0, dec);
    CHECK(s0.top_logprobs.empty());
    CHECK(std::fabs(static_cast<double>(s0.logprob) - (1002.0 - lse)) < 1e-5);

    // Large vocab + top_k > 20 clamped to kMaxTopLogprobs (20)
    std::vector<float> big_logits(64);
    for (int i = 0; i < 64; ++i) big_logits[static_cast<size_t>(i)] = static_cast<float>(i) * 0.1f;
    const TokenLogprobStep s20 = compute_token_logprob_step_from_logits(
        big_logits.data(), 64, 63, 99, dec);
    CHECK(s20.top_logprobs.size() == static_cast<size_t>(kMaxTopLogprobs));
    CHECK(s20.top_logprobs[0].token_id == 63);
    CHECK(s20.top_logprobs[19].token_id == 44);
    double prob_sum = 0.0;
    for (const auto& e : s20.top_logprobs) prob_sum += std::exp(static_cast<double>(e.logprob));
    CHECK(prob_sum > 0.0 && prob_sum <= 1.0 + 1e-5);

    std::printf("[PASS] compute_token_logprob_step_from_logits (FP64 LSE, +1000 shift, NaN/-Inf, tie-break, clamp<=20)\n");
}

static void test_request_parsing() {
    {
        GenerateRequest req;
        const std::string j = R"({"model":"m","logprobs":true,"top_logprobs":8,"messages":[{"role":"user","content":"hi"}]})";
        CHECK(OptcHttpServer::parse_request_json_checked(j, "def", req));
        CHECK(req.logprobs == true);
        CHECK(req.top_logprobs == 8);
        CHECK(req.use_raw_prompt == false);
    }
    {
        GenerateRequest req;
        const std::string j = R"({"model":"m","logprobs":true,"top_logprobs":99,"messages":[{"role":"user","content":"hi"}]})";
        CHECK(OptcHttpServer::parse_request_json_checked(j, "def", req));
        CHECK(req.logprobs == true);
        CHECK(req.top_logprobs == kMaxTopLogprobs);
    }
    {
        GenerateRequest req;
        const std::string j = R"({"model":"m","prompt":"Raw hello","max_tokens":12,"logprobs":5,"echo":true,"stop":["END"]})";
        CHECK(OptcHttpServer::parse_completions_request_json_checked(j, "def", req));
        CHECK(req.use_raw_prompt == true);
        CHECK(req.raw_prompt == "Raw hello");
        CHECK(req.enable_thinking == false);
        CHECK(req.logprobs == true);
        CHECK(req.top_logprobs == 5);
        CHECK(req.echo == true);
        CHECK(req.stop.size() == 1 && req.stop[0] == "END");
    }
    {
        GenerateRequest req;
        const std::string missing_prompt = R"({"model":"m","max_tokens":12})";
        CHECK(!OptcHttpServer::parse_completions_request_json_checked(missing_prompt, "def", req));
    }
    std::printf("[PASS] Request JSON parsing (logprobs, top_logprobs clamp, /v1/completions prompt/echo)\n");
}

static void test_http_server_d5_endpoints(const std::string& tok_path, const std::string& dump_chat_lp_path) {
    auto tok = std::shared_ptr<ITokenizer>(create_tokenizer("qwen4_bpe"));
    CHECK(tok->load_from_file(tok_path));
    auto chat_tmpl = create_chat_template("qwen4");

    ServerConfig cfg;
    cfg.model_id_override = "D5-Test-TokenizerOnly";
    cfg.max_ctx_override  = 4096;
    auto runner = create_model_runner(cfg, tok, nullptr, chat_tmpl, nullptr);
    CHECK(runner != nullptr);

    BatchScheduler sched(runner.get(), BatchSchedulerConfig::from_server_config(cfg));
    sched.start();

    OptcHttpServer srv(
        runner->info().model_id,
        [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            return runner->generate(req, std::move(cb));
        },
        runner->info().arch_family,
        chat_tmpl);
    srv.set_batch_ingress(&sched);
    srv.set_tokenize_cb([tok](const std::string& text) -> std::vector<int32_t> {
        return tok->encode(text);
    });

    CHECK(srv.bind_and_listen("127.0.0.1", 0));
    const int port = srv.bound_port();
    std::thread srv_thr([&]() { srv.serve_forever(); });

    // -------------------------------------------------------------------------
    // 1. POST /v1/chat/completions with logprobs: false -> no logprobs key emitted
    // -------------------------------------------------------------------------
    {
        const std::string body =
            R"({"model":"D5-Test-TokenizerOnly","max_tokens":8,"enable_thinking":false,"stream":false,"logprobs":false,"messages":[{"role":"user","content":"Hello"}]})";
        const std::string resp = http_post(port, "/v1/chat/completions", body);
        CHECK(resp.find("200 OK") != std::string::npos);
        const std::string b = http_body(resp);
        JsonVal js;
        CHECK(OptcHttpServer::parse_json_root_public(b, js) && js.kind == JsonVal::JObj);
        const JsonVal* ch0 = &js.get("choices")->arr[0];
        CHECK(ch0->get("logprobs") == nullptr);
        std::printf("[PASS] POST /v1/chat/completions (logprobs:false) leaves response untouched\n");
    }

    // -------------------------------------------------------------------------
    // 2. POST /v1/chat/completions with logprobs: true, top_logprobs: 6 (non-streaming)
    // -------------------------------------------------------------------------
    {
        const std::string body =
            R"({"model":"D5-Test-TokenizerOnly","max_tokens":10,"enable_thinking":false,"stream":false,"logprobs":true,"top_logprobs":6,"messages":[{"role":"user","content":"Trace me!"}]})";
        const std::string resp = http_post(port, "/v1/chat/completions", body);
        CHECK(resp.find("200 OK") != std::string::npos);
        const std::string b = http_body(resp);
        if (!dump_chat_lp_path.empty()) {
            std::ofstream ofs(dump_chat_lp_path, std::ios::binary);
            CHECK(ofs.good());
            ofs << b;
        }
        JsonVal js;
        CHECK(OptcHttpServer::parse_json_root_public(b, js) && js.kind == JsonVal::JObj);
        const JsonVal* choices = js.get("choices");
        CHECK(choices && choices->kind == JsonVal::JArr && choices->arr.size() == 1);
        const JsonVal& ch0 = choices->arr[0];
        const JsonVal* msg = ch0.get("message");
        CHECK(msg && msg->get("content") && !msg->get("content")->str.empty());
        const JsonVal* lp = ch0.get("logprobs");
        CHECK(lp && lp->kind == JsonVal::JObj);
        const JsonVal* lp_content = lp->get("content");
        CHECK(lp_content && lp_content->kind == JsonVal::JArr && lp_content->arr.size() == 10);
        for (const auto& item : lp_content->arr) {
            CHECK(item.get("token") && item.get("token")->kind == JsonVal::JStr);
            CHECK(item.get("logprob") && item.get("logprob")->kind == JsonVal::JNum && item.get("logprob")->num <= 0.0);
            const JsonVal* top = item.get("top_logprobs");
            CHECK(top && top->kind == JsonVal::JArr && top->arr.size() == 6);
            double prev_lp = 1.0;
            for (const auto& te : top->arr) {
                CHECK(te.get("token") && te.get("token")->kind == JsonVal::JStr);
                CHECK(te.get("logprob") && te.get("logprob")->kind == JsonVal::JNum);
                CHECK(te.get("logprob")->num <= 0.0);
                CHECK(te.get("logprob")->num <= prev_lp + 1e-6);
                prev_lp = te.get("logprob")->num;
            }
            // Chosen token is rank-0 in mock distribution
            CHECK(top->arr[0].get("token")->str == item.get("token")->str);
        }
        std::printf("[PASS] POST /v1/chat/completions (non-streaming logprobs:true, top_logprobs:6)\n");
    }

    // -------------------------------------------------------------------------
    // 3. POST /v1/chat/completions with logprobs: true, top_logprobs: 4 (SSE streaming)
    // -------------------------------------------------------------------------
    {
        const std::string body =
            R"({"model":"D5-Test-TokenizerOnly","max_tokens":8,"enable_thinking":false,"stream":true,"logprobs":true,"top_logprobs":4,"messages":[{"role":"user","content":"Stream trace"}]})";
        const std::string resp = http_post(port, "/v1/chat/completions", body);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("text/event-stream") != std::string::npos);
        const auto events = split_sse_data_events(http_body(resp));
        CHECK(!events.empty() && events.back() == "[DONE]");

        int total_lp_items = 0;
        std::string streamed_text;
        for (size_t i = 0; i + 1 < events.size(); ++i) {
            JsonVal ev;
            CHECK(OptcHttpServer::parse_json_root_public(events[i], ev) && ev.kind == JsonVal::JObj);
            CHECK(ev.get("object") && ev.get("object")->str == "chat.completion.chunk");
            const JsonVal& c0 = ev.get("choices")->arr[0];
            if (const auto* d = c0.get("delta"); d && d->get("content")) {
                streamed_text += d->get("content")->str;
            }
            if (const auto* lp = c0.get("logprobs"); lp && lp->kind == JsonVal::JObj) {
                const JsonVal* arr = lp->get("content");
                CHECK(arr && arr->kind == JsonVal::JArr);
                for (const auto& it : arr->arr) {
                    CHECK(it.get("token") && it.get("logprob") && it.get("top_logprobs"));
                    CHECK(it.get("top_logprobs")->arr.size() == 4);
                    ++total_lp_items;
                }
            }
        }
        CHECK(!streamed_text.empty());
        CHECK(total_lp_items == 8);
        std::printf("[PASS] POST /v1/chat/completions (SSE streaming logprobs:true, top_logprobs:4 -> %d items)\n", total_lp_items);
    }

    // -------------------------------------------------------------------------
    // 4. POST /v1/completions (non-streaming: raw prompt bypass, echo, logprobs, stop)
    // -------------------------------------------------------------------------
    {
        const std::string raw_prompt = "RawPromptXYZ";
        const size_t expected_prompt_toks = tok->encode(raw_prompt).size();
        const std::string body =
            R"({"model":"D5-Test-TokenizerOnly","prompt":"RawPromptXYZ","max_tokens":8,"temperature":0.0,"logprobs":3,"echo":true,"stream":false})";
        const std::string resp = http_post(port, "/v1/completions", body);
        CHECK(resp.find("200 OK") != std::string::npos);
        JsonVal js;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(resp), js) && js.kind == JsonVal::JObj);
        CHECK(js.get("object") && js.get("object")->str == "text_completion");
        CHECK(static_cast<size_t>(js.get("usage")->get("prompt_tokens")->num) == expected_prompt_toks);
        const JsonVal& ch0 = js.get("choices")->arr[0];
        CHECK(ch0.get("text") && ch0.get("text")->str.rfind(raw_prompt, 0) == 0);
        CHECK(ch0.get("text")->str.size() > raw_prompt.size());
        const JsonVal* lp = ch0.get("logprobs");
        CHECK(lp && lp->kind == JsonVal::JObj);
        CHECK(lp->get("tokens")->arr.size() == 8);
        CHECK(lp->get("token_logprobs")->arr.size() == 8);
        CHECK(lp->get("top_logprobs")->arr.size() == 8);
        CHECK(lp->get("text_offset")->arr.size() == 8);
        CHECK(static_cast<size_t>(lp->get("text_offset")->arr[0].num) == raw_prompt.size());
        CHECK(lp->get("top_logprobs")->arr[0].kind == JsonVal::JObj);
        CHECK(lp->get("top_logprobs")->arr[0].obj.size() == 3);

        // Stop sequence test on /v1/completions
        const std::string body_stop =
            R"({"model":"D5-Test-TokenizerOnly","prompt":"RawPromptXYZ","max_tokens":64,"stop":"online","stream":false})";
        const std::string resp_stop = http_post(port, "/v1/completions", body_stop);
        CHECK(resp_stop.find("200 OK") != std::string::npos);
        JsonVal js_stop;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(resp_stop), js_stop));
        CHECK(js_stop.get("choices")->arr[0].get("finish_reason")->str == "stop");
        CHECK(js_stop.get("choices")->arr[0].get("text")->str.find("online") == std::string::npos);

        // Missing prompt -> 400 Bad Request
        const std::string resp_400 = http_post(port, "/v1/completions", R"({"max_tokens":4})");
        CHECK(resp_400.find("400 Bad Request") != std::string::npos);
        std::printf("[PASS] POST /v1/completions (non-streaming raw prompt bypass, echo, logprobs:3, stop, 400 guard)\n");
    }

    // -------------------------------------------------------------------------
    // 5. POST /v1/completions (SSE streaming with echo:true & logprobs:3)
    // -------------------------------------------------------------------------
    {
        const std::string body =
            R"({"model":"D5-Test-TokenizerOnly","prompt":"Prefix: ","max_tokens":6,"logprobs":3,"echo":true,"stream":true})";
        const std::string resp = http_post(port, "/v1/completions", body);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("text/event-stream") != std::string::npos);
        const auto events = split_sse_data_events(http_body(resp));
        CHECK(events.size() >= 3 && events.back() == "[DONE]");

        std::string full_text;
        int lp_tok_count = 0;
        for (size_t i = 0; i + 1 < events.size(); ++i) {
            JsonVal ev;
            CHECK(OptcHttpServer::parse_json_root_public(events[i], ev) && ev.kind == JsonVal::JObj);
            CHECK(ev.get("object") && ev.get("object")->str == "text_completion");
            const JsonVal& c0 = ev.get("choices")->arr[0];
            if (const auto* t = c0.get("text"); t && t->kind == JsonVal::JStr) full_text += t->str;
            if (const auto* lp = c0.get("logprobs"); lp && lp->kind == JsonVal::JObj) {
                const JsonVal* toks = lp->get("tokens");
                CHECK(toks && toks->kind == JsonVal::JArr);
                lp_tok_count += static_cast<int>(toks->arr.size());
                for (const auto& tm : lp->get("top_logprobs")->arr) {
                    CHECK(tm.kind == JsonVal::JObj && tm.obj.size() == 3);
                }
            }
        }
        CHECK(full_text.rfind("Prefix: ", 0) == 0);
        CHECK(full_text.size() > std::string("Prefix: ").size());
        CHECK(lp_tok_count == 6);
        std::printf("[PASS] POST /v1/completions (SSE streaming echo:true, logprobs:3 -> %d tokens)\n", lp_tok_count);
    }

    // -------------------------------------------------------------------------
    // 6. POST /v1/tokenize and POST /tokenize alias (content, prompt, messages, 400)
    // -------------------------------------------------------------------------
    {
        const std::string text = "Hello tokenization world!";
        const auto expected_ids = tok->encode(text);

        // 6a. /v1/tokenize with "content"
        const std::string r_content = http_post(port, "/v1/tokenize", R"({"content":"Hello tokenization world!"})");
        CHECK(r_content.find("200 OK") != std::string::npos);
        JsonVal jc;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(r_content), jc) && jc.kind == JsonVal::JObj);
        CHECK(jc.get("tokens") && jc.get("tokens")->kind == JsonVal::JArr);
        CHECK(jc.get("count") && static_cast<size_t>(jc.get("count")->num) == expected_ids.size());
        CHECK(jc.get("tokens")->arr.size() == expected_ids.size());
        for (size_t i = 0; i < expected_ids.size(); ++i) {
            CHECK(static_cast<int32_t>(jc.get("tokens")->arr[i].num) == expected_ids[i]);
        }

        // 6b. /tokenize alias with "prompt"
        const std::string r_alias = http_post(port, "/tokenize", R"({"prompt":"Hello tokenization world!"})");
        CHECK(r_alias.find("200 OK") != std::string::npos);
        CHECK(http_body(r_alias) == http_body(r_content));

        // 6c. /v1/tokenize with "messages" (applies active chat template!)
        const std::string r_msgs = http_post(
            port, "/v1/tokenize",
            R"({"messages":[{"role":"user","content":"Hello tokenization world!"}]})");
        CHECK(r_msgs.find("200 OK") != std::string::npos);
        JsonVal jm;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(r_msgs), jm) && jm.kind == JsonVal::JObj);
        const std::vector<ChatMessage> cm{{"user", text, "", "", {}}};
        const auto expected_chat_ids = tok->encode(chat_tmpl->format_prompt(cm, true, {}));
        CHECK(static_cast<size_t>(jm.get("count")->num) == expected_chat_ids.size());
        CHECK(expected_chat_ids.size() > expected_ids.size());

        // 6d. /v1/tokenize missing required field -> 400
        const std::string r_bad = http_post(port, "/v1/tokenize", R"({"foo":"bar"})");
        CHECK(r_bad.find("400 Bad Request") != std::string::npos);

        std::printf("[PASS] POST /v1/tokenize & /tokenize alias (content=%zu, prompt=%zu, messages=%zu, 400 guard)\n",
                    expected_ids.size(), expected_ids.size(), expected_chat_ids.size());
    }

    srv.set_batch_ingress(nullptr);
    sched.stop();
    srv.stop();
    srv_thr.join();
}

int main(int argc, char** argv) {
    std::string tok_path = "tests/fixtures/mini_tokenizer.json";
    std::string dump_chat_lp_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tok_path = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-chat-logprobs") == 0 && i + 1 < argc) {
            dump_chat_lp_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--tokenizer <path>] [--dump-chat-logprobs <out.json>]\n", argv[0]);
            return 2;
        }
    }

    test_logprob_extractor_math();
    test_request_parsing();
    test_http_server_d5_endpoints(tok_path, dump_chat_lp_path);

    std::printf("[PASS] ALL Track D5 Server API & top_logprobs CPU checks passed!\n");
    return 0;
}
