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

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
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

    // Verify gpu_logprob_pod_to_step() matches compute_token_logprob_step_from_logits() exactly
    GpuTokenLogprobPod pod;
    pod.chosen_id      = s.token_id;
    pod.chosen_logprob = s.logprob;
    pod.top_k          = static_cast<int32_t>(s.top_logprobs.size());
    for (size_t j = 0; j < s.top_logprobs.size(); ++j) {
        pod.top_ids[j]      = s.top_logprobs[j].token_id;
        pod.top_logprobs[j] = s.top_logprobs[j].logprob;
    }
    const TokenLogprobStep from_pod = gpu_logprob_pod_to_step(pod, static_cast<int>(logits.size()), dec);
    CHECK(from_pod.token_id == s.token_id);
    CHECK(from_pod.token == s.token);
    CHECK(std::fabs(from_pod.logprob - s.logprob) < 1e-6f);
    CHECK(from_pod.top_logprobs.size() == s.top_logprobs.size());
    for (size_t j = 0; j < s.top_logprobs.size(); ++j) {
        CHECK(from_pod.top_logprobs[j].token_id == s.top_logprobs[j].token_id);
        CHECK(from_pod.top_logprobs[j].token == s.top_logprobs[j].token);
        CHECK(std::fabs(from_pod.top_logprobs[j].logprob - s.top_logprobs[j].logprob) < 1e-6f);
    }

    std::printf("[PASS] compute_token_logprob_step_from_logits & gpu_logprob_pod_to_step (FP64 LSE, +1000 shift, NaN/-Inf, tie-break, clamp<=20)\n");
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

// ============================================================================
// MockBatchLogprobsRunner: exercises BatchCapabilities::supports_batch_logprobs
// through BatchScheduler (both false -> solo_only AND true -> concurrent c=4 BATCH!)
// ============================================================================
class MockBatchLogprobsRunner final : public IModelRunner {
public:
    static constexpr int kVocabSize = 256;

    bool enable_batch_logprobs = true;
    std::atomic<bool> hold_solo_gate{false};
    std::atomic<bool> entered_solo{false};
    std::atomic<int>  solo_logprob_calls{0};
    std::atomic<int>  batch_step_calls{0};
    std::atomic<int>  max_concurrent_logprob_ops{0};
    mutable std::atomic<int> raw_decode_calls{0};

    struct SlotState {
        bool occupied     = false;
        bool logprobs     = false;
        int  top_logprobs = 0;
        int  prompt_len   = 0;
        int  step_emitted = 0;
        int  tag          = 0;
    };

    mutable std::mutex mu_;
    SlotState slots_[8]{};

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id    = "D5-MockBatchLogprobs";
        ri.arch_family = "mock_batch_lp";
        ri.max_context = 4096;
        ri.vocab_size  = kVocabSize;
        return ri;
    }

    bool supports_continuous_batching() const noexcept override { return true; }

    BatchCapabilities batch_capabilities() const override {
        BatchCapabilities c;
        c.supports_continuous_batching = true;
        c.supports_solo_promotion      = false;
        c.supports_batch_speculation   = true;
        c.supports_batch_logprobs      = enable_batch_logprobs;
        c.max_slots_hardware           = 8;
        c.max_slots_configured         = 8;
        c.context_pool_tokens          = 8192;
        c.kv_page_tokens               = 512;
        c.total_kv_pages               = 16;
        c.recommended_b_tok            = 512;
        c.max_prefill_b_tok            = 512;
        return c;
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        (void)err_out;
        out_tokens.clear();
        const int tag = static_cast<int>((req.seed > 0) ? (req.seed & 0x3Fu) : 1u);
        out_tokens.push_back(10 + tag);
        out_tokens.push_back(20 + tag);
        out_tokens.push_back(30 + tag);
        return true;
    }

    bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const override
    {
        (void)utf8_carry;
        out_piece = "T" + std::to_string(token_id) + " ";
        return true;
    }

    std::string decode_single_token_raw(int32_t token_id) const override {
        raw_decode_calls.fetch_add(1, std::memory_order_relaxed);
        return "RAW_" + std::to_string(token_id);
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return token_id == 0;
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (init.slot_id < 0 || init.slot_id >= 8) {
            err_out = "slot_id out of range";
            return false;
        }
        auto& sl = slots_[init.slot_id];
        sl.occupied     = true;
        sl.logprobs     = init.logprobs;
        sl.top_logprobs = init.top_logprobs;
        sl.prompt_len   = static_cast<int>(init.prompt_tokens.size());
        sl.step_emitted = 0;
        sl.tag          = init.prompt_tokens.empty() ? 1 : (init.prompt_tokens[0] - 10);
        out_cache_n     = 0;
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= 0 && slot_id < 8) {
            slots_[slot_id] = SlotState{};
        }
    }

    static GpuTokenLogprobPod make_deterministic_pod(int32_t chosen_id, int top_k) {
        GpuTokenLogprobPod pod;
        pod.chosen_id      = chosen_id;
        pod.chosen_logprob = -0.25f;
        const int k        = (std::max)(0, (std::min)(top_k, kMaxTopLogprobs));
        pod.top_k          = k;
        for (int j = 0; j < k; ++j) {
            pod.top_ids[j]      = (j == 0) ? chosen_id : ((chosen_id + j) % (kVocabSize - 1) + 1);
            pod.top_logprobs[j] = -0.25f - static_cast<float>(j) * 0.5f;
        }
        return pod;
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        std::lock_guard<std::mutex> lk(mu_);
        batch_step_calls.fetch_add(1, std::memory_order_relaxed);
        BatchStepResult res;
        res.ok = true;
        res.step_ms = 0.2;

        int lp_ops_in_step = 0;
        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0 || op.slot_id >= 8) continue;
            auto& sl = slots_[op.slot_id];
            CHECK(sl.occupied);

            // Verify BatchScheduler sets logprobs/top_logprobs and disables allow_spec on logprobs slots!
            if (op.emit_logits) {
                CHECK(op.logprobs == sl.logprobs);
                if (op.logprobs) {
                    CHECK(op.top_logprobs == sl.top_logprobs);
                    CHECK(op.allow_spec == false);
                    ++lp_ops_in_step;
                }
            }

            BatchStepSlotOutput out;
            out.slot_id = op.slot_id;
            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                out.new_pos = op.start_pos + op.n_tokens;
            } else {
                out.new_pos = op.start_pos + 1;
            }
            if (op.emit_logits) {
                const int32_t tok = 40 + ((sl.tag * 17 + sl.step_emitted) % 180);
                out.n_emitted         = 1;
                out.emitted_tokens[0] = tok;
                out.hit_eos           = false;
                if (op.logprobs) {
                    out.emitted_logprobs.push_back(make_deterministic_pod(tok, op.top_logprobs));
                }
                sl.step_emitted += 1;
                res.decode_tokens_emitted += 1;
            }
            res.slot_outputs.push_back(std::move(out));
        }

        int prev = max_concurrent_logprob_ops.load(std::memory_order_relaxed);
        while (lp_ops_in_step > prev &&
               !max_concurrent_logprob_ops.compare_exchange_weak(prev, lp_ops_in_step)) {
        }
        return res;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        entered_solo.store(true, std::memory_order_release);
        if (req.logprobs) {
            solo_logprob_calls.fetch_add(1, std::memory_order_relaxed);
        }
        while (hold_solo_gate.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        GenerateStats st;
        st.prompt_tokens = 3;
        const int n = (std::max)(1, (std::min)(req.max_tokens, 4));
        for (int i = 0; i < n; ++i) {
            const int32_t tok = 50 + i;
            if (req.logprobs) {
                const auto pod = make_deterministic_pod(tok, req.top_logprobs);
                TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                    pod, kVocabSize, [&](int32_t id) { return decode_single_token_raw(id); });
                if (req.on_token_logprob) req.on_token_logprob(lstep);
                st.token_logprobs.push_back(std::move(lstep));
            }
            st.completion_tokens += 1;
            if (cb && !cb("S" + std::to_string(tok) + " ")) break;
        }
        st.finish_reason = "length";
        return st;
    }

    std::string telemetry_extra_json() const override { return ""; }
    void clear_caches_and_reset_sampling() override {}
    RunnerDiagnostics diagnostics() override { return {}; }
    bool verify_graph_determinism(int, int, std::string&) override { return true; }
    void start_background_warmup() override {}
    void stop_background_warmup() override {}
};

static void test_batch_scheduler_concurrent_c4_logprobs() {
    // 1. Default supports_batch_logprobs=false MUST keep solo_only fallback!
    {
        MockBatchLogprobsRunner runner;
        runner.enable_batch_logprobs = false;
        BatchScheduler sched(&runner, BatchSchedulerConfig{});
        sched.start();

        GenerateRequest req;
        req.max_tokens   = 3;
        req.logprobs     = true;
        req.top_logprobs = 4;
        req.messages.push_back(ChatMessage{"user", "solo fallback"});
        RequestProgress prog;
        std::string text;
        const IngressSubmitOutcome out = sched.execute_request(
            req, prog,
            [&](const std::string& p) { text += p; return true; },
            nullptr);
        CHECK(out.reject == IngressRejectKind::kNone);
        CHECK(runner.solo_logprob_calls.load() == 1);
        CHECK(runner.batch_step_calls.load() == 0);
        CHECK(out.stats.token_logprobs.size() == 3);
        sched.stop();
        std::printf("[PASS] BatchScheduler (supports_batch_logprobs=false) keeps solo_only fallback\n");
    }

    // 2. supports_batch_logprobs=true executes c=4 concurrent logprobs requests in BATCH mode!
    {
        MockBatchLogprobsRunner runner;
        runner.enable_batch_logprobs = true;
        runner.hold_solo_gate.store(true, std::memory_order_release);

        BatchSchedulerConfig scfg;
        scfg.max_slots = 8;
        BatchScheduler sched(&runner, scfg);
        sched.start();

        // Hold SOLO briefly with a non-logprobs gate request so all 4 logprobs requests queue together
        // and immediately enter BATCH mode at c=4!
        std::thread gate_thr([&]() {
            GenerateRequest greq;
            greq.max_tokens = 1;
            greq.logprobs   = false;
            greq.messages.push_back(ChatMessage{"user", "gate"});
            RequestProgress gprog;
            const auto gout = sched.execute_request(
                greq, gprog, [](const std::string&) { return true; }, nullptr);
            CHECK(gout.reject == IngressRejectKind::kNone);
        });
        while (!runner.entered_solo.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        constexpr int kC = 4;
        const int top_ks[kC] = {4, 6, 8, 12};
        const int max_toks[kC] = {6, 8, 5, 7};
        std::vector<std::thread> workers;
        std::vector<IngressSubmitOutcome> outcomes(kC);
        std::vector<std::vector<TokenLogprobStep>> streamed_lps(kC);
        std::vector<std::string> texts(kC);

        for (int i = 0; i < kC; ++i) {
            workers.emplace_back([&, i]() {
                GenerateRequest req;
                req.seed         = static_cast<uint64_t>(i + 1);
                req.max_tokens   = max_toks[i];
                req.logprobs     = true;
                req.top_logprobs = top_ks[i];
                req.stream       = (i % 2 == 1);
                req.messages.push_back(ChatMessage{"user", "batch lp " + std::to_string(i)});
                if (req.stream) {
                    req.on_token_logprob = [&, i](const TokenLogprobStep& s) {
                        streamed_lps[static_cast<size_t>(i)].push_back(s);
                    };
                }
                RequestProgress prog;
                outcomes[static_cast<size_t>(i)] = sched.execute_request(
                    req, prog,
                    [&, i](const std::string& piece) {
                        texts[static_cast<size_t>(i)] += piece;
                        return true;
                    },
                    nullptr);
            });
        }

        // Wait until all 4 logprobs requests are waiting in queue, then release gate!
        while (sched.telemetry_snapshot().queued_requests < kC) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        runner.hold_solo_gate.store(false, std::memory_order_release);

        gate_thr.join();
        for (auto& w : workers) w.join();

        CHECK(runner.solo_logprob_calls.load() == 0);
        CHECK(runner.batch_step_calls.load() > 0);
        CHECK(runner.max_concurrent_logprob_ops.load() == kC);
        CHECK(runner.raw_decode_calls.load() > 0);

        for (int i = 0; i < kC; ++i) {
            const auto& out = outcomes[static_cast<size_t>(i)];
            CHECK(out.reject == IngressRejectKind::kNone);
            CHECK(out.http_status == 200);
            CHECK(out.stats.completion_tokens == max_toks[i]);
            CHECK(static_cast<int>(out.stats.token_logprobs.size()) == max_toks[i]);
            CHECK(!texts[static_cast<size_t>(i)].empty());
            for (int step = 0; step < max_toks[i]; ++step) {
                const auto& ls = out.stats.token_logprobs[static_cast<size_t>(step)];
                const int32_t expected_tok = 40 + (((i + 1) * 17 + step) % 180);
                CHECK(ls.token_id == expected_tok);
                CHECK(ls.token == "RAW_" + std::to_string(expected_tok));
                CHECK(std::fabs(ls.logprob - (-0.25f)) < 1e-5f);
                CHECK(static_cast<int>(ls.top_logprobs.size()) == top_ks[i]);
                CHECK(ls.top_logprobs[0].token_id == expected_tok);
                CHECK(ls.top_logprobs[0].token == "RAW_" + std::to_string(expected_tok));
                for (int j = 1; j < top_ks[i]; ++j) {
                    CHECK(ls.top_logprobs[static_cast<size_t>(j)].logprob <
                          ls.top_logprobs[static_cast<size_t>(j - 1)].logprob);
                }
            }
            if (i % 2 == 1) {
                CHECK(static_cast<int>(streamed_lps[static_cast<size_t>(i)].size()) == max_toks[i]);
                for (int step = 0; step < max_toks[i]; ++step) {
                    CHECK(streamed_lps[static_cast<size_t>(i)][static_cast<size_t>(step)].token_id ==
                          out.stats.token_logprobs[static_cast<size_t>(step)].token_id);
                }
            }
        }

        sched.stop();
        std::printf("[PASS] BatchScheduler (supports_batch_logprobs=true) concurrent c=4 batched logprobs (max_c=%d, steps=%d)\n",
                    runner.max_concurrent_logprob_ops.load(), runner.batch_step_calls.load());
    }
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
    test_batch_scheduler_concurrent_c4_logprobs();

    std::printf("[PASS] ALL Track D5 Server API & top_logprobs CPU checks passed!\n");
    return 0;
}
