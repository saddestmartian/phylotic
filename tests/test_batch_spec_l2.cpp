// Phylotic v3 PR #39 — Batched Speculation L2 Mini E2E Suite (`tests/test_batch_spec_l2.cpp`)
//
// End-to-end verification across ALL FOUR model families (`Qwen4-35B`, `Muse-30B`,
// `Mistral5-Nano-95B`, `Flash-Next-125B`) combining:
//   Part 1 (Deterministic Lockstep In-Process `IModelRunner` Strict Parity Gate):
//     - Zero HTTP arrival-order jitter: admits slots `0..c-1` simultaneously and steps lockstep
//       `BatchStepPlan` (`OPTC_BATCH_SPEC=0` vs `OPTC_BATCH_SPEC=1`) on all 4 real CUDA runners.
//     - Enforces 100% STRICT bit-exact token-ID parity (`exact_cnt == c`, ZERO relaxed fallback!)
//       on Greedy `c=2, 4, 8`, Stochastic `c=4, 8` (`temp=0.7, top_k=40, top_p=0.9, min_p=0.05`,
//       distinct per-slot seeds), and Mixed-CSR `c=4` (1 active penalty slot + 3 spec slots).
//     - Explicitly asserts `spec_rounds > 0 && spec_drafted > 0 && spec_accepted > 0 &&
//       spec_accepted < spec_drafted` on ALL FOUR models so BOTH multi-token accept/commit AND
//       reject/rollback paths execute end-to-end.
//   Part 2 (Real `phylotic-server` HTTP E2E Suite — Win32 & POSIX):
//     - Env policy check: `OPTC_BATCH_SPEC=off` disables all 4; `auto` enables Muse (`c<=8`) and
//       Qwen4 (`c<=3`) while keeping Nano & Flash-Next off; `1` enables all 4 up to `c=8`.
//     - `c=12` auto-disable (asserts `active_slots > 8` observed with 0 spec rounds) & `c=12->c=4` recovery.
//     - Codex B1 regression: 512-token KV page-boundary crossing under speculation + tight `--vram-mb`,
//       and 9+ active slots with 1 slow/backpressured SSE client (`spec_rounds == 0`, zero crash / 500).
//     - Mid-burst edge cases: `max_tokens=5`, stop-string, `<think>` wrap, `c=1->c=2` SSE promotion.
//     - Strict idle VMM reclaim: asserts per-family VMM key is PRESENT and `<= 0.01 MiB` after drain.
//     - Muse opt-in `OPTC_MUSE_SPEC_ALLOW_M4=1` check.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "optc/batch_scheduler.hpp"
#include "optc/chat_template.hpp"
#include "optc/json_mini.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/container.hpp"
#include "optc/runner_factory.hpp"
#include "optc/tokenizer.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace optc;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            char _cbuf[1024];                                                                   \
            std::snprintf(_cbuf, sizeof(_cbuf), "[L2 FAIL] %s:%d: " fmt,                        \
                          __FILE__, __LINE__, ##__VA_ARGS__);                                   \
            std::fprintf(stderr, "%s\n", _cbuf);                                                \
            throw std::runtime_error(_cbuf);                                                    \
        }                                                                                       \
    } while (0)

namespace {

// Sentinel value telling `ServerProc` / `ScopedEnv` to unset an environment variable cleanly.
constexpr const char* kUnsetEnvSentinel = "__OPTC_L2_UNSET__";

static void set_proc_env(const char* key, const char* val) {
#ifdef _WIN32
    if (!val || std::strcmp(val, kUnsetEnvSentinel) == 0) {
        SetEnvironmentVariableA(key, nullptr);
        _putenv_s(key, "");
    } else {
        SetEnvironmentVariableA(key, val);
        _putenv_s(key, val);
    }
#else
    if (!val || std::strcmp(val, kUnsetEnvSentinel) == 0) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(std::string k, const char* val) : key(std::move(k)) {
        if (const char* cur = std::getenv(key.c_str())) {
            had_old = true;
            old_val = cur;
        }
        set_proc_env(key.c_str(), val);
    }
    ~ScopedEnv() {
        set_proc_env(key.c_str(), had_old ? old_val.c_str() : kUnsetEnvSentinel);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ThreadBarrier {
    int count = 0;
    int waiting = 0;
    std::mutex mu;
    std::condition_variable cv;

    explicit ThreadBarrier(int n) : count(n) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu);
        if (++waiting >= count) {
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return waiting >= count; });
        }
    }
};

#ifdef _WIN32
struct WsaInit {
    WsaInit() {
        WSADATA wd{};
        CHECK(WSAStartup(MAKEWORD(2, 2), &wd) == 0, "WSAStartup failed");
    }
    ~WsaInit() { WSACleanup(); }
};
using SockFd = SOCKET;
constexpr SockFd kInvalidSock = INVALID_SOCKET;
inline void close_sock(SockFd s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
struct WsaInit {};
using SockFd = int;
constexpr SockFd kInvalidSock = -1;
inline void close_sock(SockFd s) { if (s >= 0) close(s); }
#endif

static int pick_ephemeral_port() {
    SockFd fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd != kInvalidSock, "socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "bind(0) failed");
#ifdef _WIN32
    int len = sizeof(addr);
#else
    socklen_t len = sizeof(addr);
#endif
    CHECK(getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0, "getsockname failed");
    const int port = static_cast<int>(ntohs(addr.sin_port));
    close_sock(fd);
    return port;
}

static SockFd connect_loopback(int port, int timeout_ms = 60000) {
    SockFd fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kInvalidSock) return kInvalidSock;
#ifdef _WIN32
    DWORD tv = static_cast<DWORD>(timeout_ms);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(fd);
        return kInvalidSock;
    }
    return fd;
}

static bool send_all(SockFd fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
#ifdef _WIN32
        const int n = static_cast<int>(send(fd, data.data() + sent, static_cast<int>(data.size() - sent), 0));
#else
#ifdef MSG_NOSIGNAL
        const int send_flags = MSG_NOSIGNAL;
#else
        const int send_flags = 0;
#endif
        const ssize_t n = send(fd, data.data() + sent, data.size() - sent, send_flags);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

struct HttpResp {
    int status = 0;
    std::string body;
};

static std::string decode_chunked(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) break;
        std::string hex = raw.substr(pos, crlf - pos);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex = hex.substr(0, semi);
        size_t chunk_len = std::strtoull(hex.c_str(), nullptr, 16);
        pos = crlf + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.size()) {
            out.append(raw.data() + pos, raw.size() - pos);
            break;
        }
        out.append(raw.data() + pos, chunk_len);
        pos += chunk_len;
        if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;
    }
    return out;
}

static HttpResp http_request(
    int port,
    const std::string& method,
    const std::string& path,
    const std::string& body = "",
    ThreadBarrier* barrier = nullptr,
    int timeout_ms = 120000)
{
    HttpResp res;
    SockFd fd = connect_loopback(port, timeout_ms);
    if (barrier) barrier->arrive_and_wait();
    if (fd == kInvalidSock) return res;

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Connection: close\r\n";
    if (!body.empty() || method == "POST") {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "\r\n" << body;
    if (!send_all(fd, req.str())) {
        close_sock(fd);
        return res;
    }

    std::string raw;
    char buf[8192];
    for (;;) {
        int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_sock(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return res;
    std::string hdrs = raw.substr(0, hdr_end);
    std::string raw_body = raw.substr(hdr_end + 4);
    size_t sp1 = hdrs.find(' ');
    if (sp1 != std::string::npos) {
        res.status = std::atoi(hdrs.c_str() + sp1 + 1);
    }
    std::string hdrs_low = hdrs;
    for (char& c : hdrs_low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (hdrs_low.find("transfer-encoding: chunked") != std::string::npos) {
        res.body = decode_chunked(raw_body);
    } else {
        res.body = std::move(raw_body);
    }
    return res;
}

struct ChatReq {
    std::string model = "mini";
    std::string prompt;
    int max_tokens = 20;
    double temperature = 0.0;
    int top_k = -1;
    double top_p = -1.0;
    double min_p = -1.0;
    int64_t seed = -1;
    double presence_penalty = 0.0;
    bool enable_thinking = false;
    bool stream = false;
    std::vector<std::string> stop;
};

struct ChatOut {
    int status = 0;
    std::string text;
    std::string reasoning;
    std::string content;
    std::string finish_reason;
    int completion_tokens = 0;
    int prompt_tokens = 0;
};

static std::string build_chat_json(const ChatReq& r) {
    std::ostringstream oss;
    oss << "{\"model\":\"" << json_escape(r.model) << "\""
        << ",\"max_tokens\":" << r.max_tokens
        << ",\"temperature\":" << r.temperature
        << ",\"stream\":" << (r.stream ? "true" : "false")
        << ",\"enable_thinking\":" << (r.enable_thinking ? "true" : "false");
    if (r.top_k > 0) oss << ",\"top_k\":" << r.top_k;
    if (r.top_p > 0.0) oss << ",\"top_p\":" << r.top_p;
    if (r.min_p > 0.0) oss << ",\"min_p\":" << r.min_p;
    if (r.seed >= 0) oss << ",\"seed\":" << r.seed;
    if (r.presence_penalty != 0.0) oss << ",\"presence_penalty\":" << r.presence_penalty;
    if (!r.stop.empty()) {
        oss << ",\"stop\":[";
        for (size_t i = 0; i < r.stop.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(r.stop[i]) << "\"";
        }
        oss << "]";
    }
    oss << ",\"messages\":[{\"role\":\"user\",\"content\":\"" << json_escape(r.prompt) << "\"}]}";
    return oss.str();
}

static ChatOut chat_sync(int port, const ChatReq& r, ThreadBarrier* barrier = nullptr) {
    ChatOut out;
    HttpResp hr = http_request(port, "POST", "/v1/chat/completions", build_chat_json(r), barrier);
    out.status = hr.status;
    if (hr.status != 200) return out;
    JsonVal root;
    if (!parse_json_root_public(hr.body, root)) return out;
    if (const auto* ch = root.get("choices"); ch && ch->kind == JsonVal::JArr && !ch->arr.empty()) {
        const auto& c0 = ch->arr[0];
        if (const auto* fr = c0.get("finish_reason"); fr && fr->kind == JsonVal::JStr) out.finish_reason = fr->str;
        if (const auto* msg = c0.get("message"); msg && msg->kind == JsonVal::JObj) {
            if (const auto* rc = msg->get("reasoning_content"); rc && rc->kind == JsonVal::JStr) out.reasoning = rc->str;
            else if (const auto* r2 = msg->get("reasoning"); r2 && r2->kind == JsonVal::JStr) out.reasoning = r2->str;
            if (const auto* ct = msg->get("content"); ct && ct->kind == JsonVal::JStr) out.content = ct->str;
            out.text = out.reasoning + out.content;
        }
    }
    if (const auto* us = root.get("usage"); us && us->kind == JsonVal::JObj) {
        if (const auto* ct = us->get("completion_tokens"); ct && ct->kind == JsonVal::JNum)
            out.completion_tokens = static_cast<int>(ct->num);
        if (const auto* pt = us->get("prompt_tokens"); pt && pt->kind == JsonVal::JNum)
            out.prompt_tokens = static_cast<int>(pt->num);
    }
    return out;
}

// Streaming SSE request; optional `first_delta_flag` triggers on first delta, optional `slow_pause_ms`
// intentionally stalls socket reads after sending the request to simulate a slow/backpressured client.
static ChatOut chat_sse_client(
    int port,
    ChatReq r,
    std::atomic<bool>* first_delta_flag = nullptr,
    std::mutex* trig_mu = nullptr,
    std::condition_variable* trig_cv = nullptr,
    int slow_pause_ms = 0,
    ThreadBarrier* barrier = nullptr)
{
    r.stream = true;
    ChatOut out;
    SockFd fd = connect_loopback(port, 120000);
    if (barrier) barrier->arrive_and_wait();
    if (fd == kInvalidSock) {
        if (first_delta_flag && trig_mu && trig_cv) {
            { std::lock_guard<std::mutex> lk(*trig_mu); first_delta_flag->store(true); }
            trig_cv->notify_all();
        }
        return out;
    }

    if (slow_pause_ms > 0) {
        int rcv_sz = 1024;
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&rcv_sz), sizeof(rcv_sz));
    }

    const std::string body = build_chat_json(r);
    std::ostringstream req;
    req << "POST /v1/chat/completions HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n" << body;
    if (!send_all(fd, req.str())) {
        close_sock(fd);
        return out;
    }

    if (slow_pause_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(slow_pause_ms));
    }

    std::string pending;
    bool headers_done = false;
    bool triggered = false;
    char buf[4096];
    for (;;) {
        int n = static_cast<int>(recv(fd, buf, slow_pause_ms > 0 ? 128 : sizeof(buf), 0));
        if (n <= 0) break;
        pending.append(buf, static_cast<size_t>(n));
        if (slow_pause_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        if (!headers_done) {
            size_t he = pending.find("\r\n\r\n");
            if (he == std::string::npos) continue;
            std::string hdrs = pending.substr(0, he);
            size_t sp1 = hdrs.find(' ');
            if (sp1 != std::string::npos) out.status = std::atoi(hdrs.c_str() + sp1 + 1);
            pending.erase(0, he + 4);
            headers_done = true;
            if (out.status != 200) break;
        }

        for (;;) {
            size_t nl = pending.find('\n');
            if (nl == std::string::npos) break;
            std::string line = pending.substr(0, nl);
            pending.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) != 0) continue;
            std::string d = line.substr(5);
            while (!d.empty() && d.front() == ' ') d.erase(d.begin());
            if (d == "[DONE]") continue;
            JsonVal obj;
            if (!parse_json_root_public(d, obj)) continue;
            if (const auto* ch = obj.get("choices"); ch && ch->kind == JsonVal::JArr && !ch->arr.empty()) {
                const auto& c0 = ch->arr[0];
                if (const auto* fr = c0.get("finish_reason"); fr && fr->kind == JsonVal::JStr) out.finish_reason = fr->str;
                if (const auto* dl = c0.get("delta"); dl && dl->kind == JsonVal::JObj) {
                    std::string piece;
                    if (const auto* rc = dl->get("reasoning_content"); rc && rc->kind == JsonVal::JStr) {
                        out.reasoning += rc->str; piece += rc->str;
                    } else if (const auto* r2 = dl->get("reasoning"); r2 && r2->kind == JsonVal::JStr) {
                        out.reasoning += r2->str; piece += r2->str;
                    }
                    if (const auto* ct = dl->get("content"); ct && ct->kind == JsonVal::JStr) {
                        out.content += ct->str; piece += ct->str;
                    }
                    if (!piece.empty()) {
                        out.text += piece;
                        ++out.completion_tokens;
                        if (!triggered && first_delta_flag && trig_mu && trig_cv) {
                            triggered = true;
                            { std::lock_guard<std::mutex> lk(*trig_mu); first_delta_flag->store(true); }
                            trig_cv->notify_all();
                        }
                    }
                }
            }
        }
    }
    close_sock(fd);
    if (!triggered && first_delta_flag && trig_mu && trig_cv) {
        { std::lock_guard<std::mutex> lk(*trig_mu); first_delta_flag->store(true); }
        trig_cv->notify_all();
    }
    return out;
}

static JsonVal get_json(int port, const std::string& path) {
    HttpResp hr = http_request(port, "GET", path);
    CHECK(hr.status == 200, "GET %s failed: HTTP %d body=%s", path.c_str(), hr.status, hr.body.c_str());
    JsonVal root;
    CHECK(parse_json_root_public(hr.body, root), "GET %s invalid JSON: %s", path.c_str(), hr.body.c_str());
    return root;
}

static uint64_t json_u64(const JsonVal& obj, const char* key, uint64_t def = 0) {
    const auto* v = obj.get(key);
    if (!v || v->kind != JsonVal::JNum) return def;
    return v->has_u64 ? v->u64 : static_cast<uint64_t>(v->num);
}

static double json_f64(const JsonVal& obj, const char* key, double def = 0.0) {
    const auto* v = obj.get(key);
    if (!v || v->kind != JsonVal::JNum) return def;
    return v->num;
}

static double require_json_f64(const JsonVal& obj, const char* key, const char* family, const char* tag) {
    const auto* v = obj.get(key);
    CHECK(v != nullptr && v->kind == JsonVal::JNum,
          "[%s/%s] Required numeric telemetry/health key '%s' is MISSING!", family, tag, key);
    return v->num;
}

static uint64_t require_json_u64(const JsonVal& obj, const char* key, const char* family, const char* tag) {
    const auto* v = obj.get(key);
    CHECK(v != nullptr && v->kind == JsonVal::JNum,
          "[%s/%s] Required integer telemetry/health key '%s' is MISSING!", family, tag, key);
    return v->has_u64 ? v->u64 : static_cast<uint64_t>(v->num);
}

static int run_subprocess_argv(const std::vector<std::string>& argv) {
    CHECK(!argv.empty(), "run_subprocess_argv requires non-empty argv");
#ifdef _WIN32
    std::ostringstream cmd;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmd << " ";
        const bool need_q = argv[i].empty() || argv[i].find_first_of(" \t\"") != std::string::npos;
        if (!need_q) {
            cmd << argv[i];
        } else {
            cmd << "\"";
            for (char c : argv[i]) {
                if (c == '\"') cmd << "\\\"";
                else cmd << c;
            }
            cmd << "\"";
        }
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string mutable_cmd = cmd.str();
    BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi);
    CHECK(ok, "CreateProcessA failed for: %s", mutable_cmd.c_str());
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 1;
    GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(rc);
#else
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
    c_argv.push_back(nullptr);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork() failed for subprocess %s", argv[0].c_str());
    if (pid == 0) {
        execvp(c_argv[0], c_argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
#endif
}

struct ServerProc {
    int port = 0;
#ifdef _WIN32
    HANDLE h_proc = nullptr;
    HANDLE h_job  = nullptr;
    HANDLE h_log  = INVALID_HANDLE_VALUE;
#else
    pid_t pid = -1;
#endif
    std::string log_path;

    ~ServerProc() { stop(); }

    // `batch_spec_env`: e.g. "0", "off", "1", or `kUnsetEnvSentinel` (for Auto mode).
    void start(
        const std::string& server_exe,
        const std::vector<std::string>& args,
        const std::string& batch_spec_env,
        const std::string& log_file,
        const std::vector<std::pair<std::string, std::string>>& extra_env = {},
        int max_slots = 16)
    {
        stop();
        port = pick_ephemeral_port();
        log_path = log_file;

        std::vector<std::string> full_argv;
        full_argv.push_back(server_exe);
        full_argv.push_back("--host");
        full_argv.push_back("127.0.0.1");
        full_argv.push_back("--port");
        full_argv.push_back(std::to_string(port));
        full_argv.push_back("--max-slots");
        full_argv.push_back(std::to_string(max_slots));
        for (const auto& a : args) full_argv.push_back(a);

#ifdef _WIN32
        std::ostringstream cmd;
        for (size_t i = 0; i < full_argv.size(); ++i) {
            if (i > 0) cmd << " ";
            if (full_argv[i].find(' ') != std::string::npos) cmd << "\"" << full_argv[i] << "\"";
            else cmd << full_argv[i];
        }

        std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved_env;
        auto set_temp_env = [&](const std::string& k, const std::string& v) {
            char old_buf[512] = {};
            const DWORD n = GetEnvironmentVariableA(k.c_str(), old_buf, sizeof(old_buf));
            saved_env.push_back({k, {n > 0, std::string(old_buf, n)}});
            if (v == kUnsetEnvSentinel) SetEnvironmentVariableA(k.c_str(), nullptr);
            else SetEnvironmentVariableA(k.c_str(), v.c_str());
        };
        set_temp_env("OPTC_BATCH_SPEC", batch_spec_env);
        for (const auto& kv : extra_env) set_temp_env(kv.first, kv.second);

        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        h_log = CreateFileA(log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = (h_log != INVALID_HANDLE_VALUE) ? h_log : GetStdHandle(STD_OUTPUT_HANDLE);
        si.hStdError  = (h_log != INVALID_HANDLE_VALUE) ? h_log : GetStdHandle(STD_ERROR_HANDLE);
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

        PROCESS_INFORMATION pi{};
        std::string mutable_cmd = cmd.str();
        BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                 CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        for (auto it = saved_env.rbegin(); it != saved_env.rend(); ++it) {
            if (it->second.first) SetEnvironmentVariableA(it->first.c_str(), it->second.second.c_str());
            else SetEnvironmentVariableA(it->first.c_str(), nullptr);
        }

        CHECK(ok, "Failed to launch phylotic-server: %s", mutable_cmd.c_str());
        CloseHandle(pi.hThread);
        h_proc = pi.hProcess;
        h_job = CreateJobObjectA(nullptr, nullptr);
        if (h_job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
            jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(h_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
            AssignProcessToJobObject(h_job, h_proc);
        }
#else
        std::vector<char*> c_argv;
        c_argv.reserve(full_argv.size() + 1);
        for (const auto& a : full_argv) c_argv.push_back(const_cast<char*>(a.c_str()));
        c_argv.push_back(nullptr);

        pid = fork();
        CHECK(pid >= 0, "fork() failed for phylotic-server");
        if (pid == 0) {
            int log_fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (log_fd >= 0) {
                dup2(log_fd, STDOUT_FILENO);
                dup2(log_fd, STDERR_FILENO);
                close(log_fd);
            }
            if (batch_spec_env == kUnsetEnvSentinel) unsetenv("OPTC_BATCH_SPEC");
            else setenv("OPTC_BATCH_SPEC", batch_spec_env.c_str(), 1);
            for (const auto& kv : extra_env) {
                if (kv.second == kUnsetEnvSentinel) unsetenv(kv.first.c_str());
                else setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
            execv(server_exe.c_str(), c_argv.data());
            _exit(127);
        }
#endif

        // Poll /health until ready (max 90s)
        const auto t0 = std::chrono::steady_clock::now();
        bool ready = false;
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(90)) {
#ifdef _WIN32
            if (WaitForSingleObject(h_proc, 0) == WAIT_OBJECT_0) {
                DWORD rc = 0;
                GetExitCodeProcess(h_proc, &rc);
                CHECK(false, "phylotic-server exited prematurely (rc=%lu), log: %s", rc, log_path.c_str());
            }
#else
            int st = 0;
            pid_t w = waitpid(pid, &st, WNOHANG);
            if (w == pid) {
                pid = -1;
                const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : (WIFSIGNALED(st) ? (128 + WTERMSIG(st)) : -1);
                CHECK(false, "phylotic-server exited prematurely (rc=%d), log: %s", rc, log_path.c_str());
            }
#endif
            HttpResp hr = http_request(port, "GET", "/health", "", nullptr, 2000);
            if (hr.status == 200) {
                JsonVal j;
                if (parse_json_root_public(hr.body, j)) {
                    const auto* st = j.get("status");
                    if (st && st->kind == JsonVal::JStr && st->str == "ok") {
                        ready = true;
                        break;
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        CHECK(ready, "phylotic-server failed to become healthy within 90s, log: %s", log_path.c_str());
    }

    void stop() {
#ifdef _WIN32
        if (h_proc) {
            TerminateProcess(h_proc, 0);
            WaitForSingleObject(h_proc, 10000);
            CloseHandle(h_proc);
            h_proc = nullptr;
        }
        if (h_job) {
            CloseHandle(h_job);
            h_job = nullptr;
        }
        if (h_log != INVALID_HANDLE_VALUE) {
            CloseHandle(h_log);
            h_log = INVALID_HANDLE_VALUE;
        }
#else
        if (pid > 0) {
            kill(pid, SIGTERM);
            const auto t0 = std::chrono::steady_clock::now();
            bool reaped = false;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                int st = 0;
                if (waitpid(pid, &st, WNOHANG) == pid) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!reaped) {
                kill(pid, SIGKILL);
                int st = 0;
                waitpid(pid, &st, 0);
            }
            pid = -1;
        }
#endif
    }
};

// Strict per-family idle VMM reclaim verification: NEVER silently skips missing keys!
// On `muse`, boot pre-commits 1 solo VMM KV chunk (4.0 MiB) which is trimmed to 0.00 MiB upon
// first batch admission; pass `is_boot=true` on initial boot check and `is_boot=false` on all
// post-batch idle checks to strictly assert `vmm_kv_committed_mb <= 0.01` and zero batch VMM growth.
static double wait_idle_and_check_vmm(
    int port,
    const std::string& family,
    const char* tag,
    double muse_boot_vram_mb = -1.0,
    bool is_boot = false)
{
    const auto t0 = std::chrono::steady_clock::now();
    JsonVal tel;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(15)) {
        tel = get_json(port, "/v1/telemetry");
        if (json_u64(tel, "active_slots", 99) == 0 && json_u64(tel, "kv_pages_used", 99) == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(require_json_u64(tel, "active_slots", family.c_str(), tag) == 0,
          "[%s/%s] active_slots != 0 on idle", family.c_str(), tag);
    CHECK(require_json_u64(tel, "kv_pages_used", family.c_str(), tag) == 0,
          "[%s/%s] kv_pages_used != 0 on idle", family.c_str(), tag);

    JsonVal health = get_json(port, "/health");
    if (family == "qwen4") {
        const double b_vmm = require_json_f64(tel, "batch_vmm_committed_mib", family.c_str(), tag);
        const double b_kv  = require_json_f64(tel, "batch_vmm_kv_committed_mib", family.c_str(), tag);
        CHECK(b_vmm <= 0.01 && b_kv <= 0.01,
              "[qwen4/%s] idle VMM not reclaimed: batch_vmm_committed_mib=%.3f batch_vmm_kv_committed_mib=%.3f",
              tag, b_vmm, b_kv);
        return b_vmm;
    } else if (family == "nano") {
        const double b_slab = require_json_f64(tel, "batch_slab_vmm_mib", family.c_str(), tag);
        const double b_kv   = require_json_f64(tel, "batch_kv_vmm_mib", family.c_str(), tag);
        CHECK(b_slab <= 0.01 && b_kv <= 0.01,
              "[nano/%s] idle VMM not reclaimed: batch_slab_vmm_mib=%.3f batch_kv_vmm_mib=%.3f",
              tag, b_slab, b_kv);
        return b_slab + b_kv;
    } else if (family == "flash-next") {
        const double h_kv   = require_json_f64(health, "vmm_batch_kv_mb", family.c_str(), tag);
        const double h_slab = require_json_f64(health, "vmm_batch_slab_mb", family.c_str(), tag);
        const double t_kv   = require_json_f64(tel, "vmm_batch_kv_mb", family.c_str(), tag);
        const double t_slab = require_json_f64(tel, "vmm_batch_slab_mb", family.c_str(), tag);
        CHECK(h_kv <= 0.01 && h_slab <= 0.01 && t_kv <= 0.01 && t_slab <= 0.01,
              "[flash-next/%s] idle VMM not reclaimed: health=(%.3f,%.3f) tel=(%.3f,%.3f)",
              tag, h_kv, h_slab, t_kv, t_slab);
        return t_kv + t_slab;
    } else if (family == "muse") {
        // DenseHybridRunner reports live `vram_used_mb = (arena + vmm_kv_committed + batch_vmm_committed) / 1MiB`
        // and `vmm_kv_committed_mb` in `/v1/telemetry` (`/health` holds the static boot snapshot).
        (void)require_json_f64(health, "vmm_kv_committed_mb", family.c_str(), tag);
        const double t_solo = require_json_f64(tel, "vmm_kv_committed_mb", family.c_str(), tag);
        const double t_used = require_json_f64(tel, "vram_used_mb", family.c_str(), tag);
        if (!is_boot) {
            CHECK(t_solo <= 0.01,
                  "[muse/%s] post-batch idle live vmm_kv_committed_mb not 0: tel=%.3f", tag, t_solo);
        }
        if (muse_boot_vram_mb >= 0.0) {
            const double delta = t_used - muse_boot_vram_mb;
            CHECK(delta <= 0.15,
                  "[muse/%s] idle batch VMM not reclaimed: post=%.2f MiB vs boot=%.2f MiB (delta=%+.2f MiB)",
                  tag, t_used, muse_boot_vram_mb, delta);
        }
        return t_used;
    }
    return 0.0;
}

static std::vector<ChatOut> run_concurrent_batch(int port, const std::vector<ChatReq>& reqs) {
    const int n = static_cast<int>(reqs.size());
    std::vector<ChatOut> outs(static_cast<size_t>(n));
    ThreadBarrier bar(n);
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        ths.emplace_back([&, i]() {
            outs[static_cast<size_t>(i)] = chat_sync(port, reqs[static_cast<size_t>(i)], &bar);
        });
    }
    for (auto& t : ths) t.join();
    return outs;
}

struct FamilyConfig {
    std::string name;
    bool supports_think = true;
    bool auto_default_on = true;
    int32_t auto_max_slots = 8;
    fs::path model_path;
    fs::path ple_path;
    fs::path tok_path;
    fs::path drafter_path;
    fs::path aligned_drafter_path;
    fs::path transitions_path;
    std::string drafter_gen_script;

    std::vector<std::string> server_args(bool use_aligned = true) const {
        std::vector<std::string> a{"--model", model_path.string()};
        if (!ple_path.empty()) {
            a.push_back("--ple-file");
            a.push_back(ple_path.string());
        }
        a.push_back("--drafter");
        a.push_back((use_aligned ? aligned_drafter_path : drafter_path).string());
        a.push_back("--tokenizer");
        a.push_back(tok_path.string());
        return a;
    }
};

static std::vector<ChatReq> make_greedy_reqs(const std::string& model, int c, int max_toks) {
    static const char* kPrompts[12] = {
        "Batched speculation parity prompt 00: explain binary search clearly and concisely with alpha beta gamma delta.",
        "Batched speculation parity prompt 01: list three prime numbers greater than twenty and describe their properties.",
        "Batched speculation parity prompt 02: write a short technical greeting for a robotics engineer working on kernels.",
        "Batched speculation parity prompt 03: summarize how hash tables resolve collisions using open addressing or chaining.",
        "Batched speculation parity prompt 04: describe the water cycle in two clear sentences covering evaporation and rain.",
        "Batched speculation parity prompt 05: explain the main difference between a stack and a queue in systems software.",
        "Batched speculation parity prompt 06: name four rocky planets in the solar system and mention one feature of each.",
        "Batched speculation parity prompt 07: give a brief practical tip for writing clean deterministic C++20 code today.",
        "Batched speculation parity prompt 08: explain why CPU and GPU L2 caches dramatically speed up repeated memory reads.",
        "Batched speculation parity prompt 09: describe how merge sort recursively divides an unsorted array into sorted runs.",
        "Batched speculation parity prompt 10: explain what a native compiler linker does when resolving object file symbols.",
        "Batched speculation parity prompt 11: explain how virtual memory page tables isolate user processes on modern OSes."
    };
    std::vector<ChatReq> reqs;
    reqs.reserve(static_cast<size_t>(c));
    for (int i = 0; i < c; ++i) {
        ChatReq r;
        r.model = model;
        r.prompt = kPrompts[i % 12];
        r.max_tokens = max_toks;
        r.temperature = 0.0;
        r.enable_thinking = false;
        reqs.push_back(std::move(r));
    }
    return reqs;
}

static std::vector<ChatReq> make_stochastic_reqs(const std::string& model, int c, int max_toks) {
    auto reqs = make_greedy_reqs(model, c, max_toks);
    for (int i = 0; i < c; ++i) {
        reqs[static_cast<size_t>(i)].temperature = 0.7;
        reqs[static_cast<size_t>(i)].top_k       = 40;
        reqs[static_cast<size_t>(i)].top_p       = 0.9;
        reqs[static_cast<size_t>(i)].min_p       = 0.05;
        reqs[static_cast<size_t>(i)].seed        = 1001 + i * 37;
    }
    return reqs;
}

static std::vector<ChatReq> make_mixed_csr_reqs(const std::string& model, int max_toks) {
    auto reqs = make_stochastic_reqs(model, 4, max_toks);
    reqs[0].presence_penalty = 0.5; // Active penalty slot -> K_0 = 0
    reqs[0].seed = 4201;
    reqs[1].seed = 4202;
    reqs[2].seed = 4203;
    reqs[3].seed = 4204;
    return reqs;
}

static std::vector<ChatReq> make_staggered_c12_reqs(const std::string& model) {
    auto reqs = make_greedy_reqs(model, 12, 6);
    for (int i = 8; i < 12; ++i) reqs[static_cast<size_t>(i)].max_tokens = 28;
    return reqs;
}

// ============================================================================
// Part 1: Deterministic Lockstep In-Process `IModelRunner` Strict Parity Gate
// ============================================================================
struct InProcessBundle {
    std::unique_ptr<IModelRunner> runner;
    std::shared_ptr<ITokenizer> tok;
    std::shared_ptr<const IChatTemplate> chat_tmpl;
    BatchCapabilities caps{};
};

static InProcessBundle load_inprocess_runner(
    const FamilyConfig& fam,
    const fs::path& drafter_file,
    int max_slots = 16,
    int max_ctx_override = 0,
    int vram_mb_override = 0)
{
    ServerConfig cfg;
    cfg.model_path         = fam.model_path.string();
    cfg.ple_path           = fam.ple_path.string();
    cfg.drafter_path       = drafter_file.string();
    cfg.tok_path           = fam.tok_path.string();
    cfg.tok_path_explicit  = true;
    cfg.max_slots          = max_slots;
    cfg.max_slots_explicit = true;
    cfg.max_ctx_override   = max_ctx_override;
    cfg.vram_mb_override   = vram_mb_override;

    OptcReader rd(cfg.model_path);
    ParsedModelMeta parsed_meta = parse_jane_metadata(rd.metadata_json());
    std::string tok_type = parsed_meta.shape.tokenizer_type.empty() ? "qwen4_bpe" : parsed_meta.shape.tokenizer_type;
    std::string tmpl_nm  = parsed_meta.shape.chat_template.empty()  ? "qwen4"     : parsed_meta.shape.chat_template;

    auto tok = std::shared_ptr<ITokenizer>(create_tokenizer(tok_type).release());
    tok->load_from_file(cfg.tok_path);
    auto tmpl = create_chat_template(tmpl_nm);
    auto runner = create_model_runner(cfg, tok, []() {}, tmpl, &parsed_meta);
    CHECK(runner != nullptr, "[%s] create_model_runner returned null", fam.name.c_str());

    InProcessBundle b;
    b.caps      = runner->batch_capabilities();
    b.runner    = std::move(runner);
    b.tok       = std::move(tok);
    b.chat_tmpl = std::move(tmpl);
    CHECK(b.caps.supports_continuous_batching, "[%s] runner does not support continuous batching", fam.name.c_str());
    return b;
}

struct LockstepRunResult {
    std::vector<std::vector<int32_t>> token_ids;
    std::vector<std::string> texts;
    uint64_t spec_rounds   = 0;
    uint64_t spec_drafted  = 0;
    uint64_t spec_accepted = 0;
};

static LockstepRunResult run_lockstep_batch(
    InProcessBundle& b,
    const std::string& fam_name,
    const std::vector<ChatReq>& reqs,
    bool enable_spec)
{
    const int c = static_cast<int>(reqs.size());
    LockstepRunResult out;
    out.token_ids.resize(static_cast<size_t>(c));
    out.texts.resize(static_cast<size_t>(c));

    struct SlotState {
        int32_t slot_id = 0;
        std::vector<int32_t> prompt_ids;
        int32_t prefill_cursor = 0;
        int32_t cur_pos = 0;
        int32_t last_tok = -1;
        int32_t gen_n = 0;
        int32_t max_gen = 20;
        bool is_prefill = true;
        bool finished = false;
        bool has_penalty = false;
    };

    std::vector<SlotState> slots(static_cast<size_t>(c));
    static uint64_t s_req_id = 1;

    // 1. Admit ALL `c` slots simultaneously before step 0 (zero arrival jitter!)
    for (int i = 0; i < c; ++i) {
        const auto& r = reqs[static_cast<size_t>(i)];
        GenerateRequest greq;
        greq.messages.push_back(ChatMessage{"user", r.prompt});
        greq.max_tokens = r.max_tokens;
        greq.temperature = static_cast<float>(r.temperature);
        greq.has_temperature = true;
        greq.enable_thinking = r.enable_thinking;
        if (r.top_k > 0) { greq.top_k = r.top_k; greq.has_top_k = true; }
        if (r.top_p > 0.0) { greq.top_p = static_cast<float>(r.top_p); greq.has_top_p = true; }
        if (r.min_p > 0.0) { greq.min_p = static_cast<float>(r.min_p); greq.has_min_p = true; }
        if (r.seed >= 0) { greq.seed = static_cast<uint64_t>(r.seed); greq.has_seed = true; }
        if (r.presence_penalty != 0.0) {
            greq.presence_penalty = static_cast<float>(r.presence_penalty);
            greq.has_presence_penalty = true;
        }

        std::vector<int32_t> ptoks;
        std::string tok_err;
        CHECK(b.runner->tokenize_for_batch(greq, ptoks, tok_err),
              "[%s] tokenize_for_batch failed: %s", fam_name.c_str(), tok_err.c_str());

        BatchSlotInit init;
        init.slot_id              = i;
        init.req_id               = s_req_id++;
        init.prompt_tokens        = ptoks;
        init.max_tokens           = r.max_tokens;
        init.temperature          = greq.temperature;
        init.has_temperature      = true;
        init.top_k                = greq.top_k;
        init.has_top_k            = greq.has_top_k;
        init.top_p                = greq.top_p;
        init.has_top_p            = greq.has_top_p;
        init.min_p                = greq.min_p;
        init.has_min_p            = greq.has_min_p;
        init.seed                 = greq.seed;
        init.has_seed             = greq.has_seed;
        init.presence_penalty     = greq.presence_penalty;
        init.has_presence_penalty = greq.has_presence_penalty;
        init.enable_thinking      = r.enable_thinking;

        int32_t cache_n = 0;
        std::string adm_err;
        CHECK(b.runner->batch_admit_slot(init, cache_n, adm_err),
              "[%s] batch_admit_slot(%d) failed: %s", fam_name.c_str(), i, adm_err.c_str());

        auto& sl = slots[static_cast<size_t>(i)];
        sl.slot_id        = i;
        sl.prompt_ids     = std::move(ptoks);
        const int32_t pn  = static_cast<int32_t>(sl.prompt_ids.size());
        const int32_t cc  = (std::max)(0, (std::min)(cache_n, pn));
        sl.prefill_cursor = (pn > 0 && cc >= pn) ? (pn - 1) : cc;
        sl.cur_pos        = sl.prefill_cursor;
        const int32_t ctx_lim = (b.caps.max_context_per_slot > 0) ? b.caps.max_context_per_slot : b.runner->info().max_context;
        const int32_t max_room = (ctx_lim > 0) ? (std::max)(1, ctx_lim - pn) : r.max_tokens;
        sl.max_gen        = (std::min)(r.max_tokens, max_room);
        sl.is_prefill     = true;
        sl.finished       = false;
        sl.has_penalty    = (r.presence_penalty != 0.0);
    }

    struct ReleaseGuard {
        IModelRunner* runner;
        int c;
        ~ReleaseGuard() {
            for (int i = 0; i < c; ++i) runner->batch_release_slot(i);
        }
    } rguard{b.runner.get(), c};

    uint64_t step_id = 1;
    const int32_t chunk_cap = (b.caps.max_prefill_b_tok > 0) ? b.caps.max_prefill_b_tok : 256;

    // 2. Step lockstep until ALL `c` slots finish
    for (int iter = 0; iter < 512; ++iter) {
        int n_active = 0;
        bool any_prefill = false;
        for (const auto& sl : slots) {
            if (!sl.finished) {
                ++n_active;
                if (sl.is_prefill) any_prefill = true;
            }
        }
        if (n_active == 0) break;

        BatchStepPlan plan;
        plan.step_id         = step_id++;
        plan.theta_ref_slots = (std::min)(n_active, 8);

        int32_t prefill_budget = chunk_cap;
        int32_t prefill_toks   = 0;
        int32_t n_decode_ops   = 0;
        int32_t n_spec_elig    = 0;

        for (int i = 0; i < c; ++i) {
            auto& sl = slots[static_cast<size_t>(i)];
            if (sl.finished) continue;

            if (any_prefill) {
                // Pure-prefill steps until ALL `c` slots finish prefill (respecting `max_prefill_b_tok`!)
                if (!sl.is_prefill || prefill_budget <= 0) continue;
                BatchStepSeqOp op;
                op.slot_id      = sl.slot_id;
                op.start_pos    = sl.cur_pos;
                op.token_offset = static_cast<int32_t>(plan.flat_token_ids.size());
                const int32_t rem  = static_cast<int32_t>(sl.prompt_ids.size()) - sl.prefill_cursor;
                const int32_t take = (std::max)(1, (std::min)(rem, prefill_budget));
                op.is_prefill      = true;
                op.n_tokens        = take;
                op.emit_logits     = (sl.prefill_cursor + take >= static_cast<int32_t>(sl.prompt_ids.size()));
                op.max_emit_tokens = 1;
                op.allow_spec      = false;
                for (int32_t k = 0; k < take; ++k) {
                    plan.flat_token_ids.push_back(sl.prompt_ids[static_cast<size_t>(sl.prefill_cursor + k)]);
                }
                prefill_toks   += take;
                prefill_budget -= take;
                plan.total_rows += op.n_tokens;
                plan.seq_ops.push_back(op);
            } else {
                BatchStepSeqOp op;
                op.slot_id         = sl.slot_id;
                op.start_pos       = sl.cur_pos;
                op.token_offset    = static_cast<int32_t>(plan.flat_token_ids.size());
                const int32_t rem_gen = (std::max)(1, sl.max_gen - sl.gen_n);
                op.is_prefill      = false;
                op.n_tokens        = 1;
                op.emit_logits     = true;
                op.max_emit_tokens = (std::min)(rem_gen, 8);
                op.allow_spec      = enable_spec && (!sl.has_penalty) && (op.max_emit_tokens >= 2);
                plan.flat_token_ids.push_back(sl.last_tok);
                ++n_decode_ops;
                if (op.allow_spec) ++n_spec_elig;
                plan.total_rows += op.n_tokens;
                plan.seq_ops.push_back(op);
            }
        }

        int32_t spec_k = 0;
        if (enable_spec && prefill_toks == 0 && n_spec_elig > 0) {
            spec_k = compute_adaptive_batch_spec_k(b.caps, n_decode_ops, prefill_toks, n_active);
        }
        plan.n_decode_ops = n_decode_ops;
        plan.spec_draft_k = spec_k;
        if (spec_k > 0) {
            plan.padded_bucket = 0;
            plan.spec_policy_b = spec_k + 1;
        } else {
            const int32_t bkt = (!any_prefill) ? select_batch_graph_bucket(plan.total_rows) : 0;
            plan.padded_bucket = (bkt == plan.total_rows) ? bkt : 0;
            plan.spec_policy_b = 1;
        }

        BatchStepResult res = b.runner->submit_batch_step(plan);
        CHECK(res.ok, "[%s] submit_batch_step failed (enable_spec=%d)", fam_name.c_str(), enable_spec ? 1 : 0);

        out.spec_rounds   += static_cast<uint64_t>(res.spec_rounds);
        out.spec_drafted  += static_cast<uint64_t>(res.spec_drafted);
        out.spec_accepted += static_cast<uint64_t>(res.spec_accepted);

        for (const auto& so : res.slot_outputs) {
            if (so.slot_id < 0 || so.slot_id >= c) continue;
            if (so.failed) {
                std::fprintf(stderr, "  [STEP DIAG] %s iter=%d slot=%d cur_pos=%d prefill=%d pn=%zu gen_n=%d flat=%zu\n",
                             fam_name.c_str(), iter, so.slot_id,
                             slots[static_cast<size_t>(so.slot_id)].cur_pos,
                             slots[static_cast<size_t>(so.slot_id)].is_prefill ? 1 : 0,
                             slots[static_cast<size_t>(so.slot_id)].prompt_ids.size(),
                             slots[static_cast<size_t>(so.slot_id)].gen_n,
                             plan.flat_token_ids.size());
            }
            CHECK(!so.failed, "[%s] slot %d failed in batch_step: %s",
                  fam_name.c_str(), so.slot_id, so.error_msg.c_str());
            auto& sl = slots[static_cast<size_t>(so.slot_id)];
            sl.cur_pos = so.new_pos;
            if (sl.is_prefill) {
                sl.prefill_cursor = so.new_pos;
                if (sl.prefill_cursor >= static_cast<int32_t>(sl.prompt_ids.size())) {
                    sl.is_prefill = false;
                }
            }
            for (int32_t e = 0; e < so.n_emitted && !sl.finished; ++e) {
                const int32_t tid = so.emitted_tokens[e];
                if (b.runner->is_eos_token_id(tid)) {
                    sl.finished = true;
                    break;
                }
                out.token_ids[static_cast<size_t>(so.slot_id)].push_back(tid);
                sl.last_tok = tid;
                ++sl.gen_n;
                if (sl.gen_n >= sl.max_gen) {
                    sl.finished = true;
                }
            }
            if (so.hit_eos) sl.finished = true;
        }
    }

    for (int i = 0; i < c; ++i) {
        std::string carry;
        for (int32_t tid : out.token_ids[static_cast<size_t>(i)]) {
            std::string piece;
            if (b.runner->decode_token_piece(tid, carry, piece)) out.texts[static_cast<size_t>(i)] += piece;
        }
        if (!carry.empty()) out.texts[static_cast<size_t>(i)] += carry;
    }
    return out;
}

static void assert_strict_lockstep_parity(
    const char* family,
    const char* label,
    const LockstepRunResult& base,
    const LockstepRunResult& spec)
{
    const size_t c = base.token_ids.size();
    CHECK(c == spec.token_ids.size() && c > 0, "[%s/%s] size mismatch", family, label);
    size_t exact_cnt = 0;
    for (size_t i = 0; i < c; ++i) {
        CHECK(!base.token_ids[i].empty() && !spec.token_ids[i].empty(),
              "[%s/%s] slot %zu produced 0 tokens", family, label, i);
        const bool eq = (base.token_ids[i] == spec.token_ids[i] && base.texts[i] == spec.texts[i]);
        if (eq) {
            ++exact_cnt;
        } else {
            size_t first_diff = 0;
            const size_t lim = (std::min)(base.token_ids[i].size(), spec.token_ids[i].size());
            while (first_diff < lim && base.token_ids[i][first_diff] == spec.token_ids[i][first_diff]) ++first_diff;
            std::fprintf(stderr,
                "  [STRICT MISMATCH] %s/%s slot %zu first_tok_diff=%zu (base_n=%zu spec_n=%zu)\n"
                "    base_tok=%d spec_tok=%d\n"
                "    base_txt='%s'\n    spec_txt='%s'\n",
                family, label, i, first_diff, base.token_ids[i].size(), spec.token_ids[i].size(),
                (first_diff < base.token_ids[i].size()) ? base.token_ids[i][first_diff] : -1,
                (first_diff < spec.token_ids[i].size()) ? spec.token_ids[i][first_diff] : -1,
                base.texts[i].c_str(), spec.texts[i].c_str());
        }
    }
    const double rate_pct = (spec.spec_drafted > 0)
        ? (100.0 * static_cast<double>(spec.spec_accepted) / static_cast<double>(spec.spec_drafted))
        : 0.0;
    CHECK(exact_cnt == c,
          "[%s/%s] STRICT BIT-EXACT PARITY FAILED: exact=%zu/%zu (ZERO tolerance for mismatches!)",
          family, label, exact_cnt, c);
    CHECK(spec.spec_rounds > 0 && spec.spec_drafted > 0,
          "[%s/%s] Batched speculation did NOT execute (rounds=%llu, drafted=%llu)!",
          family, label, static_cast<unsigned long long>(spec.spec_rounds),
          static_cast<unsigned long long>(spec.spec_drafted));
    std::printf("    [STRICT PASS] %s/%-14s exact=%zu/%zu (TVD=0 bit-exact) | rounds=%llu acc=%llu/%llu (%.1f%%)\n",
                family, label, exact_cnt, c,
                static_cast<unsigned long long>(spec.spec_rounds),
                static_cast<unsigned long long>(spec.spec_accepted),
                static_cast<unsigned long long>(spec.spec_drafted),
                rate_pct);
}

static void generate_aligned_drafter_from_transitions(
    const std::string& python_exe,
    const fs::path& tools_dir,
    const FamilyConfig& fam,
    const std::vector<std::vector<int32_t>>& seqs)
{
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (const auto& seq : seqs) {
        for (size_t i = 0; i + 1 < seq.size(); ++i) {
            pairs.push_back({seq[i], seq[i + 1]});
        }
    }
    CHECK(!pairs.empty(), "[%s] No baseline transitions collected for drafter alignment", fam.name.c_str());

    {
        std::ofstream ofs(fam.transitions_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good(), "[%s] Failed to write %s", fam.name.c_str(), fam.transitions_path.string().c_str());
        ofs << "{\"keep_fraction\":0.55,\"transitions\":[";
        for (size_t i = 0; i < pairs.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << "[" << pairs[i].first << "," << pairs[i].second << "]";
        }
        ofs << "]}\n";
    }

    std::vector<std::string> argv{python_exe, (tools_dir / fam.drafter_gen_script).string()};
    if (fam.name == "qwen4") {
        argv.insert(argv.end(), {
            "--output", fam.aligned_drafter_path.string(),
            "--target-jane", fam.model_path.string(),
            "--align-transitions", fam.transitions_path.string(),
            "--hc-fmt", "bf16"
        });
    } else if (fam.name == "muse") {
        argv.insert(argv.end(), {
            "--output", fam.aligned_drafter_path.string(),
            "--target-jane", fam.model_path.string(),
            "--align-transitions", fam.transitions_path.string()
        });
    } else if (fam.name == "nano" || fam.name == "flash-next") {
        argv.insert(argv.end(), {
            "--dflash2-out", fam.aligned_drafter_path.string(),
            "--target-jane", fam.model_path.string(),
            "--align-transitions", fam.transitions_path.string()
        });
    }
    const int rc = run_subprocess_argv(argv);
    CHECK(rc == 0 && fs::exists(fam.aligned_drafter_path),
          "[%s] Aligned mini drafter generation failed (rc=%d)", fam.name.c_str(), rc);
}

static void run_family_inprocess_strict_parity(
    const std::string& python_exe,
    const fs::path& tools_dir,
    const FamilyConfig& fam)
{
    std::printf("\n--- [L2 Part 1: Deterministic In-Process Strict Parity] Family: %s ---\n", fam.name.c_str());
    const auto g2_reqs  = make_greedy_reqs(fam.name, 2, 20);
    const auto g4_reqs  = make_greedy_reqs(fam.name, 4, 20);
    const auto g8_reqs  = make_greedy_reqs(fam.name, 8, 20);
    const auto s4_reqs  = make_stochastic_reqs(fam.name, 4, 20);
    const auto s8_reqs  = make_stochastic_reqs(fam.name, 8, 20);
    const auto csr_reqs = make_mixed_csr_reqs(fam.name, 20);

    // Step 1: Collect baseline `OPTC_BATCH_SPEC=0` outputs & calibrate aligned mini drafter
    LockstepRunResult base_g2, base_g4, base_g8, base_s4, base_s8, base_csr;
    {
        ScopedEnv env0("OPTC_BATCH_SPEC", "0");
        auto b0 = load_inprocess_runner(fam, fam.drafter_path, 16);
        base_g2  = run_lockstep_batch(b0, fam.name, g2_reqs, false);
        base_g4  = run_lockstep_batch(b0, fam.name, g4_reqs, false);
        base_g8  = run_lockstep_batch(b0, fam.name, g8_reqs, false);
        base_s4  = run_lockstep_batch(b0, fam.name, s4_reqs, false);
        base_s8  = run_lockstep_batch(b0, fam.name, s8_reqs, false);
        base_csr = run_lockstep_batch(b0, fam.name, csr_reqs, false);
        CHECK(base_g2.spec_rounds == 0 && base_g4.spec_rounds == 0 && base_g8.spec_rounds == 0 &&
              base_s4.spec_rounds == 0 && base_s8.spec_rounds == 0 && base_csr.spec_rounds == 0,
              "[%s] OPTC_BATCH_SPEC=0 unexpectedly ran spec_rounds > 0!", fam.name.c_str());
    }

    // Calibrate aligned drafter from observed baseline greedy transitions (~55% kept -> partial acceptance!)
    std::vector<std::vector<int32_t>> cal_seqs;
    cal_seqs.insert(cal_seqs.end(), base_g4.token_ids.begin(), base_g4.token_ids.end());
    cal_seqs.insert(cal_seqs.end(), base_g8.token_ids.begin(), base_g8.token_ids.end());
    generate_aligned_drafter_from_transitions(python_exe, tools_dir, fam, cal_seqs);

    // Step 2: Run `OPTC_BATCH_SPEC=1` with the aligned drafter and assert 100% STRICT bit-exactness
    // AND non-trivial partial acceptance (`0 < accepted < drafted`)!
    uint64_t tot_rounds = 0, tot_drafted = 0, tot_accepted = 0;
    {
        ScopedEnv env1("OPTC_BATCH_SPEC", "1");
        auto b1 = load_inprocess_runner(fam, fam.aligned_drafter_path, 16);
        CHECK(b1.caps.supports_batch_speculation,
              "[%s] supports_batch_speculation == false with aligned drafter!", fam.name.c_str());

        auto spec_g2  = run_lockstep_batch(b1, fam.name, g2_reqs, true);
        auto spec_g4  = run_lockstep_batch(b1, fam.name, g4_reqs, true);
        auto spec_g8  = run_lockstep_batch(b1, fam.name, g8_reqs, true);
        auto spec_s4  = run_lockstep_batch(b1, fam.name, s4_reqs, true);
        auto spec_s8  = run_lockstep_batch(b1, fam.name, s8_reqs, true);
        auto spec_csr = run_lockstep_batch(b1, fam.name, csr_reqs, true);

        assert_strict_lockstep_parity(fam.name.c_str(), "greedy_c2",    base_g2,  spec_g2);
        assert_strict_lockstep_parity(fam.name.c_str(), "greedy_c4",    base_g4,  spec_g4);
        assert_strict_lockstep_parity(fam.name.c_str(), "greedy_c8",    base_g8,  spec_g8);
        assert_strict_lockstep_parity(fam.name.c_str(), "stoch_c4",     base_s4,  spec_s4);
        assert_strict_lockstep_parity(fam.name.c_str(), "stoch_c8",     base_s8,  spec_s8);
        assert_strict_lockstep_parity(fam.name.c_str(), "mixed_csr_c4", base_csr, spec_csr);

        for (const auto* r : {&spec_g2, &spec_g4, &spec_g8, &spec_s4, &spec_s8, &spec_csr}) {
            tot_rounds   += r->spec_rounds;
            tot_drafted  += r->spec_drafted;
            tot_accepted += r->spec_accepted;
        }
        // Assert BOTH multi-token accept/commit AND reject/rollback executed on greedy & overall!
        const uint64_t g_acc = spec_g2.spec_accepted + spec_g4.spec_accepted + spec_g8.spec_accepted;
        const uint64_t g_drf = spec_g2.spec_drafted  + spec_g4.spec_drafted  + spec_g8.spec_drafted;
        CHECK(g_acc > 0 && g_acc < g_drf,
              "[%s] Greedy non-trivial partial acceptance FAILED (accepted=%llu, drafted=%llu)!",
              fam.name.c_str(), static_cast<unsigned long long>(g_acc), static_cast<unsigned long long>(g_drf));
        CHECK(tot_rounds > 0 && tot_drafted > 0 && tot_accepted > 0 && tot_accepted < tot_drafted,
              "[%s] Overall non-trivial partial acceptance FAILED (rounds=%llu, accepted=%llu, drafted=%llu)!",
              fam.name.c_str(), static_cast<unsigned long long>(tot_rounds),
              static_cast<unsigned long long>(tot_accepted), static_cast<unsigned long long>(tot_drafted));

        // Step 3: In-process B1 page-boundary crossing check (~500 tokens -> crosses 512-tok KV page!)
        {
            std::string long_p;
            for (int k = 0; k < 24; ++k) long_p += "alpha beta gamma delta epsilon zeta eta theta ";
            // Target ~500 tokens without exceeding max_ctx=1024
            std::vector<ChatReq> page_reqs(2);
            for (int i = 0; i < 2; ++i) {
                page_reqs[static_cast<size_t>(i)].model = fam.name;
                page_reqs[static_cast<size_t>(i)].prompt = long_p + "slot " + std::to_string(i);
                page_reqs[static_cast<size_t>(i)].max_tokens = 24;
                page_reqs[static_cast<size_t>(i)].temperature = 0.0;
            }
            // Reload with `--max-ctx 1024` + downward `--vram-mb 4000` ceiling so 512-tok page crossing runs under spec!
            b1.runner.reset();
            auto b_pg = load_inprocess_runner(fam, fam.aligned_drafter_path, 4, 1024, 4000);
            // Trim prompt if > 505 tokens so it straddles 512 right during decode!
            for (auto& pr : page_reqs) {
                GenerateRequest gr;
                gr.messages.push_back(ChatMessage{"user", pr.prompt});
                gr.enable_thinking = false;
                std::vector<int32_t> ids;
                std::string err;
                while (b_pg.runner->tokenize_for_batch(gr, ids, err) && ids.size() > 506) {
                    pr.prompt.resize(pr.prompt.size() * 9 / 10);
                    gr.messages[0].content = pr.prompt;
                }
            }
            auto pg_res = run_lockstep_batch(b_pg, fam.name, page_reqs, true);
            CHECK(pg_res.token_ids[0].size() == 24 && pg_res.token_ids[1].size() == 24,
                  "[%s] Page-crossing B1 spec run short output (%zu, %zu)",
                  fam.name.c_str(), pg_res.token_ids[0].size(), pg_res.token_ids[1].size());
            std::printf("    [PASS B1-PAGE] %s 512-tok KV page-boundary crossing under spec OK (rounds=%llu, acc=%llu/%llu)\n",
                        fam.name.c_str(),
                        static_cast<unsigned long long>(pg_res.spec_rounds),
                        static_cast<unsigned long long>(pg_res.spec_accepted),
                        static_cast<unsigned long long>(pg_res.spec_drafted));
        }
    }

    const double tot_pct = 100.0 * static_cast<double>(tot_accepted) / static_cast<double>(tot_drafted);
    std::printf("  [PASS PART 1] %s: 6/6 STRICT BIT-EXACT (30/30 slots), rounds=%llu, accepted=%llu/%llu (%.1f%%)\n",
                fam.name.c_str(),
                static_cast<unsigned long long>(tot_rounds),
                static_cast<unsigned long long>(tot_accepted),
                static_cast<unsigned long long>(tot_drafted),
                tot_pct);
}

// ============================================================================
// Part 2: Real `phylotic-server` HTTP E2E Suite (Win32 + POSIX)
// ============================================================================
static void run_family_http_e2e(
    const std::string& server_exe,
    const fs::path& tmp_dir,
    const FamilyConfig& fam)
{
    std::printf("\n--- [L2 Part 2: Real HTTP Server E2E] Family: %s ---\n", fam.name.c_str());
    const auto s_args = fam.server_args(/*use_aligned=*/true);

    // 1) Env policy check: `OPTC_BATCH_SPEC=off` disables ALL 4 models
    {
        ServerProc srv_off;
        srv_off.start(server_exe, s_args, "off", (tmp_dir / (fam.name + "_http_off.log")).string());
        const double boot_mb = wait_idle_and_check_vmm(srv_off.port, fam.name, "off_boot_idle", -1.0, /*is_boot=*/true);
        auto outs = run_concurrent_batch(srv_off.port, make_greedy_reqs(fam.name, 4, 16));
        for (const auto& o : outs) {
            CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/off] HTTP fail", fam.name.c_str());
        }
        const uint64_t r_off = json_u64(get_json(srv_off.port, "/v1/telemetry"), "batch_spec_rounds", 999);
        CHECK(r_off == 0, "[%s] OPTC_BATCH_SPEC=off ran batch_spec_rounds=%llu (expected 0)",
              fam.name.c_str(), static_cast<unsigned long long>(r_off));
        wait_idle_and_check_vmm(srv_off.port, fam.name, "off_post_idle", fam.name == "muse" ? boot_mb : -1.0);
        srv_off.stop();
    }

    // 2) Env policy check: `OPTC_BATCH_SPEC=auto` (unset)
    //    - Muse: enabled up to c=8
    //    - Qwen4: enabled for c<=3, auto-disabled while active_slots > 3
    //    - Nano & Flash-Next: default-off (`rounds == 0`)
    {
        ServerProc srv_auto;
        srv_auto.start(server_exe, s_args, kUnsetEnvSentinel, (tmp_dir / (fam.name + "_http_auto.log")).string());
        const double boot_mb = wait_idle_and_check_vmm(srv_auto.port, fam.name, "auto_boot_idle", -1.0, /*is_boot=*/true);

        if (fam.auto_default_on) {
            // Test c=2 (<= auto_max_slots for both Muse and Qwen4) -> must enable!
            auto o2 = run_concurrent_batch(srv_auto.port, make_greedy_reqs(fam.name, 2, 24));
            for (const auto& o : o2) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/auto_c2] fail", fam.name.c_str());
            const uint64_t r_c2 = json_u64(get_json(srv_auto.port, "/v1/telemetry"), "batch_spec_rounds", 0);
            CHECK(r_c2 > 0, "[%s] Auto mode did NOT enable batch spec at c=2!", fam.name.c_str());

            if (fam.auto_max_slots < 8) {
                // Qwen4 Auto c<=3 cap check: launch c=6 longer requests and verify rounds_inc == 0 while active_slots > 3
                wait_idle_and_check_vmm(srv_auto.port, fam.name, "auto_pre_gt3");
                std::atomic<bool> stop_w{false};
                std::atomic<int> gt3_samples{0};
                std::atomic<uint64_t> gt3_rounds_inc{0};
                std::thread watcher([&]() {
                    bool prev_gt3 = false;
                    uint64_t prev_r = 0;
                    while (!stop_w.load(std::memory_order_acquire)) {
                        HttpResp hr = http_request(srv_auto.port, "GET", "/v1/telemetry", "", nullptr, 2000);
                        if (hr.status == 200) {
                            JsonVal j;
                            if (parse_json_root_public(hr.body, j)) {
                                const uint64_t act = json_u64(j, "active_slots", 0);
                                const uint64_t rnd = json_u64(j, "batch_spec_rounds", 0);
                                if (act > static_cast<uint64_t>(fam.auto_max_slots)) {
                                    gt3_samples.fetch_add(1, std::memory_order_relaxed);
                                    if (prev_gt3 && rnd > prev_r) gt3_rounds_inc.fetch_add(rnd - prev_r, std::memory_order_relaxed);
                                    prev_gt3 = true;
                                    prev_r = rnd;
                                } else {
                                    prev_gt3 = false;
                                }
                            }
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                });
                auto o6 = run_concurrent_batch(srv_auto.port, make_greedy_reqs(fam.name, 6, 80));
                stop_w.store(true, std::memory_order_release);
                watcher.join();
                for (const auto& o : o6) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/auto_c6] fail", fam.name.c_str());
                CHECK(gt3_samples.load() > 0 && gt3_rounds_inc.load() == 0,
                      "[%s] Auto mode c<=%d cap check failed (samples=%d, rounds_inc=%llu)",
                      fam.name.c_str(), fam.auto_max_slots, gt3_samples.load(),
                      static_cast<unsigned long long>(gt3_rounds_inc.load()));
            } else {
                // Muse Auto c<=8 check: c=8 must enable!
                const uint64_t r0 = json_u64(get_json(srv_auto.port, "/v1/telemetry"), "batch_spec_rounds", 0);
                auto o8 = run_concurrent_batch(srv_auto.port, make_greedy_reqs(fam.name, 8, 24));
                for (const auto& o : o8) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/auto_c8] fail", fam.name.c_str());
                const uint64_t r1 = json_u64(get_json(srv_auto.port, "/v1/telemetry"), "batch_spec_rounds", 0);
                CHECK(r1 > r0, "[%s] Auto mode did NOT enable batch spec at c=8!", fam.name.c_str());
            }
        } else {
            // Nano & Flash-Next: default-off in Auto mode!
            auto o4 = run_concurrent_batch(srv_auto.port, make_greedy_reqs(fam.name, 4, 24));
            for (const auto& o : o4) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/auto_c4] fail", fam.name.c_str());
            const uint64_t r_auto = json_u64(get_json(srv_auto.port, "/v1/telemetry"), "batch_spec_rounds", 999);
            CHECK(r_auto == 0, "[%s] Auto mode expected default-off (rounds=0), got %llu!",
                  fam.name.c_str(), static_cast<unsigned long long>(r_auto));
        }
        wait_idle_and_check_vmm(srv_auto.port, fam.name, "auto_post_idle", fam.name == "muse" ? boot_mb : -1.0);
        srv_auto.stop();
        std::printf("  [PASS] %s Policy (off=0, auto default_on=%d max_slots=%d)\n",
                    fam.name.c_str(), fam.auto_default_on ? 1 : 0, fam.auto_max_slots);
    }

    // 3) Full `OPTC_BATCH_SPEC=1` HTTP E2E server checks
    {
        ServerProc srv1;
        srv1.start(server_exe, s_args, "1", (tmp_dir / (fam.name + "_http_on.log")).string());
        const double boot_mb = wait_idle_and_check_vmm(srv1.port, fam.name, "on_boot_idle", -1.0, /*is_boot=*/true);

        // 3a) Active c=4, c=8 HTTP requests -> verify rounds>0, drafted>0, 0 < accepted < drafted!
        auto g2 = run_concurrent_batch(srv1.port, make_greedy_reqs(fam.name, 2, 20));
        auto g4 = run_concurrent_batch(srv1.port, make_greedy_reqs(fam.name, 4, 20));
        auto g8 = run_concurrent_batch(srv1.port, make_greedy_reqs(fam.name, 8, 20));
        for (const auto* vec : {&g2, &g4, &g8}) {
            for (const auto& o : *vec) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s/on_g] HTTP fail", fam.name.c_str());
        }
        JsonVal tel_g = get_json(srv1.port, "/v1/telemetry");
        const uint64_t hr = require_json_u64(tel_g, "batch_spec_rounds", fam.name.c_str(), "http_on");
        const uint64_t hd = require_json_u64(tel_g, "batch_spec_drafted", fam.name.c_str(), "http_on");
        const uint64_t ha = require_json_u64(tel_g, "batch_spec_accepted", fam.name.c_str(), "http_on");
        (void)require_json_f64(tel_g, "batch_spec_accept_rate", fam.name.c_str(), "http_on");
        CHECK(hr > 0 && hd > 0 && ha > 0 && ha < hd,
              "[%s] HTTP OPTC_BATCH_SPEC=1 partial acceptance failed (rounds=%llu, acc=%llu/%llu)",
              fam.name.c_str(), static_cast<unsigned long long>(hr),
              static_cast<unsigned long long>(ha), static_cast<unsigned long long>(hd));
        std::printf("  [PASS] %s HTTP On c=2,4,8 (rounds=%llu, accepted=%llu/%llu = %.1f%%)\n",
                    fam.name.c_str(), static_cast<unsigned long long>(hr),
                    static_cast<unsigned long long>(ha), static_cast<unsigned long long>(hd),
                    100.0 * static_cast<double>(ha) / static_cast<double>(hd));

        // 3b) c=12 Auto-disable (MUST actually observe active_slots > 8 while rounds_inc == 0!) + c=12->c=4 recovery
        wait_idle_and_check_vmm(srv1.port, fam.name, "pre_c12", fam.name == "muse" ? boot_mb : -1.0);
        {
            std::vector<ChatReq> c12_uni(12);
            for (int i = 0; i < 12; ++i) {
                c12_uni[static_cast<size_t>(i)].model = fam.name;
                c12_uni[static_cast<size_t>(i)].prompt = "Identical prompt for uniform c=12 auto-disable test.";
                c12_uni[static_cast<size_t>(i)].max_tokens = 120;
                c12_uni[static_cast<size_t>(i)].temperature = 0.0;
            }
            std::atomic<bool> stop_watch{false};
            std::atomic<int>  gt8_samples{0};
            std::atomic<int>  gt8_bad_policy{0};
            std::atomic<uint64_t> gt8_rounds_inc{0};
            std::thread watcher([&]() {
                bool prev_gt8 = false;
                uint64_t prev_r = 0;
                while (!stop_watch.load(std::memory_order_acquire)) {
                    HttpResp resp = http_request(srv1.port, "GET", "/v1/telemetry", "", nullptr, 2000);
                    if (resp.status == 200) {
                        JsonVal j;
                        if (parse_json_root_public(resp.body, j)) {
                            const uint64_t act = json_u64(j, "active_slots", 0);
                            const uint64_t pol = json_u64(j, "spec_policy_b", 1);
                            const uint64_t rnd = json_u64(j, "batch_spec_rounds", 0);
                            if (act > 8) {
                                gt8_samples.fetch_add(1, std::memory_order_relaxed);
                                if (pol != 1) gt8_bad_policy.fetch_add(1, std::memory_order_relaxed);
                                if (prev_gt8 && rnd > prev_r) gt8_rounds_inc.fetch_add(rnd - prev_r, std::memory_order_relaxed);
                                prev_gt8 = true;
                                prev_r = rnd;
                            } else {
                                prev_gt8 = false;
                            }
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            });
            auto out12 = run_concurrent_batch(srv1.port, c12_uni);
            stop_watch.store(true, std::memory_order_release);
            watcher.join();
            for (const auto& o : out12) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s] c=12 fail", fam.name.c_str());
            CHECK(gt8_samples.load() > 0,
                  "[%s] c=12 watcher NEVER observed active_slots > 8 (gt8_samples == 0)!", fam.name.c_str());
            CHECK(gt8_bad_policy.load() == 0 && gt8_rounds_inc.load() == 0,
                  "[%s] c=12 violated auto-disable while active_slots>8 (samples=%d, bad_policy=%d, rounds_inc=%llu)",
                  fam.name.c_str(), gt8_samples.load(), gt8_bad_policy.load(),
                  static_cast<unsigned long long>(gt8_rounds_inc.load()));

            wait_idle_and_check_vmm(srv1.port, fam.name, "between_c12", fam.name == "muse" ? boot_mb : -1.0);
            const uint64_t r0 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds", 0);
            auto out_stag = run_concurrent_batch(srv1.port, make_staggered_c12_reqs(fam.name));
            const uint64_t r1 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds", 0);
            for (const auto& o : out_stag) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s] c12->c4 fail", fam.name.c_str());
            CHECK(r1 > r0, "[%s] c=12->c=4 recovery did NOT re-enable batch spec!", fam.name.c_str());
            std::printf("  [PASS] %s c=12 auto-disable (gt8_samples=%d, gt8_rounds_inc=0) & c=12->c=4 recovery (rounds+=%llu)\n",
                        fam.name.c_str(), gt8_samples.load(), static_cast<unsigned long long>(r1 - r0));
        }

        // 3c) Codex B1 Backpressure regression: 10 active slots (1 slow/backpressured SSE + 9 sync) -> spec_rounds == 0 while >8, 0 crash!
        wait_idle_and_check_vmm(srv1.port, fam.name, "pre_backpressure", fam.name == "muse" ? boot_mb : -1.0);
        {
            const int n_tot = 10;
            std::vector<ChatOut> outs(static_cast<size_t>(n_tot));
            ThreadBarrier bar(n_tot);
            std::atomic<bool> stop_watch{false};
            std::atomic<int> gt8_samples{0};
            std::atomic<uint64_t> gt8_rounds_inc{0};
            std::thread watcher([&]() {
                bool prev_gt8 = false;
                uint64_t prev_r = 0;
                while (!stop_watch.load(std::memory_order_acquire)) {
                    HttpResp resp = http_request(srv1.port, "GET", "/v1/telemetry", "", nullptr, 2000);
                    if (resp.status == 200) {
                        JsonVal j;
                        if (parse_json_root_public(resp.body, j)) {
                            const uint64_t act = json_u64(j, "active_slots", 0);
                            const uint64_t rnd = json_u64(j, "batch_spec_rounds", 0);
                            if (act > 8) {
                                gt8_samples.fetch_add(1, std::memory_order_relaxed);
                                if (prev_gt8 && rnd > prev_r) gt8_rounds_inc.fetch_add(rnd - prev_r, std::memory_order_relaxed);
                                prev_gt8 = true;
                                prev_r = rnd;
                            } else {
                                prev_gt8 = false;
                            }
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            });
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(n_tot));
            for (int i = 0; i < n_tot; ++i) {
                ths.emplace_back([&, i]() {
                    ChatReq r;
                    r.model = fam.name;
                    r.prompt = "Backpressure regression prompt for 10 active slots test.";
                    r.max_tokens = 110;
                    r.temperature = 0.0;
                    if (i == 0) {
                        outs[0] = chat_sse_client(srv1.port, r, nullptr, nullptr, nullptr, /*slow_pause_ms=*/80, &bar);
                    } else {
                        outs[static_cast<size_t>(i)] = chat_sync(srv1.port, r, &bar);
                    }
                });
            }
            for (auto& t : ths) t.join();
            stop_watch.store(true, std::memory_order_release);
            watcher.join();
            for (int i = 0; i < n_tot; ++i) {
                CHECK(outs[static_cast<size_t>(i)].status == 200 && outs[static_cast<size_t>(i)].completion_tokens > 0,
                      "[%s] backpressure slot %d failed (HTTP %d, toks=%d)",
                      fam.name.c_str(), i, outs[static_cast<size_t>(i)].status,
                      outs[static_cast<size_t>(i)].completion_tokens);
            }
            CHECK(gt8_samples.load() > 0 && gt8_rounds_inc.load() == 0,
                  "[%s] backpressure 10-slot check failed (gt8_samples=%d, gt8_rounds_inc=%llu)",
                  fam.name.c_str(), gt8_samples.load(), static_cast<unsigned long long>(gt8_rounds_inc.load()));
            std::printf("  [PASS] %s B1 Backpressure (10 slots incl. slow SSE: gt8_samples=%d, gt8_rounds_inc=0, 10/10 HTTP 200)\n",
                        fam.name.c_str(), gt8_samples.load());
        }

        // 3d) Mid-burst edge cases: max_tokens=5, stop-string, <think>, solo->batch SSE promo
        {
            // max_tokens=5
            auto m5 = run_concurrent_batch(srv1.port, make_greedy_reqs(fam.name, 2, 5));
            for (const auto& o : m5) {
                CHECK(o.status == 200 && o.completion_tokens > 0 && o.completion_tokens <= 5,
                      "[%s] max_tokens=5 violation (%d)", fam.name.c_str(), o.completion_tokens);
            }
            // Stop-string
            if (g2[1].text.size() >= 8) {
                auto stop_reqs = make_greedy_reqs(fam.name, 2, 20);
                const std::string stop_tok = g2[1].text.substr(g2[1].text.size() / 2, 3);
                stop_reqs[0].stop = {stop_tok};
                stop_reqs[1].stop = {stop_tok};
                auto sp = run_concurrent_batch(srv1.port, stop_reqs);
                CHECK(sp[0].status == 200 && sp[1].status == 200, "[%s] stop-string HTTP error", fam.name.c_str());
                CHECK(sp[1].text.find(stop_tok) == std::string::npos,
                      "[%s] stop string '%s' leaked into '%s'", fam.name.c_str(), stop_tok.c_str(), sp[1].text.c_str());
            }
            // <think> wrap
            if (fam.supports_think) {
                auto th_reqs = make_greedy_reqs(fam.name, 2, 32);
                for (auto& r : th_reqs) r.enable_thinking = true;
                auto th_out = run_concurrent_batch(srv1.port, th_reqs);
                for (const auto& o : th_out) {
                    CHECK(o.status == 200 && o.completion_tokens > 0, "[%s] <think> wrap failed", fam.name.c_str());
                }
            }
            // Solo -> batch promotion (c=1 -> c=2 SSE)
            wait_idle_and_check_vmm(srv1.port, fam.name, "pre_promo", fam.name == "muse" ? boot_mb : -1.0);
            {
                std::atomic<bool> got_first{false};
                std::mutex trig_mu;
                std::condition_variable trig_cv;
                ChatOut r1_out, r2_out;
                auto greqs = make_greedy_reqs(fam.name, 2, 24);
                std::thread t1([&]() {
                    r1_out = chat_sse_client(srv1.port, greqs[0], &got_first, &trig_mu, &trig_cv);
                });
                {
                    std::unique_lock<std::mutex> lk(trig_mu);
                    trig_cv.wait_for(lk, std::chrono::seconds(30), [&] { return got_first.load(); });
                }
                r2_out = chat_sync(srv1.port, greqs[1]);
                t1.join();
                CHECK(r1_out.status == 200 && !r1_out.text.empty() && r2_out.status == 200 && !r2_out.text.empty(),
                      "[%s] c=1->c=2 SSE promotion failed", fam.name.c_str());
            }
            // Strict idle VMM reclaim after all tests drain
            wait_idle_and_check_vmm(srv1.port, fam.name, "post_all_idle", fam.name == "muse" ? boot_mb : -1.0);
            std::printf("  [PASS] %s Edge cases (max_tokens=5, stop, think=%d, c1->c2 SSE promo, strict idle VMM=0)\n",
                        fam.name.c_str(), fam.supports_think ? 1 : 0);
        }
        srv1.stop();
    }

    // 4) Muse opt-in `OPTC_MUSE_SPEC_ALLOW_M4=1` check (default is T<=16 M2; opt-in allows T>16 M4)
    if (fam.name == "muse") {
        ServerProc srv_m4;
        srv_m4.start(server_exe, s_args, "1", (tmp_dir / "muse_http_allow_m4.log").string(),
                     {{"OPTC_MUSE_SPEC_ALLOW_M4", "1"}});
        const double boot_mb = wait_idle_and_check_vmm(srv_m4.port, fam.name, "m4_boot_idle", -1.0, /*is_boot=*/true);
        const uint64_t r0 = json_u64(get_json(srv_m4.port, "/v1/telemetry"), "batch_spec_rounds", 0);
        auto m4_g4 = run_concurrent_batch(srv_m4.port, make_greedy_reqs(fam.name, 4, 20));
        auto m4_g8 = run_concurrent_batch(srv_m4.port, make_greedy_reqs(fam.name, 8, 20));
        const uint64_t r1 = json_u64(get_json(srv_m4.port, "/v1/telemetry"), "batch_spec_rounds", 0);
        for (const auto& o : m4_g4) CHECK(o.status == 200 && o.completion_tokens > 0, "[muse/m4_g4] fail");
        for (const auto& o : m4_g8) CHECK(o.status == 200 && o.completion_tokens > 0, "[muse/m4_g8] fail");
        CHECK(r1 > r0, "[muse] OPTC_MUSE_SPEC_ALLOW_M4=1 did not run batch_spec_rounds!");
        wait_idle_and_check_vmm(srv_m4.port, fam.name, "m4_post_idle", boot_mb);
        std::printf("  [PASS] muse Opt-in OPTC_MUSE_SPEC_ALLOW_M4=1 (c=4,8 OK, rounds+=%llu, idle VMM=0)\n",
                    static_cast<unsigned long long>(r1 - r0));
        srv_m4.stop();
    }
}

} // namespace

int main(int argc, char** argv) {
  try {
#ifndef _WIN32
    ::signal(SIGPIPE, SIG_IGN);
#endif
    WsaInit wsa;
    std::string server_exe;
    std::string python_exe = "python";
    std::string repo_root  = ".";
    std::string tmp_dir_s;
    std::string model_filter = "all";
    bool strict_bit_exact = true; // STRICT ON by default!

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--server" && i + 1 < argc) server_exe = argv[++i];
        else if (arg == "--python" && i + 1 < argc) python_exe = argv[++i];
        else if (arg == "--repo-root" && i + 1 < argc) repo_root = argv[++i];
        else if (arg == "--tmp-dir" && i + 1 < argc) tmp_dir_s = argv[++i];
        else if (arg == "--model-filter" && i + 1 < argc) model_filter = argv[++i];
        else if (arg == "--strict") strict_bit_exact = true;
    }
    CHECK(!server_exe.empty(), "--server <path/to/phylotic-server> is required");
    CHECK(strict_bit_exact, "Strict bit-exact parity is mandatory");

    const fs::path root = fs::absolute(fs::path(repo_root));
    const fs::path tmp_dir = tmp_dir_s.empty()
        ? (fs::temp_directory_path() / "phylotic_batch_spec_l2")
        : fs::absolute(fs::path(tmp_dir_s));
    fs::create_directories(tmp_dir);

    auto want = [&](const std::string& f) {
        return model_filter == "all" || model_filter == f;
    };

    const fs::path tok_q4   = root / "tests" / "fixtures" / "mini_tokenizer.json";
    const fs::path tok_muse = root / "tests" / "fixtures" / "mini_muse_tokenizer.json";
    const fs::path tools    = root / "tools";

    auto ensure_gen = [&](const fs::path& expected_file, const std::vector<std::string>& script_args) {
        if (fs::exists(expected_file) && fs::file_size(expected_file) > 1024) return;
        std::vector<std::string> cmd{python_exe};
        cmd.insert(cmd.end(), script_args.begin(), script_args.end());
        std::printf("[L2] Generating fixture: %s\n", expected_file.filename().string().c_str());
        const int rc = run_subprocess_argv(cmd);
        CHECK(rc == 0 && fs::exists(expected_file), "Fixture generation failed (rc=%d) for %s",
              rc, expected_file.string().c_str());
    };

    std::vector<FamilyConfig> families;

    if (want("qwen4")) {
        const fs::path m  = tmp_dir / "qwen4_mini_m8.jane";
        const fs::path d  = tmp_dir / "qwen4_mini_dmtp.jane";
        const fs::path da = tmp_dir / "qwen4_mini_dmtp_aligned.jane";
        ensure_gen(m, {(tools / "gen_mini_jane.py").string(), "--output", m.string()});
        ensure_gen(d, {(tools / "gen_mini_dmtp.py").string(), "--output", d.string(), "--target-jane", m.string()});
        families.push_back(FamilyConfig{
            "qwen4", true, true, 3, m, {}, tok_q4, d, da, tmp_dir / "qwen4_transitions.json", "gen_mini_dmtp.py"
        });
    }
    if (want("muse")) {
        const fs::path m  = tmp_dir / "muse_mini.jane";
        const fs::path d  = tmp_dir / "muse_mini_dflash2.jane";
        const fs::path da = tmp_dir / "muse_mini_dflash2_aligned.jane";
        ensure_gen(m, {(tools / "gen_mini_muse_jane.py").string(), "--output", m.string()});
        ensure_gen(d, {(tools / "gen_mini_muse_dflash2.py").string(), "--output", d.string()});
        families.push_back(FamilyConfig{
            "muse", false, true, 8, m, {}, tok_muse, d, da, tmp_dir / "muse_transitions.json", "gen_mini_muse_dflash2.py"
        });
    }
    if (want("nano")) {
        const fs::path m  = tmp_dir / "nemochonk_mini.jane";
        const fs::path d  = tmp_dir / "nemochonk_mini_dflash2.jane";
        const fs::path da = tmp_dir / "nemochonk_mini_dflash2_aligned.jane";
        ensure_gen(m, {(tools / "gen_mini_nemochonk_jane.py").string(), "--output", m.string(), "--dflash2-out", d.string()});
        families.push_back(FamilyConfig{
            "nano", true, false, 8, m, {}, tok_muse, d, da, tmp_dir / "nano_transitions.json", "gen_mini_nemochonk_jane.py"
        });
    }
    if (want("flash-next")) {
        const fs::path m  = tmp_dir / "flash_next_mini.jane";
        const fs::path p  = tmp_dir / "flash_next_mini_ng3.ple";
        const fs::path d  = tmp_dir / "flash_next_mini_dflash2.jane";
        const fs::path da = tmp_dir / "flash_next_mini_dflash2_aligned.jane";
        ensure_gen(m, {(tools / "gen_mini_flash_next.py").string(), "--output", m.string(), "--ple-out", p.string(), "--dflash2-out", d.string()});
        families.push_back(FamilyConfig{
            "flash-next", true, false, 8, m, p, tok_q4, d, da, tmp_dir / "flash_next_transitions.json", "gen_mini_flash_next.py"
        });
    }

    std::printf("=== Phylotic PR #39 Batched Speculation L2 Mini E2E Suite (%zu families, STRICT=ON) ===\n",
                families.size());
    for (const auto& fam : families) {
        run_family_inprocess_strict_parity(python_exe, tools, fam);
        run_family_http_e2e(server_exe, tmp_dir, fam);
    }
    std::printf("\n=== ALL L2 MINI E2E SUITES PASSED (100%% STRICT BIT-EXACT + PARTIAL ACCEPT/REJECT) ===\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "L2 suite aborted: %s\n", e.what());
    return 1;
  }
}
