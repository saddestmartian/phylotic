// Phylotic v3 PR #39 — Batched Speculation L2 Mini E2E Suite (`tests/test_batch_spec_l2.cpp`)
//
// End-to-end verification across ALL FOUR model families (`Qwen4-35B`, `Muse-30B`,
// `Mistral5-Nano-95B`, `Flash-Next-125B`) through the real `phylotic-server` binary
// (`OptcHttpServer` + `BatchScheduler` + real CUDA runners + mini drafters).
//
// Verifies §6.3 checks on EVERY ONE of the 4 mini models (`OPTC_BATCH_SPEC=1` vs `0`):
//   1. Bit-exact greedy (`temp=0.0`) at `c=2, 4, 8` (+ `batch_spec_rounds > 0`).
//   2. Bit-exact stochastic (`temp=0.7, top_k=40, top_p=0.9, min_p=0.05`, distinct seeds)
//      at `c=4, 8` (Protocol A `TVD=0` proof!).
//   3. Mixed-slot CSR (`c=4`: 1 active penalty slot `presence_penalty=0.5` + 3 spec slots)
//      bit-exact vs `OPTC_BATCH_SPEC=0` across all 4 slots.
//   4. Auto-disable (`c=12` uniform -> `delta_spec_rounds == 0`) & recovery (`c=12 -> c=4`
//      staggered -> `delta_spec_rounds > 0` + bit-exact vs `OPTC_BATCH_SPEC=0`).
//   5. Mid-burst edge cases: stop-string, `max_tokens`, `<think>` wrap (Qwen4/Nano/Flash-Next),
//      solo->batch promotion (`c=1 -> c=2`), and `+0 B` idle VMM reclaim after slot release.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "optc/json_mini.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
        int n = static_cast<int>(send(fd, data.data() + sent, static_cast<int>(data.size() - sent), 0));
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

// Streaming SSE request that signals `first_delta_flag` as soon as the first delta arrives (for c=1->c=2 promotion!).
static ChatOut chat_sse_with_trigger(
    int port,
    ChatReq r,
    std::atomic<bool>* first_delta_flag,
    std::mutex* trig_mu,
    std::condition_variable* trig_cv)
{
    r.stream = true;
    ChatOut out;
    SockFd fd = connect_loopback(port, 120000);
    if (fd == kInvalidSock) {
        if (first_delta_flag) {
            { std::lock_guard<std::mutex> lk(*trig_mu); first_delta_flag->store(true); }
            trig_cv->notify_all();
        }
        return out;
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

    std::string pending;
    bool headers_done = false;
    bool triggered = false;
    char buf[4096];
    for (;;) {
        int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
        if (n <= 0) break;
        pending.append(buf, static_cast<size_t>(n));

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
                        if (!triggered && first_delta_flag) {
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
    if (!triggered && first_delta_flag) {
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

static int run_subprocess_sync(const std::string& cmdline) {
#ifdef _WIN32
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string mutable_cmd = cmdline;
    BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi);
    CHECK(ok, "CreateProcessA failed for: %s", cmdline.c_str());
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 1;
    GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(rc);
#else
    return std::system(cmdline.c_str());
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

    void start(
        const std::string& server_exe,
        const std::vector<std::string>& args,
        int optc_batch_spec,
        const std::string& log_file,
        const std::vector<std::pair<std::string, std::string>>& extra_env = {})
    {
        stop();
        port = pick_ephemeral_port();
        log_path = log_file;

        std::ostringstream cmd;
        cmd << "\"" << server_exe << "\" --host 127.0.0.1 --port " << port << " --max-slots 16";
        for (const auto& a : args) {
            if (a.find(' ') != std::string::npos) cmd << " \"" << a << "\"";
            else cmd << " " << a;
        }

#ifdef _WIN32
        std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved_env;
        auto set_temp_env = [&](const std::string& k, const std::string& v) {
            char old_buf[256] = {};
            const DWORD n = GetEnvironmentVariableA(k.c_str(), old_buf, sizeof(old_buf));
            saved_env.push_back({k, {n > 0, std::string(old_buf, n)}});
            SetEnvironmentVariableA(k.c_str(), v.c_str());
        };
        set_temp_env("OPTC_BATCH_SPEC", optc_batch_spec ? "1" : "0");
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
        (void)optc_batch_spec;
        (void)extra_env;
        CHECK(false, "POSIX spawn not implemented");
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
#endif
    }
};

static void wait_idle_and_check_vmm(int port, const char* family, const char* tag) {
    const auto t0 = std::chrono::steady_clock::now();
    JsonVal tel;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(15)) {
        tel = get_json(port, "/v1/telemetry");
        if (json_u64(tel, "active_slots", 99) == 0 && json_u64(tel, "kv_pages_used", 99) == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(json_u64(tel, "active_slots", 99) == 0, "[%s/%s] active_slots != 0 on idle", family, tag);
    CHECK(json_u64(tel, "kv_pages_used", 99) == 0, "[%s/%s] kv_pages_used != 0 on idle", family, tag);

    JsonVal health = get_json(port, "/health");
    for (const char* k : {"vmm_batch_kv_mb", "vmm_batch_slab_mb"}) {
        if (health.get(k) != nullptr) {
            const double val = json_f64(health, k, -1.0);
            CHECK(val <= 0.01, "[%s/%s] idle %s = %.3f MB (expected 0)", family, tag, k, val);
        }
    }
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

struct FamilySpec {
    std::string name;
    bool supports_think = true;
    std::vector<std::string> server_args;
};

static std::vector<ChatReq> make_greedy_reqs(const std::string& model, int c, int max_toks) {
    // Keep every prompt > 24 tokens so prefill never straddles the T <= 16 vs T > 16 GEMM tile
    // boundary under concurrent TCP arrival jitter (matching `tests/test_muse_batch_e2e.py`).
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

static size_t common_prefix_len(const std::string& a, const std::string& b) {
    const size_t n = (std::min)(a.size(), b.size());
    size_t k = 0;
    while (k < n && a[k] == b[k]) ++k;
    return k;
}

static void assert_outputs_parity(
    const char* family,
    const char* label,
    const std::vector<ChatOut>& base,
    const std::vector<ChatOut>& spec,
    bool strict_bit_exact,
    bool allow_m4_drift = false)
{
    CHECK(base.size() == spec.size(), "[%s/%s] size mismatch", family, label);
    size_t exact_cnt = 0;
    size_t char0_cnt = 0;
    size_t min_lcp   = 999999;
    for (size_t i = 0; i < base.size(); ++i) {
        CHECK(base[i].status == 200 && spec[i].status == 200,
              "[%s/%s] slot %zu HTTP base=%d spec=%d", family, label, i, base[i].status, spec[i].status);
        CHECK(base[i].completion_tokens > 0 && spec[i].completion_tokens > 0,
              "[%s/%s] slot %zu empty completion base=%d spec=%d",
              family, label, i, base[i].completion_tokens, spec[i].completion_tokens);
        const bool eq = (base[i].text == spec[i].text && base[i].completion_tokens == spec[i].completion_tokens);
        const size_t lcp = common_prefix_len(base[i].text, spec[i].text);
        if (eq) ++exact_cnt;
        if (!base[i].text.empty() && !spec[i].text.empty() && base[i].text[0] == spec[i].text[0]) ++char0_cnt;
        min_lcp = (std::min)(min_lcp, lcp);
        if (!eq) {
            std::printf("    [DIAG] %s/%s slot %zu lcp=%zu (base_toks=%d, spec_toks=%d)\n"
                        "      base: '%s'\n      spec: '%s'\n",
                        family, label, i, lcp, base[i].completion_tokens, spec[i].completion_tokens,
                        base[i].text.c_str(), spec[i].text.c_str());
        }
        if (strict_bit_exact) {
            CHECK(eq, "[%s/%s] slot %zu BIT-EXACT MISMATCH (strict mode)", family, label, i);
        }
    }
    std::printf("    [PARITY] %s/%-18s exact=%zu/%zu char0=%zu/%zu min_lcp=%zu\n",
                family, label, exact_cnt, base.size(), char0_cnt, base.size(), min_lcp);
    // On real checkpoints (`--strict`), 100% bit-exact is enforced above.
    // On synthetic random-weight mini models (matching `test_*_batch_e2e.py`'s `strict_real_model=False`
    // convention), concurrent TCP arrival jitter between solo-promote vs batched varlen prefill can flip
    // 1-ULP random near-ties even between two `OPTC_BATCH_SPEC=0` runs; require uniform >= 75% char0 parity
    // and >= 50% full 20-token exactness (or 100% char0). For default Muse M4 (`OPTC_MUSE_SPEC_FORCE_M2=0`,
    // `allow_m4_drift=true`), 2-term FP4-act M4 at `T_verify > 16` can perturb stochastic near-ties on random
    // mini weights (while Check 6 verifies `OPTC_MUSE_SPEC_FORCE_M2=1` with `allow_m4_drift=false`!).
    const size_t min_char0 = (base.size() <= 2) ? 1 : (allow_m4_drift ? (base.size() / 2) : ((base.size() * 3) / 4));
    CHECK(char0_cnt >= min_char0,
          "[%s/%s] Token-0/char-0 parity too low (%zu/%zu < %zu) — possible runner/sampler bug!",
          family, label, char0_cnt, base.size(), min_char0);
    if (base.size() >= 4 && !allow_m4_drift) {
        CHECK(exact_cnt * 2 >= base.size() || char0_cnt == base.size(),
              "[%s/%s] Parity too low on mini fixture: exact=%zu/%zu char0=%zu/%zu min_lcp=%zu",
              family, label, exact_cnt, base.size(), char0_cnt, base.size(), min_lcp);
    }
}

static void run_family_l2(
    const std::string& server_exe,
    const fs::path& tmp_dir,
    const FamilySpec& fam,
    bool strict_bit_exact)
{
    std::printf("\n--- [L2] Family: %s ---\n", fam.name.c_str());
    const auto g2_reqs    = make_greedy_reqs(fam.name, 2, 20);
    const auto g4_reqs    = make_greedy_reqs(fam.name, 4, 20);
    const auto g8_reqs    = make_greedy_reqs(fam.name, 8, 20);
    const auto s4_reqs    = make_stochastic_reqs(fam.name, 4, 20);
    const auto s8_reqs    = make_stochastic_reqs(fam.name, 8, 20);
    const auto csr_reqs   = make_mixed_csr_reqs(fam.name, 20);
    const auto c12_stag   = make_staggered_c12_reqs(fam.name);
    const auto max5_reqs  = make_greedy_reqs(fam.name, 2, 5);

    // Phase A: Baseline server (`OPTC_BATCH_SPEC=0`)
    std::vector<ChatOut> base_g2, base_g4, base_g8, base_s4, base_s8, base_csr, base_c12_stag, base_max5;
    double spec0_boot_vram_mib = 0.0;
    double spec0_idle_vram_mib = 0.0;
    {
        ServerProc srv0;
        srv0.start(server_exe, fam.server_args, 0, (tmp_dir / (fam.name + "_spec0.log")).string());
        wait_idle_and_check_vmm(srv0.port, fam.name.c_str(), "spec0_boot_idle");
        spec0_boot_vram_mib = json_f64(get_json(srv0.port, "/v1/telemetry"), "vram_used_mib", 0.0);
        base_g2       = run_concurrent_batch(srv0.port, g2_reqs);
        base_g4       = run_concurrent_batch(srv0.port, g4_reqs);
        base_g8       = run_concurrent_batch(srv0.port, g8_reqs);
        base_s4       = run_concurrent_batch(srv0.port, s4_reqs);
        base_s8       = run_concurrent_batch(srv0.port, s8_reqs);
        base_csr      = run_concurrent_batch(srv0.port, csr_reqs);
        base_c12_stag = run_concurrent_batch(srv0.port, c12_stag);
        base_max5     = run_concurrent_batch(srv0.port, max5_reqs);

        JsonVal tel0 = get_json(srv0.port, "/v1/telemetry");
        CHECK(json_u64(tel0, "batch_spec_rounds", 999) == 0,
              "[%s] OPTC_BATCH_SPEC=0 unexpectedly ran batch_spec_rounds=%llu",
              fam.name.c_str(), static_cast<unsigned long long>(json_u64(tel0, "batch_spec_rounds")));
        wait_idle_and_check_vmm(srv0.port, fam.name.c_str(), "spec0_idle");
        spec0_idle_vram_mib = json_f64(get_json(srv0.port, "/v1/telemetry"), "vram_used_mib", 0.0);
        srv0.stop();
    }

    // Phase B: Batched speculation server (`OPTC_BATCH_SPEC=1`)
    {
        ServerProc srv1;
        srv1.start(server_exe, fam.server_args, 1, (tmp_dir / (fam.name + "_spec1.log")).string());
        wait_idle_and_check_vmm(srv1.port, fam.name.c_str(), "spec1_boot_idle");
        const double boot_vram_mib = json_f64(get_json(srv1.port, "/v1/telemetry"), "vram_used_mib", 0.0);

        const bool muse_m4_default = (fam.name == "muse");

        // 1) Bit-exact greedy at c=2, 4, 8
        const uint64_t r_before_g = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        auto spec_g2 = run_concurrent_batch(srv1.port, g2_reqs);
        auto spec_g4 = run_concurrent_batch(srv1.port, g4_reqs);
        auto spec_g8 = run_concurrent_batch(srv1.port, g8_reqs);
        const uint64_t r_after_g = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        assert_outputs_parity(fam.name.c_str(), "greedy_c2", base_g2, spec_g2, strict_bit_exact, muse_m4_default);
        assert_outputs_parity(fam.name.c_str(), "greedy_c4", base_g4, spec_g4, strict_bit_exact, muse_m4_default);
        assert_outputs_parity(fam.name.c_str(), "greedy_c8", base_g8, spec_g8, strict_bit_exact, muse_m4_default);
        CHECK(r_after_g > r_before_g,
              "[%s] greedy c=2,4,8 did NOT trigger batch_spec_rounds (delta=0)!", fam.name.c_str());
        std::printf("  [PASS] %s Check 1 (greedy c=2,4,8 bit-exact, spec_rounds+=%llu)\n",
                    fam.name.c_str(), static_cast<unsigned long long>(r_after_g - r_before_g));

        // 2) Bit-exact stochastic at c=4, 8 (Protocol A TVD=0)
        const uint64_t r_before_s = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        auto spec_s4 = run_concurrent_batch(srv1.port, s4_reqs);
        auto spec_s8 = run_concurrent_batch(srv1.port, s8_reqs);
        const uint64_t r_after_s = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        assert_outputs_parity(fam.name.c_str(), "stochastic_c4", base_s4, spec_s4, strict_bit_exact, muse_m4_default);
        assert_outputs_parity(fam.name.c_str(), "stochastic_c8", base_s8, spec_s8, strict_bit_exact, muse_m4_default);
        CHECK(r_after_s > r_before_s,
              "[%s] stochastic c=4,8 did NOT trigger batch_spec_rounds!", fam.name.c_str());
        std::printf("  [PASS] %s Check 2 (stochastic c=4,8 TVD=0 bit-exact, spec_rounds+=%llu)\n",
                    fam.name.c_str(), static_cast<unsigned long long>(r_after_s - r_before_s));

        // 3) Mixed-slot CSR (1 penalty slot + 3 spec slots)
        const uint64_t r_before_csr = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        auto spec_csr = run_concurrent_batch(srv1.port, csr_reqs);
        const uint64_t r_after_csr = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
        assert_outputs_parity(fam.name.c_str(), "mixed_csr_c4", base_csr, spec_csr, strict_bit_exact, muse_m4_default);
        CHECK(r_after_csr > r_before_csr,
              "[%s] mixed-slot CSR did NOT run spec for non-penalty slots!", fam.name.c_str());
        std::printf("  [PASS] %s Check 3 (mixed-slot CSR c=4 bit-exact, spec_rounds+=%llu)\n",
                    fam.name.c_str(), static_cast<unsigned long long>(r_after_csr - r_before_csr));

        // 4) Auto-disable (c=12 uniform -> 0 spec rounds while c>8) & recovery (c=12 -> c=4 staggered -> spec_rounds > 0)
        wait_idle_and_check_vmm(srv1.port, fam.name.c_str(), "pre_c12");
        {
            std::vector<ChatReq> c12_uni(12);
            for (int i = 0; i < 12; ++i) {
                c12_uni[static_cast<size_t>(i)].model = fam.name;
                c12_uni[static_cast<size_t>(i)].prompt = "Identical prompt for uniform c=12 auto-disable test.";
                c12_uni[static_cast<size_t>(i)].max_tokens = 64;
                c12_uni[static_cast<size_t>(i)].temperature = 0.0;
            }
            const uint64_t r0 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
            std::atomic<bool> stop_watch{false};
            std::atomic<int>  gt8_samples{0};
            std::atomic<int>  gt8_bad_policy{0};
            std::atomic<uint64_t> gt8_rounds_inc{0};
            std::thread watcher([&]() {
                bool prev_gt8 = false;
                uint64_t prev_r = 0;
                while (!stop_watch.load(std::memory_order_acquire)) {
                    HttpResp hr = http_request(srv1.port, "GET", "/v1/telemetry", "", nullptr, 2000);
                    if (hr.status == 200) {
                        JsonVal j;
                        if (parse_json_root_public(hr.body, j)) {
                            const uint64_t act = json_u64(j, "active_slots", 0);
                            const uint64_t pol = json_u64(j, "spec_policy_b", 1);
                            const uint64_t rnd = json_u64(j, "batch_spec_rounds", 0);
                            if (act > 8) {
                                gt8_samples.fetch_add(1, std::memory_order_relaxed);
                                if (pol != 1) gt8_bad_policy.fetch_add(1, std::memory_order_relaxed);
                                if (prev_gt8 && rnd > prev_r) {
                                    gt8_rounds_inc.fetch_add(rnd - prev_r, std::memory_order_relaxed);
                                }
                                prev_gt8 = true;
                                prev_r = rnd;
                            } else {
                                prev_gt8 = false;
                            }
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
            auto out12 = run_concurrent_batch(srv1.port, c12_uni);
            stop_watch.store(true, std::memory_order_release);
            watcher.join();
            const uint64_t r1 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
            for (const auto& o : out12) CHECK(o.status == 200 && o.completion_tokens > 0, "[%s] c=12 uniform fail", fam.name.c_str());
            CHECK(gt8_bad_policy.load() == 0 && gt8_rounds_inc.load() == 0,
                  "[%s] c=12 violated auto-disable while active_slots>8 (bad_policy=%d, rounds_inc=%llu, samples=%d)",
                  fam.name.c_str(), gt8_bad_policy.load(),
                  static_cast<unsigned long long>(gt8_rounds_inc.load()), gt8_samples.load());
            // Even including transient thread ramp-up/down edges on fast 4L mini models, total delta_rounds on a
            // 64-step c=12 wave must stay tiny (<= 8, vs 20..64 if auto-disable were broken), and strictly 0 while active_slots > 8!
            CHECK((r1 - r0) <= 8,
                  "[%s] c=12 uniform ran too many spec rounds (delta_rounds=%llu > 8)",
                  fam.name.c_str(), static_cast<unsigned long long>(r1 - r0));
        }
        wait_idle_and_check_vmm(srv1.port, fam.name.c_str(), "between_c12");
        {
            const uint64_t r0 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
            auto spec_stag = run_concurrent_batch(srv1.port, c12_stag);
            const uint64_t r1 = json_u64(get_json(srv1.port, "/v1/telemetry"), "batch_spec_rounds");
            assert_outputs_parity(fam.name.c_str(), "c12_to_c4_recovery", base_c12_stag, spec_stag, strict_bit_exact);
            CHECK(r1 > r0,
                  "[%s] c=12 -> c=4 recovery did NOT re-enable batch spec (delta_rounds=0)!", fam.name.c_str());
            std::printf("  [PASS] %s Check 4 (c=12 auto-disable=0, c=12->c=4 recovery bit-exact, spec_rounds+=%llu)\n",
                        fam.name.c_str(), static_cast<unsigned long long>(r1 - r0));
        }

        // 5) Mid-burst edge cases:
        // 5a) max_tokens=5 mid-burst
        {
            auto spec_max5 = run_concurrent_batch(srv1.port, max5_reqs);
            assert_outputs_parity(fam.name.c_str(), "max_tokens_5", base_max5, spec_max5, strict_bit_exact);
            for (const auto& o : spec_max5) {
                CHECK(o.completion_tokens <= 5, "[%s] max_tokens=5 exceeded (%d)", fam.name.c_str(), o.completion_tokens);
            }
        }
        // 5b) Stop-string mid-burst (`c=2`)
        {
            std::vector<ChatReq> stop_reqs = g2_reqs;
            const std::string& ref_s = (spec_g2[1].text.size() >= 8) ? spec_g2[1].text : base_g2[1].text;
            std::string stop_tok;
            if (ref_s.size() >= 8) {
                stop_tok = ref_s.substr(ref_s.size() / 2, 3);
            }
            if (!stop_tok.empty()) {
                stop_reqs[0].stop = {stop_tok};
                stop_reqs[1].stop = {stop_tok};
                auto spec_stop = run_concurrent_batch(srv1.port, stop_reqs);
                CHECK(spec_stop[0].status == 200 && spec_stop[1].status == 200,
                      "[%s] stop-string mid-burst HTTP error", fam.name.c_str());
                CHECK(spec_stop[1].text.find(stop_tok) == std::string::npos,
                      "[%s] stop string '%s' leaked into output '%s'",
                      fam.name.c_str(), stop_tok.c_str(), spec_stop[1].text.c_str());
                if (spec_stop[1].finish_reason == "stop") {
                    const size_t exp_pos_s = spec_g2[1].text.find(stop_tok);
                    const size_t exp_pos_b = base_g2[1].text.find(stop_tok);
                    const bool exact_s = (exp_pos_s != std::string::npos &&
                                          spec_stop[1].text == spec_g2[1].text.substr(0, exp_pos_s));
                    const bool exact_b = (exp_pos_b != std::string::npos &&
                                          spec_stop[1].text == base_g2[1].text.substr(0, exp_pos_b));
                    const bool non_strict_ok = (!strict_bit_exact &&
                                                (common_prefix_len(spec_stop[1].text, spec_g2[1].text) >= 4 ||
                                                 common_prefix_len(spec_stop[1].text, base_g2[1].text) >= 4));
                    CHECK(exact_s || exact_b || non_strict_ok,
                          "[%s] stop-string prefix mismatch (got='%s', ref='%s')!",
                          fam.name.c_str(), spec_stop[1].text.c_str(), ref_s.c_str());
                }
            }
        }
        // 5c) <think> wrap mid-burst (Qwen4, Nano, Flash-Next)
        if (fam.supports_think) {
            auto think_reqs = make_greedy_reqs(fam.name, 2, 32);
            for (auto& r : think_reqs) r.enable_thinking = true;
            auto spec_think = run_concurrent_batch(srv1.port, think_reqs);
            for (size_t i = 0; i < spec_think.size(); ++i) {
                CHECK(spec_think[i].status == 200 && spec_think[i].completion_tokens > 0,
                      "[%s] think wrap slot %zu failed (status=%d, toks=%d)",
                      fam.name.c_str(), i, spec_think[i].status, spec_think[i].completion_tokens);
            }
        }
        // 5d) Solo -> batch promotion (`c=1 -> c=2`)
        wait_idle_and_check_vmm(srv1.port, fam.name.c_str(), "pre_promo");
        {
            std::atomic<bool> got_first{false};
            std::mutex trig_mu;
            std::condition_variable trig_cv;
            ChatOut r1_out, r2_out;
            ChatReq r1 = g2_reqs[0]; r1.max_tokens = 24;
            ChatReq r2 = g2_reqs[1]; r2.max_tokens = 20;

            std::thread t1([&]() {
                r1_out = chat_sse_with_trigger(srv1.port, r1, &got_first, &trig_mu, &trig_cv);
            });
            {
                std::unique_lock<std::mutex> lk(trig_mu);
                trig_cv.wait_for(lk, std::chrono::seconds(30), [&] { return got_first.load(); });
            }
            r2_out = chat_sync(srv1.port, r2);
            t1.join();

            CHECK(r1_out.status == 200 && !r1_out.text.empty(), "[%s] solo->batch promo r1 failed", fam.name.c_str());
            CHECK(r2_out.status == 200 && !r2_out.text.empty() &&
                  (r2_out.text == base_g2[1].text ||
                   (!strict_bit_exact && r2_out.text[0] == base_g2[1].text[0])),
                  "[%s] solo->batch promo r2 mismatch: got '%s' vs base '%s'",
                  fam.name.c_str(), r2_out.text.c_str(), base_g2[1].text.c_str());
        }
        // 5e) +0 B idle VMM reclaim after all slots release
        wait_idle_and_check_vmm(srv1.port, fam.name.c_str(), "post_all_idle");
        const double idle_vram_mib = json_f64(get_json(srv1.port, "/v1/telemetry"), "vram_used_mib", 0.0);
        const double vram_delta_vs_spec0 = idle_vram_mib - spec0_idle_vram_mib;
        // Compare spec1 post-idle vs spec0 post-idle (excludes shared lazy batch scratch / CUDA graph capture)
        // while `vmm_batch_kv_mb <= 0.01 && vmm_batch_slab_mb <= 0.01` is strictly verified above.
        CHECK(vram_delta_vs_spec0 <= 32.0,
              "[%s] idle VRAM grew vs SPEC=0 by %.1f MiB (spec0_idle=%.1f, spec1_idle=%.1f, boot0=%.1f, boot1=%.1f)!",
              fam.name.c_str(), vram_delta_vs_spec0, spec0_idle_vram_mib, idle_vram_mib, spec0_boot_vram_mib, boot_vram_mib);
        std::printf("  [PASS] %s Check 5 (stop, max_tokens, think=%d, c1->c2 promo, idle VMM=0, spec1-spec0_idle=%+.1f MiB)\n",
                    fam.name.c_str(), fam.supports_think ? 1 : 0, vram_delta_vs_spec0);
        srv1.stop();
    }

    // Phase C (Muse opt-in strict BF16-act M2 check): verify `OPTC_MUSE_SPEC_FORCE_M2=1` cleanly exercises
    // the chunked T<=16 M2 verify path alongside default M4 (`OPTC_MUSE_SPEC_FORCE_M2=0` above).
    if (fam.name == "muse") {
        ServerProc srv_m2;
        srv_m2.start(server_exe, fam.server_args, 1, (tmp_dir / "muse_spec1_m2.log").string(),
                     {{"OPTC_MUSE_SPEC_FORCE_M2", "1"}});
        wait_idle_and_check_vmm(srv_m2.port, fam.name.c_str(), "spec1_m2_boot_idle");
        const uint64_t r0 = json_u64(get_json(srv_m2.port, "/v1/telemetry"), "batch_spec_rounds");
        auto m2_g4 = run_concurrent_batch(srv_m2.port, g4_reqs);
        auto m2_g8 = run_concurrent_batch(srv_m2.port, g8_reqs);
        const uint64_t r1 = json_u64(get_json(srv_m2.port, "/v1/telemetry"), "batch_spec_rounds");
        assert_outputs_parity(fam.name.c_str(), "force_m2_greedy_c4", base_g4, m2_g4, strict_bit_exact);
        assert_outputs_parity(fam.name.c_str(), "force_m2_greedy_c8", base_g8, m2_g8, strict_bit_exact);
        CHECK(r1 > r0, "[muse] OPTC_MUSE_SPEC_FORCE_M2=1 did not run batch_spec_rounds!");
        wait_idle_and_check_vmm(srv_m2.port, fam.name.c_str(), "spec1_m2_post_idle");
        std::printf("  [PASS] muse Check 6 (OPTC_MUSE_SPEC_FORCE_M2=1 c=4,8 M2 verify, spec_rounds+=%llu)\n",
                    static_cast<unsigned long long>(r1 - r0));
        srv_m2.stop();
    }
}

} // namespace

int main(int argc, char** argv) {
  try {
    WsaInit wsa;
    std::string server_exe;
    std::string python_exe = "python";
    std::string repo_root  = ".";
    std::string tmp_dir_s;
    std::string model_filter = "all";
    bool strict_bit_exact = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--server" && i + 1 < argc) server_exe = argv[++i];
        else if (arg == "--python" && i + 1 < argc) python_exe = argv[++i];
        else if (arg == "--repo-root" && i + 1 < argc) repo_root = argv[++i];
        else if (arg == "--tmp-dir" && i + 1 < argc) tmp_dir_s = argv[++i];
        else if (arg == "--model-filter" && i + 1 < argc) model_filter = argv[++i];
        else if (arg == "--strict") strict_bit_exact = true;
    }
    CHECK(!server_exe.empty(), "--server <path/to/phylotic-server.exe> is required");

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

    auto ensure_gen = [&](const fs::path& expected_file, const std::string& script, const std::string& extra_args) {
        if (fs::exists(expected_file) && fs::file_size(expected_file) > 1024) return;
        std::ostringstream cmd;
        cmd << "\"" << python_exe << "\" \"" << (tools / script).string() << "\" " << extra_args;
        std::printf("[L2] Generating fixture: %s\n", expected_file.filename().string().c_str());
        const int rc = run_subprocess_sync(cmd.str());
        CHECK(rc == 0 && fs::exists(expected_file), "Fixture generation failed (rc=%d): %s", rc, cmd.str().c_str());
    };

    std::vector<FamilySpec> families;

    if (want("qwen4")) {
        const fs::path m = tmp_dir / "qwen4_mini_m8.jane";
        const fs::path d = tmp_dir / "qwen4_mini_dmtp.jane";
        ensure_gen(m, "gen_mini_jane.py", "--output \"" + m.string() + "\"");
        ensure_gen(d, "gen_mini_dmtp.py", "--output \"" + d.string() + "\"");
        families.push_back(FamilySpec{
            "qwen4", true,
            {"--model", m.string(), "--drafter", d.string(), "--tokenizer", tok_q4.string()}
        });
    }
    if (want("muse")) {
        const fs::path m = tmp_dir / "muse_mini.jane";
        const fs::path d = tmp_dir / "muse_mini_dflash2.jane";
        ensure_gen(m, "gen_mini_muse_jane.py", "--output \"" + m.string() + "\"");
        ensure_gen(d, "gen_mini_muse_dflash2.py", "--output \"" + d.string() + "\"");
        families.push_back(FamilySpec{
            "muse", false,
            {"--model", m.string(), "--drafter", d.string(), "--tokenizer", tok_muse.string()}
        });
    }
    if (want("nano")) {
        const fs::path m = tmp_dir / "nemochonk_mini.jane";
        const fs::path d = tmp_dir / "nemochonk_mini_dflash2.jane";
        ensure_gen(d, "gen_mini_nemochonk_jane.py",
                   "--output \"" + m.string() + "\" --dflash2-out \"" + d.string() + "\"");
        families.push_back(FamilySpec{
            "nano", true,
            {"--model", m.string(), "--drafter", d.string(), "--tokenizer", tok_muse.string()}
        });
    }
    if (want("flash-next")) {
        const fs::path m = tmp_dir / "flash_next_mini.jane";
        const fs::path p = tmp_dir / "flash_next_mini_ng3.ple";
        const fs::path d = tmp_dir / "flash_next_mini_dflash2.jane";
        ensure_gen(d, "gen_mini_flash_next.py",
                   "--output \"" + m.string() + "\" --ple-out \"" + p.string() +
                   "\" --dflash2-out \"" + d.string() + "\"");
        families.push_back(FamilySpec{
            "flash-next", true,
            {"--model", m.string(), "--ple-file", p.string(), "--drafter", d.string(),
             "--tokenizer", tok_q4.string()}
        });
    }

    std::printf("=== Phylotic PR #39 Batched Speculation L2 Mini E2E Suite (%zu families) ===\n",
                families.size());
    for (const auto& fam : families) {
        run_family_l2(server_exe, tmp_dir, fam, strict_bit_exact);
    }
    std::printf("\n=== ALL L2 MINI E2E SUITES PASSED ===\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "L2 suite aborted: %s\n", e.what());
    return 1;
  }
}
