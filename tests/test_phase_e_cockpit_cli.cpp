// Pure C++20 L0 CPU Unit & Loopback Integration Test for Phase E Product Polish (`test_phase_e_cockpit_cli.cpp`)
// Verifies (ZERO CUDA required):
//   1. Host hardware probe (`__cpuid` CPU brand string + `GlobalMemoryStatusEx` / `sysinfo` RAM GiB + CUDA version fmt)
//   2. `GET /` cockpit HTML parts delivery + presence of Model Selector, Clear, Fast Benchmark, gated Share Perf & 1200x630 Canvas
//   3. `GET /v1/telemetry` host hardware metadata, model metadata, capabilities, duplicate-key deduplication & live VRAM fallback
//   4. `POST /v1/telemetry/reset` resets rolling medians, peaks, counters, last_timings & history cleanly
//   5. `GET /v1/models/catalog` vs `GET /v1/models` non-colliding routing
//   6. `POST /v1/admin/switch-model` + `GET /v1/admin/switch-status` + 503 rejection during switch + atomic active model swap

#include "optc/http_server.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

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

static std::string http_body(const std::string& resp) {
    const size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

static void test_host_hardware_probe() {
    const HostHardwareInfo hw = probe_host_hardware_cpu();
    CHECK(!hw.cpu_name.empty());
    CHECK(hw.ram_gib > 0.5);
    CHECK(format_cuda_version_int(13020) == "13.2");
    CHECK(format_cuda_version_int(12080) == "12.8");
    CHECK(format_cuda_version_int(0).empty());
    std::printf("[PASS] Host hardware CPU probe (cpu='%s', ram=%.1f GiB)\n",
                hw.cpu_name.c_str(), hw.ram_gib);
}

static void test_cockpit_and_http_routes() {
    std::mutex model_mu;
    std::string active_reply = "reply-from-qwen4";
    std::atomic<bool> hold_gen{false};
    std::atomic<bool> in_gen{false};

    OptcHttpServer srv(
        "Qwen4-35B-A3B-MDD",
        [&](const GenerateRequest&, TokenCallback cb) -> GenerateStats {
            in_gen.store(true);
            while (hold_gen.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            in_gen.store(false);
            std::string rep;
            {
                std::lock_guard<std::mutex> lk(model_mu);
                rep = active_reply;
            }
            cb(rep);
            GenerateStats st;
            st.prompt_tokens = 128;
            st.completion_tokens = 32;
            st.cache_n = 64;
            st.prefill_ms = 5.0;
            st.decode_ms = 32.0;
            st.spec_rounds = 6;
            st.spec_drafted = 30;
            st.spec_accepted = 26;
            st.spec_emitted = 32;
            st.dmtp_rounds = 4;
            st.sam_rounds = 2;
            st.finish_reason = "stop";
            return st;
        },
        "qwen4_exp",
        create_chat_template("qwen4"));

    HostHardwareInfo hw = probe_host_hardware_cpu();
    hw.gpu_name = "NVIDIA GeForce RTX 5090";
    hw.vram_gib = 31.84;
    hw.cuda_version = "13.2";
    hw.driver_version = "13.2";
    srv.set_host_hardware(hw);

    ActiveModelMeta am;
    am.model_id = "Qwen4-35B-A3B-MDD";
    am.model_family = "qwen4";
    am.arch = "qwen4_exp";
    am.quant_recipe = "NVFP4 + FP8 + DF11 PLE";
    am.hf_repo_url = "https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD";
    am.repo_url = kPhyloticRepoUrl;
    am.kv_mode = "K8V8 Lossless";
    am.drafter_mode = "5L DMTP B=16";
    am.capabilities = ActiveModelCapabilities{true, true, true, true, 524288};
    srv.set_active_model_meta(am);

    // Intentionally emit duplicate `arch`/`kv_mode` like dense_hybrid_runner to verify clean deduplication + VRAM fallback
    srv.set_health_extra_json("\"kv_mode\":\"K8V8 Lossless\",\"loop_depth\":1");
    srv.set_telemetry_extra_cb([]() -> std::string {
        return "\"arch\":\"qwen4_exp\",\"kv_mode\":\"K8V8 Lossless\",\"custom_metric\":42";
    });
    srv.set_live_vram_cb([]() -> std::pair<double, double> {
        return {21504.0, 32604.0};
    });

    std::string cur_cat_active = "qwen4";
    srv.set_catalog_cb([&]() -> std::string {
        return std::string("{\"object\":\"list\",\"models\":[") +
               "{\"id\":\"Qwen4-35B-A3B-MDD\",\"catalog_key\":\"qwen4-35b-a3b-mdd.jane\",\"family\":\"qwen4\","
               "\"active\":" + (cur_cat_active == "qwen4" ? "true" : "false") + "}," +
               "{\"id\":\"Muse-Glimmer-1.5-30B\",\"catalog_key\":\"muse/muse-glimmer-1.5-30b-nvfp4.jane\",\"family\":\"muse-glimmer\","
               "\"active\":" + (cur_cat_active == "muse-glimmer" ? "true" : "false") + "}]}";
    });

    std::mutex sw_mu;
    std::string sw_state = "idle";
    int sw_prog = 0;
    std::thread sw_thr;

    srv.set_switch_status_cb([&]() -> std::string {
        std::lock_guard<std::mutex> lk(sw_mu);
        return "{\"state\":\"" + sw_state + "\",\"progress\":" + std::to_string(sw_prog) +
               ",\"active_model_id\":\"" + (cur_cat_active == "muse-glimmer" ? "Muse-Glimmer-1.5-30B" : "Qwen4-35B-A3B-MDD") + "\"}";
    });

    srv.set_switch_model_cb([&](const std::string& body) -> std::pair<int, std::string> {
        JsonVal j;
        if (!OptcHttpServer::parse_json_root_public(body, j) || j.kind != JsonVal::JObj) {
            return {400, "{\"error\":\"bad json\"}"};
        }
        const JsonVal* ck = j.get("catalog_key");
        if (!ck || ck->kind != JsonVal::JStr || ck->str.find("muse") == std::string::npos) {
            return {404, "{\"error\":\"not found\"}"};
        }
        if (sw_thr.joinable()) sw_thr.join();
        {
            std::lock_guard<std::mutex> lk(sw_mu);
            sw_state = "draining";
            sw_prog = 10;
        }
        srv.set_switching(true, "draining", 10);
        sw_thr = std::thread([&]() {
            auto glk = srv.acquire_gen_lock();
            {
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_state = "unloading";
                sw_prog = 30;
            }
            srv.set_switching(true, "unloading", 30);
            srv.detach_runner_callbacks();
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            {
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_state = "loading";
                sw_prog = 60;
            }
            srv.set_switching(true, "loading", 60);
            {
                std::lock_guard<std::mutex> lk(model_mu);
                active_reply = "reply-from-muse";
                cur_cat_active = "muse-glimmer";
            }
            ActiveModelMeta m2;
            m2.model_id = "Muse-Glimmer-1.5-30B";
            m2.model_family = "muse-glimmer";
            m2.arch = "dense_hybrid";
            m2.quant_recipe = "NVFP4-UE4M3-G16 + Tree-DFlash2";
            m2.hf_repo_url = "https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL";
            m2.repo_url = kPhyloticRepoUrl;
            m2.kv_mode = "SWA-BF16+Global-K8V8";
            m2.drafter_mode = "Tree-DFlash2-B16+SAM-K63";
            m2.capabilities = ActiveModelCapabilities{true, true, true, false, 524288};
            srv.update_active_model(
                "Muse-Glimmer-1.5-30B",
                "dense_hybrid",
                create_chat_template("muse"),
                m2,
                "\"kv_mode\":\"SWA-BF16+Global-K8V8\"",
                []() -> std::string { return "\"arch\":\"dense_hybrid\""; });
            srv.reset_telemetry();
            glk.unlock();
            {
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_state = "ready";
                sw_prog = 100;
            }
            srv.set_switching(false, "ready", 100);
        });
        return {202, "{\"state\":\"draining\",\"progress\":10}"};
    });

    CHECK(srv.bind_and_listen("127.0.0.1", 0));
    const int port = srv.bound_port();
    std::thread srv_thr([&]() { srv.serve_forever(); });

    // 1. Dashboard HTML check
    {
        const std::string dash = http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(dash.find("200 OK") != std::string::npos);
        CHECK(dash.find("id=\"modelSelect\"") != std::string::npos);
        CHECK(dash.find("id=\"btnSwitchModel\"") != std::string::npos);
        CHECK(dash.find("id=\"btnClearMetrics\"") != std::string::npos);
        CHECK(dash.find("id=\"btnFastBench\"") != std::string::npos);
        CHECK(dash.find("id=\"btnSharePerf\"") != std::string::npos);
        CHECK(dash.find("Run Fast Benchmark first") != std::string::npos);
        CHECK(dash.find("id=\"shareCanvas\" width=\"1200\" height=\"630\"") != std::string::npos);
        CHECK(dash.find("/v1/models/catalog") != std::string::npos);
        CHECK(dash.find("/v1/admin/switch-model") != std::string::npos);
        CHECK(dash.find("/v1/admin/switch-status") != std::string::npos);
        CHECK(dash.find("/v1/telemetry/reset") != std::string::npos);
        CHECK(dash.find("const API_BASE =") != std::string::npos);
        CHECK(dash.find("fetch(apiUrl('/v1/telemetry'))") != std::string::npos);
        CHECK(dash.find("Math.max(0, totalSpec - samR - t1R)") != std::string::npos);
        CHECK(dash.find("#080d1a") != std::string::npos);
        CHECK(dash.find("https://github.com/saddestmartian/phylotic") != std::string::npos);
        std::printf("[PASS] GET / dashboard HTML contains all Phase E cockpit controls & 1200x630 canvas card\n");
    }

    // 2. Telemetry hardware & model metadata + dedup check
    {
        const std::string resp = http_request(port, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(resp.find("200 OK") != std::string::npos);
        const std::string body = http_body(resp);
        JsonVal js;
        CHECK(OptcHttpServer::parse_json_root_public(body, js) && js.kind == JsonVal::JObj);
        CHECK(js.get("gpu_name") && js.get("gpu_name")->str == "NVIDIA GeForce RTX 5090");
        CHECK(js.get("vram_gib") && std::fabs(js.get("vram_gib")->num - 31.84) < 0.05);
        CHECK(js.get("cpu_name") && !js.get("cpu_name")->str.empty());
        CHECK(js.get("ram_gib") && js.get("ram_gib")->num > 0.5);
        CHECK(js.get("cuda_version") && js.get("cuda_version")->str == "13.2");
        CHECK(js.get("driver_version") && js.get("driver_version")->str == "13.2");
        CHECK(js.get("model_id") && js.get("model_id")->str == "Qwen4-35B-A3B-MDD");
        CHECK(js.get("model_family") && js.get("model_family")->str == "qwen4");
        CHECK(js.get("quant_recipe") && js.get("quant_recipe")->str == "NVFP4 + FP8 + DF11 PLE");
        CHECK(js.get("hf_repo_url") && js.get("hf_repo_url")->str == "https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD");
        CHECK(js.get("repo_url") && js.get("repo_url")->str == "https://github.com/saddestmartian/phylotic");
        CHECK(js.get("vram_used_mib") && std::fabs(js.get("vram_used_mib")->num - 21504.0) < 0.5);
        CHECK(js.get("vram_total_mib") && std::fabs(js.get("vram_total_mib")->num - 32604.0) < 0.5);
        CHECK(js.get("capabilities") && js.get("capabilities")->kind == JsonVal::JObj);
        // Verify no duplicate `"kv_mode"` key
        const size_t first_kv = body.find("\"kv_mode\"");
        CHECK(first_kv != std::string::npos);
        CHECK(body.find("\"kv_mode\"", first_kv + 1) == std::string::npos);
        std::printf("[PASS] GET /v1/telemetry hardware/model metadata + live VRAM fallback + zero duplicate keys\n");
    }

    // 3. /v1/models/catalog vs /v1/models routing check
    {
        const std::string r_cat = http_request(port, "GET /v1/models/catalog HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const std::string r_mod = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        JsonVal jc, jm;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(r_cat), jc) && jc.get("models") && jc.get("models")->arr.size() == 2);
        CHECK(OptcHttpServer::parse_json_root_public(http_body(r_mod), jm) && jm.get("data") && jm.get("data")->arr.size() == 1);
        std::printf("[PASS] GET /v1/models/catalog and GET /v1/models routed distinctly\n");
    }

    // 4. POST /v1/telemetry/reset check
    {
        const std::string chat_body = "{\"model\":\"Qwen4-35B-A3B-MDD\",\"max_tokens\":16,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const std::string rc = http_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                            std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
        CHECK(rc.find("200 OK") != std::string::npos && rc.find("reply-from-qwen4") != std::string::npos);

        JsonVal t_before, t_after;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(http_request(port, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n")), t_before));
        CHECK(static_cast<int>(t_before.get("total_requests")->num) == 1);
        CHECK(t_before.get("peak_decode_tps")->num > 100.0);
        CHECK(t_before.get("history")->arr.size() == 1);

        const std::string rr = http_request(port, "POST /v1/telemetry/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
        CHECK(rr.find("200 OK") != std::string::npos && rr.find("\"reset\":true") != std::string::npos);

        CHECK(OptcHttpServer::parse_json_root_public(http_body(http_request(port, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n")), t_after));
        CHECK(static_cast<int>(t_after.get("total_requests")->num) == 0);
        CHECK(static_cast<int>(t_after.get("total_tokens_generated")->num) == 0);
        CHECK(t_after.get("peak_decode_tps")->num == 0.0);
        CHECK(t_after.get("median_decode_tps")->num == 0.0);
        CHECK(t_after.get("history")->arr.empty());
        CHECK(t_after.get("last_timings")->obj.empty());
        std::printf("[PASS] POST /v1/telemetry/reset clears counters, medians, peaks, history & last_timings\n");
    }

    // 5. Live model switch with in-flight request drain + 503 during switch + atomic swap
    {
        hold_gen.store(true);
        const std::string chat_body = "{\"model\":\"Qwen4-35B-A3B-MDD\",\"max_tokens\":8,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"inflight\"}]}";
        std::string inflight_resp;
        std::thread inflight_thr([&]() {
            inflight_resp = http_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                         std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
        });
        while (!in_gen.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));

        // Initiate switch while inflight request is active -> returns 202 Accepted & enters draining
        const std::string sw_body = "{\"catalog_key\":\"muse/muse-glimmer-1.5-30b-nvfp4.jane\"}";
        const std::string r_sw = http_request(port, "POST /v1/admin/switch-model HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                              std::to_string(sw_body.size()) + "\r\n\r\n" + sw_body);
        CHECK(r_sw.find("202 Accepted") != std::string::npos);

        // New inference request during switch MUST immediately get 503 Service Unavailable
        const std::string r_503 = http_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                               std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
        CHECK(r_503.find("503 Service Unavailable") != std::string::npos);

        // Release in-flight request -> drain finishes -> switch completes to Muse-Glimmer-1.5-30B
        hold_gen.store(false);
        inflight_thr.join();
        CHECK(inflight_resp.find("200 OK") != std::string::npos && inflight_resp.find("reply-from-qwen4") != std::string::npos);

        bool became_ready = false;
        for (int i = 0; i < 100; ++i) {
            const std::string st_r = http_request(port, "GET /v1/admin/switch-status HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if (st_r.find("\"state\":\"ready\"") != std::string::npos) {
                became_ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(became_ready);

        // Verify /v1/models, /v1/telemetry, and /v1/chat/completions now serve Muse-Glimmer-1.5-30B!
        const std::string r_m2 = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_m2.find("Muse-Glimmer-1.5-30B") != std::string::npos);
        JsonVal t2;
        CHECK(OptcHttpServer::parse_json_root_public(http_body(http_request(port, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n")), t2));
        CHECK(t2.get("model_id")->str == "Muse-Glimmer-1.5-30B");
        CHECK(t2.get("model_family")->str == "muse-glimmer");
        CHECK(static_cast<int>(t2.get("total_requests")->num) == 0); // reset on switch!

        const std::string r_c2 = http_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                              std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
        CHECK(r_c2.find("200 OK") != std::string::npos && r_c2.find("reply-from-muse") != std::string::npos);
        std::printf("[PASS] POST /v1/admin/switch-model (in-flight drain -> 503 guard -> atomic swap -> telemetry reset -> live gen)\n");
    }

    if (sw_thr.joinable()) sw_thr.join();
    srv.stop();
    srv_thr.join();
}

int main() {
    test_host_hardware_probe();
    test_cockpit_and_http_routes();
    std::printf("[PASS] ALL Phase E cockpit & HTTP server CPU checks passed!\n");
    return 0;
}
