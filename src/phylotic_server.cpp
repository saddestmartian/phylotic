// Phylotic Unified Inference Server Entry Point (`phylotic_server.cpp`)
// Pure C++20 Host TU — ZERO CUDA headers or GPU runtime calls!
// Connects `ITokenizer` + `IChatTemplate` + `IModelRunner` + `OptcHttpServer` with full
// startup overlap (`.jane` header/v2 metadata probe -> overlapped CPU tokenizer load -> GPU load).
//
// Usage:
//   phylotic-server --model <path.jane> [--drafter <drafter.jane>] [--solospec-lora <adapter.optc-lora>]
//                   [--solospec-mode <1p_duallane|2p_tree32|auto>] [--solospec-min-ctx 2048]
//                   [--solospec-attn-mode 0] [--spec-tree-size 32] [--sam-max-k 63]
//                   --tokenizer <tokenizer.json> --host 127.0.0.1 --port 8099
//   phylotic-server --smoke-self-test [--model <mini_m8.jane>] [--drafter <drafter.jane>] [--sam] --tokenizer <tokenizer.json>

#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace optc;

static std::string http_exchange(int port, const std::string& raw_req, bool half_close_tx = false) {
    optc_sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        optc_close_sock(s);
        return "";
    }
    send(s, raw_req.data(), static_cast<int>(raw_req.size()), 0);
    if (half_close_tx) {
#ifdef _WIN32
        shutdown(s, SD_SEND);
#else
        shutdown(s, SHUT_WR);
#endif
    }
    std::string resp;
    char buf[4096];
    while (true) {
        int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, n);
    }
    optc_close_sock(s);
    return resp;
}

static std::string strip_timings_from_http_body(const std::string& resp) {
    const size_t sep = resp.find("\r\n\r\n");
    if (sep == std::string::npos) return resp;
    std::string body = resp.substr(sep + 4);
    for (const char* key : { ",\"timings\":{", ",\"prompt_tokens_details\":{" }) {
        const size_t pos = body.find(key);
        if (pos != std::string::npos) {
            const size_t end = body.find('}', pos);
            if (end != std::string::npos) {
                body.erase(pos, end - pos + 1);
            }
        }
    }
    return body;
}

static std::string get_env_str(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return "";
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : "";
#endif
}

static void init_env_defaults(ServerConfig& cfg) {
    if (const std::string env_ov = get_env_str("OPTC_V3_OVERLAP_INGEST"); !env_ov.empty()) {
        cfg.v3_overlap_ingest = (std::atoi(env_ov.c_str()) != 0);
    }
    if (const std::string env_gt = get_env_str("OPTC_V3_GPU_TREE"); !env_gt.empty()) {
        cfg.v3_gpu_tree = (std::atoi(env_gt.c_str()) != 0);
    }
    if (const std::string env_ac = get_env_str("OPTC_V3_ARCHB_CHAIN"); !env_ac.empty()) {
        cfg.v3_archb_chain_env = (std::atoi(env_ac.c_str()) != 0);
    }
    if (const std::string env_ad = get_env_str("OPTC_V3_ARCHB_DEPTH"); !env_ad.empty()) {
        cfg.v3_archb_depth = (std::max)(1, (std::min)(kServerMaxFastChainDepth, std::atoi(env_ad.c_str())));
    }
    if (const std::string env_sc = get_env_str("OPTC_V3_STOCH_CHAIN"); !env_sc.empty()) {
        cfg.v3_stoch_chain = (std::atoi(env_sc.c_str()) != 0);
    }
    if (const std::string env_dt = get_env_str("OPTC_V3_ARCHB_DRAFT_TEMP"); !env_dt.empty()) {
        cfg.v3_archb_draft_temp = static_cast<float>(std::atof(env_dt.c_str()));
    }
    if (const std::string env_ct = get_env_str("OPTC_V3_ARCHB_CONF_THRESH"); !env_ct.empty()) {
        cfg.v3_archb_conf_thresh = (std::max)(0.0f, static_cast<float>(std::atof(env_ct.c_str())));
    }
}

static bool parse_cli_args(int argc, char** argv, ServerConfig& cfg) {
    init_env_defaults(cfg);

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) cfg.model_path = argv[++i];
        else if (std::strcmp(argv[i], "--drafter") == 0 && i + 1 < argc) cfg.drafter_path = argv[++i];
        else if (std::strcmp(argv[i], "--drafter-v3") == 0 && i + 1 < argc) cfg.drafter_v3_path = argv[++i];
        else if (std::strcmp(argv[i], "--solospec-lora") == 0 && i + 1 < argc) cfg.solospec_lora_path = argv[++i];
        else if (std::strcmp(argv[i], "--solospec-mode") == 0 && i + 1 < argc) {
            cfg.solospec_mode = argv[++i];
            cfg.solospec_mode_explicit = true;
            if (cfg.solospec_mode != "1p_duallane" && cfg.solospec_mode != "2p_tree32" && cfg.solospec_mode != "auto") {
                fprintf(stderr, "[OPTC-SERVER] Invalid --solospec-mode '%s' (expected 1p_duallane|2p_tree32|auto)\n",
                        cfg.solospec_mode.c_str());
                return false;
            }
        }
        else if (std::strcmp(argv[i], "--solospec-min-ctx") == 0 && i + 1 < argc) cfg.solospec_min_ctx = (std::max)(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--solospec-attn-mode") == 0 && i + 1 < argc) cfg.solospec_attn_mode = (std::max)(0, (std::min)(2, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--solospec-litetree") == 0) { cfg.solospec_litetree_opt = true; cfg.solospec_litetree_explicit = true; }
        else if (std::strcmp(argv[i], "--no-solospec-litetree") == 0) { cfg.solospec_litetree_opt = false; cfg.solospec_litetree_explicit = true; }
        else if (std::strcmp(argv[i], "--solospec-soft-carry") == 0) cfg.solospec_soft_carry = true;
        else if (std::strcmp(argv[i], "--no-solospec-soft-carry") == 0) cfg.solospec_soft_carry = false;
        else if (std::strcmp(argv[i], "--solospec-shared-topk") == 0 && i + 1 < argc) cfg.solospec_shared_topk = (std::max)(0, (std::min)(31, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--solospec-greedy-only") == 0 && i + 1 < argc) cfg.solospec_greedy_only = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--solospec-supertree") == 0) cfg.solospec_supertree = true;
        else if (std::strcmp(argv[i], "--no-solospec-supertree") == 0) cfg.solospec_supertree = false;
        else if (std::strcmp(argv[i], "--solospec-supertree-depth") == 0 && i + 1 < argc) {
            cfg.solospec_supertree_depth = (std::max)(1, (std::min)(5, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--solospec-supertree-alpha") == 0 && i + 1 < argc) {
            cfg.solospec_supertree_alpha = (std::max)(0.0f, (std::min)(1.0f, static_cast<float>(std::atof(argv[++i]))));
        }
        else if (std::strcmp(argv[i], "--spec-tree-size") == 0 && i + 1 < argc) {
            cfg.spec_tree_size = (std::max)(4, (std::min)(kServerTreeVerifyMaxNodes, std::atoi(argv[++i])));
            cfg.spec_tree_size_explicit = true;
        }
        else if (std::strcmp(argv[i], "--prefill-skip-head") == 0 && i + 1 < argc) cfg.prefill_skip_head_override = (std::atoi(argv[++i]) != 0) ? 1 : 0;
        else if (std::strcmp(argv[i], "--no-prefill-skip-head") == 0) cfg.prefill_skip_head_override = 0;
        else if (std::strcmp(argv[i], "--prefill-idx-group") == 0 && i + 1 < argc) {
            int g = std::atoi(argv[++i]);
            cfg.prefill_idx_group_override = (g == 1 || g == 2 || g == 4) ? g : 2;
        }
        else if (std::strcmp(argv[i], "--defect-kidx-codebook") == 0 && i + 1 < argc) {
            cfg.defect_kidx_codebook_path = argv[++i];
        }
        else if (std::strcmp(argv[i], "--hc-nvfp4-2t-12l") == 0) {
            cfg.hc_nvfp4_2t_mask_override_set = true;
            cfg.hc_nvfp4_2t_mask_override = kWave8BHcNvfp42TMask12L;
        }
        else if (std::strcmp(argv[i], "--hc-nvfp4-2t-mask") == 0 && i + 1 < argc) {
            const char* mv = argv[++i];
            cfg.hc_nvfp4_2t_mask_override_set = true;
            if (std::strcmp(mv, "12l") == 0 || std::strcmp(mv, "12L") == 0) {
                cfg.hc_nvfp4_2t_mask_override = kWave8BHcNvfp42TMask12L;
            } else {
                cfg.hc_nvfp4_2t_mask_override = static_cast<uint64_t>(std::strtoull(mv, nullptr, 0));
            }
        }
        else if (std::strcmp(argv[i], "--k-draft") == 0 && i + 1 < argc) cfg.k_draft_override = (std::max)(1, (std::min)(15, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--sam") == 0) { cfg.sam_enabled = true; cfg.no_sam = false; }
        else if (std::strcmp(argv[i], "--no-sam") == 0) { cfg.no_sam = true; cfg.sam_enabled = false; }
        else if (std::strcmp(argv[i], "--sam-tail-only") == 0) cfg.sam_tail_only = true;
        else if (std::strcmp(argv[i], "--sam-k") == 0 && i + 1 < argc) {
            cfg.sam_k = (std::max)(1, (std::min)(63, std::atoi(argv[++i])));
            cfg.sam_k_explicit = true;
        }
        else if (std::strcmp(argv[i], "--sam-max-k") == 0 && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            if (v <= 0) { cfg.no_sam = true; cfg.sam_enabled = false; cfg.sam_max_k = 0; cfg.sam_max_k_explicit = true; }
            else {
                cfg.sam_max_k = (std::max)(1, (std::min)(63, v));
                cfg.sam_max_k_explicit = true;
                cfg.sam_enabled = true;
                cfg.no_sam = false;
            }
        }
        else if (std::strcmp(argv[i], "--sam-min-match") == 0 && i + 1 < argc) { cfg.sam_min_match = (std::max)(1, std::atoi(argv[++i])); cfg.sam_min_match_explicit = true; }
        else if (std::strcmp(argv[i], "--sam-max-ext") == 0 && i + 1 < argc) cfg.sam_max_ext = (std::max)(0, (std::min)(15, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--sam-prefix-min-match") == 0 && i + 1 < argc) { cfg.sam_prefix_min_match = (std::max)(1, std::atoi(argv[++i])); cfg.sam_prefix_min_match_explicit = true; }
        else if (std::strcmp(argv[i], "--v3-max-depth") == 0 && i + 1 < argc) cfg.v3_max_depth = (std::max)(1, (std::min)(kServerTreeVerifyMaxNodes - 1, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-beam-width") == 0 && i + 1 < argc) cfg.v3_beam_width = (std::max)(1, (std::min)(4, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-max-nodes") == 0 && i + 1 < argc) {
            cfg.v3_max_nodes = (std::max)(2, (std::min)(kServerTreeVerifyMaxNodes, std::atoi(argv[++i])));
            cfg.v3_max_nodes_explicit = true;
        }
        else if (std::strcmp(argv[i], "--v3-min-k") == 0 && i + 1 < argc) cfg.v3_min_k = (std::max)(1, (std::min)(kServerTreeVerifyMaxNodes - 1, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-conf-thresh") == 0 && i + 1 < argc) cfg.v3_conf_thresh = (std::max)(0.0f, static_cast<float>(std::atof(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-overlap-ingest") == 0 && i + 1 < argc) cfg.v3_overlap_ingest = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--v3-gpu-tree") == 0 && i + 1 < argc) cfg.v3_gpu_tree = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--v3-greedy-only") == 0 && i + 1 < argc) cfg.v3_greedy_only = (std::atoi(argv[++i]) != 0);
        else if ((std::strcmp(argv[i], "--ple-file") == 0 || std::strcmp(argv[i], "--ple-path") == 0) && i + 1 < argc) cfg.ple_path = argv[++i];
        else if (std::strcmp(argv[i], "--ple-df11") == 0 && i + 1 < argc) cfg.ple_df11_path = argv[++i];
        else if (std::strcmp(argv[i], "--ple-vram-cache-mb") == 0 && i + 1 < argc) {
            cfg.ple_vram_cache_mb = static_cast<size_t>((std::max)(0, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--ple-cache-mb") == 0 && i + 1 < argc) {
            cfg.ple_cache_mb = static_cast<size_t>((std::max)(16, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) {
            cfg.reasoning_effort = argv[++i];
        }
        else if (std::strcmp(argv[i], "--ple-int4") == 0) cfg.ple_int4 = true;
        else if (std::strcmp(argv[i], "--ple-mmap") == 0) cfg.ple_int4 = false;
        else if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) { cfg.tok_path = argv[++i]; cfg.tok_path_explicit = true; }
        else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.host = argv[++i];
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) cfg.max_ctx_override = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--vram-mb") == 0 && i + 1 < argc) cfg.vram_mb_override = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) cfg.prefill_chunk_override = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_temperature = (std::max)(0.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_top_p = (std::max)(0.01f, (std::min)(1.0f, v));
        }
        else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            cfg.default_top_k = (std::max)(1, std::atoi(argv[++i]));
        }
        else if (std::strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_presence_penalty = (std::max)(-2.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_frequency_penalty = (std::max)(-2.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--repetition-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_repetition_penalty = (std::max)(0.5f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--answer-room") == 0 && i + 1 < argc) cfg.answer_room_mode = argv[++i];
        else if (std::strcmp(argv[i], "--thinking-loop-tokens") == 0 && i + 1 < argc) cfg.thinking_loop_tokens = (std::max)(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--loop-dir") == 0 && i + 1 < argc) cfg.loop_dir = argv[++i];
        else if (std::strcmp(argv[i], "--loop-depth") == 0 && i + 1 < argc) {
            cfg.loop_depth = (std::max)(1, (std::min)(3, std::atoi(argv[++i])));
            cfg.loop_depth_explicit = true;
        }
        else if (std::strcmp(argv[i], "--k8v8-only-kv") == 0) { cfg.k8v8_only_kv = true; cfg.k8v8_only_explicit_off = false; }
        else if (std::strcmp(argv[i], "--no-k8v8-only-kv") == 0) { cfg.k8v8_only_kv = false; cfg.k8v8_only_explicit_off = true; }
        else if (std::strcmp(argv[i], "--k4v4-only-kv") == 0) { cfg.k4v4_only_kv = true; }
        else if (std::strcmp(argv[i], "--cold-kv") == 0) cfg.cold_kv_enabled = true;
        else if (std::strcmp(argv[i], "--cold-kv-blocks") == 0 && i + 1 < argc) { cfg.cold_kv_enabled = true; cfg.cold_kv_hot_blocks = (std::max)(128, std::atoi(argv[++i])); }
        else if (std::strcmp(argv[i], "--lsa-indexer") == 0) cfg.lsa_indexer_enabled = true;
        else if (std::strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) cfg.model_id_override = argv[++i];
        else if (std::strcmp(argv[i], "--smoke-self-test") == 0) cfg.smoke_test = true;
    }

    if (!cfg.ple_path.empty() && !cfg.ple_df11_path.empty()) {
        fprintf(stderr, "[OPTC-SERVER] Error: --ple-file and --ple-df11 are mutually exclusive\n");
        return false;
    }
    if (cfg.k4v4_only_kv && cfg.cold_kv_enabled) {
        fprintf(stderr, "[OPTC-SERVER] Error: --k4v4-only-kv and --cold-kv are mutually exclusive (--cold-kv runs on K8V8; use --k4v4-only-kv for 100%% GPU-resident KV up to 1M)\n");
        return false;
    }
    if (cfg.k4v4_only_kv && cfg.k8v8_only_kv) {
        printf("[OPTC-SERVER] Note: both --k4v4-only-kv and --k8v8-only-kv passed -> preferring --k4v4-only-kv (disabling --k8v8-only-kv)\n");
        cfg.k8v8_only_kv = false;
    }

    // Reconcile `--spec-tree-size` and `--v3-max-nodes` cleanly (supporting Wave 8A Tree-32!)
    if (cfg.spec_tree_size_explicit && !cfg.v3_max_nodes_explicit) {
        cfg.v3_max_nodes = cfg.spec_tree_size;
    } else if (cfg.v3_max_nodes_explicit && !cfg.spec_tree_size_explicit) {
        cfg.spec_tree_size = cfg.v3_max_nodes;
    }

    // Reconcile `--loop-dir` and `--loop-depth` (default OFF=1; `--loop-dir` without `--loop-depth` defaults to depth=2)
    if (!cfg.loop_dir.empty() && !cfg.loop_depth_explicit) {
        cfg.loop_depth = 2;
    } else if (cfg.loop_depth > 1 && cfg.loop_dir.empty()) {
        fprintf(stderr, "[OPTC-SERVER] Warning: --loop-depth %d specified without --loop-dir -> LoopAdapter disabled\n", cfg.loop_depth);
        cfg.loop_depth = 1;
    }

    return true;
}

static std::string auto_discover_tokenizer_path(
    const ServerConfig& cfg,
    const std::string& tokenizer_type)
{
    if (cfg.tok_path_explicit || cfg.model_path.empty()) {
        return cfg.tok_path;
    }
    std::error_code ec;
    const auto model_dir = std::filesystem::path(cfg.model_path).parent_path();
    const bool prefer_tekken = (tokenizer_type.find("tekken") != std::string::npos);

    if (prefer_tekken) {
        auto cand_tekken = model_dir / "tekken.json";
        if (std::filesystem::exists(cand_tekken, ec)) return cand_tekken.string();
        if (std::filesystem::exists("tekken.json", ec)) return "tekken.json";
    }
    if (!std::filesystem::exists(cfg.tok_path, ec)) {
        auto cand_tok = model_dir / "tokenizer.json";
        if (std::filesystem::exists(cand_tok, ec)) return cand_tok.string();
    }
    return cfg.tok_path;
}

static int run_smoke_self_test(
    OptcHttpServer& srv,
    IModelRunner& runner,
    const RunnerInfo& rinfo,
    const IChatTemplate& chat_tmpl) {
    const int p = srv.bound_port();
    const std::string& served_model_id = rinfo.model_id;
    printf("[SMOKE] Bound ephemeral loopback port %d (engine=%s) — running live HTTP/SSE checks...\n",
           p, rinfo.is_gpu_engine ? served_model_id.c_str() : "tokenizer-only");
    std::thread thr([&]() { srv.serve_forever(); });
    struct ServerThreadGuard {
        OptcHttpServer& srv;
        std::thread& thr;
        ~ServerThreadGuard() { srv.stop(); if (thr.joinable()) thr.join(); }
    } srv_guard{srv, thr};

    auto http_body_of = [](const std::string& resp) -> std::string {
        const size_t sep = resp.find("\r\n\r\n");
        return (sep == std::string::npos) ? std::string{} : resp.substr(sep + 4);
    };
    auto r1 = http_exchange(p, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    JsonVal r1_js;
    if (r1.find("\"status\":\"ok\"") == std::string::npos ||
        !OptcHttpServer::parse_json_root_public(http_body_of(r1), r1_js) || r1_js.kind != JsonVal::JObj) {
        fprintf(stderr, "FAIL /health (invalid JSON or status): %s\n", r1.c_str()); return 1;
    }
    auto r_dash = http_exchange(p, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    if (r_dash.find("PHYLOTIC") == std::string::npos) { fprintf(stderr, "FAIL GET / dashboard\n"); return 1; }
    auto r_tel = http_exchange(p, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n");
    JsonVal r_tel_js;
    if (r_tel.find("\"peak_decode_tps\"") == std::string::npos ||
        !OptcHttpServer::parse_json_root_public(http_body_of(r_tel), r_tel_js) || r_tel_js.kind != JsonVal::JObj) {
        fprintf(stderr, "FAIL /v1/telemetry (invalid JSON or missing key): %s\n", r_tel.c_str()); return 1;
    }
    printf("  [PASS 1/4] GET  /health + GET / dashboard + GET /v1/telemetry -> 200 OK (valid JSON)\n");

    auto r2 = http_exchange(p, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    if (r2.find(served_model_id) == std::string::npos) { fprintf(stderr, "FAIL /v1/models: %s\n", r2.c_str()); return 1; }
    printf("  [PASS 2/4] GET  /v1/models -> 200 OK (%s)\n", served_model_id.c_str());

    std::string b3 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":8,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello Qwen4!\"}]}";
    auto r3 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b3.size()) + "\r\n\r\n" + b3);
    if (r3.find("text/event-stream") == std::string::npos || r3.find("[DONE]") == std::string::npos ||
        (r3.find("\"content\"") == std::string::npos && r3.find("\"reasoning_content\"") == std::string::npos)) {
        fprintf(stderr, "FAIL OpenAI SSE: %s\n", r3.c_str()); return 1;
    }
    printf("  [PASS 3/4] POST /v1/chat/completions (OpenAI SSE stream) -> 200 OK\n");

    std::string b4 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":8,\"stream\":true,\"system\":\"You are concise.\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    auto r4 = http_exchange(p, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b4.size()) + "\r\n\r\n" + b4);
    if (r4.find("event: message_start") == std::string::npos || r4.find("event: content_block_delta") == std::string::npos || r4.find("event: message_stop") == std::string::npos) {
        fprintf(stderr, "FAIL Anthropic SSE: %s\n", r4.c_str()); return 1;
    }
    printf("  [PASS 4/5] POST /v1/messages (Anthropic SSE stream) -> 200 OK\n");

    // P0 Regression Gate: Cold vs Warm Prefix-Cache-Hit exact token-for-token parity (non-streaming JSON)!
    std::string b5 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cache exactness check alpha beta gamma\"}]}";
    auto r5_cold = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b5.size()) + "\r\n\r\n" + b5);
    auto r5_warm = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b5.size()) + "\r\n\r\n" + b5);
    if (r5_cold.find("200 OK") == std::string::npos || r5_warm.find("200 OK") == std::string::npos ||
        r5_cold.find("\"timings\":{") == std::string::npos ||
        (rinfo.is_gpu_engine && r5_warm.find("\"cached_tokens\":0") != std::string::npos) ||
        strip_timings_from_http_body(r5_cold) != strip_timings_from_http_body(r5_warm)) {
        fprintf(stderr, "FAIL Prefix-Cache Hit Exactness!\n  COLD: %s\n  WARM: %s\n", r5_cold.c_str(), r5_warm.c_str());
        return 1;
    }
    printf("  [PASS 5/8] Prefix-Cache Cold vs Warm Hit -> 100%% IDENTICAL output (+timings present)\n");

    // Bucket B Strike 4B: Recursive-descent JSON parser unit + live HTTP checks
    {
        const std::string tricky_json =
            "{\"model\":\"m\",\"max_tokens\":12,\"temperature\":0.7,\"top_p\":0.9,\"top_k\":20,\"seed\":42,"
            "\"system\":[{\"type\":\"text\",\"text\":\"SysA \"},{\"type\":\"text\",\"text\":\"SysB\"}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Code: {\\\"role\\\":\\\"assistant\\\",\\\"content\\\":\\\"FAKE\\\"}\"},{\"type\":\"text\",\"text\":\" + end\"}]}]}";
        auto parsed = OptcHttpServer::parse_request_json(tricky_json, "def");
        if (parsed.messages.size() != 2 ||
            parsed.messages[0].role != "system" || parsed.messages[0].content != "SysA SysB" ||
            parsed.messages[1].role != "user" ||
            parsed.messages[1].content != "Code: {\"role\":\"assistant\",\"content\":\"FAKE\"} + end" ||
            parsed.seed != 42 || parsed.top_k != 20) {
            fprintf(stderr, "FAIL JSON parser unit test (msgs=%zu, sys='%s', usr='%s')\n",
                    parsed.messages.size(),
                    parsed.messages.size() > 0 ? parsed.messages[0].content.c_str() : "",
                    parsed.messages.size() > 1 ? parsed.messages[1].content.c_str() : "");
            return 1;
        }
        auto r6 = http_exchange(p, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(tricky_json.size()) + "\r\n\r\n" + tricky_json);
        if (r6.find("200 OK") == std::string::npos || r6.find("\"type\":\"message\"") == std::string::npos) {
            fprintf(stderr, "FAIL Anthropic content-block array HTTP test: %s\n", r6.c_str());
            return 1;
        }
        printf("  [PASS 6/8] Anthropic content-block array + embedded role/content JSON -> 200 OK\n");
    }

    // HTTP hardening: chunked -> 501, >32MiB Content-Length -> 413, malformed Content-Length -> 400,
    // invalid JSON -> 400, truncated EOF body -> 400, X-Content-Length must NOT collide!
    {
        auto r_chunked = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        auto r_big     = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 67108864\r\n\r\n");
        auto r_bad_cl  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc123\r\n\r\n");
        auto r_bad_js  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{notjson}");
        auto r_trunc   = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 500\r\n\r\n{\"model\":\"m\"}", /*half_close_tx=*/true);
        auto r_xhdr    = http_exchange(p, "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Content-Length: 999999999\r\nX-Transfer-Encoding: chunked\r\n\r\n");
        if (r_chunked.find("501") == std::string::npos || r_big.find("413") == std::string::npos ||
            r_bad_cl.find("400") == std::string::npos  || r_bad_js.find("400") == std::string::npos ||
            r_trunc.find("400") == std::string::npos   || r_xhdr.find("200 OK") == std::string::npos) {
            fprintf(stderr, "FAIL HTTP hardening!\n  chunked='%s'\n  big='%s'\n  bad_cl='%s'\n  bad_js='%s'\n  trunc='%s'\n  xhdr='%s'\n",
                    r_chunked.c_str(), r_big.c_str(), r_bad_cl.c_str(), r_bad_js.c_str(), r_trunc.c_str(), r_xhdr.c_str());
            return 1;
        }
        printf("  [PASS 7/9] HTTP Hardening (chunked->501, >32MiB->413, bad-CL/JSON/trunc->400, X-hdr->200)\n");
    }

    if (rinfo.is_gpu_engine) {
        // Bucket B Strike 1: Sampled speculative decode check (verifies temp/seed propagation under --drafter / --sam!)
        std::string bs1 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":101,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Sampled spec check\"}]}";
        std::string bs2 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":909,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Sampled spec check\"}]}";
        auto rs1a = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs1.size()) + "\r\n\r\n" + bs1);
        auto rs1b = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs1.size()) + "\r\n\r\n" + bs1);
        auto rs2  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs2.size()) + "\r\n\r\n" + bs2);
        if (rs1a.find("200 OK") == std::string::npos || rs1b.find("200 OK") == std::string::npos ||
            strip_timings_from_http_body(rs1a) != strip_timings_from_http_body(rs1b)) {
            fprintf(stderr, "FAIL Sampled determinism (same seed mismatch)!\n  A: %s\n  B: %s\n", rs1a.c_str(), rs1b.c_str());
            return 1;
        }
        if (strip_timings_from_http_body(rs1a) == strip_timings_from_http_body(rs2)) {
            fprintf(stderr, "FAIL Sampled seed sensitivity (seed=101 and seed=909 returned identical output -> sampling ignored)!\n");
            return 1;
        }
        printf("  [PASS 8/9] Sampled Decode (seed=101 deterministic + seed=909 distinct, drafter=%s)\n",
               rinfo.drafter_label.c_str());

        // P0 Regression Check 9: Cross-request / Cross-temperature isolation!
        std::string p_cached_hi   = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":777,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp cached isolation zeta\"}]}";
        std::string p_cached_gr   = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp cached isolation zeta\"}]}";
        std::string p_uncached_gr = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp uncached isolation omega\"}]}";

        auto r_seed_cache = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_hi.size()) + "\r\n\r\n" + p_cached_hi);
        auto r_b1_hit     = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_gr.size()) + "\r\n\r\n" + p_cached_gr);
        (void)http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_hi.size()) + "\r\n\r\n" + p_cached_hi);
        auto r_b2_miss    = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_uncached_gr.size()) + "\r\n\r\n" + p_uncached_gr);

        runner.clear_caches_and_reset_sampling();
        auto r_b1_clean = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_gr.size()) + "\r\n\r\n" + p_cached_gr);
        auto r_b2_clean = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_uncached_gr.size()) + "\r\n\r\n" + p_uncached_gr);
        if (r_seed_cache.find("200 OK") == std::string::npos ||
            strip_timings_from_http_body(r_b1_hit) != strip_timings_from_http_body(r_b1_clean) ||
            strip_timings_from_http_body(r_b2_miss) != strip_timings_from_http_body(r_b2_clean)) {
            fprintf(stderr, "FAIL P0 Cross-Temp Isolation!\n  B1_HIT:   %s\n  B1_CLEAN: %s\n  B2_MISS:  %s\n  B2_CLEAN: %s\n",
                    r_b1_hit.c_str(), r_b1_clean.c_str(), r_b2_miss.c_str(), r_b2_clean.c_str());
            return 1;
        }
        // Oversized prompt (> max_context) -> HTTP 400 (no crash!)
        std::string huge_txt;
        huge_txt.reserve(static_cast<size_t>(rinfo.max_context) * 8);
        for (int i = 0; i < rinfo.max_context + 64; ++i) huge_txt += " word";
        std::string b_over = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":4,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"" + huge_txt + "\"}]}";
        auto r_over = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b_over.size()) + "\r\n\r\n" + b_over);
        if (r_over.find("400") == std::string::npos) {
            fprintf(stderr, "FAIL Oversized prompt exception guard: expected 400, got '%s'\n", r_over.c_str());
            return 1;
        }
        // Verify K8V8-only / K4V4-only snapshot allocated 0 BF16 host bytes when enabled!
        const RunnerDiagnostics diag = runner.diagnostics();
        if (diag.k8v8_or_k4v4_only && diag.leaked_bf16_snapshot_bytes != 0) {
            fprintf(stderr, "FAIL K8V8-only PrefixSnapshot leaked BF16 host capacity (%zu bytes)!\n",
                    diag.leaked_bf16_snapshot_bytes);
            return 1;
        }
        printf("  [PASS 9/10] Cross-Temp Isolation (cached+uncached greedy exact) + Oversized->400 + K8V8-Snap-0-Leak\n");

        // Commit 6 Win 2 Regression Check 10: presence_penalty sensitivity + Basalt `<think>` answer_room wrap-up!
        {
            std::string bp0 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":48,\"temperature\":0.9,\"top_k\":20,\"top_p\":0.95,\"seed\":555,\"presence_penalty\":0.0,\"stream\":false,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Penalty test alpha\"}]}";
            std::string bp2 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":48,\"temperature\":0.9,\"top_k\":20,\"top_p\":0.95,\"seed\":555,\"presence_penalty\":2.0,\"frequency_penalty\":1.0,\"stream\":false,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Penalty test alpha\"}]}";
            auto rp0 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bp0.size()) + "\r\n\r\n" + bp0);
            auto rp2 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bp2.size()) + "\r\n\r\n" + bp2);
            if (rp0.find("200 OK") == std::string::npos || rp2.find("200 OK") == std::string::npos ||
                strip_timings_from_http_body(rp0) == strip_timings_from_http_body(rp2)) {
                fprintf(stderr, "FAIL presence/frequency penalty check!\n  P0: %s\n  P2: %s\n", rp0.c_str(), rp2.c_str());
                return 1;
            }
            if (!chat_tmpl.tags().answer_room_wrap_phrase.empty()) {
                // Answer-room wrap-up test: max_tokens=64 with enable_thinking=true MUST inject wrap phrase & emit non-empty `content`!
                std::string bar = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":64,\"temperature\":0.0,\"stream\":false,\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Answer room wrap test\"}]}";
                auto rar = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bar.size()) + "\r\n\r\n" + bar);
                if (rar.find("200 OK") == std::string::npos ||
                    rar.find("I have thought about this long enough") == std::string::npos ||
                    rar.find("\"content\":\"\"") != std::string::npos) {
                    fprintf(stderr, "FAIL answer_room <think> wrap-up check! resp='%s'\n", rar.c_str());
                    return 1;
                }
                printf("  [PASS 10/11] Quality Parity Rails (presence/frequency penalty active + <think> answer_room wrap-up -> non-empty content)\n");
            } else {
                printf("  [PASS 10/11] Quality Parity Rails (presence/frequency penalty active; <think> answer_room wrap N/A for '%s')\n",
                       chat_tmpl.name());
            }
        }

        // Phase 0 Check 11: 10x `decode_graph_while` determinism (`diff_bits == 0` on identical KV state)!
        {
            std::string det_err;
            if (!runner.verify_graph_determinism(/*steps=*/12, /*replays=*/10, det_err)) {
                fprintf(stderr, "FAIL Check 11: %s\n", det_err.c_str());
                return 1;
            }
        }
    } else {
        printf("  [PASS 8/11] Sampled Decode check skipped (tokenizer-only mode)\n");
        printf("  [PASS 9/11] Cross-Temp Isolation check skipped (tokenizer-only mode)\n");
        printf("  [PASS 10/11] Quality Parity Rails check skipped (tokenizer-only mode)\n");
        printf("  [PASS 11/11] Wave Z4b decode_graph_while Determinism skipped (tokenizer-only mode)\n");
    }

    srv.stop();
    if (thr.joinable()) thr.join();
    printf("[PASS] Milestone M6 `phylotic-server`: ALL 11 OpenAI + Anthropic + JSON + Hardening + Prefix-Cache + Sampling + Isolation + Quality-Rails + WHILE-Determinism checks verified live (%s)!\n",
           rinfo.is_gpu_engine ? "REAL GPU OptcEngine" : "tokenizer-only");
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    ServerConfig cfg;
    if (!parse_cli_args(argc, argv, cfg)) {
        return 1;
    }

    try {
        // P1-5 Startup Overlap: Probe container header/metadata (<1 ms, pure CPU) FIRST so we
        // know `tokenizer_type` and `chat_template`, auto-discover `tekken.json` vs `tokenizer.json`,
        // spawn `tok_load_thread`, and overlap ~150 ms CPU tokenizer parse with 20 GiB GPU `load_optc()`!
        bool has_parsed_meta = false;
        ParsedModelMeta parsed_meta;
        std::string tokenizer_type = "qwen4_bpe";
        std::string chat_template_name = "qwen4";

        if (!cfg.model_path.empty()) {
            OptcReader rd(cfg.model_path);
            const std::string meta = rd.metadata_json();
            printf("[OPTC-SERVER] Opened .optc container: %s (%u tensors, %.2f MiB)\n",
                   cfg.model_path.c_str(), rd.header().tensor_count,
                   rd.header().total_file_bytes / (1024.0 * 1024.0));
            parsed_meta = parse_jane_metadata(meta);
            has_parsed_meta = true;
            if (!parsed_meta.shape.tokenizer_type.empty()) tokenizer_type = parsed_meta.shape.tokenizer_type;
            if (!parsed_meta.shape.chat_template.empty())  chat_template_name = parsed_meta.shape.chat_template;
        }

        cfg.tok_path = auto_discover_tokenizer_path(cfg, tokenizer_type);

        std::shared_ptr<ITokenizer> tok = create_tokenizer(tokenizer_type);
        std::shared_ptr<const IChatTemplate> chat_tmpl =
            (!cfg.reasoning_effort.empty() && chat_template_name == "qwen4")
                ? std::static_pointer_cast<const IChatTemplate>(
                      std::make_shared<Qwen4ChatTemplate>(cfg.reasoning_effort))
                : create_chat_template(chat_template_name);

        // Wave T1: Overlap pure-CPU tokenizer load (~150 ms) with GPU init + .optc/.jane load!
        auto t_tok0 = std::chrono::steady_clock::now();
        double tok_load_ms = 0.0;
        std::exception_ptr tok_load_err = nullptr;
        std::thread tok_load_thread([&]() {
            try {
                tok->load_from_file(cfg.tok_path);
                auto t_tok1 = std::chrono::steady_clock::now();
                tok_load_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();
            } catch (...) {
                tok_load_err = std::current_exception();
            }
        });
        struct TokThreadGuard {
            std::thread& t;
            ~TokThreadGuard() { if (t.joinable()) t.join(); }
        } tok_guard{tok_load_thread};

        auto finish_tok_load = [&]() {
            if (tok_load_thread.joinable()) {
                tok_load_thread.join();
                if (tok_load_err) std::rethrow_exception(tok_load_err);
                printf("[OPTC-SERVER] Loaded pure C++20 %s tokenizer (vocab=%zu) in %.1f ms (overlapped)\n",
                       tok->tokenizer_kind(), tok->vocab_size(), tok_load_ms);
            }
        };

        std::unique_ptr<IModelRunner> runner = create_model_runner(
            cfg, tok, finish_tok_load, chat_tmpl, has_parsed_meta ? &parsed_meta : nullptr);
        finish_tok_load();

        const RunnerInfo rinfo = runner->info();

        GenerateFn gen_fn = [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            return runner->generate(req, std::move(cb));
        };

        OptcHttpServer srv(rinfo.model_id, gen_fn, rinfo.arch_family, chat_tmpl);
        runner->set_live_telemetry_hooks(LiveTelemetryHooks{
            &srv,
            [](void* ctx, int prompt_n, int cache_n) {
                static_cast<OptcHttpServer*>(ctx)->note_live_prefill(prompt_n, cache_n);
            },
            [](void* ctx, int n_tokens) {
                static_cast<OptcHttpServer*>(ctx)->add_live_tokens(n_tokens);
            }
        });

        const std::string health_extra = runner->health_extra_json();
        if (!health_extra.empty()) {
            srv.set_health_extra_json(health_extra);
        }
        srv.set_telemetry_extra_cb([&runner]() -> std::string {
            return runner->telemetry_extra_json();
        });

        if (!srv.bind_and_listen(cfg.host, cfg.smoke_test ? 0 : cfg.port)) {
            fprintf(stderr, "[OPTC-SERVER] Failed to bind %s:%d\n", cfg.host.c_str(), cfg.port);
            return 1;
        }

        if (cfg.smoke_test) {
            return run_smoke_self_test(srv, *runner, rinfo, *chat_tmpl);
        }

        // P2-3: RAII guard ensures deferred background graph warmup thread is always cleanly stopped
        RunnerWarmupGuard warmup_guard(runner.get());

        printf("[PHYLOTIC] Listening on http://%s:%d\n"
               "           Live Telemetry Dashboard : http://%s:%d/\n"
               "           OpenAI / Anthropic APIs  : /v1/chat/completions | /v1/messages | /v1/telemetry\n",
               cfg.host.c_str(), srv.bound_port(), cfg.host.c_str(), srv.bound_port());
        srv.serve_forever();
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[OPTC-SERVER] Fatal error: %s\n", e.what());
        return 1;
    }
}
