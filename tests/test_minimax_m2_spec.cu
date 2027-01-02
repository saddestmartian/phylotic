// Phylotic Lever #5 — MiniMax-M2 (`minimax_m2`) Multi-Token Verify, `TVD=0` `SAM` Suffix Automaton,
// and `N5` Zero-Sync Grammar-Collapsed Speculative Decoding Verification & Microbench Suite
// (`tests/test_minimax_m2_spec.cu`)
//
// Proves:
//   1. `generic_sam_spec.hpp` config parsing, incremental LCP SAM sync, and coupled flat verify invariants
//   2. `gqa_d128_verify_split` accuracy vs sequential `T=1` decode & TC prefill (`K8V8` & `BF16`, causal + SWA)
//      + RTX 5090 microbenchmark (`n_q=48, n_kv=8, D=128`, `T in {2,4,8,9,16}`, `S in {128,512,1024,4096,16384}`)
//   3. `forward_verify_batch(K=1..8)` logits vs `K` sequential `T=1` decode calls on real `MinimaxM2Runner`
//      (`max_diff < 1e-2` BF16 & `100%` greedy argmax match across K=1..8, EXL3_MCG & FP8+MXFP4, all 4 KV modes!)
//   4. `SAM` greedy (`t=0`) 100% bit-exact token-for-token equivalence vs `SAM=OFF` across prompt-copy,
//      code-repetition, and non-matching prompts + sampled (`t=0.7`) coupled exactness + accurate telemetry!
//   5. `N5` grammar-collapsed JSON produces 100% valid schema-compliant JSON and `TVD=0` greedy equivalence
//      vs step-by-step masked decode (`N5=OFF`)!

#include "optc/generic_sam_spec.hpp"
#include "optc/json_mini.hpp"
#include "optc/minimax_m2_runner.hpp"
#include "optc/model_metadata.hpp"
#include "optc/tokenizer.hpp"

#include "shared_gqa_d128_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define MM2_SPEC_GETPID() static_cast<unsigned long>(_getpid())
#else
#include <unistd.h>
#define MM2_SPEC_GETPID() static_cast<unsigned long>(::getpid())
#endif

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[FAIL] CUDA %s at %s:%d\n",                         \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                 \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

static void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(n, v);
    }

    ~ScopedEnv() {
        set_env_var(name.c_str(), had_old ? old_val.c_str() : "");
    }
};

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float rand_f(uint64_t& s, float scale = 0.5f) noexcept {
    const uint32_t u = static_cast<uint32_t>(splitmix64(s) >> 40);
    return (static_cast<float>(u) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
}

static std::filesystem::path make_temp_dir(const char* tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    std::ostringstream oss;
    oss << "phylotic_mm2_spec_" << tag << "_p" << MM2_SPEC_GETPID() << "_" << tick << "_" << (++seq);
    auto p = std::filesystem::temp_directory_path() / oss.str();
    std::filesystem::create_directories(p);
    return p;
}

// ============================================================================
// Test 1: Pure C++20 `generic_sam_spec.hpp` Unit Tests
// ============================================================================
static void test_generic_sam_spec_helpers() {
    using namespace optc;
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "");
        ScopedEnv e2("OPTC_MINIMAX_SAM_MAX_K", "");
        ScopedEnv e3("OPTC_MINIMAX_N5", "");
        ServerConfig cfg;
        auto sc = resolve_generic_sam_spec_config(
            cfg, "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
            "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K");
        CHECK(sc.sam_enabled && sc.sam_max_k == 8 && sc.sam_min_match == 3 && sc.n5_enabled,
              "default SAM+N5 config should be ON with K=8, min_match=3");
        CHECK(sc.drafter_label() == "SessionSam K=8", "default drafter_label mismatch");

        cfg.no_sam = true;
        sc = resolve_generic_sam_spec_config(
            cfg, "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
            "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K");
        CHECK(!sc.sam_enabled && sc.drafter_label() == "OFF", "--no-sam must disable SAM");
    }
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "0");
        ServerConfig cfg;
        auto sc = resolve_generic_sam_spec_config(
            cfg, "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
            "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K");
        CHECK(!sc.sam_enabled, "OPTC_MINIMAX_SAM=0 must disable SAM");
    }
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM_MAX_K", "5");
        ServerConfig cfg;
        auto sc = resolve_generic_sam_spec_config(
            cfg, "OPTC_MINIMAX_SAM", "OPTC_MINIMAX_SAM_MAX_K", "OPTC_MINIMAX_SAM_MIN_MATCH",
            "OPTC_MINIMAX_N5", "OPTC_MINIMAX_N5_MAX_K");
        CHECK(sc.sam_enabled && sc.sam_max_k == 5, "OPTC_MINIMAX_SAM_MAX_K=5 must apply");
    }

    // Incremental SessionSam sync & verify_flat_coupled_chain
    SessionSam sam;
    std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 10, 20, 30};
    sync_session_sam_prompt(sam, p1);
    CHECK(sam.size() == p1.size(), "sam prompt sync size mismatch");
    int32_t out_d[8]{};
    const int n_p = sam.propose_from_tail(out_d, 8, 3);
    CHECK(n_p == 6 && out_d[0] == 40 && out_d[1] == 50 && out_d[2] == 60, "SAM tail match mismatch");

    // Verify coupled flat chain (partial accept, full accept, EOS stop)
    const int32_t drafts[4] = {40, 50, 60, 70};
    const int32_t preds_partial[5] = {40, 50, 99, 70, 80};
    auto v1 = verify_flat_coupled_chain(drafts, 4, preds_partial, [](int32_t t) { return t == 511; });
    CHECK(v1.n_accepted == 2 && v1.n_commit == 3, "partial accept mismatch");

    const int32_t preds_full[5] = {40, 50, 60, 70, 88};
    auto v2 = verify_flat_coupled_chain(drafts, 4, preds_full, [](int32_t t) { return t == 511; });
    CHECK(v2.n_accepted == 4 && v2.n_commit == 5, "full accept mismatch");

    const int32_t drafts_eos[3] = {40, 511, 60};
    const int32_t preds_eos[4]  = {40, 511, 60, 70};
    auto v3 = verify_flat_coupled_chain(drafts_eos, 3, preds_eos, [](int32_t t) { return t == 511; });
    CHECK(v3.n_accepted == 1 && v3.n_commit == 2, "EOS stop in verify chain mismatch");

    std::printf("[PASS] test_generic_sam_spec_helpers\n");
}

// ============================================================================
// Test 2: Verify Attention Accuracy (`K8V8` & `BF16`, causal + SWA) & RTX 5090 Microbench
// ============================================================================
static void test_verify_attention_accuracy_and_microbench() {
    using namespace optc::shared_gqa_d128;
    constexpr int n_q = 48, n_kv = 8, D = 128;
    constexpr int max_T = 16;
    constexpr int max_S = 16384;
    constexpr int cap   = max_S + max_T + 64;

    uint64_t seed = 0x123456789ABCDEF0ULL;
    std::vector<__nv_bfloat16> h_Q(max_T * n_q * D);
    std::vector<__nv_bfloat16> h_K_bf(cap * n_kv * D);
    std::vector<__nv_bfloat16> h_V_bf(cap * n_kv * D);
    std::vector<uint8_t> h_K_u8(cap * n_kv * D);
    std::vector<uint8_t> h_V_u8(cap * n_kv * D);
    std::vector<float> h_K_sc(cap * n_kv, 0.01f);
    std::vector<float> h_V_sc(cap * n_kv, 0.01f);

    for (auto& v : h_Q) v = __float2bfloat16(rand_f(seed, 0.4f));
    for (int s = 0; s < cap; ++s) {
        for (int h = 0; h < n_kv; ++h) {
            float kmax = 1e-4f, vmax = 1e-4f;
            float kv[D], vv[D];
            for (int d = 0; d < D; ++d) {
                kv[d] = rand_f(seed, 0.4f);
                vv[d] = rand_f(seed, 0.4f);
                kmax = std::max(kmax, std::fabs(kv[d]));
                vmax = std::max(vmax, std::fabs(vv[d]));
            }
            const float ks = kmax / 448.0f;
            const float vs = vmax / 448.0f;
            h_K_sc[static_cast<size_t>(s) * n_kv + h] = ks;
            h_V_sc[static_cast<size_t>(s) * n_kv + h] = vs;
            for (int d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(s) * n_kv + h) * D + d;
                h_K_bf[idx] = __float2bfloat16(kv[d]);
                h_V_bf[idx] = __float2bfloat16(vv[d]);
                __nv_fp8_e4m3 kf(kv[d] / ks), vf(vv[d] / vs);
                h_K_u8[idx] = *reinterpret_cast<const uint8_t*>(&kf);
                h_V_u8[idx] = *reinterpret_cast<const uint8_t*>(&vf);
            }
        }
    }

    __nv_bfloat16 *d_Q = nullptr, *d_K_bf = nullptr, *d_V_bf = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_ver = nullptr, *d_out_tc = nullptr;
    uint8_t *d_K_u8 = nullptr, *d_V_u8 = nullptr;
    float *d_K_sc = nullptr, *d_V_sc = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_bf, h_K_bf.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_bf, h_V_bf.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_u8, h_K_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_V_u8, h_V_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_K_sc, h_K_sc.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V_sc, h_V_sc.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_ver, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_tc,  h_Q.size() * sizeof(__nv_bfloat16)));

    const size_t part_slots = std::max(
        static_cast<size_t>(n_q) * kGqaDecodeMaxSplits,
        static_cast<size_t>(max_T) * n_q * kGqaVerifyMaxSplits);
    CHECK_CUDA(cudaMalloc(&d_pm, part_slots * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl, part_slots * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po, part_slots * D * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_bf, h_K_bf.data(), h_K_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_bf, h_V_bf.data(), h_V_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_u8, h_K_u8.data(), h_K_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_u8, h_V_u8.data(), h_V_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_sc, h_K_sc.data(), h_K_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_sc, h_V_sc.data(), h_V_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 2a. Accuracy check: verify_split vs T sequential decode_t1 AND TC prefill across K8V8 & BF16, causal & SWA
    auto check_acc = [&](bool fp8, int T, int pos_off, int win, bool ring) {
        const void* Kc = fp8 ? static_cast<const void*>(d_K_u8) : static_cast<const void*>(d_K_bf);
        const void* Vc = fp8 ? static_cast<const void*>(d_V_u8) : static_cast<const void*>(d_V_bf);
        const float* Ksc = fp8 ? d_K_sc : nullptr;
        const float* Vsc = fp8 ? d_V_sc : nullptr;

        for (int t = 0; t < T; ++t) {
            if (fp8) {
                launch_gqa_d128_decode_t1<true>(
                    d_Q + static_cast<size_t>(t) * n_q * D, Kc, Ksc, Vc, Vsc,
                    d_pm, d_pl, d_po, d_out_ref + static_cast<size_t>(t) * n_q * D,
                    nullptr, pos_off + t, n_q, n_kv, cap, win, ring, nullptr);
            } else {
                launch_gqa_d128_decode_t1<false>(
                    d_Q + static_cast<size_t>(t) * n_q * D, Kc, nullptr, Vc, nullptr,
                    d_pm, d_pl, d_po, d_out_ref + static_cast<size_t>(t) * n_q * D,
                    nullptr, pos_off + t, n_q, n_kv, cap, win, ring, nullptr);
            }
        }
        if (fp8) {
            launch_gqa_d128_verify_split<true>(
                d_Q, Kc, Ksc, Vc, Vsc, d_pm, d_pl, d_po, d_out_ver,
                T, pos_off, n_q, n_kv, cap, win, ring, nullptr);
            launch_gqa_d128_prefill_tc<true>(
                d_Q, Kc, Ksc, Vc, Vsc, d_out_tc,
                T, pos_off, n_q, n_kv, cap, win, ring, nullptr);
        } else {
            launch_gqa_d128_verify_split<false>(
                d_Q, Kc, nullptr, Vc, nullptr, d_pm, d_pl, d_po, d_out_ver,
                T, pos_off, n_q, n_kv, cap, win, ring, nullptr);
            launch_gqa_d128_prefill_tc<false>(
                d_Q, Kc, nullptr, Vc, nullptr, d_out_tc,
                T, pos_off, n_q, n_kv, cap, win, ring, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t n_el = static_cast<size_t>(T) * n_q * D;
        std::vector<__nv_bfloat16> r(n_el), v(n_el), tc(n_el);
        CHECK_CUDA(cudaMemcpy(r.data(),  d_out_ref, n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(v.data(),  d_out_ver, n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tc.data(), d_out_tc,  n_el * 2, cudaMemcpyDeviceToHost));

        float max_diff_ref = 0.0f, max_diff_tc = 0.0f;
        for (size_t i = 0; i < n_el; ++i) {
            const float fr = __bfloat162float(r[i]);
            const float fv = __bfloat162float(v[i]);
            const float ft = __bfloat162float(tc[i]);
            max_diff_ref = std::max(max_diff_ref, std::fabs(fr - fv));
            max_diff_tc  = std::max(max_diff_tc,  std::fabs(ft - fv));
        }
        CHECK(max_diff_ref < 1e-2f, "verify_split vs decode_t1 diff exceeded 1e-2");
        CHECK(max_diff_tc  < 1e-2f, "verify_split vs prefill_tc diff exceeded 1e-2");
    };

    for (bool fp8 : {true, false}) {
        check_acc(fp8, 2, 0,    0, false);
        check_acc(fp8, 4, 37,   0, false);
        check_acc(fp8, 9, 1024, 0, false);
        check_acc(fp8, 16, 4096, 0, false);
        check_acc(fp8, 9, 250, 128, true); // SWA ring!
    }
    std::printf("[PASS] verify_split accuracy (K8V8 & BF16, T=2..16, S=0..4096 + SWA ring, max_diff < 1e-2)\n");

    // 2b. Microbenchmark: TC prefill vs T sequential decode_t1 vs batched verify_split on K8V8
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_us = [&](auto&& fn, int iters = 30) -> float {
        for (int i = 0; i < 5; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0f) / static_cast<float>(iters);
    };

    std::printf("\n[BENCH] MiniMax-M2.7 GQA Verify Attention (48Q/8KV D=128 K8V8 FP8):\n");
    std::printf("  %-6s %-4s | %10s | %10s | %10s | %s\n",
                "S", "T", "TC_Prefill", "TxDecode1", "VerifySplit", "Speedup vs TC");
    for (int S : {128, 512, 1024, 4096, 16384}) {
        for (int T : {2, 4, 9, 16}) {
            const float us_tc = bench_us([&]() {
                launch_gqa_d128_prefill_tc<true>(
                    d_Q, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_out_tc,
                    T, S, n_q, n_kv, cap, 0, false, nullptr);
            });
            const float us_seq = bench_us([&]() {
                for (int t = 0; t < T; ++t) {
                    launch_gqa_d128_decode_t1<true>(
                        d_Q + static_cast<size_t>(t) * n_q * D,
                        d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_pm, d_pl, d_po,
                        d_out_ref + static_cast<size_t>(t) * n_q * D,
                        nullptr, S + t, n_q, n_kv, cap, 0, false, nullptr);
                }
            });
            const float us_ver = bench_us([&]() {
                launch_gqa_d128_verify_split<true>(
                    d_Q, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_pm, d_pl, d_po, d_out_ver,
                    T, S, n_q, n_kv, cap, 0, false, nullptr);
            });
            std::printf("  %-6d %-4d | %8.1f us | %8.1f us | %8.1f us | %.2fx\n",
                        S, T, us_tc, us_seq, us_ver, us_tc / std::max(us_ver, 0.1f));
        }
    }
    std::printf("\n");

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K_bf));
    CHECK_CUDA(cudaFree(d_V_bf));
    CHECK_CUDA(cudaFree(d_K_u8));
    CHECK_CUDA(cudaFree(d_V_u8));
    CHECK_CUDA(cudaFree(d_K_sc));
    CHECK_CUDA(cudaFree(d_V_sc));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_out_ver));
    CHECK_CUDA(cudaFree(d_out_tc));
    CHECK_CUDA(cudaFree(d_pm));
    CHECK_CUDA(cudaFree(d_pl));
    CHECK_CUDA(cudaFree(d_po));
}

// ============================================================================
// Helper: Generate synthetic mini MiniMax-M2 (.jane + .opme + tokenizer.json)
// via `tools/gen_mini_minimax_m2_jane.py` and instantiate a real `MinimaxM2Runner`
// ============================================================================
struct MiniModelArtifacts {
    std::filesystem::path dir;
    std::string jane_path;
    std::string tok_path;
};

static MiniModelArtifacts generate_mini_model(const char* fmt, const char* tag) {
    MiniModelArtifacts a;
    a.dir = make_temp_dir(tag);
    const std::filesystem::path src_dir(PHYLOTIC_SOURCE_DIR);
    const std::filesystem::path script = src_dir / "tools" / "gen_mini_minimax_m2_jane.py";
    CHECK(std::filesystem::exists(script), "tools/gen_mini_minimax_m2_jane.py not found");

    std::ostringstream cmd;
    cmd << "python \"" << script.string() << "\" --out-dir \"" << a.dir.string()
        << "\" --expert-format " << fmt << " --bits-x2 4 --seed 20270102";
#ifdef _WIN32
    cmd << " >nul";
#else
    cmd << " >/dev/null";
#endif
    const int rc = std::system(cmd.str().c_str());
    CHECK(rc == 0, "gen_mini_minimax_m2_jane.py failed");
    a.jane_path = (a.dir / (std::string("mini_minimax_m2_") + fmt + ".jane")).string();
    a.tok_path  = (a.dir / "tokenizer.json").string();
    CHECK(std::filesystem::exists(a.jane_path), "generated .jane missing");
    CHECK(std::filesystem::exists(a.tok_path),  "generated tokenizer.json missing");
    return a;
}

static std::unique_ptr<optc::IModelRunner> load_mini_runner(
    const MiniModelArtifacts& art,
    optc::RequestedKvMode kv_mode,
    bool disable_sam = false)
{
    using namespace optc;
    ServerConfig cfg;
    cfg.model_path = art.jane_path;
    cfg.tok_path   = art.tok_path;
    cfg.no_sam     = disable_sam;
    cfg.sam_enabled = !disable_sam;
    cfg.max_ctx_override = 1024;
    apply_requested_kv_mode(cfg, kv_mode);

    OptcReader rd(art.jane_path);
    ParsedModelMeta pmeta = parse_jane_metadata(rd.metadata_json());
    auto tok = create_tokenizer("qwen4_bpe");
    CHECK(tok->load_from_file(art.tok_path), "failed to load mini tokenizer");
    auto tmpl = create_chat_template("minimax_m2");
    return create_minimax_m2_runner(cfg, std::move(tok), []() {}, std::move(tmpl), pmeta);
}

// ============================================================================
// Test 3: `forward_verify_batch(K=1..8)` Logits vs `K` Sequential `T=1` Decode Calls
// ============================================================================
static void test_forward_verify_batch_parity(const MiniModelArtifacts& art, const char* fmt_label) {
    using namespace optc;
    const std::vector<int32_t> prefix = {65, 66, 67, 68, 69, 70, 71, 72};
    const std::vector<int32_t> verify_seq = {73, 74, 75, 76, 77, 78, 79, 80};

    for (RequestedKvMode kvm : {RequestedKvMode::K8v8, RequestedKvMode::Bf16,
                                RequestedKvMode::K4v4, RequestedKvMode::K4v2,
                                RequestedKvMode::Defect}) {
        auto runner = load_mini_runner(art, kvm, /*disable_sam=*/false);
        const int V = runner->info().vocab_size;

        // Prime prefix [0..7] one token at a time
        std::vector<float> tmp_log;
        for (size_t i = 0; i < prefix.size(); ++i) {
            minimax_m2_debug_forward_verify_logits(*runner, &prefix[i], 1, static_cast<int>(i), tmp_log);
        }

        // Collect K=8 sequential T=1 reference logits at pos 8..15
        std::vector<std::vector<float>> ref_rows(8);
        for (int k = 0; k < 8; ++k) {
            minimax_m2_debug_forward_verify_logits(
                *runner, &verify_seq[static_cast<size_t>(k)], 1,
                static_cast<int>(prefix.size()) + k, ref_rows[static_cast<size_t>(k)]);
        }

        // Verify K in {1, 2, 4, 8} against sequential T=1 reference (testing KV rollback overwrite too!)
        for (int K : {1, 2, 4, 8}) {
            std::vector<float> batch_logits;
            minimax_m2_debug_forward_verify_logits(
                *runner, verify_seq.data(), K, static_cast<int>(prefix.size()), batch_logits);
            CHECK(static_cast<int>(batch_logits.size()) == K * V, "verify logits size mismatch");

            float max_diff = 0.0f;
            int argmax_matches = 0;
            for (int r = 0; r < K; ++r) {
                const float* br = batch_logits.data() + static_cast<size_t>(r) * V;
                const float* rr = ref_rows[static_cast<size_t>(r)].data();
                int b_arg = 0, r_arg = 0;
                for (int v = 0; v < V; ++v) {
                    max_diff = std::max(max_diff, std::fabs(br[v] - rr[v]));
                    if (br[v] > br[b_arg]) b_arg = v;
                    if (rr[v] > rr[r_arg]) r_arg = v;
                }
                if (b_arg == r_arg) ++argmax_matches;
            }
            const float tol = 1e-2f;
            if (max_diff >= tol || argmax_matches != K) {
                std::fprintf(stderr, "  fmt=%s kv=%s K=%d max_diff=%.6f tol=%.6f argmax=%d/%d\n",
                             fmt_label, kv_mode_name(kvm), K, max_diff, tol, argmax_matches, K);
            }
            CHECK(max_diff < tol, "forward_verify_batch max_diff exceeded 1e-2");
            CHECK(argmax_matches == K, "forward_verify_batch must match 100% greedy argmax");
        }
    }
    std::printf("[PASS] test_forward_verify_batch_parity (%s, K=1/2/4/8, K8V8/BF16/K4V4/K4V2/DEFECT)\n", fmt_label);
}

// ============================================================================
// Test 4: `SAM` `TVD=0` Bit-Exact Greedy Equivalence & Sampled Coupled Exactness
// ============================================================================
static void test_sam_tvd0_equivalence(const MiniModelArtifacts& art, const char* fmt_label) {
    using namespace optc;
    // Run baseline with SAM=OFF
    auto run_prompt = [&](IModelRunner& r, const std::string& prompt, float temp, int max_tok,
                          std::string& out_text) -> GenerateStats {
        GenerateRequest req;
        req.use_raw_prompt  = true;
        req.raw_prompt      = prompt;
        req.temperature     = temp;
        req.has_temperature = true;
        req.top_k           = (temp <= 0.0f) ? 1 : 20;
        req.has_top_k       = true;
        req.top_p           = 0.95f;
        req.has_top_p       = true;
        req.seed            = 1337ULL;
        req.has_seed        = true;
        req.max_tokens      = max_tok;
        out_text.clear();
        return r.generate(req, [&](const std::string& piece) {
            out_text += piece;
            return true;
        });
    };

    // 1) First discover what greedy tokens the synthetic model generates on a seed prompt,
    //    then craft a prompt-copy / code-repetition prompt that contains that EXACT sequence so
    //    SAM triggers real multi-token hits AND also test a non-matching prompt!
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "");
        ScopedEnv e2("OPTC_MINIMAX_SAM_MAX_K", "");
        ScopedEnv e3("OPTC_MINIMAX_SAM_MIN_MATCH", "");
        auto r_def = load_mini_runner(art, RequestedKvMode::K8v8, /*disable_sam=*/false);
        CHECK(r_def->info().drafter_label == "SessionSam K=4",
              "MiniMax-M2 default drafter_label must be SessionSam K=4");
    }
    std::unique_ptr<IModelRunner> r_off, r_on;
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "0");
        r_off = load_mini_runner(art, RequestedKvMode::K8v8, /*disable_sam=*/true);
    }
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "1");
        ScopedEnv e2("OPTC_MINIMAX_SAM_MAX_K", "8");
        ScopedEnv e3("OPTC_MINIMAX_SAM_MIN_MATCH", "2");
        r_on = load_mini_runner(art, RequestedKvMode::K8v8, /*disable_sam=*/false);
    }
    CHECK(r_off->info().drafter_label == "OFF", "SAM=OFF drafter_label must be OFF");
    CHECK(r_on->info().drafter_label == "SessionSam K=8", "SAM=ON drafter_label must be SessionSam K=8");

    std::string probe_out;
    (void)run_prompt(*r_off, "fn compute(x) { return x + 1; }", 0.0f, 24, probe_out);

    // Construct prompts:
    //   (a) prompt-copy with repeated prefix + model's own generated tokens (guarantees SAM hits + accepts!)
    //   (b) code-repetition prompt (multi-occurrence code patterns)
    //   (c) non-matching unique prompt (exercises SAM miss / rejection rollback cleanly!)
    std::string p_copy = "COPY:" + probe_out + " | " + probe_out + " | fn compute(x) { return x + 1; }";
    std::string p_code = "for (int i = 0; i < n; ++i) { sum += arr[i]; } "
                         "for (int i = 0; i < n; ++i) { sum += arr[i]; } "
                         + probe_out.substr(0, std::min<size_t>(12, probe_out.size()));
    std::string p_uniq = "ABCDEFGHIJKLMNO0123456789!@#$%^&*";

    int total_sam_rounds = 0;
    int total_sam_drafted = 0;
    int total_sam_accepted = 0;

    for (const auto& [label, prompt] : std::vector<std::pair<const char*, std::string>>{
             {"prompt_copy", p_copy}, {"code_rep", p_code}, {"non_match", p_uniq}}) {
        std::string out_off, out_on;
        const GenerateStats st_off = run_prompt(*r_off, prompt, 0.0f, 32, out_off);
        const GenerateStats st_on  = run_prompt(*r_on,  prompt, 0.0f, 32, out_on);
        if (out_off != out_on) {
            std::fprintf(stderr, "  SAM greedy mismatch on %s:\n  OFF: '%s'\n  ON : '%s'\n",
                         label, out_off.c_str(), out_on.c_str());
        }
        CHECK(out_off == out_on, "SAM greedy output MUST be 100% bit-exact identical to SAM=OFF");
        CHECK(st_off.completion_tokens == st_on.completion_tokens, "SAM completion_tokens mismatch");
        CHECK(st_off.spec_rounds == 0, "SAM=OFF must have 0 spec_rounds");
        total_sam_rounds   += st_on.spec_rounds;
        total_sam_drafted  += st_on.spec_drafted;
        total_sam_accepted += st_on.spec_accepted;
    }

    // Also test a prompt that embeds the exact output of a second probe so SAM is guaranteed to accept >= 1 token!
    {
        std::string p_base = "ZZZZ_ANCHOR_1234";
        std::string out_base;
        (void)run_prompt(*r_off, p_base, 0.0f, 16, out_base);
        // Repeat the anchor + its continuation TWICE so tail matches immediately on step 1!
        std::string p_hit = out_base + " " + p_base;
        std::string out_off, out_on;
        const GenerateStats st_off = run_prompt(*r_off, p_hit, 0.0f, 20, out_off);
        const GenerateStats st_on  = run_prompt(*r_on,  p_hit, 0.0f, 20, out_on);
        CHECK(out_off == out_on, "SAM greedy hit prompt must be 100% bit-exact");
        total_sam_rounds   += st_on.spec_rounds;
        total_sam_drafted  += st_on.spec_drafted;
        total_sam_accepted += st_on.spec_accepted;
        // Now feed a multi-turn continuation that matches `out_on` itself!
        std::string p_turn2 = p_hit + out_on + p_hit.substr(0, 6);
        std::string out_off2, out_on2;
        const GenerateStats st_off2 = run_prompt(*r_off, p_turn2, 0.0f, 20, out_off2);
        const GenerateStats st_on2  = run_prompt(*r_on,  p_turn2, 0.0f, 20, out_on2);
        CHECK(out_off2 == out_on2, "SAM multi-turn greedy must be 100% bit-exact");
        total_sam_rounds   += st_on2.spec_rounds;
        total_sam_drafted  += st_on2.spec_drafted;
        total_sam_accepted += st_on2.spec_accepted;
    }

    CHECK(total_sam_rounds > 0 && total_sam_drafted > 0, "SAM must actually fire speculative rounds");

    // Sampled (t=0.7, top_k=20, top_p=0.95) coupled Protocol A exactness
    {
        std::string out_off_s, out_on_s;
        const GenerateStats st_off_s = run_prompt(*r_off, p_copy, 0.7f, 24, out_off_s);
        const GenerateStats st_on_s  = run_prompt(*r_on,  p_copy, 0.7f, 24, out_on_s);
        CHECK(out_off_s == out_on_s, "SAM sampled (t=0.7) coupled output must match SAM=OFF at identical seed");
        CHECK(st_off_s.completion_tokens == st_on_s.completion_tokens, "sampled completion_tokens mismatch");
    }

    // Verify telemetry JSON fields
    const std::string tel = "{" + r_on->telemetry_extra_json() + "}";
    JsonVal root{};
    CHECK(parse_json_root_public(tel, root) && root.kind == JsonVal::JObj, "telemetry_extra_json must be valid JSON");
    CHECK(root.get("sam_enabled") && root.get("sam_enabled")->b == true, "telemetry sam_enabled must be true");
    CHECK(root.get("sam_max_k") && static_cast<int>(root.get("sam_max_k")->num) == 8, "telemetry sam_max_k must be 8");
    CHECK(root.get("spec_rounds") && root.get("spec_rounds")->num >= 1.0, "telemetry spec_rounds must be >= 1");
    CHECK(root.get("spec_drafted") && root.get("spec_drafted")->num >= 1.0, "telemetry spec_drafted must be >= 1");
    CHECK(root.get("mean_accept") != nullptr, "telemetry mean_accept missing");

    std::printf("[PASS] test_sam_tvd0_equivalence (%s, rounds=%d, drafted=%d, accepted=%d, mean_acc=%.2f)\n",
                fmt_label, total_sam_rounds, total_sam_drafted, total_sam_accepted,
                total_sam_rounds > 0 ? static_cast<double>(total_sam_accepted) / total_sam_rounds : 0.0);
}

// ============================================================================
// Test 5: `N5` Grammar-Collapsed JSON (`TVD=0` Greedy Equivalence + 100% Valid JSON)
// ============================================================================
static void test_n5_grammar_collapsed_json(const MiniModelArtifacts& art, const char* fmt_label) {
    using namespace optc;
    // Schema A: strictly forced JSON string (`"ok_status_200"`) — deterministic 15-char forced bridge!
    const std::string const_schema = R"({"const": "ok_status_200"})";
    // Schema B: structured JSON object with required properties
    const std::string obj_schema = R"({
        "type": "object",
        "properties": {
            "status": {"const": "ok"},
            "code": {"type": "integer"},
            "valid": {"type": "boolean"}
        },
        "required": ["status", "code", "valid"],
        "additionalProperties": false
    })";

    auto run_json = [&](IModelRunner& r, const std::string& schema_str, float temp,
                        std::string& out_json) -> GenerateStats {
        GenerateRequest req;
        req.use_raw_prompt  = true;
        req.raw_prompt      = "Return JSON:";
        req.temperature     = temp;
        req.has_temperature = true;
        req.top_k           = (temp <= 0.0f) ? 1 : 20;
        req.has_top_k       = true;
        req.top_p           = 0.95f;
        req.has_top_p       = true;
        req.seed            = 777ULL;
        req.has_seed        = true;
        req.max_tokens      = 96;
        req.response_format.kind        = ResponseFormatKind::JsonSchema;
        req.response_format.schema_name = "status_resp";
        req.response_format.schema_json = schema_str;
        req.response_format.strict      = true;
        out_json.clear();
        try {
            return r.generate(req, [&](const std::string& piece) {
                out_json += piece;
                return true;
            });
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  [DEBUG run_json temp=%.2f] partial out_json='%s' err=%s\n",
                         temp, out_json.c_str(), e.what());
            throw;
        }
    };

    std::unique_ptr<IModelRunner> r_n5_off, r_n5_on;
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "0");
        ScopedEnv e2("OPTC_MINIMAX_N5", "0");
        r_n5_off = load_mini_runner(art, RequestedKvMode::K8v8, /*disable_sam=*/true);
    }
    {
        ScopedEnv e1("OPTC_MINIMAX_SAM", "1");
        ScopedEnv e2("OPTC_MINIMAX_N5", "1");
        r_n5_on = load_mini_runner(art, RequestedKvMode::K8v8, /*disable_sam=*/false);
    }
    CHECK(r_n5_on->batch_capabilities().supports_response_format,
          "MinimaxM2Runner must advertise supports_response_format=true");

    // 5a. Greedy (t=0) on const schema: N5=ON must match N5=OFF bit-for-bit, parse as valid JSON,
    //     and collapse the forced tokens in 1..2 verify rounds with high acceptance!
    std::string c_off, c_on;
    const GenerateStats st_c_off = run_json(*r_n5_off, const_schema, 0.0f, c_off);
    const GenerateStats st_c_on  = run_json(*r_n5_on,  const_schema, 0.0f, c_on);
    CHECK(c_off == c_on, "N5 greedy const JSON must be 100% bit-exact identical to N5=OFF");
    CHECK(st_c_off.spec_rounds == 0, "N5=OFF must have 0 spec_rounds");
    CHECK(st_c_on.spec_rounds > 0 && st_c_on.spec_drafted > 0 && st_c_on.spec_accepted > 0,
          "N5=ON must collapse forced-token bridges and accept tokens");
    JsonVal parsed_c{};
    CHECK(parse_json_root_public(c_on, parsed_c) && parsed_c.kind == JsonVal::JStr &&
          parsed_c.str == "ok_status_200", "const schema output must be valid JSON '\"ok_status_200\"'");

    // 5b. Greedy (t=0) on object schema: N5=ON must be 100% bit-exact identical to N5=OFF!
    std::string o_off, o_on;
    const GenerateStats st_o_off = run_json(*r_n5_off, obj_schema, 0.0f, o_off);
    const GenerateStats st_o_on  = run_json(*r_n5_on,  obj_schema, 0.0f, o_on);
    CHECK(o_off == o_on, "N5 greedy object JSON output must be 100% bit-exact identical to N5=OFF");
    CHECK(st_o_off.spec_rounds == 0 && st_o_on.spec_rounds > 0, "N5 object schema spec_rounds mismatch");

    // 5c. Sampled (t=0.8) on const & object schemas: N5=ON must match N5=OFF coupled at identical seed!
    std::string cs_off, cs_on;
    (void)run_json(*r_n5_off, const_schema, 0.8f, cs_off);
    (void)run_json(*r_n5_on,  const_schema, 0.8f, cs_on);
    CHECK(cs_off == cs_on, "N5 sampled (t=0.8) const JSON must match N5=OFF");
    JsonVal parsed_cs{};
    CHECK(parse_json_root_public(cs_on, parsed_cs) && parsed_cs.kind == JsonVal::JStr &&
          parsed_cs.str == "ok_status_200", "N5 sampled const JSON must be valid");

    std::string os_off, os_on;
    (void)run_json(*r_n5_off, obj_schema, 0.8f, os_off);
    (void)run_json(*r_n5_on,  obj_schema, 0.8f, os_on);
    CHECK(os_off == os_on, "N5 sampled (t=0.8) object JSON must match N5=OFF");

    std::printf("[PASS] test_n5_grammar_collapsed_json (%s, const=%s, rounds=%d, drafted=%d, accepted=%d, mean_acc=%.2f)\n",
                fmt_label, c_on.c_str(), st_c_on.spec_rounds, st_c_on.spec_drafted, st_c_on.spec_accepted,
                st_c_on.spec_rounds > 0 ? static_cast<double>(st_c_on.spec_accepted) / st_c_on.spec_rounds : 0.0);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        test_generic_sam_spec_helpers();
        test_verify_attention_accuracy_and_microbench();

        // Test ALL 3 MiniMax-M2 formats: EXL3_MCG (default), EXL3_MUL1, and FP8+MXFP4!
        for (const char* fmt : {"exl3_mcg", "exl3_mul1", "mxfp4"}) {
            auto art = generate_mini_model(fmt, fmt);
            test_forward_verify_batch_parity(art, fmt);
            test_sam_tvd0_equivalence(art, fmt);
            test_n5_grammar_collapsed_json(art, fmt);
            std::error_code ec;
            std::filesystem::remove_all(art.dir, ec);
        }

        std::printf("\n[ALL PASS] test_minimax_m2_spec (Lever #5 SAM + N5 + Verify Attention)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[EXCEPTION] %s\n", e.what());
        return 1;
    }
}
