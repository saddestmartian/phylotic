// Unit & Parity Test for Flash-Next 256T `ldmatrix.x4` + 2-Stage `cp.async` + FP32 `P@V`
// QSA Prefill Tensor-Core Kernels (`NVFP4` & `K6V4`, `GQA=12, D=256`).
//
// Verifies:
//   1. Whole-token case-insensitive env bool parser (`OPTC_FN_QSA_PREFILL_TC`).
//   2. Strict TC vs Legacy Scalar parity (`rel_l2 < 1e-3` in BF16, `n_nan == 0`) across:
//      - Both `NVFP4` and `K6V4` KV formats
//      - Dense (`kv_len <= 2048`) and Sparse (`kv_len = 3072`, `topk = 2048` / `513` slots)
//      - `T in {1, 16, 64, 512}`
//      - Pure history (`tail_pages = 0`), mixed history + Rolling FP16 Tail (`tail_pages = 2`), and all-tail
//      - Gated (`gate != nullptr`) and ungated (`gate == nullptr`)
//   3. `GQA=12` padding bounds canary guard (0 OOB writes past `Hq = 24` / head 11 per KV head).
//   4. CUDA Graph capture + replay bit-exact determinism (`diff_bits == 0`).
//   5. `OPTC_FN_QSA_PREFILL_TC=0` subprocess rollback -> `0-bit` exact match vs legacy scalar kernel.

#include "flash_next_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK_CUDA(expr) do {                                                        \
    cudaError_t _e = (expr);                                                         \
    if (_e != cudaSuccess) {                                                         \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                     cudaGetErrorString(_e));                                        \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

namespace {

namespace fn = optc::kernels::flash_next;

static constexpr int kHq         = fn::kQsaQHeads;      // 24
static constexpr int kHkv        = fn::kQsaKvHeads;     // 2 (GQA = 12)
static constexpr int kD          = fn::kQsaHeadDim;     // 256
static constexpr int kSlotCap    = fn::kIdxSlotCap;     // 513 (512 topk blocks + trailing)
static constexpr int kPageTokens = fn::kQsaPageTokens;  // 512

struct DiffStats {
    double rel_l2      = 0.0;
    double max_abs     = 0.0;
    int    n_nan_a     = 0;
    int    n_nan_b     = 0;
    int    n_nan       = 0;
    int    n_diff_bits = 0;
    double cos_sim     = 0.0;
};

static DiffStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, size_t n) {
    DiffStats s;
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint16_t));
        std::memcpy(&ub, &b[i], sizeof(uint16_t));
        if (ua != ub) ++s.n_diff_bits;
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        const bool bad_a = !std::isfinite(fa);
        const bool bad_b = !std::isfinite(fb);
        if (bad_a) ++s.n_nan_a;
        if (bad_b) ++s.n_nan_b;
        if (bad_a || bad_b) {
            ++s.n_nan;
            continue;
        }
        const double d = static_cast<double>(fa) - static_cast<double>(fb);
        num += d * d;
        den += static_cast<double>(fb) * static_cast<double>(fb);
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        const double ad = std::fabs(d);
        if (ad > s.max_abs) s.max_abs = ad;
    }
    s.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    s.cos_sim = (na > 0.0 && den > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(den))) : 1.0;
    return s;
}

static bool test_env_parser() {
    using fn::fn_qsa_prefill_tc_parse_bool;
    bool ok = true;
    auto check = [&](const char* val, bool def, bool expect) {
        const bool got = fn_qsa_prefill_tc_parse_bool(val, def);
        if (got != expect) {
            std::fprintf(stderr, "FAIL env parser: val='%s' def=%d got=%d expect=%d\n",
                         val ? val : "<null>", int(def), int(got), int(expect));
            ok = false;
        }
    };
    check(nullptr,     true,  true);
    check("",          true,  true);
    check("   \t\n ",  true,  true);
    check("0",         true,  false);
    check("false",     true,  false);
    check("FALSE",     true,  false);
    check("  No \r\n", true,  false);
    check("\tOff ",    true,  false);
    check("1",         false, true);
    check("true",      false, true);
    check("TRUE",      false, true);
    check(" Yes ",     false, true);
    check("ON",        false, true);
    // Whole-token strictness: partial / garbage tokens must fall back to default!
    check("00",        true,  true);
    check("falsehood", true,  true);
    check("0x0",       true,  true);
    check("off_please",true,  true);
    check("1x",        false, false);
    if (ok) std::printf("[PASS] env bool parser (whole-token case-insensitive)\n");
    return ok;
}

struct TestCase {
    const char* name;
    int         total_ctx;
    int         T;
    int         tail_pages;
    bool        use_sparse;
    bool        use_gate;
};

template <bool IS_K6V4>
static bool run_format_suite(bool rollback_only) {
    const char* fmt = IS_K6V4 ? "K6V4" : "NVFP4";
    std::printf("\n=== Suite: Flash-Next QSA %s Prefill TC (GQA=12, D=256%s) ===\n",
                fmt, rollback_only ? ", ROLLBACK=0" : "");

    constexpr int kMaxCtx   = 3072; // 6 pages of 512 tokens (> 2048 -> triggers sparse topk=2048!)
    constexpr int kMaxPages = kMaxCtx / kPageTokens;
    constexpr int kMaxT     = 512;
    constexpr size_t kBlkBytes = IS_K6V4 ? static_cast<size_t>(fn::kQsaK6v4BlkBytes)
                                         : static_cast<size_t>(fn::kQsaNvfp4BlkBytes);
    constexpr int kCanaryElems = 4096; // Canary guard past Y[T, Hq, D] to catch any OOB writes past head 11/23!
    constexpr uint16_t kCanaryBits = 0x5A3Cu;

    std::mt19937 rng(IS_K6V4 ? 0xF1A56004u : 0xF1A54004u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto gen_val = [&](int row, int h, int d, float noise, bool outliers) -> float {
        const float df = static_cast<float>(d);
        const float hf = static_cast<float>(h + 1);
        const float rf = static_cast<float>(row);
        const float base = 0.65f * std::sin(df * 0.137f + hf * 1.13f)
                         + 0.40f * std::cos(df * 0.293f - hf * 0.71f)
                         + 0.25f * std::sin(rf * 0.031f + hf) * std::cos(df * 0.073f + hf * 0.5f)
                         + noise * 0.20f;
        const bool is_out = outliers && (d == 3 || d == 47 || d == 113 || d == 201 || d == 243);
        return is_out ? (base * 5.0f) : base;
    };

    std::vector<__nv_bfloat16> h_K(static_cast<size_t>(kMaxCtx) * kHkv * kD);
    std::vector<__nv_bfloat16> h_V(static_cast<size_t>(kMaxCtx) * kHkv * kD);
    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(kMaxT) * kHq * kD);
    std::vector<__nv_bfloat16> h_G(static_cast<size_t>(kMaxT) * kHq * kD);

    for (int t = 0; t < kMaxCtx; ++t) {
        for (int h = 0; h < kHkv; ++h) {
            for (int d = 0; d < kD; ++d) {
                const size_t idx = (static_cast<size_t>(t) * kHkv + h) * kD + d;
                h_K[idx] = __float2bfloat16(gen_val(t, h + 10, d, nd(rng), true));
                h_V[idx] = __float2bfloat16(gen_val(t, h + 20, d, nd(rng), true));
            }
        }
    }
    for (int t = 0; t < kMaxT; ++t) {
        for (int h = 0; h < kHq; ++h) {
            for (int d = 0; d < kD; ++d) {
                const size_t idx = (static_cast<size_t>(t) * kHq + h) * kD + d;
                h_Q[idx] = __float2bfloat16(gen_val(t, h, d, nd(rng), false));
                h_G[idx] = __float2bfloat16(nd(rng) * 0.6f);
            }
        }
    }

    __nv_bfloat16 *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_G = nullptr;
    __nv_bfloat16 *d_Y_tc = nullptr, *d_Y_ref = nullptr, *d_Y_g = nullptr;
    uint8_t *d_kv_pages = nullptr;
    float *d_kv_sc = nullptr;
    __half *d_Kt = nullptr, *d_Vt = nullptr;
    int32_t *d_tids = nullptr, *d_pt = nullptr, *d_pos_all = nullptr, *d_pos_q = nullptr, *d_sblk = nullptr;

    const size_t y_elems_max = static_cast<size_t>(kMaxT) * kHq * kD;
    const size_t kv_bytes    = static_cast<size_t>(kMaxPages) * kHkv * fn::kQsaBlocksPerPage * kBlkBytes;
    const size_t sc_elems    = static_cast<size_t>(kMaxPages) * kHkv * fn::kQsaBlocksPerPage * 8ULL;

    CHECK_CUDA(cudaMalloc(&d_K, h_K.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V, h_V.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_G, h_G.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_tc,  (y_elems_max + kCanaryElems) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, (y_elems_max + kCanaryElems) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_g,   (y_elems_max + kCanaryElems) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_pages, kv_bytes));
    CHECK_CUDA(cudaMalloc(&d_kv_sc,    sc_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Kt, static_cast<size_t>(fn::kQsaMaxTailPages) * kHkv * kPageTokens * kD * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_Vt, static_cast<size_t>(fn::kQsaMaxTailPages) * kHkv * kPageTokens * kD * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_tids, fn::kQsaMaxTailPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt,   kMaxPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_all, kMaxCtx * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_q,   kMaxT * sizeof(int32_t)));
    constexpr int kMaxSparseSlots = 520; // >= kSlotCap (513) so bi >= 512 exercises macro-chunk 1 merge!
    CHECK_CUDA(cudaMalloc(&d_sblk,    static_cast<size_t>(kMaxT) * kMaxSparseSlots * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_G, h_G.data(), h_G.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Permuted page table to catch any logical-vs-physical page indexing bug!
    std::vector<int32_t> h_pt = {3, 0, 5, 2, 1, 4};
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_pos_all(kMaxCtx);
    for (int i = 0; i < kMaxCtx; ++i) h_pos_all[i] = i;
    CHECK_CUDA(cudaMemcpy(d_pos_all, h_pos_all.data(), h_pos_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    const TestCase cases[] = {
        {"dense_T1_notail",      509,   1, 0, false, true},  // Partial last 4-tok block w/ 3 poisoned 0xFF E4M3FN NaN slots!
        {"dense_T16_alltail",    382,  16, 2, false, true},  // Partial last tail block
        {"dense_T64_mixed",     1534,  64, 2, false, true},  // Partial history/tail boundary
        {"dense_T512_mixed",    1536, 512, 2, false, false},
        {"sparse_T1_notail",    3070,   1, 0, true,  true},  // Partial trailing history block w/ 0xFF NaN bytes!
        {"sparse_T16_mixed",    3070,  16, 2, true,  true},
        {"sparse_T64_mixed",    3070,  64, 2, true,  true},
        {"sparse_T512_notail",  3070, 512, 0, true,  true},
        {"sparse_T512_mixed",   3070, 512, 2, true,  true},
    };

    bool all_ok = true;
    std::vector<__nv_bfloat16> h_canary_fill(y_elems_max + kCanaryElems);
    for (auto& v : h_canary_fill) std::memcpy(&v, &kCanaryBits, sizeof(uint16_t));

    for (const auto& tc : cases) {
        if (rollback_only && tc.T != 64) continue; // Fast focused check in rollback child

        // Poison unwritten partial-block bytes with 0xFF (E4M3FN NaN!) to verify partial-block v_tok masking!
        CHECK_CUDA(cudaMemset(d_kv_pages, 0xFF, kv_bytes));
        CHECK_CUDA(cudaMemset(d_kv_sc,    0,    sc_elems * sizeof(float)));
        std::vector<int32_t> init_tids(fn::kQsaMaxTailPages, -1);
        CHECK_CUDA(cudaMemcpy(d_tids, init_tids.data(), init_tids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        if constexpr (IS_K6V4) {
            fn::fn_qsa_scatter_k6v4<__half, __nv_bfloat16>(
                d_K, d_V, (tc.tail_pages > 0) ? d_Kt : nullptr, (tc.tail_pages > 0) ? d_Vt : nullptr,
                (tc.tail_pages > 0) ? d_tids : nullptr, tc.tail_pages,
                d_kv_pages, d_kv_sc, d_pt, d_pos_all, tc.total_ctx, kHkv, nullptr);
        } else {
            fn::fn_qsa_scatter_nvfp4<__half, __nv_bfloat16>(
                d_K, d_V, (tc.tail_pages > 0) ? d_Kt : nullptr, (tc.tail_pages > 0) ? d_Vt : nullptr,
                (tc.tail_pages > 0) ? d_tids : nullptr, tc.tail_pages,
                d_kv_pages, d_kv_sc, d_pt, d_pos_all, tc.total_ctx, kHkv, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Query positions span the tail end of `total_ctx` (including non-block-aligned causal_len!)
        std::vector<int32_t> h_pos_q(tc.T);
        const int pos_start = tc.total_ctx - tc.T;
        for (int t = 0; t < tc.T; ++t) h_pos_q[t] = pos_start + t;
        CHECK_CUDA(cudaMemcpy(d_pos_q, h_pos_q.data(), tc.T * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Build deterministic sparse block lists (514 slots: bi=0..511 in chunk 0, valid history & tail blocks at bi>=512!)
        const int32_t* sblk_arg = nullptr;
        int n_sblk_arg = 0;
        if (tc.use_sparse) {
            const int n_slots = (tc.T == 64 || tc.T == 512) ? 516 : kSlotCap;
            std::vector<int32_t> h_sblk(static_cast<size_t>(tc.T) * n_slots, -1);
            for (int t = 0; t < tc.T; ++t) {
                const int causal_len = h_pos_q[t] + 1;
                const int total_blks = (causal_len + 3) >> 2;
                int w = 0;
                // Reserve the newest 2 blocks (tail when tail_pages>0) and oldest 2 blocks (history) for bi >= 512!
                const int recent_beg = std::max(2, total_blks - 64);
                const int tail_end   = std::max(recent_beg, total_blks - 2);
                for (int b = recent_beg; b < tail_end && w < 510; ++b) {
                    h_sblk[static_cast<size_t>(t) * n_slots + w++] = b;
                }
                for (int b = 2 + ((t * 7) % std::max(1, recent_beg - 2)); w < 510 && b < recent_beg; ++b) {
                    h_sblk[static_cast<size_t>(t) * n_slots + w++] = b;
                }
                // Keep explicit invalid `-1` inside chunk 0 (slot 510) to exercise negative-id skip!
                h_sblk[static_cast<size_t>(t) * n_slots + 510] = -1;
                h_sblk[static_cast<size_t>(t) * n_slots + 511] = (total_blks > 2) ? 1 : -1;
                // Explicitly place valid history (block 0) and valid trailing/tail block (total_blks - 1) at bi >= 512!
                h_sblk[static_cast<size_t>(t) * n_slots + 512] = (total_blks > 0) ? (total_blks - 1) : -1;
                if (n_slots > 513) h_sblk[static_cast<size_t>(t) * n_slots + 513] = 0;
                if (n_slots > 514) h_sblk[static_cast<size_t>(t) * n_slots + 514] = (total_blks > 1) ? (total_blks - 2) : -1;
                if (n_slots > 515) h_sblk[static_cast<size_t>(t) * n_slots + 515] = -1;
            }
            CHECK_CUDA(cudaMemcpy(d_sblk, h_sblk.data(), h_sblk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            sblk_arg   = d_sblk;
            n_sblk_arg = n_slots;
        }

        const size_t active_elems = static_cast<size_t>(tc.T) * kHq * kD;
        const size_t check_elems  = active_elems + kCanaryElems;
        CHECK_CUDA(cudaMemcpy(d_Y_tc,  h_canary_fill.data(), check_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Y_ref, h_canary_fill.data(), check_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const __half* kt_arg = (tc.tail_pages > 0) ? d_Kt : nullptr;
        const __half* vt_arg = (tc.tail_pages > 0) ? d_Vt : nullptr;
        const int32_t* tid_arg = (tc.tail_pages > 0) ? d_tids : nullptr;
        const __nv_bfloat16* g_arg = tc.use_gate ? d_G : nullptr;

        if constexpr (IS_K6V4) {
            CHECK_CUDA(fn::fn_qsa_sparse_prefill_k6v4_scalar<__half>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                sblk_arg, n_sblk_arg, g_arg, d_Y_ref, tc.T, kHq, kHkv, nullptr));
            CHECK_CUDA(fn::fn_qsa_sparse_prefill_k6v4<__half>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                sblk_arg, n_sblk_arg, g_arg, d_Y_tc, tc.T, kHq, kHkv, nullptr));
        } else {
            CHECK_CUDA(fn::fn_qsa_sparse_prefill_nvfp4_scalar<__half>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                sblk_arg, n_sblk_arg, g_arg, d_Y_ref, tc.T, kHq, kHkv, nullptr));
            CHECK_CUDA(fn::fn_qsa_sparse_prefill_nvfp4<__half>(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                sblk_arg, n_sblk_arg, g_arg, d_Y_tc, tc.T, kHq, kHkv, nullptr));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_y_tc(check_elems), h_y_ref(check_elems);
        CHECK_CUDA(cudaMemcpy(h_y_tc.data(),  d_Y_tc,  check_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_y_ref.data(), d_Y_ref, check_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // Verify canary guard past Y[T, Hq, D] (0 OOB writes past head 11 / 23!)
        int oob_hits = 0;
        for (size_t i = active_elems; i < check_elems; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, &h_y_tc[i], sizeof(uint16_t));
            if (bits != kCanaryBits) ++oob_hits;
        }

        const DiffStats ds = compare_bf16(h_y_tc, h_y_ref, active_elems);
        const bool pass = rollback_only
            ? (ds.n_nan == 0 && ds.n_diff_bits == 0 && oob_hits == 0)
            : (ds.n_nan == 0 && ds.rel_l2 < 1e-3 && ds.cos_sim > 0.99999 && oob_hits == 0);
        std::printf("  [%s] %-20s T=%3d ctx=%4d tail=%d sp=%d gate=%d | rel_l2=%.3e cos=%.7f max_abs=%.4f diff_bits=%d/%zu nan=%d(tc=%d,ref=%d) oob=%d\n",
                    pass ? "PASS" : "FAIL", tc.name, tc.T, tc.total_ctx, tc.tail_pages, int(tc.use_sparse), int(tc.use_gate),
                    ds.rel_l2, ds.cos_sim, ds.max_abs, ds.n_diff_bits, active_elems, ds.n_nan, ds.n_nan_a, ds.n_nan_b, oob_hits);
        if (!pass) all_ok = false;

        // CUDA Graph capture + replay determinism check & timing on sparse_T512_mixed!
        if (!rollback_only && std::strcmp(tc.name, "sparse_T512_mixed") == 0) {
            cudaStream_t st = nullptr;
            CHECK_CUDA(cudaStreamCreate(&st));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaMemcpyAsync(d_Y_g, h_canary_fill.data(), check_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            if constexpr (IS_K6V4) {
                CHECK_CUDA(fn::fn_qsa_sparse_prefill_k6v4_tc<__half>(
                    d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                    kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                    sblk_arg, n_sblk_arg, g_arg, d_Y_g, tc.T, kHq, kHkv, st));
            } else {
                CHECK_CUDA(fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
                    d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                    kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                    sblk_arg, n_sblk_arg, g_arg, d_Y_g, tc.T, kHq, kHkv, st));
            }
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> h_g1(check_elems), h_g2(check_elems);
            CHECK_CUDA(cudaMemcpy(h_g1.data(), d_Y_g, check_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_g2.data(), d_Y_g, check_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            int g_oob_hits = 0;
            for (size_t i = active_elems; i < check_elems; ++i) {
                uint16_t b1 = 0, b2 = 0;
                std::memcpy(&b1, &h_g1[i], sizeof(uint16_t));
                std::memcpy(&b2, &h_g2[i], sizeof(uint16_t));
                if (b1 != kCanaryBits || b2 != kCanaryBits) ++g_oob_hits;
            }
            const DiffStats g_det = compare_bf16(h_g1, h_g2, active_elems);
            const DiffStats g_eq  = compare_bf16(h_g1, h_y_tc, active_elems);
            const bool g_ok = (g_det.n_diff_bits == 0 && g_eq.n_diff_bits == 0 && g_oob_hits == 0);
            std::printf("  [%s] CUDA-Graph determinism (%s sparse_T512_mixed): replay_diff_bits=%d eager_diff_bits=%d oob=%d\n",
                        g_ok ? "PASS" : "FAIL", fmt, g_det.n_diff_bits, g_eq.n_diff_bits, g_oob_hits);
            if (!g_ok) all_ok = false;

            // Quick timing comparison (TC vs legacy scalar)
            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            constexpr int kIters = 10;
            CHECK_CUDA(cudaEventRecord(ev0, st));
            for (int it = 0; it < kIters; ++it) {
                if constexpr (IS_K6V4) {
                    CHECK_CUDA(fn::fn_qsa_sparse_prefill_k6v4_scalar<__half>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                        sblk_arg, n_sblk_arg, g_arg, d_Y_ref, tc.T, kHq, kHkv, st));
                } else {
                    CHECK_CUDA(fn::fn_qsa_sparse_prefill_nvfp4_scalar<__half>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                        sblk_arg, n_sblk_arg, g_arg, d_Y_ref, tc.T, kHq, kHkv, st));
                }
            }
            CHECK_CUDA(cudaEventRecord(ev1, st));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_scalar = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_scalar, ev0, ev1));

            CHECK_CUDA(cudaEventRecord(ev0, st));
            for (int it = 0; it < kIters; ++it) {
                if constexpr (IS_K6V4) {
                    CHECK_CUDA(fn::fn_qsa_sparse_prefill_k6v4_tc<__half>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                        sblk_arg, n_sblk_arg, g_arg, d_Y_tc, tc.T, kHq, kHkv, st));
                } else {
                    CHECK_CUDA(fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
                        d_Q, reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        kt_arg, vt_arg, tid_arg, tc.tail_pages, d_pt, d_pos_q,
                        sblk_arg, n_sblk_arg, g_arg, d_Y_tc, tc.T, kHq, kHkv, st));
                }
            }
            CHECK_CUDA(cudaEventRecord(ev1, st));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms_tc = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms_tc, ev0, ev1));
            std::printf("  [PERF] %s sparse_T512_mixed (topk=2048): scalar=%.3f ms  TC=%.3f ms  speedup=%.2fx\n",
                        fmt, ms_scalar / kIters, ms_tc / kIters, (ms_tc > 0.0f) ? (ms_scalar / ms_tc) : 0.0f);

            CHECK_CUDA(cudaEventDestroy(ev0));
            CHECK_CUDA(cudaEventDestroy(ev1));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            CHECK_CUDA(cudaStreamDestroy(st));
        }
    }

    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_G));
    CHECK_CUDA(cudaFree(d_Y_tc));
    CHECK_CUDA(cudaFree(d_Y_ref));
    CHECK_CUDA(cudaFree(d_Y_g));
    CHECK_CUDA(cudaFree(d_kv_pages));
    CHECK_CUDA(cudaFree(d_kv_sc));
    CHECK_CUDA(cudaFree(d_Kt));
    CHECK_CUDA(cudaFree(d_Vt));
    CHECK_CUDA(cudaFree(d_tids));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaFree(d_pos_all));
    CHECK_CUDA(cudaFree(d_pos_q));
    CHECK_CUDA(cudaFree(d_sblk));
    return all_ok;
}

static bool test_invalid_launcher_args() {
    bool ok = true;
    auto check_inv = [&](const char* label, cudaError_t err) {
        if (err != cudaErrorInvalidValue) {
            std::fprintf(stderr, "FAIL invalid-arg guard (%s): got %d (%s), expected cudaErrorInvalidValue\n",
                         label, int(err), cudaGetErrorString(err));
            ok = false;
        }
    };
    check_inv("nvfp4 Hq<Hkv", fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 2, 4, nullptr));
    check_inv("nvfp4 Hq%Hkv!=0", fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 25, 2, nullptr));
    check_inv("nvfp4 tail_pages<0", fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 24, 2, nullptr));
    check_inv("nvfp4 tail_pages>max", fn::fn_qsa_sparse_prefill_nvfp4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, fn::kQsaMaxTailPages + 1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 24, 2, nullptr));
    check_inv("k6v4 Hq%Hkv!=0", fn::fn_qsa_sparse_prefill_k6v4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 25, 2, nullptr));
    check_inv("k6v4 tail_pages>max", fn::fn_qsa_sparse_prefill_k6v4_tc<__half>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, fn::kQsaMaxTailPages + 1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 24, 2, nullptr));
    if (ok) std::printf("[PASS] launcher invalid-arg guards (Hq/Hkv/tail_pages -> cudaErrorInvalidValue)\n");
    return ok;
}

static bool run_rollback_subprocess(const char* self_exe) {
    std::printf("\n=== Suite: OPTC_FN_QSA_PREFILL_TC=0 Rollback Subprocess ===\n");
#ifdef _WIN32
    if (!SetEnvironmentVariableA("OPTC_FN_QSA_PREFILL_TC", "0")) {
        std::fprintf(stderr, "FAIL: SetEnvironmentVariableA failed\n");
        return false;
    }
    const std::string quoted_exe = std::string("\"") + self_exe + "\"";
    const intptr_t rc = _spawnl(_P_WAIT, self_exe, quoted_exe.c_str(), "--rollback-child", nullptr);
    SetEnvironmentVariableA("OPTC_FN_QSA_PREFILL_TC", nullptr);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: rollback child exited with code %lld\n", static_cast<long long>(rc));
        return false;
    }
    std::printf("[PASS] OPTC_FN_QSA_PREFILL_TC=0 rollback subprocess verified (0-bit exact vs legacy scalar)\n");
    return true;
#else
    pid_t pid = fork();
    if (pid == 0) {
        setenv("OPTC_FN_QSA_PREFILL_TC", "0", 1);
        execl(self_exe, self_exe, "--rollback-child", static_cast<char*>(nullptr));
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!ok) std::fprintf(stderr, "FAIL: rollback child failed (status=%d)\n", status);
    else std::printf("[PASS] OPTC_FN_QSA_PREFILL_TC=0 rollback subprocess verified (0-bit exact vs legacy scalar)\n");
    return ok;
#endif
}

} // namespace

int main(int argc, char** argv) {
    const bool is_rollback_child = (argc > 1 && std::strcmp(argv[1], "--rollback-child") == 0);
    if (is_rollback_child) {
        if (fn::fn_qsa_prefill_tc_enabled()) {
            std::fprintf(stderr, "FAIL: expected fn_qsa_prefill_tc_enabled() == false under OPTC_FN_QSA_PREFILL_TC=0\n");
            return 1;
        }
        bool ok = true;
        ok = run_format_suite<false>(/*rollback_only=*/true) && ok;
        ok = run_format_suite<true>(/*rollback_only=*/true) && ok;
        return ok ? 0 : 1;
    }

    bool ok = true;
    ok = test_env_parser() && ok;
    ok = test_invalid_launcher_args() && ok;
    if (!fn::fn_qsa_prefill_tc_enabled()) {
        std::fprintf(stderr, "FAIL: expected default fn_qsa_prefill_tc_enabled() == true\n");
        return 1;
    }
    ok = run_format_suite<false>(/*rollback_only=*/false) && ok;
    ok = run_format_suite<true>(/*rollback_only=*/false) && ok;
    ok = run_rollback_subprocess(argv[0]) && ok;

    if (!ok) {
        std::fprintf(stderr, "\nOVERALL: FAILED\n");
        return 1;
    }
    std::printf("\nOVERALL: ALL PASSED\n");
    return 0;
}
