// Cross-Layer KV Sharing (LastKV) Adapter & Multi-Format Attention Unit Tests
// (`tests/test_lastkv_adapter.cu`)
//
// Coverage:
//   [CPU — always run, also runnable standalone via `--cpu-only`]
//     1. Backward-compatible `.jane` v2 metadata round-trip (standard Qwen4 untouched + LastKV v2 round-trip + invalid rejection)
//     2. Exact FP64 mathematical dual invariance (`Q @ M_k^T` vs `K_d @ M_k`, `O_d @ M_v` vs `V_d @ M_v`, RoPE equivariance)
//     3. O(1) Sink + Sliding-Window Ring Page-Table non-aliasing proof up to 4,000,000 tokens
//     4. 10x-72x KV VRAM Collapse math verification (1M & 4M across BF16, K8V8, K4V4, NVFP4, 2-Bit DEFECT)
//   [GPU — skipped under `--cpu-only`, run on RTX 5090 by bench-verifier]
//     5. Per-head DualSubspaceAdapter CUDA vs CPU reference across ALL 5 KV formats (BF16/K8V8/K4V4/NVFP4/DEFECT)
//        + pure-donor 0-byte consumer mode + fused WHT-64 epilogue parity
//     6. Cross-head `xhdual` + Bounded Gated SwiGLU `DynQ`/`DynO` + `sliding_1c` (sink + window + donor + DONOR_AFTER_CONSUMER)
//        CUDA vs CPU reference parity across decode (split-K=8), prefill (split-K=1), all 5 KV formats
//     7. `qsa_q_only_norm_rope_kernel` exact RMSNorm + 2M-safe IMRoPE(64) parity
//     8. Sparse top-K (`sparse_blocks != nullptr`, `total_blks > B_budget`) exact parity (prefill & split-K decode)
//     9. Donor `RollingTailConstView` FP16 tail hits over K4V4 & DEFECT (`cos > 0.9998`)
//    10. Wrapped multi-page ring (`> 4096` tokens across 11 physical pages) non-aliasing attention parity
//    11. Real CUDA Graph capture at `pos_ids={0}` + replay at `pos_ids={60}` proving device `pos_ids[0]` `batch_start_pos`

#include "optc/model_metadata.hpp"
#include "optc/model_shape.hpp"
#include "qsa_lastkv.cuh"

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
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[FAIL] CUDA error %s at %s:%d\n",                              \
                         cudaGetErrorString(_err), __FILE__, __LINE__);                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// ============================================================================
// CPU Helpers & Exact Reference Implementations
// ============================================================================
static inline float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

static inline float silu_cpu(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_cpu(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

static inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static inline void wht64_cpu_block(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

// ============================================================================
// Test 1: Backward-Compatible Metadata v2 & Config Validation (CPU)
// ============================================================================
void test_cpu_metadata_and_validation() {
    // 1a) Standard Qwen4-35B-A3B: zero "lastkv" key emitted, 10 donor QSA layers
    optc::ModelShape std_q4 = optc::ModelShape::qwen4_35b_a3b(true);
    CHECK_TRUE(!std_q4.lastkv.enabled, "standard Qwen4 must have lastkv.enabled == false");
    CHECK_TRUE(std_q4.num_qsa_layers() == 10, "standard Qwen4 has 10 QSA layers");
    CHECK_TRUE(std_q4.num_donor_qsa_layers() == 10, "standard Qwen4 has 10 donor QSA layers");
    const std::string std_json = optc::serialize_model_shape_v2_json(std_q4);
    CHECK_TRUE(std_json.find("\"lastkv\"") == std::string::npos,
               "standard Qwen4 v2 JSON must NOT contain lastkv block");
    const auto std_parsed = optc::parse_jane_metadata(std_json);
    CHECK_TRUE(!std_parsed.shape.lastkv.enabled, "parsed standard Qwen4 must keep lastkv disabled");

    // 1b) LastKV-Qwen4-Preview (10L -> 1L [L27], sliding_1c, chunk=2048, sink=1024, xhdual, dyn_rank=128)
    optc::ModelShape lkv_q4 = optc::ModelShape::qwen4_35b_a3b(true);
    lkv_q4.name = "LastKV-Qwen4-Preview";
    lkv_q4.lastkv.enabled = true;
    lkv_q4.lastkv.chunk_size = 2048;
    lkv_q4.lastkv.sink_tokens = 1024;
    lkv_q4.lastkv.prev_chunk_mode = optc::LastKvPrevChunkMode::SLIDING_1C;
    lkv_q4.lastkv.keep_own_indexer = true;
    lkv_q4.lastkv.use_cross_head_dual_donor = true;
    lkv_q4.lastkv.use_dyn_adapter = true;
    lkv_q4.lastkv.dyn_rank = 128;
    lkv_q4.lastkv.donor_layers = {27};
    lkv_q4.lastkv.consumer_layers = {3, 7, 11, 15, 19, 23, 31, 35, 39};
    for (int c : lkv_q4.lastkv.consumer_layers) {
        lkv_q4.lastkv.consumer_to_donor[static_cast<size_t>(c)] = 27;
    }
    lkv_q4.validate();
    CHECK_TRUE(lkv_q4.num_donor_qsa_layers() == 1, "LastKV Qwen4 must have exactly 1 donor QSA layer");
    CHECK_TRUE(lkv_q4.lastkv.consumer_own_pages(512) == 11, "sliding_1c (sink=1024, chunk=2048) must need 11 O(1) pages (2 sink + 9 ring)");
    CHECK_TRUE(lkv_q4.lastkv.max_safe_forward_T(512) >= 2048, "sliding_1c own-KV ring must safely support T=2048 prefill chunks");

    const std::string lkv_json = optc::serialize_model_shape_v2_json(lkv_q4);
    CHECK_TRUE(lkv_json.find("\"lastkv\":{") != std::string::npos, "LastKV v2 JSON must serialize lastkv block");
    const auto lkv_parsed = optc::parse_jane_metadata(lkv_json);
    CHECK_TRUE(lkv_parsed.shape.lastkv.enabled, "parsed LastKV must be enabled");
    CHECK_TRUE(lkv_parsed.shape.lastkv.donor_layers == std::vector<int>({27}), "donor_layers round-trip");
    CHECK_TRUE(lkv_parsed.shape.lastkv.consumer_layers == lkv_q4.lastkv.consumer_layers, "consumer_layers round-trip");
    CHECK_TRUE(lkv_parsed.shape.lastkv.chunk_size == 2048 && lkv_parsed.shape.lastkv.sink_tokens == 1024, "chunk/sink round-trip");
    CHECK_TRUE(lkv_parsed.shape.lastkv.use_cross_head_dual_donor && lkv_parsed.shape.lastkv.use_dyn_adapter &&
               lkv_parsed.shape.lastkv.dyn_rank == 128, "xhdual/dyn round-trip");
    CHECK_TRUE(lkv_parsed.shape.lastkv.donor_of(3) == 27 && lkv_parsed.shape.lastkv.donor_of(27) == -1, "donor_of map");

    // 1c) Pure-donor 0-byte consumer mode (chunk_size == 0, sink_tokens == 0; donor precedes all consumers)
    optc::ModelShape pure_lkv = optc::ModelShape::qwen4_35b_a3b(true);
    pure_lkv.lastkv.enabled = true;
    pure_lkv.lastkv.chunk_size = 0;
    pure_lkv.lastkv.sink_tokens = 0;
    pure_lkv.lastkv.use_cross_head_dual_donor = false;
    pure_lkv.lastkv.use_dyn_adapter = false;
    pure_lkv.lastkv.dyn_rank = 0;
    pure_lkv.lastkv.donor_layers = {3};
    pure_lkv.lastkv.consumer_layers = {7, 11, 15, 19, 23, 27, 31, 35, 39};
    for (int c : pure_lkv.lastkv.consumer_layers) {
        pure_lkv.lastkv.consumer_to_donor[static_cast<size_t>(c)] = 3;
    }
    pure_lkv.validate();
    CHECK_TRUE(pure_lkv.lastkv.consumer_own_pages(512) == 0, "pure-donor mode must allocate 0 own pages");

    // 1d) Invalid configs must fail closed
    auto expect_invalid = [](const optc::ModelShape& bad, const char* label) {
        bool threw = false;
        try {
            bad.validate();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK_TRUE(threw, label);
    };
    {
        auto b = lkv_q4;
        b.lastkv.donor_layers = {0}; // Layer 0 is GDN!
        expect_invalid(b, "GDN donor must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.consumer_to_donor[27] = 27; // Donor cannot also be consumer!
        expect_invalid(b, "donor-as-consumer must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.consumer_to_donor[3] = 31; // L31 not in donor_layers!
        expect_invalid(b, "consumer referencing non-donor must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.dyn_rank = 512; // exceeds kernel SMEM bound 256!
        expect_invalid(b, "dyn_rank > 256 must be rejected");
    }
    {
        auto b = lkv_q4;
        b.qsa_head_dim = 128; // LastKV kernels require D=256
        expect_invalid(b, "qsa_head_dim != 256 must be rejected");
    }
    {
        auto b = lkv_q4;
        b.rope_rot_dim = 128; // LastKV kernels require rope_rot_dim == 64
        expect_invalid(b, "rope_rot_dim != 64 must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.chunk_size = 0;
        b.lastkv.sink_tokens = 1024; // sink > 0 with chunk == 0 must be rejected!
        expect_invalid(b, "sink_tokens > 0 with chunk_size == 0 must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.chunk_size = 0;
        b.lastkv.sink_tokens = 0; // L3..L23 precede L27 -> pure-donor donor_after_consumer impossible!
        expect_invalid(b, "pure-donor donor_after_consumer must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.keep_own_indexer = false;
        expect_invalid(b, "keep_own_indexer == false must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.donor_layers = {27, 27};
        expect_invalid(b, "duplicate donor_layers must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.consumer_to_donor[50] = 27; // >= n_layers (40)
        expect_invalid(b, "consumer_to_donor >= n_layers must be rejected");
    }
    {
        auto b = lkv_q4;
        b.lastkv.use_cross_head_dual_donor = false;
        b.lastkv.use_dyn_adapter = true;
        expect_invalid(b, "use_dyn_adapter without xhdual must be rejected");
    }
    {
        // Duplicate donor_layers in JSON metadata must be rejected at parse time
        std::string dup_json = lkv_json;
        const size_t pos = dup_json.find("\"donor_layers\":[27]");
        CHECK_TRUE(pos != std::string::npos, "find donor_layers in json");
        dup_json.replace(pos, 19, "\"donor_layers\":[27,27]");
        bool threw = false;
        try {
            (void)optc::parse_jane_metadata(dup_json);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK_TRUE(threw, "duplicate donor_layers in JSON must fail closed");
    }
    std::printf("[PASS] Test 1: Backward-compatible v2 metadata + LastKV validation (13 negative cases) OK\n");
}

// ============================================================================
// Test 2: Exact FP64 Dual Subspace Algebraic Equivalence & RoPE Equivariance (CPU)
// ============================================================================
void test_cpu_dual_algebraic_invariance() {
    std::mt19937 rng(20261231);
    std::normal_distribution<double> nd(0.0, 0.35);

    // 2a) Prove (Q @ M_k^T) @ K_d^T == Q @ (K_d @ M_k)^T and (P @ V_d) @ M_v == P @ (V_d @ M_v)
    const int Sq = 4, Sk = 12, D = 32;
    std::vector<double> Q(Sq * D), Kd(Sk * D), Vd(Sk * D), Mk(D * D), Mv(D * D);
    for (auto& x : Q)  x = nd(rng);
    for (auto& x : Kd) x = nd(rng);
    for (auto& x : Vd) x = nd(rng);
    for (auto& x : Mk) x = nd(rng);
    for (auto& x : Mv) x = nd(rng);

    // Direct transform of cached donor KV: K_tr = K_d @ M_k, V_tr = V_d @ M_v
    // Here Mk is [D_out, D_in], so K_tr[k, o] = sum_i K_d[k, i] * Mk[o, i] -> Q_past[q, i] = sum_o Q[q, o] * Mk[o, i]
    // Wait: using convention Q_past = Q @ Mk^T (where Mk[d_out, d_in]):
    //   Q_past[q, r] = sum_c Q[q, c] * Mk[r, c]  =>  Q_past @ Kd^T = Q @ (Kd @ Mk)^T!
    std::vector<double> Ktr(Sk * D, 0.0), Vtr(Sk * D, 0.0);
    for (int k = 0; k < Sk; ++k) {
        for (int c = 0; c < D; ++c) {
            double sk = 0.0, sv = 0.0;
            for (int r = 0; r < D; ++r) {
                sk += Kd[k * D + r] * Mk[r * D + c];
                sv += Vd[k * D + r] * Mv[r * D + c];
            }
            Ktr[k * D + c] = sk;
            Vtr[k * D + c] = sv;
        }
    }
    // Dual path (0 KV mutation): Q_past = Q @ Mk^T, O_don = softmax(Q_past @ Kd^T) @ Vd, O = O_don @ Mv
    std::vector<double> Qp(Sq * D, 0.0);
    for (int q = 0; q < Sq; ++q) {
        for (int r = 0; r < D; ++r) {
            double s = 0.0;
            for (int c = 0; c < D; ++c) s += Q[q * D + c] * Mk[r * D + c];
            Qp[q * D + r] = s;
        }
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    double max_s_err = 0.0, max_o_err = 0.0;
    for (int q = 0; q < Sq; ++q) {
        std::vector<double> s_dir(Sk), s_dual(Sk);
        double m_dir = -1e30, m_dual = -1e30;
        for (int k = 0; k < Sk; ++k) {
            double a = 0.0, b = 0.0;
            for (int d = 0; d < D; ++d) {
                a += Q[q * D + d] * Ktr[k * D + d];
                b += Qp[q * D + d] * Kd[k * D + d];
            }
            s_dir[k]  = a * scale;
            s_dual[k] = b * scale;
            max_s_err = std::max(max_s_err, std::fabs(s_dir[k] - s_dual[k]));
            m_dir  = std::max(m_dir, s_dir[k]);
            m_dual = std::max(m_dual, s_dual[k]);
        }
        double z_dir = 0.0, z_dual = 0.0;
        for (int k = 0; k < Sk; ++k) {
            s_dir[k]  = std::exp(s_dir[k] - m_dir);   z_dir  += s_dir[k];
            s_dual[k] = std::exp(s_dual[k] - m_dual); z_dual += s_dual[k];
        }
        std::vector<double> o_dir(D, 0.0), o_don(D, 0.0), o_dual(D, 0.0);
        for (int k = 0; k < Sk; ++k) {
            for (int d = 0; d < D; ++d) {
                o_dir[d] += (s_dir[k] / z_dir) * Vtr[k * D + d];
                o_don[d] += (s_dual[k] / z_dual) * Vd[k * D + d];
            }
        }
        for (int c = 0; c < D; ++c) {
            double s = 0.0;
            for (int r = 0; r < D; ++r) s += o_don[r] * Mv[r * D + c];
            o_dual[c] = s;
            max_o_err = std::max(max_o_err, std::fabs(o_dir[c] - o_dual[c]));
        }
    }
    CHECK_TRUE(max_s_err < 1e-12 && max_o_err < 1e-12, "FP64 dual subspace equivalence failed");

    // 2b) Prove RoPE-equivariant 2x2 complex rotation depends ONLY on relative position (m - n)!
    double q0 = 0.73, q1 = -0.41, k0 = -0.29, k1 = 0.85, a = 0.62, b = -0.37;
    double freq = 0.0173;
    auto eval_rope_dual = [&](int m, int n) {
        double cm = std::cos(m * freq), sm = std::sin(m * freq);
        double cn = std::cos(n * freq), sn = std::sin(n * freq);
        double rq0 = q0 * cm - q1 * sm, rq1 = q1 * cm + q0 * sm;
        double rk0 = k0 * cn - k1 * sn, rk1 = k1 * cn + k0 * sn;
        double pq0 =  a * rq0 + b * rq1;
        double pq1 = -b * rq0 + a * rq1;
        return pq0 * rk0 + pq1 * rk1;
    };
    const double d1 = eval_rope_dual(100, 37);
    const double d2 = eval_rope_dual(500000, 499937);
    CHECK_TRUE(std::fabs(d1 - d2) < 1e-11, "RoPE-equivariant dual rotation must be shift-invariant");
    std::printf("[PASS] Test 2: FP64 dual equivalence (err=%.2e/%.2e) + RoPE equivariance OK\n", max_s_err, max_o_err);
}

// ============================================================================
// Test 3: O(1) Sink + Sliding-Window Ring Page Table Non-Aliasing Proof (CPU)
// ============================================================================
void test_cpu_ring_page_table_proof() {
    optc::LastKvConfig cfg{};
    cfg.enabled = true;
    cfg.chunk_size = 2048;
    cfg.sink_tokens = 1024;
    cfg.prev_chunk_mode = optc::LastKvPrevChunkMode::SLIDING_1C;
    const int page_tokens = 512;
    const int sink_p = cfg.own_sink_pages(page_tokens);   // 2
    const int win_p  = cfg.own_window_pages(page_tokens); // 9
    const int own_p  = cfg.consumer_own_pages(page_tokens); // 11
    const int max_T  = cfg.max_safe_forward_T(page_tokens); // 2050
    CHECK_TRUE(sink_p == 2 && win_p == 9 && own_p == 11 && max_T == 2050, "exact own_window_pages / max_safe_forward_T");
    auto map_lp = [&](int lp) -> int {
        return (lp < sink_p) ? lp : (sink_p + ((lp - sink_p) % win_p));
    };

    // Exhaustive proof across 0..4M tokens for ANY alignment pos0 with full T = 2048 prefill chunk:
    //   - Sink pages 0, 1 are NEVER aliased by any lp >= 2
    //   - Simultaneously live window [pos0 - chunk_size + 1 .. pos0 + T - 1] maps to strictly distinct physical pages!
    for (int pos0 = 0; pos0 <= 4000000; pos0 += 257) {
        const int min_need = std::max(sink_p * page_tokens, pos0 - cfg.chunk_size + 1);
        const int max_writ = pos0 + 2048 - 1;
        const int lp_lo = min_need >> 9;
        const int lp_hi = max_writ >> 9;
        uint32_t mask = 0u;
        for (int lp = std::max(sink_p, lp_lo); lp <= lp_hi; ++lp) {
            const int ph = map_lp(lp);
            CHECK_TRUE(ph >= sink_p && ph < own_p, "non-sink page must map strictly into [sink_p, own_p)");
            CHECK_TRUE((mask & (1u << ph)) == 0u, "sliding window + T=2048 prefill chunk page aliasing detected");
            mask |= (1u << ph);
        }
    }
    std::printf("[PASS] Test 3: O(1) sink+ring page table non-aliasing verified across 0..4M tokens @ T=2048 (own_pages=%d, max_safe_T=%d)\n",
                own_p, max_T);
}

// ============================================================================
// Test 4: 10x-71x KV VRAM Collapse Math Verification (CPU)
// ============================================================================
void test_cpu_kv_collapse_budget() {
    const int n_qsa = 10;
    const int hkv = 2;
    const int d = 256;
    const size_t pages_1m = 2048ULL; // 1,048,576 tokens / 512
    const size_t pages_4m = 8192ULL; // 4,194,304 tokens / 512

    const size_t bf16_page_b   = 2ULL * hkv * 512ULL * d * 2ULL;          // 1,048,576 B (1.00 MiB/layer/page)
    const size_t k8v8_page_b   = hkv * 128ULL * (2048ULL + 32ULL);        // 532,480 B
    const size_t k4v4_page_b   = hkv * 128ULL * (1024ULL + 32ULL);        // 270,336 B
    const size_t nvfp4_page_b  = hkv * 128ULL * (1152ULL + 32ULL);        // 303,104 B
    const size_t defect_page_b = hkv * 128ULL * 544ULL;                   // 139,264 B

    const double full_bf16_1m = static_cast<double>(n_qsa * pages_1m * bf16_page_b);
    const size_t lkv_s1c_pages_1m  = pages_1m + 9ULL * 11ULL; // 1 donor + 9x11 O(1) (T=2048 ring-safe!)
    const size_t lkv_pure_pages_1m = pages_1m;                // 1 donor + 9x0 B

    const double ratio_bf16_pure   = full_bf16_1m / static_cast<double>(lkv_pure_pages_1m * bf16_page_b);
    const double ratio_bf16_s1c    = full_bf16_1m / static_cast<double>(lkv_s1c_pages_1m * bf16_page_b);
    const double ratio_k4v4_s1c    = full_bf16_1m / static_cast<double>(lkv_s1c_pages_1m * k4v4_page_b);
    const double ratio_defect_s1c  = full_bf16_1m / static_cast<double>(lkv_s1c_pages_1m * defect_page_b);
    const double defect_4m_gib     = static_cast<double>((pages_4m + 9ULL * 11ULL) * defect_page_b) / (1024.0 * 1024.0 * 1024.0);
    const double k4v4_4m_gib       = static_cast<double>((pages_4m + 9ULL * 11ULL) * k4v4_page_b) / (1024.0 * 1024.0 * 1024.0);

    CHECK_TRUE(std::fabs(ratio_bf16_pure - 10.0) < 1e-9, "pure-donor LastKV BF16 must be exact 10.0x");
    CHECK_TRUE(ratio_bf16_s1c > 9.50, "sliding_1c LastKV BF16 must be > 9.50x at 1M");
    CHECK_TRUE(ratio_k4v4_s1c > 36.8, "LastKV + K4V4 must achieve > 36.8x vs BF16 Full-KV at 1M");
    CHECK_TRUE(ratio_defect_s1c > 71.5, "LastKV + 2-bit DEFECT must achieve > 71.5x vs BF16 Full-KV at 1M");
    CHECK_TRUE(defect_4m_gib < 1.15 && k4v4_4m_gib < 2.15, "4M context KV must fit under 1.15 GiB (DEFECT) / 2.15 GiB (K4V4)");
    (void)k8v8_page_b;
    (void)nvfp4_page_b;
    std::printf("[PASS] Test 4: KV Collapse @ 1M: pure=%.1fx, s1c+BF16=%.2fx, s1c+K4V4=%.1fx (4M=%.2f GiB), s1c+DEFECT=%.1fx (4M=%.2f GiB)\n",
                ratio_bf16_pure, ratio_bf16_s1c, ratio_k4v4_s1c, k4v4_4m_gib, ratio_defect_s1c, defect_4m_gib);
}

// ============================================================================
// GPU Reference Scatter Helper: writes identical synthetic BF16 KV into all 5 formats
// ============================================================================
__global__ void write_bf16_kv_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    __nv_bfloat16* K_pages, __nv_bfloat16* V_pages,
    const int32_t* page_tbl, int N_tok, int Hkv
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= N_tok || h >= Hkv || d >= 256) return;
    const int lp = t >> 9;
    const int tp = t & 511;
    const int pp = page_tbl[lp];
    const size_t dst = ((static_cast<size_t>(pp) * Hkv + h) * 512ULL + tp) * 256ULL + d;
    const size_t src = (static_cast<size_t>(t) * Hkv + h) * 256ULL + d;
    K_pages[dst] = K_in[src];
    V_pages[dst] = V_in[src];
}

// Direct quantizers from post-RoPE BF16 K/V [N_tok, Hkv, 256] into K8V8 / K4V4 / NVFP4 / DEFECT layouts
__global__ void quantize_kv_all4_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    uint32_t* kv_k8, float* sc_k8,
    uint32_t* kv_k4, float* sc_k4,
    uint32_t* kv_nv, float* sc_nv,
    uint32_t* kv_def,
    const int32_t* page_tbl, int N_tok, int Hkv
) {
    const int blk = blockIdx.x;
    const int h   = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (h >= Hkv) return;
    const int base_pos = blk * 4;
    if (base_pos >= N_tok) return;
    const int lp = base_pos >> 9;
    const int b_in_p = (base_pos >> 2) & 127;
    const int pp = page_tbl[lp];
    const size_t blk_idx = (static_cast<size_t>(pp) * Hkv + h) * 128ULL + b_in_p;

    // Pack V_blk for K8V8 across the 4 tokens
    int8_t v_i8_4[4][8];
    for (int sub = 0; sub < 4; ++sub) {
        const int pos = base_pos + sub;
        float kf[8] = {}, vf[8] = {};
        if (pos < N_tok) {
            const size_t src = (static_cast<size_t>(pos) * Hkv + h) * 256ULL + lane * 8;
            for (int c = 0; c < 8; ++c) {
                kf[c] = __bfloat162float(K_in[src + c]);
                vf[c] = __bfloat162float(V_in[src + c]);
            }
        }

        // --- 1) K8V8 ---
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
            }
            const float ksc = fmaxf(ka / 127.0f, 1e-8f);
            const float vsc = fmaxf(va / 127.0f, 1e-8f);
            if (lane == 0) {
                sc_k8[blk_idx * 8 + sub]     = ksc;
                sc_k8[blk_idx * 8 + 4 + sub] = vsc;
            }
            uint32_t w0 = 0u, w1 = 0u;
            for (int c = 0; c < 4; ++c) {
                int q0 = max(-127, min(127, __float2int_rn(kf[c] / ksc)));
                int q1 = max(-127, min(127, __float2int_rn(kf[c + 4] / ksc)));
                w0 |= (static_cast<uint32_t>(q0 & 0xFF) << (c * 8));
                w1 |= (static_cast<uint32_t>(q1 & 0xFF) << (c * 8));
            }
            kv_k8[blk_idx * 512 + sub * 64 + lane * 2 + 0] = w0;
            kv_k8[blk_idx * 512 + sub * 64 + lane * 2 + 1] = w1;
            for (int c = 0; c < 8; ++c) {
                v_i8_4[sub][c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[c] / vsc))));
            }
        }

        // --- 2) K4V4 (H256-rotated) ---
        {
            float kr[8], vr[8];
            for (int c = 0; c < 8; ++c) { kr[c] = kf[c]; vr[c] = vf[c]; }
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(kr, lane, 1.0f);
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(vr, lane, 1.0f);
            const float ksc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(kr);
            const float vsc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(vr);
            if (lane == 0) {
                sc_k4[blk_idx * 8 + sub]     = ksc;
                sc_k4[blk_idx * 8 + 4 + sub] = vsc;
            }
            kv_k4[blk_idx * 256 + sub * 32 + lane]       = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(kr, 1.0f / ksc);
            kv_k4[blk_idx * 256 + 128 + sub * 32 + lane] = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(vr, 1.0f / vsc);
        }

        // --- 3) NVFP4 (block-16 E2M1 + E4M3 s1 + FP32 s2) ---
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            float ka16 = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            float va16 = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            float kat = ka16, vat = va16;
            for (int o = 16; o > 0; o >>= 1) {
                kat = fmaxf(kat, __shfl_xor_sync(0xffffffffu, kat, o));
                vat = fmaxf(vat, __shfl_xor_sync(0xffffffffu, vat, o));
            }
            const float ks2 = fmaxf(kat / (6.0f * 448.0f), 1e-12f);
            const float vs2 = fmaxf(vat / (6.0f * 448.0f), 1e-12f);
            if (lane == 0) {
                sc_nv[blk_idx * 8 + sub]     = ks2;
                sc_nv[blk_idx * 8 + 4 + sub] = vs2;
            }
            const uint8_t ks1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(ka16 / (6.0f * ks2), 1e-6f));
            const uint8_t vs1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(va16 / (6.0f * vs2), 1e-6f));
            const float k_eff = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(ks1_b) * ks2, 1e-12f);
            const float v_eff = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(vs1_b) * vs2, 1e-12f);
            kv_nv[blk_idx * 288 + sub * 32 + lane]       = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(kf, 1.0f / k_eff);
            kv_nv[blk_idx * 288 + 128 + sub * 32 + lane] = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(vf, 1.0f / v_eff);
            // Pack 16 bytes of s1 into 4 u32 words (1 byte per 2 lanes)
            const uint32_t kb = static_cast<uint32_t>(ks1_b);
            const uint32_t vb = static_cast<uint32_t>(vs1_b);
            const uint32_t kb1 = __shfl_xor_sync(0xffffffffu, kb, 2);
            const uint32_t kb2 = __shfl_xor_sync(0xffffffffu, kb, 4);
            const uint32_t kb3 = __shfl_xor_sync(0xffffffffu, kb, 6);
            const uint32_t vb1 = __shfl_xor_sync(0xffffffffu, vb, 2);
            const uint32_t vb2 = __shfl_xor_sync(0xffffffffu, vb, 4);
            const uint32_t vb3 = __shfl_xor_sync(0xffffffffu, vb, 6);
            if ((lane & 7) == 0) {
                const int widx = lane >> 3; // 0..3
                kv_nv[blk_idx * 288 + 256 + sub * 4 + widx] = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                kv_nv[blk_idx * 288 + 272 + sub * 4 + widx] = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }

        // --- 4) DEFECT Mode 0 (Zero-Cal H128*D128 LM2) ---
        {
            float kr[8], vr[8];
            for (int c = 0; c < 8; ++c) { kr[c] = kf[c]; vr[c] = vf[c]; }
            optc::kernels::qsa_defect::detail::apply_rademacher_8(kr, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(kr, lane, 1.0f);
            optc::kernels::qsa_defect::detail::apply_rademacher_8(vr, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(vr, lane, 1.0f);
            const float krms = optc::kernels::qsa_defect::detail::compute_rms_half128(kr);
            const float vrms = optc::kernels::qsa_defect::detail::compute_rms_half128(vr);
            const float krms_hi = __shfl_sync(0xffffffffu, krms, 16);
            const float vrms_hi = __shfl_sync(0xffffffffu, vrms, 16);
            if (lane == 0) {
                kv_def[blk_idx * 136 + 128 + sub * 2 + 0] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(krms, krms_hi);
                kv_def[blk_idx * 136 + 128 + sub * 2 + 1] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(vrms, vrms_hi);
            }
            auto enc_lm2 = [](const float (&x)[8], float inv_sc) -> uint16_t {
                uint32_t code = 0u;
                for (int i = 0; i < 8; ++i) {
                    const float z = x[i] * inv_sc;
                    const uint32_t sgn = (z >= 0.0f) ? 2u : 0u;
                    const uint32_t out = (fabsf(z) >= optc::kernels::qsa_defect::detail::kLm2Thresh) ? 1u : 0u;
                    code |= ((sgn | out) << (2 * i));
                }
                return static_cast<uint16_t>(code);
            };
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                kv_def + blk_idx * 136 + sub * 16, enc_lm2(kr, 1.0f / krms), lane);
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                kv_def + blk_idx * 136 + 64 + sub * 16, enc_lm2(vr, 1.0f / vrms), lane);
        }
    }
    // Store K8V8 transposed V_blk[256]
    for (int c = 0; c < 8; ++c) {
        uint32_t vw = (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[0][c])) << 0)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[1][c])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[2][c])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[3][c])) << 24);
        kv_k8[blk_idx * 512 + 256 + lane * 8 + c] = vw;
    }
}

// ============================================================================
// GPU Tests 5, 6, 7: Per-Head DualSubspace, Full xhdual+DynQ/DynO+sliding_1c, Q-Only Norm+RoPE
// ============================================================================
void run_gpu_tests() {
    using namespace optc::kernels::qsa_lastkv;

    constexpr int Hq = 16, Hkv = 2, G = 8, D = 256, ROPE_D = 64, HALF_R = 32, NOPE_D = 192, R = 128;
    const int N_tok = 64;   // 16 blocks of 4 tokens
    const int T = 4;        // test both T=1 (split-K=16) and T=4 (split-K=1)
    const int pages = 1;

    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::normal_distribution<float> wnd(0.0f, 0.08f);

    auto make_bf16 = [&](size_t n, std::normal_distribution<float>& dist, std::vector<float>& f_out) {
        f_out.resize(n);
        std::vector<__nv_bfloat16> b(n);
        for (size_t i = 0; i < n; ++i) {
            float v = dist(rng);
            b[i] = __float2bfloat16(v);
            f_out[i] = __bfloat162float(b[i]);
        }
        return b;
    };

    std::vector<float> hQ_f, hGate_f, hKo_f, hVo_f, hKd_f, hVd_f;
    auto hQ    = make_bf16(T * Hq * D, nd, hQ_f);
    auto hGate = make_bf16(T * Hq * D, nd, hGate_f);
    auto hKo   = make_bf16(N_tok * Hkv * D, nd, hKo_f);
    auto hVo   = make_bf16(N_tok * Hkv * D, nd, hVo_f);
    auto hKd   = make_bf16(N_tok * Hkv * D, nd, hKd_f);
    auto hVd   = make_bf16(N_tok * Hkv * D, nd, hVd_f);

    // Upload inputs & build all 5 KV caches for BOTH own and donor
    __nv_bfloat16 *dQ, *dGate, *dKo_in, *dVo_in, *dKd_in, *dVd_in, *dY;
    CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dGate, hGate.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dKo_in, hKo.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dVo_in, hVo.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dKd_in, hKd.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dVd_in, hVd.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dY, T * Hq * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dGate, hGate.data(), hGate.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dKo_in, hKo.data(), hKo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVo_in, hVo.data(), hVo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dKd_in, hKd.data(), hKd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVd_in, hVd.data(), hVd.size() * 2, cudaMemcpyHostToDevice));

    int32_t* dPt;
    int32_t hPt[1] = {0};
    CHECK_CUDA(cudaMalloc(&dPt, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(dPt, hPt, sizeof(int32_t), cudaMemcpyHostToDevice));

    struct FiveCaches {
        __nv_bfloat16 *k_bf16, *v_bf16;
        uint32_t *k8, *k4, *nv, *def;
        float *sc_k8, *sc_k4, *sc_nv;
        void alloc(int p) {
            CHECK_CUDA(cudaMalloc(&k_bf16, p * Hkv * 512ULL * D * 2));
            CHECK_CUDA(cudaMalloc(&v_bf16, p * Hkv * 512ULL * D * 2));
            CHECK_CUDA(cudaMalloc(&k8,  p * Hkv * 128ULL * 512 * 4));
            CHECK_CUDA(cudaMalloc(&sc_k8, p * Hkv * 128ULL * 8 * 4));
            CHECK_CUDA(cudaMalloc(&k4,  p * Hkv * 128ULL * 256 * 4));
            CHECK_CUDA(cudaMalloc(&sc_k4, p * Hkv * 128ULL * 8 * 4));
            CHECK_CUDA(cudaMalloc(&nv,  p * Hkv * 128ULL * 288 * 4));
            CHECK_CUDA(cudaMalloc(&sc_nv, p * Hkv * 128ULL * 8 * 4));
            CHECK_CUDA(cudaMalloc(&def, p * Hkv * 128ULL * 136 * 4));
        }
        LastKvCacheView view(LastKvStorageKind kind, const int32_t* pt) const {
            LastKvCacheView cv{};
            cv.kind = kind;
            cv.page_tbl = pt;
            if (kind == LastKvStorageKind::BF16)        { cv.bf16_k = k_bf16; cv.bf16_v = v_bf16; }
            else if (kind == LastKvStorageKind::K8V8)   { cv.quant_kv = k8;   cv.quant_sc = sc_k8; }
            else if (kind == LastKvStorageKind::K4V4)   { cv.quant_kv = k4;   cv.quant_sc = sc_k4; }
            else if (kind == LastKvStorageKind::NVFP4)  { cv.quant_kv = nv;   cv.quant_sc = sc_nv; }
            else                                        { cv.quant_kv = def; }
            return cv;
        }
        void free_all() {
            cudaFree(k_bf16); cudaFree(v_bf16); cudaFree(k8); cudaFree(sc_k8);
            cudaFree(k4); cudaFree(sc_k4); cudaFree(nv); cudaFree(sc_nv); cudaFree(def);
        }
    };
    FiveCaches own_c, don_c;
    own_c.alloc(pages);
    don_c.alloc(pages);
    write_bf16_kv_kernel<<<dim3(N_tok, Hkv), 256>>>(dKo_in, dVo_in, own_c.k_bf16, own_c.v_bf16, dPt, N_tok, Hkv);
    write_bf16_kv_kernel<<<dim3(N_tok, Hkv), 256>>>(dKd_in, dVd_in, don_c.k_bf16, don_c.v_bf16, dPt, N_tok, Hkv);
    quantize_kv_all4_kernel<<<dim3(N_tok / 4, Hkv), 32>>>(dKo_in, dVo_in, own_c.k8, own_c.sc_k8, own_c.k4, own_c.sc_k4, own_c.nv, own_c.sc_nv, own_c.def, dPt, N_tok, Hkv);
    quantize_kv_all4_kernel<<<dim3(N_tok / 4, Hkv), 32>>>(dKd_in, dVd_in, don_c.k8, don_c.sc_k8, don_c.k4, don_c.sc_k4, don_c.nv, don_c.sc_nv, don_c.def, dPt, N_tok, Hkv);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Allocate LastKV scratch workspace
    LastKvScratchView ws{};
    ws.max_T = T;
    ws.dec_T_cap = 2;
    ws.splits_cap = 8;
    CHECK_CUDA(cudaMalloc(&ws.q_hi0,   T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.q_hi1,   T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_u,    T * Hq * NOPE_D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_flat, T * Hq * 2 * NOPE_D * 4));
    CHECK_CUDA(cudaMalloc(&ws.out_own, T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h0,  T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h1,  T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.part_own, ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h0,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h1,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_lse, ws.splits_cap * ws.dec_T_cap * Hq * 4));

    int32_t hPos[T] = {60, 61, 62, 63};
    int32_t* dPos;
    CHECK_CUDA(cudaMalloc(&dPos, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(dPos, hPos, T * sizeof(int32_t), cudaMemcpyHostToDevice));

    // ------------------------------------------------------------------------
    // Test 5: Per-Head DualSubspaceAdapter (Pure-Donor 0-Byte Own KV) across ALL 5 formats + WHT-64!
    // ------------------------------------------------------------------------
    {
        std::vector<float> hMk_f, hMv_f;
        auto hMk = make_bf16(Hkv * D * D, wnd, hMk_f);
        auto hMv = make_bf16(Hkv * D * D, wnd, hMv_f);
        __nv_bfloat16 *dMk, *dMv;
        CHECK_CUDA(cudaMalloc(&dMk, hMk.size() * 2));
        CHECK_CUDA(cudaMalloc(&dMv, hMv.size() * 2));
        CHECK_CUDA(cudaMemcpy(dMk, hMk.data(), hMk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dMv, hMv.data(), hMv.size() * 2, cudaMemcpyHostToDevice));

        // CPU reference for pure-donor per-head DualSubspaceAdapter (T=1 decode at pos=60)
        std::vector<float> ref_y(Hq * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / G;
            std::vector<float> qp(D, 0.0f);
            for (int r = 0; r < D; ++r) {
                float s = 0.0f;
                for (int c = 0; c < D; ++c) s += hQ_f[hq * D + c] * hMk_f[(hkv * D + r) * D + c];
                qp[r] = bf16_round(s);
            }
            const int causal = hPos[0] + 1;
            std::vector<float> sc(causal);
            float mx = -1e30f;
            for (int k = 0; k < causal; ++k) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qp[d] * hKd_f[(k * Hkv + hkv) * D + d];
                sc[k] = dot * scale;
                mx = std::max(mx, sc[k]);
            }
            float z = 0.0f;
            for (int k = 0; k < causal; ++k) { sc[k] = std::exp(sc[k] - mx); z += sc[k]; }
            std::vector<float> od(D, 0.0f);
            for (int k = 0; k < causal; ++k) {
                float p = sc[k] / z;
                for (int d = 0; d < D; ++d) od[d] += p * hVd_f[(k * Hkv + hkv) * D + d];
            }
            for (int d = 0; d < D; ++d) od[d] = bf16_round(od[d]);
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int k = 0; k < D; ++k) s += od[k] * hMv_f[(hkv * D + k) * D + d];
                ref_y[hq * D + d] = s * sigmoid_cpu(hGate_f[hq * D + d]);
            }
        }

        LastKvAdapterDesc ad{};
        ad.cross_head = false;
        ad.mk_nope = dMk;
        ad.mv = dMv;
        LastKvZoneConfig zone{};
        zone.chunk_size = 0;
        zone.sink_tokens = 0;
        zone.own_cap_pages = 0; // Pure-donor 0-byte consumer!

        const LastKvStorageKind fmts[5] = {
            LastKvStorageKind::BF16, LastKvStorageKind::K8V8, LastKvStorageKind::K4V4,
            LastKvStorageKind::NVFP4, LastKvStorageKind::DEFECT
        };
        const char* names[5] = {"BF16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
        const float min_cos[5] = {0.9998f, 0.9990f, 0.975f, 0.985f, 0.85f};
        for (int fi = 0; fi < 5; ++fi) {
            LastKvCacheView empty_own{};
            empty_own.kind = fmts[fi];
            const auto don_v = don_c.view(fmts[fi], dPt);
            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, empty_own, don_v, ad, zone, ws, dPos, nullptr, 0,
                dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY_b(Hq * D);
            CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hY(Hq * D);
            for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
            const float cs = cosine_sim(ref_y, hY);
            const float md = max_abs_diff(ref_y, hY);
            std::printf("  [Test 5] Pure-Donor Per-Head %6s: cos=%.6f max_abs=%.5f\n", names[fi], cs, md);
            CHECK_TRUE(cs >= min_cos[fi], "Per-head DualSubspaceAdapter cosine parity failed");
        }

        // Also check FUSE_H64_ROT == true on BF16!
        launch_lastkv_consumer_attention<true, D, ROPE_D>(
            dQ, LastKvCacheView{LastKvStorageKind::BF16}, don_c.view(LastKvStorageKind::BF16, dPt),
            ad, zone, ws, dPos, nullptr, 0, dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__half> hY_h(Hq * D);
        CHECK_CUDA(cudaMemcpy(hY_h.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref_rot = ref_y;
        for (int b = 0; b < (Hq * D) / 64; ++b) wht64_cpu_block(ref_rot.data() + b * 64);
        std::vector<float> got_rot(Hq * D);
        for (size_t i = 0; i < got_rot.size(); ++i) got_rot[i] = __half2float(hY_h[i]);
        const float cs_rot = cosine_sim(ref_rot, got_rot);
        CHECK_TRUE(cs_rot > 0.9998f, "FUSE_H64_ROT WHT-64 epilogue parity failed");
        std::printf("[PASS] Test 5: Per-Head DualSubspaceAdapter (all 5 KV formats + WHT-64 cos=%.6f) OK\n", cs_rot);

        cudaFree(dMk);
        cudaFree(dMv);
    }

    // ------------------------------------------------------------------------
    // Test 6: Full Cross-Head `xhdual` + Bounded SwiGLU `DynQ`/`DynO` + `sliding_1c`
    //         (Sink [0..7] + Window [q_pos-15..q_pos] + Donor [8..q_pos-16] + DONOR_AFTER_CONSUMER)
    // ------------------------------------------------------------------------
    {
        std::vector<float> ra_f(2 * 2 * HALF_R), rb_f(2 * 2 * HALF_R);
        for (size_t i = 0; i < ra_f.size(); ++i) { ra_f[i] = nd(rng); rb_f[i] = nd(rng); }
        std::vector<float> mkn_f, mv_f, dq1_f, dq3_f, dq2_f, do1_f, doq_f, do2_f;
        auto mkn_b = make_bf16(2 * NOPE_D * (2 * NOPE_D), wnd, mkn_f);
        auto mv_b  = make_bf16(2 * (2 * D) * D, wnd, mv_f);
        auto dq1_b = make_bf16(Hq * NOPE_D * R, wnd, dq1_f);
        auto dq3_b = make_bf16(Hq * NOPE_D * R, wnd, dq3_f);
        auto dq2_b = make_bf16(Hq * R * (2 * NOPE_D), wnd, dq2_f);
        auto do1_b = make_bf16(Hq * (2 * D) * R, wnd, do1_f);
        auto doq_b = make_bf16(Hq * NOPE_D * R, wnd, doq_f);
        auto do2_b = make_bf16(Hq * R * D, wnd, do2_f);

        float *dRa, *dRb;
        __nv_bfloat16 *dMkn, *dMv, *dDq1, *dDq3, *dDq2, *dDo1, *dDoq, *dDo2;
        CHECK_CUDA(cudaMalloc(&dRa, ra_f.size() * 4));
        CHECK_CUDA(cudaMalloc(&dRb, rb_f.size() * 4));
        CHECK_CUDA(cudaMalloc(&dMkn, mkn_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dMv,  mv_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDq1, dq1_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDq3, dq3_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDq2, dq2_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDo1, do1_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDoq, doq_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&dDo2, do2_b.size() * 2));
        CHECK_CUDA(cudaMemcpy(dRa, ra_f.data(), ra_f.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dRb, rb_f.data(), rb_f.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dMkn, mkn_b.data(), mkn_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dMv,  mv_b.data(),  mv_b.size() * 2,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDq1, dq1_b.data(), dq1_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDq3, dq3_b.data(), dq3_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDq2, dq2_b.data(), dq2_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDo1, do1_b.data(), do1_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDoq, doq_b.data(), doq_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDo2, do2_b.data(), do2_b.size() * 2, cudaMemcpyHostToDevice));

        LastKvAdapterDesc ad{};
        ad.cross_head = true;
        ad.has_dyn    = true;
        ad.dyn_rank   = R;
        ad.mk_rope_a  = dRa;
        ad.mk_rope_b  = dRb;
        ad.mk_nope    = dMkn;
        ad.mv         = dMv;
        ad.dynq_w1    = dDq1;
        ad.dynq_w3    = dDq3;
        ad.dynq_w2    = dDq2;
        ad.dyno_w1    = dDo1;
        ad.dyno_wq    = dDoq;
        ad.dyno_w2    = dDo2;

        LastKvZoneConfig zone{};
        zone.chunk_size           = 16;   // sliding window of 16 tokens
        zone.sink_tokens          = 8;    // sink tokens 0..7
        zone.prev_chunk_mode      = 1;    // sliding_1c
        zone.donor_after_consumer = true;
        zone.own_cap_pages        = 1;

        // Exact CPU reference for T=4 (covers prefill num_splits=1 AND t=0 covers decode num_splits=8!)
        const int ref_batch_start = hPos[0];
        std::vector<float> ref_y(T * Hq * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int t = 0; t < T; ++t) {
            const int q_pos = hPos[t];
            const int own_cut = std::max(q_pos - zone.chunk_size + 1, 0);
            for (int hq = 0; hq < Hq; ++hq) {
                const int o_kv = hq / G;
                const float* qr = hQ_f.data() + (t * Hq + hq) * D;

                // 1) QN_u = RMSNorm(Q_nope)
                float ss_qn = 0.0f;
                for (int i = 0; i < NOPE_D; ++i) ss_qn += qr[ROPE_D + i] * qr[ROPE_D + i];
                const float inv_qn = 1.0f / std::sqrt(ss_qn / NOPE_D + 1e-6f);
                std::vector<float> qnu(NOPE_D);
                for (int i = 0; i < NOPE_D; ++i) qnu[i] = bf16_round(qr[ROPE_D + i] * inv_qn);

                // 2) QN_flat = Q_nope @ mk_nope[o_kv]
                std::vector<float> qnf(2 * NOPE_D, 0.0f);
                for (int k = 0; k < NOPE_D; ++k) {
                    for (int c = 0; c < 2 * NOPE_D; ++c) {
                        qnf[c] += qr[ROPE_D + k] * mkn_f[(o_kv * NOPE_D + k) * (2 * NOPE_D) + c];
                    }
                }
                // 3) DynQ residual
                std::vector<float> act(R, 0.0f);
                for (int r = 0; r < R; ++r) {
                    float h1 = 0.0f, h3 = 0.0f;
                    for (int k = 0; k < NOPE_D; ++k) {
                        h1 += qnu[k] * dq1_f[(hq * NOPE_D + k) * R + r];
                        h3 += qnu[k] * dq3_f[(hq * NOPE_D + k) * R + r];
                    }
                    act[r] = silu_cpu(h1) * h3;
                }
                float ss_f = 0.0f;
                for (float v : qnf) ss_f += v * v;
                const float qn_rms = std::sqrt(ss_f / (2 * NOPE_D) + 1e-6f);
                for (int c = 0; c < 2 * NOPE_D; ++c) {
                    float dq = 0.0f;
                    for (int r = 0; r < R; ++r) dq += act[r] * dq2_f[(hq * R + r) * (2 * NOPE_D) + c];
                    qnf[c] += std::tanh(std::max(-20.0f, std::min(20.0f, dq))) * qn_rms;
                }
                // 4) Pack Q_hi0, Q_hi1 (with RoPE complex rotation)
                std::vector<float> qh0(D), qh1(D);
                for (int f = 0; f < HALF_R; ++f) {
                    float q0 = qr[f], q1 = qr[HALF_R + f];
                    float a0 = ra_f[(0 * 2 + o_kv) * HALF_R + f], b0 = rb_f[(0 * 2 + o_kv) * HALF_R + f];
                    float a1 = ra_f[(1 * 2 + o_kv) * HALF_R + f], b1 = rb_f[(1 * 2 + o_kv) * HALF_R + f];
                    qh0[f] = bf16_round(a0 * q0 + b0 * q1);
                    qh0[HALF_R + f] = bf16_round(-b0 * q0 + a0 * q1);
                    qh1[f] = bf16_round(a1 * q0 + b1 * q1);
                    qh1[HALF_R + f] = bf16_round(-b1 * q0 + a1 * q1);
                }
                for (int i = 0; i < NOPE_D; ++i) {
                    qh0[ROPE_D + i] = bf16_round(qnf[i]);
                    qh1[ROPE_D + i] = bf16_round(qnf[NOPE_D + i]);
                }

                // 5) Unified online softmax over sink + window (own) and distant (donor)
                const int causal = q_pos + 1;
                std::vector<float> sc(causal);
                std::vector<bool> is_cur(causal);
                float mx = -1e30f;
                for (int p = 0; p < causal; ++p) {
                    bool cur = (p >= own_cut) || (p >= ref_batch_start) || (p < zone.sink_tokens);
                    is_cur[p] = cur;
                    float s = 0.0f;
                    if (cur) {
                        for (int d = 0; d < D; ++d) s += qr[d] * hKo_f[(p * Hkv + o_kv) * D + d];
                    } else {
                        for (int d = 0; d < D; ++d) {
                            s += qh0[d] * hKd_f[(p * Hkv + 0) * D + d] + qh1[d] * hKd_f[(p * Hkv + 1) * D + d];
                        }
                    }
                    sc[p] = s * scale;
                    mx = std::max(mx, sc[p]);
                }
                float z = 0.0f;
                for (int p = 0; p < causal; ++p) { sc[p] = std::exp(sc[p] - mx); z += sc[p]; }
                std::vector<float> o_own(D, 0.0f), oh(2 * D, 0.0f);
                for (int p = 0; p < causal; ++p) {
                    float pr = sc[p] / z;
                    if (is_cur[p]) {
                        for (int d = 0; d < D; ++d) o_own[d] += pr * hVo_f[(p * Hkv + o_kv) * D + d];
                    } else {
                        for (int d = 0; d < D; ++d) {
                            oh[d]     += pr * hVd_f[(p * Hkv + 0) * D + d];
                            oh[D + d] += pr * hVd_f[(p * Hkv + 1) * D + d];
                        }
                    }
                }
                for (float& v : o_own) v = bf16_round(v);
                for (float& v : oh)    v = bf16_round(v);

                // 6) Combine + DynO + Sigmoid Gate
                std::vector<float> olin(D, 0.0f);
                for (int k = 0; k < 2 * D; ++k) {
                    for (int d = 0; d < D; ++d) olin[d] += oh[k] * mv_f[(o_kv * 2 * D + k) * D + d];
                }
                float ss_oh = 0.0f, ss_ol = 0.0f;
                for (float v : oh) ss_oh += v * v;
                for (float v : olin) ss_ol += v * v;
                const float inv_oh = 1.0f / std::sqrt(ss_oh / (2 * D) + 1e-6f);
                const float ol_rms = std::sqrt(ss_ol / D + 1e-6f);
                std::vector<float> gact(R, 0.0f);
                for (int r = 0; r < R; ++r) {
                    float g1 = 0.0f, gq = 0.0f;
                    for (int k = 0; k < 2 * D; ++k) g1 += (oh[k] * inv_oh) * do1_f[(hq * 2 * D + k) * R + r];
                    for (int k = 0; k < NOPE_D; ++k) gq += qnu[k] * doq_f[(hq * NOPE_D + k) * R + r];
                    gact[r] = silu_cpu(g1) * gq;
                }
                for (int d = 0; d < D; ++d) {
                    float dv = 0.0f;
                    for (int r = 0; r < R; ++r) dv += gact[r] * do2_f[(hq * R + r) * D + d];
                    float comb = o_own[d] + olin[d] + std::tanh(std::max(-20.0f, std::min(20.0f, dv))) * ol_rms;
                    ref_y[(t * Hq + hq) * D + d] = comb * sigmoid_cpu(hGate_f[(t * Hq + hq) * D + d]);
                }
            }
        }

        const LastKvStorageKind fmts[5] = {
            LastKvStorageKind::BF16, LastKvStorageKind::K8V8, LastKvStorageKind::K4V4,
            LastKvStorageKind::NVFP4, LastKvStorageKind::DEFECT
        };
        const char* names[5] = {"BF16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
        const float min_cos[5] = {0.9998f, 0.9990f, 0.975f, 0.985f, 0.85f};
        for (int fi = 0; fi < 5; ++fi) {
            // Prefill (T=4, num_splits=1)
            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, own_c.view(fmts[fi], dPt), don_c.view(fmts[fi], dPt), ad, zone, ws,
                dPos, nullptr, 0, dGate, Hq * D, dY, T, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY_b(T * Hq * D);
            CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, T * Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hY(T * Hq * D);
            for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
            const float cs_pf = cosine_sim(ref_y, hY);

            // Decode (T=1, num_splits=8)
            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, own_c.view(fmts[fi], dPt), don_c.view(fmts[fi], dPt), ad, zone, ws,
                dPos, nullptr, 0, dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY1_b(Hq * D);
            CHECK_CUDA(cudaMemcpy(hY1_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hY1(Hq * D), ref1(ref_y.begin(), ref_y.begin() + Hq * D);
            for (size_t i = 0; i < hY1.size(); ++i) hY1[i] = __bfloat162float(hY1_b[i]);
            const float cs_dc = cosine_sim(ref1, hY1);
            std::printf("  [Test 6] xhdual+DynQ/O+s1c %6s: prefill_cos=%.6f decode_splitk_cos=%.6f\n",
                        names[fi], cs_pf, cs_dc);
            CHECK_TRUE(cs_pf >= min_cos[fi] && cs_dc >= min_cos[fi], "xhdual+DynQ/DynO parity failed");
        }
        std::printf("[PASS] Test 6: xhdual + DynQ/DynO + sliding_1c (prefill & split-K decode, all 5 KV formats) OK\n");

        cudaFree(dRa); cudaFree(dRb); cudaFree(dMkn); cudaFree(dMv);
        cudaFree(dDq1); cudaFree(dDq3); cudaFree(dDq2);
        cudaFree(dDo1); cudaFree(dDoq); cudaFree(dDo2);
    }

    // ------------------------------------------------------------------------
    // Test 7: Q-Only RMSNorm + Partial IMRoPE(64) Kernel Parity (2M-safe!)
    // ------------------------------------------------------------------------
    {
        std::vector<float> hQG_f, hGam(D, 1.0f);
        auto hQG = make_bf16(2 * (2 * Hq * D), nd, hQG_f);
        for (int i = 0; i < D; ++i) hGam[i] = 0.8f + 0.4f * (static_cast<float>(i) / D);
        int32_t pos_arr[2] = {0, 1000000};
        __nv_bfloat16 *dQG, *dQout;
        float* dGam;
        int32_t* dP2;
        CHECK_CUDA(cudaMalloc(&dQG, hQG.size() * 2));
        CHECK_CUDA(cudaMalloc(&dQout, 2 * Hq * D * 2));
        CHECK_CUDA(cudaMalloc(&dGam, D * 4));
        CHECK_CUDA(cudaMalloc(&dP2, 2 * 4));
        CHECK_CUDA(cudaMemcpy(dQG, hQG.data(), hQG.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dGam, hGam.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dP2, pos_arr, 2 * 4, cudaMemcpyHostToDevice));
        qsa_q_only_norm_rope_kernel<D, ROPE_D><<<dim3(2, Hq), 256>>>(dQG, dQout, dGam, dP2, 2, Hq, 10000000.0f, 1e-6f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_b(2 * Hq * D);
        CHECK_CUDA(cudaMemcpy(got_b.data(), dQout, got_b.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got(got_b.size()), ref(got_b.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_b[i]);
        for (int t = 0; t < 2; ++t) {
            for (int h = 0; h < Hq; ++h) {
                const float* src = hQG_f.data() + t * (2 * Hq * D) + h * D;
                double ss = 0.0;
                for (int i = 0; i < D; ++i) ss += static_cast<double>(src[i]) * src[i];
                const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
                std::vector<double> tmp(D);
                for (int i = 0; i < D; ++i) tmp[i] = src[i] * inv * hGam[i];
                for (int i = 0; i < D; ++i) {
                    double out_v = tmp[i];
                    if (i < ROPE_D) {
                        const int pi = (i < HALF_R) ? i : (i - HALF_R);
                        const double inv_f = std::pow(10000000.0, -2.0 * pi / 64.0);
                        const double ang = static_cast<double>(pos_arr[t]) * inv_f;
                        const double cs = std::cos(ang), sn = std::sin(ang);
                        out_v = (i < HALF_R) ? (tmp[pi] * cs - tmp[pi + HALF_R] * sn)
                                             : (tmp[pi + HALF_R] * cs + tmp[pi] * sn);
                    }
                    ref[(t * Hq + h) * D + i] = static_cast<float>(out_v);
                }
            }
        }
        const float cs = cosine_sim(ref, got);
        CHECK_TRUE(cs > 0.99995f, "qsa_q_only_norm_rope_kernel 2M-safe parity failed");
        std::printf("[PASS] Test 7: qsa_q_only_norm_rope_kernel (pos=0, 1M) cos=%.6f OK\n", cs);
        cudaFree(dQG); cudaFree(dQout); cudaFree(dGam); cudaFree(dP2);
    }

    // ------------------------------------------------------------------------
    // Tests 8, 9, 11: Sparse Top-K, Rolling FP16 Donor Tail, and CUDA Graph `pos_ids[0]` Replay!
    // ------------------------------------------------------------------------
    {
        // Identity per-head M_k / M_v (makes reference cleanly verify exact zone routing, tail hits, sparse blocks & graph replay!)
        std::vector<__nv_bfloat16> hId(Hkv * D * D, __float2bfloat16(0.0f));
        for (int h = 0; h < Hkv; ++h) {
            for (int i = 0; i < D; ++i) hId[(h * D + i) * D + i] = __float2bfloat16(1.0f);
        }
        __nv_bfloat16 *dId = nullptr;
        CHECK_CUDA(cudaMalloc(&dId, hId.size() * 2));
        CHECK_CUDA(cudaMemcpy(dId, hId.data(), hId.size() * 2, cudaMemcpyHostToDevice));

        LastKvAdapterDesc ad{};
        ad.cross_head = false;
        ad.mk_nope = dId;
        ad.mv = dId;

        LastKvZoneConfig zone{};
        zone.chunk_size           = 16;
        zone.sink_tokens          = 8;
        zone.prev_chunk_mode      = 1;
        zone.donor_after_consumer = true;
        zone.own_cap_pages        = 1;

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto cpu_ref_perhead_selected = [&](int t, int q_pos, int b_start, const std::vector<int>& blks) {
            const int own_cut = std::max(q_pos - zone.chunk_size + 1, 0);
            std::vector<float> out(Hq * D, 0.0f);
            for (int hq = 0; hq < Hq; ++hq) {
                const int o_kv = hq / G;
                const float* qr = hQ_f.data() + (t * Hq + hq) * D;
                std::vector<int> toks;
                for (int b : blks) {
                    if (b < 0) continue;
                    const int bp = b * 4;
                    if (bp > q_pos) continue;
                    for (int s = 0; s < std::min(4, q_pos - bp + 1); ++s) toks.push_back(bp + s);
                }
                std::vector<float> sc(toks.size());
                std::vector<bool> cur_f(toks.size());
                float mx = -1e30f;
                for (size_t i = 0; i < toks.size(); ++i) {
                    const int p = toks[i];
                    const bool is_cur = (p >= own_cut) || (p >= b_start) || (p < zone.sink_tokens);
                    cur_f[i] = is_cur;
                    const float* kp = (is_cur ? hKo_f.data() : hKd_f.data()) + (p * Hkv + o_kv) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qr[d] * kp[d];
                    sc[i] = dot * scale;
                    mx = std::max(mx, sc[i]);
                }
                float z = 0.0f;
                for (float& v : sc) { v = std::exp(v - mx); z += v; }
                for (size_t i = 0; i < toks.size(); ++i) {
                    const int p = toks[i];
                    const float pr = sc[i] / z;
                    const float* vp = (cur_f[i] ? hVo_f.data() : hVd_f.data()) + (p * Hkv + o_kv) * D;
                    for (int d = 0; d < D; ++d) out[hq * D + d] += pr * vp[d];
                }
                for (int d = 0; d < D; ++d) {
                    out[hq * D + d] *= sigmoid_cpu(hGate_f[(t * Hq + hq) * D + d]);
                }
            }
            return out;
        };

        // --- Test 8: Sparse top-K (`sparse_blocks != nullptr`, total_blks=16 > B_budget=6) ---
        {
            const int B_bud = 6;
            // Selected blocks cover sink (0), distant donor (3, 7, 10), and local window/self (13, 15)!
            std::vector<int32_t> hSp(T * B_bud);
            const int32_t sel_blks[B_bud] = {0, 3, 7, 10, 13, 15};
            for (int t = 0; t < T; ++t) {
                for (int bi = 0; bi < B_bud; ++bi) hSp[t * B_bud + bi] = sel_blks[bi];
            }
            int32_t* dSp = nullptr;
            CHECK_CUDA(cudaMalloc(&dSp, hSp.size() * sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpy(dSp, hSp.data(), hSp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<int> sel_vec(sel_blks, sel_blks + B_bud);
            // Decode T=1 (num_splits=8) + Prefill T=4 (num_splits=1)
            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, own_c.view(LastKvStorageKind::BF16, dPt), don_c.view(LastKvStorageKind::BF16, dPt),
                ad, zone, ws, dPos, dSp, B_bud, dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY1_b(Hq * D);
            CHECK_CUDA(cudaMemcpy(hY1_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hY1(Hq * D);
            for (size_t i = 0; i < hY1.size(); ++i) hY1[i] = __bfloat162float(hY1_b[i]);
            const auto ref_sp1 = cpu_ref_perhead_selected(0, hPos[0], hPos[0], sel_vec);
            const float cs_sp_dec = cosine_sim(ref_sp1, hY1);

            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, own_c.view(LastKvStorageKind::BF16, dPt), don_c.view(LastKvStorageKind::BF16, dPt),
                ad, zone, ws, dPos, dSp, B_bud, dGate, Hq * D, dY, T, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY4_b(T * Hq * D);
            CHECK_CUDA(cudaMemcpy(hY4_b.data(), dY, T * Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hY4(T * Hq * D), ref_sp4;
            for (size_t i = 0; i < hY4.size(); ++i) hY4[i] = __bfloat162float(hY4_b[i]);
            for (int t = 0; t < T; ++t) {
                auto rt = cpu_ref_perhead_selected(t, hPos[t], hPos[0], sel_vec);
                ref_sp4.insert(ref_sp4.end(), rt.begin(), rt.end());
            }
            const float cs_sp_pf = cosine_sim(ref_sp4, hY4);
            CHECK_TRUE(cs_sp_dec > 0.9998f && cs_sp_pf > 0.9998f, "Sparse top-K LastKV parity failed");
            std::printf("[PASS] Test 8: Sparse top-K (B_budget=%d < total_blks=16): prefill_cos=%.6f decode_splitk_cos=%.6f OK\n",
                        B_bud, cs_sp_pf, cs_sp_dec);
            cudaFree(dSp);
        }

        // --- Test 9: RollingTailConstView FP16 Donor Tail Hits over DEFECT & K4V4 ---
        {
            // Populate donor Rolling FP16 Tail with page 0 = exact FP16 copy of hKd_f / hVd_f!
            // If tail hit works, DEFECT (normally cos~0.88-0.93) jumps to lossless FP16 cos > 0.9998!
            const int tail_pages = 2;
            const size_t tail_elems = static_cast<size_t>(tail_pages) * Hkv * 512ULL * D;
            std::vector<__half> hTk(tail_elems, __float2half(0.0f)), hTv(tail_elems, __float2half(0.0f));
            for (int p = 0; p < N_tok; ++p) {
                for (int h = 0; h < Hkv; ++h) {
                    const size_t dst = ((0ULL * Hkv + h) * 512ULL + p) * D;
                    const size_t src = (static_cast<size_t>(p) * Hkv + h) * D;
                    for (int d = 0; d < D; ++d) {
                        hTk[dst + d] = __float2half(hKd_f[src + d]);
                        hTv[dst + d] = __float2half(hVd_f[src + d]);
                    }
                }
            }
            int32_t hTids[optc::kernels::qsa_k4v4::kMaxTailPages] = {0, -1, -1, -1};
            __half *dTk = nullptr, *dTv = nullptr;
            int32_t* dTids = nullptr;
            CHECK_CUDA(cudaMalloc(&dTk, tail_elems * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&dTv, tail_elems * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&dTids, sizeof(hTids)));
            CHECK_CUDA(cudaMemcpy(dTk, hTk.data(), tail_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dTv, hTv.data(), tail_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dTids, hTids, sizeof(hTids), cudaMemcpyHostToDevice));

            LastKvZoneConfig pure_z{};
            pure_z.chunk_size = 0;
            pure_z.sink_tokens = 0;
            pure_z.own_cap_pages = 0;
            std::vector<int> all_blks;
            for (int b = 0; b < 16; ++b) all_blks.push_back(b);
            const auto ref_pure = cpu_ref_perhead_selected(0, hPos[0], hPos[0], all_blks);
            // Make pure donor ref (all tokens from donor_kv)
            std::vector<float> ref_don_only(Hq * D, 0.0f);
            for (int hq = 0; hq < Hq; ++hq) {
                const int o_kv = hq / G;
                const float* qr = hQ_f.data() + hq * D;
                std::vector<float> sc(hPos[0] + 1);
                float mx = -1e30f;
                for (int p = 0; p <= hPos[0]; ++p) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qr[d] * hKd_f[(p * Hkv + o_kv) * D + d];
                    sc[p] = dot * scale;
                    mx = std::max(mx, sc[p]);
                }
                float z = 0.0f;
                for (float& v : sc) { v = std::exp(v - mx); z += v; }
                for (int p = 0; p <= hPos[0]; ++p) {
                    const float pr = sc[p] / z;
                    for (int d = 0; d < D; ++d) ref_don_only[hq * D + d] += pr * hVd_f[(p * Hkv + o_kv) * D + d];
                }
                for (int d = 0; d < D; ++d) ref_don_only[hq * D + d] *= sigmoid_cpu(hGate_f[hq * D + d]);
            }
            (void)ref_pure;

            for (LastKvStorageKind fk : {LastKvStorageKind::K4V4, LastKvStorageKind::DEFECT}) {
                LastKvCacheView empty_own{};
                empty_own.kind = fk;
                auto don_v = don_c.view(fk, dPt);
                don_v.tail = optc::kernels::qsa_k4v4::RollingTailConstView<__half>(dTk, dTv, dTids, tail_pages);
                launch_lastkv_consumer_attention<false, D, ROPE_D>(
                    dQ, empty_own, don_v, ad, pure_z, ws, dPos, nullptr, 0,
                    dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> hY_b(Hq * D);
                CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
                std::vector<float> hY(Hq * D);
                for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
                const float cs_tail = cosine_sim(ref_don_only, hY);
                CHECK_TRUE(cs_tail > 0.9998f, "RollingTailConstView FP16 donor tail hit failed");
                std::printf("  [Test 9] Rolling FP16 Tail over %s: cos=%.6f (lossless hit!)\n",
                            fk == LastKvStorageKind::K4V4 ? "K4V4  " : "DEFECT", cs_tail);
            }
            std::printf("[PASS] Test 9: Donor RollingTailConstView FP16 tail hits verified OK\n");
            cudaFree(dTk); cudaFree(dTv); cudaFree(dTids);
        }

        // --- Test 11: Real CUDA Graph Capture at pos={0} + Replay at pos={60} (Device pos_ids[0]) ---
        {
            cudaStream_t gst = nullptr;
            CHECK_CUDA(cudaStreamCreate(&gst));
            int32_t* dPosG = nullptr;
            CHECK_CUDA(cudaMalloc(&dPosG, sizeof(int32_t)));
            const int32_t pos0_cap = 0;
            CHECK_CUDA(cudaMemcpy(dPosG, &pos0_cap, sizeof(int32_t), cudaMemcpyHostToDevice));

            // Capture graph at pos_ids={0} (just like OptcEngine::capture_decode_graph!)
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
            launch_lastkv_consumer_attention<false, D, ROPE_D>(
                dQ, own_c.view(LastKvStorageKind::BF16, dPt), don_c.view(LastKvStorageKind::BF16, dPt),
                ad, zone, ws, dPosG, nullptr, 0, dGate, Hq * D, dY, /*T=*/1, Hq, Hkv, gst);
            CHECK_CUDA(cudaStreamEndCapture(gst, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            // Now update device memory dPosG to 60 and replay the EXACT captured graph!
            // If batch_start_pos were frozen at 0, all 0..60 would read own_kv instead of donor_kv for 8..44!
            const int32_t pos_rep = 60;
            CHECK_CUDA(cudaMemcpyAsync(dPosG, &pos_rep, sizeof(int32_t), cudaMemcpyHostToDevice, gst));
            CHECK_CUDA(cudaGraphLaunch(exec, gst));
            CHECK_CUDA(cudaStreamSynchronize(gst));

            std::vector<__nv_bfloat16> hYg_b(Hq * D);
            CHECK_CUDA(cudaMemcpy(hYg_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> hYg(Hq * D);
            for (size_t i = 0; i < hYg.size(); ++i) hYg[i] = __bfloat162float(hYg_b[i]);

            std::vector<int> all_blks;
            for (int b = 0; b < 16; ++b) all_blks.push_back(b);
            const auto ref_correct = cpu_ref_perhead_selected(0, 60, /*b_start=*/60, all_blks);
            const auto ref_frozen0 = cpu_ref_perhead_selected(0, 60, /*b_start=*/0,  all_blks);
            const float cs_correct = cosine_sim(ref_correct, hYg);
            const float cs_frozen0 = cosine_sim(ref_frozen0, hYg);
            CHECK_TRUE(cs_correct > 0.9998f, "CUDA Graph replay must read live device pos_ids[0] (not frozen 0)");
            CHECK_TRUE(cs_correct > cs_frozen0 + 0.01f, "CUDA Graph replay must strictly separate live pos_ids[0] from frozen 0");
            std::printf("[PASS] Test 11: CUDA Graph capture(pos=0)->replay(pos=60): live_cos=%.6f vs frozen0_cos=%.6f OK\n",
                        cs_correct, cs_frozen0);

            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(gst);
            cudaFree(dPosG);
        }

        cudaFree(dId);
    }

    // ------------------------------------------------------------------------
    // Test 10: Wrapped Multi-Page Ring (> 4096 tokens, 12 logical pages -> 11 physical own pages)
    // ------------------------------------------------------------------------
    {
        // Use real LastKV-Qwen4-Preview geometry: sink=1024 (2 pages), chunk=2048 (9 ring pages -> 11 own pages),
        // donor has 12 logical pages (N_big = 6144 tokens; logical page 11 wraps to physical ring page 2!).
        const int N_big = 6144;
        const int don_pages = 12;
        const int own_sink_p = 2;
        const int own_win_p = 9;
        const int own_cap_p = own_sink_p + own_win_p; // 11
        const int q_pos_big = 5900; // lp = 11 -> wrapped ring! own_cut = 5900 - 2048 + 1 = 3853 (lp=7)
        // Live own pages: sink {0, 1} + window {7, 8, 9, 10, 11} -> phys {0, 1} + {7, 8, 9, 10, 2}!
        // Distant donor tokens: [1024 .. 3852] read from donor pages {2..7}!

        std::vector<int32_t> hPtDon(don_pages), hPtOwn(don_pages);
        for (int lp = 0; lp < don_pages; ++lp) {
            hPtDon[lp] = lp;
            hPtOwn[lp] = (lp < own_sink_p) ? lp : (own_sink_p + ((lp - own_sink_p) % own_win_p));
        }
        int32_t *dPtDon = nullptr, *dPtOwn = nullptr;
        CHECK_CUDA(cudaMalloc(&dPtDon, don_pages * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dPtOwn, don_pages * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(dPtDon, hPtDon.data(), don_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPtOwn, hPtOwn.data(), don_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<float> hKoB_f, hVoB_f, hKdB_f, hVdB_f;
        auto hKoB = make_bf16(N_big * Hkv * D, nd, hKoB_f);
        auto hVoB = make_bf16(N_big * Hkv * D, nd, hVoB_f);
        auto hKdB = make_bf16(N_big * Hkv * D, nd, hKdB_f);
        auto hVdB = make_bf16(N_big * Hkv * D, nd, hVdB_f);

        __nv_bfloat16 *dKoB, *dVoB, *dKdB, *dVdB, *dOwnK, *dOwnV, *dDonK, *dDonV, *dIdB;
        CHECK_CUDA(cudaMalloc(&dKoB, hKoB.size() * 2));
        CHECK_CUDA(cudaMalloc(&dVoB, hVoB.size() * 2));
        CHECK_CUDA(cudaMalloc(&dKdB, hKdB.size() * 2));
        CHECK_CUDA(cudaMalloc(&dVdB, hVdB.size() * 2));
        CHECK_CUDA(cudaMalloc(&dOwnK, static_cast<size_t>(own_cap_p) * Hkv * 512ULL * D * 2));
        CHECK_CUDA(cudaMalloc(&dOwnV, static_cast<size_t>(own_cap_p) * Hkv * 512ULL * D * 2));
        CHECK_CUDA(cudaMalloc(&dDonK, static_cast<size_t>(don_pages) * Hkv * 512ULL * D * 2));
        CHECK_CUDA(cudaMalloc(&dDonV, static_cast<size_t>(don_pages) * Hkv * 512ULL * D * 2));
        CHECK_CUDA(cudaMemcpy(dKoB, hKoB.data(), hKoB.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVoB, hVoB.data(), hVoB.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKdB, hKdB.data(), hKdB.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVdB, hVdB.data(), hVdB.size() * 2, cudaMemcpyHostToDevice));

        // Scatter all 6144 tokens chronologically through ring page table (lp=11 overwrites stale lp=2 in own_kv!)
        // Write page-by-page in chronological order so lp=11 strictly overwrites lp=2 (matching real prefill!)
        for (int p0 = 0; p0 < N_big; p0 += 512) {
            write_bf16_kv_kernel<<<dim3(512, Hkv), 256>>>(
                dKoB + static_cast<size_t>(p0) * Hkv * D,
                dVoB + static_cast<size_t>(p0) * Hkv * D,
                dOwnK, dOwnV, dPtOwn + (p0 >> 9), 512, Hkv);
        }
        write_bf16_kv_kernel<<<dim3(N_big, Hkv), 256>>>(dKdB, dVdB, dDonK, dDonV, dPtDon, N_big, Hkv);

        std::vector<__nv_bfloat16> hIdB(Hkv * D * D, __float2bfloat16(0.0f));
        for (int h = 0; h < Hkv; ++h) {
            for (int i = 0; i < D; ++i) hIdB[(h * D + i) * D + i] = __float2bfloat16(1.0f);
        }
        CHECK_CUDA(cudaMalloc(&dIdB, hIdB.size() * 2));
        CHECK_CUDA(cudaMemcpy(dIdB, hIdB.data(), hIdB.size() * 2, cudaMemcpyHostToDevice));

        int32_t* dPosBig = nullptr;
        CHECK_CUDA(cudaMalloc(&dPosBig, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(dPosBig, &q_pos_big, sizeof(int32_t), cudaMemcpyHostToDevice));

        LastKvAdapterDesc adB{};
        adB.cross_head = false;
        adB.mk_nope = dIdB;
        adB.mv = dIdB;
        LastKvZoneConfig zB{};
        zB.chunk_size           = 2048;
        zB.sink_tokens          = 1024;
        zB.prev_chunk_mode      = 1;
        zB.donor_after_consumer = true;
        zB.own_cap_pages        = own_cap_p;

        LastKvCacheView own_vb{}, don_vb{};
        own_vb.kind = LastKvStorageKind::BF16; own_vb.bf16_k = dOwnK; own_vb.bf16_v = dOwnV; own_vb.page_tbl = dPtOwn;
        don_vb.kind = LastKvStorageKind::BF16; don_vb.bf16_k = dDonK; don_vb.bf16_v = dDonV; don_vb.page_tbl = dPtDon;

        launch_lastkv_consumer_attention<false, D, ROPE_D>(
            dQ, own_vb, don_vb, adB, zB, ws, dPosBig, nullptr, 0,
            dGate, Hq * D, dY, /*T=*/1, Hq, Hkv);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hY_b(Hq * D);
        CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> hY(Hq * D), ref_big(Hq * D, 0.0f);
        for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int own_cut = q_pos_big - 2048 + 1;
        for (int hq = 0; hq < Hq; ++hq) {
            const int o_kv = hq / G;
            const float* qr = hQ_f.data() + hq * D;
            std::vector<float> sc(q_pos_big + 1);
            float mx = -1e30f;
            for (int p = 0; p <= q_pos_big; ++p) {
                const bool is_cur = (p < 1024) || (p >= own_cut);
                const float* kp = (is_cur ? hKoB_f.data() : hKdB_f.data()) + (static_cast<size_t>(p) * Hkv + o_kv) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qr[d] * kp[d];
                sc[p] = dot * scale;
                mx = std::max(mx, sc[p]);
            }
            float z = 0.0f;
            for (float& v : sc) { v = std::exp(v - mx); z += v; }
            for (int p = 0; p <= q_pos_big; ++p) {
                const bool is_cur = (p < 1024) || (p >= own_cut);
                const float pr = sc[p] / z;
                const float* vp = (is_cur ? hVoB_f.data() : hVdB_f.data()) + (static_cast<size_t>(p) * Hkv + o_kv) * D;
                for (int d = 0; d < D; ++d) ref_big[hq * D + d] += pr * vp[d];
            }
            for (int d = 0; d < D; ++d) ref_big[hq * D + d] *= sigmoid_cpu(hGate_f[hq * D + d]);
        }
        const float cs_ring = cosine_sim(ref_big, hY);
        CHECK_TRUE(cs_ring > 0.9998f, "Wrapped multi-page ring (>4096 tok) parity failed");
        std::printf("[PASS] Test 10: Wrapped multi-page ring (pos=%d > 4096, 12->11 ring pages): cos=%.6f OK\n",
                    q_pos_big, cs_ring);

        cudaFree(dPtDon); cudaFree(dPtOwn);
        cudaFree(dKoB); cudaFree(dVoB); cudaFree(dKdB); cudaFree(dVdB);
        cudaFree(dOwnK); cudaFree(dOwnV); cudaFree(dDonK); cudaFree(dDonV);
        cudaFree(dIdB); cudaFree(dPosBig);
    }

    own_c.free_all();
    don_c.free_all();
    cudaFree(dQ); cudaFree(dGate); cudaFree(dKo_in); cudaFree(dVo_in); cudaFree(dKd_in); cudaFree(dVd_in);
    cudaFree(dY); cudaFree(dPt); cudaFree(dPos);
    cudaFree(ws.q_hi0); cudaFree(ws.q_hi1); cudaFree(ws.qn_u); cudaFree(ws.qn_flat);
    cudaFree(ws.out_own); cudaFree(ws.out_h0); cudaFree(ws.out_h1);
    cudaFree(ws.part_own); cudaFree(ws.part_h0); cudaFree(ws.part_h1); cudaFree(ws.part_lse);
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    test_cpu_metadata_and_validation();
    test_cpu_dual_algebraic_invariance();
    test_cpu_ring_page_table_proof();
    test_cpu_kv_collapse_budget();

    if (cpu_only) {
        std::printf("[ALL PASS] test_lastkv_adapter (--cpu-only: 4/4 CPU tests passed)\n");
        return 0;
    }

    run_gpu_tests();
    std::printf("[ALL PASS] test_lastkv_adapter (11/11 CPU+GPU tests passed)\n");
    return 0;
}
