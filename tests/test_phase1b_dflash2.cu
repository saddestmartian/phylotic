// L1 CUDA Parity & Determinism Test: Phase 1B DFlash-2 Speculative Drafter (`tests/test_phase1b_dflash2.cu`)
// Verifies against independent FP64 CPU references on sm_120a:
//   1. `dflash2_bf16_linear_b16` + `dflash2_grouped_conv_apply` (`prepare` side=0 & `finish` side=1,
//      exact tap=0 current / tap=1 previous `b-1` causal block boundary).
//   2. `dflash2_ctx_kv_prep_ring` (SWA ring wraparound) + `dflash2_qkv_prep_block` (weighted standard-`w`
//      QK-Norm + NeoX RoPE) + `dflash2_noncausal_swa_attn` (`32Q/8KV`, `is_causal=false`, `scale=1/sqrt(128)`).
//   3. Bilinear `CandidateSelector` (`top-16` raw unary + `hidden_projection` + sequential `S=15` path walk,
//      greedy AND Philox4x32-10 Gumbel stochastic -> 100% exact token path match).
//   4. SWA ring slot backup + rejected-tail restore (`W=16, B=16, n_commit=3` -> 0-bit diff on restored slots).
//   5. 10x CUDA Graph Determinism (`diff_bits == 0`).

#include "dense_hybrid_attn.cuh"
#include "dense_swa_t16_m3.cuh"
#include "dflash2_drafter.cuh"
#include "optc/arena.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "[FAIL] " fmt "\n", ##__VA_ARGS__);                    \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float amp = 1.0f) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * amp;
}

inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }
inline float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

inline float philox_gumbel_host(uint64_t seed, uint32_t abs_pos, uint32_t token_id) {
    uint32_t c0 = token_id, c1 = abs_pos, c2 = 0u, c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -std::log(-std::log(u));
}

void check_bf16_parity(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<double>& ref,
    double max_rel_l2, double min_cos, const char* label
) {
    CHECK(got.size() == ref.size(), "%s size mismatch", label);
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    size_t bad_nan_inf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = bf16_to_f32(got[i]);
        if (!std::isfinite(gf)) ++bad_nan_inf;
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        num += (g - r) * (g - r);
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-46s rel_L2=%.6f cos=%.7f nan_inf=%zu\n", label, rel_l2, cos, bad_nan_inf);
    CHECK(bad_nan_inf == 0 && rel_l2 <= max_rel_l2 && cos >= min_cos,
          "%s failed: nan_inf=%zu rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, bad_nan_inf, rel_l2, max_rel_l2, cos, min_cos);
}

// ----------------------------------------------------------------------------
// Test 1: Grouped Dynamic Causal Convolution (`prepare` side=0 & `finish` side=1)
// ----------------------------------------------------------------------------
void test_grouped_dynamic_conv(uint32_t& rng) {
    constexpr int B = 16, H = 512, G_sz = 16, G = H / G_sz;
    std::vector<__nv_bfloat16> h_x0(B * H), h_x1(B * H), h_base(2 * 2 * H), h_proj(4 * G * H);
    for (auto& v : h_x0)   v = f32_to_bf16(rand_sym(rng, 1.0f));
    for (auto& v : h_x1)   v = f32_to_bf16(rand_sym(rng, 1.0f));
    for (auto& v : h_base) v = f32_to_bf16(rand_sym(rng, 0.8f));
    for (auto& v : h_proj) v = f32_to_bf16(rand_sym(rng, 0.1f));

    // Exact FP64 CPU reference
    std::vector<double> delta_ref(B * 4 * G, 0.0);
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < 4 * G; ++r) {
            double acc = 0.0;
            for (int k = 0; k < H; ++k) {
                acc += static_cast<double>(bf16_to_f32(h_x0[b * H + k]))
                     * static_cast<double>(bf16_to_f32(h_proj[r * H + k]));
            }
            delta_ref[b * 4 * G + r] = acc;
        }
    }
    auto run_conv_ref = [&](const std::vector<__nv_bfloat16>& x, int side) {
        std::vector<double> out(B * H, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < H; ++c) {
                const int g = c / G_sz;
                const double k0 = static_cast<double>(bf16_to_f32(h_base[(side * 2 + 0) * H + c]))
                                + delta_ref[((b * 2 + side) * 2 + 0) * G + g];
                double y = k0 * static_cast<double>(bf16_to_f32(x[b * H + c]));
                if (b >= 1) {
                    const double k1 = static_cast<double>(bf16_to_f32(h_base[(side * 2 + 1) * H + c]))
                                    + delta_ref[((b * 2 + side) * 2 + 1) * G + g];
                    y += k1 * static_cast<double>(bf16_to_f32(x[(b - 1) * H + c]));
                }
                out[b * H + c] = y;
            }
        }
        return out;
    };
    const auto ref_prep = run_conv_ref(h_x0, 0);
    const auto ref_fin  = run_conv_ref(h_x1, 1);

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_x0   = arena.alloc_typed<__nv_bfloat16>(B * H);
    auto* d_x1   = arena.alloc_typed<__nv_bfloat16>(B * H);
    auto* d_base = arena.alloc_typed<__nv_bfloat16>(2 * 2 * H);
    auto* d_proj = arena.alloc_typed<__nv_bfloat16>(4 * G * H);
    auto* d_del  = arena.alloc_typed<__nv_bfloat16>(B * 4 * G);
    auto* d_y0   = arena.alloc_typed<__nv_bfloat16>(B * H);
    auto* d_y1   = arena.alloc_typed<__nv_bfloat16>(B * H);

    OPTC_CK(cudaMemcpy(d_x0,   h_x0.data(),   h_x0.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_x1,   h_x1.data(),   h_x1.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::kernels::launch_dflash2_bf16_linear_b16(d_x0, d_proj, d_del, B, 4 * G, H);
    optc::kernels::launch_dflash2_grouped_conv_apply(d_x0, d_base, d_del, d_y0, B, H, G_sz, 0);
    optc::kernels::launch_dflash2_grouped_conv_apply(d_x1, d_base, d_del, d_y1, B, H, G_sz, 1);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got0(B * H), got1(B * H);
    OPTC_CK(cudaMemcpy(got0.data(), d_y0, got0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    OPTC_CK(cudaMemcpy(got1.data(), d_y1, got1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_bf16_parity(got0, ref_prep, 0.008, 0.99995, "dflash2_grouped_conv_prepare_side0");
    check_bf16_parity(got1, ref_fin,  0.008, 0.99995, "dflash2_grouped_conv_finish_side1");
}

// ----------------------------------------------------------------------------
// Test 2: Weighted QK-Norm + NeoX RoPE + Non-Causal SWA-W Attention (`32Q/8KV`)
// ----------------------------------------------------------------------------
void test_noncausal_swa_attn(uint32_t& rng) {
    constexpr int Hq = 32, Hkv = 8, D = 128, W = 32, B = 16, ctx_len = 45; // ctx_len > W tests wraparound!
    constexpr float rope_theta = 500000.0f, eps = 1e-5f;
    const int C_q = Hq * D, C_kv = Hkv * D;

    std::vector<float> h_qn(D), h_kn(D);
    for (int d = 0; d < D; ++d) {
        h_qn[d] = 1.15f + rand_sym(rng, 0.25f);
        h_kn[d] = 1.05f + rand_sym(rng, 0.25f);
    }
    std::vector<__nv_bfloat16> h_ctx_kv(ctx_len * 2 * C_kv);
    std::vector<__nv_bfloat16> h_blk_qkv(B * (C_q + 2 * C_kv));
    for (auto& v : h_ctx_kv)  v = f32_to_bf16(rand_sym(rng, 1.0f));
    for (auto& v : h_blk_qkv) v = f32_to_bf16(rand_sym(rng, 1.0f));

    auto norm_rope_cpu = [&](const __nv_bfloat16* src, const std::vector<float>& w, int pos, double* dst) {
        double tmp[D], ss = 0.0;
        for (int d = 0; d < D; ++d) {
            tmp[d] = static_cast<double>(bf16_to_f32(src[d]));
            ss += tmp[d] * tmp[d];
        }
        const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) tmp[d] *= inv * static_cast<double>(w[d]);
        for (int i = 0; i < 64; ++i) {
            const double freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 128.0);
            const double ang  = static_cast<double>(pos) * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            dst[i]      = tmp[i] * c - tmp[i + 64] * s;
            dst[i + 64] = tmp[i + 64] * c + tmp[i] * s;
        }
    };

    std::vector<double> K_ctx(ctx_len * C_kv), V_ctx(ctx_len * C_kv);
    for (int p = 0; p < ctx_len; ++p) {
        const __nv_bfloat16* row = &h_ctx_kv[static_cast<size_t>(p) * 2 * C_kv];
        for (int h = 0; h < Hkv; ++h) {
            norm_rope_cpu(row + h * D, h_kn, p, &K_ctx[static_cast<size_t>(p) * C_kv + h * D]);
            for (int d = 0; d < D; ++d) {
                V_ctx[static_cast<size_t>(p) * C_kv + h * D + d] =
                    static_cast<double>(bf16_to_f32(row[C_kv + h * D + d]));
            }
        }
    }
    std::vector<double> Q_blk(B * C_q), K_blk(B * C_kv), V_blk(B * C_kv);
    for (int b = 0; b < B; ++b) {
        const __nv_bfloat16* row = &h_blk_qkv[static_cast<size_t>(b) * (C_q + 2 * C_kv)];
        const int pos = ctx_len + b;
        for (int h = 0; h < Hq; ++h) {
            norm_rope_cpu(row + h * D, h_qn, pos, &Q_blk[static_cast<size_t>(b) * C_q + h * D]);
        }
        for (int h = 0; h < Hkv; ++h) {
            norm_rope_cpu(row + C_q + h * D, h_kn, pos, &K_blk[static_cast<size_t>(b) * C_kv + h * D]);
            for (int d = 0; d < D; ++d) {
                V_blk[static_cast<size_t>(b) * C_kv + h * D + d] =
                    static_cast<double>(bf16_to_f32(row[C_q + C_kv + h * D + d]));
            }
        }
    }

    // Exact FP64 non-causal SWA-W attention reference (`scale = 1/sqrt(128)`, NO gate!)
    const double scale = 1.0 / std::sqrt(128.0);
    const int gqa = Hq / Hkv;
    std::vector<double> ref_out(B * C_q, 0.0);
    for (int b = 0; b < B; ++b) {
        const int q_pos   = ctx_len + b;
        const int ctx_beg = std::min(ctx_len, std::max(0, q_pos - (W - 1)));
        const int ctx_cnt = ctx_len - ctx_beg;
        const int tot_kv  = ctx_cnt + B;
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const double* qv = &Q_blk[static_cast<size_t>(b) * C_q + hq * D];
            std::vector<double> sc(tot_kv);
            double mx = -1e30;
            for (int idx = 0; idx < tot_kv; ++idx) {
                const double* kv = (idx < ctx_cnt)
                    ? &K_ctx[static_cast<size_t>(ctx_beg + idx) * C_kv + hkv * D]
                    : &K_blk[static_cast<size_t>(idx - ctx_cnt) * C_kv + hkv * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                sc[idx] = dot * scale;
                if (sc[idx] > mx) mx = sc[idx];
            }
            double sw = 0.0;
            for (auto& x : sc) { x = std::exp(x - mx); sw += x; }
            double* ov = &ref_out[static_cast<size_t>(b) * C_q + hq * D];
            for (int idx = 0; idx < tot_kv; ++idx) {
                const double w = sc[idx] / sw;
                const double* vv = (idx < ctx_cnt)
                    ? &V_ctx[static_cast<size_t>(ctx_beg + idx) * C_kv + hkv * D]
                    : &V_blk[static_cast<size_t>(idx - ctx_cnt) * C_kv + hkv * D];
                for (int d = 0; d < D; ++d) ov[d] += w * vv[d];
            }
        }
    }

    optc::StaticVramArena arena(32ULL << 20);
    auto* d_qn      = arena.alloc_typed<float>(D);
    auto* d_kn      = arena.alloc_typed<float>(D);
    auto* d_ctx_kv  = arena.alloc_typed<__nv_bfloat16>(ctx_len * 2 * C_kv);
    auto* d_blk_qkv = arena.alloc_typed<__nv_bfloat16>(B * (C_q + 2 * C_kv));
    auto* d_k_ring  = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
    auto* d_v_ring  = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
    auto* d_q_blk   = arena.alloc_typed<__nv_bfloat16>(B * C_q);
    auto* d_k_blk   = arena.alloc_typed<__nv_bfloat16>(B * C_kv);
    auto* d_v_blk   = arena.alloc_typed<__nv_bfloat16>(B * C_kv);
    auto* d_out     = arena.alloc_typed<__nv_bfloat16>(B * C_q);
    auto* d_pos_ctx = arena.alloc_typed<int32_t>(ctx_len);
    auto* d_apos    = arena.alloc_typed<int32_t>(1);

    std::vector<int32_t> h_pos_ctx(ctx_len);
    for (int i = 0; i < ctx_len; ++i) h_pos_ctx[i] = i;
    const int32_t h_apos = ctx_len;

    OPTC_CK(cudaMemcpy(d_qn,      h_qn.data(),      D * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_kn,      h_kn.data(),      D * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_ctx_kv,  h_ctx_kv.data(),  h_ctx_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_blk_qkv, h_blk_qkv.data(), h_blk_qkv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos_ctx, h_pos_ctx.data(), ctx_len * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_apos,    &h_apos,          sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemset(d_k_ring,  0, Hkv * W * D * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_v_ring,  0, Hkv * W * D * sizeof(__nv_bfloat16)));

    optc::kernels::launch_dflash2_ctx_kv_prep_ring(
        d_ctx_kv, d_kn, d_pos_ctx, d_k_ring, d_v_ring, ctx_len, Hkv, W, rope_theta, eps);
    optc::kernels::launch_dflash2_qkv_prep_block(
        d_blk_qkv, d_qn, d_kn, d_apos, d_q_blk, d_k_blk, d_v_blk, B, Hq, Hkv, rope_theta, eps);
    optc::kernels::launch_dflash2_noncausal_swa_attn(
        d_q_blk, d_k_ring, d_v_ring, d_k_blk, d_v_blk, d_out, d_apos, B, Hq, Hkv, W);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_out(B * C_q);
    OPTC_CK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_bf16_parity(got_out, ref_out, 0.008, 0.99995, "dflash2_noncausal_swa_32Q8KV_wraparound");

    // 10x CUDA Graph Determinism on QKV prep + Non-Causal SWA Attn
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    optc::kernels::launch_dflash2_qkv_prep_block(
        d_blk_qkv, d_qn, d_kn, d_apos, d_q_blk, d_k_blk, d_v_blk, B, Hq, Hkv, rope_theta, eps, st);
    optc::kernels::launch_dflash2_noncausal_swa_attn(
        d_q_blk, d_k_ring, d_v_ring, d_k_blk, d_v_blk, d_out, d_apos, B, Hq, Hkv, W, st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<uint16_t> ref_bits(B * C_q), cur_bits(B * C_q);
    for (int r = 0; r < 10; ++r) {
        OPTC_CK(cudaMemsetAsync(d_out, 0, B * C_q * sizeof(__nv_bfloat16), st));
        OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaStreamSynchronize(st));
        OPTC_CK(cudaMemcpy(cur_bits.data(), d_out, cur_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (r == 0) ref_bits = cur_bits;
        else CHECK(ref_bits == cur_bits, "dflash2_noncausal_swa 10x Graph diff_bits != 0 on replay %d", r);
    }
    OPTC_CK(cudaGraphExecDestroy(exec));
    OPTC_CK(cudaGraphDestroy(graph));
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] 10x CUDA Graph Determinism (dflash2_noncausal_swa -> diff_bits == 0)\n");
}

// ----------------------------------------------------------------------------
// Test 3: Bilinear CandidateSelector (`top-16` unary + sequential `S=15` walk)
// ----------------------------------------------------------------------------
void test_candidate_selector(uint32_t& rng) {
    constexpr int S = 15, K_sel = 16, R = 64, V = 2048;
    const int32_t anchor_tok = 77;
    const int32_t anchor_pos = 123;

    std::vector<float> h_logits(S * V);
    for (auto& v : h_logits) v = rand_sym(rng, 2.0f);
    // Keep top-16 candidates close enough that bilinear terms genuinely re-rank them!
    for (int s = 0; s < S; ++s) {
        for (int k = 0; k < K_sel; ++k) {
            const int id = (s * 97 + k * 31 + 13) % V;
            h_logits[s * V + id] = 5.0f + 0.05f * static_cast<float>(K_sel - k);
        }
    }
    std::vector<__nv_bfloat16> h_z(S * R), h_pred(V * R), h_succ(V * R);
    for (auto& v : h_z)    v = f32_to_bf16(rand_sym(rng, 0.7f));
    for (auto& v : h_pred) v = f32_to_bf16(rand_sym(rng, 0.7f));
    for (auto& v : h_succ) v = f32_to_bf16(rand_sym(rng, 0.7f));

    auto run_cpu_walk = [&](float temp, uint64_t seed) {
        std::vector<int32_t> path(S + 1);
        path[0] = anchor_tok;
        int32_t prev = anchor_tok;
        for (int s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(V);
            for (int id = 0; id < V; ++id) cand.emplace_back(h_logits[s * V + id], id);
            std::partial_sort(cand.begin(), cand.begin() + K_sel, cand.end(),
                [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
            double best_sc = -1e30;
            int32_t best_id = cand[0].second;
            for (int c = 0; c < K_sel; ++c) {
                const int32_t cid = cand[c].second;
                double dot = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_pred[prev * R + r]))
                         * static_cast<double>(bf16_to_f32(h_z[s * R + r]))
                         * static_cast<double>(bf16_to_f32(h_succ[cid * R + r]));
                }
                double sc = static_cast<double>(cand[c].first) + dot;
                if (temp > 0.0f) {
                    sc = sc / static_cast<double>(temp)
                       + static_cast<double>(philox_gumbel_host(seed, static_cast<uint32_t>(anchor_pos + s),
                                                                static_cast<uint32_t>(cid)));
                }
                if (sc > best_sc || (sc == best_sc && cid < best_id)) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            path[s + 1] = best_id;
            prev = best_id;
        }
        return path;
    };

    const auto ref_greedy = run_cpu_walk(0.0f, 0);
    const auto ref_gumbel = run_cpu_walk(0.8f, 424242ULL);

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_logits = arena.alloc_typed<float>(S * V);
    auto* d_bval   = arena.alloc_typed<float>(S * 256 * optc::kernels::kDFlash2MaxTopK);
    auto* d_bidx   = arena.alloc_typed<int32_t>(S * 256 * optc::kernels::kDFlash2MaxTopK);
    auto* d_cunary = arena.alloc_typed<float>(S * K_sel);
    auto* d_cids   = arena.alloc_typed<int32_t>(S * K_sel);
    auto* d_z      = arena.alloc_typed<__nv_bfloat16>(S * R);
    auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(V * R);
    auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(V * R);
    auto* d_atok   = arena.alloc_typed<int32_t>(1);
    auto* d_apos   = arena.alloc_typed<int32_t>(1);
    auto* d_out    = arena.alloc_typed<int32_t>(S + 1);

    OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_z,      h_z.data(),      h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pred,   h_pred.data(),   h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_succ,   h_succ.data(),   h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_atok,   &anchor_tok,     sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_apos,   &anchor_pos,     sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::kernels::launch_dflash2_candidate_selector(
        d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
        d_atok, d_apos, d_out, S, K_sel, R, V, 0.0f, 0);
    OPTC_CK(cudaDeviceSynchronize());
    std::vector<int32_t> got_greedy(S + 1);
    OPTC_CK(cudaMemcpy(got_greedy.data(), d_out, (S + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(got_greedy == ref_greedy, "CandidateSelector greedy path mismatch vs FP64 CPU ref");
    printf("  [PASS] CandidateSelector greedy path walk (S=%d, K=%d, R=%d -> 100%% exact)\n", S, K_sel, R);

    optc::kernels::launch_dflash2_candidate_selector(
        d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
        d_atok, d_apos, d_out, S, K_sel, R, V, 0.8f, 424242ULL);
    OPTC_CK(cudaDeviceSynchronize());
    std::vector<int32_t> got_gumbel(S + 1);
    OPTC_CK(cudaMemcpy(got_gumbel.data(), d_out, (S + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(got_gumbel == ref_gumbel, "CandidateSelector Gumbel path mismatch vs FP64 CPU ref");
    printf("  [PASS] CandidateSelector Gumbel path walk (T=0.8 -> 100%% exact)\n");

    // Device-parameterized variant (`launch_dflash2_candidate_selector_dev`) + 10x Graph Determinism!
    auto* d_temp = arena.alloc_typed<float>(1);
    auto* d_seed = arena.alloc_typed<uint64_t>(1);
    const float h_temp = 0.8f;
    const uint64_t h_seed = 424242ULL;
    OPTC_CK(cudaMemcpy(d_temp, &h_temp, sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_seed, &h_seed, sizeof(uint64_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    optc::kernels::launch_dflash2_candidate_selector_dev(
        d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
        d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V, st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<int32_t> got_dev(S + 1);
    for (int r = 0; r < 10; ++r) {
        OPTC_CK(cudaMemsetAsync(d_out, 0, (S + 1) * sizeof(int32_t), st));
        OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaStreamSynchronize(st));
        OPTC_CK(cudaMemcpy(got_dev.data(), d_out, (S + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_dev == ref_gumbel, "CandidateSelector_dev 10x Graph mismatch on replay %d", r);
    }
    OPTC_CK(cudaGraphExecDestroy(exec));
    OPTC_CK(cudaGraphDestroy(graph));
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] CandidateSelector_dev 10x CUDA Graph Determinism (T=0.8 -> 100%% exact, diff_bits == 0)\n");
}

// ----------------------------------------------------------------------------
// Test 4: SWA Ring Slot Backup & Rejected-Tail Restore (`W=16, B=16, n_commit=3`)
// ----------------------------------------------------------------------------
void test_swa_ring_rollback(uint32_t& rng) {
    constexpr int Hkv = 2, W = 16, D = 128, B = 16, pos_base = 12, n_commit = 3;
    const size_t ring_n = static_cast<size_t>(Hkv) * W * D;
    std::vector<uint16_t> h_k0(ring_n), h_v0(ring_n), h_k_new(ring_n), h_v_new(ring_n);
    for (size_t i = 0; i < ring_n; ++i) {
        h_k0[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        h_v0[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        h_k_new[i] = static_cast<uint16_t>(h_k0[i] ^ 0xA55Au);
        h_v_new[i] = static_cast<uint16_t>(h_v0[i] ^ 0x5AA5u);
    }

    optc::StaticVramArena arena(4ULL << 20);
    auto* d_kr = arena.alloc_typed<__nv_bfloat16>(ring_n);
    auto* d_vr = arena.alloc_typed<__nv_bfloat16>(ring_n);
    auto* d_kb = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);
    auto* d_vb = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);

    OPTC_CK(cudaMemcpy(d_kr, h_k0.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_vr, h_v0.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));

    optc::kernels::launch_dflash2_swa_ring_backup(d_kr, d_vr, d_kb, d_vb, pos_base, B, Hkv, W);
    // Simulate B=16 speculative verify overwriting ALL 16 ring slots
    OPTC_CK(cudaMemcpy(d_kr, h_k_new.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_vr, h_v_new.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    // Restore rejected tail [n_commit .. B-1]
    optc::kernels::launch_dflash2_swa_ring_restore_tail(d_kr, d_vr, d_kb, d_vb, pos_base, n_commit, B, Hkv, W);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<uint16_t> got_k(ring_n), got_v(ring_n);
    OPTC_CK(cudaMemcpy(got_k.data(), d_kr, ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    OPTC_CK(cudaMemcpy(got_v.data(), d_vr, ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    for (int i = 0; i < B; ++i) {
        const int slot = (pos_base + i) % W;
        const bool committed = (i < n_commit);
        for (int h = 0; h < Hkv; ++h) {
            for (int d = 0; d < D; ++d) {
                const size_t off = (static_cast<size_t>(h) * W + slot) * D + d;
                const uint16_t exp_k = committed ? h_k_new[off] : h_k0[off];
                const uint16_t exp_v = committed ? h_v_new[off] : h_v0[off];
                CHECK(got_k[off] == exp_k && got_v[off] == exp_v,
                      "SWA ring rollback mismatch at i=%d slot=%d h=%d d=%d", i, slot, h, d);
            }
        }
    }
    printf("  [PASS] SWA ring slot backup + rejected-tail restore (W=%d B=%d commit=%d -> 0-bit diff)\n",
           W, B, n_commit);
}

// ----------------------------------------------------------------------------
// Test 5 (Lever M1-3): Blackwell m16n8k16 BF16 TC Linear (`T<=16`) + 10x Graph
// ----------------------------------------------------------------------------
void test_bf16_linear_tc_parity_and_graph(uint32_t& rng) {
    struct Case { int T; int N; int K; const char* name; };
    const Case cases[] = {
        {16, 1664, 1024, "dflash2_tc_lin_T16_N1664_K1024"},
        {15,  256, 1024, "dflash2_tc_lin_T15_N256_K1024"},
        { 7,   37,   80, "dflash2_tc_lin_T7_N37_K80_tail"},
    };
    optc::StaticVramArena arena(32ULL << 20);

    for (const auto& c : cases) {
        const size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(c.N) * c.K);
        for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 1.0f));
        for (auto& v : h_w) v = f32_to_bf16(rand_sym(rng, 0.25f));

        std::vector<double> ref(static_cast<size_t>(c.T) * c.N, 0.0);
        for (int t = 0; t < c.T; ++t) {
            for (int n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * c.K + k]))
                         * static_cast<double>(bf16_to_f32(h_w[static_cast<size_t>(n) * c.K + k]));
                }
                ref[static_cast<size_t>(t) * c.N + n] = acc;
            }
        }

        auto* d_x = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_w = arena.alloc_typed<__nv_bfloat16>(h_w.size());
        auto* d_y = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_w, d_y, c.T, c.N, c.K);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got, ref, 0.008, 0.99995, c.name);

        if (c.T == 16 && c.N == 1664) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_w, d_y, c.T, c.N, c.K, st);
            OPTC_CK(cudaStreamEndCapture(st, &graph));
            OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

            std::vector<uint16_t> ref_bits(got.size()), cur_bits(got.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_y, 0, got.size() * sizeof(__nv_bfloat16), st));
                OPTC_CK(cudaGraphLaunch(exec, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cur_bits.data(), d_y, cur_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (r == 0) ref_bits = cur_bits;
                else CHECK(ref_bits == cur_bits, "dflash2_bf16_linear_tc 10x Graph diff_bits != 0 on replay %d", r);
            }
            OPTC_CK(cudaGraphExecDestroy(exec));
            OPTC_CK(cudaGraphDestroy(graph));
            OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (dflash2_bf16_linear_tc -> diff_bits == 0)\n");
        }
        arena.rewind(mark);
    }
}

// ----------------------------------------------------------------------------
// Test 6 (Lever M1-4): Batched Multi-Layer SWA Rollback + Dev CandidateSelector Graph
// ----------------------------------------------------------------------------
void test_batched_swa_rollback_and_dev_selector(uint32_t& rng) {
    constexpr int n_swa = 4, Hkv = 2, W = 16, D = 128, B = 16, pos_base = 11, n_commit = 5;
    const size_t ring_n = static_cast<size_t>(Hkv) * W * D;

    optc::StaticVramArena arena(16ULL << 20);
    std::vector<std::vector<uint16_t>> h_k0(n_swa), h_v0(n_swa), h_kn(n_swa), h_vn(n_swa);
    std::vector<__nv_bfloat16*> kr(n_swa), vr(n_swa), kb(n_swa), vb(n_swa);
    for (int s = 0; s < n_swa; ++s) {
        h_k0[s].resize(ring_n); h_v0[s].resize(ring_n);
        h_kn[s].resize(ring_n); h_vn[s].resize(ring_n);
        for (size_t i = 0; i < ring_n; ++i) {
            h_k0[s][i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            h_v0[s][i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            h_kn[s][i] = static_cast<uint16_t>(h_k0[s][i] ^ 0x3C3Cu);
            h_vn[s][i] = static_cast<uint16_t>(h_v0[s][i] ^ 0xC3C3u);
        }
        kr[s] = arena.alloc_typed<__nv_bfloat16>(ring_n);
        vr[s] = arena.alloc_typed<__nv_bfloat16>(ring_n);
        kb[s] = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);
        vb[s] = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);
        OPTC_CK(cudaMemcpy(kr[s], h_k0[s].data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(vr[s], h_v0[s].data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    auto* d_kr_ptrs = arena.alloc_typed<__nv_bfloat16*>(n_swa);
    auto* d_vr_ptrs = arena.alloc_typed<__nv_bfloat16*>(n_swa);
    auto* d_kb_ptrs = arena.alloc_typed<__nv_bfloat16*>(n_swa);
    auto* d_vb_ptrs = arena.alloc_typed<__nv_bfloat16*>(n_swa);
    auto* d_pbase   = arena.alloc_typed<int32_t>(1);
    const int32_t h_pbase = pos_base;
    OPTC_CK(cudaMemcpy(d_kr_ptrs, kr.data(), n_swa * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_vr_ptrs, vr.data(), n_swa * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_kb_ptrs, kb.data(), n_swa * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_vb_ptrs, vb.data(), n_swa * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pbase,   &h_pbase,  sizeof(int32_t),                cudaMemcpyHostToDevice));

    // Capture batched backup in a CUDA Graph and launch!
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    optc::kernels::launch_dflash2_swa_ring_backup_batched_dev(
        d_kr_ptrs, d_vr_ptrs, d_kb_ptrs, d_vb_ptrs, d_pbase, B, Hkv, W, n_swa, st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));
    OPTC_CK(cudaGraphLaunch(exec, st));
    OPTC_CK(cudaStreamSynchronize(st));

    for (int s = 0; s < n_swa; ++s) {
        OPTC_CK(cudaMemcpy(kr[s], h_kn[s].data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(vr[s], h_vn[s].data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    optc::kernels::launch_dflash2_swa_ring_restore_tail_batched(
        d_kr_ptrs, d_vr_ptrs, d_kb_ptrs, d_vb_ptrs, pos_base, n_commit, B, Hkv, W, n_swa, st);
    OPTC_CK(cudaStreamSynchronize(st));

    for (int s = 0; s < n_swa; ++s) {
        std::vector<uint16_t> got_k(ring_n), got_v(ring_n);
        OPTC_CK(cudaMemcpy(got_k.data(), kr[s], ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_v.data(), vr[s], ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < B; ++i) {
            const int slot = (pos_base + i) % W;
            const bool committed = (i < n_commit);
            for (int h = 0; h < Hkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(h) * W + slot) * D + d;
                    CHECK(got_k[off] == (committed ? h_kn[s][off] : h_k0[s][off]) &&
                          got_v[off] == (committed ? h_vn[s][off] : h_v0[s][off]),
                          "Batched SWA rollback mismatch layer=%d i=%d slot=%d", s, i, slot);
                }
            }
        }
    }
    OPTC_CK(cudaGraphExecDestroy(exec));
    OPTC_CK(cudaGraphDestroy(graph));
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] Batched multi-layer SWA ring backup (graphed) + tail restore (n_swa=%d -> 0-bit diff)\n", n_swa);
}

// Cold-L2 flush kernel (128 MiB > 96 MiB RTX 5090 L2)
static __global__ void m3_flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        const uint4 v = buf[idx];
        buf[idx] = make_uint4(v.x ^ 0x1u, v.y ^ 0x1u, v.z ^ 0x1u, v.w ^ 0x1u);
    }
}

// ----------------------------------------------------------------------------
// Test 7 (P0-2a): `dense_swa_t16_m3` Exactness vs Wave M2 & FP64 CPU Ref
//   - pos = {16, 200, 1024, 2048, 8192}, BOTH ring_cap=W and ring_cap=W+16
//   - `muse_mini` (4Q/2KV, W=16, ring_cap=16 & 32, T=16 & T=5)
//   - `launch_dense_swa_t16_prep_m3` + `ring_commit_m3` parity
//   - 10x CUDA Graph Determinism (`diff_bits == 0`)
// ----------------------------------------------------------------------------
void test_p0_2a_target_swa_t16_m3(uint32_t& rng) {
    printf("\n--- Test 7 (P0-2a): Target SWA T=16 M3 (KV-Shared Split-KV TC) ---\n");
    constexpr int D = 128;

    auto run_case = [&](int Hq, int Hkv, int W, int ring_cap, int T, int start_pos, bool check_vs_m2, const char* tag) {
        const int rcap = (ring_cap > 0) ? ring_cap : W;
        const int gqa  = Hq / Hkv;
        const int C_q  = Hq * D;
        const int C_kv = Hkv * D;
        const int gate_stride = 2 * C_q + 2 * C_kv;
        const int gate_off    = C_q + 2 * C_kv;
        const float scale     = 3.87f / std::sqrt(128.0f);

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T) * C_q);
        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_kc(static_cast<size_t>(T) * C_kv);
        std::vector<__nv_bfloat16> h_vc(static_cast<size_t>(T) * C_kv);
        std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(T) * gate_stride);
        for (auto& v : h_q)    v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_kr)   v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_vr)   v = f32_to_bf16(rand_sym(rng, 0.70f));
        for (auto& v : h_kc)   v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_vc)   v = f32_to_bf16(rand_sym(rng, 0.70f));
        for (auto& v : h_gate) v = f32_to_bf16(rand_sym(rng, 1.20f));

        std::vector<int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) h_pos[t] = start_pos + t;

        // Independent FP64 CPU Reference (exact causal + SWA-W + ring_cap + sigmoid(Gate))
        std::vector<double> ref(static_cast<size_t>(T) * C_q, 0.0);
        for (int t = 0; t < T; ++t) {
            const int pos_q  = h_pos[t];
            const int kv_beg = std::max(0, pos_q - (W - 1));
            const int kv_len = pos_q - kv_beg + 1;
            for (int hq = 0; hq < Hq; ++hq) {
                const int hkv = hq / gqa;
                const __nv_bfloat16* qv = &h_q[(static_cast<size_t>(t) * Hq + hq) * D];
                std::vector<double> sc(kv_len);
                double mx = -1e30;
                for (int idx = 0; idx < kv_len; ++idx) {
                    const int p = kv_beg + idx;
                    const __nv_bfloat16* kv = (p < start_pos)
                        ? &h_kr[(static_cast<size_t>(hkv) * rcap + (p % rcap)) * D]
                        : &h_kc[(static_cast<size_t>(p - start_pos) * Hkv + hkv) * D];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf16_to_f32(qv[d])) * static_cast<double>(bf16_to_f32(kv[d]));
                    }
                    sc[idx] = dot * static_cast<double>(scale);
                    if (sc[idx] > mx) mx = sc[idx];
                }
                double sw = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); sw += x; }
                double* ov = &ref[(static_cast<size_t>(t) * Hq + hq) * D];
                for (int idx = 0; idx < kv_len; ++idx) {
                    const double w = sc[idx] / sw;
                    const int p = kv_beg + idx;
                    const __nv_bfloat16* vv = (p < start_pos)
                        ? &h_vr[(static_cast<size_t>(hkv) * rcap + (p % rcap)) * D]
                        : &h_vc[(static_cast<size_t>(p - start_pos) * Hkv + hkv) * D];
                    for (int d = 0; d < D; ++d) ov[d] += w * static_cast<double>(bf16_to_f32(vv[d]));
                }
                const __nv_bfloat16* gv = &h_gate[static_cast<size_t>(t) * gate_stride + gate_off + static_cast<size_t>(hq) * D];
                for (int d = 0; d < D; ++d) {
                    const double g = static_cast<double>(bf16_to_f32(gv[d]));
                    ov[d] *= 1.0 / (1.0 + std::exp(-g));
                }
            }
        }

        optc::StaticVramArena arena(64ULL << 20);
        auto* d_q      = arena.alloc_typed<__nv_bfloat16>(h_q.size());
        auto* d_kr     = arena.alloc_typed<__nv_bfloat16>(h_kr.size());
        auto* d_vr     = arena.alloc_typed<__nv_bfloat16>(h_vr.size());
        auto* d_kc     = arena.alloc_typed<__nv_bfloat16>(h_kc.size());
        auto* d_vc     = arena.alloc_typed<__nv_bfloat16>(h_vc.size());
        auto* d_gate   = arena.alloc_typed<__nv_bfloat16>(h_gate.size());
        auto* d_out_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_q);
        auto* d_out_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_q);
        auto* d_pos    = arena.alloc_typed<int32_t>(T);

        OPTC_CK(cudaMemcpy(d_q,    h_q.data(),    h_q.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kr,   h_kr.data(),   h_kr.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr,   h_vr.data(),   h_vr.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kc,   h_kc.data(),   h_kc.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vc,   h_vc.data(),   h_vc.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  T * sizeof(int32_t),                   cudaMemcpyHostToDevice));

        optc::kernels::launch_dense_swa_t16_m3_attn(
            d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_out_m3, d_pos,
            T, Hq, Hkv, W, gate_stride, gate_off, scale, nullptr, ring_cap);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_m3(static_cast<size_t>(T) * C_q);
        OPTC_CK(cudaMemcpy(got_m3.data(), d_out_m3, got_m3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got_m3, ref, 0.003, 0.99999, tag);

        if (check_vs_m2 && rcap == W) {
            const int q_m16_grps = (gqa + 15) >> 4;
            optc::kernels::dense_swa_small_t_tc_kernel<<<dim3(T, Hkv * q_m16_grps), 128>>>(
                d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_out_m2, d_pos,
                T, Hq, Hkv, W, gate_stride, gate_off, scale);
            OPTC_CK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got_m2(static_cast<size_t>(T) * C_q);
            OPTC_CK(cudaMemcpy(got_m2.data(), d_out_m2, got_m2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<double> ref_m2(got_m2.size());
            for (size_t i = 0; i < got_m2.size(); ++i) ref_m2[i] = static_cast<double>(bf16_to_f32(got_m2[i]));
            char vs_lbl[96];
            snprintf(vs_lbl, sizeof(vs_lbl), "%s_vs_M2", tag);
            // Both M3 and M2 are BF16-TC outputs (each ~0.0022 vs FP64); check M2 vs FP64 and M3 vs M2
            check_bf16_parity(got_m2, ref,    0.003, 0.99999, "  (M2_vs_FP64)");
            check_bf16_parity(got_m3, ref_m2, 0.004, 0.99999, vs_lbl);
        }

        // 10x CUDA Graph Determinism at pos=2048
        if (start_pos == 2048 && W == 2048) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dense_swa_t16_m3_attn(
                d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_out_m3, d_pos,
                T, Hq, Hkv, W, gate_stride, gate_off, scale, st, ring_cap);
            OPTC_CK(cudaStreamEndCapture(st, &graph));
            OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

            std::vector<uint16_t> ref_b(got_m3.size()), cur_b(got_m3.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_out_m3, 0, got_m3.size() * sizeof(uint16_t), st));
                OPTC_CK(cudaGraphLaunch(exec, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cur_b.data(), d_out_m3, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (r == 0) ref_b = cur_b;
                else CHECK(ref_b == cur_b, "%s 10x Graph diff_bits != 0 on replay %d", tag, r);
            }
            OPTC_CK(cudaGraphExecDestroy(exec));
            OPTC_CK(cudaGraphDestroy(graph));
            OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", tag);
        }
    };

    const int positions[] = {16, 200, 1024, 2048, 8192};
    for (int pos : positions) {
        char lbl_w[64], lbl_wb[64];
        snprintf(lbl_w,  sizeof(lbl_w),  "target_swa_m3_32Q2KV_W2048_rc2048_pos%d", pos);
        snprintf(lbl_wb, sizeof(lbl_wb), "target_swa_m3_32Q2KV_W2048_rc2064_pos%d", pos);
        run_case(32, 2, 2048, 2048, 16, pos, true,  lbl_w);
        run_case(32, 2, 2048, 2064, 16, pos, false, lbl_wb);
    }

    // `muse_mini` (4Q/2KV, gqa=2, W=16) with both ring_cap=16 and ring_cap=32, T=16 & T=5
    run_case(4, 2, 16, 16, 16, 20, true,  "target_swa_m3_mini_4Q2KV_W16_rc16_T16");
    run_case(4, 2, 16, 32, 16, 20, false, "target_swa_m3_mini_4Q2KV_W16_rc32_T16");
    run_case(4, 2, 16, 16,  5, 23, true,  "target_swa_m3_mini_4Q2KV_W16_rc16_T5");

    // Verify fast shared-RoPE prep + ring_commit M3 end-to-end vs Wave M2 prep!
    {
        constexpr int Hq = 32, Hkv = 2, W = 2048, rcap = 2064, T = 16, start_pos = 2048;
        const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;
        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(T) * stride);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 0.8f));
        std::vector<int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) h_pos[t] = start_pos + t;

        optc::StaticVramArena arena(32ULL << 20);
        auto* d_qkvg = arena.alloc_typed<__nv_bfloat16>(h_qkvg.size());
        auto* d_q_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_q);
        auto* d_k_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_kv);
        auto* d_v_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_kv);
        auto* d_q_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_q);
        auto* d_k_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_kv);
        auto* d_v_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * C_kv);
        auto* d_kr   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        auto* d_vr   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        auto* d_pos  = arena.alloc_typed<int32_t>(T);
        OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  T * sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_kr, 0, static_cast<size_t>(Hkv) * rcap * D * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_vr, 0, static_cast<size_t>(Hkv) * rcap * D * sizeof(__nv_bfloat16)));

        optc::kernels::launch_dense_swa_t16_prep_m3(
            d_qkvg, d_q_m3, d_k_m3, d_v_m3, d_pos, nullptr, nullptr, T, Hq, Hkv, stride, 500000.0f, 1e-5f);
        optc::kernels::launch_dense_swa_ring_commit_m3(d_k_m3, d_v_m3, d_kr, d_vr, d_pos, T, Hkv, W, nullptr, rcap);
        const int prep_blks = (Hq + Hkv + 3) / 4;
        optc::kernels::dense_attn_prep_swa_vec_kernel<true><<<dim3(T, prep_blks), 128>>>(
            d_qkvg, d_q_m2, d_k_m2, d_v_m2, d_pos, nullptr, nullptr, T, Hq, Hkv, stride, W, 0, 500000.0f, 1e-5f);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> q3(static_cast<size_t>(T) * C_q), q2(static_cast<size_t>(T) * C_q);
        std::vector<__nv_bfloat16> k3(static_cast<size_t>(T) * C_kv), k2(static_cast<size_t>(T) * C_kv);
        OPTC_CK(cudaMemcpy(q3.data(), d_q_m3, q3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(q2.data(), d_q_m2, q2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(k3.data(), d_k_m3, k3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(k2.data(), d_k_m2, k2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> q2d(q2.size()), k2d(k2.size());
        for (size_t i = 0; i < q2.size(); ++i) q2d[i] = static_cast<double>(bf16_to_f32(q2[i]));
        for (size_t i = 0; i < k2.size(); ++i) k2d[i] = static_cast<double>(bf16_to_f32(k2[i]));
        check_bf16_parity(q3, q2d, 0.001, 0.999999, "target_swa_prep_m3_Q_vs_M2");
        check_bf16_parity(k3, k2d, 0.001, 0.999999, "target_swa_prep_m3_K_vs_M2");

        // Verify ring_commit_m3 landed exact bits at slot = pos % 2064
        std::vector<uint16_t> kr_h(static_cast<size_t>(Hkv) * rcap * D), k3_u(k3.size());
        OPTC_CK(cudaMemcpy(kr_h.data(), d_kr, kr_h.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::memcpy(k3_u.data(), k3.data(), k3.size() * sizeof(uint16_t));
        for (int t = 0; t < T; ++t) {
            const int slot = (start_pos + t) % rcap;
            for (int h = 0; h < Hkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    const uint16_t got = kr_h[(static_cast<size_t>(h) * rcap + slot) * D + d];
                    const uint16_t exp = k3_u[(static_cast<size_t>(t) * Hkv + h) * D + d];
                    CHECK(got == exp, "ring_commit_m3 rc=2064 mismatch at t=%d h=%d d=%d", t, h, d);
                }
            }
        }
        printf("  [PASS] dense_swa_ring_commit_m3 (ring_cap=W+16=2064 -> 0-bit diff)\n");
    }
}

// ----------------------------------------------------------------------------
// Test 8 (P0-2b): `dflash2_noncausal_swa_attn_m3` Exactness vs Wave M2 & FP64 Ref
//   - pos = {16, 200, 1024, 2048, 8192}, BOTH ring_cap=W and ring_cap=W+16
//   - `muse_mini` (4Q/2KV, W=16, ring_cap=16 & 32)
//   - 10x CUDA Graph Determinism (`diff_bits == 0`)
// ----------------------------------------------------------------------------
void test_p0_2b_dflash2_swa_attn_m3(uint32_t& rng) {
    printf("\n--- Test 8 (P0-2b): DFlash-2 Non-Causal SWA M3 (KV-Shared Split-KV TC) ---\n");
    constexpr int D = 128;

    auto run_case = [&](int Hq, int Hkv, int W, int ring_cap, int B, int anchor_pos, const char* tag) {
        const int rcap = (ring_cap > 0) ? ring_cap : W;
        const int gqa  = Hq / Hkv;
        const int C_q  = Hq * D;
        const int C_kv = Hkv * D;
        const double scale = 1.0 / std::sqrt(128.0);

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(B) * C_q);
        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_kb(static_cast<size_t>(B) * C_kv);
        std::vector<__nv_bfloat16> h_vb(static_cast<size_t>(B) * C_kv);
        for (auto& v : h_q)  v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_kr) v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_vr) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : h_kb) v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_vb) v = f32_to_bf16(rand_sym(rng, 0.8f));

        // Independent FP64 CPU Reference
        std::vector<double> ref(static_cast<size_t>(B) * C_q, 0.0);
        for (int b = 0; b < B; ++b) {
            const int q_pos   = anchor_pos + b;
            const int ctx_beg = std::min(anchor_pos, std::max(0, q_pos - (W - 1)));
            const int ctx_cnt = anchor_pos - ctx_beg;
            const int tot_kv  = ctx_cnt + B;
            for (int hq = 0; hq < Hq; ++hq) {
                const int hkv = hq / gqa;
                const __nv_bfloat16* qv = &h_q[(static_cast<size_t>(b) * Hq + hq) * D];
                std::vector<double> sc(tot_kv);
                double mx = -1e30;
                for (int idx = 0; idx < tot_kv; ++idx) {
                    const __nv_bfloat16* kv = (idx < ctx_cnt)
                        ? &h_kr[(static_cast<size_t>(hkv) * rcap + ((ctx_beg + idx) % rcap)) * D]
                        : &h_kb[(static_cast<size_t>(idx - ctx_cnt) * Hkv + hkv) * D];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf16_to_f32(qv[d])) * static_cast<double>(bf16_to_f32(kv[d]));
                    }
                    sc[idx] = dot * scale;
                    if (sc[idx] > mx) mx = sc[idx];
                }
                double sw = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); sw += x; }
                double* ov = &ref[(static_cast<size_t>(b) * Hq + hq) * D];
                for (int idx = 0; idx < tot_kv; ++idx) {
                    const double w = sc[idx] / sw;
                    const __nv_bfloat16* vv = (idx < ctx_cnt)
                        ? &h_vr[(static_cast<size_t>(hkv) * rcap + ((ctx_beg + idx) % rcap)) * D]
                        : &h_vb[(static_cast<size_t>(idx - ctx_cnt) * Hkv + hkv) * D];
                    for (int d = 0; d < D; ++d) ov[d] += w * static_cast<double>(bf16_to_f32(vv[d]));
                }
            }
        }

        optc::StaticVramArena arena(64ULL << 20);
        auto* d_q      = arena.alloc_typed<__nv_bfloat16>(h_q.size());
        auto* d_kr     = arena.alloc_typed<__nv_bfloat16>(h_kr.size());
        auto* d_vr     = arena.alloc_typed<__nv_bfloat16>(h_vr.size());
        auto* d_kb     = arena.alloc_typed<__nv_bfloat16>(h_kb.size());
        auto* d_vb     = arena.alloc_typed<__nv_bfloat16>(h_vb.size());
        auto* d_out_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * C_q);
        auto* d_out_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * C_q);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        const int32_t h_apos = anchor_pos;

        OPTC_CK(cudaMemcpy(d_q,    h_q.data(),  h_q.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kr,   h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr,   h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kb,   h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vb,   h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos, &h_apos,     sizeof(int32_t),                     cudaMemcpyHostToDevice));

        // Wave M3 ON
        optc::kernels::optc_set_muse_dflash_attn_m3(true);
        optc::kernels::launch_dflash2_noncausal_swa_attn(
            d_q, d_kr, d_vr, d_kb, d_vb, d_out_m3, d_apos, B, Hq, Hkv, W, nullptr, ring_cap);
        // Wave M2 fallback (OPTC_MUSE_DFLASH_ATTN_M3=0)
        optc::kernels::optc_set_muse_dflash_attn_m3(false);
        optc::kernels::launch_dflash2_noncausal_swa_attn(
            d_q, d_kr, d_vr, d_kb, d_vb, d_out_m2, d_apos, B, Hq, Hkv, W, nullptr, ring_cap);
        optc::kernels::optc_set_muse_dflash_attn_m3(true);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_m3(static_cast<size_t>(B) * C_q), got_m2(static_cast<size_t>(B) * C_q);
        OPTC_CK(cudaMemcpy(got_m3.data(), d_out_m3, got_m3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_m2.data(), d_out_m2, got_m2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got_m3, ref, 0.003, 0.99999, tag);

        std::vector<double> ref_m2(got_m2.size());
        for (size_t i = 0; i < got_m2.size(); ++i) ref_m2[i] = static_cast<double>(bf16_to_f32(got_m2[i]));
        char vs_lbl[96];
        snprintf(vs_lbl, sizeof(vs_lbl), "%s_vs_M2", tag);
        check_bf16_parity(got_m3, ref_m2, 0.003, 0.99999, vs_lbl);

        // 10x CUDA Graph Determinism at pos=2048
        if (anchor_pos == 2048 && W == 2048) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_noncausal_swa_attn(
                d_q, d_kr, d_vr, d_kb, d_vb, d_out_m3, d_apos, B, Hq, Hkv, W, st, ring_cap);
            OPTC_CK(cudaStreamEndCapture(st, &graph));
            OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

            std::vector<uint16_t> ref_b(got_m3.size()), cur_b(got_m3.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_out_m3, 0, got_m3.size() * sizeof(uint16_t), st));
                OPTC_CK(cudaGraphLaunch(exec, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cur_b.data(), d_out_m3, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (r == 0) ref_b = cur_b;
                else CHECK(ref_b == cur_b, "%s 10x Graph diff_bits != 0 on replay %d", tag, r);
            }
            OPTC_CK(cudaGraphExecDestroy(exec));
            OPTC_CK(cudaGraphDestroy(graph));
            OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", tag);
        }
    };

    const int positions[] = {16, 200, 1024, 2048, 8192};
    for (int pos : positions) {
        char lbl_w[64], lbl_wb[64];
        snprintf(lbl_w,  sizeof(lbl_w),  "dflash2_swa_m3_32Q8KV_W2048_rc2048_pos%d", pos);
        snprintf(lbl_wb, sizeof(lbl_wb), "dflash2_swa_m3_32Q8KV_W2048_rc2064_pos%d", pos);
        run_case(32, 8, 2048, 2048, 16, pos, lbl_w);
        run_case(32, 8, 2048, 2064, 16, pos, lbl_wb);
    }

    // `muse_mini` (4Q/2KV, W=16, ring_cap=16 & 32)
    run_case(4, 2, 16, 16, 16, 20, "dflash2_swa_m3_mini_4Q2KV_W16_rc16");
    run_case(4, 2, 16, 32, 16, 20, "dflash2_swa_m3_mini_4Q2KV_W16_rc32");
}

// ----------------------------------------------------------------------------
// Test 9 (P1-2): Fused `conv(side=1)+res+rmsnorm`, `W+B` Ring, Vectorized Walk `R=256`
// ----------------------------------------------------------------------------
void test_p1_2_drafter_flatten_and_wb_ring(uint32_t& rng) {
    printf("\n--- Test 9 (P1-2): Fused conv+res+rmsnorm, W+B Ring & R=256 Selector ---\n");
    // 9a. Fused `launch_dflash2_conv_res_norm_bf16` vs unfused 3-launch chain
    //     Tests BOTH `H=4096` (`<256>`) AND real Muse-Glimmer-30B `H=6656` (`<512>`, Salvage #1)!
    auto test_fused_conv_res_norm = [&](int H, const char* h_tag) {
        constexpr int B = 16, G_sz = 16;
        const int G = H / G_sz;
        constexpr float eps = 1e-5f;
        std::vector<__nv_bfloat16> h_x(B * H), h_h0(B * H), h_base(2 * 2 * H), h_del(B * 4 * G);
        std::vector<float> h_nw(H);
        for (auto& v : h_x)    v = f32_to_bf16(rand_sym(rng, 1.0f));
        for (auto& v : h_h0)   v = f32_to_bf16(rand_sym(rng, 1.0f));
        for (auto& v : h_base) v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_del)  v = f32_to_bf16(rand_sym(rng, 0.3f));
        for (auto& v : h_nw)   v = 1.0f + rand_sym(rng, 0.25f);

        optc::StaticVramArena arena(32ULL << 20);
        auto* d_x     = arena.alloc_typed<__nv_bfloat16>(B * H);
        auto* d_base  = arena.alloc_typed<__nv_bfloat16>(2 * 2 * H);
        auto* d_del   = arena.alloc_typed<__nv_bfloat16>(B * 4 * G);
        auto* d_nw    = arena.alloc_typed<float>(H);
        auto* d_h_ref = arena.alloc_typed<__nv_bfloat16>(B * H);
        auto* d_c_ref = arena.alloc_typed<__nv_bfloat16>(B * H);
        auto* d_n_ref = arena.alloc_typed<__nv_bfloat16>(B * H);
        auto* d_h_fus = arena.alloc_typed<__nv_bfloat16>(B * H);
        auto* d_n_fus = arena.alloc_typed<__nv_bfloat16>(B * H);

        OPTC_CK(cudaMemcpy(d_x,     h_x.data(),    h_x.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_base,  h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_del,   h_del.data(),  h_del.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_nw,    h_nw.data(),   H * sizeof(float),                     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_h_ref, h_h0.data(),   h_h0.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_h_fus, h_h0.data(),   h_h0.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));

        // Unfused 3-launch chain
        optc::kernels::launch_dflash2_grouped_conv_apply(d_x, d_base, d_del, d_c_ref, B, H, G_sz, 1);
        optc::kernels::launch_dflash2_add_residual_bf16(d_h_ref, d_c_ref, B * H);
        optc::kernels::launch_rmsnorm_bf16_f32w(d_h_ref, d_nw, d_n_ref, B, H, eps);

        // Fused 1-launch
        optc::kernels::launch_dflash2_conv_res_norm_bf16(d_x, d_base, d_del, d_h_fus, d_nw, d_n_fus, B, H, G_sz, 1, eps);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> href(B * H), hfus(B * H), nref(B * H), nfus(B * H);
        OPTC_CK(cudaMemcpy(href.data(), d_h_ref, href.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hfus.data(), d_h_fus, hfus.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(nref.data(), d_n_ref, nref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(nfus.data(), d_n_fus, nfus.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> href_d(B * H), nref_d(B * H);
        for (size_t i = 0; i < href.size(); ++i) {
            href_d[i] = static_cast<double>(bf16_to_f32(href[i]));
            nref_d[i] = static_cast<double>(bf16_to_f32(nref[i]));
        }
        char lbl_h[80], lbl_x[80], lbl_o1[80];
        snprintf(lbl_h,  sizeof(lbl_h),  "fused_conv_res_norm_%s_Hres_vs_unfused",  h_tag);
        snprintf(lbl_x,  sizeof(lbl_x),  "fused_conv_res_norm_%s_Xnorm_vs_unfused", h_tag);
        snprintf(lbl_o1, sizeof(lbl_o1), "fused_conv_res_norm_%s_final_offset1",    h_tag);
        check_bf16_parity(hfus, href_d, 0.001, 0.999999, lbl_h);
        check_bf16_parity(nfus, nref_d, 0.001, 0.999999, lbl_x);

        // Final-layer mode (`norm_row_offset = 1`: emits b=1..15 into X_norm_out[0..14]!)
        OPTC_CK(cudaMemcpy(d_h_fus, h_h0.data(), h_h0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        optc::kernels::launch_dflash2_conv_res_norm_bf16(
            d_x, d_base, d_del, d_h_fus, d_nw, d_n_fus, B, H, G_sz, 1, eps, nullptr, /*norm_row_offset=*/1);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> nfus_s((B - 1) * H);
        OPTC_CK(cudaMemcpy(nfus_s.data(), d_n_fus, nfus_s.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> nref_s(nref_d.begin() + H, nref_d.end());
        check_bf16_parity(nfus_s, nref_s, 0.001, 0.999999, lbl_o1);

        // 10x CUDA Graph Determinism on fused conv+res+norm
        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dflash2_conv_res_norm_bf16(
            d_x, d_base, d_del, d_h_fus, d_nw, d_n_fus, B, H, G_sz, 1, eps, st);
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));
        std::vector<uint16_t> ref_b(B * H), cur_b(B * H);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemcpyAsync(d_h_fus, h_h0.data(), h_h0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaMemsetAsync(d_n_fus, 0, B * H * sizeof(__nv_bfloat16), st));
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_n_fus, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "fused_conv_res_norm %s 10x Graph diff_bits != 0 on replay %d", h_tag, r);
        }
        OPTC_CK(cudaGraphExecDestroy(exec));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] 10x CUDA Graph Determinism (fused_conv_res_norm_%s -> diff_bits == 0)\n", h_tag);
    };
    test_fused_conv_res_norm(4096, "H4096");
    test_fused_conv_res_norm(6656, "H6656");

    // 9b. `W + B` zero-rollback ring_cap test on `ctx_kv_prep_ring` + `swa_ring_backup`/`restore_tail`
    {
        constexpr int Hkv = 8, W = 32, B = 16, rcap = W + B, D = 128, pos_base = 44, n_commit = 5;
        const size_t ring_n = static_cast<size_t>(Hkv) * rcap * D;
        std::vector<uint16_t> h_k0(ring_n), h_v0(ring_n), h_kn(ring_n), h_vn(ring_n);
        for (size_t i = 0; i < ring_n; ++i) {
            h_k0[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            h_v0[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            h_kn[i] = static_cast<uint16_t>(h_k0[i] ^ 0xA55Au);
            h_vn[i] = static_cast<uint16_t>(h_v0[i] ^ 0x5AA5u);
        }
        optc::StaticVramArena arena(8ULL << 20);
        auto* d_kr = arena.alloc_typed<__nv_bfloat16>(ring_n);
        auto* d_vr = arena.alloc_typed<__nv_bfloat16>(ring_n);
        auto* d_kb = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);
        auto* d_vb = arena.alloc_typed<__nv_bfloat16>(B * Hkv * D);
        OPTC_CK(cudaMemcpy(d_kr, h_k0.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr, h_v0.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_swa_ring_backup(d_kr, d_vr, d_kb, d_vb, pos_base, B, Hkv, W, nullptr, rcap);
        OPTC_CK(cudaMemcpy(d_kr, h_kn.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr, h_vn.data(), ring_n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        optc::kernels::launch_dflash2_swa_ring_restore_tail(d_kr, d_vr, d_kb, d_vb, pos_base, n_commit, B, Hkv, W, nullptr, rcap);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<uint16_t> gk(ring_n), gv(ring_n);
        OPTC_CK(cudaMemcpy(gk.data(), d_kr, ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(gv.data(), d_vr, ring_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < B; ++i) {
            const int slot = (pos_base + i) % rcap;
            const bool committed = (i < n_commit);
            for (int h = 0; h < Hkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(h) * rcap + slot) * D + d;
                    CHECK(gk[off] == (committed ? h_kn[off] : h_k0[off]) &&
                          gv[off] == (committed ? h_vn[off] : h_v0[off]),
                          "W+B ring_cap=%d rollback mismatch at i=%d slot=%d", rcap, i, slot);
                }
            }
        }
        printf("  [PASS] W+B ring_cap=%d (W=%d+B=%d) backup/restore -> 0-bit diff\n", rcap, W, B);
    }

    // 9c. Vectorized SMEM-cached CandidateSelector at production `R=256`!
    {
        constexpr int S = 15, K_sel = 16, R = 256, V = 2048;
        const int32_t anchor_tok = 91, anchor_pos = 2048;
        std::vector<float> h_logits(S * V);
        for (auto& v : h_logits) v = rand_sym(rng, 2.0f);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < K_sel; ++k) {
                const int id = (s * 101 + k * 29 + 7) % V;
                h_logits[s * V + id] = 5.0f + 0.04f * static_cast<float>(K_sel - k);
            }
        }
        std::vector<__nv_bfloat16> h_z(S * R), h_pred(V * R), h_succ(V * R);
        for (auto& v : h_z)    v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_pred) v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_succ) v = f32_to_bf16(rand_sym(rng, 0.5f));

        std::vector<int32_t> ref_path(S + 1);
        ref_path[0] = anchor_tok;
        int32_t prev = anchor_tok;
        for (int s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(V);
            for (int id = 0; id < V; ++id) cand.emplace_back(h_logits[s * V + id], id);
            std::partial_sort(cand.begin(), cand.begin() + K_sel, cand.end(),
                [](const auto& a, const auto& b) { return (a.first > b.first) || (a.first == b.first && a.second < b.second); });
            double best_sc = -1e30;
            int32_t best_id = cand[0].second;
            for (int c = 0; c < K_sel; ++c) {
                const int32_t cid = cand[c].second;
                double dot = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_pred[prev * R + r]))
                         * static_cast<double>(bf16_to_f32(h_z[s * R + r]))
                         * static_cast<double>(bf16_to_f32(h_succ[cid * R + r]));
                }
                const double sc = static_cast<double>(cand[c].first) + dot;
                if (sc > best_sc || (sc == best_sc && cid < best_id)) { best_sc = sc; best_id = cid; }
            }
            ref_path[s + 1] = best_id;
            prev = best_id;
        }

        optc::StaticVramArena arena(16ULL << 20);
        auto* d_logits = arena.alloc_typed<float>(S * V);
        auto* d_bval   = arena.alloc_typed<float>(S * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_bidx   = arena.alloc_typed<int32_t>(S * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_cunary = arena.alloc_typed<float>(S * K_sel);
        auto* d_cids   = arena.alloc_typed<int32_t>(S * K_sel);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(S * R);
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(V * R);
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(V * R);
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_temp   = arena.alloc_typed<float>(1);
        auto* d_seed   = arena.alloc_typed<uint64_t>(1);
        auto* d_out    = arena.alloc_typed<int32_t>(S + 1);
        const float h_temp = 0.0f;
        const uint64_t h_seed = 0ULL;
        OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_z,      h_z.data(),      h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pred,   h_pred.data(),   h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_succ,   h_succ.data(),   h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok,   &anchor_tok,     sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos,   &anchor_pos,     sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_temp,   &h_temp,         sizeof(float),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_seed,   &h_seed,         sizeof(uint64_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_candidate_selector_dev(
            d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
            d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<int32_t> got_path(S + 1);
        OPTC_CK(cudaMemcpy(got_path.data(), d_out, (S + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_path == ref_path, "Vectorized SMEM-cached CandidateSelector R=256 mismatch!");
        printf("  [PASS] Vectorized uint4+SMEM CandidateSelector_dev (R=256 -> 100%% exact)\n");
    }
}

// ----------------------------------------------------------------------------
// Test 10: Cold-L2 A/B Benchmarks at `pos=2048, W=2048, T/B=16` on RTX 5090
//   1. P0-2a Target SWA (`32Q/2KV, W=2048, pos=2048, T=16`, 39L = 78 MiB unique KV Cold-L2 Graph)
//   2. P0-2b Drafter Non-Causal SWA (`32Q/8KV, W=2048, pos=2048, B=16`, 5L = 40 MiB unique KV Cold-L2 Graph)
//   3. P1-2 Fused `conv(side=1)+res+rmsnorm` (`B=16, H=4096`, 10x/round Cold-L2 Graph)
// ----------------------------------------------------------------------------
void bench_m3_cold_l2_ab() {
    printf("\n--- Test 10: Cold-L2 A/B Benchmarks (pos=2048, W=2048, T=16, 128 MiB L2 flush) ---\n");
    constexpr int D = 128, W = 2048, T = 16, ITERS = 20;
    optc::StaticVramArena arena(320ULL << 20);
    const size_t flush_n = (128ULL << 20) / sizeof(uint4);
    auto* d_flush = arena.alloc_typed<uint4>(flush_n);

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    auto time_graph_cold_l2 = [&](auto emit_body) -> float {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        OPTC_CK(cudaGraphLaunch(ge, st));
        OPTC_CK(cudaStreamSynchronize(st));

        float sum_ms = 0.0f;
        for (int it = 0; it < ITERS; ++it) {
            m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
            OPTC_CK(cudaStreamSynchronize(st)); // ensure L2 flush fully drains before timing window
            OPTC_CK(cudaEventRecord(e0, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaEventRecord(e1, st));
            OPTC_CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
            sum_ms += ms;
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(gr));
        return sum_ms / ITERS; // milliseconds
    };

    // 1. P0-2a Target SWA (`32Q/2KV, W=2048, pos=2048, T=16`, 39 separate 2 MiB rings = 78 MiB!)
    {
        const size_t mark = arena.save_mark();
        constexpr int Hq = 32, Hkv = 2, NL = 39, C_q = Hq * D, C_kv = Hkv * D;
        constexpr int gate_stride = 2 * C_q + 2 * C_kv, gate_off = C_q + 2 * C_kv;
        const float scale = 3.87f / std::sqrt(128.0f);

        auto* d_q    = arena.alloc_typed<__nv_bfloat16>(T * C_q);
        auto* d_kc   = arena.alloc_typed<__nv_bfloat16>(T * C_kv);
        auto* d_vc   = arena.alloc_typed<__nv_bfloat16>(T * C_kv);
        auto* d_gate = arena.alloc_typed<__nv_bfloat16>(T * gate_stride);
        auto* d_out  = arena.alloc_typed<__nv_bfloat16>(T * C_q);
        auto* d_pos  = arena.alloc_typed<int32_t>(T);
        std::vector<__nv_bfloat16*> d_kr(NL), d_vr(NL);
        for (int l = 0; l < NL; ++l) {
            d_kr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            d_vr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            OPTC_CK(cudaMemset(d_kr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(d_vr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
        }
        std::vector<int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) h_pos[t] = 2048 + t;
        OPTC_CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_q,    0, T * C_q * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_kc,   0, T * C_kv * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_vc,   0, T * C_kv * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_gate, 0, T * gate_stride * sizeof(__nv_bfloat16)));

        const float ms_m2 = time_graph_cold_l2([&]() {
            for (int l = 0; l < NL; ++l) {
                optc::kernels::dense_swa_small_t_tc_kernel<<<dim3(T, Hkv), 128, 0, st>>>(
                    d_q, d_kr[l], d_vr[l], d_kc, d_vc, d_gate, d_out, d_pos,
                    T, Hq, Hkv, W, gate_stride, gate_off, scale);
            }
        });
        const float ms_m3 = time_graph_cold_l2([&]() {
            for (int l = 0; l < NL; ++l) {
                optc::kernels::launch_dense_swa_t16_m3_attn(
                    d_q, d_kr[l], d_vr[l], d_kc, d_vc, d_gate, d_out, d_pos,
                    T, Hq, Hkv, W, gate_stride, gate_off, scale, st);
            }
        });
        printf("  [BENCH Cold-L2 Graph P0-2a Target SWA 32Q/2KV W=2048 pos=2048 T=16 (39L = 78 MiB)]\n");
        printf("    Wave M2 = %6.2f us/L (%5.3f ms/39L) | Wave M3 = %6.2f us/L (%5.3f ms/39L) | speedup = %.2fx\n",
               ms_m2 * 1000.0f / NL, ms_m2, ms_m3 * 1000.0f / NL, ms_m3, ms_m2 / ms_m3);
        CHECK(ms_m3 < ms_m2, "P0-2a Cold-L2 regression: M3=%.3f ms >= M2=%.3f ms", ms_m3, ms_m2);
        arena.rewind(mark);
    }

    // 2. P0-2b Drafter Non-Causal SWA (`32Q/8KV, W=2048, pos=2048, B=16`, 5 separate 8 MiB rings = 40 MiB!)
    {
        const size_t mark = arena.save_mark();
        constexpr int Hq = 32, Hkv = 8, NL = 5, C_q = Hq * D, C_kv = Hkv * D;
        auto* d_q    = arena.alloc_typed<__nv_bfloat16>(T * C_q);
        auto* d_kb   = arena.alloc_typed<__nv_bfloat16>(T * C_kv);
        auto* d_vb   = arena.alloc_typed<__nv_bfloat16>(T * C_kv);
        auto* d_out  = arena.alloc_typed<__nv_bfloat16>(T * C_q);
        auto* d_apos = arena.alloc_typed<int32_t>(1);
        std::vector<__nv_bfloat16*> d_kr(NL), d_vr(NL);
        for (int l = 0; l < NL; ++l) {
            d_kr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            d_vr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            OPTC_CK(cudaMemset(d_kr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(d_vr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
        }
        const int32_t h_apos = 2048;
        OPTC_CK(cudaMemcpy(d_apos, &h_apos, sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_q,  0, T * C_q * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_kb, 0, T * C_kv * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_vb, 0, T * C_kv * sizeof(__nv_bfloat16)));

        const float ms_m2 = time_graph_cold_l2([&]() {
            optc::kernels::optc_set_muse_dflash_attn_m3(false);
            for (int l = 0; l < NL; ++l) {
                optc::kernels::launch_dflash2_noncausal_swa_attn(
                    d_q, d_kr[l], d_vr[l], d_kb, d_vb, d_out, d_apos, T, Hq, Hkv, W, st);
            }
        });
        const float ms_m3 = time_graph_cold_l2([&]() {
            optc::kernels::optc_set_muse_dflash_attn_m3(true);
            for (int l = 0; l < NL; ++l) {
                optc::kernels::launch_dflash2_noncausal_swa_attn(
                    d_q, d_kr[l], d_vr[l], d_kb, d_vb, d_out, d_apos, T, Hq, Hkv, W, st);
            }
        });
        printf("  [BENCH Cold-L2 Graph P0-2b Drafter NonCausal SWA 32Q/8KV W=2048 pos=2048 B=16 (5L = 40 MiB)]\n");
        printf("    Wave M2 = %6.2f us/L (%5.3f ms/5L)  | Wave M3 = %6.2f us/L (%5.3f ms/5L)  | speedup = %.2fx\n",
               ms_m2 * 1000.0f / NL, ms_m2, ms_m3 * 1000.0f / NL, ms_m3, ms_m2 / ms_m3);
        CHECK(ms_m3 < ms_m2, "P0-2b Cold-L2 regression: M3=%.3f ms >= M2=%.3f ms", ms_m3, ms_m2);
        arena.rewind(mark);
    }

    // 3. P1-2 Fused `conv(side=1)+res+rmsnorm` (`B=16, H=6656, G_sz=16`, real Muse-30B 10 sub-layers/round!)
    {
        const size_t mark = arena.save_mark();
        constexpr int H = 6656, G_sz = 16, G = H / G_sz, NSUB = 10;
        auto* d_x    = arena.alloc_typed<__nv_bfloat16>(T * H);
        auto* d_base = arena.alloc_typed<__nv_bfloat16>(2 * 2 * H);
        auto* d_del  = arena.alloc_typed<__nv_bfloat16>(T * 4 * G);
        auto* d_h    = arena.alloc_typed<__nv_bfloat16>(T * H);
        auto* d_c    = arena.alloc_typed<__nv_bfloat16>(T * H);
        auto* d_n    = arena.alloc_typed<__nv_bfloat16>(T * H);
        auto* d_nw   = arena.alloc_typed<float>(H);
        OPTC_CK(cudaMemset(d_x,    0, T * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_base, 0, 2 * 2 * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_del,  0, T * 4 * G * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_h,    0, T * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_nw,   0, H * sizeof(float)));

        const float ms_unfused = time_graph_cold_l2([&]() {
            for (int k = 0; k < NSUB; ++k) {
                optc::kernels::launch_dflash2_grouped_conv_apply(d_x, d_base, d_del, d_c, T, H, G_sz, 1, st);
                optc::kernels::launch_dflash2_add_residual_bf16(d_h, d_c, T * H, st);
                optc::kernels::launch_rmsnorm_bf16_f32w(d_h, d_nw, d_n, T, H, 1e-5f, st);
            }
        });
        const float ms_generic = time_graph_cold_l2([&]() {
            for (int k = 0; k < NSUB; ++k) {
                optc::kernels::dflash2_conv_res_norm_generic_bf16_kernel<<<T, 256, 0, st>>>(
                    d_x, d_base, d_del, d_h, d_nw, d_n, T, H, G_sz, 1, 1e-5f, 0);
            }
        });
        const float ms_fused = time_graph_cold_l2([&]() {
            for (int k = 0; k < NSUB; ++k) {
                optc::kernels::launch_dflash2_conv_res_norm_bf16(d_x, d_base, d_del, d_h, d_nw, d_n, T, H, G_sz, 1, 1e-5f, st);
            }
        });
        printf("  [BENCH Cold-L2 Graph P1-2 Drafter conv(side=1)+res+rmsnorm B=16 H=6656 (10x/round)]\n");
        printf("    Unfused(30x) = %5.2f us/sub (%5.3f ms/10x) | Generic(10x) = %5.2f us/sub (%5.3f ms/10x) | FusedVec512(10x) = %5.2f us/sub (%5.3f ms/10x) | vsGen=%.2fx vsUnf=%.2fx\n",
               ms_unfused * 1000.0f / NSUB, ms_unfused,
               ms_generic * 1000.0f / NSUB, ms_generic,
               ms_fused * 1000.0f / NSUB, ms_fused,
               ms_generic / ms_fused, ms_unfused / ms_fused);
        CHECK(ms_fused < ms_unfused && ms_fused < ms_generic,
              "P1-2 fused vec512 conv+res+norm H=6656 Cold-L2 regression!");
        arena.rewind(mark);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------
// Test 11 (M4-3a): Fast Warp-Level Top-16 Exact Bit-Parity vs Legacy & CPU Ref + 10x Graph
//   - Production Muse-30B V=202,048, S=15, K=16
//   - Adversarial cases: ascending worst-case, exact tie-breaks, clustered top-16,
//     non-vec4 V=2049, sub-16 K=7, and tiny V=9 < K=16
// ----------------------------------------------------------------------------
void test_m4_3a_fast_topk_exactness(uint32_t& rng) {
    printf("\n--- Test 11 (M4-3a): Fast Warp-Level Top-16 Bit-Exact Parity & 10x Graph ---\n");

    auto run_topk_case = [&](int S, int V, int K_sel, int mode, const char* tag) {
        std::vector<float> h_logits(static_cast<size_t>(S) * V);
        if (mode == 0) {
            // Random logits + close top-K values
            for (auto& v : h_logits) v = rand_sym(rng, 5.0f);
            for (int s = 0; s < S; ++s) {
                for (int k = 0; k < std::min(K_sel, V); ++k) {
                    const int id = (s * 1301 + k * 7919 + 37) % V;
                    h_logits[static_cast<size_t>(s) * V + id] = 10.0f + 0.01f * static_cast<float>(k);
                }
            }
        } else if (mode == 1) {
            // Adversarial ascending: every chunk beats current threshold!
            for (int s = 0; s < S; ++s) {
                for (int v = 0; v < V; ++v) {
                    h_logits[static_cast<size_t>(s) * V + v] = static_cast<float>(v) * 0.001f + static_cast<float>(s);
                }
            }
        } else if (mode == 2) {
            // Adversarial ties: many identical maximum values (tests exact lower-index tie-break)
            for (int s = 0; s < S; ++s) {
                for (int v = 0; v < V; ++v) {
                    h_logits[static_cast<size_t>(s) * V + v] = static_cast<float>((v % 11) - 5);
                }
                // Inject 40 exact ties at +9.5f scattered across blocks & within same float4
                for (int j = 0; j < 40 && j * 47 < V; ++j) {
                    h_logits[static_cast<size_t>(s) * V + j * 47] = 9.5f;
                }
                if (V >= 20) {
                    h_logits[static_cast<size_t>(s) * V + 12] = 9.5f;
                    h_logits[static_cast<size_t>(s) * V + 13] = 9.5f;
                    h_logits[static_cast<size_t>(s) * V + 14] = 9.5f;
                    h_logits[static_cast<size_t>(s) * V + 15] = 9.5f;
                }
            }
        } else {
            // Adversarial clustered: all top-16 reside on consecutive indices in ONE thread/warp
            for (auto& v : h_logits) v = -2.0f + rand_sym(rng, 0.5f);
            for (int s = 0; s < S; ++s) {
                const int base = (V > 64) ? (32 + s * 4) % (V - 24) : 0;
                for (int k = 0; k < std::min(K_sel, V - base); ++k) {
                    h_logits[static_cast<size_t>(s) * V + base + k] = 12.0f + static_cast<float>(k) * 0.1f;
                }
            }
        }

        // Exact CPU reference
        std::vector<float>   ref_val(static_cast<size_t>(S) * K_sel, -1e30f);
        std::vector<int32_t> ref_idx(static_cast<size_t>(S) * K_sel, 0);
        for (int s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> row;
            row.reserve(V);
            for (int v = 0; v < V; ++v) row.emplace_back(h_logits[static_cast<size_t>(s) * V + v], v);
            const int take = std::min(K_sel, V);
            std::partial_sort(row.begin(), row.begin() + take, row.end(),
                [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
            for (int k = 0; k < take; ++k) {
                ref_val[static_cast<size_t>(s) * K_sel + k] = row[k].first;
                ref_idx[static_cast<size_t>(s) * K_sel + k] = row[k].second;
            }
        }

        optc::StaticVramArena arena(64ULL << 20);
        auto* d_logits  = arena.alloc_typed<float>(static_cast<size_t>(S) * V);
        auto* d_bval    = arena.alloc_typed<float>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_bidx    = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_val_f   = arena.alloc_typed<float>(static_cast<size_t>(S) * K_sel);
        auto* d_idx_f   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * K_sel);
        auto* d_val_leg = arena.alloc_typed<float>(static_cast<size_t>(S) * K_sel);
        auto* d_idx_leg = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * K_sel);

        OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        optc::kernels::optc_set_muse_dflash_fast_topk(true);
        optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_val_f, d_idx_f, S, K_sel, V);
        optc::kernels::optc_set_muse_dflash_fast_topk(false);
        optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_val_leg, d_idx_leg, S, K_sel, V);
        optc::kernels::optc_set_muse_dflash_fast_topk(true);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<float>   got_vf(static_cast<size_t>(S) * K_sel), got_vl(static_cast<size_t>(S) * K_sel);
        std::vector<int32_t> got_if(static_cast<size_t>(S) * K_sel), got_il(static_cast<size_t>(S) * K_sel);
        OPTC_CK(cudaMemcpy(got_vf.data(), d_val_f,   got_vf.size() * sizeof(float),   cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_if.data(), d_idx_f,   got_if.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_vl.data(), d_val_leg, got_vl.size() * sizeof(float),   cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_il.data(), d_idx_leg, got_il.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < got_vf.size(); ++i) {
            CHECK(got_if[i] == ref_idx[i] && got_vf[i] == ref_val[i],
                  "%s fast vs CPU mismatch at i=%zu: got=(%d,%.6f) ref=(%d,%.6f)",
                  tag, i, got_if[i], got_vf[i], ref_idx[i], ref_val[i]);
            CHECK(got_if[i] == got_il[i] && got_vf[i] == got_vl[i],
                  "%s fast vs legacy mismatch at i=%zu: fast=(%d,%.6f) leg=(%d,%.6f)",
                  tag, i, got_if[i], got_vf[i], got_il[i], got_vl[i]);
        }
        printf("  [PASS] %-44s (S=%2d V=%6d K=%2d -> 100%% bit-exact vs CPU & legacy)\n", tag, S, V, K_sel);

        // 10x CUDA Graph Determinism on production V=202,048 case
        if (V == 202048 && mode == 0) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_val_f, d_idx_f, S, K_sel, V, st);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));

            std::vector<uint32_t> rv(got_vf.size()), cv(got_vf.size());
            std::vector<int32_t>  ri(got_if.size()), ci(got_if.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_val_f, 0, got_vf.size() * sizeof(float), st));
                OPTC_CK(cudaMemsetAsync(d_idx_f, 0, got_if.size() * sizeof(int32_t), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cv.data(), d_val_f, cv.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(ci.data(), d_idx_f, ci.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
                if (r == 0) { rv = cv; ri = ci; }
                else CHECK(rv == cv && ri == ci, "fast_topk 10x Graph diff_bits != 0 on replay %d", r);
            }
            OPTC_CK(cudaGraphExecDestroy(ge));
            OPTC_CK(cudaGraphDestroy(gr));
            OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (fast_topk V=%d S=%d K=%d -> diff_bits == 0)\n", V, S, K_sel);
        }
    };

    run_topk_case(15, 202048, 16, 0, "fast_topk_muse30b_V202048_S15_K16_rand");
    run_topk_case(31, 202048, 16, 0, "fast_topk_muse30b_V202048_S31_K16_rand");
    run_topk_case( 4,  65536, 16, 1, "fast_topk_adversarial_ascending");
    run_topk_case( 4,  65536, 16, 2, "fast_topk_adversarial_exact_ties");
    run_topk_case( 4,  65536, 16, 3, "fast_topk_adversarial_clustered");
    run_topk_case( 5,   2049, 16, 0, "fast_topk_nonvec4_V2049_K16");
    run_topk_case( 5,   4096,  7, 2, "fast_topk_sub16_K7_ties");
    run_topk_case( 3,      9, 16, 0, "fast_topk_tiny_V9_lt_K16");
}

// ----------------------------------------------------------------------------
// Test 12 (M4-3b): Variable Block Size B in {16, 20, 24, 32} Exact Parity & 10x Graph
//   - Verifies compile-time default B=16 (`kDFlash2DefaultBlockSize == 16`) & max B=32
//   - TC Linear (`TILE_M=32`), Vectorized Grouped Conv, QKV Prep + Non-Causal SWA M3,
//     `fill_block_ids`, and `CandidateSelector_dev` for B=20, 24, 32 vs FP64 CPU Ref!
// ----------------------------------------------------------------------------
void test_m4_3b_variable_block_size(uint32_t& rng) {
    printf("\n--- Test 12 (M4-3b): Lossless Variable Block Size B=20/24/32 Parity & 10x Graph ---\n");
    CHECK(optc::kernels::kDFlash2DefaultBlockSize == 16, "Default block size must stay 16");
    CHECK(optc::kernels::kDFlash2MaxBlockSize == 32, "Max block size must be 32");
    if (!std::getenv("OPTC_MUSE_DFLASH_BLOCK_SIZE")) {
        CHECK(optc::kernels::optc_muse_dflash_block_size() == 16, "Default runtime block size must be 16");
    }

    // 12a. BF16 TC Linear (`TILE_M=32`) for T=20, 24, 31, 32 + tail K=80 + 10x Graph at T=32
    {
        struct Case { int T; int N; int K; const char* name; };
        const Case cases[] = {
            {20, 1664, 1024, "dflash2_tc_lin_B20_N1664_K1024"},
            {24, 1664, 1024, "dflash2_tc_lin_B24_N1664_K1024"},
            {31,  256, 1024, "dflash2_tc_lin_S31_N256_K1024"},
            {32, 1664, 1024, "dflash2_tc_lin_B32_N1664_K1024"},
            {27,   37,   80, "dflash2_tc_lin_T27_N37_K80_tail"},
        };
        optc::StaticVramArena arena(32ULL << 20);
        for (const auto& c : cases) {
            const size_t mark = arena.save_mark();
            std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
            std::vector<__nv_bfloat16> h_w(static_cast<size_t>(c.N) * c.K);
            for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 1.0f));
            for (auto& v : h_w) v = f32_to_bf16(rand_sym(rng, 0.25f));

            std::vector<double> ref(static_cast<size_t>(c.T) * c.N, 0.0);
            for (int t = 0; t < c.T; ++t) {
                for (int n = 0; n < c.N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < c.K; ++k) {
                        acc += static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * c.K + k]))
                             * static_cast<double>(bf16_to_f32(h_w[static_cast<size_t>(n) * c.K + k]));
                    }
                    ref[static_cast<size_t>(t) * c.N + n] = acc;
                }
            }
            auto* d_x = arena.alloc_typed<__nv_bfloat16>(h_x.size());
            auto* d_w = arena.alloc_typed<__nv_bfloat16>(h_w.size());
            auto* d_y = arena.alloc_typed<__nv_bfloat16>(ref.size());
            OPTC_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            OPTC_CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_w, d_y, c.T, c.N, c.K);
            OPTC_CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got(ref.size());
            OPTC_CK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            check_bf16_parity(got, ref, 0.003, 0.99999, c.name);

            if (c.T == 32) {
                cudaStream_t st = nullptr;
                OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_w, d_y, c.T, c.N, c.K, st);
                OPTC_CK(cudaStreamEndCapture(st, &gr));
                OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
                std::vector<uint16_t> rb(got.size()), cb(got.size());
                for (int r = 0; r < 10; ++r) {
                    OPTC_CK(cudaMemsetAsync(d_y, 0, got.size() * sizeof(uint16_t), st));
                    OPTC_CK(cudaGraphLaunch(ge, st));
                    OPTC_CK(cudaStreamSynchronize(st));
                    OPTC_CK(cudaMemcpy(cb.data(), d_y, cb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (r == 0) rb = cb;
                    else CHECK(rb == cb, "dflash2_tc_lin_B32 10x Graph diff_bits != 0 on replay %d", r);
                }
                OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
                printf("  [PASS] 10x CUDA Graph Determinism (dflash2_tc_lin_B32 -> diff_bits == 0)\n");
            }
            arena.rewind(mark);
        }
    }

    // 12b. Vectorized Grouped Conv + fill_block_ids + QKV Prep + Non-Causal SWA M3 at B=20, 24, 32
    const int test_Bs[] = {20, 24, 32};
    for (int B : test_Bs) {
        constexpr int Hq = 32, Hkv = 8, D = 128, W = 2048, anchor_pos = 2048;
        const int rcap = W + B;
        const int gqa = Hq / Hkv, C_q = Hq * D, C_kv = Hkv * D;
        const double scale = 1.0 / std::sqrt(128.0);

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(B) * C_q);
        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_kb(static_cast<size_t>(B) * C_kv);
        std::vector<__nv_bfloat16> h_vb(static_cast<size_t>(B) * C_kv);
        for (auto& v : h_q)  v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_kr) v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_vr) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : h_kb) v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_vb) v = f32_to_bf16(rand_sym(rng, 0.8f));

        std::vector<double> ref(static_cast<size_t>(B) * C_q, 0.0);
        for (int b = 0; b < B; ++b) {
            const int q_pos   = anchor_pos + b;
            const int ctx_beg = std::min(anchor_pos, std::max(0, q_pos - (W - 1)));
            const int ctx_cnt = anchor_pos - ctx_beg;
            const int tot_kv  = ctx_cnt + B;
            for (int hq = 0; hq < Hq; ++hq) {
                const int hkv = hq / gqa;
                const __nv_bfloat16* qv = &h_q[(static_cast<size_t>(b) * Hq + hq) * D];
                std::vector<double> sc(tot_kv);
                double mx = -1e30;
                for (int idx = 0; idx < tot_kv; ++idx) {
                    const __nv_bfloat16* kv = (idx < ctx_cnt)
                        ? &h_kr[(static_cast<size_t>(hkv) * rcap + ((ctx_beg + idx) % rcap)) * D]
                        : &h_kb[(static_cast<size_t>(idx - ctx_cnt) * Hkv + hkv) * D];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(bf16_to_f32(qv[d])) * static_cast<double>(bf16_to_f32(kv[d]));
                    sc[idx] = dot * scale;
                    if (sc[idx] > mx) mx = sc[idx];
                }
                double sw = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); sw += x; }
                double* ov = &ref[(static_cast<size_t>(b) * Hq + hq) * D];
                for (int idx = 0; idx < tot_kv; ++idx) {
                    const double w = sc[idx] / sw;
                    const __nv_bfloat16* vv = (idx < ctx_cnt)
                        ? &h_vr[(static_cast<size_t>(hkv) * rcap + ((ctx_beg + idx) % rcap)) * D]
                        : &h_vb[(static_cast<size_t>(idx - ctx_cnt) * Hkv + hkv) * D];
                    for (int d = 0; d < D; ++d) ov[d] += w * static_cast<double>(bf16_to_f32(vv[d]));
                }
            }
        }

        optc::StaticVramArena arena(64ULL << 20);
        auto* d_q      = arena.alloc_typed<__nv_bfloat16>(h_q.size());
        auto* d_kr     = arena.alloc_typed<__nv_bfloat16>(h_kr.size());
        auto* d_vr     = arena.alloc_typed<__nv_bfloat16>(h_vr.size());
        auto* d_kb     = arena.alloc_typed<__nv_bfloat16>(h_kb.size());
        auto* d_vb     = arena.alloc_typed<__nv_bfloat16>(h_vb.size());
        auto* d_out_m3 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(B) * C_q);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_bids   = arena.alloc_typed<int32_t>(B);
        const int32_t h_apos = anchor_pos, h_atok = 1234, mask_id = 201818;

        OPTC_CK(cudaMemcpy(d_q,    h_q.data(),  h_q.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kr,   h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr,   h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kb,   h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vb,   h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos, &h_apos,     sizeof(int32_t),                     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok, &h_atok,     sizeof(int32_t),                     cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_fill_block_ids(d_atok, d_bids, mask_id, B);
        optc::kernels::optc_set_muse_dflash_attn_m3(true);
        optc::kernels::launch_dflash2_noncausal_swa_attn(
            d_q, d_kr, d_vr, d_kb, d_vb, d_out_m3, d_apos, B, Hq, Hkv, W, nullptr, rcap);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<int32_t> got_bids(B);
        OPTC_CK(cudaMemcpy(got_bids.data(), d_bids, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_bids[0] == h_atok, "fill_block_ids B=%d idx 0 mismatch", B);
        for (int i = 1; i < B; ++i) CHECK(got_bids[i] == mask_id, "fill_block_ids B=%d idx %d mismatch", B, i);

        std::vector<__nv_bfloat16> got_m3(static_cast<size_t>(B) * C_q);
        OPTC_CK(cudaMemcpy(got_m3.data(), d_out_m3, got_m3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "dflash2_swa_m3_32Q8KV_W2048_B%d_rc%d", B, rcap);
        check_bf16_parity(got_m3, ref, 0.003, 0.99999, lbl);

        if (B == 32) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_noncausal_swa_attn(
                d_q, d_kr, d_vr, d_kb, d_vb, d_out_m3, d_apos, B, Hq, Hkv, W, st, rcap);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
            std::vector<uint16_t> rb(got_m3.size()), cb(got_m3.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_out_m3, 0, got_m3.size() * sizeof(uint16_t), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb.data(), d_out_m3, cb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (r == 0) rb = cb;
                else CHECK(rb == cb, "dflash2_swa_m3_B32 10x Graph diff_bits != 0 on replay %d", r);
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (dflash2_swa_m3_B32 -> diff_bits == 0)\n");
        }
    }

    // 12c. CandidateSelector_dev at B=24 (S=23) and B=32 (S=31), R=256, greedy + Gumbel
    for (int B : {24, 32}) {
        const int S = B - 1, K_sel = 16, R = 256, V = 2048;
        const int32_t anchor_tok = 55, anchor_pos = 4096;
        std::vector<float> h_logits(static_cast<size_t>(S) * V);
        for (auto& v : h_logits) v = rand_sym(rng, 2.0f);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < K_sel; ++k) {
                const int id = (s * 83 + k * 41 + 11) % V;
                h_logits[static_cast<size_t>(s) * V + id] = 5.0f + 0.04f * static_cast<float>(K_sel - k);
            }
        }
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(S) * R), h_pred(V * R), h_succ(V * R);
        for (auto& v : h_z)    v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_pred) v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_succ) v = f32_to_bf16(rand_sym(rng, 0.5f));

        std::vector<int32_t> ref_path(B);
        ref_path[0] = anchor_tok;
        int32_t prev = anchor_tok;
        const float temp = 0.7f;
        const uint64_t seed = 987654321ULL;
        for (int s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(V);
            for (int id = 0; id < V; ++id) cand.emplace_back(h_logits[static_cast<size_t>(s) * V + id], id);
            std::partial_sort(cand.begin(), cand.begin() + K_sel, cand.end(),
                [](const auto& a, const auto& b) { return (a.first > b.first) || (a.first == b.first && a.second < b.second); });
            double best_sc = -1e30;
            int32_t best_id = cand[0].second;
            for (int c = 0; c < K_sel; ++c) {
                const int32_t cid = cand[c].second;
                double dot = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_pred[prev * R + r]))
                         * static_cast<double>(bf16_to_f32(h_z[s * R + r]))
                         * static_cast<double>(bf16_to_f32(h_succ[cid * R + r]));
                }
                const double sc = (static_cast<double>(cand[c].first) + dot) / static_cast<double>(temp)
                                + static_cast<double>(philox_gumbel_host(seed, static_cast<uint32_t>(anchor_pos + s),
                                                                         static_cast<uint32_t>(cid)));
                if (sc > best_sc || (sc == best_sc && cid < best_id)) { best_sc = sc; best_id = cid; }
            }
            ref_path[s + 1] = best_id;
            prev = best_id;
        }

        optc::StaticVramArena arena(16ULL << 20);
        auto* d_logits = arena.alloc_typed<float>(static_cast<size_t>(S) * V);
        auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_cunary = arena.alloc_typed<float>(static_cast<size_t>(S) * K_sel);
        auto* d_cids   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * K_sel);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S) * R);
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(V * R);
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(V * R);
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_temp   = arena.alloc_typed<float>(1);
        auto* d_seed   = arena.alloc_typed<uint64_t>(1);
        auto* d_out    = arena.alloc_typed<int32_t>(B);
        OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_z,      h_z.data(),      h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pred,   h_pred.data(),   h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_succ,   h_succ.data(),   h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok,   &anchor_tok,     sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos,   &anchor_pos,     sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_temp,   &temp,           sizeof(float),   cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_seed,   &seed,           sizeof(uint64_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_candidate_selector_dev(
            d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
            d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<int32_t> got_path(B);
        OPTC_CK(cudaMemcpy(got_path.data(), d_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_path == ref_path, "CandidateSelector_dev B=%d (S=%d) Gumbel mismatch!", B, S);
        printf("  [PASS] CandidateSelector_dev B=%d (S=%d, R=256, T=0.7 -> 100%% exact)\n", B, S);
    }
}

// ----------------------------------------------------------------------------
// Test 13 (M4-3a/3b): Cold-L2 & Warm-L2 A/B Benchmarks on RTX 5090
//   1. Fast Top-16 + PDL vs Legacy Top-16 (Muse-30B V=202,048, S=15, K=16, R=256)
//   2. Full Drafter Kernel Chain (PDL=0 vs PDL=1, B=16 vs B=24 vs B=32)
//   3. BF16 TC Linear (`kernel_projection` 10x + `hidden_projection` 1x) B=16 vs B=24 vs B=32
// ----------------------------------------------------------------------------
void bench_m4_dflash2_ab() {
    printf("\n--- Test 13 (M4-3a/3b): Cold-L2 A/B Benchmarks (Fast Top-16, PDL, B=16/24/32) ---\n");
    constexpr int ITERS = 20;
    optc::StaticVramArena arena(560ULL << 20);
    const size_t flush_n = (128ULL << 20) / sizeof(uint4);
    auto* d_flush = arena.alloc_typed<uint4>(flush_n);

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    auto time_graph = [&](bool cold_l2, auto emit_body) -> float {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        OPTC_CK(cudaGraphLaunch(ge, st));
        OPTC_CK(cudaStreamSynchronize(st));

        float sum_ms = 0.0f;
        for (int it = 0; it < ITERS; ++it) {
            if (cold_l2) {
                m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
                OPTC_CK(cudaStreamSynchronize(st));
            }
            OPTC_CK(cudaEventRecord(e0, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaEventRecord(e1, st));
            OPTC_CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
            sum_ms += ms;
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(gr));
        return (sum_ms / ITERS) * 1000.0f; // microseconds
    };

    // 1. Top-16 + CandidateSelector_dev A/B at Muse-30B V=202,048, S=15, K=16, R=256
    //    Uses 4 distinct 12.12 MiB logit buffers (48.5 MiB unique Cold-L2) + 20x batched Warm-L2
    //    so Windows WDDM graph-launch floor is amortized out and true GPU kernel latency is measured!
    {
        const size_t mark = arena.save_mark();
        constexpr int S = 15, K_sel = 16, R = 256, V = 202048, N_COLD = 4, N_WARM = 20;
        std::vector<float*> d_logits(N_COLD);
        for (int c = 0; c < N_COLD; ++c) {
            d_logits[c] = arena.alloc_typed<float>(static_cast<size_t>(S) * V);
        }
        auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK);
        auto* d_cunary = arena.alloc_typed<float>(static_cast<size_t>(S) * K_sel);
        auto* d_cids   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * K_sel);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S) * R);
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V) * R);
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V) * R);
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_temp   = arena.alloc_typed<float>(1);
        auto* d_seed   = arena.alloc_typed<uint64_t>(1);
        auto* d_out    = arena.alloc_typed<int32_t>(S + 1);

        std::vector<float> h_log(static_cast<size_t>(S) * V);
        uint32_t brng = 0x13572468u;
        for (auto& x : h_log) x = rand_sym(brng, 4.0f);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < K_sel; ++k) {
                h_log[static_cast<size_t>(s) * V + ((s * 997 + k * 4093) % V)] = 10.0f + 0.1f * k;
            }
        }
        for (int c = 0; c < N_COLD; ++c) {
            OPTC_CK(cudaMemcpy(d_logits[c], h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        OPTC_CK(cudaMemset(d_z,    0, static_cast<size_t>(S) * R * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_pred, 0, static_cast<size_t>(V) * R * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_succ, 0, static_cast<size_t>(V) * R * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_atok, 0, sizeof(int32_t)));
        OPTC_CK(cudaMemset(d_apos, 0, sizeof(int32_t)));
        OPTC_CK(cudaMemset(d_temp, 0, sizeof(float)));
        OPTC_CK(cudaMemset(d_seed, 0, sizeof(uint64_t)));

        const float us_leg_cold = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(false);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int c = 0; c < N_COLD; ++c) {
                optc::kernels::launch_dflash2_topk_unary(d_logits[c], d_bval, d_bidx, d_cunary, d_cids, S, K_sel, V, st);
            }
        }) / N_COLD;
        const float us_fast_cold = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(true);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int c = 0; c < N_COLD; ++c) {
                optc::kernels::launch_dflash2_topk_unary(d_logits[c], d_bval, d_bidx, d_cunary, d_cids, S, K_sel, V, st);
            }
        }) / N_COLD;
        const float us_leg_warm = time_graph(false, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(false);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int r = 0; r < N_WARM; ++r) {
                optc::kernels::launch_dflash2_topk_unary(d_logits[0], d_bval, d_bidx, d_cunary, d_cids, S, K_sel, V, st);
            }
        }) / N_WARM;
        const float us_fast_warm = time_graph(false, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(true);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int r = 0; r < N_WARM; ++r) {
                optc::kernels::launch_dflash2_topk_unary(d_logits[0], d_bval, d_bidx, d_cunary, d_cids, S, K_sel, V, st);
            }
        }) / N_WARM;
        const float us_sel_leg_cold = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(false);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int c = 0; c < N_COLD; ++c) {
                optc::kernels::launch_dflash2_candidate_selector_dev(
                    d_logits[c], d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
                    d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V, st);
            }
        }) / N_COLD;
        const float us_sel_fast_cold = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_fast_topk(true);
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int c = 0; c < N_COLD; ++c) {
                optc::kernels::launch_dflash2_candidate_selector_dev(
                    d_logits[c], d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
                    d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V, st);
            }
        }) / N_COLD;
        optc::kernels::optc_set_muse_dflash_fast_topk(true);
        optc::kernels::optc_set_muse_dflash_pdl(true);

        printf("  [BENCH M4-3a Top-16 V=202,048 S=15 K=16 (Stage1+Stage2, amortized GPU us/call)]\n");
        printf("    Cold-L2 (4x=48.5MiB): Legacy = %6.2f us | FastWarp = %6.2f us | speedup = %.2fx (cut = -%.2f us)\n",
               us_leg_cold, us_fast_cold, us_leg_cold / us_fast_cold, us_leg_cold - us_fast_cold);
        printf("    Warm-L2 (20x post-lm): Legacy = %6.2f us | FastWarp = %6.2f us | speedup = %.2fx (cut = -%.2f us)\n",
               us_leg_warm, us_fast_warm, us_leg_warm / us_fast_warm, us_leg_warm - us_fast_warm);
        printf("  [BENCH M4-3a Full CandidateSelector_dev V=202,048 S=15 K=16 R=256 (Cold-L2 4x)]\n");
        printf("    Legacy = %6.2f us | FastWarp+PDL = %6.2f us | speedup = %.2fx (cut = -%.2f us)\n",
               us_sel_leg_cold, us_sel_fast_cold, us_sel_leg_cold / us_sel_fast_cold, us_sel_leg_cold - us_sel_fast_cold);
        CHECK(us_fast_cold < us_leg_cold && us_fast_warm < us_leg_warm && us_sel_fast_cold < us_sel_leg_cold,
              "M4-3a Fast Top-16 regression vs Legacy!");
        arena.rewind(mark);
    }

    // 2. Full Drafter Non-GEMM/BF16-Linear Chain Cold-L2: PDL=0 vs PDL=1 & B=16 vs B=24 vs B=32
    {
        const size_t mark = arena.save_mark();
        constexpr int H = 6656, G_sz = 16, G = H / G_sz, Hq = 32, Hkv = 8, D = 128, W = 2048, NL = 5;
        constexpr int MaxB = 32, R = 256;
        const int C_q = Hq * D, C_kv = Hkv * D;

        auto* d_x     = arena.alloc_typed<__nv_bfloat16>(MaxB * H);
        auto* d_h     = arena.alloc_typed<__nv_bfloat16>(MaxB * H);
        auto* d_conv  = arena.alloc_typed<__nv_bfloat16>(MaxB * H);
        auto* d_base  = arena.alloc_typed<__nv_bfloat16>(2 * 2 * H);
        auto* d_del   = arena.alloc_typed<__nv_bfloat16>(MaxB * 4 * G);
        auto* d_proj  = arena.alloc_typed<__nv_bfloat16>(4 * G * H);      // 22.15 MiB
        auto* d_hproj = arena.alloc_typed<__nv_bfloat16>(R * H);          // 3.41 MiB
        auto* d_z     = arena.alloc_typed<__nv_bfloat16>(MaxB * R);
        auto* d_qkv   = arena.alloc_typed<__nv_bfloat16>(MaxB * (C_q + 2 * C_kv));
        auto* d_q     = arena.alloc_typed<__nv_bfloat16>(MaxB * C_q);
        auto* d_kb    = arena.alloc_typed<__nv_bfloat16>(MaxB * C_kv);
        auto* d_vb    = arena.alloc_typed<__nv_bfloat16>(MaxB * C_kv);
        auto* d_aout  = arena.alloc_typed<__nv_bfloat16>(MaxB * C_q);
        auto* d_qn    = arena.alloc_typed<float>(D);
        auto* d_kn    = arena.alloc_typed<float>(D);
        auto* d_nw    = arena.alloc_typed<float>(H);
        auto* d_apos  = arena.alloc_typed<int32_t>(1);
        std::vector<__nv_bfloat16*> d_kr(NL), d_vr(NL);
        for (int l = 0; l < NL; ++l) {
            d_kr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            d_vr[l] = arena.alloc_typed<__nv_bfloat16>(Hkv * W * D);
            OPTC_CK(cudaMemset(d_kr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(d_vr[l], 0, Hkv * W * D * sizeof(__nv_bfloat16)));
        }
        const int32_t h_apos = 2048;
        OPTC_CK(cudaMemcpy(d_apos, &h_apos, sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_x,     0, MaxB * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_h,     0, MaxB * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_base,  0, 2 * 2 * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_proj,  0, 4 * G * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_hproj, 0, R * H * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_qkv,   0, MaxB * (C_q + 2 * C_kv) * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_qn,    0, D * sizeof(float)));
        OPTC_CK(cudaMemset(d_kn,    0, D * sizeof(float)));
        OPTC_CK(cudaMemset(d_nw,    0, H * sizeof(float)));

        auto run_chain = [&](int B, bool pdl_en) {
            optc::kernels::optc_set_muse_dflash_pdl(pdl_en);
            for (int l = 0; l < NL; ++l) {
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_proj, d_del, B, 4 * G, H, st);
                optc::kernels::launch_dflash2_grouped_conv_apply(d_x, d_base, d_del, d_conv, B, H, G_sz, 0, st);
                optc::kernels::launch_dflash2_qkv_prep_block(
                    d_qkv, d_qn, d_kn, d_apos, d_q, d_kb, d_vb, B, Hq, Hkv, 500000.0f, 1e-5f, st);
                optc::kernels::launch_dflash2_noncausal_swa_attn(
                    d_q, d_kr[l], d_vr[l], d_kb, d_vb, d_aout, d_apos, B, Hq, Hkv, W, st);
                optc::kernels::launch_dflash2_conv_res_norm_bf16(
                    d_conv, d_base, d_del, d_h, d_nw, d_x, B, H, G_sz, 1, 1e-5f, st, 0);
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_proj, d_del, B, 4 * G, H, st);
                optc::kernels::launch_dflash2_grouped_conv_apply(d_x, d_base, d_del, d_conv, B, H, G_sz, 0, st);
                optc::kernels::launch_dflash2_conv_res_norm_bf16(
                    d_conv, d_base, d_del, d_h, d_nw, d_x, B, H, G_sz, 1, 1e-5f, st, (l + 1 == NL) ? 1 : 0);
            }
            optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_hproj, d_z, B - 1, R, H, st);
        };

        const float us_b16_nopdl = time_graph(true, [&]() { run_chain(16, false); });
        const float us_b16_pdl   = time_graph(true, [&]() { run_chain(16, true); });
        const float us_b24_pdl   = time_graph(true, [&]() { run_chain(24, true); });
        const float us_b32_pdl   = time_graph(true, [&]() { run_chain(32, true); });

        // 10x unique Cold-L2 BF16 TC Linear (`kernel_projection` N=1664 K=6656 = 221.5 MiB total)
        std::vector<__nv_bfloat16*> d_projs(10);
        for (int k = 0; k < 10; ++k) {
            d_projs[k] = arena.alloc_typed<__nv_bfloat16>(4 * G * H);
            OPTC_CK(cudaMemset(d_projs[k], 0, 4 * G * H * sizeof(__nv_bfloat16)));
        }
        const float us_lin16 = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int k = 0; k < 10; ++k) {
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_projs[k], d_del, 16, 4 * G, H, st);
            }
        }) / 10.0f;
        const float us_lin24 = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int k = 0; k < 10; ++k) {
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_projs[k], d_del, 24, 4 * G, H, st);
            }
        }) / 10.0f;
        const float us_lin32 = time_graph(true, [&]() {
            optc::kernels::optc_set_muse_dflash_pdl(true);
            for (int k = 0; k < 10; ++k) {
                optc::kernels::launch_dflash2_bf16_linear_b16(d_x, d_projs[k], d_del, 32, 4 * G, H, st);
            }
        }) / 10.0f;
        optc::kernels::optc_set_muse_dflash_pdl(true);

        printf("  [BENCH M4-3a/3b Full 5L Drafter Kernel Chain (Cold-L2 Graph, W=2048 pos=2048)]\n");
        printf("    B=16 PDL=0 = %6.1f us | B=16 PDL=1 = %6.1f us (delta = %+.1f us) | B=24 PDL=1 = %6.1f us | B=32 PDL=1 = %6.1f us\n",
               us_b16_nopdl, us_b16_pdl, us_b16_pdl - us_b16_nopdl, us_b24_pdl, us_b32_pdl);
        printf("  [BENCH M4-3b Single-Pass BF16 TC kernel_proj (10x unique = 221.5 MiB W, Cold-L2)]\n");
        printf("    B=16 = %5.2f us/call | B=24 = %5.2f us/call | B=32 = %5.2f us/call (ratio B32/B16 = %.2fx)\n",
               us_lin16, us_lin24, us_lin32, us_lin32 / us_lin16);
        arena.rewind(mark);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------
// Host NVFP4 (E2M1 + UE4M3 g16 + FP32 s2) Helper for Wave N1 Draft Head Tests
// ----------------------------------------------------------------------------
inline uint8_t host_f32_to_fp8_e4m3fn(float x) {
    float xf = std::max(-448.0f, std::min(448.0f, x));
    uint32_t u = 0;
    std::memcpy(&u, &xf, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    float ax = 0.0f;
    std::memcpy(&ax, &abs_u, sizeof(ax));
    if (ax < (1.0f / 64.0f)) {
        const uint8_t mag_sub = static_cast<uint8_t>(std::llrint(static_cast<double>(ax) * 512.0));
        return static_cast<uint8_t>(sign | mag_sub);
    }
    const uint32_t mant = abs_u & 0x7FFFFFu;
    const uint32_t bias = 0x7FFFFu + ((mant >> 20) & 1u);
    const uint32_t rnd  = abs_u + bias;
    const int32_t  en   = static_cast<int32_t>((rnd >> 23) & 0xFFu) - 120;
    const uint32_t mn   = (rnd >> 20) & 0x7u;
    const int32_t  comb = std::min((en << 3) | static_cast<int32_t>(mn), 0x7E);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(comb));
}

inline float host_fp8_e4m3fn_to_f32(uint8_t u) {
    const float sign = (u & 0x80u) ? -1.0f : 1.0f;
    const int   exp  = (u >> 3) & 0x0F;
    const float mant = static_cast<float>(u & 0x07);
    if (exp == 0) return sign * mant * (1.0f / 512.0f);
    return sign * (1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7);
}

inline void host_quant_nvfp4_2d(
    const std::vector<float>& w_f32, int V, int H,
    std::vector<uint64_t>& out_q4, std::vector<uint8_t>& out_s1, float& out_s2,
    std::vector<double>& out_deq
) {
    static constexpr float kE2M1Lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const int ng = H / 16;
    float amax = 1e-12f;
    for (float v : w_f32) amax = std::max(amax, std::fabs(v));
    out_s2 = amax / (6.0f * 448.0f);
    out_q4.assign(static_cast<size_t>(V) * ng, 0ULL);
    out_s1.assign(static_cast<size_t>(V) * ng, 0u);
    out_deq.assign(static_cast<size_t>(V) * H, 0.0);

    for (int r = 0; r < V; ++r) {
        for (int g = 0; g < ng; ++g) {
            const float* wp = &w_f32[static_cast<size_t>(r) * H + g * 16];
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) bmax = std::max(bmax, std::fabs(wp[i]));
            const float s1_raw = std::max(1.0f / 512.0f, std::min(448.0f, bmax / (6.0f * out_s2)));
            const uint8_t s1_u8 = host_f32_to_fp8_e4m3fn(s1_raw);
            out_s1[static_cast<size_t>(r) * ng + g] = s1_u8;
            const float sc = std::max(host_fp8_e4m3fn_to_f32(s1_u8) * out_s2, 1e-12f);

            uint64_t packed = 0ULL;
            for (int i = 0; i < 16; ++i) {
                const float xs = wp[i] / sc;
                const uint32_t sgn = (xs < 0.0f) ? 8u : 0u;
                const float ax = std::min(std::fabs(xs), 6.0f);
                uint32_t mag = 7u;
                if      (ax < 0.25f) mag = 0u;
                else if (ax < 0.75f) mag = 1u;
                else if (ax < 1.25f) mag = 2u;
                else if (ax < 1.75f) mag = 3u;
                else if (ax < 2.50f) mag = 4u;
                else if (ax < 3.50f) mag = 5u;
                else if (ax < 5.00f) mag = 6u;
                const uint32_t nib = sgn | mag;
                packed |= (static_cast<uint64_t>(nib) << (i * 4));
                out_deq[static_cast<size_t>(r) * H + g * 16 + i] =
                    static_cast<double>(kE2M1Lut[nib]) * static_cast<double>(sc);
            }
            out_q4[static_cast<size_t>(r) * ng + g] = packed;
        }
    }
}

void check_f32_parity(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    double max_rel_l2, double min_cos, const char* label
) {
    CHECK(got.size() == ref.size(), "%s size mismatch", label);
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    size_t bad_nan_inf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++bad_nan_inf;
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        num += (g - r) * (g - r);
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-46s rel_L2=%.6f cos=%.7f nan_inf=%zu\n", label, rel_l2, cos, bad_nan_inf);
    CHECK(bad_nan_inf == 0 && rel_l2 <= max_rel_l2 && cos >= min_cos,
          "%s failed: nan_inf=%zu rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, bad_nan_inf, rel_l2, max_rel_l2, cos, min_cos);
}

// ----------------------------------------------------------------------------
// Test 14 (Wave N1): NVFP4 Top-48K Draft Head Parity, Global-ID Argmax,
//                    CandidateSelector Remap, and 10x CUDA Graph Determinism
// ----------------------------------------------------------------------------
void test_wave_n1_nvfp4_draft_head_parity_and_graph(uint32_t& rng) {
    printf("\n--- Test 14 (Wave N1): NVFP4 Draft Head Parity, Global-ID Argmax & 10x Graph ---\n");

    struct Case { int T; int V; int H; float mult; const char* tag; };
    const Case cases[] = {
        { 1, 2048, 3072, 1.0f,  "nvfp4_draft_head_T1_V2048_H3072"},
        { 3, 2048, 3072, 1.0f,  "nvfp4_draft_head_T3_V2048_H3072"},
        { 4, 2051, 3072, 0.85f, "nvfp4_draft_head_T4_V2051_H3072_tail"},
        { 8, 2048, 3072, 1.0f,  "nvfp4_draft_head_T8_V2048_H3072"},
        {15, 2048, 3072, 1.0f,  "nvfp4_draft_head_T15_V2048_H3072"},
        {16, 2051, 3072, 1.15f, "nvfp4_draft_head_T16_V2051_H3072_tail"},
        { 5,  512,  192, 1.0f,  "nvfp4_draft_head_T5_V512_H192_fallback"},
    };

    optc::StaticVramArena arena(64ULL << 20);
    for (const auto& c : cases) {
        const size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.H);
        std::vector<float>         h_w_fp16ref(static_cast<size_t>(c.V) * c.H);
        for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : h_w_fp16ref) {
            const __half h = __float2half(rand_sym(rng, 0.12f));
            v = __half2float(h);
        }

        // Plant a distinct winning row per token so argmax is unambiguous across FP16 ref & NVFP4
        std::vector<int32_t> planted_local(c.T);
        for (int t = 0; t < c.T; ++t) {
            const int win_r = (t * 131 + 17) % c.V;
            planted_local[t] = win_r;
            for (int k = 0; k < c.H; ++k) {
                const float xv = bf16_to_f32(h_x[static_cast<size_t>(t) * c.H + k]);
                h_w_fp16ref[static_cast<size_t>(win_r) * c.H + k] =
                    __half2float(__float2half(xv * 0.08f));
            }
        }

        std::vector<uint64_t> h_q4;
        std::vector<uint8_t>  h_s1;
        float                 h_s2 = 1.0f;
        std::vector<double>   h_w_deq;
        host_quant_nvfp4_2d(h_w_fp16ref, c.V, c.H, h_q4, h_s1, h_s2, h_w_deq);

        // Strictly ascending sparse global Tekken vocab IDs in [0..262143]
        std::vector<int32_t> h_vids(c.V);
        for (int r = 0; r < c.V; ++r) {
            h_vids[r] = (r < 64) ? r : (1000 + r * 113);
        }

        // Independent FP64 references: (a) vs exact dequant NVFP4, (b) vs original FP16 weights
        std::vector<double>  ref_nv(static_cast<size_t>(c.T) * c.V, 0.0);
        std::vector<double>  ref_fp16(static_cast<size_t>(c.T) * c.V, 0.0);
        std::vector<int32_t> ref_gids(c.T, 0);
        std::vector<double>  ref_max(c.T, -1e30);
        for (int t = 0; t < c.T; ++t) {
            double best_v = -1e30;
            int32_t best_r = 0;
            for (int r = 0; r < c.V; ++r) {
                double acc_nv = 0.0, acc_f16 = 0.0;
                for (int k = 0; k < c.H; ++k) {
                    const double xv = static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * c.H + k]));
                    acc_nv  += xv * h_w_deq[static_cast<size_t>(r) * c.H + k];
                    acc_f16 += xv * static_cast<double>(h_w_fp16ref[static_cast<size_t>(r) * c.H + k]);
                }
                acc_nv  *= static_cast<double>(c.mult);
                acc_f16 *= static_cast<double>(c.mult);
                ref_nv[static_cast<size_t>(t) * c.V + r]   = acc_nv;
                ref_fp16[static_cast<size_t>(t) * c.V + r] = acc_f16;
                if (acc_nv > best_v || (acc_nv == best_v && r < best_r)) {
                    best_v = acc_nv;
                    best_r = r;
                }
            }
            ref_gids[t] = h_vids[best_r];
            ref_max[t]  = best_v;
        }

        auto* d_x      = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4     = arena.alloc_typed<uint64_t>(h_q4.size());
        auto* d_s1     = arena.alloc_typed<uint8_t>(h_s1.size());
        auto* d_s2     = arena.alloc_typed<float>(1);
        auto* d_vids   = arena.alloc_typed<int32_t>(h_vids.size());
        auto* d_logits = arena.alloc_typed<float>(static_cast<size_t>(c.T) * c.V);
        auto* d_gids   = arena.alloc_typed<int32_t>(c.T);
        auto* d_maxl   = arena.alloc_typed<float>(c.T);

        OPTC_CK(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4,   h_q4.data(),   h_q4.size() * sizeof(uint64_t),     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1,   h_s1.data(),   h_s1.size() * sizeof(uint8_t),      cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2,   &h_s2,         sizeof(float),                      cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vids, h_vids.data(), h_vids.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
            d_x, d_q4, d_s1, d_s2, d_logits, c.T, c.V, c.H, c.mult);
        optc::kernels::launch_dflash2_nvfp4_draft_head_argmax(
            d_x, d_q4, d_s1, d_s2, d_vids, d_gids, c.T, c.V, c.H, d_maxl, nullptr, nullptr, c.mult);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<float>   got_logits(static_cast<size_t>(c.T) * c.V);
        std::vector<int32_t> got_gids(c.T);
        std::vector<float>   got_max(c.T);
        OPTC_CK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_gids.data(),   d_gids,   c.T * sizeof(int32_t),             cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_max.data(),    d_maxl,   c.T * sizeof(float),               cudaMemcpyDeviceToHost));

        check_f32_parity(got_logits, ref_nv, 0.002, 0.99999, c.tag);
        // Also check cosine >= 0.995 vs original unquantized FP16 weights!
        {
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            for (size_t i = 0; i < got_logits.size(); ++i) {
                const double g = got_logits[i], r = ref_fp16[i];
                dot += g * r; n1 += g * g; n2 += r * r;
            }
            const double cos_fp16 = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
            CHECK(cos_fp16 >= 0.995, "%s cosine vs FP16 ref too low: %.6f < 0.995", c.tag, cos_fp16);
        }
        for (int t = 0; t < c.T; ++t) {
            CHECK(got_gids[t] == ref_gids[t],
                  "%s global-ID argmax mismatch at t=%d: got=%d ref=%d", c.tag, t, got_gids[t], ref_gids[t]);
            CHECK(std::fabs(static_cast<double>(got_max[t]) - ref_max[t]) <= 0.05 * (std::fabs(ref_max[t]) + 1.0),
                  "%s max_logit mismatch at t=%d: got=%.4f ref=%.4f", c.tag, t, got_max[t], ref_max[t]);
        }
        printf("  [PASS] %-46s exact global-ID argmax (%d/%d tokens match, cos_fp16>=0.995)\n",
               c.tag, c.T, c.T);
        fflush(stdout);

        // 10x CUDA Graph Determinism (`diff_bits == 0`) on T=1, T=4, T=16
        if (c.T == 1 || c.T == 4 || c.T == 16) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
                d_x, d_q4, d_s1, d_s2, d_logits, c.T, c.V, c.H, c.mult, st);
            optc::kernels::launch_dflash2_nvfp4_draft_head_argmax(
                d_x, d_q4, d_s1, d_s2, d_vids, d_gids, c.T, c.V, c.H, d_maxl, nullptr, nullptr, c.mult, st);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));

            std::vector<uint32_t> rb_lg(got_logits.size()), cb_lg(got_logits.size());
            std::vector<int32_t>  rb_id(c.T), cb_id(c.T);
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_logits, 0, got_logits.size() * sizeof(float), st));
                OPTC_CK(cudaMemsetAsync(d_gids,   0, c.T * sizeof(int32_t), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb_lg.data(), d_logits, cb_lg.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(cb_id.data(), d_gids,   c.T * sizeof(int32_t),           cudaMemcpyDeviceToHost));
                if (r == 0) { rb_lg = cb_lg; rb_id = cb_id; }
                else {
                    CHECK(rb_lg == cb_lg && rb_id == cb_id,
                          "%s 10x Graph diff_bits != 0 on replay %d", c.tag, r);
                }
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (%s logits+argmax -> diff_bits == 0)\n", c.tag);
        }
        arena.rewind(mark);
    }

    // End-to-end CandidateSelector_dev WITH Top-K `vocab_ids` global-ID remapping (S=15, K_sel=32, V_draft=4096 -> V_global=16384)
    {
        const size_t mark = arena.save_mark();
        constexpr int S = 15, K_sel = 32, R = 64, V_draft = 4096, V_global = 16384;
        const int32_t anchor_tok = 9001, anchor_pos = 321;

        std::vector<int32_t> h_vids(V_draft);
        for (int i = 0; i < V_draft; ++i) h_vids[i] = i * 4 + (i & 1);
        std::vector<float> h_logits(static_cast<size_t>(S) * V_draft);
        for (auto& v : h_logits) v = rand_sym(rng, 2.0f);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < K_sel; ++k) {
                const int lid = (s * 113 + k * 79 + 7) % V_draft;
                h_logits[static_cast<size_t>(s) * V_draft + lid] = 6.0f + 0.03f * static_cast<float>(K_sel - k);
            }
        }
        std::vector<__nv_bfloat16> h_z(S * R), h_pred(V_global * R), h_succ(V_global * R);
        for (auto& v : h_z)    v = f32_to_bf16(rand_sym(rng, 0.6f));
        for (auto& v : h_pred) v = f32_to_bf16(rand_sym(rng, 0.6f));
        for (auto& v : h_succ) v = f32_to_bf16(rand_sym(rng, 0.6f));

        const float temp = 0.8f;
        const uint64_t seed = 20261220ULL;
        std::vector<int32_t> ref_path(S + 1);
        ref_path[0] = anchor_tok;
        int32_t prev = anchor_tok;
        for (int s = 0; s < S; ++s) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(V_draft);
            for (int lid = 0; lid < V_draft; ++lid) {
                cand.emplace_back(h_logits[static_cast<size_t>(s) * V_draft + lid], h_vids[lid]);
            }
            std::partial_sort(cand.begin(), cand.begin() + K_sel, cand.end(),
                [](const auto& a, const auto& b) { return (a.first > b.first) || (a.first == b.first && a.second < b.second); });
            double best_sc = -1e30;
            int32_t best_id = cand[0].second;
            for (int c = 0; c < K_sel; ++c) {
                const int32_t gid = cand[c].second;
                double dot = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_pred[static_cast<size_t>(prev) * R + r]))
                         * static_cast<double>(bf16_to_f32(h_z[static_cast<size_t>(s) * R + r]))
                         * static_cast<double>(bf16_to_f32(h_succ[static_cast<size_t>(gid) * R + r]));
                }
                const double sc = (static_cast<double>(cand[c].first) + dot) / static_cast<double>(temp)
                                + static_cast<double>(philox_gumbel_host(seed, static_cast<uint32_t>(anchor_pos + s),
                                                                         static_cast<uint32_t>(gid)));
                if (sc > best_sc || (sc == best_sc && gid < best_id)) { best_sc = sc; best_id = gid; }
            }
            ref_path[s + 1] = best_id;
            prev = best_id;
        }

        auto* d_logits = arena.alloc_typed<float>(h_logits.size());
        auto* d_vids   = arena.alloc_typed<int32_t>(V_draft);
        auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK32);
        auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * 256 * optc::kernels::kDFlash2MaxTopK32);
        auto* d_cunary = arena.alloc_typed<float>(static_cast<size_t>(S) * K_sel);
        auto* d_cids   = arena.alloc_typed<int32_t>(static_cast<size_t>(S) * K_sel);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(h_z.size());
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(h_pred.size());
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(h_succ.size());
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_temp   = arena.alloc_typed<float>(1);
        auto* d_seed   = arena.alloc_typed<uint64_t>(1);
        auto* d_out    = arena.alloc_typed<int32_t>(S + 1);

        OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vids,   h_vids.data(),   V_draft * sizeof(int32_t),       cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_z,      h_z.data(),      h_z.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pred,   h_pred.data(),   h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_succ,   h_succ.data(),   h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok,   &anchor_tok,     sizeof(int32_t),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos,   &anchor_pos,     sizeof(int32_t),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_temp,   &temp,           sizeof(float),    cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_seed,   &seed,           sizeof(uint64_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_candidate_selector_dev(
            d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
            d_atok, d_apos, d_temp, d_seed, d_out, S, K_sel, R, V_draft, nullptr, d_vids, V_global);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<int32_t> got_path(S + 1);
        OPTC_CK(cudaMemcpy(got_path.data(), d_out, (S + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_path == ref_path, "CandidateSelector_dev with vocab_ids global remap mismatch!");
        printf("  [PASS] CandidateSelector_dev + Top-32 vocab_ids remap (V_draft=%d -> V_global=%d, T=0.8 -> 100%% exact)\n",
               V_draft, V_global);
        arena.rewind(mark);
    }
}

// ----------------------------------------------------------------------------
// Test 15 (Wave N1): Cold-L2 Microbenchmark for Top-48K NVFP4 Draft Head
//                    (`V_draft = 49,152, H = 3,072`, `T = 1, 3, 4, 15, 16`)
// ----------------------------------------------------------------------------
void bench_wave_n1_nvfp4_draft_head_cold_l2() {
    printf("\n--- Test 15 (Wave N1): Cold-L2 Microbench Top-48K NVFP4 Draft Head (49152 x 3072) ---\n");
    constexpr int V_draft = 49152;
    constexpr int H       = 3072;
    constexpr int MaxT    = 16;
    constexpr int ITERS   = 25;
    constexpr double kHbmCeilGBs = 1652.0; // RTX 5090 sustained measured HBM ceiling (GB/s)

    optc::StaticVramArena arena(360ULL << 20);
    const size_t flush_n = (128ULL << 20) / sizeof(uint4);
    auto* d_flush = arena.alloc_typed<uint4>(flush_n);

    const size_t w_ng = static_cast<size_t>(V_draft) * (H / 16);
    auto* d_x      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxT) * H);
    auto* d_q4_0   = arena.alloc_typed<uint64_t>(w_ng);
    auto* d_s1_0   = arena.alloc_typed<uint8_t>(w_ng);
    auto* d_q4_1   = arena.alloc_typed<uint64_t>(w_ng);
    auto* d_s1_1   = arena.alloc_typed<uint8_t>(w_ng);
    auto* d_s2     = arena.alloc_typed<float>(1);
    auto* d_vids   = arena.alloc_typed<int32_t>(V_draft);
    auto* d_logits = arena.alloc_typed<float>(static_cast<size_t>(MaxT) * V_draft);
    auto* d_gids   = arena.alloc_typed<int32_t>(MaxT);
    auto* d_maxl   = arena.alloc_typed<float>(MaxT);
    auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(MaxT) * 256 * optc::kernels::kDFlash2MaxTopK32);
    auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxT) * 256 * optc::kernels::kDFlash2MaxTopK32);
    auto* d_cunary = arena.alloc_typed<float>(static_cast<size_t>(MaxT) * optc::kernels::kDFlash2MaxTopK32);
    auto* d_cids   = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxT) * optc::kernels::kDFlash2MaxTopK32);

    OPTC_CK(cudaMemset(d_x,    0x3C, static_cast<size_t>(MaxT) * H * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_q4_0, 0x21, w_ng * sizeof(uint64_t)));
    OPTC_CK(cudaMemset(d_s1_0, 0x38, w_ng * sizeof(uint8_t)));
    OPTC_CK(cudaMemset(d_q4_1, 0x21, w_ng * sizeof(uint64_t)));
    OPTC_CK(cudaMemset(d_s1_1, 0x38, w_ng * sizeof(uint8_t)));
    const float h_s2 = 0.00011335f;
    OPTC_CK(cudaMemcpy(d_s2, &h_s2, sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_vids(V_draft);
    for (int i = 0; i < V_draft; ++i) h_vids[i] = i;
    OPTC_CK(cudaMemcpy(d_vids, h_vids.data(), V_draft * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    // Ramp GPU from idle P8 -> P0 clocks after CPU-heavy Test 14 before measuring cold-L2 latency!
    for (int w = 0; w < 64; ++w) {
        m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
    }
    OPTC_CK(cudaStreamSynchronize(st));

    auto time_cold_graph = [&](auto emit_body) -> double {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        OPTC_CK(cudaGraphLaunch(ge, st));
        OPTC_CK(cudaStreamSynchronize(st));

        std::vector<double> samples_us;
        samples_us.reserve(ITERS);
        for (int it = 0; it < ITERS; ++it) {
            m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaEventRecord(e0, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaEventRecord(e1, st));
            OPTC_CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
            samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(gr));
        std::sort(samples_us.begin(), samples_us.end());
        return samples_us[samples_us.size() / 2]; // median cold-L2 us
    };

    const double w_bytes = static_cast<double>(w_ng) * (8.0 + 1.0); // 84,934,656 B
    for (int T : {1, 3, 4, 15, 16}) {
        // 2x unique 84.9 MB weight banks (169.9 MB > 96 MB L2) amortizes WDDM graph launch floor cleanly
        const double us_logits = time_cold_graph([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
                d_x, d_q4_0, d_s1_0, d_s2, d_logits, T, V_draft, H, 1.0f, st);
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
                d_x, d_q4_1, d_s1_1, d_s2, d_logits, T, V_draft, H, 1.0f, st);
        }) * 0.5;
        const double us_argmax = time_cold_graph([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_argmax(
                d_x, d_q4_0, d_s1_0, d_s2, d_vids, d_gids, T, V_draft, H, d_maxl, nullptr, nullptr, 1.0f, st);
            optc::kernels::launch_dflash2_nvfp4_draft_head_argmax(
                d_x, d_q4_1, d_s1_1, d_s2, d_vids, d_gids, T, V_draft, H, d_maxl, nullptr, nullptr, 1.0f, st);
        }) * 0.5;
        const double lg_bytes = w_bytes + static_cast<double>(T) * H * 2.0 + static_cast<double>(T) * V_draft * 4.0;
        const double am_bytes = w_bytes + static_cast<double>(T) * H * 2.0;
        const double gbs_lg   = (lg_bytes / 1e9) / (us_logits / 1e6);
        const double gbs_am   = (am_bytes / 1e9) / (us_argmax / 1e6);
        printf("  [BENCH N1 T=%2d] Logits = %6.2f us (%7.1f GB/s, %5.1f%% HBM) | FusedArgmax+Remap = %6.2f us (%7.1f GB/s, %5.1f%% HBM)\n",
               T, us_logits, gbs_lg, (gbs_lg / kHbmCeilGBs) * 100.0,
               us_argmax, gbs_am, (gbs_am / kHbmCeilGBs) * 100.0);
    }

    for (int S : {3, 15}) {
        const double us_e2e = time_cold_graph([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
                d_x, d_q4_0, d_s1_0, d_s2, d_logits, S, V_draft, H, 1.0f, st);
            optc::kernels::launch_dflash2_topk_unary(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, S, 32, V_draft, st, d_vids);
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(
                d_x, d_q4_1, d_s1_1, d_s2, d_logits, S, V_draft, H, 1.0f, st);
            optc::kernels::launch_dflash2_topk_unary(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, S, 32, V_draft, st, d_vids);
        }) * 0.5;
        printf("  [BENCH N1 DFlash-2 B=%2d (S=%2d)] DraftHead48K + Top32 + GlobalRemap = %6.2f us (vs 273 us 262K baseline!)\n",
               S + 1, S, us_e2e);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------
// Test 16 (Wave N3): NVFP4 Drafter GEMM Suite (`linear` Split-K, Fused `gate_up_swiglu`,
//                    Batched 5L `kv_slice`, PDL `rmsnorm`) Parity & 10x Graph
// ----------------------------------------------------------------------------
void test_wave_n3_nvfp4_drafter_kernels_parity_and_graph(uint32_t& rng) {
    printf("\n--- Test 16 (Wave N3): NVFP4 Drafter Suite (Split-K, Fused GU+SwiGLU, Batched KV, PDL Norm) ---\n");
    optc::StaticVramArena arena(128ULL << 20);

    // 16a) `launch_dflash2_nvfp4_linear` across T=4, 16, 24, tail N, and Split-K=1/2/4 shapes
    struct LinCase { int T; int N; int K; const char* tag; };
    const LinCase lin_cases[] = {
        { 4,  512,  512, "n3_nvfp4_lin_T4_N512_K512"},
        { 4, 3072, 3072, "n3_nvfp4_lin_T4_N3072_K3072_sk2"},
        { 4, 1024, 4096, "n3_nvfp4_lin_T4_N1024_K4096_sk4"},
        {16, 3072, 3072, "n3_nvfp4_lin_T16_N3072_K3072_sk2"},
        {16, 1024, 4096, "n3_nvfp4_lin_T16_N1024_K4096_sk4"},
        { 7,  525,  512, "n3_nvfp4_lin_T7_N525_K512_tail"},
        {24,  512,  512, "n3_nvfp4_lin_T24_N512_K512_chunked"},
    };
    for (const auto& c : lin_cases) {
        const size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
        std::vector<float>         h_w(static_cast<size_t>(c.N) * c.K);
        for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : h_w) v = rand_sym(rng, 0.2f);

        std::vector<uint64_t> h_q4;
        std::vector<uint8_t>  h_s1;
        float                 h_s2 = 1.0f;
        std::vector<double>   h_w_deq;
        host_quant_nvfp4_2d(h_w, c.N, c.K, h_q4, h_s1, h_s2, h_w_deq);

        std::vector<double> ref(static_cast<size_t>(c.T) * c.N, 0.0);
        for (int t = 0; t < c.T; ++t) {
            for (int n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * c.K + k]))
                         * h_w_deq[static_cast<size_t>(n) * c.K + k];
                }
                ref[static_cast<size_t>(t) * c.N + n] = acc;
            }
        }

        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(h_q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(h_s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, h_q4.data(), h_q4.size() * sizeof(uint64_t),     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size() * sizeof(uint8_t),      cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &h_s2,       sizeof(float),                      cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_nvfp4_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got, ref, 0.005, 0.99998, c.tag);

        // 10x CUDA Graph determinism on Split-K shapes
        if ((c.T == 4 || c.T == 16) && c.K == 4096) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_nvfp4_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K, st);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
            std::vector<uint16_t> rb(got.size()), cb(got.size());
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_y, 0, got.size() * sizeof(__nv_bfloat16), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb.data(), d_y, cb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (r == 0) rb = cb;
                else CHECK(rb == cb, "%s 10x Graph diff_bits != 0 on replay %d", c.tag, r);
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", c.tag);
        }
        arena.rewind(mark);
    }

    // 16b) Fused `launch_dflash2_nvfp4_gate_up_swiglu` (T=4, T=16, and non-multiple-of-32 tail)
    struct GuCase { int T; int I; int K; const char* tag; };
    const GuCase gu_cases[] = {
        { 4, 1024, 1024, "n3_nvfp4_gu_swiglu_T4_I1024_K1024"},
        {16, 1024, 1024, "n3_nvfp4_gu_swiglu_T16_I1024_K1024"},
        { 5,  525,  512, "n3_nvfp4_gu_swiglu_T5_I525_K512_tail"},
    };
    for (const auto& c : gu_cases) {
        const size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
        std::vector<float>         h_w(static_cast<size_t>(2 * c.I) * c.K);
        for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 0.7f));
        for (auto& v : h_w) v = rand_sym(rng, 0.15f);

        std::vector<uint64_t> h_q4;
        std::vector<uint8_t>  h_s1;
        float                 h_s2 = 1.0f;
        std::vector<double>   h_w_deq;
        host_quant_nvfp4_2d(h_w, 2 * c.I, c.K, h_q4, h_s1, h_s2, h_w_deq);

        std::vector<double> ref(static_cast<size_t>(c.T) * c.I, 0.0);
        for (int t = 0; t < c.T; ++t) {
            for (int i = 0; i < c.I; ++i) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const double xv = static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * c.K + k]));
                    ag += xv * h_w_deq[static_cast<size_t>(i) * c.K + k];
                    au += xv * h_w_deq[static_cast<size_t>(c.I + i) * c.K + k];
                }
                const double silu = ag / (1.0 + std::exp(-ag));
                ref[static_cast<size_t>(t) * c.I + i] = silu * au;
            }
        }

        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(h_q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(h_s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.I);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, h_q4.data(), h_q4.size() * sizeof(uint64_t),     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size() * sizeof(uint8_t),      cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &h_s2,       sizeof(float),                      cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.I, c.K);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got(static_cast<size_t>(c.T) * c.I);
        OPTC_CK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got, ref, 0.006, 0.99997, c.tag);
        arena.rewind(mark);
    }

    // 16c) Batched 5-Layer `launch_dflash2_nvfp4_batched_kv_slice` + `launch_dflash2_rmsnorm_bf16_f32w`
    {
        const size_t mark = arena.save_mark();
        constexpr int L = 5, T = 16, N_kv = 512, K = 1024;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * K);
        std::vector<float>         h_nw(K);
        for (auto& v : h_x)  v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : h_nw) v = 1.0f + rand_sym(rng, 0.3f);

        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_xn = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_nw = arena.alloc_typed<float>(K);
        auto* d_ya = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(L) * T * N_kv);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_nw, h_nw.data(), K * sizeof(float),                  cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_x, d_nw, d_xn, T, K, 1e-6f);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_xn(h_x.size());
        OPTC_CK(cudaMemcpy(got_xn.data(), d_xn, got_xn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<double> ref_xn(h_x.size());
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * K + k]));
                ss += xv * xv;
            }
            const double inv = 1.0 / std::sqrt(ss / K + 1e-6);
            for (int k = 0; k < K; ++k) {
                ref_xn[static_cast<size_t>(t) * K + k] =
                    static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * K + k])) * inv * h_nw[k];
            }
        }
        check_bf16_parity(got_xn, ref_xn, 0.005, 0.99999, "n3_dflash2_rmsnorm_pdl_T16_K1024");

        optc::kernels::DFlash2Nvfp4KvSliceBatchDesc desc{};
        desc.n_layers = L;
        std::vector<double> ref_all(static_cast<size_t>(L) * T * N_kv, 0.0);
        for (int l = 0; l < L; ++l) {
            std::vector<float> h_w(static_cast<size_t>(N_kv) * K);
            for (auto& v : h_w) v = rand_sym(rng, 0.2f);
            std::vector<uint64_t> h_q4;
            std::vector<uint8_t>  h_s1;
            float h_s2 = 1.0f;
            std::vector<double> h_w_deq;
            host_quant_nvfp4_2d(h_w, N_kv, K, h_q4, h_s1, h_s2, h_w_deq);

            auto* dq4 = arena.alloc_typed<uint64_t>(h_q4.size());
            auto* ds1 = arena.alloc_typed<uint8_t>(h_s1.size());
            auto* ds2 = arena.alloc_typed<float>(1);
            OPTC_CK(cudaMemcpy(dq4, h_q4.data(), h_q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            OPTC_CK(cudaMemcpy(ds1, h_s1.data(), h_s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
            OPTC_CK(cudaMemcpy(ds2, &h_s2,       sizeof(float),                  cudaMemcpyHostToDevice));
            desc.W_q4[l] = dq4;
            desc.W_s1[l] = ds1;
            desc.W_s2[l] = ds2;

            for (int t = 0; t < T; ++t) {
                for (int n = 0; n < N_kv; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(bf16_to_f32(got_xn[static_cast<size_t>(t) * K + k]))
                             * h_w_deq[static_cast<size_t>(n) * K + k];
                    }
                    ref_all[(static_cast<size_t>(l) * T + t) * N_kv + n] = acc;
                }
            }
        }

        optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_xn, desc, d_ya, T, N_kv, K);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_all(ref_all.size());
        OPTC_CK(cudaMemcpy(got_all.data(), d_ya, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_parity(got_all, ref_all, 0.005, 0.99998, "n3_nvfp4_batched_kv_slice_5L_T16");
        arena.rewind(mark);
    }
}

// ----------------------------------------------------------------------------
// Test 17 (Wave N3): Tree-DFlash2 Phase 1 `dflash2_candidate_selector_tree_kernel`
//                    Exact CPU Parity, Full Topological/Mask/CSR/DFS Fork-Stack
//                    Invariants, and 10x CUDA Graph `diff_bits == 0`
// ----------------------------------------------------------------------------
void test_wave_n3_tree_candidate_selector_parity_and_graph(uint32_t& rng) {
    printf("\n--- Test 17 (Wave N3): Tree-DFlash2 CandidateSelector Tree Parity, Invariants & 10x Graph ---\n");
    optc::StaticVramArena arena(64ULL << 20);

    struct TreeCase {
        int B_verify; int S; int K_sel; int R; int V_draft; int V_global;
        int max_depth; int max_fanout; float tau; bool use_vids; const char* tag;
    };
    const TreeCase cases[] = {
        { 4,  3, 32, 256, 2048,  2048,  3, 6, 1.0f, false, "tree_sel_B4_K32_R256"},
        {16, 15, 32, 256, 4096, 16384, 15, 6, 1.0f, true,  "tree_sel_B16_K32_R256_remap"},
        {32, 15, 32, 256, 4096, 16384,  8, 8, 0.7f, true,  "tree_sel_B32_D8_W8_K32_R256"},
        {16, 15, 16,  64, 2048,  2048, 15, 4, 1.5f, false, "tree_sel_B16_K16_R64_tau1.5"},
        { 8,  7, 32, 256, 2048,  2048,  7, 1, 1.0f, false, "tree_sel_B8_W1_linear_chain"},
    };

    for (const auto& c : cases) {
        const size_t mark = arena.save_mark();
        const int32_t anchor_tok = c.use_vids ? 5121 : 77;
        const int32_t anchor_pos = 1337;

        std::vector<int32_t> h_vids(c.V_draft);
        for (int i = 0; i < c.V_draft; ++i) h_vids[i] = c.use_vids ? (i * 4 + (i & 1)) : i;

        std::vector<float> h_logits(static_cast<size_t>(c.S) * c.V_draft);
        for (auto& v : h_logits) v = rand_sym(rng, 2.0f);
        for (int s = 0; s < c.S; ++s) {
            for (int k = 0; k < c.K_sel; ++k) {
                const int lid = (s * 131 + k * 61 + 9) % c.V_draft;
                // Distinct well-separated logits so FP32 vs FP64 log_softmax cannot flip ties
                h_logits[static_cast<size_t>(s) * c.V_draft + lid] =
                    6.0f - 0.17f * static_cast<float>(k) + rand_sym(rng, 0.03f);
            }
        }
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(c.S) * c.R);
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(c.V_global) * c.R);
        std::vector<__nv_bfloat16> h_succ(static_cast<size_t>(c.V_global) * c.R);
        for (auto& v : h_z)    v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_pred) v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_succ) v = f32_to_bf16(rand_sym(rng, 0.35f));

        // Independent FP64 CPU Reference for Best-First log_softmax Tree Expansion
        struct CpuPoolEnt { double lp; int32_t tok; int32_t par; int32_t dep; bool popped; };
        std::vector<CpuPoolEnt> pool;
        std::vector<int32_t> ref_tok = {anchor_tok};
        std::vector<int32_t> ref_par = {-1};
        std::vector<int32_t> ref_dep = {0};
        std::vector<double>  ref_lp  = {0.0};

        std::vector<std::vector<std::pair<float, int32_t>>> topk_by_step(c.S);
        for (int s = 0; s < c.S; ++s) {
            auto& vec = topk_by_step[s];
            vec.reserve(c.V_draft);
            for (int lid = 0; lid < c.V_draft; ++lid) {
                vec.emplace_back(h_logits[static_cast<size_t>(s) * c.V_draft + lid], h_vids[lid]);
            }
            std::partial_sort(vec.begin(), vec.begin() + c.K_sel, vec.end(),
                [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
            vec.resize(c.K_sel);
        }

        const int D_eff = std::min({c.max_depth, c.S, c.B_verify - 1});
        const int W_eff = std::min({c.max_fanout, c.K_sel, 8});

        auto cpu_expand = [&](int u) {
            const int32_t prev = ref_tok[u];
            const int step = ref_dep[u];
            std::vector<std::pair<double, int32_t>> sc(c.K_sel);
            double mx = -1e30;
            for (int k = 0; k < c.K_sel; ++k) {
                const int32_t gid = topk_by_step[step][k].second;
                double dot = 0.0;
                for (int r = 0; r < c.R; ++r) {
                    dot += static_cast<double>(bf16_to_f32(h_pred[static_cast<size_t>(prev) * c.R + r]))
                         * static_cast<double>(bf16_to_f32(h_z[static_cast<size_t>(step) * c.R + r]))
                         * static_cast<double>(bf16_to_f32(h_succ[static_cast<size_t>(gid) * c.R + r]));
                }
                const double lv = (static_cast<double>(topk_by_step[step][k].first) + dot) / static_cast<double>(c.tau);
                sc[k] = {lv, gid};
                if (lv > mx) mx = lv;
            }
            double se = 0.0;
            for (auto& e : sc) se += std::exp(e.first - mx);
            const double lse = mx + std::log(se);
            for (auto& e : sc) e.first = std::min(0.0, e.first - lse);
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < W_eff; ++k) {
                pool.push_back({ref_lp[u] + sc[k].first, sc[k].second, u, step + 1, false});
            }
        };

        if (c.B_verify > 1 && D_eff > 0) cpu_expand(0);
        for (int n = 1; n < c.B_verify; ++n) {
            int best = -1;
            for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                if (pool[i].popped) continue;
                if (best < 0 ||
                    pool[i].lp > pool[best].lp ||
                    (pool[i].lp == pool[best].lp && (pool[i].dep < pool[best].dep ||
                        (pool[i].dep == pool[best].dep && i < best)))) {
                    best = i;
                }
            }
            if (best < 0) break;
            pool[best].popped = true;
            ref_tok.push_back(pool[best].tok);
            ref_par.push_back(pool[best].par);
            ref_dep.push_back(pool[best].dep);
            ref_lp.push_back(pool[best].lp);
            if (n + 1 < c.B_verify && ref_dep[n] < D_eff) cpu_expand(n);
        }

        auto* d_logits = arena.alloc_typed<float>(h_logits.size());
        auto* d_vids   = arena.alloc_typed<int32_t>(c.V_draft);
        auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(c.S) * 256 * optc::kernels::kDFlash2MaxTopK32);
        auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(c.S) * 256 * optc::kernels::kDFlash2MaxTopK32);
        auto* d_cunary = arena.alloc_typed<float>(static_cast<size_t>(c.S) * c.K_sel);
        auto* d_cids   = arena.alloc_typed<int32_t>(static_cast<size_t>(c.S) * c.K_sel);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(h_z.size());
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(h_pred.size());
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(h_succ.size());
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_plan   = arena.alloc_typed<optc::kernels::DFlash2TreePlanDevice>(1);
        auto* d_ftoks  = arena.alloc_typed<int32_t>(c.B_verify);

        OPTC_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vids,   h_vids.data(),   c.V_draft * sizeof(int32_t),     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_z,      h_z.data(),      h_z.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pred,   h_pred.data(),   h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_succ,   h_succ.data(),   h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok,   &anchor_tok,     sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos,   &anchor_pos,     sizeof(int32_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dflash2_candidate_selector_tree(
            d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
            d_atok, d_apos, d_plan, c.S, c.K_sel, c.R, c.V_draft, c.B_verify,
            c.max_depth, c.max_fanout, c.tau, nullptr,
            c.use_vids ? d_vids : nullptr, c.V_global, d_ftoks);
        OPTC_CK(cudaDeviceSynchronize());

        optc::kernels::DFlash2TreePlanDevice got{};
        std::vector<int32_t> got_ftoks(c.B_verify);
        OPTC_CK(cudaMemcpy(&got, d_plan, sizeof(got), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_ftoks.data(), d_ftoks, c.B_verify * sizeof(int32_t), cudaMemcpyDeviceToHost));

        CHECK(got.size == static_cast<int32_t>(ref_tok.size()) && got.size == c.B_verify,
              "%s size mismatch: got=%d ref=%zu", c.tag, got.size, ref_tok.size());
        CHECK(got.num_forks >= 0 && got.num_forks <= (got.size - 1) / 2,
              "%s fork bound violated: F=%d > (size-1)/2=%d", c.tag, got.num_forks, (got.size - 1) / 2);

        for (int i = 0; i < got.size; ++i) {
            CHECK(got.token_ids[i] == ref_tok[i] && got_ftoks[i] == ref_tok[i],
                  "%s token_ids[%d] mismatch: got=%d ref=%d", c.tag, i, got.token_ids[i], ref_tok[i]);
            CHECK(got.parent_idx[i] == ref_par[i],
                  "%s parent_idx[%d] mismatch: got=%d ref=%d", c.tag, i, got.parent_idx[i], ref_par[i]);
            CHECK(got.depth[i] == ref_dep[i] && got.depth[i] <= D_eff,
                  "%s depth[%d] mismatch: got=%d ref=%d", c.tag, i, got.depth[i], ref_dep[i]);
            CHECK(got.abs_pos[i] == anchor_pos + got.depth[i], "%s abs_pos[%d] mismatch", c.tag, i);
            CHECK(got.kv_slot[i] == anchor_pos + i, "%s kv_slot[%d] mismatch", c.tag, i);
            if (i == 0) {
                CHECK(got.parent_idx[0] == -1 && got.ancestor_mask[0] == 1u, "%s root invariant failed", c.tag);
            } else {
                CHECK(got.parent_idx[i] >= 0 && got.parent_idx[i] < i, "%s topological order failed at %d", c.tag, i);
                const uint32_t exp_mask = got.ancestor_mask[got.parent_idx[i]] | (1u << i);
                CHECK(got.ancestor_mask[i] == exp_mask, "%s ancestor_mask[%d] mismatch", c.tag, i);
            }
            for (int step_k = 1; step_k <= 3; ++step_k) {
                int cur = i, exp_tap = 0;
                for (int s = 0; s < step_k; ++s) {
                    const int p = got.parent_idx[cur];
                    if (p < 0) { exp_tap = -(step_k - s); cur = -1; break; }
                    cur = p;
                }
                if (cur >= 0) exp_tap = cur;
                CHECK(got.conv_tap[i][step_k - 1] == exp_tap, "%s conv_tap[%d][%d] mismatch", c.tag, i, step_k - 1);
            }
        }

        // Verify CSR child adjacency + sibling token uniqueness
        CHECK(got.child_offsets[0] == 0 && got.child_offsets[got.size] == got.size - 1,
              "%s CSR offsets boundary failed", c.tag);
        std::vector<int> seen_child(got.size, 0);
        for (int u = 0; u < got.size; ++u) {
            for (int k = got.child_offsets[u]; k < got.child_offsets[u + 1]; ++k) {
                const int ch = got.children[k];
                CHECK(ch > u && ch < got.size && got.parent_idx[ch] == u, "%s CSR child invalid", c.tag);
                seen_child[ch] += 1;
                for (int k2 = k + 1; k2 < got.child_offsets[u + 1]; ++k2) {
                    CHECK(got.token_ids[ch] != got.token_ids[got.children[k2]],
                          "%s duplicate sibling token under parent %d", c.tag, u);
                }
            }
        }
        for (int i = 1; i < got.size; ++i) CHECK(seen_child[i] == 1, "%s child %d visited %d times", c.tag, i, seen_child[i]);

        // Simulate GDP DFS Fork-Stack schedule and verify EVERY node receives its EXACT parent state!
        int cur_state = -1; // -1 represents pre-round committed S_live
        std::vector<int> fork_buf(static_cast<size_t>(std::max(1, got.num_forks)), -999);
        std::vector<int> visited(got.size, 0);
        for (int step = 0; step < got.size; ++step) {
            const int u = got.dfs_order[step];
            CHECK(u >= 0 && u < got.size && visited[u] == 0, "%s invalid dfs_order[%d]=%d", c.tag, step, u);
            visited[u] = 1;
            const int ld = got.dfs_load_slot[step];
            const int sv = got.dfs_save_slot[step];
            if (ld >= 0) {
                CHECK(ld < got.num_forks, "%s dfs_load_slot OOB", c.tag);
                cur_state = fork_buf[ld];
            }
            CHECK(cur_state == got.parent_idx[u],
                  "%s DFS fork-stack state mismatch at step=%d node=%d: got_state=%d expected_parent=%d",
                  c.tag, step, u, cur_state, got.parent_idx[u]);
            cur_state = u; // advance S by node u
            if (sv >= 0) {
                CHECK(sv < got.num_forks, "%s dfs_save_slot OOB", c.tag);
                fork_buf[sv] = cur_state;
            }
        }
        printf("  [PASS] %-34s size=%2d forks=%2d (max<=%2d) exact CPU + CSR + DFS fork-stack!\n",
               c.tag, got.size, got.num_forks, (got.size - 1) / 2);

        // 10x CUDA Graph Determinism on B=16 and B=32
        if (c.B_verify == 16 || c.B_verify == 32) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_z, d_pred, d_succ,
                d_atok, d_apos, d_plan, c.S, c.K_sel, c.R, c.V_draft, c.B_verify,
                c.max_depth, c.max_fanout, c.tau, st,
                c.use_vids ? d_vids : nullptr, c.V_global, d_ftoks);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));

            std::vector<uint8_t> rb(sizeof(got)), cb(sizeof(got));
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_plan, 0xCC, sizeof(got), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb.data(), d_plan, sizeof(got), cudaMemcpyDeviceToHost));
                if (r == 0) rb = cb;
                else CHECK(rb == cb, "%s 10x Graph diff_bits != 0 on replay %d", c.tag, r);
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", c.tag);
        }
        arena.rewind(mark);
    }
}

// ----------------------------------------------------------------------------
// Test 18 (Wave N3): Tree-Aware Post-Epilogue `launch_dflash2_ingest_ctx_kv_tree`
//                    Exact Parity, Ring Wraparound, Zero Sibling-Collision Guard
//                    (`k >= *d_n_commit` Untouched), and 10x CUDA Graph `diff_bits == 0`
// ----------------------------------------------------------------------------
void test_wave_n3_ingest_ctx_kv_tree_parity_and_graph(uint32_t& rng) {
    printf("\n--- Test 18 (Wave N3): Tree-Aware Post-Epilogue `dflash2_ingest_ctx_kv_tree` Parity & 10x Graph ---\n");
    constexpr int L = 5, H = 512, Hkv = 8, D = 128, N_taps = 5, B_verify = 16, T_cap = 8;
    constexpr int tap_elems = N_taps * H; // 2560
    constexpr int c_kv = 2 * Hkv * D;     // 2048
    constexpr int rcap_swa = 32, rcap_full = 128;
    constexpr float rope_theta = 10000.0f, eps = 1e-6f;
    constexpr uint16_t kSentinel = 0xA55Au;

    optc::StaticVramArena arena(64ULL << 20);

    std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(B_verify) * tap_elems);
    for (auto& v : h_taps) v = f32_to_bf16(rand_sym(rng, 0.7f));

    std::vector<float> h_fc_w(static_cast<size_t>(H) * tap_elems);
    for (auto& v : h_fc_w) v = rand_sym(rng, 0.12f);
    std::vector<uint64_t> h_fc_q4;
    std::vector<uint8_t>  h_fc_s1;
    float h_fc_s2 = 1.0f;
    std::vector<double> h_fc_deq;
    host_quant_nvfp4_2d(h_fc_w, H, tap_elems, h_fc_q4, h_fc_s1, h_fc_s2, h_fc_deq);

    std::vector<float> h_hnw(H);
    for (auto& v : h_hnw) v = 1.0f + rand_sym(rng, 0.25f);

    std::vector<std::vector<double>> h_kv_deq(L);
    std::vector<std::vector<float>>  h_knw(L, std::vector<float>(D));
    optc::kernels::DFlash2IngestTreeDesc desc{};
    desc.n_layers     = L;
    desc.H            = H;
    desc.Hkv          = Hkv;
    desc.n_taps       = N_taps;
    desc.rope_theta   = rope_theta;
    desc.rms_norm_eps = eps;
    desc.fc_is_nvfp4  = true;
    desc.kv_is_nvfp4  = true;
    desc.kv_nvfp4.n_layers = L;
    desc.rings.n_layers    = L;

    auto* d_fc_q4 = arena.alloc_typed<uint64_t>(h_fc_q4.size());
    auto* d_fc_s1 = arena.alloc_typed<uint8_t>(h_fc_s1.size());
    auto* d_fc_s2 = arena.alloc_typed<float>(1);
    auto* d_hnw   = arena.alloc_typed<float>(H);
    OPTC_CK(cudaMemcpy(d_fc_q4, h_fc_q4.data(), h_fc_q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_fc_s1, h_fc_s1.data(), h_fc_s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_fc_s2, &h_fc_s2,       sizeof(float),                     cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_hnw,   h_hnw.data(),   H * sizeof(float),                 cudaMemcpyHostToDevice));
    desc.fc_q4 = d_fc_q4; desc.fc_s1 = d_fc_s1; desc.fc_s2 = d_fc_s2; desc.hidden_norm_w = d_hnw;

    for (int l = 0; l < L; ++l) {
        std::vector<float> h_kvw(static_cast<size_t>(c_kv) * H);
        for (auto& v : h_kvw) v = rand_sym(rng, 0.2f);
        std::vector<uint64_t> q4; std::vector<uint8_t> s1; float s2 = 1.0f;
        host_quant_nvfp4_2d(h_kvw, c_kv, H, q4, s1, s2, h_kv_deq[l]);
        auto* dq4 = arena.alloc_typed<uint64_t>(q4.size());
        auto* ds1 = arena.alloc_typed<uint8_t>(s1.size());
        auto* ds2 = arena.alloc_typed<float>(1);
        OPTC_CK(cudaMemcpy(dq4, q4.data(), q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(ds1, s1.data(), s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(ds2, &s2,       sizeof(float),                cudaMemcpyHostToDevice));
        desc.kv_nvfp4.W_q4[l] = dq4; desc.kv_nvfp4.W_s1[l] = ds1; desc.kv_nvfp4.W_s2[l] = ds2;

        for (int d = 0; d < D; ++d) h_knw[l][d] = 1.0f + rand_sym(rng, 0.25f);
        auto* dknw = arena.alloc_typed<float>(D);
        OPTC_CK(cudaMemcpy(dknw, h_knw[l].data(), D * sizeof(float), cudaMemcpyHostToDevice));

        const int rcap = (l == L - 1) ? rcap_full : rcap_swa;
        desc.rings.k_norm_w[l]   = dknw;
        desc.rings.K_ring[l]     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        desc.rings.V_ring[l]     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        desc.rings.rcap[l]       = rcap;
        desc.rings.apply_rope[l] = (l == L - 1) ? 0u : 1u; // Layer 4 = FULL NoPE!
    }

    auto* d_taps    = arena.alloc_typed<__nv_bfloat16>(h_taps.size());
    auto* d_compact = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T_cap) * tap_elems);
    auto* d_cproj   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T_cap) * H);
    auto* d_ckvall  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(L) * T_cap * c_kv);
    auto* d_wpath   = arena.alloc_typed<int32_t>(T_cap);
    auto* d_ncom    = arena.alloc_typed<int32_t>(1);
    auto* d_pref    = arena.alloc_typed<int32_t>(1);
    OPTC_CK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Non-contiguous winning tree path crossing SWA ring wraparound (`start_pos = 30`, `rcap_swa = 32`, `n_commit = 4`)
    const int32_t h_win_path[T_cap] = {0, 2, 5, 11, 13, 14, 15, 0};
    const int32_t n_commit          = 4;
    const int32_t start_pos         = 30; // slots 30, 31, 0, 1 written; slots 2..29 MUST stay sentinel!
    OPTC_CK(cudaMemcpy(d_wpath, h_win_path, sizeof(h_win_path), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_ncom,  &n_commit,  sizeof(int32_t),    cudaMemcpyHostToDevice));

    // Exact FP64 CPU reference on committed winning path [0..n_commit-1]
    std::vector<double> ref_proj(static_cast<size_t>(n_commit) * H, 0.0);
    for (int k = 0; k < n_commit; ++k) {
        const int src = h_win_path[k];
        std::vector<double> tmp(H, 0.0);
        double ss = 0.0;
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int j = 0; j < tap_elems; ++j) {
                acc += static_cast<double>(bf16_to_f32(h_taps[static_cast<size_t>(src) * tap_elems + j]))
                     * h_fc_deq[static_cast<size_t>(h) * tap_elems + j];
            }
            tmp[h] = acc;
            ss += acc * acc;
        }
        const double inv = 1.0 / std::sqrt(ss / H + static_cast<double>(eps));
        for (int h = 0; h < H; ++h) ref_proj[static_cast<size_t>(k) * H + h] = tmp[h] * inv * h_hnw[h];
    }

    for (bool post_commit : {false, true}) {
        const int32_t pos_ref = post_commit ? (start_pos + n_commit) : start_pos;
        OPTC_CK(cudaMemcpy(d_pref, &pos_ref, sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int l = 0; l < L; ++l) {
            const size_t n_el = static_cast<size_t>(Hkv) * desc.rings.rcap[l] * D;
            std::vector<uint16_t> sent(n_el, kSentinel);
            OPTC_CK(cudaMemcpy(desc.rings.K_ring[l], sent.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
            OPTC_CK(cudaMemcpy(desc.rings.V_ring[l], sent.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }

        optc::kernels::launch_dflash2_ingest_ctx_kv_tree(
            desc, d_taps, d_wpath, d_ncom, d_pref, d_compact, d_cproj, d_ckvall, T_cap, post_commit);
        OPTC_CK(cudaDeviceSynchronize());

        for (int l = 0; l < L; ++l) {
            const int rcap = desc.rings.rcap[l];
            const bool do_rope = (desc.rings.apply_rope[l] != 0);
            const size_t n_el = static_cast<size_t>(Hkv) * rcap * D;
            std::vector<__nv_bfloat16> got_k(n_el), got_v(n_el);
            OPTC_CK(cudaMemcpy(got_k.data(), desc.rings.K_ring[l], n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(got_v.data(), desc.rings.V_ring[l], n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            // Check untouched slots are 100% bit-identical sentinel (ZERO sibling/over-commit corruption!)
            std::vector<bool> written_slot(rcap, false);
            for (int k = 0; k < n_commit; ++k) written_slot[(start_pos + k) % rcap] = true;
            for (int sl = 0; sl < rcap; ++sl) {
                if (written_slot[sl]) continue;
                for (int h = 0; h < Hkv; ++h) {
                    for (int d = 0; d < D; ++d) {
                        const size_t idx = (static_cast<size_t>(h) * rcap + sl) * D + d;
                        uint16_t bk = 0, bv = 0;
                        std::memcpy(&bk, &got_k[idx], 2);
                        std::memcpy(&bv, &got_v[idx], 2);
                        CHECK(bk == kSentinel && bv == kSentinel,
                              "ingest_ctx_kv_tree corrupted untouched slot=%d layer=%d (post=%d)!", sl, l, (int)post_commit);
                    }
                }
            }

            // Check committed slots match FP64 CPU reference
            std::vector<__nv_bfloat16> got_kc(static_cast<size_t>(n_commit) * Hkv * D);
            std::vector<__nv_bfloat16> got_vc(static_cast<size_t>(n_commit) * Hkv * D);
            std::vector<double>        ref_kc(static_cast<size_t>(n_commit) * Hkv * D, 0.0);
            std::vector<double>        ref_vc(static_cast<size_t>(n_commit) * Hkv * D, 0.0);
            for (int k = 0; k < n_commit; ++k) {
                const int pos  = start_pos + k;
                const int slot = pos % rcap;
                for (int h = 0; h < Hkv; ++h) {
                    double kv_raw[D], ss = 0.0;
                    for (int d = 0; d < D; ++d) {
                        double ak = 0.0, av = 0.0;
                        for (int j = 0; j < H; ++j) {
                            const double xj = ref_proj[static_cast<size_t>(k) * H + j];
                            ak += xj * h_kv_deq[l][static_cast<size_t>(h * D + d) * H + j];
                            av += xj * h_kv_deq[l][static_cast<size_t>(Hkv * D + h * D + d) * H + j];
                        }
                        kv_raw[d] = ak;
                        ss += ak * ak;
                        ref_vc[(static_cast<size_t>(k) * Hkv + h) * D + d] = av;
                        got_vc[(static_cast<size_t>(k) * Hkv + h) * D + d] = got_v[(static_cast<size_t>(h) * rcap + slot) * D + d];
                    }
                    const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(eps));
                    for (int d = 0; d < D; ++d) kv_raw[d] *= inv * h_knw[l][d];
                    for (int i = 0; i < 64; ++i) {
                        double k0 = kv_raw[i], k1 = kv_raw[i + 64];
                        if (do_rope) {
                            const double freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 128.0);
                            const double ang  = static_cast<double>(pos) * freq;
                            const double c = std::cos(ang), s = std::sin(ang);
                            const double r0 = k0 * c - k1 * s;
                            const double r1 = k1 * c + k0 * s;
                            k0 = r0; k1 = r1;
                        }
                        ref_kc[(static_cast<size_t>(k) * Hkv + h) * D + i]      = k0;
                        ref_kc[(static_cast<size_t>(k) * Hkv + h) * D + i + 64] = k1;
                        got_kc[(static_cast<size_t>(k) * Hkv + h) * D + i]      = got_k[(static_cast<size_t>(h) * rcap + slot) * D + i];
                        got_kc[(static_cast<size_t>(k) * Hkv + h) * D + i + 64] = got_k[(static_cast<size_t>(h) * rcap + slot) * D + i + 64];
                    }
                }
            }
            if (l == 0 || l == L - 1) {
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "ingest_tree_L%d_%s_post%d_K", l, do_rope ? "RoPE" : "NoPE", (int)post_commit);
                check_bf16_parity(got_kc, ref_kc, 0.008, 0.9999, lbl);
                snprintf(lbl, sizeof(lbl), "ingest_tree_L%d_%s_post%d_V", l, do_rope ? "RoPE" : "NoPE", (int)post_commit);
                check_bf16_parity(got_vc, ref_vc, 0.008, 0.9999, lbl);
            }
        }
    }

    // 10x CUDA Graph Determinism on `launch_dflash2_ingest_ctx_kv_tree`
    {
        const int32_t pos_ref = start_pos + n_commit;
        OPTC_CK(cudaMemcpy(d_pref, &pos_ref, sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dflash2_ingest_ctx_kv_tree(
            desc, d_taps, d_wpath, d_ncom, d_pref, d_compact, d_cproj, d_ckvall, T_cap, true, st);
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));

        const size_t n_k0 = static_cast<size_t>(Hkv) * rcap_swa * D;
        std::vector<uint16_t> rb(n_k0), cb(n_k0);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(desc.rings.K_ring[0], 0x5A, n_k0 * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cb.data(), desc.rings.K_ring[0], n_k0 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) rb = cb;
            else CHECK(rb == cb, "ingest_ctx_kv_tree 10x Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] 10x CUDA Graph Determinism (launch_dflash2_ingest_ctx_kv_tree -> diff_bits == 0)\n");
    }
}

// ----------------------------------------------------------------------------
// Test 19 (Wave N3): Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbenchmark on
//                    Exact Nano 5L DFlash-2 Drafter Shapes (`B=4` and `B=16`)
// ----------------------------------------------------------------------------
void bench_wave_n3_nano_drafter_paired_ab() {
    printf("\n--- Test 19 (Wave N3): Paired Cold-L2 CTL1 -> CAND -> CTL2 Nano 5L Drafter (`B=4` & `B=16`) ---\n");
    constexpr int L = 5, H = 3072, I = 12288, Hq = 24, Hkv = 8, D = 128;
    constexpr int K_conv = 4, G_sz = 16, G = H / G_sz, R = 256, K_sel = 32;
    constexpr int V_dh = 49152, N_taps = 5, W = 4096, MaxB = 16;
    constexpr int c_q = Hq * D, c_kv = 2 * Hkv * D, c_qkv = c_q + c_kv;
    constexpr int ITERS = 25;

    // Total unique 5L NVFP4 + BF16 + 48K head weights ~615 MiB + 128 MiB L2 flush -> 1.1 GiB arena
    optc::StaticVramArena arena(1200ULL << 20);
    const size_t flush_n = (128ULL << 20) / sizeof(uint4);
    auto* d_flush = arena.alloc_typed<uint4>(flush_n);

    struct LayerBufs {
        uint64_t *qkv_q4, *o_q4, *gu_q4, *dn_q4;
        uint8_t  *qkv_s1, *o_s1, *gu_s1, *dn_s1;
        float    *qkv_s2, *o_s2, *gu_s2, *dn_s2;
        __nv_bfloat16 *ac_proj, *ac_base, *mc_proj, *mc_base;
        float *in_nw, *pa_nw, *qn_w, *kn_w;
        __nv_bfloat16 *k_ring, *v_ring;
    };
    std::vector<LayerBufs> layers(L);

    auto alloc_nvfp4 = [&](int N, int K, uint64_t*& q4, uint8_t*& s1, float*& s2) {
        const size_t ng = static_cast<size_t>(N) * (K / 16);
        q4 = arena.alloc_typed<uint64_t>(ng);
        s1 = arena.alloc_typed<uint8_t>(ng);
        s2 = arena.alloc_typed<float>(1);
        OPTC_CK(cudaMemset(q4, 0x21, ng * sizeof(uint64_t)));
        OPTC_CK(cudaMemset(s1, 0x38, ng * sizeof(uint8_t)));
        const float v = 0.0002f;
        OPTC_CK(cudaMemcpy(s2, &v, sizeof(float), cudaMemcpyHostToDevice));
    };

    uint64_t *fc_q4 = nullptr, *dh_q4 = nullptr;
    uint8_t  *fc_s1 = nullptr, *dh_s1 = nullptr;
    float    *fc_s2 = nullptr, *dh_s2 = nullptr;
    alloc_nvfp4(H, N_taps * H, fc_q4, fc_s1, fc_s2);
    alloc_nvfp4(V_dh, H,       dh_q4, dh_s1, dh_s2);

    optc::kernels::DFlash2Nvfp4KvSliceBatchDesc kv_batch{};
    optc::kernels::DFlash2CtxKvRingBatchDesc    ring_batch{};
    kv_batch.n_layers   = L;
    ring_batch.n_layers = L;

    for (int l = 0; l < L; ++l) {
        auto& LB = layers[l];
        alloc_nvfp4(c_qkv, H, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2);
        alloc_nvfp4(H,   c_q, LB.o_q4,   LB.o_s1,   LB.o_s2);
        alloc_nvfp4(2 * I, H, LB.gu_q4,  LB.gu_s1,  LB.gu_s2);
        alloc_nvfp4(H,     I, LB.dn_q4,  LB.dn_s1,  LB.dn_s2);

        LB.ac_proj = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv * G) * H);
        LB.ac_base = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv) * H);
        LB.mc_proj = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv * G) * H);
        LB.mc_base = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv) * H);
        LB.in_nw   = arena.alloc_typed<float>(H);
        LB.pa_nw   = arena.alloc_typed<float>(H);
        LB.qn_w    = arena.alloc_typed<float>(D);
        LB.kn_w    = arena.alloc_typed<float>(D);
        LB.k_ring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * (W + MaxB) * D);
        LB.v_ring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * (W + MaxB) * D);

        OPTC_CK(cudaMemset(LB.ac_proj, 0x3C, static_cast<size_t>(2 * K_conv * G) * H * 2));
        OPTC_CK(cudaMemset(LB.ac_base, 0x3C, static_cast<size_t>(2 * K_conv) * H * 2));
        OPTC_CK(cudaMemset(LB.mc_proj, 0x3C, static_cast<size_t>(2 * K_conv * G) * H * 2));
        OPTC_CK(cudaMemset(LB.mc_base, 0x3C, static_cast<size_t>(2 * K_conv) * H * 2));
        OPTC_CK(cudaMemset(LB.k_ring,  0x3C, static_cast<size_t>(Hkv) * (W + MaxB) * D * 2));
        OPTC_CK(cudaMemset(LB.v_ring,  0x3C, static_cast<size_t>(Hkv) * (W + MaxB) * D * 2));

        kv_batch.W_q4[l] = LB.qkv_q4 + static_cast<size_t>(c_q) * (H / 16);
        kv_batch.W_s1[l] = LB.qkv_s1 + static_cast<size_t>(c_q) * (H / 16);
        kv_batch.W_s2[l] = LB.qkv_s2;

        ring_batch.k_norm_w[l]   = LB.kn_w;
        ring_batch.K_ring[l]     = LB.k_ring;
        ring_batch.V_ring[l]     = LB.v_ring;
        ring_batch.rcap[l]       = W + MaxB;
        ring_batch.apply_rope[l] = (l == L - 1) ? 0u : 1u;
    }

    auto* d_fn_w      = arena.alloc_typed<float>(H);
    auto* d_hn_w      = arena.alloc_typed<float>(H);
    auto* d_sel_hp    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(R) * H);
    auto* d_pred_cb   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_dh) * R);
    auto* d_succ_cb   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_dh) * R);
    auto* d_vids      = arena.alloc_typed<int32_t>(V_dh);
    auto* d_taps      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * N_taps * H);
    auto* d_taps_cmp  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * N_taps * H);
    auto* d_ctx_proj  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_ctx_kvall = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(L) * MaxB * c_kv);
    auto* d_h         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_norm      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_conv_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_delta     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * 2 * K_conv * G);
    auto* d_qkv       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_qkv);
    auto* d_q         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_q);
    auto* d_k         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * Hkv * D);
    auto* d_v         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * Hkv * D);
    auto* d_attn_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_q);
    auto* d_gu        = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * 2 * I);
    auto* d_act       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * I);
    auto* d_sub_out   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_logits    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * V_dh);
    auto* d_sel_z     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * R);
    auto* d_bval      = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * 256 * K_sel);
    auto* d_bidx      = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxB) * 256 * K_sel);
    auto* d_cunary    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * K_sel);
    auto* d_cids      = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxB) * K_sel);
    auto* d_atok      = arena.alloc_typed<int32_t>(1);
    auto* d_apos      = arena.alloc_typed<int32_t>(1);
    auto* d_pos_ids   = arena.alloc_typed<int32_t>(MaxB);
    auto* d_wpath     = arena.alloc_typed<int32_t>(MaxB);
    auto* d_ncom      = arena.alloc_typed<int32_t>(1);
    auto* d_out_toks  = arena.alloc_typed<int32_t>(MaxB);
    auto* d_tree_plan = arena.alloc_typed<optc::kernels::DFlash2TreePlanDevice>(1);
    auto* d_swa_pm    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16);
    auto* d_swa_pl    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16);
    auto* d_swa_po    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16 * D);

    OPTC_CK(cudaMemset(d_h,      0x3C, static_cast<size_t>(MaxB) * H * 2));
    OPTC_CK(cudaMemset(d_taps,   0x3C, static_cast<size_t>(MaxB) * N_taps * H * 2));
    OPTC_CK(cudaMemset(d_sel_hp, 0x3C, static_cast<size_t>(R) * H * 2));
    OPTC_CK(cudaMemset(d_pred_cb, 0x3C, static_cast<size_t>(V_dh) * R * 2));
    OPTC_CK(cudaMemset(d_succ_cb, 0x3C, static_cast<size_t>(V_dh) * R * 2));
    std::vector<int32_t> h_vids(V_dh);
    for (int i = 0; i < V_dh; ++i) h_vids[i] = i;
    OPTC_CK(cudaMemcpy(d_vids, h_vids.data(), V_dh * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int32_t h_atok = 42, h_apos = 64, h_ncom = 4;
    std::vector<int32_t> h_pids(MaxB), h_wp(MaxB);
    for (int i = 0; i < MaxB; ++i) { h_pids[i] = h_apos + i; h_wp[i] = i; }
    OPTC_CK(cudaMemcpy(d_atok,    &h_atok,      sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_apos,    &h_apos,      sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_ncom,    &h_ncom,      sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos_ids, h_pids.data(), MaxB * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wpath,   h_wp.data(),   MaxB * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    // Ramp clocks to P0
    for (int w = 0; w < 64; ++w) {
        m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
    }
    OPTC_CK(cudaStreamSynchronize(st));

    auto time_cold = [&](auto emit_body) -> double {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        OPTC_CK(cudaGraphLaunch(ge, st));
        OPTC_CK(cudaStreamSynchronize(st));

        std::vector<double> us;
        us.reserve(ITERS);
        for (int it = 0; it < ITERS; ++it) {
            m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaEventRecord(e0, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaEventRecord(e1, st));
            OPTC_CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
            us.push_back(static_cast<double>(ms) * 1000.0);
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(gr));
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };

    auto launch_bf16_n2 = [&](const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int T, int N, int K) {
        const int blocks = (N + 7) / 8;
        optc::kernels::dflash2_detail::launch_pdl(
            optc::kernels::optc_muse_dflash_pdl(), dim3(blocks), dim3(256), 0, st,
            optc::kernels::dflash2_bf16_linear_tc_kernel<16>, X, W, Y, T, N, K);
    };

    auto emit_ctl = [&](int B) {
        const int S = B - 1;
        // Exact Wave N2 nemochonk_runner.cu drafter + ctx_kv_ingest call sequence!
        optc::kernels::launch_rmsnorm_bf16_f32w(d_h, layers[0].in_nw, d_norm, B, H, 1e-6f, st);
        for (int l = 0; l < L; ++l) {
            const auto& LB = layers[l];
            launch_bf16_n2(d_norm, LB.ac_proj, d_delta, B, 2 * K_conv * G, H);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.ac_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
            optc::kernels::launch_dflash2_qkv_prep_block(d_qkv, LB.qn_w, LB.kn_w, d_apos, d_q, d_k, d_v, B, Hq, Hkv, 10000.0f, 1e-6f, st, l < L - 1);
            optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, LB.k_ring, LB.v_ring, d_k, d_v, d_attn_out, d_apos, B, Hq, Hkv, W, st, W + MaxB);
            optc::kernels::launch_nvfp4_dense_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.ac_base, d_delta, d_h, LB.pa_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, 0, K_conv);

            launch_bf16_n2(d_norm, LB.mc_proj, d_delta, B, 2 * K_conv * G, H);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.mc_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_gu, B, 2 * I, H, st);
            optc::kernels::launch_swiglu_packed_bf16(d_gu, d_act, B, I, st);
            optc::kernels::launch_nvfp4_dense_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            const float* next_nw = (l + 1 == L) ? d_fn_w : layers[l + 1].in_nw;
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.mc_base, d_delta, d_h, next_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, (l + 1 == L) ? 1 : 0, K_conv);
        }
        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S, V_dh, H, 1.0f, st);
        launch_bf16_n2(d_norm, d_sel_hp, d_sel_z, S, R, H);
        optc::kernels::launch_dflash2_candidate_selector(
            d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
            d_atok, d_apos, d_out_toks, S, K_sel, R, V_dh, 0.0f, 0ULL, st, d_vids, V_dh);
        // Ctx KV ingest (Wave N2: unbatched fc + 5x kv_slice + 5x ctx_kv_prep_ring)
        optc::kernels::launch_nvfp4_dense_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
        optc::kernels::launch_rmsnorm_bf16_f32w(d_ctx_proj, d_hn_w, d_ctx_proj, B, H, 1e-6f, st);
        for (int l = 0; l < L; ++l) {
            optc::kernels::launch_nvfp4_dense_linear(d_ctx_proj, kv_batch.W_q4[l], kv_batch.W_s1[l], kv_batch.W_s2[l], d_ctx_kvall, B, c_kv, H, st);
            optc::kernels::launch_dflash2_ctx_kv_prep_ring(d_ctx_kvall, layers[l].kn_w, d_pos_ids, layers[l].k_ring, layers[l].v_ring, B, Hkv, W, 10000.0f, 1e-6f, st, W + MaxB, l < L - 1);
        }
    };

    auto emit_cand = [&](int B, bool use_tree_sel) {
        const int S = B - 1;
        optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_h, layers[0].in_nw, d_norm, B, H, 1e-6f, st);
        for (int l = 0; l < L; ++l) {
            const auto& LB = layers[l];
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.ac_proj, d_delta, B, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.ac_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
            optc::kernels::launch_dflash2_qkv_prep_block(d_qkv, LB.qn_w, LB.kn_w, d_apos, d_q, d_k, d_v, B, Hq, Hkv, 10000.0f, 1e-6f, st, l < L - 1);
            optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, LB.k_ring, LB.v_ring, d_k, d_v, d_attn_out, d_apos, B, Hq, Hkv, W, st, W + MaxB);
            optc::kernels::launch_dflash2_nvfp4_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.ac_base, d_delta, d_h, LB.pa_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, 0, K_conv);

            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.mc_proj, d_delta, B, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.mc_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_act, B, I, H, st);
            optc::kernels::launch_dflash2_nvfp4_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            const float* next_nw = (l + 1 == L) ? d_fn_w : layers[l + 1].in_nw;
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.mc_base, d_delta, d_h, next_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, (l + 1 == L) ? 1 : 0, K_conv);
        }
        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S, V_dh, H, 1.0f, st);
        optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, d_sel_hp, d_sel_z, S, R, H, st);
        if (use_tree_sel) {
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_tree_plan, S, K_sel, R, V_dh, B, S, 6, 1.0f, st, d_vids, V_dh, d_out_toks);
            optc::kernels::DFlash2IngestTreeDesc idesc{};
            idesc.n_layers = L; idesc.H = H; idesc.Hkv = Hkv; idesc.n_taps = N_taps;
            idesc.rope_theta = 10000.0f; idesc.rms_norm_eps = 1e-6f;
            idesc.fc_is_nvfp4 = true; idesc.fc_q4 = fc_q4; idesc.fc_s1 = fc_s1; idesc.fc_s2 = fc_s2;
            idesc.hidden_norm_w = d_hn_w;
            idesc.kv_is_nvfp4 = true; idesc.kv_nvfp4 = kv_batch; idesc.rings = ring_batch;
            optc::kernels::launch_dflash2_ingest_ctx_kv_tree(
                idesc, d_taps, d_wpath, d_ncom, d_apos, d_taps_cmp, d_ctx_proj, d_ctx_kvall, B, false, st);
        } else {
            optc::kernels::launch_dflash2_candidate_selector(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_out_toks, S, K_sel, R, V_dh, 0.0f, 0ULL, st, d_vids, V_dh);
            optc::kernels::launch_dflash2_nvfp4_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
            optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_ctx_proj, d_hn_w, d_ctx_proj, B, H, 1e-6f, st);
            optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_ctx_proj, kv_batch, d_ctx_kvall, B, c_kv, H, st);
            optc::kernels::launch_dflash2_ctx_kv_prep_ring_batched(d_ctx_kvall, ring_batch, d_pos_ids, B, Hkv, 10000.0f, 1e-6f, st);
        }
    };

    for (int B : {4, 16}) {
        // Strict paired CTL1 -> CAND -> CTL2 (plus CAND_TREE!)
        const double ctl1 = time_cold([&]() { emit_ctl(B); });
        const double cand = time_cold([&]() { emit_cand(B, false); });
        const double tree = time_cold([&]() { emit_cand(B, true); });
        const double ctl2 = time_cold([&]() { emit_ctl(B); });
        const double ctl_mean = 0.5 * (ctl1 + ctl2);
        const double drift_pct = 100.0 * std::fabs(ctl2 - ctl1) / ctl_mean;
        printf("  [PAIRED N3 B=%2d] CTL1=%6.1f us | CAND=%6.1f us (delta=%+6.1f us, %+5.1f%%) | CAND+TREE=%6.1f us (delta=%+6.1f us) | CTL2=%6.1f us (drift=%.2f%%)\n",
               B, ctl1, cand, cand - ctl_mean, 100.0 * (cand - ctl_mean) / ctl_mean,
               tree, tree - ctl_mean, ctl2, drift_pct);
    }

    // Isolated NVFP4+SwiGLU + Per-Component Breakdown (paired A/B) to pinpoint every microsecond!
    for (int B : {4, 16}) {
        const int S = B - 1;
        const double nv_ctl1 = time_cold([&]() {
            for (int l = 0; l < L; ++l) {
                const auto& LB = layers[l];
                optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
                optc::kernels::launch_nvfp4_dense_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
                optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_gu, B, 2 * I, H, st);
                optc::kernels::launch_swiglu_packed_bf16(d_gu, d_act, B, I, st);
                optc::kernels::launch_nvfp4_dense_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            }
            optc::kernels::launch_nvfp4_dense_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
            for (int l = 0; l < L; ++l) {
                optc::kernels::launch_nvfp4_dense_linear(d_ctx_proj, kv_batch.W_q4[l], kv_batch.W_s1[l], kv_batch.W_s2[l], d_ctx_kvall, B, c_kv, H, st);
            }
        });
        const double nv_cand = time_cold([&]() {
            for (int l = 0; l < L; ++l) {
                const auto& LB = layers[l];
                optc::kernels::launch_dflash2_nvfp4_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
                optc::kernels::launch_dflash2_nvfp4_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
                optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_act, B, I, H, st);
                optc::kernels::launch_dflash2_nvfp4_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            }
            optc::kernels::launch_dflash2_nvfp4_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
            optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_ctx_proj, kv_batch, d_ctx_kvall, B, c_kv, H, st);
        });
        const double nv_ctl2 = time_cold([&]() {
            for (int l = 0; l < L; ++l) {
                const auto& LB = layers[l];
                optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
                optc::kernels::launch_nvfp4_dense_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
                optc::kernels::launch_nvfp4_dense_linear(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_gu, B, 2 * I, H, st);
                optc::kernels::launch_swiglu_packed_bf16(d_gu, d_act, B, I, st);
                optc::kernels::launch_nvfp4_dense_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            }
            optc::kernels::launch_nvfp4_dense_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
            for (int l = 0; l < L; ++l) {
                optc::kernels::launch_nvfp4_dense_linear(d_ctx_proj, kv_batch.W_q4[l], kv_batch.W_s1[l], kv_batch.W_s2[l], d_ctx_kvall, B, c_kv, H, st);
            }
        });
        const double nv_ctl = 0.5 * (nv_ctl1 + nv_ctl2);
        const double gbs = (433.52e6 / 1e9) / (nv_cand / 1e6);
        printf("  [NVFP4+SwiGLU B=%2d] CTL=%6.1f us | CAND=%6.1f us (delta=%+6.1f us, eff=%6.1f GB/s = %4.1f%% HBM!)\n",
               B, nv_ctl, nv_cand, nv_cand - nv_ctl, gbs, 100.0 * gbs / 1652.0);

        // Per-component cold-L2 breakdown
        const double t_qkv = time_cold([&]() {
            for (int l = 0; l < L; ++l)
                optc::kernels::launch_dflash2_nvfp4_linear(d_conv_out, layers[l].qkv_q4, layers[l].qkv_s1, layers[l].qkv_s2, d_qkv, B, c_qkv, H, st);
        });
        const double t_op = time_cold([&]() {
            for (int l = 0; l < L; ++l)
                optc::kernels::launch_dflash2_nvfp4_linear(d_attn_out, layers[l].o_q4, layers[l].o_s1, layers[l].o_s2, d_sub_out, B, H, c_q, st);
        });
        const double t_gu = time_cold([&]() {
            for (int l = 0; l < L; ++l)
                optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_conv_out, layers[l].gu_q4, layers[l].gu_s1, layers[l].gu_s2, d_act, B, I, H, st);
        });
        const double t_dn = time_cold([&]() {
            for (int l = 0; l < L; ++l)
                optc::kernels::launch_dflash2_nvfp4_linear(d_act, layers[l].dn_q4, layers[l].dn_s1, layers[l].dn_s2, d_sub_out, B, H, I, st);
        });
        const double t_fc = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_linear(d_taps, fc_q4, fc_s1, fc_s2, d_ctx_proj, B, H, N_taps * H, st);
        });
        const double t_kv = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_ctx_proj, kv_batch, d_ctx_kvall, B, c_kv, H, st);
        });
        const double t_bf16_ctl = time_cold([&]() {
            for (int l = 0; l < L; ++l) {
                launch_bf16_n2(d_norm, layers[l].ac_proj, d_delta, B, 2 * K_conv * G, H);
                launch_bf16_n2(d_norm, layers[l].mc_proj, d_delta, B, 2 * K_conv * G, H);
            }
            launch_bf16_n2(d_norm, d_sel_hp, d_sel_z, S, R, H);
        });
        const double t_bf16_n3 = time_cold([&]() {
            for (int l = 0; l < L; ++l) {
                optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, layers[l].ac_proj, d_delta, B, 2 * K_conv * G, H, st);
                optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, layers[l].mc_proj, d_delta, B, 2 * K_conv * G, H, st);
            }
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, d_sel_hp, d_sel_z, S, R, H, st);
        });
        const double t_hd = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S, V_dh, H, 1.0f, st);
        });
        const double t_sel = time_cold([&]() {
            optc::kernels::launch_dflash2_candidate_selector(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_out_toks, S, K_sel, R, V_dh, 0.0f, 0ULL, st, d_vids, V_dh);
        });
        const double t_tsel = time_cold([&]() {
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_tree_plan, S, K_sel, R, V_dh, B, S, 6, 1.0f, st, d_vids, V_dh, d_out_toks);
        });
        printf("    [BREAKDOWN B=%2d] qkv=%4.1f | o=%4.1f | gu=%5.1f | dn=%5.1f | fc=%4.1f | kv5=%4.1f | bf16=%4.1f->%4.1f | head48k=%4.1f | sel=%4.1f | tree=%4.1f\n",
               B, t_qkv, t_op, t_gu, t_dn, t_fc, t_kv, t_bf16_ctl, t_bf16_n3, t_hd, t_sel, t_tsel);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------
// Test 20 (Wave N5):
//   - Fused `launch_dflash2_prepare_embed_norm0` 0-bit exact parity + 10x Graph
//   - `S=7` vs `S=15` `0-bit exact` tree parity (`B_verify=8`)
//   - Fused `launch_dflash2_nvfp4_draft_head_topk` & `draft_head_selector_tree`
//     `0-bit exact` parity vs unfused (`S=7/B_verify=8` & `S=15/B_verify=16`) + 10x Graph
//   - Self-reducing `launch_dflash2_noncausal_swa_attn` (`BM_Q=32` @ B=8 & `BM_Q=64` @ B=16)
//     across `anchor_pos in {12, 64, 256, 2048}` FP64 parity + 10x Graph
//   - End-to-End 5-Layer `B_draft=8 (S=7)` Drafter + Tree Selector + Fused `ingest_ctx_kv_tree`
//     10x CUDA Graph `diff_bits == 0`
// ----------------------------------------------------------------------------
static __global__ void n5_ref_embed_lookup_kernel(
    const __nv_bfloat16* __restrict__ W_embed,
    const int32_t*       __restrict__ ids,
    __nv_bfloat16*       __restrict__ out,
    int B, int H, int V
) {
    const int b   = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (b >= B || idx >= H) return;
    int32_t tk = ids[b];
    if (tk < 0 || tk >= V) tk = 0;
    out[static_cast<size_t>(b) * H + idx] = W_embed[static_cast<size_t>(tk) * H + idx];
}

static __global__ void n5_ref_prepare_block_kernel(
    const int32_t* __restrict__ d_atok,
    const int32_t* __restrict__ d_apos,
    int32_t*       __restrict__ out_tok,
    int32_t*       __restrict__ out_pos,
    int32_t mask_id, int B
) {
    const int i = threadIdx.x;
    if (i < B) {
        out_tok[i] = (i == 0) ? d_atok[0] : mask_id;
        out_pos[i] = d_apos[0] + i;
    }
}

void test_wave_n5_drafter_parity_and_graph(uint32_t& rng) {
    printf("\n--- Test 20 (Wave N5): Prepare+Embed+Norm0, S=7 vs S=15 0-Bit Tree, Fused DraftHead+TopK, Self-Reducing SWA & B_draft=8 E2E ---\n");
    optc::StaticVramArena arena(256ULL << 20);

    // 20a. Fused `launch_dflash2_prepare_embed_norm0` 0-bit exact parity on H=3072 (`B=8` & `B=16`) + 10x Graph
    {
        const size_t mark = arena.save_mark();
        constexpr int H = 3072, V = 256;
        constexpr int32_t kMaskId = 17;
        constexpr float kEps = 1e-6f;
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(V) * H);
        std::vector<float>         h_nw(H);
        for (auto& v : h_w)  v = f32_to_bf16(rand_sym(rng, 1.5f));
        for (auto& v : h_nw) v = 1.0f + rand_sym(rng, 0.25f);

        auto* d_w    = arena.alloc_typed<__nv_bfloat16>(h_w.size());
        auto* d_nw   = arena.alloc_typed<float>(H);
        auto* d_atok = arena.alloc_typed<int32_t>(1);
        auto* d_apos = arena.alloc_typed<int32_t>(1);
        auto* d_h_ref = arena.alloc_typed<__nv_bfloat16>(16 * H);
        auto* d_n_ref = arena.alloc_typed<__nv_bfloat16>(16 * H);
        auto* d_h_got = arena.alloc_typed<__nv_bfloat16>(16 * H);
        auto* d_n_got = arena.alloc_typed<__nv_bfloat16>(16 * H);
        auto* d_t_ref = arena.alloc_typed<int32_t>(16);
        auto* d_p_ref = arena.alloc_typed<int32_t>(16);
        auto* d_t_got = arena.alloc_typed<int32_t>(16);
        auto* d_p_got = arena.alloc_typed<int32_t>(16);
        OPTC_CK(cudaMemcpy(d_w,  h_w.data(),  h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_nw, h_nw.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        const int32_t h_at = 73, h_ap = 512;
        OPTC_CK(cudaMemcpy(d_atok, &h_at, sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos, &h_ap, sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int B : {8, 16}) {
            n5_ref_prepare_block_kernel<<<1, 32>>>(d_atok, d_apos, d_t_ref, d_p_ref, kMaskId, B);
            n5_ref_embed_lookup_kernel<<<dim3((H + 255) / 256, B), 256>>>(d_w, d_t_ref, d_h_ref, B, H, V);
            optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_h_ref, d_nw, d_n_ref, B, H, kEps);

            optc::kernels::launch_dflash2_prepare_embed_norm0(
                d_w, d_nw, d_atok, d_apos, d_h_got, d_n_got, B, H, V, kMaskId, kEps, nullptr, d_t_got, d_p_got);
            OPTC_CK(cudaDeviceSynchronize());

            std::vector<uint16_t> hr(B * H), hg(B * H), nr(B * H), ng(B * H);
            std::vector<int32_t>  tr(B), tg(B), pr(B), pg(B);
            OPTC_CK(cudaMemcpy(hr.data(), d_h_ref, B * H * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(hg.data(), d_h_got, B * H * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(nr.data(), d_n_ref, B * H * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(ng.data(), d_n_got, B * H * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(tr.data(), d_t_ref, B * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(tg.data(), d_t_got, B * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(pr.data(), d_p_ref, B * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(pg.data(), d_p_got, B * 4, cudaMemcpyDeviceToHost));
            CHECK(hr == hg && nr == ng && tr == tg && pr == pg,
                  "prepare_embed_norm0 B=%d 0-bit mismatch vs unfused!", B);
        }
        // 10x CUDA Graph determinism
        cudaStream_t st = nullptr; cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dflash2_prepare_embed_norm0(
            d_w, d_nw, d_atok, d_apos, d_h_got, d_n_got, 8, H, V, kMaskId, kEps, st, d_t_got, d_p_got);
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        std::vector<uint16_t> ref_b(8 * H), cur_b(8 * H);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_n_got, 0xCC, 8 * H * 2, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_n_got, 8 * H * 2, cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "prepare_embed_norm0 10x Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] 20a: launch_dflash2_prepare_embed_norm0 (H=3072, B=8/16): 0-bit exact + 10x Graph diff_bits==0\n");
        arena.rewind(mark);
    }

    // 20b & 20c. `S=7` vs `S=15` 0-bit exact tree parity + Fused `draft_head_topk` & `draft_head_selector_tree` 0-bit exact!
    {
        const size_t mark = arena.save_mark();
        constexpr int H = 3072, V_dh = 49152, V_glob = 65536, R = 256, K_sel = 32;
        constexpr int S_full = 15, S_lean = 7;

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(S_full) * H);
        for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 0.8f));
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(S_full) * R);
        for (auto& v : h_z) v = f32_to_bf16(rand_sym(rng, 0.5f));

        // Synthetic NVFP4 draft head weights (deterministic E2M1 + UE4M3 scales)
        const size_t n_g16 = static_cast<size_t>(V_dh) * (H / 16);
        auto* d_x      = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4     = arena.alloc_typed<uint64_t>(n_g16);
        auto* d_s1     = arena.alloc_typed<uint8_t>(n_g16);
        auto* d_s2     = arena.alloc_typed<float>(1);
        auto* d_vids   = arena.alloc_typed<int32_t>(V_dh);
        auto* d_logits = arena.alloc_typed<float>(static_cast<size_t>(S_full) * V_dh);
        auto* d_z      = arena.alloc_typed<__nv_bfloat16>(h_z.size());
        auto* d_pred   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_glob) * R);
        auto* d_succ   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_glob) * R);
        auto* d_bval   = arena.alloc_typed<float>(static_cast<size_t>(S_full) * 256 * K_sel);
        auto* d_bidx   = arena.alloc_typed<int32_t>(static_cast<size_t>(S_full) * 256 * K_sel);
        auto* d_cu_a   = arena.alloc_typed<float>(static_cast<size_t>(S_full) * K_sel);
        auto* d_ci_a   = arena.alloc_typed<int32_t>(static_cast<size_t>(S_full) * K_sel);
        auto* d_cu_b   = arena.alloc_typed<float>(static_cast<size_t>(S_full) * K_sel);
        auto* d_ci_b   = arena.alloc_typed<int32_t>(static_cast<size_t>(S_full) * K_sel);
        auto* d_atok   = arena.alloc_typed<int32_t>(1);
        auto* d_apos   = arena.alloc_typed<int32_t>(1);
        auto* d_plan_a = arena.alloc_typed<optc::kernels::DFlash2TreePlanDevice>(1);
        auto* d_plan_b = arena.alloc_typed<optc::kernels::DFlash2TreePlanDevice>(1);

        std::vector<uint64_t> h_q4(n_g16);
        std::vector<uint8_t>  h_s1(n_g16);
        for (size_t i = 0; i < n_g16; ++i) {
            uint64_t lo = xorshift32(rng);
            uint64_t hi = xorshift32(rng);
            h_q4[i] = lo | (hi << 32);
            h_s1[i] = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x1Fu)); // valid positive E4M3
        }
        std::vector<int32_t> h_vids(V_dh);
        for (int i = 0; i < V_dh; ++i) h_vids[i] = (i * 13 + 7) % V_glob;
        std::vector<__nv_bfloat16> h_cb(static_cast<size_t>(V_glob) * R);
        for (size_t i = 0; i < h_cb.size(); ++i) h_cb[i] = f32_to_bf16(rand_sym(rng, 0.25f));
        const float h_s2 = 0.0025f;
        const int32_t h_at = 123, h_ap = 88;

        OPTC_CK(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_z,    h_z.data(),    h_z.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4,   h_q4.data(),   n_g16 * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1,   h_s1.data(),   n_g16, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2,   &h_s2,         4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vids, h_vids.data(), V_dh * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pred, h_cb.data(),   h_cb.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_succ, h_cb.data(),   h_cb.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_atok, &h_at,         4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_apos, &h_ap,         4, cudaMemcpyHostToDevice));

        // 20b: `S=7` vs `S=15` 0-bit exact tree parity for `B_verify=8`!
        // Note: run draft_head on S=15 first so both S=15 and S=7 see identical logits[0..6],
        // AND ALSO compare `S=7` tc8 logits -> tree vs `S=15` tc16 logits -> tree!
        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_x, d_q4, d_s1, d_s2, d_logits, S_full, V_dh, H, 1.0f);
        optc::kernels::launch_dflash2_candidate_selector_tree(
            d_logits, d_bval, d_bidx, d_cu_a, d_ci_a, d_z, d_pred, d_succ, d_atok, d_apos,
            d_plan_a, S_full, K_sel, R, V_dh, /*B_verify=*/8, /*max_depth=*/0, 6, 1.0f, nullptr, d_vids, V_glob);
        optc::kernels::launch_dflash2_candidate_selector_tree(
            d_logits, d_bval, d_bidx, d_cu_b, d_ci_b, d_z, d_pred, d_succ, d_atok, d_apos,
            d_plan_b, S_lean, K_sel, R, V_dh, /*B_verify=*/8, /*max_depth=*/0, 6, 1.0f, nullptr, d_vids, V_glob);
        OPTC_CK(cudaDeviceSynchronize());

        optc::kernels::DFlash2TreePlanDevice plan_a{}, plan_b{};
        OPTC_CK(cudaMemcpy(&plan_a, d_plan_a, sizeof(plan_a), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(&plan_b, d_plan_b, sizeof(plan_b), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(&plan_a, &plan_b, sizeof(plan_a)) == 0,
              "S=7 vs S=15 B_verify=8 tree plan diff_bits != 0!");
        printf("  [PASS] 20b: S=7 vs S=15 Tree Plan (B_verify=8, V=49152, K=32): 0-bit EXACT (size=%d, forks=%d)\n",
               plan_a.size, plan_a.num_forks);

        // 20c: Fused `launch_dflash2_nvfp4_draft_head_topk` + `launch_dflash2_nvfp4_draft_head_selector_tree`
        //      0-bit exact parity vs unfused `draft_head_logits + topk_unary + candidate_selector_tree`!
        for (int Bv : {8, 16}) {
            const int S_eff = Bv - 1;
            // Zero device TreePlan buffers so alignas(16) tail-padding bytes match across memcmp
            OPTC_CK(cudaMemset(d_plan_a, 0, sizeof(plan_a)));
            OPTC_CK(cudaMemset(d_plan_b, 0, sizeof(plan_b)));
            // Unfused reference
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_x, d_q4, d_s1, d_s2, d_logits, S_eff, V_dh, H, 1.0f);
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cu_a, d_ci_a, d_z, d_pred, d_succ, d_atok, d_apos,
                d_plan_a, S_eff, K_sel, R, V_dh, Bv, 0, 6, 1.0f, nullptr, d_vids, V_glob);
            // Fused candidate (ZERO d_logits traffic!)
            optc::kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                d_x, d_q4, d_s1, d_s2, d_bval, d_bidx, d_cu_b, d_ci_b, d_z, d_pred, d_succ,
                d_atok, d_apos, d_plan_b, S_eff, K_sel, R, V_dh, H, Bv, 0, 6, 1.0f, 1.0f, nullptr, d_vids, V_glob);
            OPTC_CK(cudaDeviceSynchronize());

            std::vector<float>   cua(S_eff * K_sel), cub(S_eff * K_sel);
            std::vector<int32_t> cia(S_eff * K_sel), cib(S_eff * K_sel);
            OPTC_CK(cudaMemcpy(cua.data(), d_cu_a, S_eff * K_sel * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(cub.data(), d_cu_b, S_eff * K_sel * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(cia.data(), d_ci_a, S_eff * K_sel * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(cib.data(), d_ci_b, S_eff * K_sel * 4, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(&plan_a, d_plan_a, sizeof(plan_a), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(&plan_b, d_plan_b, sizeof(plan_b), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(cua.data(), cub.data(), S_eff * K_sel * 4) == 0 && cia == cib,
                  "Fused draft_head_topk (Bv=%d, S=%d) Top-32 diff_bits != 0 vs unfused!", Bv, S_eff);
            if (std::memcmp(&plan_a, &plan_b, sizeof(plan_a)) != 0) {
                const auto* pa = reinterpret_cast<const uint8_t*>(&plan_a);
                const auto* pb = reinterpret_cast<const uint8_t*>(&plan_b);
                for (size_t off = 0; off < sizeof(plan_a); ++off) {
                    if (pa[off] != pb[off]) {
                        fprintf(stderr, "  [DIAG] first diff byte at offset %zu/%zu: a=0x%02x b=0x%02x\n",
                                off, sizeof(plan_a), pa[off], pb[off]);
                        break;
                    }
                }
            }
            CHECK(std::memcmp(&plan_a, &plan_b, sizeof(plan_a)) == 0,
                  "Fused draft_head_selector_tree (Bv=%d, S=%d) TreePlan diff_bits != 0 vs unfused!", Bv, S_eff);

            // 10x CUDA Graph Determinism on fused `draft_head_selector_tree`
            cudaStream_t st = nullptr; cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                d_x, d_q4, d_s1, d_s2, d_bval, d_bidx, d_cu_b, d_ci_b, d_z, d_pred, d_succ,
                d_atok, d_apos, d_plan_b, S_eff, K_sel, R, V_dh, H, Bv, 0, 6, 1.0f, 1.0f, st, d_vids, V_glob);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
            std::vector<uint8_t> rb(sizeof(plan_b)), cb(sizeof(plan_b));
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_plan_b, 0xCC, sizeof(plan_b), st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb.data(), d_plan_b, sizeof(plan_b), cudaMemcpyDeviceToHost));
                if (r == 0) rb = cb;
                else CHECK(rb == cb, "Fused draft_head_selector_tree Bv=%d 10x Graph diff_bits != 0!", Bv);
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 20c: Fused draft_head_selector_tree (Bv=%2d, S=%2d): 0-bit EXACT + 10x Graph diff_bits==0\n",
                   Bv, S_eff);
        }
        arena.rewind(mark);
    }

    // 20d. Self-Reducing SWA Attention (`BM_Q=32` @ B=8 & `BM_Q=64` @ B=16) across anchor_pos={12, 64, 256, 2048}
    {
        const size_t mark = arena.save_mark();
        constexpr int Hq = 24, Hkv = 8, D = 128, W = 4096, rcap = W + 16;
        auto* d_q  = arena.alloc_typed<__nv_bfloat16>(16 * Hq * D);
        auto* d_kb = arena.alloc_typed<__nv_bfloat16>(16 * Hkv * D);
        auto* d_vb = arena.alloc_typed<__nv_bfloat16>(16 * Hkv * D);
        auto* d_kr = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        auto* d_vr = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * rcap * D);
        auto* d_o_ref = arena.alloc_typed<__nv_bfloat16>(16 * Hq * D);
        auto* d_o_got = arena.alloc_typed<__nv_bfloat16>(16 * Hq * D);
        auto* d_ap = arena.alloc_typed<int32_t>(1);

        std::vector<__nv_bfloat16> hq(16 * Hq * D), hkb(16 * Hkv * D), hvb(16 * Hkv * D);
        std::vector<__nv_bfloat16> hkr(static_cast<size_t>(Hkv) * rcap * D), hvr(static_cast<size_t>(Hkv) * rcap * D);
        for (auto& v : hq)  v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : hkb) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : hvb) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : hkr) v = f32_to_bf16(rand_sym(rng, 0.8f));
        for (auto& v : hvr) v = f32_to_bf16(rand_sym(rng, 0.8f));
        OPTC_CK(cudaMemcpy(d_q,  hq.data(),  hq.size() * 2,  cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kb, hkb.data(), hkb.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vb, hvb.data(), hvb.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_kr, hkr.data(), hkr.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_vr, hvr.data(), hvr.size() * 2, cudaMemcpyHostToDevice));

        for (int B : {8, 16}) {
            for (int apos : {12, 64, 256, 2048}) {
                OPTC_CK(cudaMemcpy(d_ap, &apos, sizeof(int32_t), cudaMemcpyHostToDevice));
                // Reference scalar kernel (OPTC_MUSE_DFLASH_ATTN_M3=0)
                optc::kernels::optc_set_muse_dflash_attn_m3(false);
                optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, d_kr, d_vr, d_kb, d_vb, d_o_ref, d_ap, B, Hq, Hkv, W, nullptr, rcap);
                // Candidate Wave N5 self-reducing TC kernel
                optc::kernels::optc_set_muse_dflash_attn_m3(true);
                optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, d_kr, d_vr, d_kb, d_vb, d_o_got, d_ap, B, Hq, Hkv, W, nullptr, rcap);
                OPTC_CK(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> o_ref(B * Hq * D), o_got(B * Hq * D);
                OPTC_CK(cudaMemcpy(o_ref.data(), d_o_ref, B * Hq * D * 2, cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(o_got.data(), d_o_got, B * Hq * D * 2, cudaMemcpyDeviceToHost));
                std::vector<double> ref_d(B * Hq * D);
                for (size_t i = 0; i < ref_d.size(); ++i) ref_d[i] = static_cast<double>(bf16_to_f32(o_ref[i]));
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "swa_m3_fused_B%d_pos%d", B, apos);
                check_bf16_parity(o_got, ref_d, 0.012, 0.9999, lbl);
            }
            // 10x CUDA Graph determinism on self-reducing SWA attn at pos=256
            const int32_t ap256 = 256;
            OPTC_CK(cudaMemcpy(d_ap, &ap256, sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaStream_t st = nullptr; cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, d_kr, d_vr, d_kb, d_vb, d_o_got, d_ap, B, Hq, Hkv, W, st, rcap);
            OPTC_CK(cudaStreamEndCapture(st, &gr));
            OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
            std::vector<uint16_t> rb(B * Hq * D), cb(B * Hq * D);
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_o_got, 0xCC, B * Hq * D * 2, st));
                OPTC_CK(cudaGraphLaunch(ge, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cb.data(), d_o_got, B * Hq * D * 2, cudaMemcpyDeviceToHost));
                if (r == 0) rb = cb;
                else CHECK(rb == cb, "swa_m3_fused B=%d 10x Graph diff_bits != 0 on replay %d", B, r);
            }
            OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr)); OPTC_CK(cudaStreamDestroy(st));
            printf("  [PASS] 20d: Warp-Parallel Log2 SWA Attn (B=%2d, BM_Q=%d, pos=12/64/256/2048): parity + 10x Graph diff_bits==0\n",
                   B, (B * (Hq / Hkv) <= 32) ? 32 : 64);
        }
        arena.rewind(mark);
    }
}

// ----------------------------------------------------------------------------
// Test 21 (Wave N5): Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbenchmarks
//   - `B_verify=8`:  CTL (`B_draft=16, S=15` N4) vs CAND_S7 (`B_draft=16, S_head=7`, 0-bit exact!)
//                    vs CAND_B8 (`B_draft=8, S_head=7`!)
//   - `B_verify=16`: CTL (`B_draft=16, S=15` N4) vs CAND_B16 (`B_draft=16, S_head=15` N5!)
//   - Plus isolated per-component cold-L2 breakdown + 10x Graph `B_draft=8` E2E verification!
// ----------------------------------------------------------------------------
void bench_wave_n5_nano_drafter_paired_ab() {
    printf("\n--- Test 21 (Wave N5): Paired Cold-L2 CTL1 -> CAND -> CTL2 Nano 5L Tree-DFlash2 (`B_verify=8` & `B_verify=16`) ---\n");
    constexpr int L = 5, H = 3072, I = 12288, Hq = 24, Hkv = 8, D = 128;
    constexpr int K_conv = 4, G_sz = 16, G = H / G_sz, R = 256, K_sel = 32;
    constexpr int V_dh = 49152, N_taps = 5, W = 4096, MaxB = 16;
    constexpr int c_q = Hq * D, c_kv = 2 * Hkv * D, c_qkv = c_q + c_kv;
    constexpr int ITERS = 25;

    optc::StaticVramArena arena(1280ULL << 20);
    const size_t flush_n = (128ULL << 20) / sizeof(uint4);
    auto* d_flush = arena.alloc_typed<uint4>(flush_n);

    struct LayerBufs {
        uint64_t *qkv_q4, *o_q4, *gu_q4, *dn_q4;
        uint8_t  *qkv_s1, *o_s1, *gu_s1, *dn_s1;
        float    *qkv_s2, *o_s2, *gu_s2, *dn_s2;
        __nv_bfloat16 *ac_proj, *ac_base, *mc_proj, *mc_base;
        float *in_nw, *pa_nw, *qn_w, *kn_w;
        __nv_bfloat16 *k_ring, *v_ring;
    };
    std::vector<LayerBufs> layers(L);

    auto alloc_nvfp4 = [&](int N, int K, uint64_t*& q4, uint8_t*& s1, float*& s2) {
        const size_t ng = static_cast<size_t>(N) * (K / 16);
        q4 = arena.alloc_typed<uint64_t>(ng);
        s1 = arena.alloc_typed<uint8_t>(ng);
        s2 = arena.alloc_typed<float>(1);
        OPTC_CK(cudaMemset(q4, 0x21, ng * sizeof(uint64_t)));
        OPTC_CK(cudaMemset(s1, 0x38, ng * sizeof(uint8_t)));
        const float v = 0.0002f;
        OPTC_CK(cudaMemcpy(s2, &v, sizeof(float), cudaMemcpyHostToDevice));
    };

    uint64_t *fc_q4 = nullptr, *dh_q4 = nullptr;
    uint8_t  *fc_s1 = nullptr, *dh_s1 = nullptr;
    float    *fc_s2 = nullptr, *dh_s2 = nullptr;
    alloc_nvfp4(H, N_taps * H, fc_q4, fc_s1, fc_s2);
    alloc_nvfp4(V_dh, H,       dh_q4, dh_s1, dh_s2);

    optc::kernels::DFlash2Nvfp4KvSliceBatchDesc kv_batch{};
    optc::kernels::DFlash2CtxKvRingBatchDesc    ring_batch{};
    kv_batch.n_layers   = L;
    ring_batch.n_layers = L;

    for (int l = 0; l < L; ++l) {
        auto& LB = layers[l];
        alloc_nvfp4(c_qkv, H, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2);
        alloc_nvfp4(H,   c_q, LB.o_q4,   LB.o_s1,   LB.o_s2);
        alloc_nvfp4(2 * I, H, LB.gu_q4,  LB.gu_s1,  LB.gu_s2);
        alloc_nvfp4(H,     I, LB.dn_q4,  LB.dn_s1,  LB.dn_s2);

        LB.ac_proj = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv * G) * H);
        LB.ac_base = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv) * H);
        LB.mc_proj = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv * G) * H);
        LB.mc_base = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(2 * K_conv) * H);
        LB.in_nw   = arena.alloc_typed<float>(H);
        LB.pa_nw   = arena.alloc_typed<float>(H);
        LB.qn_w    = arena.alloc_typed<float>(D);
        LB.kn_w    = arena.alloc_typed<float>(D);
        LB.k_ring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * (W + MaxB) * D);
        LB.v_ring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * (W + MaxB) * D);

        OPTC_CK(cudaMemset(LB.ac_proj, 0x3C, static_cast<size_t>(2 * K_conv * G) * H * 2));
        OPTC_CK(cudaMemset(LB.ac_base, 0x3C, static_cast<size_t>(2 * K_conv) * H * 2));
        OPTC_CK(cudaMemset(LB.mc_proj, 0x3C, static_cast<size_t>(2 * K_conv * G) * H * 2));
        OPTC_CK(cudaMemset(LB.mc_base, 0x3C, static_cast<size_t>(2 * K_conv) * H * 2));
        OPTC_CK(cudaMemset(LB.k_ring,  0x3C, static_cast<size_t>(Hkv) * (W + MaxB) * D * 2));
        OPTC_CK(cudaMemset(LB.v_ring,  0x3C, static_cast<size_t>(Hkv) * (W + MaxB) * D * 2));

        kv_batch.W_q4[l] = LB.qkv_q4 + static_cast<size_t>(c_q) * (H / 16);
        kv_batch.W_s1[l] = LB.qkv_s1 + static_cast<size_t>(c_q) * (H / 16);
        kv_batch.W_s2[l] = LB.qkv_s2;

        ring_batch.k_norm_w[l]   = LB.kn_w;
        ring_batch.K_ring[l]     = LB.k_ring;
        ring_batch.V_ring[l]     = LB.v_ring;
        ring_batch.rcap[l]       = W + MaxB;
        ring_batch.apply_rope[l] = (l == L - 1) ? 0u : 1u;
    }

    auto* d_embed     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(1024) * H);
    auto* d_fn_w      = arena.alloc_typed<float>(H);
    auto* d_hn_w      = arena.alloc_typed<float>(H);
    auto* d_sel_hp    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(R) * H);
    auto* d_pred_cb   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_dh) * R);
    auto* d_succ_cb   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(V_dh) * R);
    auto* d_vids      = arena.alloc_typed<int32_t>(V_dh);
    auto* d_taps      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * N_taps * H);
    auto* d_taps_cmp  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * N_taps * H);
    auto* d_ctx_proj  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_ctx_kvall = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(L) * MaxB * c_kv);
    auto* d_h         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_norm      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_conv_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_delta     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * 2 * K_conv * G);
    auto* d_qkv       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_qkv);
    auto* d_q         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_q);
    auto* d_k         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * Hkv * D);
    auto* d_v         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * Hkv * D);
    auto* d_attn_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * c_q);
    auto* d_act       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * I);
    auto* d_sub_out   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * H);
    auto* d_logits    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * V_dh);
    auto* d_sel_z     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MaxB) * R);
    auto* d_bval      = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * 256 * K_sel);
    auto* d_bidx      = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxB) * 256 * K_sel);
    auto* d_cunary    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * K_sel);
    auto* d_cids      = arena.alloc_typed<int32_t>(static_cast<size_t>(MaxB) * K_sel);
    auto* d_in_tok    = arena.alloc_typed<int32_t>(MaxB);
    auto* d_pos_ids   = arena.alloc_typed<int32_t>(MaxB);
    auto* d_atok      = arena.alloc_typed<int32_t>(1);
    auto* d_apos      = arena.alloc_typed<int32_t>(1);
    auto* d_wpath     = arena.alloc_typed<int32_t>(MaxB);
    auto* d_ncom      = arena.alloc_typed<int32_t>(1);
    auto* d_out_toks  = arena.alloc_typed<int32_t>(MaxB);
    auto* d_tree_plan = arena.alloc_typed<optc::kernels::DFlash2TreePlanDevice>(1);
    auto* d_swa_pm    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16);
    auto* d_swa_pl    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16);
    auto* d_swa_po    = arena.alloc_typed<float>(static_cast<size_t>(MaxB) * Hq * 16 * D);

    // Seed realistic non-uniform draft-head weights + codebooks on device so Top-K & TreeSelector
    // exercise real-world distinct logit distributions (not 49152-way identical-value synthetic ties!)
    {
        std::vector<uint64_t> h_dh_q4(static_cast<size_t>(V_dh) * (H / 16));
        std::vector<uint8_t>  h_dh_s1(static_cast<size_t>(V_dh) * (H / 16));
        uint32_t sr = 0x51A7C0DEu;
        for (size_t i = 0; i < h_dh_q4.size(); ++i) {
            uint64_t lo = xorshift32(sr);
            uint64_t hi = xorshift32(sr);
            h_dh_q4[i] = lo | (hi << 32);
            h_dh_s1[i] = static_cast<uint8_t>(0x30u + (xorshift32(sr) & 0x1Fu));
        }
        OPTC_CK(cudaMemcpy(dh_q4, h_dh_q4.data(), h_dh_q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dh_s1, h_dh_s1.data(), h_dh_s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(1024) * H);
        for (auto& v : h_emb) v = f32_to_bf16(rand_sym(sr, 0.5f));
        OPTC_CK(cudaMemcpy(d_embed, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> h_norm0(static_cast<size_t>(MaxB) * H);
        for (auto& v : h_norm0) v = f32_to_bf16(rand_sym(sr, 0.5f));
        OPTC_CK(cudaMemcpy(d_norm, h_norm0.data(), h_norm0.size() * 2, cudaMemcpyHostToDevice));
    }
    OPTC_CK(cudaMemset(d_taps,   0x3C, static_cast<size_t>(MaxB) * N_taps * H * 2));
    OPTC_CK(cudaMemset(d_sel_hp, 0x3C, static_cast<size_t>(R) * H * 2));
    OPTC_CK(cudaMemset(d_pred_cb, 0x3C, static_cast<size_t>(V_dh) * R * 2));
    OPTC_CK(cudaMemset(d_succ_cb, 0x3C, static_cast<size_t>(V_dh) * R * 2));
    std::vector<int32_t> h_vids(V_dh);
    for (int i = 0; i < V_dh; ++i) h_vids[i] = i;
    OPTC_CK(cudaMemcpy(d_vids, h_vids.data(), V_dh * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int32_t h_atok = 42, h_apos = 2048, h_ncom = 3; // realistic decode window pos=2048, avg emit/rd ~3!
    std::vector<int32_t> h_wp(MaxB);
    for (int i = 0; i < MaxB; ++i) h_wp[i] = i;
    OPTC_CK(cudaMemcpy(d_atok,  &h_atok, sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_apos,  &h_apos, sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_ncom,  &h_ncom, sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wpath, h_wp.data(), MaxB * sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::kernels::DFlash2IngestTreeDesc idesc{};
    idesc.n_layers = L; idesc.H = H; idesc.Hkv = Hkv; idesc.n_taps = N_taps;
    idesc.rope_theta = 10000.0f; idesc.rms_norm_eps = 1e-6f;
    idesc.fc_is_nvfp4 = true; idesc.fc_q4 = fc_q4; idesc.fc_s1 = fc_s1; idesc.fc_s2 = fc_s2;
    idesc.hidden_norm_w = d_hn_w;
    idesc.kv_is_nvfp4 = true; idesc.kv_nvfp4 = kv_batch; idesc.rings = ring_batch;

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    for (int w = 0; w < 64; ++w) {
        m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
    }
    OPTC_CK(cudaStreamSynchronize(st));

    auto time_cold = [&](auto emit_body) -> double {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        OPTC_CK(cudaGraphLaunch(ge, st));
        OPTC_CK(cudaStreamSynchronize(st));

        std::vector<double> us;
        us.reserve(ITERS);
        for (int it = 0; it < ITERS; ++it) {
            m3_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaEventRecord(e0, st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaEventRecord(e1, st));
            OPTC_CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
            us.push_back(static_cast<double>(ms) * 1000.0);
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(gr));
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };

    // Wave N4 control sequence (unfused prep+embed+norm0, S=15 draft head + unfused topk + unfused gather+fc)
    auto emit_n4_ctl = [&](int B_verify) {
        constexpr int B = 16;
        constexpr int S = 15;
        n5_ref_prepare_block_kernel<<<1, 32, 0, st>>>(d_atok, d_apos, d_in_tok, d_pos_ids, 17, B);
        n5_ref_embed_lookup_kernel<<<dim3((H + 255) / 256, B), 256, 0, st>>>(d_embed, d_in_tok, d_h, B, H, 1024);
        optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_h, layers[0].in_nw, d_norm, B, H, 1e-6f, st);
        for (int l = 0; l < L; ++l) {
            const auto& LB = layers[l];
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.ac_proj, d_delta, B, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.ac_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B, c_qkv, H, st);
            optc::kernels::launch_dflash2_qkv_prep_block(d_qkv, LB.qn_w, LB.kn_w, d_apos, d_q, d_k, d_v, B, Hq, Hkv, 10000.0f, 1e-6f, st, l < L - 1);
            // Faithful Wave N4 2-kernel split+reduce SWA path via external scratch!
            optc::kernels::launch_dflash2_noncausal_swa_attn(
                d_q, LB.k_ring, LB.v_ring, d_k, d_v, d_attn_out, d_apos, B, Hq, Hkv, W, st, W + MaxB,
                d_swa_pm, d_swa_pl, d_swa_po, 16);
            optc::kernels::launch_dflash2_nvfp4_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B, H, c_q, st);
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.ac_base, d_delta, d_h, LB.pa_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, 0, K_conv);
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.mc_proj, d_delta, B, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.mc_base, d_delta, d_conv_out, B, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_act, B, I, H, st);
            optc::kernels::launch_dflash2_nvfp4_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B, H, I, st);
            const float* next_nw = (l + 1 == L) ? d_fn_w : layers[l + 1].in_nw;
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.mc_base, d_delta, d_h, next_nw, d_norm, B, H, G_sz, 1, 1e-6f, st, (l + 1 == L) ? 1 : 0, K_conv);
        }
        // Unfused S=15 draft head + S=15 sel_hidden_proj + unfused topk + tree_sel
        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S, V_dh, H, 1.0f, st);
        optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, d_sel_hp, d_sel_z, S, R, H, st);
        optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_cunary, d_cids, S, K_sel, V_dh, st, d_vids, d_succ_cb, R);
        optc::kernels::launch_dflash2_candidate_selector_tree_from_topk(
            d_cids, d_cunary, d_sel_z, d_pred_cb, d_succ_cb, d_atok, d_apos, d_tree_plan,
            S, K_sel, R, V_dh, B_verify, 0, 6, 1.0f, st, d_out_toks);
        // Unfused gather + fc + norm + kv_slice + prep
        optc::kernels::launch_dflash2_gather_taps_tree(d_taps, d_wpath, d_ncom, d_taps_cmp, B_verify, N_taps * H, st);
        optc::kernels::launch_dflash2_nvfp4_linear(d_taps_cmp, fc_q4, fc_s1, fc_s2, d_ctx_proj, B_verify, H, N_taps * H, st);
        optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_ctx_proj, d_hn_w, d_ctx_proj, B_verify, H, 1e-6f, st);
        optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_ctx_proj, kv_batch, d_ctx_kvall, B_verify, c_kv, H, st);
        optc::kernels::launch_dflash2_ctx_kv_prep_ring_tree_batched(d_ctx_kvall, ring_batch, d_apos, d_ncom, B_verify, Hkv, 10000.0f, 1e-6f, false, st);
    };

    // Wave N5 candidate sequence (`B_draft in {8, 16}`, `S_head = B_verify - 1`, fused prep+embed+norm0,
    // fused `draft_head_selector_tree`, fused `ingest_ctx_kv_tree`)
    auto emit_n5_cand = [&](int B_draft, int B_verify, bool fused_head_topk) {
        const int S_head = optc::kernels::dflash2_tree_effective_steps(B_draft - 1, B_verify);
        optc::kernels::launch_dflash2_prepare_embed_norm0(
            d_embed, layers[0].in_nw, d_atok, d_apos, d_h, d_norm, B_draft, H, 1024, 17, 1e-6f, st, d_in_tok, d_pos_ids);
        for (int l = 0; l < L; ++l) {
            const auto& LB = layers[l];
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.ac_proj, d_delta, B_draft, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.ac_base, d_delta, d_conv_out, B_draft, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_linear(d_conv_out, LB.qkv_q4, LB.qkv_s1, LB.qkv_s2, d_qkv, B_draft, c_qkv, H, st);
            optc::kernels::launch_dflash2_qkv_prep_block(d_qkv, LB.qn_w, LB.kn_w, d_apos, d_q, d_k, d_v, B_draft, Hq, Hkv, 10000.0f, 1e-6f, st, l < L - 1);
            optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, LB.k_ring, LB.v_ring, d_k, d_v, d_attn_out, d_apos, B_draft, Hq, Hkv, W, st, W + MaxB);
            optc::kernels::launch_dflash2_nvfp4_linear(d_attn_out, LB.o_q4, LB.o_s1, LB.o_s2, d_sub_out, B_draft, H, c_q, st);
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.ac_base, d_delta, d_h, LB.pa_nw, d_norm, B_draft, H, G_sz, 1, 1e-6f, st, 0, K_conv);
            optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, LB.mc_proj, d_delta, B_draft, 2 * K_conv * G, H, st);
            optc::kernels::launch_dflash2_grouped_conv_apply(d_norm, LB.mc_base, d_delta, d_conv_out, B_draft, H, G_sz, 0, st, K_conv);
            optc::kernels::launch_dflash2_nvfp4_gate_up_swiglu(d_conv_out, LB.gu_q4, LB.gu_s1, LB.gu_s2, d_act, B_draft, I, H, st);
            optc::kernels::launch_dflash2_nvfp4_linear(d_act, LB.dn_q4, LB.dn_s1, LB.dn_s2, d_sub_out, B_draft, H, I, st);
            const float* next_nw = (l + 1 == L) ? d_fn_w : layers[l + 1].in_nw;
            optc::kernels::launch_dflash2_conv_res_norm_bf16(d_sub_out, LB.mc_base, d_delta, d_h, next_nw, d_norm, B_draft, H, G_sz, 1, 1e-6f, st, (l + 1 == L) ? 1 : 0, K_conv);
        }
        optc::kernels::launch_dflash2_bf16_linear_b16(d_norm, d_sel_hp, d_sel_z, S_head, R, H, st);
        if (fused_head_topk) {
            optc::kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                d_norm, dh_q4, dh_s1, dh_s2, d_bval, d_bidx, d_cunary, d_cids,
                d_sel_z, d_pred_cb, d_succ_cb, d_atok, d_apos, d_tree_plan,
                S_head, K_sel, R, V_dh, H, B_verify, 0, 6, 1.0f, 1.0f, st, d_vids, V_dh, d_out_toks);
        } else {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S_head, V_dh, H, 1.0f, st);
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_tree_plan, S_head, K_sel, R, V_dh, B_verify, 0, 6, 1.0f, st, d_vids, V_dh, d_out_toks);
        }
        optc::kernels::launch_dflash2_ingest_ctx_kv_tree(
            idesc, d_taps, d_wpath, d_ncom, d_apos, d_taps_cmp, d_ctx_proj, d_ctx_kvall, B_verify, false, st);
    };

    // 10x CUDA Graph Determinism on E2E 5L `B_draft=8 (S_head=7, B_verify=8)`!
    {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_n5_cand(8, 8, true);
        OPTC_CK(cudaStreamEndCapture(st, &gr));
        OPTC_CK(cudaGraphInstantiate(&ge, gr, 0));
        std::vector<uint8_t> rb(sizeof(optc::kernels::DFlash2TreePlanDevice));
        std::vector<uint8_t> cb(sizeof(optc::kernels::DFlash2TreePlanDevice));
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_tree_plan, 0xCC, rb.size(), st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cb.data(), d_tree_plan, rb.size(), cudaMemcpyDeviceToHost));
            if (r == 0) rb = cb;
            else CHECK(rb == cb, "E2E 5L B_draft=8 10x Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(ge)); OPTC_CK(cudaGraphDestroy(gr));
        printf("  [PASS] 21a: E2E 5L B_draft=8 (S_head=7, B_verify=8) + Fused Ingest 10x CUDA Graph diff_bits==0\n");
    }

    // Strict Paired Cold-L2 `CTL1 -> CAND -> CTL2` for `B_verify=8` and `B_verify=16`
    {
        const double ctl1    = time_cold([&]() { emit_n4_ctl(8); });
        const double cand_s7_u = time_cold([&]() { emit_n5_cand(16, 8, false); });
        const double cand_s7_f = time_cold([&]() { emit_n5_cand(16, 8, true); });
        const double cand_b8_f = time_cold([&]() { emit_n5_cand(8,  8, true); });
        const double ctl2    = time_cold([&]() { emit_n4_ctl(8); });
        const double ctl_m   = 0.5 * (ctl1 + ctl2);
        const double drift   = 100.0 * std::fabs(ctl2 - ctl1) / ctl_m;
        printf("  [PAIRED N5 B_verify= 8] CTL1=%6.1f | S7_unfused=%6.1f (%+6.1f us) | S7_fused=%6.1f (%+6.1f us, %+5.1f%%) | B8_fused=%6.1f (%+6.1f us, %+5.1f%%) | CTL2=%6.1f (drift=%.2f%%)\n",
               ctl1, cand_s7_u, cand_s7_u - ctl_m,
               cand_s7_f, cand_s7_f - ctl_m, 100.0 * (cand_s7_f - ctl_m) / ctl_m,
               cand_b8_f, cand_b8_f - ctl_m, 100.0 * (cand_b8_f - ctl_m) / ctl_m,
               ctl2, drift);
    }
    {
        const double ctl1     = time_cold([&]() { emit_n4_ctl(16); });
        const double cand_u   = time_cold([&]() { emit_n5_cand(16, 16, false); });
        const double cand_f   = time_cold([&]() { emit_n5_cand(16, 16, true); });
        const double ctl2     = time_cold([&]() { emit_n4_ctl(16); });
        const double ctl_m    = 0.5 * (ctl1 + ctl2);
        const double drift    = 100.0 * std::fabs(ctl2 - ctl1) / ctl_m;
        printf("  [PAIRED N5 B_verify=16] CTL1=%6.1f | N5_unfused=%6.1f (%+6.1f us) | N5_fused=%6.1f (%+6.1f us, %+5.1f%%) | CTL2=%6.1f (drift=%.2f%%)\n",
               ctl1, cand_u, cand_u - ctl_m,
               cand_f, cand_f - ctl_m, 100.0 * (cand_f - ctl_m) / ctl_m,
               ctl2, drift);
    }

    // Component-level cold-L2 breakdown (Draft Head + TopK + TreeSel unfused vs fused, SWA 5L, Ingest)
    for (int Bv : {8, 16}) {
        const int S_eff = Bv - 1;
        // Component-level cold-L2 breakdown (Draft Head + TopK + TreeSel unfused vs fused, SWA 5L @ pos=2048, Ingest)
        const double t_hd_u = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S_eff, V_dh, H, 1.0f, st);
        });
        // Prime d_logits with real distinct logits before isolated TopK timing
        optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S_eff, V_dh, H, 1.0f, st);
        OPTC_CK(cudaStreamSynchronize(st));
        const double t_tk_u = time_cold([&]() {
            optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_cunary, d_cids, S_eff, K_sel, V_dh, st, d_vids, d_succ_cb, R, d_pred_cb);
        });
        optc::kernels::launch_dflash2_topk_unary(d_logits, d_bval, d_bidx, d_cunary, d_cids, S_eff, K_sel, V_dh, st, d_vids, d_succ_cb, R, d_pred_cb);
        OPTC_CK(cudaStreamSynchronize(st));
        const double t_tr_u = time_cold([&]() {
            optc::kernels::launch_dflash2_candidate_selector_tree_from_topk(
                d_cids, d_cunary, d_sel_z, d_pred_cb, d_succ_cb, d_atok, d_apos, d_tree_plan,
                S_eff, K_sel, R, V_dh, Bv, 0, 6, 1.0f, st, d_out_toks);
        });
        const double t_all_u = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_logits(d_norm, dh_q4, dh_s1, dh_s2, d_logits, S_eff, V_dh, H, 1.0f, st);
            optc::kernels::launch_dflash2_candidate_selector_tree(
                d_logits, d_bval, d_bidx, d_cunary, d_cids, d_sel_z, d_pred_cb, d_succ_cb,
                d_atok, d_apos, d_tree_plan, S_eff, K_sel, R, V_dh, Bv, 0, 6, 1.0f, st, d_vids, V_dh, d_out_toks);
        });
        const double t_all_f = time_cold([&]() {
            optc::kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
                d_norm, dh_q4, dh_s1, dh_s2, d_bval, d_bidx, d_cunary, d_cids,
                d_sel_z, d_pred_cb, d_succ_cb, d_atok, d_apos, d_tree_plan,
                S_eff, K_sel, R, V_dh, H, Bv, 0, 6, 1.0f, 1.0f, st, d_vids, V_dh, d_out_toks);
        });
        const double t_swa5 = time_cold([&]() {
            for (int l = 0; l < L; ++l)
                optc::kernels::launch_dflash2_noncausal_swa_attn(d_q, layers[l].k_ring, layers[l].v_ring, d_k, d_v, d_attn_out, d_apos, Bv, Hq, Hkv, W, st, W + MaxB);
        });
        const double t_ing_n4 = time_cold([&]() {
            optc::kernels::launch_dflash2_gather_taps_tree(d_taps, d_wpath, d_ncom, d_taps_cmp, Bv, N_taps * H, st);
            optc::kernels::launch_dflash2_nvfp4_linear(d_taps_cmp, fc_q4, fc_s1, fc_s2, d_ctx_proj, Bv, H, N_taps * H, st);
            optc::kernels::launch_dflash2_rmsnorm_bf16_f32w(d_ctx_proj, d_hn_w, d_ctx_proj, Bv, H, 1e-6f, st);
            optc::kernels::launch_dflash2_nvfp4_batched_kv_slice(d_ctx_proj, kv_batch, d_ctx_kvall, Bv, c_kv, H, st);
            optc::kernels::launch_dflash2_ctx_kv_prep_ring_tree_batched(d_ctx_kvall, ring_batch, d_apos, d_ncom, Bv, Hkv, 10000.0f, 1e-6f, false, st);
        });
        const double t_ing = time_cold([&]() {
            optc::kernels::launch_dflash2_ingest_ctx_kv_tree(
                idesc, d_taps, d_wpath, d_ncom, d_apos, d_taps_cmp, d_ctx_proj, d_ctx_kvall, Bv, false, st);
        });
        printf("  [N5 COMP Bv=%2d S=%2d] head=%4.1f | topk=%4.1f | tree=%4.1f | unfused_all=%5.1f | fused_all=%5.1f | swa5L_pos2048=%4.1f | ingest=%4.1f->%4.1f\n",
               Bv, S_eff, t_hd_u, t_tk_u, t_tr_u, t_all_u, t_all_f, t_swa5, t_ing_n4, t_ing);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("=== L1 Test: Phase 1B DFlash-2 & Wave M3/M4/N1/N3/N5 SWA/Drafter (sm_120a) ===\n");
    uint32_t rng = 0xD41A5402u;

    test_grouped_dynamic_conv(rng);
    test_noncausal_swa_attn(rng);
    test_candidate_selector(rng);
    test_swa_ring_rollback(rng);
    test_bf16_linear_tc_parity_and_graph(rng);
    test_batched_swa_rollback_and_dev_selector(rng);
    test_p0_2a_target_swa_t16_m3(rng);
    test_p0_2b_dflash2_swa_attn_m3(rng);
    test_p1_2_drafter_flatten_and_wb_ring(rng);
    bench_m3_cold_l2_ab();
    test_m4_3a_fast_topk_exactness(rng);
    test_m4_3b_variable_block_size(rng);
    bench_m4_dflash2_ab();
    test_wave_n1_nvfp4_draft_head_parity_and_graph(rng);
    bench_wave_n1_nvfp4_draft_head_cold_l2();
    test_wave_n3_nvfp4_drafter_kernels_parity_and_graph(rng);
    test_wave_n3_tree_candidate_selector_parity_and_graph(rng);
    test_wave_n3_ingest_ctx_kv_tree_parity_and_graph(rng);
    bench_wave_n3_nano_drafter_paired_ab();
    test_wave_n5_drafter_parity_and_graph(rng);
    bench_wave_n5_nano_drafter_paired_ab();

    printf("\n[PASS] test_phase1b_dflash2: ALL checks passed!\n");
    return 0;
}
