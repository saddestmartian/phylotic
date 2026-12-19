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
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got[i]));
        const double r = ref[i];
        num += (g - r) * (g - r);
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-40s rel_L2=%.6f cos=%.7f\n", label, rel_l2, cos);
    CHECK(rel_l2 <= max_rel_l2 && cos >= min_cos,
          "%s failed: rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, rel_l2, max_rel_l2, cos, min_cos);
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

} // namespace

int main() {
    printf("=== L1 Test: Phase 1B DFlash-2 Speculative Drafter (sm_120a) ===\n");
    uint32_t rng = 0xD41A5402u;

    test_grouped_dynamic_conv(rng);
    test_noncausal_swa_attn(rng);
    test_candidate_selector(rng);
    test_swa_ring_rollback(rng);
    test_bf16_linear_tc_parity_and_graph(rng);
    test_batched_swa_rollback_and_dev_selector(rng);

    printf("[PASS] test_phase1b_dflash2: ALL checks passed!\n");
    return 0;
}
