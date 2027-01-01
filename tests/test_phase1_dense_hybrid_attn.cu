// Track 3 Phase 1A — L1 CUDA Parity & 10x Graph Determinism Test (`tests/test_phase1_dense_hybrid_attn.cu`)
// Verifies `kernels/dense_hybrid_attn.cuh` against exact FP64 CPU reference across:
//   1. Lock #4 SWA-2048 Ring-Buffer Chunked Prefill + Wraparound + T=1 Decode (`32Q/2KV`, `D=128`, `W=16`):
//      Chunk 1 (`pos 0..11`) -> Chunk 2 (`pos 12..21`, wraps across ring boundary!) -> T=1 Decode (`pos 22..24`)
//      Includes scaleless FP32 QK-Norm (`eps=1e-5`), NeoX half-split RoPE (`theta=500000`),
//      `qk_scale_factor=3.87`, and fused `* sigmoid(Gate)` BEFORE `o_proj`!
//   2. Global NoPE 512-Token Paged KV (`BF16`, `K8V8`, `H128-K4V4`) across 2 pages (`pos 0..604`):
//      Prefill (`T=600`) + T=1 Decode (`pos=600`) + T=4 Batch Verify (`pos=601..604`)!
//   3. 10x CUDA Graph `diff_bits == 0` determinism for SWA + Global NoPE (`BF16`, `K8V8`, `K4V4`)!

#include "dense_hybrid_attn.cuh"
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

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

namespace {

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }
inline float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

inline void wht128_cpu_f64(double (&x)[128]) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                const double a = x[base + j];
                const double b = x[base + j + step];
                x[base + j]        = a + b;
                x[base + j + step] = a - b;
            }
        }
    }
    const double inv_s = 1.0 / std::sqrt(128.0);
    for (int d = 0; d < 128; ++d) x[d] *= inv_s;
}

inline void quant_dequant_h128_k4_cpu_f64(double* vec) {
    double tmp[128];
    for (int d = 0; d < 128; ++d) tmp[d] = vec[d];
    wht128_cpu_f64(tmp);
    double amax = 0.0, sum2 = 0.0;
    for (int d = 0; d < 128; ++d) {
        const double a = std::fabs(tmp[d]);
        if (a > amax) amax = a;
        sum2 += tmp[d] * tmp[d];
    }
    const double rms = std::sqrt(sum2 / 128.0);
    const double eff_max = (amax <= 4.0 * rms) ? std::min(amax, 2.55 * rms) : amax;
    const double sc = std::max(eff_max / 7.0, 1e-12);
    const double inv_sc = 1.0 / sc;
    for (int d = 0; d < 128; ++d) {
        const double q = std::max(-7.0, std::min(7.0, std::nearbyint(tmp[d] * inv_sc)));
        tmp[d] = q * sc;
    }
    wht128_cpu_f64(tmp);
    for (int d = 0; d < 128; ++d) vec[d] = tmp[d];
}

// Exact FP64 CPU reference for Muse-Glimmer attention (scaleless QK-Norm, optional NeoX RoPE,
// optional SWA window, qk_scale_factor=3.87, fused sigmoid output gate, optional exact H128-K4V4 sim!)
void cpu_ref_dense_attn(
    const std::vector<__nv_bfloat16>& qkvg, // [S, 2*Hq*D + 2*Hkv*D]
    int S, int Hq, int Hkv, int swa_window, // swa_window <= 0 -> Global NoPE!
    bool apply_rope, float rope_theta, float qk_scale_factor, float eps,
    std::vector<double>& out_ref, // [S, Hq*D]
    bool simulate_h128_k4v4 = false
) {
    constexpr int D = 128;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int stride = 2 * C_q + 2 * C_kv;
    const int gqa = Hq / Hkv;
    const double scale = static_cast<double>(qk_scale_factor) / std::sqrt(static_cast<double>(D));

    std::vector<double> Q(static_cast<size_t>(S) * C_q);
    std::vector<double> K(static_cast<size_t>(S) * C_kv);
    std::vector<double> V(static_cast<size_t>(S) * C_kv);
    std::vector<double> G(static_cast<size_t>(S) * C_q);

    auto qk_norm_and_rope = [&](const __nv_bfloat16* src, double* dst, int pos) {
        double tmp[D];
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            tmp[d] = static_cast<double>(bf16_to_f32(src[d]));
            ss += tmp[d] * tmp[d];
        }
        const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) tmp[d] *= inv;
        if (apply_rope) {
            for (int i = 0; i < 64; ++i) {
                const double freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 128.0);
                const double ang = static_cast<double>(pos) * freq;
                const double c = std::cos(ang), s = std::sin(ang);
                const double x0 = tmp[i], x1 = tmp[i + 64];
                dst[i]      = x0 * c - x1 * s;
                dst[i + 64] = x1 * c + x0 * s;
            }
        } else {
            for (int d = 0; d < D; ++d) dst[d] = tmp[d];
        }
    };

    for (int t = 0; t < S; ++t) {
        const __nv_bfloat16* row = &qkvg[static_cast<size_t>(t) * stride];
        for (int h = 0; h < Hq; ++h) {
            qk_norm_and_rope(row + h * D, &Q[static_cast<size_t>(t) * C_q + h * D], t);
            for (int d = 0; d < D; ++d) {
                G[static_cast<size_t>(t) * C_q + h * D + d] =
                    static_cast<double>(bf16_to_f32(row[C_q + 2 * C_kv + h * D + d]));
            }
        }
        for (int h = 0; h < Hkv; ++h) {
            double* kd = &K[static_cast<size_t>(t) * C_kv + h * D];
            double* vd = &V[static_cast<size_t>(t) * C_kv + h * D];
            qk_norm_and_rope(row + C_q + h * D, kd, t);
            for (int d = 0; d < D; ++d) {
                vd[d] = static_cast<double>(bf16_to_f32(row[C_q + C_kv + h * D + d]));
            }
            if (simulate_h128_k4v4) {
                quant_dequant_h128_k4_cpu_f64(kd);
                quant_dequant_h128_k4_cpu_f64(vd);
            }
        }
    }

    out_ref.assign(static_cast<size_t>(S) * C_q, 0.0);
    for (int t = 0; t < S; ++t) {
        const int kv_beg = (swa_window > 0) ? std::max(0, t - (swa_window - 1)) : 0;
        const int kv_end = t + 1;
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const double* qv = &Q[static_cast<size_t>(t) * C_q + hq * D];
            std::vector<double> scores(static_cast<size_t>(kv_end - kv_beg));
            double mx = -1e30;
            for (int p = kv_beg; p < kv_end; ++p) {
                const double* kv = &K[static_cast<size_t>(p) * C_kv + hkv * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                scores[p - kv_beg] = dot * scale;
                if (scores[p - kv_beg] > mx) mx = scores[p - kv_beg];
            }
            double sum_w = 0.0;
            for (auto& sc : scores) { sc = std::exp(sc - mx); sum_w += sc; }
            double acc[D] = {};
            for (int p = kv_beg; p < kv_end; ++p) {
                const double w = scores[p - kv_beg] / sum_w;
                const double* vv = &V[static_cast<size_t>(p) * C_kv + hkv * D];
                for (int d = 0; d < D; ++d) acc[d] += w * vv[d];
            }
            const double* gv = &G[static_cast<size_t>(t) * C_q + hq * D];
            double* ov = &out_ref[static_cast<size_t>(t) * C_q + hq * D];
            for (int d = 0; d < D; ++d) {
                ov[d] = acc[d] * (1.0 / (1.0 + std::exp(-gv[d])));
            }
        }
    }
}

void check_attn_parity(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref,
                       double max_rel_l2, double min_cos, const char* label) {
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
    printf("  [PARITY] %-38s rel_L2=%.6f cos=%.7f\n", label, rel_l2, cos);
    CHECK(rel_l2 <= max_rel_l2 && cos >= min_cos,
          "%s failed: rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, rel_l2, max_rel_l2, cos, min_cos);
}

void test_swa_wraparound_chunked_and_decode(uint32_t& rng) {
    constexpr int Hq = 32, Hkv = 2, D = 128, W = 16;
    constexpr int S_total = 25; // Chunk 1: 12 (0..11), Chunk 2: 10 (12..21 wraps ring!), Decode: 22, 23, 24!
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    std::vector<double> ref_all;
    cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, ref_all);

    optc::StaticVramArena arena(32ULL << 20);
    auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_kring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_vring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_out    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
    auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemset(d_kring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_vring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));

    // Chunk 1: pos 0..11 (T=12)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring, d_out, d_pm, d_pl, d_po,
        d_pos, 12, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);

    // Chunk 2: pos 12..21 (T=10 -> wraps over slots 0..5 while pos 12..15 still need old slots 0..5!)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg + static_cast<size_t>(12) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
        d_out + static_cast<size_t>(12) * C_q, d_pm, d_pl, d_po,
        d_pos + 12, 10, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);

    // Decode T=1 steps: pos 22, 23, 24
    for (int p = 22; p < S_total; ++p) {
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
            d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
    }
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
    OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_attn_parity(got_all, ref_all, 0.008, 0.99995, "swa_W16_wraparound_chunk+decode");
}

void test_global_nope_mode(optc::kernels::DenseKvMode kv_mode, uint32_t& rng,
                           double max_rel_l2, double min_cos, const char* label) {
    constexpr int Hq = 32, Hkv = 2, D = 128;
    constexpr int S_pre = 530; // Spans 2 x 512-token pages!
    constexpr int S_total = S_pre + 5; // +1 T=1 decode (530) + 4 batch verify (531..534)
    constexpr int P = 2;
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    std::vector<double> ref_all;
    cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, /*swa_window=*/0, /*apply_rope=*/false, 0.0f, 3.87f, 1e-5f, ref_all);

    optc::StaticVramArena arena(64ULL << 20);
    auto* d_qkvg = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    __nv_bfloat16* d_k_bf16 = nullptr;
    __nv_bfloat16* d_v_bf16 = nullptr;
    uint32_t*      d_kv_q   = nullptr;
    float*         d_kv_sc  = nullptr;

    if (kv_mode == optc::kernels::DENSE_KV_BF16) {
        d_k_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
        d_v_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
    } else if (kv_mode == optc::kernels::DENSE_KV_K8V8) {
        d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 256);
        d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
    } else {
        d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 128);
        d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
    }

    const int S_sp = optc::kernels::kDenseAttnGlobalSplits;
    auto* d_pm  = arena.alloc_typed<float>(4ULL * Hq * S_sp);
    auto* d_pl  = arena.alloc_typed<float>(4ULL * Hq * S_sp);
    auto* d_po  = arena.alloc_typed<float>(4ULL * Hq * S_sp * D);
    auto* d_pt  = arena.alloc_typed<int32_t>(P);
    auto* d_pos = arena.alloc_typed<int32_t>(S_total);

    int32_t h_pt[P] = {1, 0}; // Non-identity page table verifies page_table indirection!
    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pt,   h_pt,          P * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Prefill T=530
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc, d_out, d_pm, d_pl, d_po,
        d_pt, d_pos, S_pre, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f);

    // Decode T=1 at pos=530
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg + static_cast<size_t>(S_pre) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
        d_out + static_cast<size_t>(S_pre) * C_q, d_pm, d_pl, d_po,
        d_pt, d_pos + S_pre, 1, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f);

    // Batch verify T=4 at pos=531..534
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg + static_cast<size_t>(S_pre + 1) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
        d_out + static_cast<size_t>(S_pre + 1) * C_q, d_pm, d_pl, d_po,
        d_pt, d_pos + S_pre + 1, 4, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
    OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_attn_parity(got_all, ref_all, max_rel_l2, min_cos, label);
    if (kv_mode == optc::kernels::DENSE_KV_K4V4) {
        std::vector<double> ref_k4v4_q;
        cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, /*swa_window=*/0, /*apply_rope=*/false, 0.0f, 3.87f, 1e-5f,
                           ref_k4v4_q, /*simulate_h128_k4v4=*/true);
        check_attn_parity(got_all, ref_k4v4_q, 0.015, 0.99980, "global_nope_K4V4_vs_exact_quant_ref");
    }

    // 10x CUDA Graph Determinism on T=1 Decode!
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg + static_cast<size_t>(S_pre) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
        d_out, d_pm, d_pl, d_po, d_pt, d_pos + S_pre, 1, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f, st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<uint16_t> ref_bits(C_q), cur_bits(C_q);
    for (int r = 0; r < 10; ++r) {
        OPTC_CK(cudaMemsetAsync(d_out, 0, C_q * sizeof(__nv_bfloat16), st));
        OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaStreamSynchronize(st));
        OPTC_CK(cudaMemcpy(cur_bits.data(), d_out, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (r == 0) ref_bits = cur_bits;
        else CHECK(ref_bits == cur_bits, "%s 10x Graph diff_bits != 0 on replay %d", label, r);
    }
    OPTC_CK(cudaGraphExecDestroy(exec));
    OPTC_CK(cudaGraphDestroy(graph));
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", label);
}

// ----------------------------------------------------------------------------
// Lever M1-5: Blackwell m16n8k16 BF16 TC FlashAttn SWA Wraparound (`T=128` + `T=16` + `T=1`)
//             + 10x CUDA Graph Determinism (`diff_bits == 0`)
// ----------------------------------------------------------------------------
void test_swa_tc_t16_and_t128_wraparound_and_graph(uint32_t& rng) {
    constexpr int Hq = 32, Hkv = 2, D = 128, W = 64;
    constexpr int T1 = 128, T2 = 16, T_dec = 2;
    constexpr int S_total = T1 + T2 + T_dec; // 146 tokens across W=64 wraparound!
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    std::vector<double> ref_all;
    cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, ref_all);

    optc::StaticVramArena arena(64ULL << 20);
    auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_kring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_vring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_out    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
    auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemset(d_kring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_vring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));

    // Chunk 1: T=128 (exercises dense_swa_prefill_tc_kernel + vec prep + vec commit with T > W!)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring, d_out, d_pm, d_pl, d_po,
        d_pos, T1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);

    // Save pre-chunk2 ring state so we can replay T=16 inside a 10x CUDA Graph!
    std::vector<uint16_t> h_kr_snap(static_cast<size_t>(Hkv) * W * D);
    std::vector<uint16_t> h_vr_snap(static_cast<size_t>(Hkv) * W * D);
    OPTC_CK(cudaDeviceSynchronize());
    OPTC_CK(cudaMemcpy(h_kr_snap.data(), d_kring, h_kr_snap.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    OPTC_CK(cudaMemcpy(h_vr_snap.data(), d_vring, h_vr_snap.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    // Chunk 2: T=16 (exercises dense_swa_small_t_tc_kernel reading pre-chunk ring + chunk!)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg + static_cast<size_t>(T1) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
        d_out + static_cast<size_t>(T1) * C_q, d_pm, d_pl, d_po,
        d_pos + T1, T2, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);

    // Decode T=1 steps (exercises adaptive split SWA decode + vec prep!)
    for (int p = T1 + T2; p < S_total; ++p) {
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
            d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
    }
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
    OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_attn_parity(got_all, ref_all, 0.008, 0.99995, "swa_tc_W64_T128+T16+T1_wraparound");

    // 10x CUDA Graph Determinism for T=16 SWA TC & T=128 SWA TC
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    {
        cudaGraph_t g16 = nullptr;
        cudaGraphExec_t e16 = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(T1) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out, d_pm, d_pl, d_po, d_pos + T1, T2, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &g16));
        OPTC_CK(cudaGraphInstantiate(&e16, g16, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(T2) * C_q), cur_b(static_cast<size_t>(T2) * C_q);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemcpyAsync(d_kring, h_kr_snap.data(), h_kr_snap.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaMemcpyAsync(d_vring, h_vr_snap.data(), h_vr_snap.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaMemsetAsync(d_out, 0, ref_b.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(e16, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_out, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "swa_tc T=16 10x Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(e16));
        OPTC_CK(cudaGraphDestroy(g16));
        printf("  [PASS] 10x CUDA Graph Determinism (swa_tc_T16 -> diff_bits == 0)\n");
    }
    {
        cudaGraph_t g128 = nullptr;
        cudaGraphExec_t e128 = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dense_swa_attn(
            d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out, d_pm, d_pl, d_po, d_pos, T1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &g128));
        OPTC_CK(cudaGraphInstantiate(&e128, g128, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(T1) * C_q), cur_b(static_cast<size_t>(T1) * C_q);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_kring, 0, h_kr_snap.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaMemsetAsync(d_vring, 0, h_vr_snap.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaMemsetAsync(d_out, 0, ref_b.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(e128, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_out, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "swa_tc T=128 10x Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(e128));
        OPTC_CK(cudaGraphDestroy(g128));
        printf("  [PASS] 10x CUDA Graph Determinism (swa_tc_T128 -> diff_bits == 0)\n");
    }
    OPTC_CK(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------
// Lever M1-5: Global NoPE TC FlashAttn (`BF16`/`K8V8`/`K4V4`) at `T=128` AND `T=16`
//             + 10x CUDA Graph Determinism (`diff_bits == 0`)
// ----------------------------------------------------------------------------
void test_global_nope_tc_t16_t128_and_graph(
    optc::kernels::DenseKvMode kv_mode, uint32_t& rng,
    double max_rel_l2, double min_cos, const char* label
) {
    constexpr int Hq = 32, Hkv = 2, D = 128;
    constexpr int T128 = 128, T16 = 16;
    constexpr int S_total = T128 + T16; // 144 tokens
    constexpr int P = 1;
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    std::vector<double> ref_all;
    cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, 0, false, 0.0f, 3.87f, 1e-5f, ref_all);

    optc::StaticVramArena arena(64ULL << 20);
    auto* d_qkvg = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    __nv_bfloat16* d_k_bf16 = nullptr;
    __nv_bfloat16* d_v_bf16 = nullptr;
    uint32_t*      d_kv_q   = nullptr;
    float*         d_kv_sc  = nullptr;

    if (kv_mode == optc::kernels::DENSE_KV_BF16) {
        d_k_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
        d_v_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
    } else if (kv_mode == optc::kernels::DENSE_KV_K8V8) {
        d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 256);
        d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
    } else {
        d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 128);
        d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
    }

    const int S_sp = optc::kernels::kDenseAttnGlobalSplits;
    auto* d_pm  = arena.alloc_typed<float>(static_cast<size_t>(T16) * Hq * S_sp);
    auto* d_pl  = arena.alloc_typed<float>(static_cast<size_t>(T16) * Hq * S_sp);
    auto* d_po  = arena.alloc_typed<float>(static_cast<size_t>(T16) * Hq * S_sp * D);
    auto* d_pt  = arena.alloc_typed<int32_t>(P);
    auto* d_pos = arena.alloc_typed<int32_t>(S_total);

    const int32_t h_pt[P] = {0};
    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pt,   h_pt,          P * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Prefill T=128 (exercises dense_global_prefill_tc_kernel<KV_MODE>!)
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc, d_out, d_pm, d_pl, d_po,
        d_pt, d_pos, T128, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f);
    // Batch verify T=16 (exercises adaptive split decode at T=16!)
    optc::kernels::launch_dense_global_nope_attn(
        d_qkvg + static_cast<size_t>(T128) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
        d_out + static_cast<size_t>(T128) * C_q, d_pm, d_pl, d_po,
        d_pt, d_pos + T128, T16, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
    OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_attn_parity(got_all, ref_all, max_rel_l2, min_cos, label);

    // 10x CUDA Graph Determinism for T=128 AND T=16!
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    {
        cudaGraph_t g128 = nullptr;
        cudaGraphExec_t e128 = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc, d_out, d_pm, d_pl, d_po,
            d_pt, d_pos, T128, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &g128));
        OPTC_CK(cudaGraphInstantiate(&e128, g128, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(T128) * C_q), cur_b(static_cast<size_t>(T128) * C_q);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_out, 0, ref_b.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(e128, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_out, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "%s T=128 10x Graph diff_bits != 0 on replay %d", label, r);
        }
        OPTC_CK(cudaGraphExecDestroy(e128));
        OPTC_CK(cudaGraphDestroy(g128));
    }
    {
        cudaGraph_t g16 = nullptr;
        cudaGraphExec_t e16 = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dense_global_nope_attn(
            d_qkvg + static_cast<size_t>(T128) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
            d_out + static_cast<size_t>(T128) * C_q, d_pm, d_pl, d_po,
            d_pt, d_pos + T128, T16, Hq, Hkv, kv_mode, true, 3.87f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &g16));
        OPTC_CK(cudaGraphInstantiate(&e16, g16, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(T16) * C_q), cur_b(static_cast<size_t>(T16) * C_q);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_out + static_cast<size_t>(T128) * C_q, 0, ref_b.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(e16, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_out + static_cast<size_t>(T128) * C_q,
                               cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "%s T=16 10x Graph diff_bits != 0 on replay %d", label, r);
        }
        OPTC_CK(cudaGraphExecDestroy(e16));
        OPTC_CK(cudaGraphDestroy(g16));
    }
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] 10x CUDA Graph Determinism (%s T=128 & T=16 -> diff_bits == 0)\n", label);
}

// ----------------------------------------------------------------------------
// Regression test for small-GQA (`4Q/2KV`, `gqa=2`) + `swa_window=16` + odd `T`
// (divergent causal/SWA rows inside a single m16 warp — catches any warp-sync deadlock!)
// ----------------------------------------------------------------------------
void test_small_gqa_4q2kv_swa16_and_global(uint32_t& rng) {
    constexpr int Hq = 4, Hkv = 2, D = 128, W = 16;
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;

    // 1. SWA-16: T1=37 (>32, partial warp + diagonal SWA divergence) + T2=17 (<=32 wraparound) + 2x T=1
    {
        constexpr int T1 = 37, T2 = 17, S_total = T1 + T2 + 2;
        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

        std::vector<double> ref_all;
        cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, ref_all);

        optc::StaticVramArena arena(16ULL << 20);
        auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
        auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
        auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
        auto* d_kring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_vring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_out    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
        auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

        std::vector<int32_t> h_pos(S_total);
        for (int i = 0; i < S_total; ++i) h_pos[i] = i;
        OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_kring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_vring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));

        optc::kernels::launch_dense_swa_attn(
            d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring, d_out, d_pm, d_pl, d_po,
            d_pos, T1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(T1) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out + static_cast<size_t>(T1) * C_q, d_pm, d_pl, d_po,
            d_pos + T1, T2, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
        for (int p = T1 + T2; p < S_total; ++p) {
            optc::kernels::launch_dense_swa_attn(
                d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
                d_out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
                d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
        }
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
        OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_attn_parity(got_all, ref_all, 0.008, 0.99995, "swa_4Q2KV_W16_T37+T17+T1_odd_gqa");
    }

    // 2. Global NoPE (BF16, K8V8, K4V4): T1=19 (>16 partial warp) + T2=37 (multi-tile divergent) + T=1
    const optc::kernels::DenseKvMode modes[3] = {
        optc::kernels::DENSE_KV_BF16, optc::kernels::DENSE_KV_K8V8, optc::kernels::DENSE_KV_K4V4
    };
    const double l2_lim[3]  = {0.008, 0.030, 0.300};
    const double cos_lim[3] = {0.99995, 0.99950, 0.95000};
    const char*  names[3]   = {"global_4Q2KV_BF16_T19+T37+T1", "global_4Q2KV_K8V8_T19+T37+T1", "global_4Q2KV_K4V4_T19+T37+T1"};

    for (int m = 0; m < 3; ++m) {
        constexpr int T1 = 19, T2 = 37, S_total = T1 + T2 + 1;
        constexpr int P = 1;
        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

        std::vector<double> ref_all;
        cpu_ref_dense_attn(h_qkvg, S_total, Hq, Hkv, 0, false, 0.0f, 3.87f, 1e-5f, ref_all);

        optc::StaticVramArena arena(16ULL << 20);
        auto* d_qkvg = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
        auto* d_q    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        auto* d_out  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        __nv_bfloat16* d_k_bf16 = nullptr;
        __nv_bfloat16* d_v_bf16 = nullptr;
        uint32_t*      d_kv_q   = nullptr;
        float*         d_kv_sc  = nullptr;
        if (modes[m] == optc::kernels::DENSE_KV_BF16) {
            d_k_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
            d_v_bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(P) * Hkv * 512 * D);
        } else if (modes[m] == optc::kernels::DENSE_KV_K8V8) {
            d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 256);
            d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
        } else {
            d_kv_q  = arena.alloc_typed<uint32_t>(static_cast<size_t>(P) * Hkv * 128 * 128);
            d_kv_sc = arena.alloc_typed<float>(static_cast<size_t>(P) * Hkv * 128 * 8);
        }
        const int S_sp = optc::kernels::kDenseAttnGlobalSplits;
        auto* d_pm  = arena.alloc_typed<float>(static_cast<size_t>(Hq) * S_sp);
        auto* d_pl  = arena.alloc_typed<float>(static_cast<size_t>(Hq) * S_sp);
        auto* d_po  = arena.alloc_typed<float>(static_cast<size_t>(Hq) * S_sp * D);
        auto* d_pt  = arena.alloc_typed<int32_t>(P);
        auto* d_pos = arena.alloc_typed<int32_t>(S_total);
        const int32_t h_pt[P] = {0};
        std::vector<int32_t> h_pos(S_total);
        for (int i = 0; i < S_total; ++i) h_pos[i] = i;
        OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pt,   h_pt,          P * sizeof(int32_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc, d_out, d_pm, d_pl, d_po,
            d_pt, d_pos, T1, Hq, Hkv, modes[m], true, 3.87f, 1e-5f);
        optc::kernels::launch_dense_global_nope_attn(
            d_qkvg + static_cast<size_t>(T1) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
            d_out + static_cast<size_t>(T1) * C_q, d_pm, d_pl, d_po,
            d_pt, d_pos + T1, T2, Hq, Hkv, modes[m], true, 3.87f, 1e-5f);
        optc::kernels::launch_dense_global_nope_attn(
            d_qkvg + static_cast<size_t>(T1 + T2) * stride, d_q, d_k_bf16, d_v_bf16, d_kv_q, d_kv_sc,
            d_out + static_cast<size_t>(T1 + T2) * C_q, d_pm, d_pl, d_po,
            d_pt, d_pos + T1 + T2, 1, Hq, Hkv, modes[m], true, 3.87f, 1e-5f);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
        OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_attn_parity(got_all, ref_all, l2_lim[m], cos_lim[m], names[m]);
    }
}

// ----------------------------------------------------------------------------
// Salvage #2 Invariant Test: `T = 1024 > swa_window = 512` (2x ring wrap!)
// Verifies Lock #4 `dense_swa_prefill_tc_kernel` + trailing-W `dense_swa_ring_commit_vec_kernel`
// + follow-up `T=16` & `T=1` decode against exact FP64 CPU reference (`rel_L2 < 5e-3`)!
// ----------------------------------------------------------------------------
void test_swa_tc_t1024_w512_exceeds_window(uint32_t& rng) {
    constexpr int Hq = 32, Hkv = 2, D = 128, W = 512;
    constexpr int T1 = 1024, T2 = 16, T_dec = 2;
    constexpr int S_total = T1 + T2 + T_dec; // 1042 tokens (`T1 == 2 * W`!)
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;
    const int gqa = Hq / Hkv;
    const double scale = 3.87 / std::sqrt(static_cast<double>(D));

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    optc::StaticVramArena arena(128ULL << 20);
    auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_kring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_vring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
    auto* d_out    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
    auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemset(d_kring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_vring, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));

    // Chunk 1: T = 1024 (> W = 512 -> ring commit MUST write only trailing 512 tokens with 0 slot race!)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring, d_out, d_pm, d_pl, d_po,
        d_pos, T1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
    // Chunk 2: T = 16 (reads post-chunk1 ring [512..1023] + chunk2 [1024..1039])
    optc::kernels::launch_dense_swa_attn(
        d_qkvg + static_cast<size_t>(T1) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
        d_out + static_cast<size_t>(T1) * C_q, d_pm, d_pl, d_po,
        d_pos + T1, T2, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
    // Decode T = 1 at pos = 1040, 1041 (verifies ring integrity after T1=1024 + T2=16!)
    for (int p = T1 + T2; p < S_total; ++p) {
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
            d_out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
            d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
    }
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_all(static_cast<size_t>(S_total) * C_q);
    OPTC_CK(cudaMemcpy(got_all.data(), d_out, got_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Precompute FP64 K, V for all 1042 tokens and verify ALL boundary + strided tokens in exact FP64!
    auto qk_norm_rope = [&](const __nv_bfloat16* src, double* dst, int pos) {
        double tmp[D], ss = 0.0;
        for (int d = 0; d < D; ++d) {
            tmp[d] = static_cast<double>(bf16_to_f32(src[d]));
            ss += tmp[d] * tmp[d];
        }
        const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
        for (int d = 0; d < D; ++d) tmp[d] *= inv;
        for (int i = 0; i < 64; ++i) {
            const double freq = std::pow(500000.0, -static_cast<double>(2 * i) / 128.0);
            const double ang = static_cast<double>(pos) * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            dst[i]      = tmp[i] * c - tmp[i + 64] * s;
            dst[i + 64] = tmp[i + 64] * c + tmp[i] * s;
        }
    };
    std::vector<double> K(static_cast<size_t>(S_total) * C_kv), V(static_cast<size_t>(S_total) * C_kv);
    for (int t = 0; t < S_total; ++t) {
        const __nv_bfloat16* row = &h_qkvg[static_cast<size_t>(t) * stride];
        for (int h = 0; h < Hkv; ++h) {
            qk_norm_rope(row + C_q + h * D, &K[static_cast<size_t>(t) * C_kv + h * D], t);
            for (int d = 0; d < D; ++d) {
                V[static_cast<size_t>(t) * C_kv + h * D + d] =
                    static_cast<double>(bf16_to_f32(row[C_q + C_kv + h * D + d]));
            }
        }
    }

    // Check critical positions: [0..7], [508..519] (W wrap), [1016..1041] (T1 end + T2=16 + T=1 decode) + strided interior
    std::vector<int> check_ts;
    for (int t = 0; t < S_total; ++t) {
        if (t < 8 || (t >= W - 4 && t < W + 8) || t >= T1 - 8 || (t % 64) == 31) {
            check_ts.push_back(t);
        }
    }
    std::vector<__nv_bfloat16> got_sub;
    std::vector<double> ref_sub;
    got_sub.reserve(check_ts.size() * C_q);
    ref_sub.reserve(check_ts.size() * C_q);
    for (int t : check_ts) {
        const __nv_bfloat16* row = &h_qkvg[static_cast<size_t>(t) * stride];
        const int kv_beg = std::max(0, t - (W - 1));
        const int kv_end = t + 1;
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            double qv[D];
            qk_norm_rope(row + hq * D, qv, t);
            std::vector<double> sc(static_cast<size_t>(kv_end - kv_beg));
            double mx = -1e30;
            for (int p = kv_beg; p < kv_end; ++p) {
                const double* kv = &K[static_cast<size_t>(p) * C_kv + hkv * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                sc[p - kv_beg] = dot * scale;
                if (sc[p - kv_beg] > mx) mx = sc[p - kv_beg];
            }
            double sum_w = 0.0;
            for (auto& x : sc) { x = std::exp(x - mx); sum_w += x; }
            double acc[D] = {};
            for (int p = kv_beg; p < kv_end; ++p) {
                const double w = sc[p - kv_beg] / sum_w;
                const double* vv = &V[static_cast<size_t>(p) * C_kv + hkv * D];
                for (int d = 0; d < D; ++d) acc[d] += w * vv[d];
            }
            for (int d = 0; d < D; ++d) {
                const double g = static_cast<double>(bf16_to_f32(row[C_q + 2 * C_kv + hq * D + d]));
                ref_sub.push_back(acc[d] * (1.0 / (1.0 + std::exp(-g))));
                got_sub.push_back(got_all[static_cast<size_t>(t) * C_q + hq * D + d]);
            }
        }
    }
    check_attn_parity(got_sub, ref_sub, 0.005, 0.99995, "swa_tc_T1024_W512_2x_wrap+T16+T1");
}

// ----------------------------------------------------------------------------
// Lever M2-4: Ultra-Fused SWA T=1 Parity (pos=0, 1, wraparound, W=512 1-pass & W=2048 split-4),
//             10x CUDA Graph Determinism (`diff_bits == 0`), and Cold-L2 A/B Benchmark vs Wave M1!
// ----------------------------------------------------------------------------
static __global__ void m2_flush_l2_kernel(uint4* buf, size_t n_u4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(static_cast<uint32_t>(i), 1u, 2u, 3u);
    }
}

void test_swa_m2_4_fused_parity_graph_and_cold_l2_ab(uint32_t& rng) {
    constexpr int D = 128;

    // 1. Exact Parity vs Wave M1 & FP64 CPU Reference across W=512 (1-pass, 32Q/4KV) and W=2048 (split-4, 32Q/2KV)
    //    Includes pos=0 (empty history!), pos=1, and post-wraparound T=1 decode steps!
    auto verify_regime = [&](int Hq, int Hkv, int W, const char* tag) {
        const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;
        // Start from pos=0 via T=1 steps (0, 1, 2), then bulk-prefill past wraparound + 3x T=1 steps!
        const int S_init = 3;
        const int S_bulk = W + 7;
        const int S_tail = 3;
        const int S_total = S_init + S_bulk + S_tail;

        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

        optc::StaticVramArena arena(128ULL << 20);
        auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
        auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_bulk) * C_q);
        auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_bulk) * C_kv);
        auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_bulk) * C_kv);
        auto* d_kr_m1  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_vr_m1  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_kr_m2  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_vr_m2  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_out_m1 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        auto* d_out_m2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
        auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
        auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

        std::vector<int32_t> h_pos(S_total);
        for (int i = 0; i < S_total; ++i) h_pos[i] = i;
        OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto run_seq = [&](bool fused_on, __nv_bfloat16* kr, __nv_bfloat16* vr, __nv_bfloat16* out) {
            optc::kernels::optc_set_muse_swa_t1_fused(fused_on);
            OPTC_CK(cudaMemset(kr, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(vr, 0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
            // pos = 0, 1, 2 via T=1
            for (int p = 0; p < S_init; ++p) {
                optc::kernels::launch_dense_swa_attn(
                    d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, kr, vr,
                    out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
                    d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
            }
            // Bulk prefill past wraparound
            optc::kernels::launch_dense_swa_attn(
                d_qkvg + static_cast<size_t>(S_init) * stride, d_q, d_kchunk, d_vchunk, kr, vr,
                out + static_cast<size_t>(S_init) * C_q, d_pm, d_pl, d_po,
                d_pos + S_init, S_bulk, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
            // Tail T=1 decode steps across full wrapped window
            for (int p = S_init + S_bulk; p < S_total; ++p) {
                optc::kernels::launch_dense_swa_attn(
                    d_qkvg + static_cast<size_t>(p) * stride, d_q, d_kchunk, d_vchunk, kr, vr,
                    out + static_cast<size_t>(p) * C_q, d_pm, d_pl, d_po,
                    d_pos + p, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f);
            }
            OPTC_CK(cudaDeviceSynchronize());
        };

        run_seq(false, d_kr_m1, d_vr_m1, d_out_m1);
        run_seq(true,  d_kr_m2, d_vr_m2, d_out_m2);

        // Compare ALL T=1 steps (pos=0,1,2 and tail wrapped steps) between M2-4 and M1!
        std::vector<__nv_bfloat16> got_m1(static_cast<size_t>(S_total) * C_q);
        std::vector<__nv_bfloat16> got_m2(static_cast<size_t>(S_total) * C_q);
        OPTC_CK(cudaMemcpy(got_m1.data(), d_out_m1, got_m1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(got_m2.data(), d_out_m2, got_m2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> sub_m2;
        std::vector<double> sub_m1;
        for (int p = 0; p < S_total; ++p) {
            if (p < S_init || p >= S_init + S_bulk) {
                for (int i = 0; i < C_q; ++i) {
                    sub_m2.push_back(got_m2[static_cast<size_t>(p) * C_q + i]);
                    sub_m1.push_back(static_cast<double>(bf16_to_f32(got_m1[static_cast<size_t>(p) * C_q + i])));
                }
            }
        }
        check_attn_parity(sub_m2, sub_m1, 0.002, 0.99999, tag);

        // 10x CUDA Graph Determinism (`diff_bits == 0`) on M2-4 T=1!
        optc::kernels::optc_set_muse_swa_t1_fused(true);
        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        const int p_test = S_total - 1;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        optc::kernels::launch_dense_swa_attn(
            d_qkvg + static_cast<size_t>(p_test) * stride, d_q, d_kchunk, d_vchunk, d_kr_m2, d_vr_m2,
            d_out_m2, d_pm, d_pl, d_po, d_pos + p_test, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &g));
        OPTC_CK(cudaGraphInstantiate(&ge, g, 0));

        std::vector<uint16_t> ref_b(C_q), cur_b(C_q);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_out_m2, 0, static_cast<size_t>(C_q) * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(ge, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_out_m2, static_cast<size_t>(C_q) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "%s M2-4 10x Graph diff_bits != 0 on replay %d", tag, r);
        }
        OPTC_CK(cudaGraphExecDestroy(ge));
        OPTC_CK(cudaGraphDestroy(g));
        OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] 10x CUDA Graph Determinism (%s -> diff_bits == 0)\n", tag);
    };

    verify_regime(32, 4, 512,  "swa_m2_4_1pass_32Q4KV_W512_vs_M1");
    verify_regime(32, 2, 2048, "swa_m2_4_split4_32Q2KV_W2048_vs_M1");

    // 2. Cold-L2 L1 A/B Benchmark (`M2-4` vs Wave M1) at pos = {64, 166, 230, 512, 4096}
    auto bench_cold_l2 = [&](int Hq, int Hkv, int W, const char* label) {
        const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;
        optc::StaticVramArena arena(200ULL << 20);
        auto* d_qkvg  = arena.alloc_typed<__nv_bfloat16>(stride);
        auto* d_q     = arena.alloc_typed<__nv_bfloat16>(C_q);
        auto* d_kr    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_vr    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * W * D);
        auto* d_out   = arena.alloc_typed<__nv_bfloat16>(C_q);
        auto* d_pm    = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_pl    = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
        auto* d_po    = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
        auto* d_pos   = arena.alloc_typed<int32_t>(1);
        const size_t flush_n = (128ULL << 20) / sizeof(uint4);
        auto* d_flush = arena.alloc_typed<uint4>(flush_n);

        OPTC_CK(cudaMemset(d_qkvg, 0, static_cast<size_t>(stride) * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_kr,   0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(d_vr,   0, static_cast<size_t>(Hkv) * W * D * sizeof(__nv_bfloat16)));

        cudaStream_t st = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreate(&e0));
        OPTC_CK(cudaEventCreate(&e1));

        printf("  [BENCH Cold-L2 A/B] %s (Hq=%d, Hkv=%d, W=%d, D=128)\n", label, Hq, Hkv, W);
        const int positions[] = {64, 166, 230, 512, 4096};
        for (int pos : positions) {
            OPTC_CK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            auto time_cold = [&](bool fused_on) -> float {
                optc::kernels::optc_set_muse_swa_t1_fused(fused_on);
                optc::kernels::launch_dense_swa_attn(
                    d_qkvg, d_q, nullptr, nullptr, d_kr, d_vr, d_out, d_pm, d_pl, d_po,
                    d_pos, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st);
                OPTC_CK(cudaStreamSynchronize(st));
                float sum_ms = 0.0f;
                constexpr int ITERS = 20;
                for (int it = 0; it < ITERS; ++it) {
                    m2_flush_l2_kernel<<<static_cast<unsigned>((flush_n + 255) / 256), 256, 0, st>>>(d_flush, flush_n);
                    OPTC_CK(cudaEventRecord(e0, st));
                    optc::kernels::launch_dense_swa_attn(
                        d_qkvg, d_q, nullptr, nullptr, d_kr, d_vr, d_out, d_pm, d_pl, d_po,
                        d_pos, 1, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st);
                    OPTC_CK(cudaEventRecord(e1, st));
                    OPTC_CK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
                    sum_ms += ms;
                }
                return (sum_ms / ITERS) * 1000.0f;
            };
            const float us_m1 = time_cold(false);
            const float us_m2 = time_cold(true);
            printf("    pos=%4d | M1=%6.2f us | M2-4=%6.2f us | speedup=%.2fx\n",
                   pos, us_m1, us_m2, us_m1 / us_m2);
            CHECK(us_m2 < us_m1, "%s Cold-L2 regression at pos=%d: M2-4=%.2f us >= M1=%.2f us",
                  label, pos, us_m2, us_m1);
        }

        OPTC_CK(cudaEventDestroy(e0));
        OPTC_CK(cudaEventDestroy(e1));
        OPTC_CK(cudaStreamDestroy(st));
        optc::kernels::optc_set_muse_swa_t1_fused(true);
    };

    bench_cold_l2(32, 4, 512,  "Muse-SWA-W512-4KV");
    bench_cold_l2(32, 2, 2048, "Muse-SWA-W2048-2KV");
}

// Wave E3c-M1 L1 Parity: `past_len > 0` (`T=65` crossing `K_ring`/`K_chunk` + `ring_cap != swa_window`)!
void test_swa_e3c_past_len_ring_cap_parity(uint32_t& rng) {
    constexpr int Hq = 32, Hkv = 2, D = 128, W = 64, RCAP = 96;
    constexpr int T_past = 83;  // > W and crosses ring wraparound on second chunk!
    constexpr int T_cur  = 65;  // > 32 -> dispatches dense_swa_prefill_e3c_4w_kernel!
    constexpr int S_total = T_past + T_cur;
    const int C_q = Hq * D, C_kv = Hkv * D, stride = 2 * C_q + 2 * C_kv;
    const int gqa = Hq / Hkv;
    const double scale = 3.87 / std::sqrt(static_cast<double>(D));

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(S_total) * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 1.0f));

    optc::StaticVramArena arena(64ULL << 20);
    auto* d_qkvg   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * stride);
    auto* d_q      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_kchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_vchunk = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_kv);
    auto* d_kring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * RCAP * D);
    auto* d_vring  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(Hkv) * RCAP * D);
    auto* d_out    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S_total) * C_q);
    auto* d_pm     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_pl     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits);
    auto* d_po     = arena.alloc_typed<float>(static_cast<size_t>(Hq) * optc::kernels::kDenseAttnSwaSplits * D);
    auto* d_pos    = arena.alloc_typed<int32_t>(S_total);

    std::vector<int32_t> h_pos(S_total);
    for (int i = 0; i < S_total; ++i) h_pos[i] = i;
    OPTC_CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos,  h_pos.data(),  S_total * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemset(d_kring, 0, static_cast<size_t>(Hkv) * RCAP * D * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMemset(d_vring, 0, static_cast<size_t>(Hkv) * RCAP * D * sizeof(__nv_bfloat16)));

    // Chunk 1: prefill `T_past = 83` into ring (`ring_cap = 96 != swa_window = 64`)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg, d_q, d_kchunk, d_vchunk, d_kring, d_vring, d_out, d_pm, d_pl, d_po,
        d_pos, T_past, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, nullptr, nullptr, nullptr, RCAP);
    // Chunk 2: prefill `T_cur = 65` with `past_len = 83 > 0` (crosses K_ring -> K_chunk + RCAP=96 wraparound!)
    optc::kernels::launch_dense_swa_attn(
        d_qkvg + static_cast<size_t>(T_past) * stride, d_q, d_kchunk, d_vchunk, d_kring, d_vring,
        d_out + static_cast<size_t>(T_past) * C_q, d_pm, d_pl, d_po,
        d_pos + T_past, T_cur, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, nullptr, nullptr, nullptr, RCAP);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_cur(static_cast<size_t>(T_cur) * C_q);
    OPTC_CK(cudaMemcpy(got_cur.data(), d_out + static_cast<size_t>(T_past) * C_q,
                       got_cur.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    auto qk_norm_rope = [&](const __nv_bfloat16* src, double* dst, int pos) {
        double tmp[D], ss = 0.0;
        for (int d = 0; d < D; ++d) {
            tmp[d] = static_cast<double>(bf16_to_f32(src[d]));
            ss += tmp[d] * tmp[d];
        }
        const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
        for (int d = 0; d < D; ++d) tmp[d] *= inv;
        for (int i = 0; i < 64; ++i) {
            const double freq = std::pow(500000.0, -static_cast<double>(2 * i) / 128.0);
            const double ang = static_cast<double>(pos) * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            dst[i]      = tmp[i] * c - tmp[i + 64] * s;
            dst[i + 64] = tmp[i + 64] * c + tmp[i] * s;
        }
    };
    std::vector<double> K(static_cast<size_t>(S_total) * C_kv), V(static_cast<size_t>(S_total) * C_kv);
    for (int t = 0; t < S_total; ++t) {
        const __nv_bfloat16* row = &h_qkvg[static_cast<size_t>(t) * stride];
        for (int h = 0; h < Hkv; ++h) {
            qk_norm_rope(row + C_q + h * D, &K[static_cast<size_t>(t) * C_kv + h * D], t);
            for (int d = 0; d < D; ++d) {
                V[static_cast<size_t>(t) * C_kv + h * D + d] =
                    static_cast<double>(bf16_to_f32(row[C_q + C_kv + h * D + d]));
            }
        }
    }
    std::vector<double> ref_cur(static_cast<size_t>(T_cur) * C_q);
    for (int lc = 0; lc < T_cur; ++lc) {
        const int t = T_past + lc;
        const __nv_bfloat16* row = &h_qkvg[static_cast<size_t>(t) * stride];
        const int kv_beg = std::max(0, t - (W - 1));
        const int kv_end = t + 1;
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            double qv[D];
            qk_norm_rope(row + hq * D, qv, t);
            std::vector<double> sc(static_cast<size_t>(kv_end - kv_beg));
            double mx = -1e30;
            for (int p = kv_beg; p < kv_end; ++p) {
                const double* kv = &K[static_cast<size_t>(p) * C_kv + hkv * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                sc[p - kv_beg] = dot * scale;
                if (sc[p - kv_beg] > mx) mx = sc[p - kv_beg];
            }
            double sum_w = 0.0;
            for (auto& x : sc) { x = std::exp(x - mx); sum_w += x; }
            double acc[D] = {};
            for (int p = kv_beg; p < kv_end; ++p) {
                const double w = sc[p - kv_beg] / sum_w;
                const double* vv = &V[static_cast<size_t>(p) * C_kv + hkv * D];
                for (int d = 0; d < D; ++d) acc[d] += w * vv[d];
            }
            for (int d = 0; d < D; ++d) {
                const double g = static_cast<double>(bf16_to_f32(row[C_q + 2 * C_kv + hq * D + d]));
                ref_cur[static_cast<size_t>(lc) * C_q + hq * D + d] = acc[d] * (1.0 / (1.0 + std::exp(-g)));
            }
        }
    }
    check_attn_parity(got_cur, ref_cur, 0.005, 0.99995, "swa_e3c_past83_T65_W64_rcap96_ring+chunk");
}

} // namespace

int main() {
    printf("=== L1 Test: Phase 1A Dense Hybrid Attention (D=128 32Q/2KV SWA + Global NoPE) ===\n");
    uint32_t rng = 0xCAFEBABEu;

    test_swa_wraparound_chunked_and_decode(rng);
    test_global_nope_mode(optc::kernels::DENSE_KV_BF16, rng, 0.008, 0.99995, "global_nope_BF16_2pages_pre+dec");
    test_global_nope_mode(optc::kernels::DENSE_KV_K8V8, rng, 0.030, 0.99950, "global_nope_K8V8_2pages_pre+dec");
    test_global_nope_mode(optc::kernels::DENSE_KV_K4V4, rng, 0.300, 0.95000, "global_nope_K4V4_H128_2pages_pre+dec");
    test_swa_tc_t16_and_t128_wraparound_and_graph(rng);
    test_global_nope_tc_t16_t128_and_graph(optc::kernels::DENSE_KV_BF16, rng, 0.008, 0.99995, "global_tc_BF16_T128+T16");
    test_global_nope_tc_t16_t128_and_graph(optc::kernels::DENSE_KV_K8V8, rng, 0.030, 0.99950, "global_tc_K8V8_T128+T16");
    test_global_nope_tc_t16_t128_and_graph(optc::kernels::DENSE_KV_K4V4, rng, 0.300, 0.95000, "global_tc_K4V4_T128+T16");
    test_small_gqa_4q2kv_swa16_and_global(rng);
    test_swa_tc_t1024_w512_exceeds_window(rng);
    test_swa_e3c_past_len_ring_cap_parity(rng);
    test_swa_m2_4_fused_parity_graph_and_cold_l2_ab(rng);

    printf("[PASS] test_phase1_dense_hybrid_attn: ALL checks passed!\n");
    return 0;
}
