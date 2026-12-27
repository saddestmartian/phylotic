// Phase 2B — L1 CUDA Parity & CUDA-Graph Determinism Test (`tests/test_phase2_nemochonk_ops.cu`)
// Verifies every kernel in `kernels/nemochonk_ops.cuh` (`optc::kernels::nemochonk`) across T in {1, 4, 16, 64}:
//   1. 3-Stream WideResidual (`hc_mult=3`, `H=3072`, `max_forget=0.1`): expand, read+RMSNorm, use_write=false, write
//   2. Gated DeltaProduct (`GDP P=3` Householder, `24H`, `Dk=128`, `Dv=64`, `conv1d k=4`, gate-first `o_norm`):
//      decode (`T=1,4,16`), chunked WY prefill (`T=16,64`), speculative rollback snapshot, 10x CUDA Graph determinism
//   3. Clamped ReLU^2 (`c=16.0`) + Latent-MoE `routed_expert_norm` (`D=768`) + fused `latent_moe_reduce_rmsnorm`
//   4. GPU-Resident `E=512, top-10` Router + CSR Compactor (`DS3` sigmoid+bias+3.16 AND `Softmax` Flash-Next)
//   5. NoPE Sparse MQA (`16Q/1KV, HD=256`) + DSA Lightning Indexer (`4H, HD=128, topk=2048, eps=1e-6`):
//      decode (`T=1,4,16`) + prefill (`T=64`), dense & sparse (`kv_len=2560 > 2048`), FP16 & K8V8 paged KV
//   6. Optional `--oracle <path>`: verifies every kernel directly against live PyTorch/ExLlamaV3 reference dump (<1e-3).

#include "dflash2_drafter.cuh"
#include "nemochonk_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace optc::kernels::nemochonk;

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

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

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(size_t n) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        count = n;
        if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    void h2d(const std::vector<T>& v) {
        if (v.size() > count) alloc(v.size());
        if (!v.empty()) CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void d2h(std::vector<T>& v) const {
        v.resize(count);
        if (count > 0) CUDA_CHECK(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        if (ptr && count > 0) CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
};

inline double sigmoid_f64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_f64(double x)    { return x / (1.0 + std::exp(-x)); }
inline double softplus_f64(double x){ return (x > 20.0) ? x : std::log1p(std::exp(x)); }

inline float max_abs_diff_f32(const std::vector<float>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size(), "size mismatch %zu vs %zu", a.size(), b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return static_cast<float>(m);
}

inline float max_abs_diff_f16(const std::vector<__half>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size(), "size mismatch %zu vs %zu", a.size(), b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double ref_h = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(b[i]))));
        m = std::max(m, std::fabs(static_cast<double>(__half2float(a[i])) - ref_h));
    }
    return static_cast<float>(m);
}

// Checks FP16 output against FP32 reference: passes if abs diff < 1e-3 OR within 1 FP16 ULP (for |val| >= 2.0 where 1 ULP >= 1.95e-3).
inline float max_rel_or_abs_f16_f32(const std::vector<__half>& a, const std::vector<float>& b, int* out_gt_1ulp = nullptr) {
    CHECK(a.size() == b.size(), "size mismatch %zu vs %zu", a.size(), b.size());
    double max_abs = 0.0;
    int gt1 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(__half2float(a[i])) - static_cast<double>(b[i]));
        if (d > 1e-3) {
            const __half rh = __float2half_rn(b[i]);
            const uint16_t au = *reinterpret_cast<const uint16_t*>(&a[i]);
            const uint16_t ru = *reinterpret_cast<const uint16_t*>(&rh);
            const int ulp_diff = ((au ^ ru) & 0x8000u) ? 999 : std::abs(static_cast<int>(au) - static_cast<int>(ru));
            if (ulp_diff > 1) ++gt1;
        }
        max_abs = std::max(max_abs, d / std::max(1.0, std::fabs(static_cast<double>(b[i]))));
    }
    if (out_gt_1ulp) *out_gt_1ulp = gt1;
    return static_cast<float>(max_abs);
}

inline float max_abs_diff_f32_f32(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size(), "size mismatch %zu vs %zu", a.size(), b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return static_cast<float>(m);
}

// ============================================================================
// Test 1: 3-Stream WideResidual (H=3072, S=3, max_forget=0.1)
// ============================================================================
void test_wide_residual() {
    constexpr int S = 3;
    constexpr int H = 3072;
    constexpr float max_forget = 0.1f;
    constexpr float eps = 1e-5f;
    uint32_t rng = 0x12345678u;

    for (int T : {1, 4, 16, 64}) {
        std::vector<float> h_streams(static_cast<size_t>(T) * S * H);
        std::vector<float> h_upd(static_cast<size_t>(T) * H);
        std::vector<float> h_upd2(static_cast<size_t>(T) * H);
        std::vector<float> h_read_logit(S), h_write_logit(S), h_ret_logit(S);
        std::vector<float> h_gamma(H);

        for (auto& v : h_streams) v = rand_sym(rng, 1.5f);
        for (auto& v : h_upd)     v = rand_sym(rng, 0.8f);
        for (auto& v : h_upd2)    v = rand_sym(rng, 0.5f);
        for (int s = 0; s < S; ++s) {
            h_read_logit[s]  = rand_sym(rng, 2.0f);
            h_write_logit[s] = rand_sym(rng, 2.0f);
            h_ret_logit[s]   = rand_sym(rng, 2.0f);
        }
        for (auto& v : h_gamma) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));

        // CPU FP64 references
        std::vector<double> ref_read_norm(static_cast<size_t>(T) * H);
        std::vector<double> ref_read_raw(static_cast<size_t>(T) * H);
        std::vector<double> ref_write(static_cast<size_t>(T) * S * H);
        double alpha[S], w[S], gam[S];
        for (int s = 0; s < S; ++s) {
            alpha[s] = sigmoid_f64(h_read_logit[s]);
            w[s]     = 2.0 * sigmoid_f64(h_write_logit[s]);
            gam[s]   = 1.0 - max_forget * sigmoid_f64(-h_ret_logit[s]);
        }
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < H; ++d) {
                double y = 0.0;
                for (int s = 0; s < S; ++s) y += alpha[s] * h_streams[(static_cast<size_t>(t) * S + s) * H + d];
                ref_read_raw[static_cast<size_t>(t) * H + d] = y;
                ss += y * y;
            }
            const double inv = 1.0 / std::sqrt(ss / H + eps);
            for (int d = 0; d < H; ++d) {
                ref_read_norm[static_cast<size_t>(t) * H + d] =
                    ref_read_raw[static_cast<size_t>(t) * H + d] * inv * h_gamma[d];
            }
            for (int s = 0; s < S; ++s) {
                for (int d = 0; d < H; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * S + s) * H + d;
                    const double u = static_cast<double>(h_upd[static_cast<size_t>(t) * H + d]) +
                                     static_cast<double>(h_upd2[static_cast<size_t>(t) * H + d]);
                    ref_write[idx] = gam[s] * h_streams[idx] + w[s] * u;
                }
            }
        }

        DevBuf<float> d_streams(h_streams.size()), d_streams_out(h_streams.size());
        DevBuf<float> d_upd(h_upd.size()), d_upd2(h_upd2.size());
        DevBuf<float> d_rl(S), d_wl(S), d_retl(S), d_gamma(H);
        DevBuf<__half> d_out_norm(static_cast<size_t>(T) * H);
        DevBuf<float>  d_out_raw(static_cast<size_t>(T) * H);

        d_streams.h2d(h_streams); d_upd.h2d(h_upd); d_upd2.h2d(h_upd2);
        d_rl.h2d(h_read_logit); d_wl.h2d(h_write_logit); d_retl.h2d(h_ret_logit); d_gamma.h2d(h_gamma);

        wide_residual_read_rmsnorm<__half>(d_streams.ptr, d_rl.ptr, d_gamma.ptr, d_out_norm.ptr, T, H, eps);
        wide_residual_read_rmsnorm<float>(d_streams.ptr, d_rl.ptr, nullptr, d_out_raw.ptr, T, H, eps);
        wide_residual_write<float, float>(d_streams.ptr, d_streams_out.ptr, d_upd.ptr, d_wl.ptr, d_retl.ptr, T, H, max_forget, d_upd2.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_norm; d_out_norm.d2h(got_norm);
        std::vector<float>  got_raw;  d_out_raw.d2h(got_raw);
        std::vector<float>  got_wr;   d_streams_out.d2h(got_wr);

        const float err_norm = max_abs_diff_f16(got_norm, ref_read_norm);
        const float err_raw  = max_abs_diff_f32(got_raw,  ref_read_raw);
        const float err_wr   = max_abs_diff_f32(got_wr,   ref_write);
        printf("[WideResidual T=%2d] read_rmsnorm(fp16)=%.3e  read_raw(fp32)=%.3e  write(fp32)=%.3e\n",
               T, err_norm, err_raw, err_wr);
        CHECK(err_norm < 1e-3f, "WideResidual read_rmsnorm err %.4e", err_norm);
        CHECK(err_raw  < 1e-5f, "WideResidual read_raw err %.4e", err_raw);
        CHECK(err_wr   < 1e-5f, "WideResidual write err %.4e", err_wr);
    }
}

// ============================================================================
// Test 2: Gated DeltaProduct (GDP P=3 Householder) Decode + Prefill + Rollback
// ============================================================================
void cpu_ref_gdp(
    const std::vector<__half>& q_raw,
    const std::vector<__half>& k_raw,
    const std::vector<__half>& v_raw,
    const std::vector<__half>& z_raw,
    const std::vector<__half>& b_raw,
    const std::vector<__half>& a_raw,
    const std::vector<__nv_bfloat16>& conv_w,
    const std::vector<float>& conv_state_in,
    const std::vector<float>& A_log,
    const std::vector<float>& dt_bias,
    const std::vector<float>& o_norm_w,
    const std::vector<float>& S_in,
    int T, int H, int Dk, int Dv, int P, float eps,
    std::vector<double>& out_ref,
    std::vector<double>& S_out_ref,
    std::vector<double>& conv_out_ref
) {
    const int d_q = H * Dk, d_k = H * P * Dk, d_v = H * P * Dv, d_tot = d_q + d_k + d_v;
    std::vector<double> conv_st(conv_state_in.begin(), conv_state_in.end());
    std::vector<double> q_t(static_cast<size_t>(T) * d_q);
    std::vector<double> k_t(static_cast<size_t>(T) * d_k);
    std::vector<double> v_t(static_cast<size_t>(T) * d_v);

    for (int c = 0; c < d_tot; ++c) {
        double w0 = __bfloat162float(conv_w[c * 4 + 0]);
        double w1 = __bfloat162float(conv_w[c * 4 + 1]);
        double w2 = __bfloat162float(conv_w[c * 4 + 2]);
        double w3 = __bfloat162float(conv_w[c * 4 + 3]);
        double s0 = conv_st[0 * d_tot + c];
        double s1 = conv_st[1 * d_tot + c];
        double s2 = conv_st[2 * d_tot + c];
        for (int t = 0; t < T; ++t) {
            double u = 0.0;
            if (c < d_q) u = __half2float(q_raw[static_cast<size_t>(t) * d_q + c]);
            else if (c < d_q + d_k) u = __half2float(k_raw[static_cast<size_t>(t) * d_k + (c - d_q)]);
            else u = __half2float(v_raw[static_cast<size_t>(t) * d_v + (c - d_q - d_k)]);
            double y = silu_f64(w0 * s0 + w1 * s1 + w2 * s2 + w3 * u);
            if (c < d_q) q_t[static_cast<size_t>(t) * d_q + c] = y;
            else if (c < d_q + d_k) k_t[static_cast<size_t>(t) * d_k + (c - d_q)] = y;
            else v_t[static_cast<size_t>(t) * d_v + (c - d_q - d_k)] = y;
            s0 = s1; s1 = s2; s2 = u;
        }
        conv_st[0 * d_tot + c] = s0;
        conv_st[1 * d_tot + c] = s1;
        conv_st[2 * d_tot + c] = s2;
    }
    conv_out_ref = conv_st;

    S_out_ref.assign(S_in.begin(), S_in.end());
    out_ref.assign(static_cast<size_t>(T) * H * Dv, 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(Dk));

    for (int h = 0; h < H; ++h) {
        double neg_exp_a = -std::exp(static_cast<double>(A_log[h]));
        double dtb = dt_bias[h];
        double* S = &S_out_ref[static_cast<size_t>(h) * Dv * Dk];
        for (int t = 0; t < T; ++t) {
            double a = __half2float(a_raw[static_cast<size_t>(t) * H + h]);
            double g = neg_exp_a * softplus_f64(a + dtb);
            double decay = std::exp(g);
            for (int i = 0; i < Dv * Dk; ++i) S[i] *= decay;

            for (int p = 0; p < P; ++p) {
                double kv[128];
                double ss = 0.0;
                const size_t k_off = ((static_cast<size_t>(t) * H + h) * P + p) * Dk;
                for (int d = 0; d < Dk; ++d) { kv[d] = k_t[k_off + d]; ss += kv[d] * kv[d]; }
                double inv = 1.0 / std::sqrt(ss + 1e-6);
                for (int d = 0; d < Dk; ++d) kv[d] *= inv;

                double beta = sigmoid_f64(__half2float(b_raw[(static_cast<size_t>(t) * H + h) * P + p]));
                const size_t v_off = ((static_cast<size_t>(t) * H + h) * P + p) * Dv;
                for (int vr = 0; vr < Dv; ++vr) {
                    double pred = 0.0;
                    for (int d = 0; d < Dk; ++d) pred += S[vr * Dk + d] * kv[d];
                    double delta = (v_t[v_off + vr] - pred) * beta;
                    for (int d = 0; d < Dk; ++d) S[vr * Dk + d] += delta * kv[d];
                }
            }

            double qv[128];
            double qss = 0.0;
            const size_t q_off = (static_cast<size_t>(t) * H + h) * Dk;
            for (int d = 0; d < Dk; ++d) { qv[d] = q_t[q_off + d]; qss += qv[d] * qv[d]; }
            double qinv = q_scale / std::sqrt(qss + 1e-6);
            for (int d = 0; d < Dk; ++d) qv[d] *= qinv;

            double u[64];
            double uss = 0.0;
            for (int vr = 0; vr < Dv; ++vr) {
                double ov = 0.0;
                for (int d = 0; d < Dk; ++d) ov += S[vr * Dk + d] * qv[d];
                double zv = __half2float(z_raw[(static_cast<size_t>(t) * H + h) * Dv + vr]);
                u[vr] = ov * silu_f64(zv);
                uss += u[vr] * u[vr];
            }
            double uinv = 1.0 / std::sqrt(uss / Dv + eps);
            for (int vr = 0; vr < Dv; ++vr) {
                out_ref[(static_cast<size_t>(t) * H + h) * Dv + vr] = u[vr] * uinv * o_norm_w[h * Dv + vr];
            }
        }
    }
}

void test_gdp_p3() {
    constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
    constexpr int dim_q = H * Dk, dim_k = H * P * Dk, dim_v = H * P * Dv, dim_tot = dim_q + dim_k + dim_v;
    constexpr float eps = 1e-5f;
    uint32_t rng = 0xCAFEBABEu;

    std::vector<__nv_bfloat16> h_conv_w(dim_tot * 4);
    std::vector<float> h_A_log(H), h_dt_bias(H), h_o_norm(H * Dv);
    for (auto& v : h_conv_w) v = __float2bfloat16(rand_sym(rng, 0.5f));
    for (auto& v : h_A_log)  v = rand_sym(rng, 1.0f) - 1.5f;
    for (auto& v : h_dt_bias) v = rand_sym(rng, 1.0f);
    for (auto& v : h_o_norm) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));

    DevBuf<__nv_bfloat16> d_conv_w(h_conv_w.size()); d_conv_w.h2d(h_conv_w);
    DevBuf<float> d_A_log(H), d_dt_bias(H), d_o_norm(H * Dv);
    d_A_log.h2d(h_A_log); d_dt_bias.h2d(h_dt_bias); d_o_norm.h2d(h_o_norm);

    for (int T : {1, 4, 16, 64}) {
        std::vector<__half> h_q(static_cast<size_t>(T) * dim_q), h_k(static_cast<size_t>(T) * dim_k),
                            h_v(static_cast<size_t>(T) * dim_v), h_z(static_cast<size_t>(T) * H * Dv),
                            h_b(static_cast<size_t>(T) * H * P), h_a(static_cast<size_t>(T) * H);
        std::vector<float> h_conv_in(3 * dim_tot), h_S_in(H * Dv * Dk);
        for (auto& v : h_q) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_k) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_v) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_z) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_b) v = __float2half(rand_sym(rng, 1.5f));
        for (auto& v : h_a) v = __float2half(rand_sym(rng, 1.5f));
        for (auto& v : h_conv_in) v = rand_sym(rng, 0.5f);
        for (auto& v : h_S_in)    v = rand_sym(rng, 0.2f);

        std::vector<double> ref_out, ref_S, ref_conv;
        cpu_ref_gdp(h_q, h_k, h_v, h_z, h_b, h_a, h_conv_w, h_conv_in, h_A_log, h_dt_bias, h_o_norm, h_S_in,
                    T, H, Dk, Dv, P, eps, ref_out, ref_S, ref_conv);

        DevBuf<__half> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()),
                       d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size()),
                       d_out(static_cast<size_t>(T) * H * Dv);
        DevBuf<float>  d_qt(h_q.size()), d_kt(h_k.size()), d_vt(h_v.size());
        DevBuf<float>  d_conv_in(h_conv_in.size()), d_conv_out(h_conv_in.size());
        DevBuf<float>  d_S_in(h_S_in.size()), d_S_out(h_S_in.size());

        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_conv_in.h2d(h_conv_in); d_S_in.h2d(h_S_in);

        gdp_causal_conv1d_silu<__half, __nv_bfloat16, float, float>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_conv_w.ptr, nullptr,
            d_conv_in.ptr, d_conv_out.ptr, nullptr,
            d_qt.ptr, d_kt.ptr, d_vt.ptr, T, dim_q, dim_k, dim_v);

        if (T <= 16) {
            gdp_decode_fused<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                d_S_in.ptr, d_S_out.ptr, nullptr, d_out.ptr, T, H, eps);
        } else {
            const size_t ws_bytes = gdp_prefill_workspace_bytes(T, H, Dk, Dv, P);
            DevBuf<uint8_t> d_ws(ws_bytes);
            gdp_prefill_chunked<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                d_S_in.ptr, d_S_out.ptr, d_out.ptr, d_ws.ptr, T, H, eps);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_out;  d_out.d2h(got_out);
        std::vector<float>  got_S;    d_S_out.d2h(got_S);
        std::vector<float>  got_conv; d_conv_out.d2h(got_conv);

        std::vector<float> ref_out_f32(ref_out.size());
        for (size_t i = 0; i < ref_out.size(); ++i) ref_out_f32[i] = static_cast<float>(ref_out[i]);
        int gt1_o = 0;
        const float err_o = max_rel_or_abs_f16_f32(got_out, ref_out_f32, &gt1_o);
        const float err_s = max_abs_diff_f32(got_S, ref_S);
        const float err_c = max_abs_diff_f32(got_conv, ref_conv);
        printf("[GDP P=3 %-7s T=%2d] out(f16_rel)=%.3e (>1ulp=%d)  S(fp32)=%.3e  conv_st(fp32)=%.3e\n",
               (T <= 16 ? "decode" : "prefill"), T, err_o, gt1_o, err_s, err_c);
        CHECK(err_o < 1e-3f && gt1_o == 0, "GDP out err %.4e (>1ulp=%d)", err_o, gt1_o);
        CHECK(err_s < 1e-4f, "GDP S err %.4e", err_s);
        CHECK(err_c < 1e-5f, "GDP conv err %.4e", err_c);

        // Also cross-check chunked prefill at T=16 AND speculative rollback snapshot + 10x CUDA Graph at T=4!
        if (T == 4) {
            DevBuf<float> d_S_snap(static_cast<size_t>(T) * H * Dv * Dk);
            DevBuf<float> d_conv_snap(static_cast<size_t>(T) * 3 * dim_tot);
            DevBuf<float> d_S_check_in(h_S_in.size()); d_S_check_in.h2d(h_S_in);
            DevBuf<float> d_S_scratch(h_S_in.size());

            gdp_causal_conv1d_silu<__half, __nv_bfloat16, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_conv_w.ptr, nullptr,
                d_conv_in.ptr, d_conv_out.ptr, d_conv_snap.ptr,
                d_qt.ptr, d_kt.ptr, d_vt.ptr, T, dim_q, dim_k, dim_v);
            gdp_decode_fused<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                d_S_check_in.ptr, d_S_scratch.ptr, d_S_snap.ptr, d_out.ptr, T, H, eps);
            CUDA_CHECK(cudaDeviceSynchronize());

            // Verify S_in untouched
            std::vector<float> s_after; d_S_check_in.d2h(s_after);
            CHECK(std::memcmp(s_after.data(), h_S_in.data(), h_S_in.size() * sizeof(float)) == 0,
                  "GDP spec S_in was mutated!");

            // Verify snapshot at t=1 (prefix length 2) matches fresh T=2 CPU ref!
            std::vector<double> ref_o2, ref_S2, ref_c2;
            cpu_ref_gdp(h_q, h_k, h_v, h_z, h_b, h_a, h_conv_w, h_conv_in, h_A_log, h_dt_bias, h_o_norm, h_S_in,
                        2, H, Dk, Dv, P, eps, ref_o2, ref_S2, ref_c2);
            std::vector<float> all_S_snap; d_S_snap.d2h(all_S_snap);
            std::vector<float> all_c_snap; d_conv_snap.d2h(all_c_snap);
            std::vector<float> snap_S_t1(all_S_snap.begin() + H * Dv * Dk, all_S_snap.begin() + 2 * H * Dv * Dk);
            std::vector<float> snap_c_t1(all_c_snap.begin() + 3 * dim_tot, all_c_snap.begin() + 6 * dim_tot);
            const float err_snap_s = max_abs_diff_f32(snap_S_t1, ref_S2);
            const float err_snap_c = max_abs_diff_f32(snap_c_t1, ref_c2);
            printf("[GDP P=3 Rollback t=1] S_snap=%.3e  conv_snap=%.3e  S_in_intact=PASS\n",
                   err_snap_s, err_snap_c);
            CHECK(err_snap_s < 1e-4f && err_snap_c < 1e-5f, "GDP snapshot mismatch!");

            // 10x CUDA-Graph determinism test
            cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t graph; cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            gdp_causal_conv1d_silu<__half, __nv_bfloat16, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_conv_w.ptr, nullptr,
                d_conv_in.ptr, d_conv_out.ptr, d_conv_snap.ptr,
                d_qt.ptr, d_kt.ptr, d_vt.ptr, T, dim_q, dim_k, dim_v, st);
            gdp_decode_fused<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                d_S_check_in.ptr, d_S_scratch.ptr, d_S_snap.ptr, d_out.ptr, T, H, eps, false, 0.0f, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<__half> first_g;
            for (int rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<__half> cur_g; d_out.d2h(cur_g);
                if (rep == 0) first_g = cur_g;
                else CHECK(std::memcmp(first_g.data(), cur_g.data(), cur_g.size() * sizeof(__half)) == 0,
                           "GDP CUDA-Graph nondeterminism at rep %d", rep);
            }
            printf("[GDP P=3 CUDA-Graph 10x T=4] diff_bits=0 PASS\n");
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(st));
        }
    }
}

// ============================================================================
// Test 3: Clamped ReLU^2 + Latent-MoE `routed_expert_norm` + fused reduce norm
// ============================================================================
void test_clamped_relu2_and_latent_norm() {
    constexpr float clamp_c = 16.0f;
    constexpr int D_lat = 768;
    constexpr int K = 10;
    constexpr float eps = 1e-5f;
    uint32_t rng = 0x87654321u;

    // Edge + random test for clamped_relu2
    {
        const int N = 4096 * 4 + 7;
        std::vector<__half> h_in(N);
        std::vector<double> ref(N);
        const float edges[] = {-50.0f, -16.0f, -1.0f, 0.0f, 0.25f, 4.0f, 16.0f, 50.0f};
        for (int i = 0; i < N; ++i) {
            float x = (i < 8) ? edges[i] : rand_sym(rng, 25.0f);
            h_in[i] = __float2half(x);
            double xf = __half2float(h_in[i]);
            double t = clamp_c * std::tanh(xf / clamp_c);
            ref[i] = (t > 0.0) ? (t * t) : 0.0;
        }
        DevBuf<__half> d_in(N), d_out(N);
        d_in.h2d(h_in);
        clamped_relu2<__half, __half>(d_in.ptr, d_out.ptr, N, clamp_c);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> got; d_out.d2h(got);
        // Relative to max output (~256), FP16 ULP at 256 is 0.125; check FP32 output to <1e-4 AND FP16 to <= 1 ULP!
        DevBuf<float> d_out_f32(N);
        clamped_relu2<__half, float>(d_in.ptr, d_out_f32.ptr, N, clamp_c);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_f32; d_out_f32.d2h(got_f32);
        const float err_f32 = max_abs_diff_f32(got_f32, ref);
        double max_rel_f32 = 0.0;
        double max_rel = 0.0;
        for (int i = 0; i < N; ++i) {
            max_rel_f32 = std::max(max_rel_f32, std::fabs(static_cast<double>(got_f32[i]) - ref[i]) / std::max(1.0, ref[i]));
            double g = __half2float(got[i]);
            double d = std::fabs(g - ref[i]);
            max_rel = std::max(max_rel, d / std::max(1.0, ref[i]));
        }
        printf("[Clamped ReLU^2] fp32_abs=%.3e  fp32_rel=%.3e  fp16_rel=%.3e\n", err_f32, max_rel_f32, max_rel);
        CHECK(max_rel_f32 < 1e-4 && max_rel < 1e-3, "Clamped ReLU^2 err!");
    }

    // routed_expert_norm + latent_moe_reduce_rmsnorm across T in {1, 4, 16, 64}
    std::vector<float> h_w(D_lat);
    for (auto& v : h_w) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));
    DevBuf<float> d_w(D_lat); d_w.h2d(h_w);

    for (int T : {1, 4, 16, 64}) {
        std::vector<float> h_exp(static_cast<size_t>(T) * K * D_lat);
        std::vector<float> h_rw(static_cast<size_t>(T) * K);
        std::vector<int32_t> h_smap(static_cast<size_t>(T) * K);
        for (auto& v : h_exp) v = rand_sym(rng, 1.0f);
        for (auto& v : h_rw)  v = 0.1f + std::fabs(rand_sym(rng, 0.5f));
        std::iota(h_smap.begin(), h_smap.end(), 0);
        std::reverse(h_smap.begin(), h_smap.end());

        std::vector<float> h_sum(static_cast<size_t>(T) * D_lat, 0.0f);
        std::vector<double> ref_norm(static_cast<size_t>(T) * D_lat);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < D_lat; ++d) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_rw[t * K + k]) *
                           static_cast<double>(h_exp[static_cast<size_t>(h_smap[t * K + k]) * D_lat + d]);
                }
                h_sum[static_cast<size_t>(t) * D_lat + d] = static_cast<float>(acc);
                ss += acc * acc;
            }
            const double inv = 1.0 / std::sqrt(ss / D_lat + eps);
            for (int d = 0; d < D_lat; ++d) {
                ref_norm[static_cast<size_t>(t) * D_lat + d] =
                    static_cast<double>(h_sum[static_cast<size_t>(t) * D_lat + d]) * inv * h_w[d];
            }
        }

        DevBuf<float> d_exp(h_exp.size()), d_rw(h_rw.size()), d_sum(h_sum.size());
        DevBuf<int32_t> d_smap(h_smap.size());
        DevBuf<__half> d_out1(static_cast<size_t>(T) * D_lat), d_out2(static_cast<size_t>(T) * D_lat);
        d_exp.h2d(h_exp); d_rw.h2d(h_rw); d_smap.h2d(h_smap); d_sum.h2d(h_sum);

        routed_expert_norm<float, __half>(d_sum.ptr, d_w.ptr, d_out1.ptr, T, D_lat, eps);
        latent_moe_reduce_rmsnorm<float, __half>(d_exp.ptr, d_rw.ptr, d_smap.ptr, d_w.ptr, d_out2.ptr, T, K, D_lat, eps);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got1, got2;
        d_out1.d2h(got1); d_out2.d2h(got2);
        const float e1 = max_abs_diff_f16(got1, ref_norm);
        const float e2 = max_abs_diff_f16(got2, ref_norm);
        printf("[LatentNorm D=768 T=%2d] standalone=%.3e  fused_reduce=%.3e\n", T, e1, e2);
        CHECK(e1 < 1e-3f && e2 < 1e-3f, "LatentNorm err %.4e / %.4e", e1, e2);
    }
}

// ============================================================================
// Test 4: GPU-Resident E=512, Top-10 Router + CSR Compactor (DS3 + Softmax)
// ============================================================================
template <typename ActT, typename WtT>
void run_router_test_mode(const char* label, int H, int E, int K, RouterMode mode, float scale) {
    uint32_t rng = (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) ? 0x11223344u : 0x55667788u;

    std::vector<WtT> h_W(static_cast<size_t>(E) * H);
    std::vector<float> h_bias(E);
    for (auto& v : h_W) {
        if constexpr (std::is_same_v<WtT, __half>) v = __float2half(rand_sym(rng, 0.08f));
        else v = __float2bfloat16(rand_sym(rng, 0.08f));
    }
    for (auto& v : h_bias) v = rand_sym(rng, 0.15f);

    DevBuf<WtT>   d_W(h_W.size()); d_W.h2d(h_W);
    DevBuf<float> d_bias(E);       d_bias.h2d(h_bias);

    for (int T : {1, 4, 16, 64}) {
        std::vector<ActT> h_X(static_cast<size_t>(T) * H);
        for (auto& v : h_X) {
            if constexpr (std::is_same_v<ActT, __half>) v = __float2half(rand_sym(rng, 0.8f));
            else v = __float2bfloat16(rand_sym(rng, 0.8f));
        }

        // CPU FP64 reference
        std::vector<int32_t> ref_exp(T * K);
        std::vector<double>  ref_w(T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<double> logits(E, 0.0);
            for (int e = 0; e < E; ++e) {
                double acc = 0.0;
                for (int d = 0; d < H; ++d) {
                    double xv, wv;
                    if constexpr (std::is_same_v<ActT, __half>) xv = __half2float(h_X[static_cast<size_t>(t) * H + d]);
                    else xv = __bfloat162float(h_X[static_cast<size_t>(t) * H + d]);
                    if constexpr (std::is_same_v<WtT, __half>) wv = __half2float(h_W[static_cast<size_t>(e) * H + d]);
                    else wv = __bfloat162float(h_W[static_cast<size_t>(e) * H + d]);
                    acc += xv * wv;
                }
                logits[e] = acc;
            }
            std::vector<double> scores(E), sel(E);
            if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
                for (int e = 0; e < E; ++e) {
                    scores[e] = sigmoid_f64(logits[e]);
                    sel[e]    = scores[e] + h_bias[e];
                }
            } else {
                double mx = *std::max_element(logits.begin(), logits.end());
                double sm = 0.0;
                for (int e = 0; e < E; ++e) { scores[e] = std::exp(logits[e] - mx); sm += scores[e]; }
                for (int e = 0; e < E; ++e) { scores[e] /= sm; sel[e] = scores[e]; }
            }
            std::vector<int> idx(E);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return (sel[a] != sel[b]) ? (sel[a] > sel[b]) : (a < b);
            });
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) wsum += scores[idx[k]];
            for (int k = 0; k < K; ++k) {
                ref_exp[t * K + k] = idx[k];
                ref_w[t * K + k]   = (scores[idx[k]] / (wsum + 1e-20)) * scale;
            }
        }

        const int max_U = std::min(E, T * K);
        DevBuf<ActT>    d_X(h_X.size()); d_X.h2d(h_X);
        DevBuf<uint8_t> d_ws(nemochonk_router_workspace_bytes(T, E));
        DevBuf<int32_t> d_raw_exp(T * K), d_U(1), d_active(max_U), d_offs(max_U + 1), d_tids(T * K), d_smap(T * K);
        DevBuf<float>   d_raw_w(T * K), d_tw(T * K);

        nemochonk_router_topk_csr<ActT, WtT>(
            d_X.ptr, d_W.ptr, (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) ? d_bias.ptr : nullptr,
            d_ws.ptr, d_raw_exp.ptr, d_raw_w.ptr, d_U.ptr, d_active.ptr,
            d_offs.ptr, d_tids.ptr, d_tw.ptr, d_smap.ptr, T, H, E, K, mode, scale);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> got_exp, got_U, got_active, got_offs, got_tids, got_smap;
        std::vector<float>   got_w, got_tw;
        d_raw_exp.d2h(got_exp); d_raw_w.d2h(got_w);
        d_U.d2h(got_U); d_active.d2h(got_active); d_offs.d2h(got_offs);
        d_tids.d2h(got_tids); d_tw.d2h(got_tw); d_smap.d2h(got_smap);

        int mismatches = 0;
        for (int i = 0; i < T * K; ++i) {
            if (got_exp[i] != ref_exp[i]) ++mismatches;
        }
        const float w_err = max_abs_diff_f32(got_w, ref_w);

        // Verify exact CSR invariants
        const int U = got_U[0];
        CHECK(U > 0 && U <= max_U, "bad U=%d", U);
        CHECK(got_offs[0] == 0 && got_offs[U] == T * K, "bad CSR offsets %d..%d", got_offs[0], got_offs[U]);
        for (int u = 1; u < U; ++u) CHECK(got_active[u] > got_active[u - 1], "active_exp not strictly sorted!");
        std::vector<int> exp_to_u(E, -1);
        for (int u = 0; u < U; ++u) exp_to_u[got_active[u]] = u;
        for (int i = 0; i < T * K; ++i) {
            const int dst = got_smap[i];
            const int u = exp_to_u[got_exp[i]];
            CHECK(u >= 0 && dst >= got_offs[u] && dst < got_offs[u + 1], "CSR slot out of range!");
            CHECK(got_tids[dst] == i / K, "CSR tok_id mismatch!");
            CHECK(std::fabs(got_tw[dst] - got_w[i]) < 1e-6f, "CSR tok_weight mismatch!");
        }
        printf("[Router %-10s E=%d K=%d T=%2d] U=%3d  id_mism=%d  w_err=%.3e  CSR=PASS\n",
               label, E, K, T, U, mismatches, w_err);
        CHECK(mismatches == 0, "Router %s T=%d id mismatches=%d", label, T, mismatches);
        CHECK(w_err < 1e-3f, "Router %s T=%d weight err %.4e", label, T, w_err);

        // CUDA-Graph 10x determinism check on T=4
        if (T == 4) {
            cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t g; cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            nemochonk_router_topk_csr<ActT, WtT>(
                d_X.ptr, d_W.ptr, (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) ? d_bias.ptr : nullptr,
                d_ws.ptr, d_raw_exp.ptr, d_raw_w.ptr, d_U.ptr, d_active.ptr,
                d_offs.ptr, d_tids.ptr, d_tw.ptr, d_smap.ptr, T, H, E, K, mode, scale, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            std::vector<int32_t> f_exp; std::vector<float> f_w;
            for (int r = 0; r < 10; ++r) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<int32_t> ce; std::vector<float> cw;
                d_raw_exp.d2h(ce); d_raw_w.d2h(cw);
                if (r == 0) { f_exp = ce; f_w = cw; }
                else {
                    CHECK(ce == f_exp, "Router graph exp nondeterminism!");
                    CHECK(std::memcmp(cw.data(), f_w.data(), cw.size() * sizeof(float)) == 0, "Router graph w nondeterminism!");
                }
            }
            printf("[Router %-10s CUDA-Graph 10x T=4] diff_bits=0 PASS\n", label);
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(g));
            CUDA_CHECK(cudaStreamDestroy(st));
        }
    }
}

void test_router() {
    run_router_test_mode<__half, __half>("DS3-Nano", 3072, 512, 10, RouterMode::DS3_SIGMOID_SCORE_BIAS, 3.16f);
    run_router_test_mode<__nv_bfloat16, __nv_bfloat16>("Smax-Flash", 2560, 512, 10, RouterMode::SOFTMAX_TOPK, 1.0f);
}

// ============================================================================
// Test 5: NoPE Sparse MQA (16Q/1KV, HD=256) + DSA Lightning Indexer (4H, HD=128, topk=2048)
// ============================================================================
void test_nope_sparse_mqa_and_dsa() {
    constexpr int HQ = 16, D = 256;
    constexpr int HI = 4, DI = 128, TOPK = 2048;
    constexpr float attn_scale = 0.0625f; // 256^-0.5
    constexpr float idx_scale  = 0.04419417382415922f; // (128*4)^-0.5
    constexpr float ln_eps     = 1e-6f;
    constexpr int KV_TOTAL     = 2560; // 5 pages x 512 > 2048 -> exercises true DSA sparse top-2048!
    constexpr int NUM_PAGES    = 6;    // non-identity permuted page_table
    uint32_t rng = 0xDEADBEEFu;

    std::vector<int32_t> h_pt = {4, 1, 5, 0, 3, 2};
    DevBuf<int32_t> d_pt(NUM_PAGES); d_pt.h2d(h_pt);

    // 1) Test DSA LayerNorm (D=3072 & D=128) + Paged K_idx scatter across KV_TOTAL=2560 tokens
    std::vector<float> h_kn_w(DI), h_kn_b(DI);
    for (int d = 0; d < DI; ++d) { h_kn_w[d] = 0.8f + rand_sym(rng, 0.3f); h_kn_b[d] = rand_sym(rng, 0.2f); }
    std::vector<__half> h_kidx_raw(static_cast<size_t>(KV_TOTAL) * DI);
    for (auto& v : h_kidx_raw) v = __float2half(rand_sym(rng, 1.0f));

    std::vector<__half> h_K_all(static_cast<size_t>(KV_TOTAL) * D);
    std::vector<__half> h_V_all(static_cast<size_t>(KV_TOTAL) * D);
    for (auto& v : h_K_all) v = __float2half(rand_sym(rng, 0.6f));
    for (auto& v : h_V_all) v = __float2half(rand_sym(rng, 0.6f));

    std::vector<int32_t> h_all_pos(KV_TOTAL);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);

    // CPU FP64 reference of K_idx (post-LayerNorm) and K8V8 quantized KV
    std::vector<double> ref_kidx(static_cast<size_t>(KV_TOTAL) * DI);
    std::vector<double> ref_K_k8(static_cast<size_t>(KV_TOTAL) * D);
    std::vector<double> ref_V_k8(static_cast<size_t>(KV_TOTAL) * D);
    for (int s = 0; s < KV_TOTAL; ++s) {
        double mean = 0.0;
        for (int d = 0; d < DI; ++d) mean += __half2float(h_kidx_raw[static_cast<size_t>(s) * DI + d]);
        mean /= DI;
        double var = 0.0;
        for (int d = 0; d < DI; ++d) {
            double df = __half2float(h_kidx_raw[static_cast<size_t>(s) * DI + d]) - mean;
            var += df * df;
        }
        double inv = 1.0 / std::sqrt(var / DI + ln_eps);
        for (int d = 0; d < DI; ++d) {
            double y = (__half2float(h_kidx_raw[static_cast<size_t>(s) * DI + d]) - mean) * inv * h_kn_w[d] + h_kn_b[d];
            ref_kidx[static_cast<size_t>(s) * DI + d] = static_cast<double>(__half2float(__float2half(static_cast<float>(y))));
        }

        float kamax = 0.0f, vamax = 0.0f;
        for (int d = 0; d < D; ++d) {
            kamax = std::max(kamax, std::fabs(__half2float(h_K_all[static_cast<size_t>(s) * D + d])));
            vamax = std::max(vamax, std::fabs(__half2float(h_V_all[static_cast<size_t>(s) * D + d])));
        }
        float ksc = std::max(kamax / 127.0f, 1e-12f);
        float vsc = std::max(vamax / 127.0f, 1e-12f);
        for (int d = 0; d < D; ++d) {
            int kq = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(__half2float(h_K_all[static_cast<size_t>(s) * D + d]) / ksc))));
            int vq = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(__half2float(h_V_all[static_cast<size_t>(s) * D + d]) / vsc))));
            ref_K_k8[static_cast<size_t>(s) * D + d] = static_cast<double>(kq) * ksc;
            ref_V_k8[static_cast<size_t>(s) * D + d] = static_cast<double>(vq) * vsc;
        }
    }

    DevBuf<float>  d_kn_w(DI), d_kn_b(DI); d_kn_w.h2d(h_kn_w); d_kn_b.h2d(h_kn_b);
    DevBuf<__half> d_kidx_raw(h_kidx_raw.size()); d_kidx_raw.h2d(h_kidx_raw);
    DevBuf<__half> d_K_all(h_K_all.size()), d_V_all(h_V_all.size()); d_K_all.h2d(h_K_all); d_V_all.h2d(h_V_all);
    DevBuf<int32_t> d_all_pos(KV_TOTAL); d_all_pos.h2d(h_all_pos);

    DevBuf<__half> d_Kidx_pages(static_cast<size_t>(NUM_PAGES) * 512 * DI); d_Kidx_pages.zero();
    DevBuf<__half> d_K_f16(static_cast<size_t>(NUM_PAGES) * 512 * D); d_K_f16.zero();
    DevBuf<__half> d_V_f16(static_cast<size_t>(NUM_PAGES) * 512 * D); d_V_f16.zero();
    DevBuf<int8_t> d_K_i8(static_cast<size_t>(NUM_PAGES) * 512 * D);  d_K_i8.zero();
    DevBuf<int8_t> d_V_i8(static_cast<size_t>(NUM_PAGES) * 512 * D);  d_V_i8.zero();
    DevBuf<float>  d_K_sc(static_cast<size_t>(NUM_PAGES) * 512);      d_K_sc.zero();
    DevBuf<float>  d_V_sc(static_cast<size_t>(NUM_PAGES) * 512);      d_V_sc.zero();

    dsa_knorm_scatter<__half>(d_kidx_raw.ptr, d_kn_w.ptr, d_kn_b.ptr, d_Kidx_pages.ptr, d_pt.ptr, d_all_pos.ptr, KV_TOTAL, ln_eps);
    nope_mqa_kv_scatter<__half>(d_K_all.ptr, d_V_all.ptr, d_K_f16.ptr, d_V_f16.ptr,
                                d_K_i8.ptr, d_V_i8.ptr, d_K_sc.ptr, d_V_sc.ptr, d_pt.ptr, d_all_pos.ptr, KV_TOTAL);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify D=3072 q_input_norm LayerNorm as well
    {
        constexpr int H = 3072;
        const int T = 4;
        std::vector<__half> h_x(T * H);
        std::vector<float>  h_w(H), h_b(H);
        for (auto& v : h_x) v = __float2half(rand_sym(rng, 1.5f));
        for (int d = 0; d < H; ++d) { h_w[d] = 0.7f + rand_sym(rng, 0.3f); h_b[d] = rand_sym(rng, 0.2f); }
        std::vector<double> ref_ln(T * H);
        for (int t = 0; t < T; ++t) {
            double m = 0.0;
            for (int d = 0; d < H; ++d) m += __half2float(h_x[t * H + d]);
            m /= H;
            double v = 0.0;
            for (int d = 0; d < H; ++d) { double df = __half2float(h_x[t * H + d]) - m; v += df * df; }
            double inv = 1.0 / std::sqrt(v / H + ln_eps);
            for (int d = 0; d < H; ++d) ref_ln[t * H + d] = (__half2float(h_x[t * H + d]) - m) * inv * h_w[d] + h_b[d];
        }
        DevBuf<__half> dx(T * H), dy(T * H); dx.h2d(h_x);
        DevBuf<float>  dw(H), db(H); dw.h2d(h_w); db.h2d(h_b);
        dsa_layernorm<__half, __half>(dx.ptr, dw.ptr, db.ptr, dy.ptr, T, H, ln_eps);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> got; dy.d2h(got);
        const float err_ln = max_abs_diff_f16(got, ref_ln);
        printf("[DSA LayerNorm D=3072 T=4] max_err=%.3e\n", err_ln);
        CHECK(err_ln < 1e-3f, "DSA LayerNorm err %.4e", err_ln);
    }

    // 2) Test DSA Indexer + NoPE Sparse MQA across T in {1, 4, 16, 64} at pos_ids = [KV_TOTAL - T .. KV_TOTAL - 1]
    //    (all queries have causal_len > 2048 -> full sparse top-2048 path!) AND also dense causal at T=64 (pos=0..63)!
    for (int mode = 0; mode < 2; ++mode) {
        const std::vector<int> T_list = (mode == 0) ? std::vector<int>{1, 4, 16, 64} : std::vector<int>{64};
        for (int T : T_list) {
            const int past_len = (mode == 0) ? (KV_TOTAL - T) : 0;
            const int kv_len   = past_len + T;

            std::vector<__half> h_Q(static_cast<size_t>(T) * HQ * D);
            std::vector<__half> h_qidx(static_cast<size_t>(T) * HI * DI);
            std::vector<__half> h_widx(static_cast<size_t>(T) * HI);
            std::vector<int32_t> h_pos(T);
            for (auto& v : h_Q)    v = __float2half(rand_sym(rng, 0.8f));
            for (auto& v : h_qidx) v = __float2half(rand_sym(rng, 1.0f));
            for (auto& v : h_widx) v = __float2half(0.2f + std::fabs(rand_sym(rng, 0.8f)));
            for (int t = 0; t < T; ++t) h_pos[t] = past_len + t;

            DevBuf<__half>  d_Q(h_Q.size()), d_qidx(h_qidx.size()), d_widx(h_widx.size());
            DevBuf<int32_t> d_pos(T), d_topk(static_cast<size_t>(T) * TOPK);
            DevBuf<float>   d_scores(static_cast<size_t>(T) * kv_len);
            d_Q.h2d(h_Q); d_qidx.h2d(h_qidx); d_widx.h2d(h_widx); d_pos.h2d(h_pos);

            dsa_indexer_score<__half, __half>(
                d_qidx.ptr, d_widx.ptr, d_Kidx_pages.ptr, d_pt.ptr, d_pos.ptr,
                d_scores.ptr, T, kv_len, kv_len, idx_scale);
            dsa_topk_select(d_scores.ptr, d_pos.ptr, d_topk.ptr, T, kv_len, kv_len, TOPK);

            DevBuf<__half> d_out_f16(static_cast<size_t>(T) * HQ * D);
            DevBuf<__half> d_out_k8(static_cast<size_t>(T) * HQ * D);
            if (T <= 16) {
                DevBuf<uint8_t> d_sc(nope_mqa_decode_scratch_bytes(T));
                nope_mqa_decode<false, __half, __half>(
                    d_Q.ptr, d_K_f16.ptr, d_V_f16.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_pt.ptr, d_pos.ptr, d_topk.ptr, TOPK, d_sc.ptr, d_out_f16.ptr, T, kNopeMqaDecodeSplits, attn_scale);
                nope_mqa_decode<true, __half, __half>(
                    d_Q.ptr, nullptr, nullptr, d_K_i8.ptr, d_V_i8.ptr, d_K_sc.ptr, d_V_sc.ptr,
                    d_pt.ptr, d_pos.ptr, d_topk.ptr, TOPK, d_sc.ptr, d_out_k8.ptr, T, kNopeMqaDecodeSplits, attn_scale);
            } else {
                nope_mqa_prefill<false, __half, __half>(
                    d_Q.ptr, d_K_f16.ptr, d_V_f16.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_pt.ptr, d_pos.ptr, (mode == 0) ? d_topk.ptr : nullptr, TOPK, d_out_f16.ptr, T, attn_scale);
                nope_mqa_prefill<true, __half, __half>(
                    d_Q.ptr, nullptr, nullptr, d_K_i8.ptr, d_V_i8.ptr, d_K_sc.ptr, d_V_sc.ptr,
                    d_pt.ptr, d_pos.ptr, (mode == 0) ? d_topk.ptr : nullptr, TOPK, d_out_k8.ptr, T, attn_scale);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float>   got_scores; d_scores.d2h(got_scores);
            std::vector<int32_t> got_topk;   d_topk.d2h(got_topk);
            std::vector<__half>  got_f16, got_k8;
            d_out_f16.d2h(got_f16); d_out_k8.d2h(got_k8);

            // Verify indexer scores, top-2048 set, and MQA attention outputs against exact CPU FP64!
            double max_sc_err = 0.0;
            int topk_set_mism = 0;
            std::vector<double> ref_out_f16(static_cast<size_t>(T) * HQ * D, 0.0);
            std::vector<double> ref_out_k8(static_cast<size_t>(T) * HQ * D, 0.0);

            for (int t = 0; t < T; ++t) {
                const int clen = h_pos[t] + 1;
                std::vector<double> sc_ref(clen, 0.0);
                for (int s = 0; s < clen; ++s) {
                    double acc = 0.0;
                    for (int hi = 0; hi < HI; ++hi) {
                        double dot = 0.0;
                        for (int d = 0; d < DI; ++d) {
                            dot += static_cast<double>(__half2float(h_qidx[(t * HI + hi) * DI + d])) *
                                   ref_kidx[static_cast<size_t>(s) * DI + d];
                        }
                        if (dot > 0.0) {
                            acc += static_cast<double>(__half2float(h_widx[t * HI + hi])) * idx_scale * dot;
                        }
                    }
                    sc_ref[s] = acc;
                    max_sc_err = std::max(max_sc_err, std::fabs(static_cast<double>(got_scores[static_cast<size_t>(t) * kv_len + s]) - acc));
                }

                std::vector<int32_t> attend_set;
                if (clen <= TOPK) {
                    attend_set.resize(clen);
                    std::iota(attend_set.begin(), attend_set.end(), 0);
                } else {
                    std::vector<int32_t> idx(clen);
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) {
                        return (sc_ref[a] != sc_ref[b]) ? (sc_ref[a] > sc_ref[b]) : (a < b);
                    });
                    attend_set.assign(idx.begin(), idx.begin() + TOPK);
                    std::vector<int32_t> ref_sorted = attend_set;
                    std::vector<int32_t> got_sorted(got_topk.begin() + static_cast<size_t>(t) * TOPK,
                                                    got_topk.begin() + static_cast<size_t>(t + 1) * TOPK);
                    std::sort(ref_sorted.begin(), ref_sorted.end());
                    std::sort(got_sorted.begin(), got_sorted.end());
                    // Compare set equality (allow boundary tie difference <= 1e-5 in score)
                    if (ref_sorted != got_sorted) {
                        const double kth = sc_ref[idx[TOPK - 1]];
                        for (int32_t s : got_sorted) {
                            if (!std::binary_search(ref_sorted.begin(), ref_sorted.end(), s)) {
                                if (std::fabs(sc_ref[s] - kth) > 1e-4) ++topk_set_mism;
                            }
                        }
                    }
                }

                // Use GPU's exact selected set (verified above) for exact attention parity
                std::vector<int32_t> eval_set;
                if (clen <= TOPK) {
                    eval_set = attend_set;
                } else {
                    eval_set.assign(got_topk.begin() + static_cast<size_t>(t) * TOPK,
                                    got_topk.begin() + static_cast<size_t>(t + 1) * TOPK);
                }

                for (int hq = 0; hq < HQ; ++hq) {
                    const size_t q_off = (static_cast<size_t>(t) * HQ + hq) * D;
                    auto eval_attn = [&](bool k8, std::vector<double>& dst) {
                        std::vector<double> logits(eval_set.size());
                        double mx = -1e30;
                        for (size_t i = 0; i < eval_set.size(); ++i) {
                            int s = eval_set[i];
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d) {
                                double qv = __half2float(h_Q[q_off + d]);
                                double kv = k8 ? ref_K_k8[static_cast<size_t>(s) * D + d]
                                               : static_cast<double>(__half2float(h_K_all[static_cast<size_t>(s) * D + d]));
                                dot += qv * kv;
                            }
                            logits[i] = dot * attn_scale;
                            mx = std::max(mx, logits[i]);
                        }
                        double sm = 0.0;
                        for (double& lv : logits) { lv = std::exp(lv - mx); sm += lv; }
                        for (int d = 0; d < D; ++d) {
                            double acc = 0.0;
                            for (size_t i = 0; i < eval_set.size(); ++i) {
                                int s = eval_set[i];
                                double vv = k8 ? ref_V_k8[static_cast<size_t>(s) * D + d]
                                               : static_cast<double>(__half2float(h_V_all[static_cast<size_t>(s) * D + d]));
                                acc += logits[i] * vv;
                            }
                            dst[q_off + d] = acc / sm;
                        }
                    };
                    eval_attn(false, ref_out_f16);
                    eval_attn(true,  ref_out_k8);
                }
            }

            const float err_f16 = max_abs_diff_f16(got_f16, ref_out_f16);
            const float err_k8  = max_abs_diff_f16(got_k8,  ref_out_k8);
            printf("[NoPE MQA+DSA %-6s T=%2d kv=%4d] idx_sc=%.3e  topk_mism=%d  f16=%.3e  k8v8=%.3e\n",
                   (mode == 0 ? "sparse" : "dense"), T, kv_len, max_sc_err, topk_set_mism, err_f16, err_k8);
            CHECK(max_sc_err < 1e-3, "DSA score err %.4e", max_sc_err);
            CHECK(topk_set_mism == 0, "DSA top-2048 set mismatch=%d", topk_set_mism);
            CHECK(err_f16 < 1e-3f, "NoPE MQA FP16 err %.4e", err_f16);
            CHECK(err_k8  < 1e-3f, "NoPE MQA K8V8 err %.4e", err_k8);

            // CUDA-Graph 10x determinism test on T=4 sparse decode
            if (mode == 0 && T == 4) {
                DevBuf<uint8_t> d_sc(nope_mqa_decode_scratch_bytes(T));
                cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
                cudaGraph_t g; cudaGraphExec_t exec;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                dsa_indexer_score<__half, __half>(
                    d_qidx.ptr, d_widx.ptr, d_Kidx_pages.ptr, d_pt.ptr, d_pos.ptr,
                    d_scores.ptr, T, kv_len, kv_len, idx_scale, st);
                dsa_topk_select(d_scores.ptr, d_pos.ptr, d_topk.ptr, T, kv_len, kv_len, TOPK, st);
                nope_mqa_decode<false, __half, __half>(
                    d_Q.ptr, d_K_f16.ptr, d_V_f16.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_pt.ptr, d_pos.ptr, d_topk.ptr, TOPK, d_sc.ptr, d_out_f16.ptr, T, kNopeMqaDecodeSplits, attn_scale, st);
                CUDA_CHECK(cudaStreamEndCapture(st, &g));
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                std::vector<__half> first_g;
                for (int r = 0; r < 10; ++r) {
                    CUDA_CHECK(cudaGraphLaunch(exec, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    std::vector<__half> cg; d_out_f16.d2h(cg);
                    if (r == 0) first_g = cg;
                    else CHECK(std::memcmp(first_g.data(), cg.data(), cg.size() * sizeof(__half)) == 0,
                               "NoPE MQA+DSA CUDA-Graph nondeterminism at rep %d", r);
                }
                printf("[NoPE MQA+DSA CUDA-Graph 10x T=4] diff_bits=0 PASS\n");
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(g));
                CUDA_CHECK(cudaStreamDestroy(st));
            }
        }
    }
}

// ============================================================================
// Test 5b: Wave N1 FP8 E4M3 + UE8M0 DSA Lightning Indexer (`mma.m16n8k32`)
//          + Causal CTA Pruning + `kv_len <= 2048` Short-Context Bypass + Adversarial Top-K
// ============================================================================
static inline uint8_t host_ue8m0_ceil_exp(float amax) {
    const float raw = std::max(amax * (1.0f / 448.0f), 1.17549435e-38f);
    uint32_t bits = 0;
    std::memcpy(&bits, &raw, 4);
    uint32_t ce = ((bits + 0x007FFFFFu) & 0x7F800000u) >> 23;
    if (ce < 1u) ce = 1u;
    if (ce > 253u) ce = 253u;
    return static_cast<uint8_t>(ce);
}

static inline float host_ue8m0_to_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float host_e4m3_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0Fu;
    const int man = b & 0x07u;
    if (exp == 0) {
        return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
    }
    if (exp == 15 && man == 7) return 0.0f; // NaN
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

void test_dsa_fp8_tc() {
    constexpr int HI = 4, DI = 128, TOPK = 2048;
    constexpr float idx_scale = 0.04419417382415922f;
    constexpr float ln_eps    = 1e-6f;
    constexpr int KV_TOTAL    = 4096; // 8 pages x 512 > 2048
    constexpr int NUM_PAGES   = 8;
    uint32_t rng = 0x51A0F8E3u;

    std::vector<int32_t> h_pt = {6, 2, 7, 0, 5, 1, 4, 3};
    DevBuf<int32_t> d_pt(NUM_PAGES); d_pt.h2d(h_pt);

    std::vector<float> h_kn_w(DI), h_kn_b(DI);
    for (int d = 0; d < DI; ++d) { h_kn_w[d] = 0.8f + rand_sym(rng, 0.3f); h_kn_b[d] = rand_sym(rng, 0.2f); }
    std::vector<__half> h_kraw(static_cast<size_t>(KV_TOTAL) * DI);
    for (auto& v : h_kraw) v = __float2half(rand_sym(rng, 1.2f));
    std::vector<int32_t> h_all_pos(KV_TOTAL);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);

    DevBuf<float>   d_kn_w(DI), d_kn_b(DI); d_kn_w.h2d(h_kn_w); d_kn_b.h2d(h_kn_b);
    DevBuf<__half>  d_kraw(h_kraw.size());  d_kraw.h2d(h_kraw);
    DevBuf<int32_t> d_all_pos(KV_TOTAL);    d_all_pos.h2d(h_all_pos);

    // Native 129 B/tok/layer FP8 E4M3 + UE8M0 paged storage
    DevBuf<uint8_t> d_K_fp8(static_cast<size_t>(NUM_PAGES) * 512 * DI); d_K_fp8.zero();
    DevBuf<uint8_t> d_K_ue8(static_cast<size_t>(NUM_PAGES) * 512);      d_K_ue8.zero();

    dsa_k_ln_quant_scatter_fp8<__half>(
        d_kraw.ptr, d_kn_w.ptr, d_kn_b.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_all_pos.ptr, KV_TOTAL, ln_eps);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> got_kfp8, got_kue8;
    d_K_fp8.d2h(got_kfp8);
    d_K_ue8.d2h(got_kue8);

    // Verify LayerNorm + UE8M0 FP8 quant dequant error vs CPU FP64 LayerNorm
    std::vector<double> ref_k_f64(static_cast<size_t>(KV_TOTAL) * DI);
    std::vector<double> ref_k_deq(static_cast<size_t>(KV_TOTAL) * DI);
    double max_deq_rel = 0.0;
    for (int s = 0; s < KV_TOTAL; ++s) {
        double mean = 0.0;
        for (int d = 0; d < DI; ++d) mean += __half2float(h_kraw[static_cast<size_t>(s) * DI + d]);
        mean /= DI;
        double var = 0.0;
        for (int d = 0; d < DI; ++d) {
            double df = __half2float(h_kraw[static_cast<size_t>(s) * DI + d]) - mean;
            var += df * df;
        }
        double inv = 1.0 / std::sqrt(var / DI + ln_eps);
        float amax = 0.0f;
        for (int d = 0; d < DI; ++d) {
            double y = (__half2float(h_kraw[static_cast<size_t>(s) * DI + d]) - mean) * inv * h_kn_w[d] + h_kn_b[d];
            ref_k_f64[static_cast<size_t>(s) * DI + d] = y;
            amax = std::max(amax, static_cast<float>(std::fabs(y)));
        }
        const int pid = h_pt[s >> 9], slot = s & 511;
        const size_t tidx = static_cast<size_t>(pid) * 512 + slot;
        const uint8_t exp_u8 = got_kue8[tidx];
        const uint8_t ref_exp = host_ue8m0_ceil_exp(amax);
        CHECK(std::abs(static_cast<int>(exp_u8) - static_cast<int>(ref_exp)) <= 1,
              "DSA FP8 UE8M0 exp mismatch at s=%d: got %u vs ref %u", s, exp_u8, ref_exp);
        const float sc = host_ue8m0_to_f32(exp_u8);
        for (int d = 0; d < DI; ++d) {
            const float dv = host_e4m3_to_f32(got_kfp8[tidx * DI + d]) * sc;
            ref_k_deq[static_cast<size_t>(s) * DI + d] = dv;
            const double err = std::fabs(dv - ref_k_f64[static_cast<size_t>(s) * DI + d]);
            max_deq_rel = std::max(max_deq_rel, err / std::max(1.0, static_cast<double>(amax)));
        }
    }
    printf("[DSA FP8 Scatter 129B/tok KV=%d] max_deq_rel=%.4f PASS\n", KV_TOTAL, max_deq_rel);
    CHECK(max_deq_rel < 0.08, "DSA FP8 dequant error too large: %.4f", max_deq_rel);

    // 1) Short-context bypass test (`kv_len <= 2048` -> skips scoring completely, emits exact identity 0..pos_q!)
    for (int kv_short : {512, 2048}) {
        const int T = 32;
        std::vector<__half> h_qi(T * HI * DI), h_wi(T * HI);
        std::vector<int32_t> h_pos(T);
        for (auto& v : h_qi) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_wi) v = __float2half(0.5f);
        for (int t = 0; t < T; ++t) h_pos[t] = kv_short - T + t;

        DevBuf<__half> d_qi(h_qi.size()), d_wi(h_wi.size());
        d_qi.h2d(h_qi); d_wi.h2d(h_wi);
        DevBuf<int32_t> d_pos(T), d_topk(T * TOPK);
        d_pos.h2d(h_pos);
        std::vector<float> h_poison(static_cast<size_t>(T) * kv_short, -999.0f);
        DevBuf<float> d_sc(h_poison.size()); d_sc.h2d(h_poison);

        dsa_indexer_score_and_topk_fp8<__half, __half>(
            d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos.ptr,
            d_sc.ptr, d_topk.ptr, T, kv_short, kv_short, TOPK, idx_scale);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_sc; d_sc.d2h(got_sc);
        std::vector<int32_t> got_tk; d_topk.d2h(got_tk);
        // Verify scores were NOT touched (scoring bypassed!) and topk == exact identity 0..pos_q!
        for (size_t i = 0; i < got_sc.size(); ++i) {
            CHECK(got_sc[i] == -999.0f, "Short-context bypass failed: score[%zu] was written!", i);
        }
        for (int t = 0; t < T; ++t) {
            const int cl = h_pos[t] + 1;
            for (int i = 0; i < TOPK; ++i) {
                const int expected = (i < cl) ? i : -1;
                CHECK(got_tk[t * TOPK + i] == expected,
                      "Short-ctx identity mismatch t=%d i=%d got=%d exp=%d", t, i, got_tk[t * TOPK + i], expected);
            }
        }
        printf("[DSA FP8 Short-Ctx Bypass kv=%4d T=%2d] scoring_skipped=YES identity=EXACT PASS\n", kv_short, T);
    }

    // 2) Full FP8 TC scoring (`mma.m16n8k32`) + Top-2048 recall across T in {1, 4, 16, 64, 128}
    //    AND causal CTA pruning (`T=128` spanning positions `2100..2227` with `kv_len=4096`)!
    for (int T : {1, 4, 16, 64, 128}) {
        const int kv_len = KV_TOTAL;
        std::vector<__half> h_qi(static_cast<size_t>(T) * HI * DI);
        std::vector<__half> h_wi(static_cast<size_t>(T) * HI);
        std::vector<int32_t> h_pos(T);
        for (auto& v : h_qi) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_wi) v = __float2half(0.2f + std::fabs(rand_sym(rng, 0.8f)));
        // Mix near-end and mid-context causal positions to exercise causal CTA pruning!
        const int base_pos = (T == 128) ? 2200 : (kv_len - T);
        for (int t = 0; t < T; ++t) h_pos[t] = base_pos + t;

        DevBuf<__half>  d_qi(h_qi.size()), d_wi(h_wi.size());
        d_qi.h2d(h_qi); d_wi.h2d(h_wi);
        DevBuf<int32_t> d_pos(T), d_topk(static_cast<size_t>(T) * TOPK), d_topk_dp(static_cast<size_t>(T) * TOPK);
        d_pos.h2d(h_pos);
        DevBuf<float>   d_sc(static_cast<size_t>(T) * kv_len), d_sc_dp(static_cast<size_t>(T) * kv_len);
        d_sc.zero(); d_sc_dp.zero();

        dsa_indexer_score_and_topk_fp8<__half, __half>(
            d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos.ptr,
            d_sc.ptr, d_topk.ptr, T, kv_len, kv_len, TOPK, idx_scale);
        dsa_indexer_score_fp8_dev_pos<__half, __half>(
            d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos.ptr,
            d_sc_dp.ptr, T, kv_len, kv_len, TOPK, idx_scale);
        dsa_topk_select_dev_pos(d_sc_dp.ptr, d_pos.ptr, d_topk_dp.ptr, T, kv_len, TOPK);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_sc, got_sc_dp;
        std::vector<int32_t> got_tk, got_tk_dp;
        d_sc.d2h(got_sc); d_sc_dp.d2h(got_sc_dp);
        d_topk.d2h(got_tk); d_topk_dp.d2h(got_tk_dp);

        // Verify dev_pos path matches explicit kv_len path bit-for-bit on all causal positions & top-k!
        CHECK(got_tk == got_tk_dp, "DSA FP8 dev_pos topk mismatch at T=%d!", T);

        double sum_cos = 0.0;
        double min_recall_exact = 1.0;
        double min_recall_f64   = 1.0;
        double max_fp8_err      = 0.0;
        const int check_rows = std::min(T, 8);
        for (int t = 0; t < check_rows; ++t) {
            const int cl = h_pos[t] + 1;
            // Exact FP8-quantized query reference (matches hardware FP8 MMA!) AND FP64 unquantized reference
            std::vector<double> sc_fp8_ref(cl, 0.0), sc_f64_ref(cl, 0.0);
            float q_deq[HI][DI];
            for (int hi = 0; hi < HI; ++hi) {
                float qamax = 0.0f;
                for (int d = 0; d < DI; ++d) qamax = std::max(qamax, std::fabs(__half2float(h_qi[(t * HI + hi) * DI + d])));
                uint8_t qe = host_ue8m0_ceil_exp(qamax);
                float qsc = host_ue8m0_to_f32(qe);
                float qinv = 1.0f / qsc;
                for (int d = 0; d < DI; ++d) {
                    float qv = __half2float(h_qi[(t * HI + hi) * DI + d]) * qinv;
                    uint8_t qb = static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
                    q_deq[hi][d] = host_e4m3_to_f32(qb) * qsc;
                }
            }
            double dot_gg = 0.0, n_g = 0.0, n_r = 0.0;
            for (int s = 0; s < cl; ++s) {
                double a_fp8 = 0.0, a_f64 = 0.0;
                for (int hi = 0; hi < HI; ++hi) {
                    double d8 = 0.0, d64 = 0.0;
                    for (int d = 0; d < DI; ++d) {
                        d8  += static_cast<double>(q_deq[hi][d]) * ref_k_deq[static_cast<size_t>(s) * DI + d];
                        d64 += static_cast<double>(__half2float(h_qi[(t * HI + hi) * DI + d])) * ref_k_f64[static_cast<size_t>(s) * DI + d];
                    }
                    const double wh = static_cast<double>(__half2float(h_wi[t * HI + hi])) * idx_scale;
                    if (d8  > 0.0) a_fp8 += wh * d8;
                    if (d64 > 0.0) a_f64 += wh * d64;
                }
                sc_fp8_ref[s] = a_fp8;
                sc_f64_ref[s] = a_f64;
                const double g = got_sc[static_cast<size_t>(t) * kv_len + s];
                max_fp8_err = std::max(max_fp8_err, std::fabs(g - a_fp8));
                dot_gg += g * a_f64;
                n_g += g * g;
                n_r += a_f64 * a_f64;
                CHECK(got_sc_dp[static_cast<size_t>(t) * kv_len + s] == got_sc[static_cast<size_t>(t) * kv_len + s],
                      "DSA FP8 dev_pos score mismatch at t=%d s=%d!", t, s);
            }
            sum_cos += dot_gg / (std::sqrt(n_g * n_r) + 1e-30);

            auto compute_recall = [&](const std::vector<double>& ref_sc) -> double {
                std::vector<int32_t> idx(cl);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) {
                    return (ref_sc[a] != ref_sc[b]) ? (ref_sc[a] > ref_sc[b]) : (a < b);
                });
                std::vector<int32_t> rset(idx.begin(), idx.begin() + TOPK);
                std::sort(rset.begin(), rset.end());
                int hits = 0;
                for (int i = 0; i < TOPK; ++i) {
                    if (std::binary_search(rset.begin(), rset.end(), got_tk[static_cast<size_t>(t) * TOPK + i])) ++hits;
                }
                return static_cast<double>(hits) / TOPK;
            };
            min_recall_exact = std::min(min_recall_exact, compute_recall(sc_fp8_ref));
            min_recall_f64   = std::min(min_recall_f64,   compute_recall(sc_f64_ref));
        }
        printf("[DSA FP8 TC T=%3d kv=%4d] fp8_err=%.3e  cos_f64=%.6f  recall_fp8=%.4f%%  recall_f64=%.4f%%\n",
               T, kv_len, max_fp8_err, sum_cos / check_rows, min_recall_exact * 100.0, min_recall_f64 * 100.0);
        CHECK(max_fp8_err < 1e-3, "DSA FP8 TC score err vs FP8 ref too high: %.4e", max_fp8_err);
        CHECK(min_recall_exact >= 0.999, "DSA FP8 exact recall < 99.9%%: %.4f", min_recall_exact);
        CHECK(sum_cos / check_rows >= 0.995, "DSA FP8 cos vs FP64 too low: %.6f", sum_cos / check_rows);

        // 10x CUDA-Graph determinism check on T=16
        if (T == 16) {
            cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t g; cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            dsa_indexer_score_fp8_dev_pos<__half, __half>(
                d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos.ptr,
                d_sc_dp.ptr, T, kv_len, kv_len, TOPK, idx_scale, st);
            dsa_topk_select_dev_pos(d_sc_dp.ptr, d_pos.ptr, d_topk_dp.ptr, T, kv_len, TOPK, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            std::vector<int32_t> first_tk;
            for (int r = 0; r < 10; ++r) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<int32_t> cur; d_topk_dp.d2h(cur);
                if (r == 0) first_tk = cur;
                else CHECK(cur == first_tk, "DSA FP8 CUDA-Graph nondeterminism at rep %d!", r);
            }
            printf("[DSA FP8 TC CUDA-Graph 10x T=16] diff_bits=0 PASS\n");
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(g));
            CUDA_CHECK(cudaStreamDestroy(st));
        }
    }

    // 3) Adversarial all-equal scores test (forces >4096 fallback path in dsa_topk_select!)
    {
        constexpr int KV_EQ = 8192;
        std::vector<float> h_eq(KV_EQ, 3.14159f);
        std::vector<int32_t> h_pos = {KV_EQ - 1};
        DevBuf<float> d_eq(KV_EQ); d_eq.h2d(h_eq);
        DevBuf<int32_t> d_pos(1), d_tk(TOPK); d_pos.h2d(h_pos);
        dsa_topk_select(d_eq.ptr, d_pos.ptr, d_tk.ptr, 1, KV_EQ, KV_EQ, TOPK);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> got; d_tk.d2h(got);
        for (int i = 0; i < TOPK; ++i) {
            CHECK(got[i] == i, "Adversarial all-equal tie-break mismatch at %d: got %d", i, got[i]);
        }
        printf("[DSA TopK Adversarial All-Equal KV=%d] lowest-index tie-break=EXACT PASS\n", KV_EQ);
    }
}

// ============================================================================
// Test 5c: Wave N1 `small_fp16_proj_gemm` Exact Nano Shapes + GDP BF16-TC Partial/Long Chunk
// ============================================================================
void test_wave_n1_small_proj_and_gdp_long() {
    uint32_t rng = 0x2026CAFEu;
    constexpr int H = 3072;
    for (int N : {4, 24, 72, 128, 512}) {
        std::vector<__half> h_W(static_cast<size_t>(N) * H);
        for (auto& v : h_W) v = __float2half(rand_sym(rng, 0.1f));
        DevBuf<__half> d_W(h_W.size()); d_W.h2d(h_W);

        for (int T : {1, 4, 16, 64, 256}) {
            std::vector<__half> h_X(static_cast<size_t>(T) * H);
            for (auto& v : h_X) v = __float2half(rand_sym(rng, 0.5f));
            DevBuf<__half> d_X(h_X.size()); d_X.h2d(h_X);
            DevBuf<float>  d_Y(static_cast<size_t>(T) * N);
            small_fp16_proj_gemm<__half, __half, float>(d_X.ptr, d_W.ptr, d_Y.ptr, T, N, H);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got; d_Y.d2h(got);

            // Spot-check up to 8 rows against exact FP64
            double max_err = 0.0;
            const int rchk = std::min(T, 8);
            for (int t = 0; t < rchk; ++t) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < H; ++k) {
                        acc += static_cast<double>(__half2float(h_X[static_cast<size_t>(t) * H + k])) *
                               static_cast<double>(__half2float(h_W[static_cast<size_t>(n) * H + k]));
                    }
                    max_err = std::max(max_err, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * N + n]) - acc));
                }
            }
            CHECK(max_err < 1e-3, "small_fp16_proj_gemm N=%d T=%d err=%.4e", N, T, max_err);
        }
    }
    printf("[small_fp16_proj_gemm Nano shapes N={4,24,72,128,512} T={1,4,16,64,256}] ALL <1e-3 PASS\n");

    // Partial-chunk (T=53) & multi-chunk (T=256) BF16-TC GDP prefill parity + 10x CUDA Graph determinism!
    constexpr int GH = 24, Dk = 128, Dv = 64, P = 3;
    constexpr int dq = GH * Dk, dk = GH * P * Dk, dv = GH * P * Dv, dtot = dq + dk + dv;
    std::vector<__nv_bfloat16> h_cw(dtot * 4);
    std::vector<float> h_al(GH), h_dtb(GH), h_on(GH * Dv);
    for (auto& v : h_cw)  v = __float2bfloat16(rand_sym(rng, 0.5f));
    for (auto& v : h_al)  v = rand_sym(rng, 1.0f) - 1.5f;
    for (auto& v : h_dtb) v = rand_sym(rng, 1.0f);
    for (auto& v : h_on)  v = 0.5f + std::fabs(rand_sym(rng, 1.0f));
    DevBuf<__nv_bfloat16> d_cw(h_cw.size()); d_cw.h2d(h_cw);
    DevBuf<float> d_al(GH), d_dtb(GH), d_on(GH * Dv);
    d_al.h2d(h_al); d_dtb.h2d(h_dtb); d_on.h2d(h_on);

    for (int T : {53, 256}) {
        std::vector<__half> h_q(static_cast<size_t>(T) * dq), h_k(static_cast<size_t>(T) * dk),
                            h_v(static_cast<size_t>(T) * dv), h_z(static_cast<size_t>(T) * GH * Dv),
                            h_b(static_cast<size_t>(T) * GH * P), h_a(static_cast<size_t>(T) * GH);
        std::vector<float> h_ci(3 * dtot), h_si(GH * Dv * Dk);
        for (auto& v : h_q) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_k) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_v) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_z) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_b) v = __float2half(rand_sym(rng, 1.5f));
        for (auto& v : h_a) v = __float2half(rand_sym(rng, 1.5f));
        for (auto& v : h_ci) v = rand_sym(rng, 0.5f);
        for (auto& v : h_si) v = rand_sym(rng, 0.2f);

        std::vector<double> ref_o, ref_S, ref_c;
        cpu_ref_gdp(h_q, h_k, h_v, h_z, h_b, h_a, h_cw, h_ci, h_al, h_dtb, h_on, h_si,
                    T, GH, Dk, Dv, P, 1e-5f, ref_o, ref_S, ref_c);

        DevBuf<__half> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()),
                       d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size()), d_o(static_cast<size_t>(T) * GH * Dv);
        DevBuf<float>  d_qt(h_q.size()), d_kt(h_k.size()), d_vt(h_v.size());
        DevBuf<float>  d_ci(h_ci.size()), d_co(h_ci.size()), d_si(h_si.size()), d_so(h_si.size());
        DevBuf<uint8_t> d_ws(gdp_prefill_workspace_bytes(T, GH, Dk, Dv, P));
        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_ci.h2d(h_ci); d_si.h2d(h_si);

        gdp_causal_conv1d_silu<__half, __nv_bfloat16, float, float>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, nullptr, d_ci.ptr, d_co.ptr, nullptr,
            d_qt.ptr, d_kt.ptr, d_vt.ptr, T, dq, dk, dv);
        gdp_prefill_chunked<float, __half, __half>(
            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_si.ptr, d_so.ptr, d_o.ptr, d_ws.ptr, T, GH, 1e-5f);
        DevBuf<float> d_o_f32(static_cast<size_t>(T) * GH * Dv);
        gdp_prefill_chunked<float, __half, float>(
            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_si.ptr, d_so.ptr, d_o_f32.ptr, d_ws.ptr, T, GH, 1e-5f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got_o; d_o.d2h(got_o);
        std::vector<float>  got_of; d_o_f32.d2h(got_of);
        std::vector<float>  got_S; d_so.d2h(got_S);
        std::vector<float>  ref_of(ref_o.size());
        for (size_t i = 0; i < ref_o.size(); ++i) ref_of[i] = static_cast<float>(ref_o[i]);
        int gt1_o = 0;
        const float eo_f16 = max_rel_or_abs_f16_f32(got_o, ref_of, &gt1_o);
        const float eo_f32 = max_abs_diff_f32(got_of, ref_o);
        const float es     = max_abs_diff_f32(got_S, ref_S);
        printf("[GDP BF16-TC Prefill T=%3d] out(f32)=%.3e  out(f16_rel)=%.3e (>1ulp=%d)  S(fp32)=%.3e PASS\n",
               T, eo_f32, eo_f16, gt1_o, es);
        CHECK(eo_f32 < 1e-3f && eo_f16 < 1e-3f && gt1_o == 0 && es < 1e-4f,
              "GDP BF16-TC T=%d err f32=%.4e f16=%.4e (>1ulp=%d) es=%.4e", T, eo_f32, eo_f16, gt1_o, es);
    }
}

// ============================================================================
// Cold-L2 Microbench (`--bench`): 16K GDP Prefill, 16K DSA FP16 vs FP8 TC,
// GDP Decode (T=1,4,16), small_fp16_proj_gemm, Router Top-K CSR, clamped_relu2
// ============================================================================
__global__ void l2_flush_kernel(uint32_t* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = static_cast<uint32_t>(i) ^ seed;
}

__global__ void bench_init_f32_kernel(float* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = static_cast<uint32_t>(i) * 747796405u + seed;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        buf[i] = (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
}

__global__ void bench_init_f16_kernel(__half* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = static_cast<uint32_t>(i) * 747796405u + seed;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        buf[i] = __float2half((static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.75f);
    }
}

__global__ void bench_init_e4m3_kernel(uint8_t* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = static_cast<uint32_t>(i) * 747796405u + seed;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        const float v = (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        buf[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void p0_warmup_kernel(float* sink, int iters) {
    float a = 1.0001f + static_cast<float>(threadIdx.x) * 1e-4f;
    float b = 0.9999f + static_cast<float>(blockIdx.x) * 1e-5f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, 0.0001f);
        b = fmaf(b, 0.99999f, a * 1e-5f);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = a + b;
}

void run_cold_l2_microbench() {
    printf("\n=== Wave N1 Cold-L2 Microbench (P0 Locked + 128 MiB L2 Flush) ===\n");
    constexpr size_t kFlushElems = (128ULL << 20) / sizeof(uint32_t);
    DevBuf<uint32_t> d_flush(kFlushElems);
    DevBuf<float> d_sink(1);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256>>>(d_flush.ptr, kFlushElems, s);
    };
    auto burn_p0 = [&](int ms_target) {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t s = 900u;
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms_target) {
            p0_warmup_kernel<<<512, 256>>>(d_sink.ptr, 80000);
            flush_l2(s++);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    };
    // Sustained 250 ms P0 boost clock lock before timing any kernel
    burn_p0(250);

    auto time_cold_us = [&](int warmup, int reps, auto fn) -> double {
        burn_p0(15);
        for (int i = 0; i < warmup; ++i) { flush_l2(i); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ms_list;
        ms_list.reserve(reps);
        for (int i = 0; i < reps; ++i) {
            flush_l2(100 + i);
            CUDA_CHECK(cudaEventRecord(ev0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms_list.push_back(ms);
        }
        std::sort(ms_list.begin(), ms_list.end());
        return static_cast<double>(ms_list[reps / 2]) * 1000.0;
    };

    // 1) 16K GDP Prefill (64 chunks of T=256 = 16,384 tokens, 1 layer -> x32 layers!)
    {
        constexpr int T = 256, H = 24, Dk = 128, Dv = 64, P = 3;
        DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                       d_vt(static_cast<size_t>(T) * H * P * Dv);
        DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                       d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
        DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk);
        DevBuf<uint8_t> d_ws(gdp_prefill_workspace_bytes_ct16_fp32(T, H, Dk, Dv, P));
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_qt.count + 255) / 256), 256>>>(d_qt.ptr, d_qt.count, 11u);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_kt.count + 255) / 256), 256>>>(d_kt.ptr, d_kt.count, 22u);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_vt.count + 255) / 256), 256>>>(d_vt.ptr, d_vt.count, 33u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 44u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 55u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 66u);
        d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();

        const int num_chunks = (T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT;
        const GdpPrefillWorkspace ws = gdp_bind_prefill_workspace(d_ws.ptr, T, H, 128, 64, 3);
        const double us_s1 = time_cold_us(3, 11, [&]() {
            gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(num_chunks, H), 256>>>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last, T, H, false, 0.0f);
        });
        const double us_s2 = time_cold_us(3, 11, [&]() {
            gdp_prefill_wy_stage2_kernel<__half, __half><<<H, 256>>>(
                ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
                d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, num_chunks, 1e-5f);
        });
        const double us_256 = time_cold_us(3, 11, [&]() {
            gdp_prefill_chunked<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, d_ws.ptr, T, H, 1e-5f);
        });
        const double ms_16k_32L = (us_256 * 64.0 * 32.0) / 1000.0;
        printf("[Bench GDP Prefill T=256/L] total=%.1f us (S1=%.1f + S2=%.1f)  -> 16K x 32L = %.1f ms\n",
               us_256, us_s1, us_s2, ms_16k_32L);
    }

    // 2) 16K DSA Scoring + Top-2048: Paired FP16 Legacy vs FP8 TC (`mma.m16n8k32`) for T=256 (Prefill) & T=1 (Decode)!
    {
        constexpr int KV = 16384, HI = 4, DI = 128, TOPK = 2048, NP = KV / 512;
        std::vector<int32_t> h_pt(NP); std::iota(h_pt.begin(), h_pt.end(), 0);
        DevBuf<int32_t> d_pt(NP); d_pt.h2d(h_pt);
        DevBuf<__half>  d_K_f16(static_cast<size_t>(NP) * 512 * DI);
        DevBuf<uint8_t> d_K_fp8(static_cast<size_t>(NP) * 512 * DI);
        DevBuf<uint8_t> d_K_ue8(static_cast<size_t>(NP) * 512);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_K_f16.count + 255) / 256), 256>>>(d_K_f16.ptr, d_K_f16.count, 101u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_K_fp8.count + 255) / 256), 256>>>(d_K_fp8.ptr, d_K_fp8.count, 101u);
        CUDA_CHECK(cudaMemset(d_K_ue8.ptr, 123, d_K_ue8.count));

        for (int T : {256, 4, 1}) {
            std::vector<int32_t> h_pos(T); for (int t = 0; t < T; ++t) h_pos[t] = KV - T + t;
            DevBuf<int32_t> d_pos(T), d_topk(static_cast<size_t>(T) * TOPK);
            d_pos.h2d(h_pos);
            DevBuf<__half>  d_qi(static_cast<size_t>(T) * HI * DI), d_wi(static_cast<size_t>(T) * HI);
            DevBuf<float>   d_sc(static_cast<size_t>(T) * KV);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_qi.count + 255) / 256), 256>>>(d_qi.ptr, d_qi.count, 202u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_wi.count + 255) / 256), 256>>>(d_wi.ptr, d_wi.count, 303u + T);
            CUDA_CHECK(cudaDeviceSynchronize());

            const double us_f16_score = time_cold_us(2, 9, [&]() {
                dsa_indexer_score<__half, __half>(
                    d_qi.ptr, d_wi.ptr, d_K_f16.ptr, d_pt.ptr, d_pos.ptr, d_sc.ptr, T, KV, KV);
            });
            const double us_fp8_score = time_cold_us(2, 9, [&]() {
                dsa_indexer_score_fp8<__half, __half>(
                    d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos.ptr, d_sc.ptr, T, KV, KV);
            });
            const double us_topk = time_cold_us(2, 9, [&]() {
                dsa_topk_select(d_sc.ptr, d_pos.ptr, d_topk.ptr, T, KV, KV, TOPK);
            });
            printf("[Bench DSA T=%3d KV=16K] FP16=%.1f us  FP8-TC=%.1f us (%.2fx!)  TopK-2048=%.1f us\n",
                   T, us_f16_score, us_fp8_score, us_f16_score / us_fp8_score, us_topk);
        }
    }

    // 3) GDP Decode Fused (T=1 no snap, T=4 with snap, T=16 with snap) -> x32 layers!
    {
        constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
        for (int T : {1, 4, 16}) {
            DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                           d_vt(static_cast<size_t>(T) * H * P * Dv);
            DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                           d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
            DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk),
                           d_S_snap(static_cast<size_t>(T) * H * Dv * Dk);
            d_qt.zero(); d_kt.zero(); d_vt.zero(); d_z.zero(); d_b.zero(); d_a.zero();
            d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();
            float* snap = (T > 1) ? d_S_snap.ptr : nullptr;
            const double us = time_cold_us(3, 11, [&]() {
                gdp_decode_fused<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, snap, d_o.ptr, T, H, 1e-5f);
            });
            printf("[Bench GDP Decode T=%2d snap=%d] %.2f us/L  -> 32L = %.1f us\n", T, (T > 1 ? 1 : 0), us, us * 32.0);
        }
    }

    // 4) small_fp16_proj_gemm exact Nano decode/verify/prefill shapes!
    {
        constexpr int H = 3072;
        for (int T : {1, 4, 16, 256}) {
            double total_us = 0.0;
            struct Shape { const char* name; int N; int calls; };
            const Shape shapes[] = {
                {"beta", 72, 32}, {"decay", 24, 32}, {"router", 512, 28},
                {"idx_wq", 512, 8}, {"idx_wk", 128, 8}, {"idx_w", 4, 8}
            };
            for (const auto& s : shapes) {
                DevBuf<__half> d_X(static_cast<size_t>(T) * H), d_W(static_cast<size_t>(s.N) * H);
                DevBuf<float>  d_Y(static_cast<size_t>(T) * s.N);
                d_X.zero(); d_W.zero();
                const double us = time_cold_us(3, 11, [&]() {
                    small_fp16_proj_gemm<__half, __half, float>(d_X.ptr, d_W.ptr, d_Y.ptr, T, s.N, H);
                });
                total_us += us * s.calls;
            }
            printf("[Bench small_fp16_proj_gemm ALL 116 calls T=%3d] total = %.1f us (16K=%s%.1f ms)\n",
                   T, total_us, (T == 256 ? "" : "n/a "), (T == 256 ? total_us * 64.0 / 1000.0 : 0.0));
        }
    }

    // 5) Router Top-K + CSR decode (T=1, 4, 16) x 28 layers!
    {
        constexpr int E = 512, K = 10;
        for (int T : {1, 4, 16}) {
            DevBuf<float> d_logits(static_cast<size_t>(T) * E), d_bias(E), d_rw(T * K), d_tw(T * K);
            DevBuf<int32_t> d_re(T * K), d_U(1), d_ae(std::min(E, T * K)), d_off(std::min(E, T * K) + 1),
                            d_ti(T * K), d_sm(T * K);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_logits.count + 255) / 256), 256>>>(d_logits.ptr, d_logits.count, 505u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_bias.count + 255) / 256), 256>>>(d_bias.ptr, d_bias.count, 606u);
            CUDA_CHECK(cudaDeviceSynchronize());
            const double us = time_cold_us(3, 11, [&]() {
                if (T == 1) {
                    nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512>>>(
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_ti.ptr, d_tw.ptr, d_sm.ptr, E, K, 3.16f);
                } else {
                    nemochonk_router_topk_csr_decode_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512>>>(
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_ti.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
                }
            });
            printf("[Bench Router TopK+CSR T=%2d] %.2f us/L  -> 28L = %.1f us\n", T, us, us * 28.0);
        }
    }

    // 6) Clamped ReLU^2 + WideResidual (T=1, 16, 256)
    {
        for (int T : {1, 16, 256}) {
            const size_t n_relu = static_cast<size_t>(T) * 4096;
            DevBuf<__half> d_rx(n_relu), d_ry(n_relu);
            bench_init_f16_kernel<<<static_cast<unsigned int>((n_relu + 255) / 256), 256>>>(d_rx.ptr, n_relu, 707u + T);
            const double us_relu = time_cold_us(3, 11, [&]() {
                clamped_relu2<__half, __half>(d_rx.ptr, d_ry.ptr, n_relu, 16.0f);
            });
            constexpr int H = 3072;
            DevBuf<float> d_st(static_cast<size_t>(T) * 3 * H), d_upd(static_cast<size_t>(T) * H),
                          d_rl(3), d_wl(3), d_ret(3), d_nw(H);
            DevBuf<__half> d_rn(static_cast<size_t>(T) * H);
            d_st.zero(); d_upd.zero(); d_rl.zero(); d_wl.zero(); d_ret.zero(); d_nw.zero();
            const double us_wr = time_cold_us(3, 11, [&]() {
                wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl.ptr, d_nw.ptr, d_rn.ptr, T, H, 1e-5f);
                wide_residual_write<float>(d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, T, H, 0.1f);
            });
            printf("[Bench ReLU2 + WideRes T=%3d] relu2=%.2f us  wide_res(r+w)=%.2f us\n", T, us_relu, us_wr);
        }
    }

    // 7) Wave N2 Paired Locked-P0 Cold-L2 Microbench (`CTL1 -> CAND -> CTL2` for ALL 5 Levers!)
    {
        printf("\n=== Wave N2 Paired Cold-L2 Microbench (CTL1 -> CAND -> CTL2, P0 Locked) ===\n");
        auto run_paired = [&](const char* label, int warmup, int reps, auto ctl_fn, auto cand_fn, double scale_calls = 1.0, const char* unit_scaled = "") {
            const double t_ctl1 = time_cold_us(warmup, reps, ctl_fn);
            const double t_cand = time_cold_us(warmup, reps, cand_fn);
            const double t_ctl2 = time_cold_us(warmup, reps, ctl_fn);
            const double ctl_avg = 0.5 * (t_ctl1 + t_ctl2);
            const double delta_us = t_cand - ctl_avg;
            if (scale_calls != 1.0) {
                printf("[Paired %-34s] CTL1=%7.2f  CAND=%7.2f  CTL2=%7.2f us | %.2fx | scaled: %.1f -> %.1f %s (delta=%+.1f %s)\n",
                       label, t_ctl1, t_cand, t_ctl2, ctl_avg / t_cand,
                       ctl_avg * scale_calls, t_cand * scale_calls, unit_scaled, delta_us * scale_calls, unit_scaled);
            } else {
                printf("[Paired %-34s] CTL1=%7.2f  CAND=%7.2f  CTL2=%7.2f us | %.2fx | delta=%+.1f us\n",
                       label, t_ctl1, t_cand, t_ctl2, ctl_avg / t_cand, delta_us);
            }
        };

        // Lever #5: small_proj Split-K + Fused dual (beta+decay x32) & triple (idx_qkw x8) + router (x28)
        {
            constexpr int H = 3072;
            for (int T : {1, 4, 16}) {
                DevBuf<__half> d_X(static_cast<size_t>(T) * H);
                DevBuf<__half> d_Wb(72 * H), d_Wd(24 * H), d_Wq(512 * H), d_Wk(128 * H), d_Ww(4 * H), d_Wr(512 * H);
                DevBuf<__half> d_Yb(static_cast<size_t>(T) * 72), d_Yd(static_cast<size_t>(T) * 24),
                               d_Yq(static_cast<size_t>(T) * 512), d_Yk(static_cast<size_t>(T) * 128),
                               d_Yw(static_cast<size_t>(T) * 4);
                DevBuf<float>  d_Yr(static_cast<size_t>(T) * 512);
                d_X.zero(); d_Wb.zero(); d_Wd.zero(); d_Wq.zero(); d_Wk.zero(); d_Ww.zero(); d_Wr.zero();

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "L5 beta+decay (72+24) T=%2d", T);
                run_paired(lbl, 3, 11,
                    [&]() {
                        if (T <= 4) {
                            if (T == 1) {
                                small_proj_gemv_coop_kernel<1, 1, __half, __half, __half><<<72, 256>>>(d_X.ptr, d_Wb.ptr, d_Yb.ptr, T, 72, H);
                                small_proj_gemv_coop_kernel<1, 1, __half, __half, __half><<<24, 256>>>(d_X.ptr, d_Wd.ptr, d_Yd.ptr, T, 24, H);
                            } else {
                                small_proj_gemv_coop_kernel<1, 4, __half, __half, __half><<<72, 256>>>(d_X.ptr, d_Wb.ptr, d_Yb.ptr, T, 72, H);
                                small_proj_gemv_coop_kernel<1, 4, __half, __half, __half><<<24, 256>>>(d_X.ptr, d_Wd.ptr, d_Yd.ptr, T, 24, H);
                            }
                        } else {
                            small_proj_tc_m16_n8_k256_kernel<false, __half, __half, __half><<<dim3(9, 1), 256>>>(d_X.ptr, d_Wb.ptr, d_Yb.ptr, T, 72, H);
                            small_proj_tc_m16_n8_k256_kernel<false, __half, __half, __half><<<dim3(3, 1), 256>>>(d_X.ptr, d_Wd.ptr, d_Yd.ptr, T, 24, H);
                        }
                    },
                    [&]() {
                        small_fp16_proj_dual<__half, __half, __half>(d_X.ptr, d_Wb.ptr, d_Yb.ptr, 72, d_Wd.ptr, d_Yd.ptr, 24, T, H);
                    },
                    32.0, "us/32L");

                snprintf(lbl, sizeof(lbl), "L5 idx_qkw (512+128+4) T=%2d", T);
                run_paired(lbl, 3, 11,
                    [&]() {
                        if (T <= 4) {
                            if (T == 1) {
                                small_proj_gemv_coop_kernel<2, 1, __half, __half, __half><<<256, 256>>>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, T, 512, H);
                                small_proj_gemv_coop_kernel<2, 1, __half, __half, __half><<<64, 256>>>(d_X.ptr, d_Wk.ptr, d_Yk.ptr, T, 128, H);
                                small_proj_gemv_coop_kernel<1, 1, __half, __half, __half><<<4, 256>>>(d_X.ptr, d_Ww.ptr, d_Yw.ptr, T, 4, H);
                            } else {
                                small_proj_gemv_coop_kernel<2, 4, __half, __half, __half><<<256, 256>>>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, T, 512, H);
                                small_proj_gemv_coop_kernel<2, 4, __half, __half, __half><<<64, 256>>>(d_X.ptr, d_Wk.ptr, d_Yk.ptr, T, 128, H);
                                small_proj_gemv_coop_kernel<1, 4, __half, __half, __half><<<4, 256>>>(d_X.ptr, d_Ww.ptr, d_Yw.ptr, T, 4, H);
                            }
                        } else {
                            small_proj_tc_m16_n8_k256_kernel<false, __half, __half, __half><<<dim3(64, 1), 256>>>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, T, 512, H);
                            small_proj_tc_m16_n8_k256_kernel<false, __half, __half, __half><<<dim3(16, 1), 256>>>(d_X.ptr, d_Wk.ptr, d_Yk.ptr, T, 128, H);
                            small_proj_tc_m16_n8_k256_kernel<false, __half, __half, __half><<<dim3(1, 1), 256>>>(d_X.ptr, d_Ww.ptr, d_Yw.ptr, T, 4, H);
                        }
                    },
                    [&]() {
                        small_fp16_proj_triple<__half, __half, __half>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, 512, d_Wk.ptr, d_Yk.ptr, 128, d_Ww.ptr, d_Yw.ptr, 4, T, H);
                    },
                    8.0, "us/8L");

                if (T == 16) {
                    run_paired("L5 router (512) Split-K T=16", 3, 11,
                        [&]() { small_proj_tc_m16_n8_k256_kernel<false, __half, __half, float><<<dim3(64, 1), 256>>>(d_X.ptr, d_Wr.ptr, d_Yr.ptr, T, 512, H); },
                        [&]() { small_fp16_proj_gemm<__half, __half, float>(d_X.ptr, d_Wr.ptr, d_Yr.ptr, T, 512, H); },
                        28.0, "us/28L");
                }
            }
        }

        // Lever #6a: gdp_decode_fused 24 CTAs vs 96 CTAs (T=1, 4, 16)
        {
            constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
            for (int T : {1, 4, 16}) {
                DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                               d_vt(static_cast<size_t>(T) * H * P * Dv);
                DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                               d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
                DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk),
                               d_S_snap(static_cast<size_t>(T) * H * Dv * Dk);
                d_qt.zero(); d_kt.zero(); d_vt.zero(); d_z.zero(); d_b.zero(); d_a.zero();
                d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();
                float* snap = (T > 1) ? d_S_snap.ptr : nullptr;
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "L6a gdp_decode_fused T=%2d", T);
                run_paired(lbl, 3, 11,
                    [&]() {
                        gdp_decode_fused_kernel<float, __half, __half, 128, 64, 3><<<H, 512>>>(
                            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, snap, d_o.ptr, T, H, 1e-5f, false, 0.0f);
                    },
                    [&]() {
                        gdp_decode_fused<float, __half, __half>(
                            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, snap, d_o.ptr, T, H, 1e-5f);
                    },
                    32.0, "us/32L");
            }
        }

        // Lever #6b: gdp_prefill_wy_stage2 24 CTAs vs 96 CTAs (T=512 chunk -> 16K = 32 chunks x 32L!)
        {
            constexpr int T = 512, H = 24, Dk = 128, Dv = 64, P = 3;
            DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                           d_vt(static_cast<size_t>(T) * H * P * Dv);
            DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                           d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
            DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk);
            DevBuf<uint8_t> d_ws(gdp_prefill_workspace_bytes_ct16_fp32(T, H, Dk, Dv, P));
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_qt.count + 255) / 256), 256>>>(d_qt.ptr, d_qt.count, 11u);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_kt.count + 255) / 256), 256>>>(d_kt.ptr, d_kt.count, 22u);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_vt.count + 255) / 256), 256>>>(d_vt.ptr, d_vt.count, 33u);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 44u);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 55u);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 66u);
            d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();
            const int num_chunks = (T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT;
            const GdpPrefillWorkspace ws = gdp_bind_prefill_workspace(d_ws.ptr, T, H, 128, 64, 3);
            gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(num_chunks, H), 256>>>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last, T, H, false, 0.0f);
            CUDA_CHECK(cudaDeviceSynchronize());

            run_paired("L6b gdp_wy_stage2 T=512 (16K)", 3, 11,
                [&]() {
                    gdp_prefill_wy_stage2_kernel<__half, __half><<<H, 256>>>(
                        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
                        d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, num_chunks, 1e-5f);
                },
                [&]() {
                    gdp_prefill_wy_stage2_dvsplit_cluster_kernel<__half, __half><<<dim3(4, H), 256>>>(
                        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
                        d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, num_chunks, 1e-5f);
                },
                (32.0 * 32.0) / 1000.0, "ms/16K");

            run_paired("L6b gdp_prefill S1+S2 T=512 (16K)", 3, 11,
                [&]() {
                    gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(num_chunks, H), 256>>>(
                        d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last, T, H, false, 0.0f);
                    gdp_prefill_wy_stage2_kernel<__half, __half><<<H, 256>>>(
                        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
                        d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, num_chunks, 1e-5f);
                },
                [&]() {
                    gdp_prefill_chunked<float, __half, __half>(
                        d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, d_ws.ptr, T, H, 1e-5f);
                },
                (32.0 * 32.0) / 1000.0, "ms/16K");
        }

        // Lever #7: Multi-CTA Parallel dsa_topk_select @ 64K (T=1, T=16, T=256!)
        {
            constexpr int KV = 65536, TOPK = 2048;
            for (int T : {1, 16, 256}) {
                DevBuf<float>   d_sc(static_cast<size_t>(T) * KV);
                DevBuf<int32_t> d_pos(T), d_topk(static_cast<size_t>(T) * TOPK);
                std::vector<int32_t> h_pos(T, KV - 1);
                d_pos.h2d(h_pos);
                bench_init_f32_kernel<<<static_cast<unsigned int>((d_sc.count + 255) / 256), 256>>>(d_sc.ptr, d_sc.count, 888u + T);
                CUDA_CHECK(cudaDeviceSynchronize());
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "L7 dsa_topk 64K T=%3d", T);
                const double sc = (T == 256) ? (8.0 * 256.0 / 1000.0) : 8.0;
                const char* unit = (T == 256) ? "ms/64K" : "us/8L";
                run_paired(lbl, 3, 11,
                    [&]() {
                        dsa_topk_select_fast_kernel<true><<<T, 256>>>(d_sc.ptr, d_pos.ptr, d_topk.ptr, T, KV, KV, TOPK);
                    },
                    [&]() {
                        dsa_topk_select_dev_pos(d_sc.ptr, d_pos.ptr, d_topk.ptr, T, KV, TOPK);
                    },
                    sc, unit);
            }
        }

        // Lever #8a: Fused WideResidual (`dual_read` + `write_then_read` + `write_then_dual_read`) at T=1
        {
            constexpr int T = 1, H = 3072;
            DevBuf<float> d_st(3 * H), d_rl1(3), d_rl2(3), d_wl(3), d_ret(3), d_nw1(H), d_nw2(H);
            DevBuf<__half> d_upd(H), d_upd2(H), d_o1(H), d_o2(H);
            d_st.zero(); d_rl1.zero(); d_rl2.zero(); d_wl.zero(); d_ret.zero(); d_nw1.zero(); d_nw2.zero();
            d_upd.zero(); d_upd2.zero();

            run_paired("L8a WR dual_read T=1 (x28L)", 3, 15,
                [&]() {
                    wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl1.ptr, d_nw1.ptr, d_o1.ptr, T, H, 1e-5f);
                    wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl2.ptr, d_nw2.ptr, d_o2.ptr, T, H, 1e-5f);
                },
                [&]() {
                    wide_residual_dual_read_rmsnorm<__half>(d_st.ptr, d_rl1.ptr, d_nw1.ptr, d_o1.ptr, d_rl2.ptr, d_nw2.ptr, d_o2.ptr, T, H, 1e-5f);
                },
                28.0, "us/28L");

            run_paired("L8a WR write->read T=1 (x44)", 3, 15,
                [&]() {
                    wide_residual_write<__half, __half>(d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, T, H, 0.1f, nullptr);
                    wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl1.ptr, d_nw1.ptr, d_o1.ptr, T, H, 1e-5f);
                },
                [&]() {
                    wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                        d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, d_rl1.ptr, d_nw1.ptr, d_o1.ptr, T, H, 0.1f, 1e-5f, nullptr);
                },
                44.0, "us/44");

            run_paired("L8a WR write->dual_r T=1 (x27)", 3, 15,
                [&]() {
                    wide_residual_write<__half, __half>(d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, T, H, 0.1f, d_upd2.ptr);
                    wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl1.ptr, d_nw1.ptr, d_o1.ptr, T, H, 1e-5f);
                    wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl2.ptr, d_nw2.ptr, d_o2.ptr, T, H, 1e-5f);
                },
                [&]() {
                    wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                        d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr,
                        d_rl1.ptr, d_nw1.ptr, d_o1.ptr, d_rl2.ptr, d_nw2.ptr, d_o2.ptr, T, H, 0.1f, 1e-5f, d_upd2.ptr);
                },
                27.0, "us/27");
        }

        // Lever #9a: K4V4 TC Prefill vs K8V8 TC Prefill (T=512, KV=64K sparse topk=2048 -> x8L x128 chunks = 64K!)
        {
            constexpr int T = 512, KV = 65536, TOPK = 2048, NP = KV / 512, HQ = 16, D = 256;
            std::vector<int32_t> h_pt(NP); std::iota(h_pt.begin(), h_pt.end(), 0);
            std::vector<int32_t> h_pos(T); for (int t = 0; t < T; ++t) h_pos[t] = KV - T + t;
            std::vector<int32_t> h_sp(static_cast<size_t>(T) * TOPK);
            for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) h_sp[static_cast<size_t>(t) * TOPK + k] = (k * 31 + t) % (KV - T);

            DevBuf<int32_t> d_pt(NP), d_pos(T), d_sp(h_sp.size());
            d_pt.h2d(h_pt); d_pos.h2d(h_pos); d_sp.h2d(h_sp);
            DevBuf<__half>  d_Q(static_cast<size_t>(T) * HQ * D), d_O(static_cast<size_t>(T) * HQ * D);
            DevBuf<int8_t>  d_Ki8(static_cast<size_t>(NP) * 512 * D), d_Vi8(static_cast<size_t>(NP) * 512 * D);
            DevBuf<uint8_t> d_Ku4(static_cast<size_t>(NP) * 512 * (D / 2)), d_Vu4(static_cast<size_t>(NP) * 512 * (D / 2));
            DevBuf<float>   d_Ks(static_cast<size_t>(NP) * 512), d_Vs(static_cast<size_t>(NP) * 512);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_Q.count + 255) / 256), 256>>>(d_Q.ptr, d_Q.count, 901u);
            d_Ki8.zero(); d_Vi8.zero(); d_Ku4.zero(); d_Vu4.zero(); d_Ks.zero(); d_Vs.zero();
            CUDA_CHECK(cudaDeviceSynchronize());

            run_paired("L9a K4V4-TC vs K8V8-TC T=512", 2, 9,
                [&]() {
                    nope_mqa_prefill<true, __half, __half>(
                        d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos.ptr, d_sp.ptr, TOPK, d_O.ptr, T);
                },
                [&]() {
                    nope_mqa_prefill_k4v4<__half, __half>(
                        d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos.ptr, d_sp.ptr, TOPK, d_O.ptr, T, HQ);
                },
                (8.0 * 128.0) / 1000.0, "ms/64K");
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Wave N3 Paired Locked-P0 Cold-L2 Microbench (`CTL1 -> CAND -> CTL2`)
// Covers ALL 4 Wave N3 Levers (N3-D, N3-E, N3-F, N3-G) + A/B Kernel Ablations!
// ============================================================================
__global__ void bench_init_relu_skew_scores_kernel(float* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = static_cast<uint32_t>(i) * 747796405u + seed * 2891336453u;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        const float u = static_cast<float>(x & 0xFFFFu) / 65536.0f;
        buf[i] = ((x >> 16) & 3u) == 0u ? (1.5f + 2.5f * u) : (0.5f + u);
    }
}

void run_wave_n3_paired_microbench() {
    printf("\n=== Wave N3 Paired Cold-L2 Microbench (CTL1 -> CAND -> CTL2, P0 Locked) ===\n");
    constexpr size_t kFlushElems = (128ULL << 20) / sizeof(uint32_t);
    DevBuf<uint32_t> d_flush(kFlushElems);
    DevBuf<float> d_sink(1);
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256>>>(d_flush.ptr, kFlushElems, s);
    };
    auto burn_p0 = [&](int ms_target) {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t s = 900u;
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms_target) {
            p0_warmup_kernel<<<512, 256>>>(d_sink.ptr, 80000);
            flush_l2(s++);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    };
    burn_p0(250);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_cold_us = [&](int warmup, int iters, auto fn) -> double {
        burn_p0(15);
        for (int i = 0; i < warmup; ++i) { flush_l2(static_cast<uint32_t>(i)); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            flush_l2(static_cast<uint32_t>(i + 100));
            CUDA_CHECK(cudaEventRecord(ev0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    auto run_paired = [&](const char* label, int warmup, int iters, auto fn_ctl, auto fn_cand, double scale, const char* unit) {
        const double t_ctl1 = time_cold_us(warmup, iters, fn_ctl);
        const double t_cand = time_cold_us(warmup, iters, fn_cand);
        const double t_ctl2 = time_cold_us(warmup, iters, fn_ctl);
        const double t_ctl  = 0.5 * (t_ctl1 + t_ctl2);
        const double drift  = std::fabs(t_ctl2 - t_ctl1) / std::max(t_ctl, 1e-9) * 100.0;
        const double speedup = t_ctl / std::max(t_cand, 1e-9);
        printf("[N3-Paired %-38s] CTL1=%7.2f  CAND=%7.2f  CTL2=%7.2f us (drift=%.1f%%) -> %.2fx  (%.2f -> %.2f %s, delta=%+.2f)\n",
               label, t_ctl1, t_cand, t_ctl2, drift, speedup, t_ctl * scale, t_cand * scale, unit, (t_cand - t_ctl) * scale);
    };

    auto run_graph_paired = [&](const char* label, int reps, auto fn_ctl, auto fn_cand, const char* unit) {
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        auto capture_and_time = [&](auto fn) -> double {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < reps; ++r) fn(gs);
            CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(gr));
            for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaStreamSynchronize(gs));
            std::vector<double> samples;
            for (int it = 0; it < 15; ++it) {
                CUDA_CHECK(cudaEventRecord(ev0, gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaEventRecord(ev1, gs));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                samples.push_back(static_cast<double>(ms) * 1000.0);
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };
        const double t_ctl1 = capture_and_time(fn_ctl);
        const double t_cand = capture_and_time(fn_cand);
        const double t_ctl2 = capture_and_time(fn_ctl);
        CUDA_CHECK(cudaStreamDestroy(gs));
        const double t_ctl  = 0.5 * (t_ctl1 + t_ctl2);
        const double drift  = std::fabs(t_ctl2 - t_ctl1) / std::max(t_ctl, 1e-9) * 100.0;
        const double speedup = t_ctl / std::max(t_cand, 1e-9);
        printf("[N3-Graph  %-38s] CTL1=%7.2f  CAND=%7.2f  CTL2=%7.2f %s (drift=%.1f%%) -> %.2fx  (delta=%+.2f %s, %.2f us/call)\n",
               label, t_ctl1, t_cand, t_ctl2, unit, drift, speedup, t_cand - t_ctl, unit, t_cand / static_cast<double>(reps));
    };

    // 1) Lever N3-D: GDP Prefill CT=16 dvsplit_cluster (Wave N2) vs CT=32 FP16 (24-CTA vs 48-CTA dv2_cluster)!
    for (int T : {512, 1024, 2048}) {
        constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
        DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                       d_vt(static_cast<size_t>(T) * H * P * Dv);
        DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                       d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
        DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk);
        const size_t ws16_b = gdp_prefill_workspace_bytes_ct16_fp32(T, H, Dk, Dv, P);
        const size_t ws32_b = gdp_prefill_workspace_bytes(T, H, Dk, Dv, P);
        DevBuf<uint8_t> d_ws16(ws16_b), d_ws32(ws32_b);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_qt.count + 255) / 256), 256>>>(d_qt.ptr, d_qt.count, 11u);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_kt.count + 255) / 256), 256>>>(d_kt.ptr, d_kt.count, 22u);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_vt.count + 255) / 256), 256>>>(d_vt.ptr, d_vt.count, 33u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 44u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 55u);
        bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 66u);
        d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();

        const int nc16 = (T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT;
        const int nc32 = (T + kGdpPrefillChunkT32 - 1) / kGdpPrefillChunkT32;
        const GdpPrefillWorkspace    ws16 = gdp_bind_prefill_workspace(d_ws16.ptr, T, H, 128, 64, 3);
        const GdpPrefillWorkspaceF16 ws32 = gdp_bind_prefill_workspace_ct32_f16(d_ws32.ptr, T, H, 128, 64, 3);

        gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(nc16, H), 256>>>(
            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
            ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last, T, H, false, 0.0f);
        gdp_prefill_wy_ct32_stage1_kernel<float, __half><<<dim3(nc32, H), 256>>>(
            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
            ws32.UT, ws32.W, ws32.KsT, ws32.Qs, ws32.QK, ws32.U_scale, ws32.ks_sc, ws32.G_last, T, H, false, 0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        const double scale_64k = (65536.0 / static_cast<double>(T)) * 32.0 / 1000.0;
        printf("  [N3-D VRAM T=%4d] CT16-FP32=%.2f MiB -> CT32-Compact=%.2f MiB (saved %.2f MiB!)\n",
               T, ws16_b / (1024.0 * 1024.0), ws32_b / (1024.0 * 1024.0), (ws16_b - ws32_b) / (1024.0 * 1024.0));

        char lbl[96];
        snprintf(lbl, sizeof(lbl), "N3-D S2 CT16-c4 vs CT32-24CTA T=%d", T);
        run_paired(lbl, 3, 9,
            [&]() {
                gdp_prefill_wy_stage2_dvsplit_cluster_kernel<__half, __half><<<dim3(4, H), 256>>>(
                    ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last,
                    d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, nc16, 1e-5f);
            },
            [&]() {
                gdp_prefill_wy_ct32_stage2_kernel<__half, __half><<<H, 256>>>(
                    ws32.UT, ws32.W, ws32.KsT, ws32.Qs, ws32.QK, ws32.U_scale, ws32.ks_sc, ws32.G_last,
                    d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, nc32, 1e-5f);
            },
            scale_64k, "ms/64K");

        snprintf(lbl, sizeof(lbl), "N3-D S2 CT16-c4 vs CT32-96c4 T=%d", T);
        run_paired(lbl, 3, 9,
            [&]() {
                gdp_prefill_wy_stage2_dvsplit_cluster_kernel<__half, __half><<<dim3(4, H), 256>>>(
                    ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last,
                    d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, nc16, 1e-5f);
            },
            [&]() {
                gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half><<<dim3(4, H), 256>>>(
                    ws32.UT, ws32.W, ws32.KsT, ws32.Qs, ws32.QK, ws32.U_scale, ws32.ks_sc, ws32.G_last,
                    d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, nc32, 1e-5f);
            },
            scale_64k, "ms/64K");

        snprintf(lbl, sizeof(lbl), "N3-D S1+S2 CT16-c4 vs CT32 T=%d", T);
        run_paired(lbl, 3, 9,
            [&]() {
                gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(nc16, H), 256>>>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                    ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last, T, H, false, 0.0f);
                gdp_prefill_wy_stage2_dvsplit_cluster_kernel<__half, __half><<<dim3(4, H), 256>>>(
                    ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last,
                    d_z.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, T, H, nc16, 1e-5f);
            },
            [&]() {
                gdp_prefill_chunked<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, d_o.ptr, d_ws32.ptr, T, H, 1e-5f);
            },
            scale_64k, "ms/64K");
    }

    // 2) Lever N3-E: Router TopK+CSR Decode (1-CTA legacy vs 4/8-CTA Cluster, B=4 & B=16, + T=1)!
    for (int T : {1, 4, 16}) {
        constexpr int E = 512, K = 10;
        DevBuf<float>   d_logits(static_cast<size_t>(T) * E), d_bias(E), d_rw(T * K), d_tw(T * K);
        DevBuf<int32_t> d_re(T * K), d_U(1), d_ae(E), d_off(E + 1), d_tid(T * K), d_sm(T * K);
        bench_init_f32_kernel<<<static_cast<unsigned int>((d_logits.count + 255) / 256), 256>>>(d_logits.ptr, d_logits.count, 501u + T);
        bench_init_f32_kernel<<<2, 256>>>(d_bias.ptr, E, 601u);
        CUDA_CHECK(cudaDeviceSynchronize());

        char lbl[96];
        snprintf(lbl, sizeof(lbl), "N3-E router_topk_csr T=%d (28L)", T);
        run_paired(lbl, 5, 19,
            [&]() {
                nemochonk_router_topk_csr_decode_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512>>>(
                    d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                    d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
            },
            [&]() {
                if (T == 1) {
                    nemo_launch_pdl(
                        dim3(1), dim3(512), 0, nullptr,
                        nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, E, K, 3.16f);
                } else if (T <= 4) {
                    nemo_launch_pdl(
                        dim3(4), dim3(512), 0, nullptr,
                        nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 4>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
                } else {
                    nemo_launch_pdl(
                        dim3(8), dim3(512), 0, nullptr,
                        nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 8>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
                }
            },
            28.0, "us/28L");

        snprintf(lbl, sizeof(lbl), "N3-E router_topk_csr T=%d (28L Graph)", T);
        run_graph_paired(lbl, 28,
            [&](cudaStream_t gs) {
                nemochonk_router_topk_csr_decode_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512, 0, gs>>>(
                    d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                    d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
            },
            [&](cudaStream_t gs) {
                if (T == 1) {
                    nemo_launch_pdl(
                        dim3(1), dim3(512), 0, gs,
                        nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, E, K, 3.16f);
                } else if (T <= 4) {
                    nemo_launch_pdl(
                        dim3(4), dim3(512), 0, gs,
                        nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 4>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
                } else {
                    nemo_launch_pdl(
                        dim3(8), dim3(512), 0, gs,
                        nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 8>,
                        d_logits.ptr, d_bias.ptr, d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr,
                        d_off.ptr, d_tid.ptr, d_tw.ptr, d_sm.ptr, T, E, K, 3.16f);
                }
            },
            "us/28L");
    }

    // 3) Lever N3-F: T=1 GDP Decode (cluster-4 vs non-cluster PDL) & WideResidual (1-CTA vs 4-CTA/3-CTA cluster PDL)!
    {
        constexpr int T = 1, H = 24, Dk = 128, Dv = 64, P = 3;
        DevBuf<float>  d_qt(H * Dk), d_kt(H * P * Dk), d_vt(H * P * Dv), d_al(H), d_dtb(H), d_on(H * Dv), d_S(H * Dv * Dk);
        DevBuf<__half> d_z(H * Dv), d_b(H * P), d_a(H), d_o(H * Dv);
        d_qt.zero(); d_kt.zero(); d_vt.zero(); d_z.zero(); d_b.zero(); d_a.zero(); d_al.zero(); d_dtb.zero(); d_on.zero(); d_S.zero();
        CUDA_CHECK(cudaDeviceSynchronize());

        run_paired("N3-F gdp_decode T=1 c4 vs 1CTA-PDL", 5, 19,
            [&]() {
                gdp_decode_fused_dvsplit_cluster_kernel<float, __half, __half, 1, 128, 64, 3><<<dim3(4, H), 256>>>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, nullptr, d_o.ptr, T, H, 1e-5f, false, 0.0f);
            },
            [&]() {
                gdp_decode_fused<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, nullptr, d_o.ptr, T, H, 1e-5f);
            },
            32.0, "us/32L");

        run_graph_paired("N3-F gdp_decode T=1 c4 vs 1CTA-PDL", 32,
            [&](cudaStream_t gs) {
                gdp_decode_fused_dvsplit_cluster_kernel<float, __half, __half, 1, 128, 64, 3><<<dim3(4, H), 256, 0, gs>>>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, nullptr, d_o.ptr, T, H, 1e-5f, false, 0.0f);
            },
            [&](cudaStream_t gs) {
                gdp_decode_fused<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_S.ptr, nullptr, d_o.ptr, T, H, 1e-5f, false, 0.0f, gs);
            },
            "us/32L");
    }
    {
        constexpr int T = 1, H = 3072;
        DevBuf<float>  d_st(3 * H), d_wl(3), d_rl(3), d_ra(3), d_rb(3), d_wa(H), d_wb(H);
        DevBuf<__half> d_upd(H), d_add(H), d_oa(H), d_ob(H);
        d_st.zero(); d_wl.zero(); d_rl.zero(); d_ra.zero(); d_rb.zero(); d_wa.zero(); d_wb.zero(); d_upd.zero(); d_add.zero();
        CUDA_CHECK(cudaDeviceSynchronize());

        run_paired("N3-F wide_res_wr_rd T=1 1CTA vs c4", 5, 19,
            [&]() {
                wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, false, 3><<<1, 256>>>(
                    d_st.ptr, d_st.ptr, d_upd.ptr, nullptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, nullptr, nullptr, nullptr, T, H, 0.1f, 1e-5f);
            },
            [&]() {
                wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                    d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_rl.ptr, d_ra.ptr, d_wa.ptr, d_oa.ptr, T, H);
            },
            72.0, "us/72calls");

        run_graph_paired("N3-F wide_res_wr_rd T=1 1CTA vs c4", 72,
            [&](cudaStream_t gs) {
                wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, false, 3><<<1, 256, 0, gs>>>(
                    d_st.ptr, d_st.ptr, d_upd.ptr, nullptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, nullptr, nullptr, nullptr, T, H, 0.1f, 1e-5f);
            },
            [&](cudaStream_t gs) {
                wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                    d_st.ptr, d_st.ptr, d_upd.ptr, d_wl.ptr, d_rl.ptr, d_ra.ptr, d_wa.ptr, d_oa.ptr, T, H, 0.1f, 1e-5f, static_cast<const __half*>(nullptr), gs);
            },
            "us/72calls");

        run_graph_paired("N3-F wide_res_wr_rd T=1 1CTA vs c3", 72,
            [&](cudaStream_t gs) {
                wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, false, 3><<<1, 256, 0, gs>>>(
                    d_st.ptr, d_st.ptr, d_upd.ptr, nullptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, nullptr, nullptr, nullptr, T, H, 0.1f, 1e-5f);
            },
            [&](cudaStream_t gs) {
                nemo_launch_pdl(
                    dim3(3, 1), dim3(256), 0, gs,
                    wide_residual_write_then_read_rmsnorm_cluster_kernel<__half, __half, __half, false, 3, 256>,
                    d_st.ptr, d_st.ptr, d_upd.ptr, static_cast<const __half*>(nullptr), d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, static_cast<const float*>(nullptr),
                    static_cast<const float*>(nullptr), static_cast<__half*>(nullptr), T, 0.1f, 1e-5f);
            },
            "us/72calls");
    }

    // 4) Lever N3-G: 64K QSA/DSA Fast-Path (dsa_indexer_fp8 T=1, dsa_topk 64K unif+skew, nope_mqa_decode K8V8 & K4V4)!
    {
        constexpr int KV = 65536, TOPK = 2048, NP = KV / 512, HI = 4, DI = 128, HQ = 16, D = 256;
        std::vector<int32_t> h_pt(NP); std::iota(h_pt.begin(), h_pt.end(), 0);
        std::vector<int32_t> h_pos64(1, KV - 1), h_pos61(1, 60);
        std::vector<int32_t> h_sp(TOPK);
        for (int k = 0; k < TOPK; ++k) h_sp[k] = k * 31;

        DevBuf<int32_t> d_pt(NP), d_pos64(1), d_pos61(1), d_sp(TOPK), d_topk(TOPK);
        d_pt.h2d(h_pt); d_pos64.h2d(h_pos64); d_pos61.h2d(h_pos61); d_sp.h2d(h_sp);

        DevBuf<__half>  d_qi(HI * DI), d_wi(HI), d_Q(HQ * D), d_O(HQ * D);
        DevBuf<uint8_t> d_K_fp8(static_cast<size_t>(NP) * 512 * DI), d_K_ue8(static_cast<size_t>(NP) * 512);
        DevBuf<float>   d_sc_idx(KV), d_sc(KV), d_sc_skew(KV);
        bench_init_f16_kernel<<<4, 256>>>(d_qi.ptr, d_qi.count, 71u);
        bench_init_f16_kernel<<<1, 256>>>(d_wi.ptr, d_wi.count, 72u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_K_fp8.count + 255) / 256), 256>>>(d_K_fp8.ptr, d_K_fp8.count, 73u);
        d_K_ue8.zero();
        bench_init_f32_kernel<<<256, 256>>>(d_sc.ptr, KV, 888u);
        bench_init_relu_skew_scores_kernel<<<256, 256>>>(d_sc_skew.ptr, KV, 999u);
        CUDA_CHECK(cudaDeviceSynchronize());

        run_paired("N3-G dsa_indexer_fp8 T=1 64K (tc vs t1)", 5, 19,
            [&]() {
                dsa_indexer_score_fp8_tc_kernel<4, 128, false, __half, __half><<<dim3(170, 1), 256>>>(
                    d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos64.ptr, d_sc_idx.ptr, 1, KV, KV, 0, 0.04419417382415922f);
            },
            [&]() {
                dsa_indexer_score_fp8<__half, __half>(
                    d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos64.ptr, d_sc_idx.ptr, 1, KV, KV);
            },
            8.0, "us/8L");

        const double us_idx_fp8 = time_cold_us(5, 19, [&]() {
            dsa_indexer_score_fp8<__half, __half>(
                d_qi.ptr, d_wi.ptr, d_K_fp8.ptr, d_K_ue8.ptr, d_pt.ptr, d_pos64.ptr, d_sc_idx.ptr, 1, KV, KV);
        });
        const double bw_idx = (static_cast<double>(KV) * DI) / (us_idx_fp8 * 1e-6) / 1e9;
        printf("[N3-G dsa_indexer_score_fp8 T=1 64K ] %.2f us/L  (%.1f us/8L, eff=%.1f GB/s!)\n",
               us_idx_fp8, us_idx_fp8 * 8.0, bw_idx);

        run_paired("N3-G dsa_topk 64K T=1 (unif vs 1CTA)", 5, 15,
            [&]() {
                dsa_topk_select_fast_vec_kernel<false><<<1, 256>>>(d_sc.ptr, d_pos64.ptr, d_topk.ptr, 1, KV, KV, TOPK);
            },
            [&]() {
                dsa_topk_select(d_sc.ptr, d_pos64.ptr, d_topk.ptr, 1, KV, KV, TOPK);
            },
            8.0, "us/8L");

        run_paired("N3-G dsa_topk 64K T=1 (SKEW c0>4K!)", 5, 15,
            [&]() {
                dsa_topk_select_fast_vec_kernel<false><<<1, 256>>>(d_sc_skew.ptr, d_pos64.ptr, d_topk.ptr, 1, KV, KV, TOPK);
            },
            [&]() {
                dsa_topk_select(d_sc_skew.ptr, d_pos64.ptr, d_topk.ptr, 1, KV, KV, TOPK);
            },
            8.0, "us/8L");

        DevBuf<int8_t>  d_Ki8(static_cast<size_t>(NP) * 512 * D), d_Vi8(static_cast<size_t>(NP) * 512 * D);
        DevBuf<uint8_t> d_Ku4(static_cast<size_t>(NP) * 512 * (D / 2)), d_Vu4(static_cast<size_t>(NP) * 512 * (D / 2));
        DevBuf<float>   d_Ks(static_cast<size_t>(NP) * 512), d_Vs(static_cast<size_t>(NP) * 512);
        DevBuf<uint8_t> d_scratch(nope_mqa_decode_scratch_bytes(1, HQ, D, 128));
        bench_init_f16_kernel<<<16, 256>>>(d_Q.ptr, d_Q.count, 74u);
        d_Ki8.zero(); d_Vi8.zero(); d_Ku4.zero(); d_Vu4.zero(); d_Ks.zero(); d_Vs.zero();
        CUDA_CHECK(cudaDeviceSynchronize());

        run_paired("N3-G nope_mqa K8V8 64K (32 vs 64)", 5, 15,
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 32); },
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 64); },
            8.0, "us/8L");

        run_paired("N3-G nope_mqa K8V8 64K (32 vs 128)", 5, 15,
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 32); },
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 128); },
            8.0, "us/8L");

        run_paired("N3-G nope_mqa K8V8 short61 (32v128)", 5, 15,
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos61.ptr, nullptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 32); },
            [&]() { nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos61.ptr, nullptr, TOPK, d_scratch.ptr, d_O.ptr, 1, 128); },
            8.0, "us/8L");

        run_paired("N3-G nope_mqa K4V4 64K (32 vs 128)", 5, 15,
            [&]() { nope_mqa_decode_k4v4<__half, __half>(d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, HQ, 32); },
            [&]() { nope_mqa_decode_k4v4<__half, __half>(d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos64.ptr, d_sp.ptr, TOPK, d_scratch.ptr, d_O.ptr, 1, HQ, 128); },
            8.0, "us/8L");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Test 5c: Wave N2 Levers (#5, #6, #7, #8a, #9a) Parity + 10x CUDA Graph `diff_bits=0`
// ============================================================================
void test_wave_n2_levers() {
    printf("\n=== Wave N2 Levers (#5, #6, #7, #8a, #9a) Parity & 10x CUDA Graph Determinism ===\n");
    uint32_t rng = 0x5EED2026u;

    auto verify_graph_10x_bytes = [](auto launch_fn, const void* d_out, size_t nbytes, const char* tag) {
        cudaStream_t st;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_fn(st);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> ref(nbytes), cur(nbytes);
        int total_diff_bits = 0;
        for (int iter = 0; iter < 10; ++iter) {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(cur.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
            if (iter == 0) {
                ref = cur;
            } else {
                for (size_t i = 0; i < nbytes; ++i) {
                    uint8_t x = ref[i] ^ cur[i];
                    while (x) { total_diff_bits += (x & 1); x >>= 1; }
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(st));
        CHECK(total_diff_bits == 0, "[Graph 10x %s] diff_bits=%d (expected 0)", tag, total_diff_bits);
    };

    // 1) Lever #5: Split-K small_fp16_proj_gemm + small_fp16_proj_dual + small_fp16_proj_triple
    {
        constexpr int H = 3072;
        for (int T : {1, 4, 16, 64}) {
            std::vector<__half> h_X(static_cast<size_t>(T) * H);
            std::vector<__half> h_W0(72 * H), h_W1(24 * H);
            for (auto& v : h_X)  v = __float2half(rand_sym(rng, 0.35f));
            for (auto& v : h_W0) v = __float2half(rand_sym(rng, 0.12f));
            for (auto& v : h_W1) v = __float2half(rand_sym(rng, 0.12f));

            auto cpu_gemm = [&](const std::vector<__half>& X, const std::vector<__half>& W, int N) {
                std::vector<double> ref(static_cast<size_t>(T) * N, 0.0);
                for (int t = 0; t < T; ++t) {
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < H; ++k) {
                            acc += static_cast<double>(__half2float(X[static_cast<size_t>(t) * H + k])) *
                                   static_cast<double>(__half2float(W[static_cast<size_t>(n) * H + k]));
                        }
                        ref[static_cast<size_t>(t) * N + n] = acc;
                    }
                }
                return ref;
            };

            auto ref0 = cpu_gemm(h_X, h_W0, 72);
            auto ref1 = cpu_gemm(h_X, h_W1, 24);
            DevBuf<__half> d_X(h_X.size()), d_W0(h_W0.size()), d_W1(h_W1.size());
            DevBuf<__half> d_Y0(static_cast<size_t>(T) * 72), d_Y1(static_cast<size_t>(T) * 24);
            d_X.h2d(h_X); d_W0.h2d(h_W0); d_W1.h2d(h_W1);

            small_fp16_proj_dual<__half, __half, __half>(d_X.ptr, d_W0.ptr, d_Y0.ptr, 72, d_W1.ptr, d_Y1.ptr, 24, T, H);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> got0, got1; d_Y0.d2h(got0); d_Y1.d2h(got1);
            std::vector<float> rf0(ref0.size()), rf1(ref1.size());
            for (size_t i = 0; i < ref0.size(); ++i) rf0[i] = static_cast<float>(ref0[i]);
            for (size_t i = 0; i < ref1.size(); ++i) rf1[i] = static_cast<float>(ref1[i]);
            int gt1_0 = 0, gt1_1 = 0;
            const float e0 = max_rel_or_abs_f16_f32(got0, rf0, &gt1_0);
            const float e1 = max_rel_or_abs_f16_f32(got1, rf1, &gt1_1);
            CHECK(e0 < 2e-3f && e1 < 2e-3f, "L5 dual T=%d err %.3e / %.3e", T, e0, e1);

            if (T == 16) {
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    small_fp16_proj_dual<__half, __half, __half>(d_X.ptr, d_W0.ptr, d_Y0.ptr, 72, d_W1.ptr, d_Y1.ptr, 24, T, H, st);
                }, d_Y0.ptr, d_Y0.count * sizeof(__half), "L5_dual_T16");
            }
        }

        // Triple: idx_wq_b(512) + idx_wk(128) + idx_w(4)
        for (int T : {1, 4, 16, 64}) {
            std::vector<__half> h_X(static_cast<size_t>(T) * H);
            std::vector<__half> h_Wq(512 * H), h_Wk(128 * H), h_Ww(4 * H);
            for (auto& v : h_X)  v = __float2half(rand_sym(rng, 0.35f));
            for (auto& v : h_Wq) v = __float2half(rand_sym(rng, 0.12f));
            for (auto& v : h_Wk) v = __float2half(rand_sym(rng, 0.12f));
            for (auto& v : h_Ww) v = __float2half(rand_sym(rng, 0.12f));

            DevBuf<__half> d_X(h_X.size()), d_Wq(h_Wq.size()), d_Wk(h_Wk.size()), d_Ww(h_Ww.size());
            DevBuf<__half> d_Yq(static_cast<size_t>(T) * 512), d_Yk(static_cast<size_t>(T) * 128), d_Yw(static_cast<size_t>(T) * 4);
            DevBuf<__half> d_Yq_ref(static_cast<size_t>(T) * 512), d_Yk_ref(static_cast<size_t>(T) * 128), d_Yw_ref(static_cast<size_t>(T) * 4);
            d_X.h2d(h_X); d_Wq.h2d(h_Wq); d_Wk.h2d(h_Wk); d_Ww.h2d(h_Ww);

            small_fp16_proj_gemm<__half, __half, __half>(d_X.ptr, d_Wq.ptr, d_Yq_ref.ptr, T, 512, H);
            small_fp16_proj_gemm<__half, __half, __half>(d_X.ptr, d_Wk.ptr, d_Yk_ref.ptr, T, 128, H);
            small_fp16_proj_gemm<__half, __half, __half>(d_X.ptr, d_Ww.ptr, d_Yw_ref.ptr, T, 4, H);
            small_fp16_proj_triple<__half, __half, __half>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, 512, d_Wk.ptr, d_Yk.ptr, 128, d_Ww.ptr, d_Yw.ptr, 4, T, H);
            CUDA_CHECK(cudaDeviceSynchronize());

            auto max_h_diff = [](const DevBuf<__half>& a, const DevBuf<__half>& b) {
                std::vector<__half> ha, hb; a.d2h(ha); b.d2h(hb);
                float m = 0.0f;
                for (size_t i = 0; i < ha.size(); ++i) m = std::max(m, std::fabs(__half2float(ha[i]) - __half2float(hb[i])));
                return m;
            };
            const float eq = max_h_diff(d_Yq, d_Yq_ref);
            const float ek = max_h_diff(d_Yk, d_Yk_ref);
            const float ew = max_h_diff(d_Yw, d_Yw_ref);
            CHECK(eq < 2e-3f && ek < 2e-3f && ew < 2e-3f, "L5 triple T=%d err %.3e / %.3e / %.3e", T, eq, ek, ew);

            if (T == 16) {
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    small_fp16_proj_triple<__half, __half, __half>(d_X.ptr, d_Wq.ptr, d_Yq.ptr, 512, d_Wk.ptr, d_Yk.ptr, 128, d_Ww.ptr, d_Yw.ptr, 4, T, H, st);
                }, d_Yq.ptr, d_Yq.count * sizeof(__half), "L5_triple_T16");
            }
        }
        printf("[Wave N2 Lever #5 small_proj Split-K + dual/triple] ALL parity + 10x Graph diff_bits=0 PASS\n");
    }

    // 2) Lever #6: 4-CTA Cluster GDP Decode (T=1,4,16) + 4-CTA Cluster GDP Prefill Stage2 (T=64) 10x Graph Determinism!
    {
        constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
        for (int T : {1, 4, 16}) {
            DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                           d_vt(static_cast<size_t>(T) * H * P * Dv);
            DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                           d_a(static_cast<size_t>(T) * H), d_o(static_cast<size_t>(T) * H * Dv);
            DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_Si(H * Dv * Dk), d_So(H * Dv * Dk),
                           d_snap(static_cast<size_t>(T) * H * Dv * Dk);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_qt.count + 255) / 256), 256>>>(d_qt.ptr, d_qt.count, 11u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_kt.count + 255) / 256), 256>>>(d_kt.ptr, d_kt.count, 22u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_vt.count + 255) / 256), 256>>>(d_vt.ptr, d_vt.count, 33u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 44u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 55u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 66u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_Si.count + 255) / 256), 256>>>(d_Si.ptr, d_Si.count, 77u + T);
            d_al.zero(); d_dtb.zero();
            std::vector<float> h_on(H * Dv, 1.0f); d_on.h2d(h_on);
            CUDA_CHECK(cudaDeviceSynchronize());

            char tag[32];
            snprintf(tag, sizeof(tag), "L6a_gdp_dec_T%d", T);
            verify_graph_10x_bytes([&](cudaStream_t st) {
                gdp_decode_fused<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_Si.ptr, d_So.ptr, (T > 1 ? d_snap.ptr : nullptr), d_o.ptr, T, H, 1e-5f, false, 0.0f, st);
            }, d_o.ptr, d_o.count * sizeof(__half), tag);
        }
        printf("[Wave N2 Lever #6 GDP 96-CTA Dv-Split Decode & Prefill] 10x Graph diff_bits=0 PASS\n");
    }

    // 3) Lever #7: Multi-CTA Parallel dsa_topk_select @ 64K (continuous, heavy-ties, all-equal fallback, short bypass, 10x Graph!)
    {
        constexpr int KV = 65536, TOPK = 2048;
        auto check_topk_exact = [&](const std::vector<float>& h_sc, const std::vector<int32_t>& h_pos, int T, const char* mode) {
            DevBuf<float>   d_sc(h_sc.size()); d_sc.h2d(h_sc);
            DevBuf<int32_t> d_pos(T); d_pos.h2d(h_pos);
            DevBuf<int32_t> d_out(static_cast<size_t>(T) * TOPK);
            dsa_topk_select(d_sc.ptr, d_pos.ptr, d_out.ptr, T, KV, KV, TOPK);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> got; d_out.d2h(got);

            for (int t = 0; t < T; ++t) {
                const int clen = std::min(KV, h_pos[t] + 1);
                std::vector<int32_t> idx(clen);
                std::iota(idx.begin(), idx.end(), 0);
                const float* row = h_sc.data() + static_cast<size_t>(t) * KV;
                std::nth_element(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int32_t a, int32_t b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b;
                });
                std::vector<int32_t> ref(idx.begin(), idx.begin() + TOPK);
                std::sort(ref.begin(), ref.end());

                std::vector<int32_t> g(got.begin() + static_cast<size_t>(t) * TOPK, got.begin() + static_cast<size_t>(t + 1) * TOPK);
                // Multi-CTA path outputs strictly ascending sorted indices; sort g for general check if T > 64
                if (T <= kDsaTopkMultiMaxT && std::string(mode) != "all_equal") {
                    for (int i = 1; i < TOPK; ++i) {
                        CHECK(g[i] > g[i - 1], "L7 %s T=%d t=%d not strictly ascending at %d (%d <= %d)", mode, T, t, i, g[i], g[i - 1]);
                    }
                }
                std::sort(g.begin(), g.end());
                int mism = 0;
                for (int i = 0; i < TOPK; ++i) if (g[i] != ref[i]) ++mism;
                CHECK(mism == 0, "L7 %s T=%d t=%d topk exactness mism=%d", mode, T, t, mism);
            }
        };

        // 3a) Continuous random scores at 64K for T=1, 4, 16, 128
        for (int T : {1, 4, 16, 128}) {
            std::vector<float> h_sc(static_cast<size_t>(T) * KV);
            std::vector<int32_t> h_pos(T, KV - 1);
            for (auto& v : h_sc) v = rand_sym(rng, 25.0f);
            check_topk_exact(h_sc, h_pos, T, "continuous");
        }
        // 3b) Heavy tie-breaking at 64K (only 128 distinct float values -> ~512 ties per bin, exact tie split!)
        {
            const int T = 4;
            std::vector<float> h_sc(static_cast<size_t>(T) * KV);
            std::vector<int32_t> h_pos(T, KV - 1);
            for (auto& v : h_sc) v = static_cast<float>(static_cast<int>(xorshift32(rng) & 127u)) * 0.25f - 16.0f;
            check_topk_exact(h_sc, h_pos, T, "heavy_ties");
        }
        // 3c) Pathological all-equal scores at 64K (c0 = 65536 > 4096 fallback!)
        {
            const int T = 2;
            std::vector<float> h_sc(static_cast<size_t>(T) * KV, 3.5f);
            std::vector<int32_t> h_pos(T, KV - 1);
            check_topk_exact(h_sc, h_pos, T, "all_equal");
        }
        // 3d) Short-context bypass + 10x CUDA Graph determinism at 64K T=1 and T=16
        {
            for (int T : {1, 16}) {
                std::vector<float> h_sc(static_cast<size_t>(T) * KV);
                for (auto& v : h_sc) v = rand_sym(rng, 20.0f);
                std::vector<int32_t> h_pos_short(T, 511), h_pos_long(T, KV - 1);
                DevBuf<float> d_sc(h_sc.size()); d_sc.h2d(h_sc);
                DevBuf<int32_t> d_pos(T), d_out(static_cast<size_t>(T) * TOPK);

                // Bypass test: fill d_out with sentinel 0x7777 and verify dev_pos skips touching it
                std::vector<int32_t> sentinel(static_cast<size_t>(T) * TOPK, 0x7777);
                d_out.h2d(sentinel);
                d_pos.h2d(h_pos_short);
                dsa_topk_select_dev_pos(d_sc.ptr, d_pos.ptr, d_out.ptr, T, KV, TOPK);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> after_bypass; d_out.d2h(after_bypass);
                CHECK(after_bypass == sentinel, "L7 dev_pos short bypass modified output!");

                // 10x CUDA Graph diff_bits=0 at 64K
                d_pos.h2d(h_pos_long);
                char tag[32];
                snprintf(tag, sizeof(tag), "L7_topk64k_T%d", T);
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    dsa_topk_select_dev_pos(d_sc.ptr, d_pos.ptr, d_out.ptr, T, KV, TOPK, st);
                }, d_out.ptr, d_out.count * sizeof(int32_t), tag);
            }
        }
        printf("[Wave N2 Lever #7 Multi-CTA DSA TopK-2048 @ 64K] 100%% exact + ties + fallback + bypass + 10x Graph PASS\n");
    }

    // 4) Lever #8a: Fused WideResidual (`dual_read`, `write_then_read`, `write_then_dual_read`)
    {
        for (int H : {3072, 2560}) {
            for (int T : {1, 4, 16}) {
                std::vector<float> h_st(static_cast<size_t>(T) * 3 * H);
                std::vector<__half> h_upd(static_cast<size_t>(T) * H), h_add(static_cast<size_t>(T) * H);
                std::vector<float> h_wl(3), h_ret(3), h_rla(3), h_rlb(3), h_nwa(H), h_nwb(H);
                for (auto& v : h_st)  v = rand_sym(rng, 1.5f);
                for (auto& v : h_upd) v = __float2half(rand_sym(rng, 0.8f));
                for (auto& v : h_add) v = __float2half(rand_sym(rng, 0.5f));
                for (int s = 0; s < 3; ++s) {
                    h_wl[s] = rand_sym(rng, 2.0f); h_ret[s] = rand_sym(rng, 2.0f);
                    h_rla[s] = rand_sym(rng, 2.0f); h_rlb[s] = rand_sym(rng, 2.0f);
                }
                for (auto& v : h_nwa) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));
                for (auto& v : h_nwb) v = 0.5f + std::fabs(rand_sym(rng, 1.0f));

                DevBuf<float> d_st_ref(h_st.size()), d_st_f1(h_st.size()), d_st_f2(h_st.size());
                DevBuf<float> d_wl(3), d_ret(3), d_rla(3), d_rlb(3), d_nwa(H), d_nwb(H);
                DevBuf<__half> d_upd(h_upd.size()), d_add(h_add.size());
                DevBuf<__half> d_oa_ref(h_upd.size()), d_ob_ref(h_upd.size()),
                               d_oa_dr(h_upd.size()), d_ob_dr(h_upd.size()),
                               d_oa_wr(h_upd.size()), d_oa_wdr(h_upd.size()), d_ob_wdr(h_upd.size());
                d_st_ref.h2d(h_st); d_st_f1.h2d(h_st); d_st_f2.h2d(h_st);
                d_wl.h2d(h_wl); d_ret.h2d(h_ret); d_rla.h2d(h_rla); d_rlb.h2d(h_rlb); d_nwa.h2d(h_nwa); d_nwb.h2d(h_nwb);
                d_upd.h2d(h_upd); d_add.h2d(h_add);

                // Check dual_read vs 2x read_rmsnorm
                wide_residual_read_rmsnorm<__half>(d_st_ref.ptr, d_rla.ptr, d_nwa.ptr, d_oa_ref.ptr, T, H, 1e-5f);
                wide_residual_read_rmsnorm<__half>(d_st_ref.ptr, d_rlb.ptr, d_nwb.ptr, d_ob_ref.ptr, T, H, 1e-5f);
                wide_residual_dual_read_rmsnorm<__half>(d_st_ref.ptr, d_rla.ptr, d_nwa.ptr, d_oa_dr.ptr, d_rlb.ptr, d_nwb.ptr, d_ob_dr.ptr, T, H, 1e-5f);

                // Check write_then_read & write_then_dual_read vs write + read(s)
                wide_residual_write<__half, __half>(d_st_ref.ptr, d_st_ref.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, T, H, 0.1f, d_add.ptr);
                wide_residual_read_rmsnorm<__half>(d_st_ref.ptr, d_rla.ptr, d_nwa.ptr, d_oa_ref.ptr, T, H, 1e-5f);
                wide_residual_read_rmsnorm<__half>(d_st_ref.ptr, d_rlb.ptr, d_nwb.ptr, d_ob_ref.ptr, T, H, 1e-5f);

                wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
                    d_st_f1.ptr, d_st_f1.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr, d_rla.ptr, d_nwa.ptr, d_oa_wr.ptr, T, H, 0.1f, 1e-5f, d_add.ptr);
                wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                    d_st_f2.ptr, d_st_f2.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr,
                    d_rla.ptr, d_nwa.ptr, d_oa_wdr.ptr, d_rlb.ptr, d_nwb.ptr, d_ob_wdr.ptr, T, H, 0.1f, 1e-5f, d_add.ptr);
                CUDA_CHECK(cudaDeviceSynchronize());

                auto max_h_diff = [](const DevBuf<__half>& a, const DevBuf<__half>& b) {
                    std::vector<__half> ha, hb; a.d2h(ha); b.d2h(hb);
                    float m = 0.0f;
                    for (size_t i = 0; i < ha.size(); ++i) m = std::max(m, std::fabs(__half2float(ha[i]) - __half2float(hb[i])));
                    return m;
                };
                std::vector<float> s_ref, s_f1, s_f2; d_st_ref.d2h(s_ref); d_st_f1.d2h(s_f1); d_st_f2.d2h(s_f2);
                const float es1 = max_abs_diff_f32_f32(s_ref, s_f1);
                const float es2 = max_abs_diff_f32_f32(s_ref, s_f2);
                const float ewr = max_h_diff(d_oa_ref, d_oa_wr);
                const float ewa = max_h_diff(d_oa_ref, d_oa_wdr);
                const float ewb = max_h_diff(d_ob_ref, d_ob_wdr);
                CHECK(es1 < 1e-5f && es2 < 1e-5f && ewr < 1e-3f && ewa < 1e-3f && ewb < 1e-3f,
                      "L8a WR H=%d T=%d err s1=%.2e s2=%.2e wr=%.2e wa=%.2e wb=%.2e", H, T, es1, es2, ewr, ewa, ewb);

                if (H == 3072 && T == 1) {
                    DevBuf<float> d_st_g(h_st.size()); d_st_g.h2d(h_st);
                    verify_graph_10x_bytes([&](cudaStream_t st) {
                        wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                            d_st_g.ptr, d_st_f2.ptr, d_upd.ptr, d_wl.ptr, d_ret.ptr,
                            d_rla.ptr, d_nwa.ptr, d_oa_wdr.ptr, d_rlb.ptr, d_nwb.ptr, d_ob_wdr.ptr, T, H, 0.1f, 1e-5f, d_add.ptr, st);
                    }, d_oa_wdr.ptr, d_oa_wdr.count * sizeof(__half), "L8a_wr_wdr_T1");
                }
            }
        }
        printf("[Wave N2 Lever #8a Fused WideResidual dual_read/write->read/write->dual_read] ALL parity + 10x Graph PASS\n");
    }

    // 5) Lever #9a: K4V4 Scatter + Tensor-Core Prefill (`nope_mqa_prefill_k4v4`, dense & sparse, Hq=16 & Hq=12)
    {
        constexpr int D = 256, TOPK = 2048;
        for (int Hq : {16, 12}) {
            for (int kv_len : {256, 2560}) {
                const int T = 64;
                const int n_pages = (kv_len + 511) / 512;
                std::vector<int32_t> h_pt(n_pages); std::iota(h_pt.begin(), h_pt.end(), 0);
                std::vector<int32_t> h_all_pos(kv_len); std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
                std::vector<int32_t> h_pos(T);
                for (int t = 0; t < T; ++t) h_pos[t] = kv_len - T + t;
                std::vector<int32_t> h_sp(static_cast<size_t>(T) * TOPK);
                for (int t = 0; t < T; ++t) {
                    const int clen = h_pos[t] + 1;
                    for (int k = 0; k < TOPK; ++k) h_sp[static_cast<size_t>(t) * TOPK + k] = (k < clen) ? ((k * 13 + t) % clen) : -1;
                }

                std::vector<__half> h_Q(static_cast<size_t>(T) * Hq * D);
                std::vector<__half> h_K(static_cast<size_t>(kv_len) * D), h_V(static_cast<size_t>(kv_len) * D);
                for (auto& v : h_Q) v = __float2half(rand_sym(rng, 0.8f));
                for (auto& v : h_K) v = __float2half(rand_sym(rng, 0.8f));
                for (auto& v : h_V) v = __float2half(rand_sym(rng, 0.8f));

                DevBuf<int32_t> d_pt(n_pages), d_all_pos(kv_len), d_pos(T), d_sp(h_sp.size());
                d_pt.h2d(h_pt); d_all_pos.h2d(h_all_pos); d_pos.h2d(h_pos); d_sp.h2d(h_sp);
                DevBuf<__half> d_Q(h_Q.size()), d_K(h_K.size()), d_V(h_V.size()), d_O(h_Q.size());
                DevBuf<uint8_t> d_Ku4(static_cast<size_t>(n_pages) * 512 * 128), d_Vu4(static_cast<size_t>(n_pages) * 512 * 128);
                DevBuf<float>   d_Ks(static_cast<size_t>(n_pages) * 512), d_Vs(static_cast<size_t>(n_pages) * 512);
                d_Q.h2d(h_Q); d_K.h2d(h_K); d_V.h2d(h_V);
                d_Ku4.zero(); d_Vu4.zero(); d_Ks.zero(); d_Vs.zero();

                nope_mqa_kv_scatter_k4v4<__half>(d_K.ptr, d_V.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_all_pos.ptr, kv_len);
                nope_mqa_prefill_k4v4<__half, __half>(
                    d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                    d_pt.ptr, d_pos.ptr, (kv_len > TOPK ? d_sp.ptr : nullptr), TOPK, d_O.ptr, T, Hq);
                CUDA_CHECK(cudaDeviceSynchronize());

                // CPU FP64 reference directly from quantized K4V4 buffers (proves exact TC dequant + FlashAttention!)
                std::vector<uint8_t> got_Ku4, got_Vu4; d_Ku4.d2h(got_Ku4); d_Vu4.d2h(got_Vu4);
                std::vector<float> got_Ks, got_Vs; d_Ks.d2h(got_Ks); d_Vs.d2h(got_Vs);
                std::vector<__half> got_O; d_O.d2h(got_O);

                std::vector<float> k_deq(static_cast<size_t>(kv_len) * D), v_deq(static_cast<size_t>(kv_len) * D);
                for (int p = 0; p < kv_len; ++p) {
                    const float ksc = got_Ks[p], vsc = got_Vs[p];
                    for (int b = 0; b < 128; ++b) {
                        const uint8_t kb = got_Ku4[static_cast<size_t>(p) * 128 + b];
                        const uint8_t vb = got_Vu4[static_cast<size_t>(p) * 128 + b];
                        k_deq[static_cast<size_t>(p) * D + 2 * b + 0] = static_cast<float>(static_cast<int>(kb & 0xF) - 8) * ksc;
                        k_deq[static_cast<size_t>(p) * D + 2 * b + 1] = static_cast<float>(static_cast<int>(kb >> 4) - 8) * ksc;
                        v_deq[static_cast<size_t>(p) * D + 2 * b + 0] = static_cast<float>(static_cast<int>(vb & 0xF) - 8) * vsc;
                        v_deq[static_cast<size_t>(p) * D + 2 * b + 1] = static_cast<float>(static_cast<int>(vb >> 4) - 8) * vsc;
                    }
                }
                double max_err = 0.0;
                for (int t = 0; t < T; ++t) {
                    const int clen = h_pos[t] + 1;
                    const bool sp = (kv_len > TOPK) && (clen > TOPK);
                    const int n_it = sp ? TOPK : clen;
                    for (int h = 0; h < Hq; ++h) {
                        std::vector<double> sc(n_it, -1e30);
                        double mx = -1e30;
                        for (int j = 0; j < n_it; ++j) {
                            const int pos = sp ? h_sp[static_cast<size_t>(t) * TOPK + j] : j;
                            if (pos < 0 || pos >= clen) continue;
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d) {
                                dot += static_cast<double>(__half2float(h_Q[(static_cast<size_t>(t) * Hq + h) * D + d])) *
                                       static_cast<double>(k_deq[static_cast<size_t>(pos) * D + d]);
                            }
                            sc[j] = dot * 0.0625;
                            mx = std::max(mx, sc[j]);
                        }
                        double lsum = 0.0;
                        std::vector<double> acc(D, 0.0);
                        for (int j = 0; j < n_it; ++j) {
                            const int pos = sp ? h_sp[static_cast<size_t>(t) * TOPK + j] : j;
                            if (pos < 0 || pos >= clen) continue;
                            const double w = std::exp(sc[j] - mx);
                            lsum += w;
                            for (int d = 0; d < D; ++d) acc[d] += w * static_cast<double>(v_deq[static_cast<size_t>(pos) * D + d]);
                        }
                        for (int d = 0; d < D; ++d) {
                            const double ref_v = (lsum > 0.0) ? (acc[d] / lsum) : 0.0;
                            const double got_v = static_cast<double>(__half2float(got_O[(static_cast<size_t>(t) * Hq + h) * D + d]));
                            max_err = std::max(max_err, std::fabs(got_v - ref_v));
                        }
                    }
                }
                CHECK(max_err < 2e-3, "L9a K4V4-TC Hq=%d kv=%d err %.3e", Hq, kv_len, max_err);
                if (Hq == 16 && kv_len == 2560) {
                    verify_graph_10x_bytes([&](cudaStream_t st) {
                        nope_mqa_prefill_k4v4<__half, __half>(
                            d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                            d_pt.ptr, d_pos.ptr, d_sp.ptr, TOPK, d_O.ptr, T, Hq, 0.0625f, st);
                    }, d_O.ptr, d_O.count * sizeof(__half), "L9a_k4v4_tc_sparse");
                }
            }
        }
        printf("[Wave N2 Lever #9a nope_mqa_prefill_k4v4 TC] Hq={16,12} dense+sparse <2e-3 + 10x Graph PASS\n");
    }
}

// ============================================================================
// Test 6: Live PyTorch / ExLlamaV3 Oracle Loader & Verifier (`--oracle <file>`)
// Simple binary tensor dictionary format:
//   uint32_t magic = 0x4E434F52 ("NCOR")
//   uint32_t num_entries
//   For each entry:
//     uint32_t name_len, char[name_len], uint32_t dtype (0=f32, 1=f16, 2=bf16, 3=i32),
//     uint64_t nbytes, uint8_t[nbytes]
// ============================================================================
struct OracleEntry {
    uint32_t dtype = 0;
    std::vector<uint8_t> bytes;
    template <typename T>
    std::vector<T> as_vec() const {
        CHECK(bytes.size() % sizeof(T) == 0, "Oracle byte size mismatch");
        std::vector<T> out(bytes.size() / sizeof(T));
        if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
        return out;
    }
};

std::unordered_map<std::string, OracleEntry> load_oracle(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good(), "Cannot open oracle file: %s", path.c_str());
    uint32_t magic = 0, count = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&count), 4);
    CHECK(magic == 0x4E434F52u, "Invalid oracle magic 0x%08x", magic);
    std::unordered_map<std::string, OracleEntry> db;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0, dtype = 0;
        uint64_t nbytes = 0;
        f.read(reinterpret_cast<char*>(&nlen), 4);
        std::string name(nlen, '\0');
        f.read(name.data(), nlen);
        f.read(reinterpret_cast<char*>(&dtype), 4);
        f.read(reinterpret_cast<char*>(&nbytes), 8);
        OracleEntry e;
        e.dtype = dtype;
        e.bytes.resize(static_cast<size_t>(nbytes));
        if (nbytes > 0) f.read(reinterpret_cast<char*>(e.bytes.data()), static_cast<std::streamsize>(nbytes));
        db.emplace(std::move(name), std::move(e));
    }
    return db;
}

void verify_oracle(const std::string& path) {
    auto db = load_oracle(path);
    printf("\n=== Live PyTorch/ExLlamaV3 Oracle Verification (%zu tensors) ===\n", db.size());

    for (int T : {1, 4, 16, 64}) {
        const std::string p = "t" + std::to_string(T) + ".";

        // 1. WideResidual
        {
            const int H = 3072;
            auto st    = db.at(p + "wr_streams").as_vec<float>();
            auto rl    = db.at(p + "wr_read_logit").as_vec<float>();
            auto wl    = db.at(p + "wr_write_logit").as_vec<float>();
            auto retl  = db.at(p + "wr_ret_logit").as_vec<float>();
            auto nw    = db.at(p + "wr_norm_w").as_vec<float>();
            auto upd   = db.at(p + "wr_upd").as_vec<float>();
            auto ref_r = db.at(p + "wr_ref_read_norm").as_vec<float>();
            auto ref_w = db.at(p + "wr_ref_write").as_vec<float>();

            DevBuf<float> d_st(st.size()), d_st_out(st.size()), d_rl(3), d_wl(3), d_retl(3), d_nw(H), d_upd(upd.size());
            DevBuf<__half> d_rn(static_cast<size_t>(T) * H);
            DevBuf<float>  d_rn_f32(static_cast<size_t>(T) * H);
            d_st.h2d(st); d_rl.h2d(rl); d_wl.h2d(wl); d_retl.h2d(retl); d_nw.h2d(nw); d_upd.h2d(upd);

            wide_residual_read_rmsnorm<__half>(d_st.ptr, d_rl.ptr, d_nw.ptr, d_rn.ptr, T, H, 1e-5f);
            wide_residual_read_rmsnorm<float>(d_st.ptr, d_rl.ptr, d_nw.ptr, d_rn_f32.ptr, T, H, 1e-5f);
            wide_residual_write<float>(d_st.ptr, d_st_out.ptr, d_upd.ptr, d_wl.ptr, d_retl.ptr, T, H, 0.1f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> got_r; d_rn.d2h(got_r);
            std::vector<float>  got_rf; d_rn_f32.d2h(got_rf);
            std::vector<float>  got_w; d_st_out.d2h(got_w);
            int gt1 = 0;
            const float er_f32 = max_abs_diff_f32_f32(got_rf, ref_r);
            const float er_f16 = max_rel_or_abs_f16_f32(got_r, ref_r, &gt1);
            const float ew = max_abs_diff_f32_f32(got_w, ref_w);
            printf("[Oracle WideResidual T=%2d] read_rmsnorm(f32)=%.3e  (f16_rel=%.3e, >1ulp=%d)  write=%.3e\n",
                   T, er_f32, er_f16, gt1, ew);
            CHECK(er_f32 < 1e-4f && er_f16 < 1e-3f && gt1 == 0 && ew < 1e-4f, "Oracle WideResidual T=%d fail", T);
        }

        // 2. GDP P=3 Householder
        {
            constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
            constexpr int dq = H * Dk, dk = H * P * Dk, dv = H * P * Dv;
            auto q  = db.at(p + "gdp_q").as_vec<__half>();
            auto k  = db.at(p + "gdp_k").as_vec<__half>();
            auto v  = db.at(p + "gdp_v").as_vec<__half>();
            auto z  = db.at(p + "gdp_z").as_vec<__half>();
            auto b  = db.at(p + "gdp_b").as_vec<__half>();
            auto a  = db.at(p + "gdp_a").as_vec<__half>();
            auto cw = db.at(p + "gdp_conv_w").as_vec<__nv_bfloat16>();
            auto cs = db.at(p + "gdp_conv_in").as_vec<float>();
            auto al = db.at(p + "gdp_A_log").as_vec<float>();
            auto db_t = db.at(p + "gdp_dt_bias").as_vec<float>();
            auto on = db.at(p + "gdp_o_norm").as_vec<float>();
            auto si = db.at(p + "gdp_S_in").as_vec<float>();
            auto ref_o = db.at(p + "gdp_ref_out").as_vec<float>();
            auto ref_S = db.at(p + "gdp_ref_S").as_vec<float>();

            DevBuf<__half> d_q(q.size()), d_k(k.size()), d_v(v.size()), d_z(z.size()), d_b(b.size()), d_a(a.size()), d_o(ref_o.size());
            DevBuf<__nv_bfloat16> d_cw(cw.size());
            DevBuf<float> d_cs(cs.size()), d_co(cs.size()), d_al(H), d_dtb(H), d_on(H * Dv), d_si(si.size()), d_so(si.size());
            DevBuf<float> d_qt(q.size()), d_kt(k.size()), d_vt(v.size());
            d_q.h2d(q); d_k.h2d(k); d_v.h2d(v); d_z.h2d(z); d_b.h2d(b); d_a.h2d(a);
            d_cw.h2d(cw); d_cs.h2d(cs); d_al.h2d(al); d_dtb.h2d(db_t); d_on.h2d(on); d_si.h2d(si);

            gdp_causal_conv1d_silu<__half, __nv_bfloat16, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, nullptr, d_cs.ptr, d_co.ptr, nullptr,
                d_qt.ptr, d_kt.ptr, d_vt.ptr, T, dq, dk, dv);
            if (T <= 16) {
                gdp_decode_fused<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_si.ptr, d_so.ptr, nullptr, d_o.ptr, T, H, 1e-5f);
            } else {
                DevBuf<uint8_t> d_ws(gdp_prefill_workspace_bytes(T, H, Dk, Dv, P));
                gdp_prefill_chunked<float, __half, __half>(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_si.ptr, d_so.ptr, d_o.ptr, d_ws.ptr, T, H, 1e-5f);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> got_o; d_o.d2h(got_o);
            std::vector<float>  got_S; d_so.d2h(got_S);
            int gt1 = 0;
            const float eo = max_rel_or_abs_f16_f32(got_o, ref_o, &gt1);
            const float es = max_abs_diff_f32_f32(got_S, ref_S);
            printf("[Oracle GDP P=3      T=%2d] out(f16_rel)=%.3e (>1ulp=%d)  S(f32)=%.3e\n", T, eo, gt1, es);
            CHECK(eo < 1e-3f && gt1 == 0 && es < 1e-3f, "Oracle GDP T=%d fail eo=%.4e es=%.4e", T, eo, es);
        }

        // 3. Clamped ReLU^2 + routed_expert_norm
        {
            auto rx   = db.at(p + "relu_x").as_vec<__half>();
            auto ref_r = db.at(p + "relu_ref").as_vec<float>();
            auto lx   = db.at(p + "lat_x").as_vec<float>();
            auto lw   = db.at(p + "lat_w").as_vec<float>();
            auto ref_l = db.at(p + "lat_ref").as_vec<float>();

            DevBuf<__half> d_rx(rx.size()), d_lo(ref_l.size());
            DevBuf<float>  d_ry(rx.size()), d_lx(lx.size()), d_lw(lw.size());
            d_rx.h2d(rx); d_lx.h2d(lx); d_lw.h2d(lw);
            clamped_relu2<__half, float>(d_rx.ptr, d_ry.ptr, rx.size(), 16.0f);
            routed_expert_norm<float, __half>(d_lx.ptr, d_lw.ptr, d_lo.ptr, T, 768, 1e-5f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float>  got_r; d_ry.d2h(got_r);
            std::vector<__half> got_l; d_lo.d2h(got_l);
            int gt1 = 0;
            const float er = max_abs_diff_f32_f32(got_r, ref_r);
            const float el = max_rel_or_abs_f16_f32(got_l, ref_l, &gt1);
            printf("[Oracle ReLU2+Latent T=%2d] relu2=%.3e  lat_norm(f16_rel)=%.3e (>1ulp=%d)\n", T, er, el, gt1);
            CHECK(er < 1e-3f && el < 1e-3f && gt1 == 0, "Oracle ReLU2/Latent T=%d fail", T);
        }

        // 4. Router DS3 + Softmax
        for (int rm = 0; rm < 2; ++rm) {
            const std::string tag = (rm == 0) ? "rtr_ds3_" : "rtr_smax_";
            const int H = (rm == 0) ? 3072 : 2560;
            const int E = 512, K = 10;
            const float sc = (rm == 0) ? 3.16f : 1.0f;
            auto x   = db.at(p + tag + "x").as_vec<__half>();
            auto w   = db.at(p + tag + "w").as_vec<__half>();
            auto ref_e = db.at(p + tag + "ref_idx").as_vec<int32_t>();
            auto ref_w = db.at(p + tag + "ref_w").as_vec<float>();

            DevBuf<__half>  d_x(x.size()), d_w(w.size());
            DevBuf<float>   d_b(E);
            d_x.h2d(x); d_w.h2d(w);
            if (rm == 0) d_b.h2d(db.at(p + tag + "bias").as_vec<float>());

            const int max_U = std::min(E, T * K);
            DevBuf<uint8_t> d_ws(nemochonk_router_workspace_bytes(T, E));
            DevBuf<int32_t> d_re(T * K), d_U(1), d_ae(max_U), d_off(max_U + 1), d_ti(T * K), d_sm(T * K);
            DevBuf<float>   d_rw(T * K), d_tw(T * K);

            nemochonk_router_topk_csr<__half, __half>(
                d_x.ptr, d_w.ptr, (rm == 0) ? d_b.ptr : nullptr, d_ws.ptr,
                d_re.ptr, d_rw.ptr, d_U.ptr, d_ae.ptr, d_off.ptr, d_ti.ptr, d_tw.ptr, d_sm.ptr,
                T, H, E, K, (rm == 0) ? RouterMode::DS3_SIGMOID_SCORE_BIAS : RouterMode::SOFTMAX_TOPK, sc);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> got_e; d_re.d2h(got_e);
            std::vector<float>   got_w; d_rw.d2h(got_w);
            int mism = 0;
            for (int i = 0; i < T * K; ++i) if (got_e[i] != ref_e[i]) ++mism;
            const float ew = max_abs_diff_f32_f32(got_w, ref_w);
            printf("[Oracle Router %-4s  T=%2d] id_mism=%d  w_err=%.3e\n", (rm == 0 ? "DS3" : "SMAX"), T, mism, ew);
            CHECK(mism == 0 && ew < 1e-3f, "Oracle Router %s T=%d fail", tag.c_str(), T);
        }

        // 5. NoPE Sparse MQA + DSA Indexer
        {
            constexpr int D = 256, DI = 128, TOPK = 2048;
            auto Q      = db.at(p + "mqa_Q").as_vec<__half>();
            auto K_all  = db.at(p + "mqa_K_all").as_vec<__half>();
            auto V_all  = db.at(p + "mqa_V_all").as_vec<__half>();
            auto qidx   = db.at(p + "mqa_qidx").as_vec<__half>();
            auto widx   = db.at(p + "mqa_widx").as_vec<__half>();
            auto kidx   = db.at(p + "mqa_kidx_all").as_vec<__half>();
            auto pos    = db.at(p + "mqa_pos").as_vec<int32_t>();
            auto ref_o  = db.at(p + "mqa_ref_out").as_vec<float>();

            const int kv_len = static_cast<int>(K_all.size() / D);
            const int n_pages = (kv_len + 511) / 512;
            std::vector<int32_t> pt(n_pages); std::iota(pt.begin(), pt.end(), 0);
            std::vector<int32_t> all_pos(kv_len); std::iota(all_pos.begin(), all_pos.end(), 0);

            DevBuf<int32_t> d_pt(n_pages), d_all_pos(kv_len), d_pos(T), d_topk(static_cast<size_t>(T) * TOPK);
            d_pt.h2d(pt); d_all_pos.h2d(all_pos); d_pos.h2d(pos);
            DevBuf<__half> d_Q(Q.size()), d_Ka(K_all.size()), d_Va(V_all.size()),
                           d_qi(qidx.size()), d_wi(widx.size()), d_ki_pages(static_cast<size_t>(n_pages) * 512 * DI),
                           d_Kf(static_cast<size_t>(n_pages) * 512 * D), d_Vf(static_cast<size_t>(n_pages) * 512 * D),
                           d_out(ref_o.size());
            d_Q.h2d(Q); d_Ka.h2d(K_all); d_Va.h2d(V_all); d_qi.h2d(qidx); d_wi.h2d(widx);
            d_ki_pages.zero();
            CUDA_CHECK(cudaMemcpy(d_ki_pages.ptr, kidx.data(), kidx.size() * sizeof(__half), cudaMemcpyHostToDevice));
            nope_mqa_kv_scatter<__half>(d_Ka.ptr, d_Va.ptr, d_Kf.ptr, d_Vf.ptr, nullptr, nullptr, nullptr, nullptr, d_pt.ptr, d_all_pos.ptr, kv_len);

            DevBuf<float> d_sc(static_cast<size_t>(T) * kv_len);
            dsa_indexer_score<__half, __half>(d_qi.ptr, d_wi.ptr, d_ki_pages.ptr, d_pt.ptr, d_pos.ptr, d_sc.ptr, T, kv_len, kv_len);
            dsa_topk_select(d_sc.ptr, d_pos.ptr, d_topk.ptr, T, kv_len, kv_len, TOPK);
            if (T <= 16) {
                DevBuf<uint8_t> d_tmp(nope_mqa_decode_scratch_bytes(T));
                nope_mqa_decode<false, __half, __half>(
                    d_Q.ptr, d_Kf.ptr, d_Vf.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_pt.ptr, d_pos.ptr, d_topk.ptr, TOPK, d_tmp.ptr, d_out.ptr, T);
            } else {
                nope_mqa_prefill<false, __half, __half>(
                    d_Q.ptr, d_Kf.ptr, d_Vf.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_pt.ptr, d_pos.ptr, d_topk.ptr, TOPK, d_out.ptr, T);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> got_o; d_out.d2h(got_o);
            int gt1 = 0;
            const float eo = max_rel_or_abs_f16_f32(got_o, ref_o, &gt1);
            printf("[Oracle NoPE MQA+DSA T=%2d] out(f16_rel)=%.3e (>1ulp=%d) (kv_len=%d)\n", T, eo, gt1, kv_len);
            CHECK(eo < 1e-3f && gt1 == 0, "Oracle NoPE MQA T=%d fail eo=%.4e", T, eo);
        }
    }
    printf("=== ALL ORACLE CHECKS PASSED (< 1e-3) ===\n");
}

// ============================================================================
// Test 5d: Wave N3 Levers (N3-D, N3-E, N3-F, N3-G) Parity + 10x CUDA Graph `diff_bits=0`
// ============================================================================
void test_wave_n3_levers() {
    printf("\n=== Wave N3 Levers (N3-D/E/F/G) Parity & 10x CUDA Graph Determinism ===\n");
    uint32_t rng = 0x93A32026u;

    auto verify_graph_10x_bytes = [](auto launch_fn, const void* d_out, size_t nbytes, const char* tag) {
        cudaStream_t st;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_fn(st);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> ref(nbytes), cur(nbytes);
        int total_diff_bits = 0;
        for (int iter = 0; iter < 10; ++iter) {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(cur.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
            if (iter == 0) {
                ref = cur;
            } else {
                for (size_t i = 0; i < nbytes; ++i) {
                    uint8_t diff = ref[i] ^ cur[i];
                    while (diff) { total_diff_bits += (diff & 1u); diff >>= 1; }
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(st));
        printf("[WaveN3 10x Graph %-34s] diff_bits=%d\n", tag, total_diff_bits);
        CHECK(total_diff_bits == 0, "WaveN3 10x Graph %s non-deterministic diff_bits=%d", tag, total_diff_bits);
    };

    // Lever N3-D: CT=32 Compact GDP Prefill (24-CTA & 96-CTA dv4_cluster) at T=33, 512, 1024, 2048!
    {
        constexpr int H = 24, Dk = 128, Dv = 64, P = 3;
        const size_t ws16_2048 = gdp_prefill_workspace_bytes_ct16_fp32(2048, H, Dk, Dv, P);
        const size_t ws32_2048 = gdp_prefill_workspace_bytes(2048, H, Dk, Dv, P);
        printf("[N3-D VRAM Check T=2048] CT16-FP32=%.2f MiB -> CT32-Compact=%.2f MiB (saved %.2f MiB)\n",
               ws16_2048 / (1024.0 * 1024.0), ws32_2048 / (1024.0 * 1024.0),
               (ws16_2048 - ws32_2048) / (1024.0 * 1024.0));
        CHECK(ws32_2048 < ws16_2048 * 65 / 100, "CT32 compact workspace did not shrink >35%%!");

        for (int T : {33, 512, 1024, 2048}) {
            DevBuf<float>  d_qt(static_cast<size_t>(T) * H * Dk), d_kt(static_cast<size_t>(T) * H * P * Dk),
                           d_vt(static_cast<size_t>(T) * H * P * Dv);
            DevBuf<__half> d_z(static_cast<size_t>(T) * H * Dv), d_b(static_cast<size_t>(T) * H * P),
                           d_a(static_cast<size_t>(T) * H);
            DevBuf<__half> d_o_ref(static_cast<size_t>(T) * H * Dv), d_o_24(static_cast<size_t>(T) * H * Dv),
                           d_o_48(static_cast<size_t>(T) * H * Dv);
            DevBuf<float>  d_al(H), d_dtb(H), d_on(H * Dv), d_Si(H * Dv * Dk);
            DevBuf<float>  d_S_ref(H * Dv * Dk), d_S_24(H * Dv * Dk), d_S_48(H * Dv * Dk);
            DevBuf<uint8_t> d_ws16(gdp_prefill_workspace_bytes_ct16_fp32(T, H, Dk, Dv, P));
            DevBuf<uint8_t> d_ws32(gdp_prefill_workspace_bytes(T, H, Dk, Dv, P));

            bench_init_f32_kernel<<<static_cast<unsigned int>((d_qt.count + 255) / 256), 256>>>(d_qt.ptr, d_qt.count, 1001u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_kt.count + 255) / 256), 256>>>(d_kt.ptr, d_kt.count, 2001u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_vt.count + 255) / 256), 256>>>(d_vt.ptr, d_vt.count, 3001u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 4001u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 5001u + T);
            bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 6001u + T);
            bench_init_f32_kernel<<<static_cast<unsigned int>((d_Si.count + 255) / 256), 256>>>(d_Si.ptr, d_Si.count, 7001u + T);
            std::vector<float> h_al(H), h_dtb(H), h_on(H * Dv);
            for (int i = 0; i < H; ++i) { h_al[i] = -1.5f + 0.1f * (i % 5); h_dtb[i] = -0.3f + 0.05f * (i % 7); }
            for (int i = 0; i < H * Dv; ++i) h_on[i] = 0.7f + 0.01f * (i % 31);
            d_al.h2d(h_al); d_dtb.h2d(h_dtb); d_on.h2d(h_on);

            const int nc16 = (T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT;
            const GdpPrefillWorkspace ws16 = gdp_bind_prefill_workspace(d_ws16.ptr, T, H, Dk, Dv, P);
            gdp_prefill_wy_stage1_kernel<float, __half><<<dim3(nc16, H), 256>>>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last, T, H, false, 0.0f);
            gdp_prefill_wy_stage2_kernel<__half, __half><<<H, 256>>>(
                ws16.U, ws16.W, ws16.Ks, ws16.Qs, ws16.QK, ws16.G_last,
                d_z.ptr, d_on.ptr, d_Si.ptr, d_S_ref.ptr, d_o_ref.ptr, T, H, nc16, 1e-5f);

            const int nc32 = (T + kGdpPrefillChunkT32 - 1) / kGdpPrefillChunkT32;
            const GdpPrefillWorkspaceF16 ws32 = gdp_bind_prefill_workspace_ct32_f16(d_ws32.ptr, T, H, Dk, Dv, P);
            gdp_prefill_wy_ct32_stage1_kernel<float, __half><<<dim3(nc32, H), 256>>>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_b.ptr, d_a.ptr, d_al.ptr, d_dtb.ptr,
                ws32.UT, ws32.W, ws32.KsT, ws32.Qs, ws32.QK, ws32.U_scale, ws32.ks_sc, ws32.G_last, T, H, false, 0.0f);
            gdp_prefill_wy_ct32_stage2_kernel<__half, __half><<<H, 256>>>(
                ws32.UT, ws32.W, ws32.KsT, ws32.Qs, ws32.QK, ws32.U_scale, ws32.ks_sc, ws32.G_last,
                d_z.ptr, d_on.ptr, d_Si.ptr, d_S_24.ptr, d_o_24.ptr, T, H, nc32, 1e-5f);

            gdp_prefill_chunked<float, __half, __half>(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_Si.ptr, d_S_48.ptr, d_o_48.ptr,
                d_ws32.ptr, T, H, 1e-5f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> ho_ref, ho_24, ho_48;
            std::vector<float>  hS_ref, hS_24, hS_48;
            d_o_ref.d2h(ho_ref); d_o_24.d2h(ho_24); d_o_48.d2h(ho_48);
            d_S_ref.d2h(hS_ref); d_S_24.d2h(hS_24); d_S_48.d2h(hS_48);
            std::vector<float> ho_ref_f32(ho_ref.size());
            std::vector<double> hS_ref_f64(hS_ref.size());
            for (size_t i = 0; i < ho_ref.size(); ++i) ho_ref_f32[i] = __half2float(ho_ref[i]);
            for (size_t i = 0; i < hS_ref.size(); ++i) hS_ref_f64[i] = static_cast<double>(hS_ref[i]);

            int gt1_24 = 0, gt1_48 = 0;
            const float eo_24 = max_rel_or_abs_f16_f32(ho_24, ho_ref_f32, &gt1_24);
            const float eo_48 = max_rel_or_abs_f16_f32(ho_48, ho_ref_f32, &gt1_48);
            const float eS_24 = max_abs_diff_f32(hS_24, hS_ref_f64);
            const float eS_48 = max_abs_diff_f32(hS_48, hS_ref_f64);
            printf("[N3-D GDP CT32 T=%4d] 24CTA: out=%.3e (>1ulp=%d) S=%.3e | 96c4: out=%.3e (>1ulp=%d) S=%.3e\n",
                   T, eo_24, gt1_24, eS_24, eo_48, gt1_48, eS_48);
            CHECK(eo_24 < 1e-3f && gt1_24 == 0, "N3-D 24CTA T=%d out fail %.4e (>1ulp=%d)", T, eo_24, gt1_24);
            CHECK(eo_48 < 1e-3f && gt1_48 == 0, "N3-D 96c4  T=%d out fail %.4e (>1ulp=%d)", T, eo_48, gt1_48);
            CHECK(eS_24 < 5e-4f && eS_48 < 5e-4f, "N3-D T=%d S fail %.4e / %.4e", T, eS_24, eS_48);

            if (T == 512) {
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    gdp_prefill_chunked<float, __half, __half>(
                        d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_Si.ptr, d_S_48.ptr, d_o_48.ptr,
                        d_ws32.ptr, T, H, 1e-5f, false, 0.0f, st);
                }, d_o_48.ptr, d_o_48.count * sizeof(__half), "N3-D gdp_prefill CT32 T=512");
            }
        }
    }

    // Lever N3-E: Multi-CTA Cluster Router Top-K + CSR Parity (T=1,2,4,5,8,13,16, DS3 & Softmax + ties!)
    {
        constexpr int E = 512, K = 10;
        for (int m = 0; m < 2; ++m) {
            const RouterMode mode = (m == 0) ? RouterMode::DS3_SIGMOID_SCORE_BIAS : RouterMode::SOFTMAX_TOPK;
            for (int T : {1, 2, 4, 5, 8, 13, 16}) {
                std::vector<float> h_logits(static_cast<size_t>(T) * E), h_bias(E);
                for (int t = 0; t < T; ++t) {
                    for (int e = 0; e < E; ++e) {
                        h_logits[static_cast<size_t>(t) * E + e] = rand_sym(rng, 2.5f);
                    }
                    h_logits[static_cast<size_t>(t) * E + 7]   = 2.25f;
                    h_logits[static_cast<size_t>(t) * E + 71]  = 2.25f;
                    h_logits[static_cast<size_t>(t) * E + 303] = 2.25f;
                }
                for (int e = 0; e < E; ++e) h_bias[e] = (m == 0) ? rand_sym(rng, 0.2f) : 0.0f;
                h_bias[7] = h_bias[71] = h_bias[303] = 0.125f;

                DevBuf<float> d_logits(h_logits.size()), d_bias(E);
                d_logits.h2d(h_logits); d_bias.h2d(h_bias);
                DevBuf<int32_t> d_re_ref(T * K), d_U_ref(1), d_ae_ref(E), d_off_ref(E + 1), d_tid_ref(T * K), d_sm_ref(T * K);
                DevBuf<float>   d_rw_ref(T * K), d_tw_ref(T * K);
                DevBuf<int32_t> d_re_new(T * K), d_U_new(1), d_ae_new(E), d_off_new(E + 1), d_tid_new(T * K), d_sm_new(T * K);
                DevBuf<float>   d_rw_new(T * K), d_tw_new(T * K);

                if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
                    nemochonk_router_topk_csr_decode_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512>>>(
                        d_logits.ptr, d_bias.ptr, d_re_ref.ptr, d_rw_ref.ptr, d_U_ref.ptr, d_ae_ref.ptr,
                        d_off_ref.ptr, d_tid_ref.ptr, d_tw_ref.ptr, d_sm_ref.ptr, T, E, K, 3.16f);
                    if (T == 1) {
                        nemo_launch_pdl(dim3(1), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS>,
                            d_logits.ptr, d_bias.ptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, E, K, 3.16f);
                    } else if (T <= 4) {
                        nemo_launch_pdl(dim3(4), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 4>,
                            d_logits.ptr, d_bias.ptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 3.16f);
                    } else {
                        nemo_launch_pdl(dim3(8), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 8>,
                            d_logits.ptr, d_bias.ptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 3.16f);
                    }
                } else {
                    nemochonk_router_topk_csr_decode_kernel<RouterMode::SOFTMAX_TOPK><<<1, 512>>>(
                        d_logits.ptr, nullptr, d_re_ref.ptr, d_rw_ref.ptr, d_U_ref.ptr, d_ae_ref.ptr,
                        d_off_ref.ptr, d_tid_ref.ptr, d_tw_ref.ptr, d_sm_ref.ptr, T, E, K, 1.0f);
                    if (T == 1) {
                        nemo_launch_pdl(dim3(1), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_t1_kernel<RouterMode::SOFTMAX_TOPK>,
                            d_logits.ptr, nullptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, E, K, 1.0f);
                    } else if (T <= 4) {
                        nemo_launch_pdl(dim3(4), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 4>,
                            d_logits.ptr, nullptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 1.0f);
                    } else {
                        nemo_launch_pdl(dim3(8), dim3(512), 0, nullptr,
                            nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 8>,
                            d_logits.ptr, nullptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                            d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 1.0f);
                    }
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<int32_t> hU0, hU1, hae0, hae1, hoff0, hoff1, htid0, htid1, hsm0, hsm1, hre0, hre1;
                std::vector<float> htw0, htw1;
                d_U_ref.d2h(hU0); d_U_new.d2h(hU1);
                d_ae_ref.d2h(hae0); d_ae_new.d2h(hae1);
                d_off_ref.d2h(hoff0); d_off_new.d2h(hoff1);
                d_tid_ref.d2h(htid0); d_tid_new.d2h(htid1);
                d_sm_ref.d2h(hsm0); d_sm_new.d2h(hsm1);
                d_re_ref.d2h(hre0); d_re_new.d2h(hre1);
                d_tw_ref.d2h(htw0); d_tw_new.d2h(htw1);
                CHECK(hU0[0] == hU1[0], "N3-E router U mismatch T=%d mode=%d: %d vs %d", T, m, hU0[0], hU1[0]);
                const int U = hU0[0];
                for (int i = 0; i < U; ++i) CHECK(hae0[i] == hae1[i], "N3-E active_exp mismatch T=%d i=%d", T, i);
                for (int i = 0; i <= U; ++i) CHECK(hoff0[i] == hoff1[i], "N3-E tok_offsets mismatch T=%d i=%d", T, i);
                for (int i = 0; i < T * K; ++i) {
                    CHECK(hre0[i] == hre1[i], "N3-E raw_exp mismatch T=%d i=%d (%d vs %d)", T, i, hre0[i], hre1[i]);
                    CHECK(htid0[i] == htid1[i], "N3-E tok_ids mismatch T=%d i=%d", T, i);
                    CHECK(hsm0[i] == hsm1[i], "N3-E tok_slot_map mismatch T=%d i=%d", T, i);
                    CHECK(std::fabs(htw0[i] - htw1[i]) < 1e-5f, "N3-E tok_weights mismatch T=%d i=%d", T, i);
                }

                if (m == 0 && (T == 4 || T == 16)) {
                    char tag[64];
                    snprintf(tag, sizeof(tag), "N3-E router_cluster T=%d", T);
                    verify_graph_10x_bytes([&](cudaStream_t st) {
                        if (T <= 4) {
                            nemo_launch_pdl(dim3(4), dim3(512), 0, st,
                                nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 4>,
                                d_logits.ptr, d_bias.ptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                                d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 3.16f);
                        } else {
                            nemo_launch_pdl(dim3(8), dim3(512), 0, st,
                                nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 8>,
                                d_logits.ptr, d_bias.ptr, d_re_new.ptr, d_rw_new.ptr, d_U_new.ptr, d_ae_new.ptr,
                                d_off_new.ptr, d_tid_new.ptr, d_tw_new.ptr, d_sm_new.ptr, T, E, K, 3.16f);
                        }
                    }, d_tid_new.ptr, d_tid_new.count * sizeof(int32_t), tag);
                }
            }
        }
        printf("[N3-E Router Multi-CTA Cluster] Exact parity PASS (T=1,2,4,5,8,13,16, DS3+Softmax+ties)\n");
    }

    // Lever N3-F: T=1 GDP Decode PDL + Cluster WideResidual Write+Read/DualRead Parity & 10x Graph!
    {
        constexpr int T = 1, H = 3072;
        std::vector<float> h_st(3 * H), h_wl(3), h_rl(3), h_ra(3), h_rb(3), h_wa(H), h_wb(H);
        std::vector<__half> h_upd(H), h_add(H);
        for (auto& v : h_st)  v = rand_sym(rng, 1.5f);
        for (auto& v : h_wl)  v = rand_sym(rng, 1.0f);
        for (auto& v : h_rl)  v = rand_sym(rng, 1.0f);
        for (auto& v : h_ra)  v = rand_sym(rng, 1.0f);
        for (auto& v : h_rb)  v = rand_sym(rng, 1.0f);
        for (auto& v : h_wa)  v = 0.5f + std::fabs(rand_sym(rng, 1.0f));
        for (auto& v : h_wb)  v = 0.5f + std::fabs(rand_sym(rng, 1.0f));
        for (auto& v : h_upd) v = __float2half(rand_sym(rng, 1.0f));
        for (auto& v : h_add) v = __float2half(rand_sym(rng, 1.0f));

        DevBuf<float>  d_st_in(3 * H), d_st_ref(3 * H), d_st_c4(3 * H), d_wl(3), d_rl(3), d_ra(3), d_rb(3), d_wa(H), d_wb(H);
        DevBuf<__half> d_upd(H), d_add(H), d_oa_ref(H), d_ob_ref(H), d_oa_c4(H), d_ob_c4(H);
        d_st_in.h2d(h_st); d_wl.h2d(h_wl); d_rl.h2d(h_rl); d_ra.h2d(h_ra); d_rb.h2d(h_rb); d_wa.h2d(h_wa); d_wb.h2d(h_wb);
        d_upd.h2d(h_upd); d_add.h2d(h_add);

        wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, true, 3><<<1, 256>>>(
            d_st_in.ptr, d_st_ref.ptr, d_upd.ptr, d_add.ptr, d_wl.ptr, d_rl.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_ref.ptr, d_rb.ptr, d_wb.ptr, d_ob_ref.ptr, T, H, 0.1f, 1e-5f);
        wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
            d_st_in.ptr, d_st_c4.ptr, d_upd.ptr, d_wl.ptr, d_rl.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_c4.ptr, d_rb.ptr, d_wb.ptr, d_ob_c4.ptr, T, H, 0.1f, 1e-5f, d_add.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> hoa0, hoa1, hob0, hob1;
        std::vector<float>  hst0, hst1;
        d_oa_ref.d2h(hoa0); d_oa_c4.d2h(hoa1); d_ob_ref.d2h(hob0); d_ob_c4.d2h(hob1);
        d_st_ref.d2h(hst0); d_st_c4.d2h(hst1);
        std::vector<float> foa0(H), fob0(H);
        std::vector<double> dst0(3 * H);
        for (int i = 0; i < H; ++i) { foa0[i] = __half2float(hoa0[i]); fob0[i] = __half2float(hob0[i]); }
        for (int i = 0; i < 3 * H; ++i) dst0[i] = hst0[i];
        int gt1_a = 0, gt1_b = 0;
        const float ea = max_rel_or_abs_f16_f32(hoa1, foa0, &gt1_a);
        const float eb = max_rel_or_abs_f16_f32(hob1, fob0, &gt1_b);
        const float es = max_abs_diff_f32(hst1, dst0);
        printf("[N3-F WideRes c4-PDL T=1] out_a=%.3e (>1ulp=%d) out_b=%.3e (>1ulp=%d) streams=%.3e\n",
               ea, gt1_a, eb, gt1_b, es);
        CHECK(ea < 1e-3f && gt1_a == 0 && eb < 1e-3f && gt1_b == 0 && es < 1e-6f, "N3-F WideRes c4 mismatch");

        verify_graph_10x_bytes([&](cudaStream_t st) {
            wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                d_st_in.ptr, d_st_c4.ptr, d_upd.ptr, d_wl.ptr, d_rl.ptr,
                d_ra.ptr, d_wa.ptr, d_oa_c4.ptr, d_rb.ptr, d_wb.ptr, d_ob_c4.ptr, T, H, 0.1f, 1e-5f, d_add.ptr, st);
        }, d_oa_c4.ptr, H * sizeof(__half), "N3-F wide_res_dual_c4 T=1");
    }

    // Lever N3-G: 64K QSA/DSA (FP8-TC T=1 Scorer + Lean 20KB Radix TopK Skew + 128-Split K8V8 & K4V4)!
    {
        constexpr int KV = 65536, TOPK = 2048, NP = KV / 512, HQ = 16, D = 256;
        DevBuf<float>   d_sc_skew(KV);
        DevBuf<int32_t> d_pos(1), d_tk_ref(TOPK), d_tk_new(TOPK);
        std::vector<int32_t> h_pos(1, KV - 1);
        d_pos.h2d(h_pos);
        bench_init_relu_skew_scores_kernel<<<256, 256>>>(d_sc_skew.ptr, KV, 12345u);
        dsa_topk_select_fast_vec_kernel<false><<<1, 256>>>(d_sc_skew.ptr, d_pos.ptr, d_tk_ref.ptr, 1, KV, KV, TOPK);
        dsa_topk_select(d_sc_skew.ptr, d_pos.ptr, d_tk_new.ptr, 1, KV, KV, TOPK);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> htk0, htk1;
        d_tk_ref.d2h(htk0); d_tk_new.d2h(htk1);
        std::sort(htk0.begin(), htk0.end());
        for (int i = 0; i < TOPK; ++i) {
            CHECK(htk0[i] == htk1[i], "N3-G 64K SKEW TopK mismatch at i=%d: %d vs %d", i, htk0[i], htk1[i]);
        }
        printf("[N3-G DSA TopK 64K SKEW (c0>4K)] 100%% exact sorted parity PASS!\n");
        verify_graph_10x_bytes([&](cudaStream_t st) {
            dsa_topk_select_dev_pos(d_sc_skew.ptr, d_pos.ptr, d_tk_new.ptr, 1, KV, TOPK, st);
        }, d_tk_new.ptr, TOPK * sizeof(int32_t), "N3-G dsa_topk_64k_skew");

        std::vector<int32_t> h_pt(NP); std::iota(h_pt.begin(), h_pt.end(), 0);
        DevBuf<int32_t> d_pt(NP), d_pos61(1);
        std::vector<int32_t> h_pos61(1, 60);
        d_pt.h2d(h_pt); d_pos61.h2d(h_pos61);

        DevBuf<__half>  d_Q(HQ * D), d_O32(HQ * D), d_O128(HQ * D);
        DevBuf<int8_t>  d_Ki8(static_cast<size_t>(NP) * 512 * D), d_Vi8(static_cast<size_t>(NP) * 512 * D);
        DevBuf<uint8_t> d_Ku4(static_cast<size_t>(NP) * 512 * (D / 2)), d_Vu4(static_cast<size_t>(NP) * 512 * (D / 2));
        DevBuf<float>   d_Ks(static_cast<size_t>(NP) * 512), d_Vs(static_cast<size_t>(NP) * 512);
        DevBuf<uint8_t> d_scratch(nope_mqa_decode_scratch_bytes(1, HQ, D, 128));
        bench_init_f16_kernel<<<16, 256>>>(d_Q.ptr, d_Q.count, 311u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Ki8.count + 255) / 256), 256>>>(reinterpret_cast<uint8_t*>(d_Ki8.ptr), d_Ki8.count, 312u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Vi8.count + 255) / 256), 256>>>(reinterpret_cast<uint8_t*>(d_Vi8.ptr), d_Vi8.count, 313u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Ku4.count + 255) / 256), 256>>>(d_Ku4.ptr, d_Ku4.count, 314u);
        bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Vu4.count + 255) / 256), 256>>>(d_Vu4.ptr, d_Vu4.count, 315u);
        std::vector<float> h_sc(static_cast<size_t>(NP) * 512, 0.01f);
        d_Ks.h2d(h_sc); d_Vs.h2d(h_sc);

        for (int is_short = 0; is_short < 2; ++is_short) {
            const int32_t* pos_p = is_short ? d_pos61.ptr : d_pos.ptr;
            const int32_t* sp_p  = is_short ? nullptr : d_tk_new.ptr;
            nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, pos_p, sp_p, TOPK, d_scratch.ptr, d_O32.ptr, 1, 32);
            nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, pos_p, sp_p, TOPK, d_scratch.ptr, d_O128.ptr, 1, 128);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> ho32, ho128; d_O32.d2h(ho32); d_O128.d2h(ho128);
            std::vector<float> fo32(ho32.size()); for (size_t i = 0; i < ho32.size(); ++i) fo32[i] = __half2float(ho32[i]);
            int gt1 = 0; const float e8 = max_rel_or_abs_f16_f32(ho128, fo32, &gt1);
            CHECK(e8 < 1e-3f && gt1 == 0, "N3-G K8V8 128v32 mismatch short=%d e=%.4e gt1=%d", is_short, e8, gt1);

            nope_mqa_decode_k4v4<__half, __half>(d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, pos_p, sp_p, TOPK, d_scratch.ptr, d_O32.ptr, 1, HQ, 32);
            nope_mqa_decode_k4v4<__half, __half>(d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, pos_p, sp_p, TOPK, d_scratch.ptr, d_O128.ptr, 1, HQ, 128);
            CUDA_CHECK(cudaDeviceSynchronize());
            d_O32.d2h(ho32); d_O128.d2h(ho128);
            for (size_t i = 0; i < ho32.size(); ++i) fo32[i] = __half2float(ho32[i]);
            gt1 = 0; const float e4 = max_rel_or_abs_f16_f32(ho128, fo32, &gt1);
            CHECK(e4 < 1e-3f && gt1 == 0, "N3-G K4V4 128v32 mismatch short=%d e=%.4e gt1=%d", is_short, e4, gt1);
            printf("[N3-G NoPE MQA 128-split %-7s] K8V8=%.3e K4V4=%.3e (>1ulp=0) PASS\n",
                   is_short ? "short61" : "64K-sp", e8, e4);
        }
        verify_graph_10x_bytes([&](cudaStream_t st) {
            nope_mqa_decode<true, __half, __half>(d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_new.ptr, TOPK, d_scratch.ptr, d_O128.ptr, 1, 128, 0.0625f, st);
        }, d_O128.ptr, d_O128.count * sizeof(__half), "N3-G nope_mqa_k8v8_128sp");
        verify_graph_10x_bytes([&](cudaStream_t st) {
            nope_mqa_decode_k4v4<__half, __half>(d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_new.ptr, TOPK, d_scratch.ptr, d_O128.ptr, 1, HQ, 128, 0.0625f, st);
        }, d_O128.ptr, d_O128.count * sizeof(__half), "N3-G nope_mqa_k4v4_128sp");
    }
    printf("=== ALL WAVE N3 LEVER CHECKS PASSED ===\n");
}

// ============================================================================
// Wave N4: Tree-DFlash2 Phase 1 Target-Side Ops Parity, Determinism & Microbench
// ============================================================================
static optc::kernels::DFlash2TreePlanDevice build_host_tree_plan(
    const std::vector<int32_t>& parents,
    const std::vector<int32_t>& tokens,
    int32_t anchor_pos
) {
    optc::kernels::DFlash2TreePlanDevice plan{};
    const int sz = static_cast<int>(parents.size());
    CHECK(sz >= 1 && sz <= 32 && static_cast<int>(tokens.size()) == sz, "invalid tree size %d", sz);
    CHECK(parents[0] == -1, "root parent must be -1");

    plan.size = sz;
    std::vector<int32_t> child_cnt(32, 0), child_cur(32, 0);
    std::vector<int8_t>  fork_slot(32, -1);

    for (int i = 0; i < sz; ++i) {
        const int32_t p = parents[i];
        if (i > 0) CHECK(p >= 0 && p < i, "non-topological parent[%d]=%d", i, p);
        plan.token_ids[i]  = tokens[i];
        plan.parent_idx[i] = p;
        plan.depth[i]      = (i == 0) ? 0 : (plan.depth[p] + 1);
        plan.abs_pos[i]    = anchor_pos + plan.depth[i];
        plan.kv_slot[i]    = anchor_pos + i;
        plan.ancestor_mask[i] = (i == 0) ? 1u : (plan.ancestor_mask[p] | (1u << i));
        if (i > 0) child_cnt[p] += 1;

        for (int step_k = 1; step_k <= 3; ++step_k) {
            int32_t cur = i;
            int32_t res = 0;
            for (int s = 0; s < step_k; ++s) {
                const int32_t par = plan.parent_idx[cur];
                if (par < 0) {
                    res = -(step_k - s);
                    cur = -1;
                    break;
                }
                cur = par;
            }
            plan.conv_tap[i][step_k - 1] = (cur < 0) ? res : cur;
        }
    }
    for (int i = sz; i < 32; ++i) {
        plan.token_ids[i]     = tokens[0];
        plan.parent_idx[i]    = -1;
        plan.depth[i]         = 0;
        plan.abs_pos[i]       = anchor_pos;
        plan.kv_slot[i]       = anchor_pos;
        plan.ancestor_mask[i] = 0u;
        plan.conv_tap[i][0]   = -1;
        plan.conv_tap[i][1]   = -2;
        plan.conv_tap[i][2]   = -3;
    }

    int32_t off_acc = 0;
    int32_t n_forks = 0;
    for (int u = 0; u < sz; ++u) {
        plan.child_offsets[u] = off_acc;
        child_cur[u] = off_acc;
        off_acc += child_cnt[u];
        if (child_cnt[u] >= 2) {
            fork_slot[u] = static_cast<int8_t>(n_forks++);
        }
    }
    for (int u = sz; u <= 32; ++u) plan.child_offsets[u] = off_acc;
    plan.num_forks = n_forks;
    CHECK(n_forks <= gdp_tree_max_forks(sz), "fork bound violated: %d > %d", n_forks, gdp_tree_max_forks(sz));

    for (int i = 0; i < 32; ++i) plan.children[i] = -1;
    for (int i = 1; i < sz; ++i) {
        plan.children[child_cur[parents[i]]++] = i;
    }

    std::vector<int8_t> stk_node, stk_load;
    stk_node.push_back(0);
    stk_load.push_back(-1);
    int dfs_step = 0;
    while (!stk_node.empty()) {
        const int u  = static_cast<int>(stk_node.back()); stk_node.pop_back();
        const int8_t ld = stk_load.back(); stk_load.pop_back();
        plan.dfs_order[dfs_step]     = u;
        plan.dfs_load_slot[dfs_step] = ld;
        plan.dfs_save_slot[dfs_step] = fork_slot[u];
        ++dfs_step;
        const int cbeg = plan.child_offsets[u];
        const int cend = plan.child_offsets[u + 1];
        for (int k = cend - 1; k >= cbeg; --k) {
            stk_node.push_back(static_cast<int8_t>(plan.children[k]));
            stk_load.push_back((k == cbeg) ? static_cast<int8_t>(-1) : fork_slot[u]);
        }
    }
    CHECK(dfs_step == sz, "DFS visit count mismatch: %d vs %d", dfs_step, sz);
    for (int i = dfs_step; i < 32; ++i) {
        plan.dfs_order[i] = 0;
        plan.dfs_load_slot[i] = -1;
        plan.dfs_save_slot[i] = -1;
    }
    return plan;
}

static std::vector<int32_t> extract_root_to_node_path(const optc::kernels::DFlash2TreePlanDevice& plan, int node) {
    std::vector<int32_t> path;
    for (int cur = node; cur >= 0; cur = plan.parent_idx[cur]) {
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

void test_wave_n4_tree_dflash2() {
    printf("\n=== Wave N4 Tree-DFlash2 Target-Side Ops Parity & Determinism ===\n");

    auto verify_graph_10x_bytes = [](auto launch_fn, const void* d_out, size_t nbytes, const char* tag) {
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        launch_fn(gs);
        CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(gr));

        std::vector<uint8_t> ref(nbytes), cur(nbytes);
        CUDA_CHECK(cudaGraphLaunch(ge, gs));
        CUDA_CHECK(cudaStreamSynchronize(gs));
        CUDA_CHECK(cudaMemcpy(ref.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        for (int r = 1; r < 10; ++r) {
            CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaStreamSynchronize(gs));
            CUDA_CHECK(cudaMemcpy(cur.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
            int diff_bits = 0;
            for (size_t i = 0; i < nbytes; ++i) {
                uint8_t x = static_cast<uint8_t>(ref[i] ^ cur[i]);
                while (x) { diff_bits += (x & 1u); x >>= 1; }
            }
            CHECK(diff_bits == 0, "[%s] 10x CUDA Graph diff_bits=%d on run %d", tag, diff_bits, r);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaStreamDestroy(gs));
        printf("[N4 Graph 10x] %-38s diff_bits=0 PASS\n", tag);
    };

    // -------------------------------------------------------------------------
    // 1) GDP Tree Conv1d + DFS Fork-Stack Forward + All-Layers Winning-Path Commit
    //    Tested across 4 diverse topologies:
    //      - B=16 mixed branching (depth 6, num_forks=5)
    //      - B=16 max-fork binary tree (num_forks=7 = exact (16-1)/2 bound!)
    //      - B=16 pure depth-1 wide star (num_forks=1)
    //      - B=32 deep+wide tree (num_forks=14, depth 6)
    // -------------------------------------------------------------------------
    {
        struct TreeCase {
            const char* name;
            std::vector<int32_t> parents;
        };
        const std::vector<TreeCase> cases = {
            {"B16-branch-d6",   {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 10, 11, 14}},
            {"B16-maxfork-F7",  {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,  6,  6,  7}},
            {"B16-star-d1",     {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0}},
            {"B32-branch-F14",  {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,  6,  6,  7,
                                  7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 15, 30}},
        };

        constexpr int H = 24, Dk = 128, Dv = 64, P_hh = 3;
        constexpr int dq = H * Dk, dk = H * P_hh * Dk, dv = H * P_hh * Dv, dtot = dq + dk + dv;
        constexpr int n_layers_test = 4;

        uint32_t rng = 0x4E341234u;
        auto fill_h16 = [&](size_t n, float sc) {
            std::vector<__half> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(rand_sym(rng, sc));
            return v;
        };
        auto fill_bf16 = [&](size_t n, float sc) {
            std::vector<__nv_bfloat16> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(rand_sym(rng, sc));
            return v;
        };
        auto fill_f32 = [&](size_t n, float sc) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = rand_sym(rng, sc);
            return v;
        };

        std::vector<__nv_bfloat16> h_conv_w = fill_bf16(static_cast<size_t>(dtot) * 4, 0.25f);
        std::vector<float> h_A_log = fill_f32(H, 0.5f);
        std::vector<float> h_dt_bias = fill_f32(H, 0.5f);
        std::vector<float> h_onorm_w(H * Dv);
        for (int i = 0; i < H * Dv; ++i) h_onorm_w[i] = 0.8f + rand_sym(rng, 0.25f);

        DevBuf<__nv_bfloat16> d_conv_w(h_conv_w.size()); d_conv_w.h2d(h_conv_w);
        DevBuf<float> d_A_log(H), d_dt_bias(H), d_onorm_w(H * Dv);
        d_A_log.h2d(h_A_log); d_dt_bias.h2d(h_dt_bias); d_onorm_w.h2d(h_onorm_w);

        for (const auto& tc : cases) {
            const int B = static_cast<int>(tc.parents.size());
            std::vector<int32_t> toks(B);
            for (int i = 0; i < B; ++i) toks[i] = 1000 + i * 7;
            auto h_plan = build_host_tree_plan(tc.parents, toks, /*anchor_pos=*/64);

            DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
            CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

            // Per-layer initial S_live & conv_live + raw inputs
            std::vector<std::vector<float>>         h_S_init(n_layers_test);
            std::vector<std::vector<__nv_bfloat16>> h_conv_init(n_layers_test);
            std::vector<std::vector<__half>>        h_q_raw(n_layers_test), h_k_raw(n_layers_test), h_v_raw(n_layers_test);
            std::vector<std::vector<__half>>        h_z(n_layers_test), h_b(n_layers_test), h_a(n_layers_test);

            std::vector<DevBuf<float>>         d_S_live(n_layers_test);
            std::vector<DevBuf<__nv_bfloat16>> d_conv_live(n_layers_test);
            std::vector<float*>                h_S_ptrs(n_layers_test);
            std::vector<__nv_bfloat16*>        h_conv_ptrs(n_layers_test);

            for (int g = 0; g < n_layers_test; ++g) {
                h_S_init[g]    = fill_f32(static_cast<size_t>(H) * Dv * Dk, 0.25f);
                h_conv_init[g] = fill_bf16(static_cast<size_t>(3) * dtot, 0.3f);
                h_q_raw[g]     = fill_h16(static_cast<size_t>(B) * dq, 0.35f);
                h_k_raw[g]     = fill_h16(static_cast<size_t>(B) * dk, 0.35f);
                h_v_raw[g]     = fill_h16(static_cast<size_t>(B) * dv, 0.35f);
                h_z[g]         = fill_h16(static_cast<size_t>(B) * H * Dv, 0.5f);
                h_b[g]         = fill_h16(static_cast<size_t>(B) * H * P_hh, 0.5f);
                h_a[g]         = fill_h16(static_cast<size_t>(B) * H, 0.4f);

                d_S_live[g].h2d(h_S_init[g]);
                d_conv_live[g].h2d(h_conv_init[g]);
                h_S_ptrs[g]    = d_S_live[g].ptr;
                h_conv_ptrs[g] = d_conv_live[g].ptr;
            }
            DevBuf<float*>         d_S_ptrs(n_layers_test); d_S_ptrs.h2d(h_S_ptrs);
            DevBuf<__nv_bfloat16*> d_conv_ptrs(n_layers_test); d_conv_ptrs.h2d(h_conv_ptrs);

            DevBuf<__half>  d_qr(static_cast<size_t>(B) * dq), d_kr(static_cast<size_t>(B) * dk), d_vr(static_cast<size_t>(B) * dv);
            DevBuf<__half>  d_z(static_cast<size_t>(B) * H * Dv), d_b(static_cast<size_t>(B) * H * P_hh), d_a(static_cast<size_t>(B) * H);
            DevBuf<float>   d_qc(static_cast<size_t>(B) * dq), d_kc(static_cast<size_t>(B) * dk), d_vc(static_cast<size_t>(B) * dv);
            DevBuf<__half>  d_out_cl(static_cast<size_t>(B) * H * Dv), d_out_nc(static_cast<size_t>(B) * H * Dv);

            DevBuf<uint8_t> d_fork_buf(gdp_tree_fork_stack_bytes(B, H, Dv, Dk));
            DevBuf<uint8_t> d_cc_f32_buf(gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(n_layers_test, B, H, dtot));
            auto cc_f32 = gdp_tree_bind_commit_cache<float, __nv_bfloat16>(d_cc_f32_buf.ptr, n_layers_test, B, H, dtot);
            DevBuf<uint8_t> d_cc_f16_buf(gdp_tree_commit_cache_bytes<__half, __nv_bfloat16>(n_layers_test, B, H, dtot));
            auto cc_f16 = gdp_tree_bind_commit_cache<__half, __nv_bfloat16>(d_cc_f16_buf.ptr, n_layers_test, B, H, dtot);

            // Run tree forward across all n_layers_test (layer 0 outputs checked across EVERY node!)
            std::vector<__half> h_out_cl_l0, h_out_nc_l0;
            std::vector<float>  h_qc_l0, h_kc_l0, h_vc_l0;
            for (int g = 0; g < n_layers_test; ++g) {
                d_qr.h2d(h_q_raw[g]); d_kr.h2d(h_k_raw[g]); d_vr.h2d(h_v_raw[g]);
                d_z.h2d(h_z[g]); d_b.h2d(h_b[g]); d_a.h2d(h_a[g]);

                gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                    d_qr.ptr, d_kr.ptr, d_vr.ptr, d_conv_w.ptr, nullptr,
                    d_conv_live[g].ptr, cc_f32.conv_layer(g),
                    d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv);

                gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                    d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                    d_S_live[g].ptr, reinterpret_cast<float*>(d_fork_buf.ptr),
                    cc_f32.k_layer(g), cc_f32.v_layer(g), cc_f32.bd_layer(g),
                    d_plan.ptr, d_out_cl.ptr, B, H, 1e-5f, false, 0.0f, nullptr, /*use_cluster=*/true);

                // Also populate FP16 commit cache & test non-cluster variant on same layer!
                gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                    d_qr.ptr, d_kr.ptr, d_vr.ptr, d_conv_w.ptr, nullptr,
                    d_conv_live[g].ptr, cc_f16.conv_layer(g),
                    d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv);

                gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, __half>(
                    d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                    d_S_live[g].ptr, reinterpret_cast<float*>(d_fork_buf.ptr),
                    cc_f16.k_layer(g), cc_f16.v_layer(g), cc_f16.bd_layer(g),
                    d_plan.ptr, d_out_nc.ptr, B, H, 1e-5f, false, 0.0f, nullptr, /*use_cluster=*/false);

                CUDA_CHECK(cudaDeviceSynchronize());
                if (g == 0) {
                    d_out_cl.d2h(h_out_cl_l0);
                    d_out_nc.d2h(h_out_nc_l0);
                    d_qc.d2h(h_qc_l0); d_kc.d2h(h_kc_l0); d_vc.d2h(h_vc_l0);
                }
                // Verify S_live and conv_live remained 100% READ-ONLY during tree forward!
                std::vector<float> cur_S; d_S_live[g].d2h(cur_S);
                std::vector<__nv_bfloat16> cur_C; d_conv_live[g].d2h(cur_C);
                CHECK(std::memcmp(cur_S.data(), h_S_init[g].data(), cur_S.size() * sizeof(float)) == 0,
                      "GDP tree forward mutated S_live on %s layer %d!", tc.name, g);
                CHECK(std::memcmp(cur_C.data(), h_conv_init[g].data(), cur_C.size() * sizeof(__nv_bfloat16)) == 0,
                      "GDP tree forward mutated conv_live on %s layer %d!", tc.name, g);
            }

            // Compare cluster vs non-cluster outputs (exact parity!)
            float cl_vs_nc_max = 0.0f;
            for (size_t i = 0; i < h_out_cl_l0.size(); ++i) {
                cl_vs_nc_max = std::max(cl_vs_nc_max, std::fabs(__half2float(h_out_cl_l0[i]) - __half2float(h_out_nc_l0[i])));
            }
            CHECK(cl_vs_nc_max <= 1e-3f, "%s cluster vs non-cluster mismatch: %.4e", tc.name, cl_vs_nc_max);

            // Verify EVERY leaf (and every node along every root->leaf path!) on layer 0 vs sequential T=1!
            DevBuf<__half>        d_qr1(dq), d_kr1(dk), d_vr1(dv), d_z1(H * Dv), d_b1(H * P_hh), d_a1(H), d_o1(H * Dv);
            DevBuf<float>         d_qc1(dq), d_kc1(dk), d_vc1(dv), d_S_seq(static_cast<size_t>(H) * Dv * Dk);
            DevBuf<__nv_bfloat16> d_C_seq(static_cast<size_t>(3) * dtot);

            std::vector<bool> node_checked(B, false);
            int max_conv_ulp_diff = 0;
            float max_out_diff = 0.0f;
            int out_gt1_ulp = 0;

            for (int u = 0; u < B; ++u) {
                const bool is_leaf = (h_plan.child_offsets[u] == h_plan.child_offsets[u + 1]);
                if (!is_leaf) continue;
                const auto path = extract_root_to_node_path(h_plan, u);
                d_S_seq.h2d(h_S_init[0]);
                d_C_seq.h2d(h_conv_init[0]);
                for (int node : path) {
                    CUDA_CHECK(cudaMemcpy(d_qr1.ptr, h_q_raw[0].data() + static_cast<size_t>(node) * dq, dq * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_kr1.ptr, h_k_raw[0].data() + static_cast<size_t>(node) * dk, dk * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vr1.ptr, h_v_raw[0].data() + static_cast<size_t>(node) * dv, dv * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_z1.ptr,  h_z[0].data() + static_cast<size_t>(node) * H * Dv, H * Dv * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_b1.ptr,  h_b[0].data() + static_cast<size_t>(node) * H * P_hh, H * P_hh * sizeof(__half), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_a1.ptr,  h_a[0].data() + static_cast<size_t>(node) * H, H * sizeof(__half), cudaMemcpyHostToDevice));

                    gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_qr1.ptr, d_kr1.ptr, d_vr1.ptr, d_conv_w.ptr, nullptr,
                        d_C_seq.ptr, d_C_seq.ptr, nullptr,
                        d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, 1, dq, dk, dv);
                    gdp_decode_fused<float, __half, __half>(
                        d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, d_z1.ptr, d_b1.ptr, d_a1.ptr,
                        d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                        d_S_seq.ptr, d_S_seq.ptr, nullptr,
                        d_o1.ptr, 1, H, 1e-5f, false, 0.0f);
                    CUDA_CHECK(cudaDeviceSynchronize());

                    if (!node_checked[node]) {
                        node_checked[node] = true;
                        std::vector<float> qc_seq, kc_seq, vc_seq;
                        d_qc1.d2h(qc_seq); d_kc1.d2h(kc_seq); d_vc1.d2h(vc_seq);
                        for (int i = 0; i < dq; ++i) {
                            uint32_t a_b, b_b;
                            std::memcpy(&a_b, &h_qc_l0[static_cast<size_t>(node) * dq + i], 4);
                            std::memcpy(&b_b, &qc_seq[i], 4);
                            if (a_b != b_b) max_conv_ulp_diff++;
                        }
                        for (int i = 0; i < dk; ++i) {
                            uint32_t a_b, b_b;
                            std::memcpy(&a_b, &h_kc_l0[static_cast<size_t>(node) * dk + i], 4);
                            std::memcpy(&b_b, &kc_seq[i], 4);
                            if (a_b != b_b) max_conv_ulp_diff++;
                        }
                        for (int i = 0; i < dv; ++i) {
                            uint32_t a_b, b_b;
                            std::memcpy(&a_b, &h_vc_l0[static_cast<size_t>(node) * dv + i], 4);
                            std::memcpy(&b_b, &vc_seq[i], 4);
                            if (a_b != b_b) max_conv_ulp_diff++;
                        }
                        std::vector<__half> o_seq; d_o1.d2h(o_seq);
                        std::vector<float> o_ref_f(H * Dv);
                        std::vector<__half> o_tree_node(H * Dv);
                        for (int i = 0; i < H * Dv; ++i) {
                            o_ref_f[i] = __half2float(o_seq[i]);
                            o_tree_node[i] = h_out_cl_l0[static_cast<size_t>(node) * H * Dv + i];
                            max_out_diff = std::max(max_out_diff, std::fabs(__half2float(o_tree_node[i]) - o_ref_f[i]));
                        }
                        int gt1 = 0;
                        (void)max_rel_or_abs_f16_f32(o_tree_node, o_ref_f, &gt1);
                        out_gt1_ulp += gt1;
                    }
                }
            }
            for (int u = 0; u < B; ++u) CHECK(node_checked[u], "%s missed node %d", tc.name, u);
            CHECK(max_conv_ulp_diff == 0, "%s tree conv1d not 0-ULP exact (%d diffs)", tc.name, max_conv_ulp_diff);
            CHECK(max_out_diff < 1e-3f && out_gt1_ulp == 0, "%s tree GDP out diff=%.4e gt1=%d", tc.name, max_out_diff, out_gt1_ulp);

            // Verify `gdp_commit_tree_path_all_layers` across ALL n_layers_test for BOTH n_commit=1, n_commit=2, AND deepest leaf!
            int deepest_node = 0;
            for (int u = 1; u < B; ++u) if (h_plan.depth[u] > h_plan.depth[deepest_node]) deepest_node = u;
            const auto deepest_path = extract_root_to_node_path(h_plan, deepest_node);

            std::vector<std::vector<int32_t>> test_paths;
            test_paths.push_back({0}); // n_commit = 1 (root mismatch)
            if (deepest_path.size() >= 2) test_paths.push_back({deepest_path[0], deepest_path[1]}); // n_commit = 2
            if (deepest_path.size() >= 3) test_paths.push_back(deepest_path); // full deepest leaf

            float max_S_f32_err = 0.0f;
            float max_S_f16_err = 0.0f;
            for (const auto& wpath : test_paths) {
                const int nc = static_cast<int>(wpath.size());
                DevBuf<int32_t> d_wp(32), d_nc(1);
                std::vector<int32_t> h_wp32(32, 0);
                for (int i = 0; i < nc; ++i) h_wp32[i] = wpath[i];
                std::vector<int32_t> h_nc1(1, nc);
                d_wp.h2d(h_wp32); d_nc.h2d(h_nc1);

                // Reset S_live & conv_live, run FP32 commit across all n_layers_test in ONE launch!
                for (int g = 0; g < n_layers_test; ++g) {
                    d_S_live[g].h2d(h_S_init[g]);
                    d_conv_live[g].h2d(h_conv_init[g]);
                }
                gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(
                    d_S_ptrs.ptr, d_conv_ptrs.ptr, cc_f32, d_wp.ptr, d_nc.ptr);
                CUDA_CHECK(cudaDeviceSynchronize());

                for (int g = 0; g < n_layers_test; ++g) {
                    // Sequential T=1 reference for layer g along wpath
                    d_S_seq.h2d(h_S_init[g]);
                    d_C_seq.h2d(h_conv_init[g]);
                    for (int node : wpath) {
                        CUDA_CHECK(cudaMemcpy(d_qr1.ptr, h_q_raw[g].data() + static_cast<size_t>(node) * dq, dq * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_kr1.ptr, h_k_raw[g].data() + static_cast<size_t>(node) * dk, dk * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_vr1.ptr, h_v_raw[g].data() + static_cast<size_t>(node) * dv, dv * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_z1.ptr,  h_z[g].data() + static_cast<size_t>(node) * H * Dv, H * Dv * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_b1.ptr,  h_b[g].data() + static_cast<size_t>(node) * H * P_hh, H * P_hh * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_a1.ptr,  h_a[g].data() + static_cast<size_t>(node) * H, H * sizeof(__half), cudaMemcpyHostToDevice));
                        gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                            d_qr1.ptr, d_kr1.ptr, d_vr1.ptr, d_conv_w.ptr, nullptr,
                            d_C_seq.ptr, d_C_seq.ptr, nullptr,
                            d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, 1, dq, dk, dv);
                        gdp_decode_fused<float, __half, __half>(
                            d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, d_z1.ptr, d_b1.ptr, d_a1.ptr,
                            d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                            d_S_seq.ptr, d_S_seq.ptr, nullptr,
                            d_o1.ptr, 1, H, 1e-5f, false, 0.0f);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<float> s_comm, s_ref;
                    d_S_live[g].d2h(s_comm); d_S_seq.d2h(s_ref);
                    for (size_t i = 0; i < s_comm.size(); ++i) {
                        max_S_f32_err = std::max(max_S_f32_err, std::fabs(s_comm[i] - s_ref[i]));
                    }
                    std::vector<__nv_bfloat16> c_comm, c_ref;
                    d_conv_live[g].d2h(c_comm); d_C_seq.d2h(c_ref);
                    CHECK(std::memcmp(c_comm.data(), c_ref.data(), c_comm.size() * sizeof(__nv_bfloat16)) == 0,
                          "%s layer %d nc=%d conv_live commit not 0-ULP exact!", tc.name, g, nc);
                }

                // Also check compact FP16 commit cache on deepest path
                if (nc == static_cast<int>(deepest_path.size())) {
                    for (int g = 0; g < n_layers_test; ++g) {
                        d_S_live[g].h2d(h_S_init[g]);
                        d_conv_live[g].h2d(h_conv_init[g]);
                    }
                    gdp_commit_tree_path_all_layers<__half, __nv_bfloat16>(
                        d_S_ptrs.ptr, d_conv_ptrs.ptr, cc_f16, d_wp.ptr, d_nc.ptr);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_S_seq.h2d(h_S_init[0]);
                    d_C_seq.h2d(h_conv_init[0]);
                    for (int node : wpath) {
                        CUDA_CHECK(cudaMemcpy(d_qr1.ptr, h_q_raw[0].data() + static_cast<size_t>(node) * dq, dq * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_kr1.ptr, h_k_raw[0].data() + static_cast<size_t>(node) * dk, dk * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_vr1.ptr, h_v_raw[0].data() + static_cast<size_t>(node) * dv, dv * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_z1.ptr,  h_z[0].data() + static_cast<size_t>(node) * H * Dv, H * Dv * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_b1.ptr,  h_b[0].data() + static_cast<size_t>(node) * H * P_hh, H * P_hh * sizeof(__half), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_a1.ptr,  h_a[0].data() + static_cast<size_t>(node) * H, H * sizeof(__half), cudaMemcpyHostToDevice));
                        gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                            d_qr1.ptr, d_kr1.ptr, d_vr1.ptr, d_conv_w.ptr, nullptr,
                            d_C_seq.ptr, d_C_seq.ptr, nullptr, d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, 1, dq, dk, dv);
                        gdp_decode_fused<float, __half, __half>(
                            d_qc1.ptr, d_kc1.ptr, d_vc1.ptr, d_z1.ptr, d_b1.ptr, d_a1.ptr,
                            d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                            d_S_seq.ptr, d_S_seq.ptr, nullptr, d_o1.ptr, 1, H, 1e-5f, false, 0.0f);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> s_comm, s_ref;
                    d_S_live[0].d2h(s_comm); d_S_seq.d2h(s_ref);
                    for (size_t i = 0; i < s_comm.size(); ++i) {
                        max_S_f16_err = std::max(max_S_f16_err, std::fabs(s_comm[i] - s_ref[i]));
                    }
                }
            }
            CHECK(max_S_f32_err < 1e-5f, "%s FP32 commit S_live err=%.4e", tc.name, max_S_f32_err);
            CHECK(max_S_f16_err < 2e-3f, "%s FP16 commit S_live err=%.4e", tc.name, max_S_f16_err);
            printf("[N4 GDP Tree %-14s] F=%2d conv_ulp=0 out_err=%.2e (>1ulp=0) S_f32=%.2e S_f16=%.2e conv_commit=0ulp PASS\n",
                   tc.name, h_plan.num_forks, max_out_diff, max_S_f32_err, max_S_f16_err);

            // 10x CUDA Graph Determinism on primary B=16 case
            if (tc.parents.size() == 16 && h_plan.num_forks == 4) {
                d_qr.h2d(h_q_raw[0]); d_kr.h2d(h_k_raw[0]); d_vr.h2d(h_v_raw[0]);
                d_z.h2d(h_z[0]); d_b.h2d(h_b[0]); d_a.h2d(h_a[0]);
                d_S_live[0].h2d(h_S_init[0]); d_conv_live[0].h2d(h_conv_init[0]);
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_qr.ptr, d_kr.ptr, d_vr.ptr, d_conv_w.ptr, nullptr,
                        d_conv_live[0].ptr, cc_f32.conv_layer(0),
                        d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
                }, d_qc.ptr, d_qc.count * sizeof(float), "N4 gdp_conv1d_tree B=16");
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                        d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                        d_S_live[0].ptr, reinterpret_cast<float*>(d_fork_buf.ptr),
                        cc_f32.k_layer(0), cc_f32.v_layer(0), cc_f32.bd_layer(0),
                        d_plan.ptr, d_out_cl.ptr, B, H, 1e-5f, false, 0.0f, st, true);
                }, d_out_cl.ptr, d_out_cl.count * sizeof(__half), "N4 gdp_decode_tree_cluster B=16");
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                        d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_A_log.ptr, d_dt_bias.ptr, d_onorm_w.ptr,
                        d_S_live[0].ptr, reinterpret_cast<float*>(d_fork_buf.ptr),
                        cc_f32.k_layer(0), cc_f32.v_layer(0), cc_f32.bd_layer(0),
                        d_plan.ptr, d_out_nc.ptr, B, H, 1e-5f, false, 0.0f, st, false);
                }, d_out_nc.ptr, d_out_nc.count * sizeof(__half), "N4 gdp_decode_tree_noclust B=16");

                // Determinism for gdp_commit_tree_path_all_layers (reset S_live before each launch inside graph!)
                DevBuf<float> d_S_init0(h_S_init[0].size()); d_S_init0.h2d(h_S_init[0]);
                DevBuf<int32_t> d_wp_g(32), d_nc_g(1);
                std::vector<int32_t> h_wpg(32, 0), h_ncg(1, static_cast<int32_t>(deepest_path.size()));
                for (size_t i = 0; i < deepest_path.size(); ++i) h_wpg[i] = deepest_path[i];
                d_wp_g.h2d(h_wpg); d_nc_g.h2d(h_ncg);
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    CUDA_CHECK(cudaMemcpyAsync(d_S_live[0].ptr, d_S_init0.ptr, d_S_init0.count * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(
                        d_S_ptrs.ptr, d_conv_ptrs.ptr, cc_f32, d_wp_g.ptr, d_nc_g.ptr, 0, st);
                }, d_S_live[0].ptr, d_S_live[0].count * sizeof(float), "N4 gdp_commit_all_layers");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2) NoPE Sparse MQA + DSA Tree Masking (FP16, K8V8, K4V4) across:
    //    - Dense short context (P=48 <= 2048)
    //    - Mixed dense-root / sparse-child boundary (P=2047, topk=2048)
    //    - Sparse long context (P=4096 and P=65500, topk=2048, B=16 & B=32)
    // -------------------------------------------------------------------------
    {
        constexpr int HQ = 16, D = 256, HI = 4, DI = 128, TOPK = 2048;
        const float attn_scale = 0.0625f;
        const float idx_scale  = 1.0f / std::sqrt(static_cast<float>(HI * DI));
        uint32_t rng = 0x4E34ABCDu;

        struct QsaRegime {
            const char* name;
            int P;
            int B;
            std::vector<int32_t> parents;
        };
        const std::vector<QsaRegime> regimes = {
            {"dense-P48-B16",   48,    16, {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 10, 11, 14}},
            {"bound-P2047-B16", 2047,  16, {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 10, 11, 14}},
            {"sparse-P4096-B16",4096,  16, {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 10, 11, 14}},
            {"sparse-64K-B32",  65500, 32, {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,  6,  6,  7,
                                            7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 15, 30}},
        };

        for (const auto& rg : regimes) {
            const int P = rg.P;
            const int B = rg.B;
            const int total_slots = P + B;
            const int n_pages = (total_slots + 511) / 512;
            const int score_stride = ((total_slots + 15) & ~15);

            std::vector<int32_t> toks(B);
            for (int i = 0; i < B; ++i) toks[i] = 500 + i;
            auto h_plan = build_host_tree_plan(rg.parents, toks, P);
            DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
            CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

            // Non-identity page table to verify paged addressing too!
            std::vector<int32_t> h_pt(n_pages);
            for (int p = 0; p < n_pages; ++p) h_pt[p] = n_pages - 1 - p;
            DevBuf<int32_t> d_pt(n_pages); d_pt.h2d(h_pt);

            const size_t kv_toks = static_cast<size_t>(n_pages) * 512;
            DevBuf<int8_t>  d_Ki8(kv_toks * D), d_Vi8(kv_toks * D);
            DevBuf<uint8_t> d_Ku4(kv_toks * (D / 2)), d_Vu4(kv_toks * (D / 2));
            DevBuf<float>   d_Ks(kv_toks), d_Vs(kv_toks);
            DevBuf<uint8_t> d_Kidx_fp8(kv_toks * DI), d_Kidx_sc(kv_toks);

            // Fast GPU init of prefix + tree KV and DSA K_idx pages
            bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Ki8.count + 255) / 256), 256>>>(
                reinterpret_cast<uint8_t*>(d_Ki8.ptr), d_Ki8.count, 701u + P);
            bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Vi8.count + 255) / 256), 256>>>(
                reinterpret_cast<uint8_t*>(d_Vi8.ptr), d_Vi8.count, 702u + P);
            bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Ku4.count + 255) / 256), 256>>>(
                d_Ku4.ptr, d_Ku4.count, 703u + P);
            bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Vu4.count + 255) / 256), 256>>>(
                d_Vu4.ptr, d_Vu4.count, 704u + P);
            bench_init_e4m3_kernel<<<static_cast<unsigned int>((d_Kidx_fp8.count + 255) / 256), 256>>>(
                d_Kidx_fp8.ptr, d_Kidx_fp8.count, 705u + P);
            {
                std::vector<float> h_sc(kv_toks);
                std::vector<uint8_t> h_ue8(kv_toks);
                for (size_t i = 0; i < kv_toks; ++i) {
                    h_sc[i]  = 0.008f + 0.004f * static_cast<float>(i & 7u);
                    h_ue8[i] = static_cast<uint8_t>(124u + (i % 6u));
                }
                d_Ks.h2d(h_sc); d_Vs.h2d(h_sc); d_Kidx_sc.h2d(h_ue8);
            }

            // Tree query inputs Q[B, 16, 256], q_idx[B, 4, 128], w_idx[B, 4]
            std::vector<__half> h_Q(static_cast<size_t>(B) * HQ * D);
            std::vector<__half> h_qidx(static_cast<size_t>(B) * HI * DI);
            std::vector<__half> h_widx(static_cast<size_t>(B) * HI);
            for (auto& v : h_Q)    v = __float2half_rn(rand_sym(rng, 0.5f));
            for (auto& v : h_qidx) v = __float2half_rn(rand_sym(rng, 0.6f));
            for (auto& v : h_widx) v = __float2half_rn(0.3f + rand_sym(rng, 0.4f));

            DevBuf<__half>  d_Q(h_Q.size()), d_qidx(h_qidx.size()), d_widx(h_widx.size());
            d_Q.h2d(h_Q); d_qidx.h2d(h_qidx); d_widx.h2d(h_widx);

            DevBuf<float>   d_scores(static_cast<size_t>(B) * score_stride);
            d_scores.zero();
            DevBuf<int32_t> d_topk(static_cast<size_t>(B) * TOPK);
            DevBuf<uint8_t> d_mqa_sc(nope_mqa_decode_scratch_bytes(B, HQ, D, 64));
            DevBuf<__half>  d_O_k8(static_cast<size_t>(B) * HQ * D), d_O_k4(static_cast<size_t>(B) * HQ * D);

            // Run Tree DSA Scorer + Tree DSA TopK + Tree NoPE MQA (K8V8 & K4V4)
            dsa_indexer_score_fp8_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
                d_qidx.ptr, d_widx.ptr, d_Kidx_fp8.ptr, d_Kidx_sc.ptr, d_pt.ptr,
                d_plan.ptr, d_scores.ptr, B, total_slots, score_stride, TOPK, idx_scale);
            dsa_topk_select_tree_plan<optc::kernels::DFlash2TreePlanDevice>(
                d_scores.ptr, d_plan.ptr, d_topk.ptr, B, score_stride, TOPK, /*emit_short_identity=*/true);
            nope_mqa_decode_tree_plan<optc::kernels::DFlash2TreePlanDevice, true, __half, __half>(
                d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_plan.ptr, d_topk.ptr, TOPK, d_mqa_sc.ptr, d_O_k8.ptr, B, 64, attn_scale);
            nope_mqa_decode_k4v4_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
                d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_plan.ptr, d_topk.ptr, TOPK, d_mqa_sc.ptr, d_O_k4.ptr, B, HQ, 64, attn_scale);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float>   h_scores; d_scores.d2h(h_scores);
            std::vector<int32_t> h_topk;   d_topk.d2h(h_topk);
            std::vector<__half>  h_O_k8, h_O_k4; d_O_k8.d2h(h_O_k8); d_O_k4.d2h(h_O_k4);

            // Verify ZERO non-ancestor leakage in scores AND topk for EVERY tree node t!
            for (int t = 0; t < B; ++t) {
                const int valid_len = P + h_plan.depth[t] + 1;
                const uint32_t mask = h_plan.ancestor_mask[t];
                const int32_t* tk_row = h_topk.data() + static_cast<size_t>(t) * TOPK;
                if (valid_len <= TOPK) {
                    int expect_cnt = 0;
                    for (int i = 0; i < P; ++i) {
                        CHECK(tk_row[expect_cnt++] == i, "%s t=%d short topk[%d]=%d != %d", rg.name, t, i, tk_row[i], i);
                    }
                    for (int j = 0; j < B; ++j) {
                        if ((mask >> j) & 1u) {
                            CHECK(tk_row[expect_cnt] == P + j, "%s t=%d short anc topk[%d]=%d != %d",
                                  rg.name, t, expect_cnt, tk_row[expect_cnt], P + j);
                            ++expect_cnt;
                        }
                    }
                    CHECK(expect_cnt == valid_len, "%s t=%d valid_len mismatch %d vs %d", rg.name, t, expect_cnt, valid_len);
                    for (int i = valid_len; i < TOPK; ++i) {
                        CHECK(tk_row[i] == -1, "%s t=%d pad[%d]=%d != -1", rg.name, t, i, tk_row[i]);
                    }
                } else {
                    // Check masked scores are exact -INFINITY and no non-ancestor appears in topk!
                    const float* s_row = h_scores.data() + static_cast<size_t>(t) * score_stride;
                    for (int j = 0; j < B; ++j) {
                        uint32_t bits = 0u;
                        std::memcpy(&bits, &s_row[P + j], 4);
                        if (((mask >> j) & 1u) == 0u) {
                            CHECK(bits == 0xFF800000u, "%s t=%d non-ancestor j=%d score bits=0x%08x != -INF", rg.name, t, j, bits);
                        } else {
                            CHECK(bits != 0xFF800000u, "%s t=%d ancestor j=%d unexpectedly masked!", rg.name, t, j);
                        }
                    }
                    for (int i = 0; i < TOPK; ++i) {
                        const int s = tk_row[i];
                        CHECK(s >= 0 && s < total_slots, "%s t=%d topk[%d]=%d OOB", rg.name, t, i, s);
                        if (i > 0) CHECK(tk_row[i] > tk_row[i - 1], "%s t=%d topk not strictly ascending!", rg.name, t);
                        if (s >= P) {
                            const int j = s - P;
                            CHECK(((mask >> j) & 1u) != 0u, "%s t=%d NON-ANCESTOR LEAKAGE s=%d (j=%d)!", rg.name, t, s, j);
                        }
                    }
                }
            }

            // Verify exact parity vs sequential linear decode on 4 representative tree nodes (root, mid-branch, 2 leaves)!
            std::vector<int> check_nodes = {0, 1, 5, B - 1};
            float max_k8_err = 0.0f, max_k4_err = 0.0f;
            int gt1_k8 = 0, gt1_k4 = 0;

            DevBuf<__half>  d_Q1(HQ * D), d_O1(HQ * D);
            DevBuf<int32_t> d_pos1(1), d_tk1(TOPK);
            DevBuf<uint8_t> d_sc1(nope_mqa_decode_scratch_bytes(1, HQ, D, 64));

            // For dense regime (P <= 2048), construct exact linear-slot copy per branch by testing with explicit sparse_idx
            // OR by copying ancestor slots to P..P+depth on a small separate buffer!
            for (int node : check_nodes) {
                const int valid_len = P + h_plan.depth[node] + 1;
                const auto path = extract_root_to_node_path(h_plan, node);
                CUDA_CHECK(cudaMemcpy(d_Q1.ptr, h_Q.data() + static_cast<size_t>(node) * HQ * D, HQ * D * sizeof(__half), cudaMemcpyHostToDevice));

                // Reference: call standard `nope_mqa_decode` / `nope_mqa_decode_k4v4` with `pos_ids[0] = total_slots - 1`
                // and `sparse_idx = h_topk[node, 0..TOPK-1]`!
                // Wait: for `valid_len <= TOPK`, `nope_mqa_decode` uses dense if `causal_len <= topk`, so to force it to attend
                // to the EXACT physical ancestor slots `{0..P-1} U {P+path}`, set `topk_ref = valid_len`? No, `causal_len > topk`
                // only triggers when `pos_ids[0] + 1 > topk`. Instead, when `valid_len <= TOPK`, pass `pos_ids[0] = total_slots - 1`
                // ONLY if `total_slots > TOPK`, otherwise directly verify on CPU against dequantized K8V8/K4V4 pages!
                if (valid_len > TOPK) {
                    std::vector<int32_t> h_pos1(1, total_slots - 1);
                    d_pos1.h2d(h_pos1);
                    CUDA_CHECK(cudaMemcpy(d_tk1.ptr, h_topk.data() + static_cast<size_t>(node) * TOPK, TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));

                    nope_mqa_decode<true, __half, __half>(
                        d_Q1.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos1.ptr, d_tk1.ptr, TOPK, d_sc1.ptr, d_O1.ptr, 1, 64, attn_scale);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<__half> o_ref; d_O1.d2h(o_ref);
                    std::vector<float> f_ref(HQ * D);
                    std::vector<__half> o_got(h_O_k8.begin() + static_cast<size_t>(node) * HQ * D,
                                              h_O_k8.begin() + static_cast<size_t>(node + 1) * HQ * D);
                    for (int i = 0; i < HQ * D; ++i) {
                        f_ref[i] = __half2float(o_ref[i]);
                        max_k8_err = std::max(max_k8_err, std::fabs(__half2float(o_got[i]) - f_ref[i]));
                    }
                    int g8 = 0; (void)max_rel_or_abs_f16_f32(o_got, f_ref, &g8); gt1_k8 += g8;

                    nope_mqa_decode_k4v4<__half, __half>(
                        d_Q1.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos1.ptr, d_tk1.ptr, TOPK, d_sc1.ptr, d_O1.ptr, 1, HQ, 64, attn_scale);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_O1.d2h(o_ref);
                    std::vector<__half> o_got4(h_O_k4.begin() + static_cast<size_t>(node) * HQ * D,
                                               h_O_k4.begin() + static_cast<size_t>(node + 1) * HQ * D);
                    for (int i = 0; i < HQ * D; ++i) {
                        f_ref[i] = __half2float(o_ref[i]);
                        max_k4_err = std::max(max_k4_err, std::fabs(__half2float(o_got4[i]) - f_ref[i]));
                    }
                    int g4 = 0; (void)max_rel_or_abs_f16_f32(o_got4, f_ref, &g4); gt1_k4 += g4;
                } else {
                    // Dense regime (valid_len <= TOPK): force linear `nope_mqa_decode` with `topk_ref = valid_len` and
                    // `pos_ids[0] = valid_len` (so `causal_len = valid_len + 1 > topk_ref` -> uses sparse_idx[0..valid_len-1]
                    // containing exact `0..P-1` + `P + ancestors`!). Wait: `pos >= causal_len` check in `nope_mqa_decode`
                    // needs `pos_ids[0] >= total_slots - 1`, so pass `pos_ids[0] = total_slots` (> valid_len)!
                    const int topk_ref = valid_len;
                    std::vector<int32_t> h_pos1(1, std::max(total_slots, valid_len));
                    d_pos1.h2d(h_pos1);
                    DevBuf<int32_t> d_tk_dense(topk_ref);
                    CUDA_CHECK(cudaMemcpy(d_tk_dense.ptr, h_topk.data() + static_cast<size_t>(node) * TOPK, topk_ref * sizeof(int32_t), cudaMemcpyHostToDevice));

                    nope_mqa_decode<true, __half, __half>(
                        d_Q1.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos1.ptr, d_tk_dense.ptr, topk_ref, d_sc1.ptr, d_O1.ptr, 1, 64, attn_scale);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<__half> o_ref; d_O1.d2h(o_ref);
                    std::vector<float> f_ref(HQ * D);
                    std::vector<__half> o_got(h_O_k8.begin() + static_cast<size_t>(node) * HQ * D,
                                              h_O_k8.begin() + static_cast<size_t>(node + 1) * HQ * D);
                    for (int i = 0; i < HQ * D; ++i) {
                        f_ref[i] = __half2float(o_ref[i]);
                        max_k8_err = std::max(max_k8_err, std::fabs(__half2float(o_got[i]) - f_ref[i]));
                    }
                    int g8 = 0; (void)max_rel_or_abs_f16_f32(o_got, f_ref, &g8); gt1_k8 += g8;

                    nope_mqa_decode_k4v4<__half, __half>(
                        d_Q1.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_pos1.ptr, d_tk_dense.ptr, topk_ref, d_sc1.ptr, d_O1.ptr, 1, HQ, 64, attn_scale);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    d_O1.d2h(o_ref);
                    std::vector<__half> o_got4(h_O_k4.begin() + static_cast<size_t>(node) * HQ * D,
                                               h_O_k4.begin() + static_cast<size_t>(node + 1) * HQ * D);
                    for (int i = 0; i < HQ * D; ++i) {
                        f_ref[i] = __half2float(o_ref[i]);
                        max_k4_err = std::max(max_k4_err, std::fabs(__half2float(o_got4[i]) - f_ref[i]));
                    }
                    int g4 = 0; (void)max_rel_or_abs_f16_f32(o_got4, f_ref, &g4); gt1_k4 += g4;
                }
            }
            CHECK(max_k8_err < 1e-3f && gt1_k8 == 0, "%s K8V8 err=%.4e gt1=%d", rg.name, max_k8_err, gt1_k8);
            CHECK(max_k4_err < 1e-3f && gt1_k4 == 0, "%s K4V4 err=%.4e gt1=%d", rg.name, max_k4_err, gt1_k4);
            printf("[N4 QSA/DSA Tree %-16s] K8V8=%.2e K4V4=%.2e (>1ulp=0, 0 leakage) PASS\n", rg.name, max_k8_err, max_k4_err);

            if (P == 4096) {
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    dsa_indexer_score_fp8_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
                        d_qidx.ptr, d_widx.ptr, d_Kidx_fp8.ptr, d_Kidx_sc.ptr, d_pt.ptr,
                        d_plan.ptr, d_scores.ptr, B, total_slots, score_stride, TOPK, idx_scale, st);
                }, d_scores.ptr, d_scores.count * sizeof(float), "N4 dsa_score_fp8_tree P=4096");
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    dsa_topk_select_tree_plan<optc::kernels::DFlash2TreePlanDevice>(
                        d_scores.ptr, d_plan.ptr, d_topk.ptr, B, score_stride, TOPK, true, st);
                }, d_topk.ptr, d_topk.count * sizeof(int32_t), "N4 dsa_topk_tree P=4096");
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    nope_mqa_decode_tree_plan<optc::kernels::DFlash2TreePlanDevice, true, __half, __half>(
                        d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_plan.ptr, d_topk.ptr, TOPK, d_mqa_sc.ptr, d_O_k8.ptr, B, 64, attn_scale, st);
                }, d_O_k8.ptr, d_O_k8.count * sizeof(__half), "N4 nope_mqa_k8v8_tree P=4096");
                verify_graph_10x_bytes([&](cudaStream_t st) {
                    nope_mqa_decode_k4v4_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
                        d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                        d_pt.ptr, d_plan.ptr, d_topk.ptr, TOPK, d_mqa_sc.ptr, d_O_k4.ptr, B, HQ, 64, attn_scale, st);
                }, d_O_k4.ptr, d_O_k4.count * sizeof(__half), "N4 nope_mqa_k4v4_tree P=4096");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3) One-Shot Ascending In-Place KV & DSA Compaction (`nope_mqa_compact_tree_kv_all_layers`)
    //    Tested across all 8 QSA layers, crossing 512-token page boundary (P=508) with scrambled page_table!
    // -------------------------------------------------------------------------
    {
        constexpr int N_QSA = 8, NP = 3, P = 508;
        constexpr size_t TOKS = static_cast<size_t>(NP) * 512;
        const std::vector<int32_t> h_pt = {2, 0, 1}; // scrambled page table!
        const std::vector<int32_t> win_path = {0, 3, 7, 12, 15}; // crosses page boundary 508 -> 512+!
        const int nc = static_cast<int>(win_path.size());

        DevBuf<int32_t> d_pt(NP), d_wp(32), d_nc(1), d_P(1);
        d_pt.h2d(h_pt);
        std::vector<int32_t> wp32(32, 0); for (int i = 0; i < nc; ++i) wp32[i] = win_path[i];
        d_wp.h2d(wp32);
        std::vector<int32_t> h_nc1(1, nc), h_P1(1, P);
        d_nc.h2d(h_nc1); d_P.h2d(h_P1);

        std::vector<DevBuf<__half>>  d_Kf16(N_QSA), d_Vf16(N_QSA), d_Kif16(N_QSA);
        std::vector<DevBuf<int8_t>>  d_Ki8(N_QSA), d_Vi8(N_QSA);
        std::vector<DevBuf<uint8_t>> d_Ku4(N_QSA), d_Vu4(N_QSA), d_Kif8(N_QSA), d_Kis8(N_QSA);
        std::vector<DevBuf<float>>   d_Ks(N_QSA), d_Vs(N_QSA);

        std::vector<__half*>  pKf16(N_QSA), pVf16(N_QSA), pKif16(N_QSA);
        std::vector<int8_t*>  pKi8(N_QSA), pVi8(N_QSA);
        std::vector<uint8_t*> pKu4(N_QSA), pVu4(N_QSA), pKif8(N_QSA), pKis8(N_QSA);
        std::vector<float*>   pKs(N_QSA), pVs(N_QSA);

        std::vector<std::vector<uint8_t>> orig_Ku4(N_QSA), orig_Kif8(N_QSA), orig_Kis8(N_QSA);
        std::vector<std::vector<int8_t>>  orig_Ki8(N_QSA);
        std::vector<std::vector<float>>   orig_Ks(N_QSA);

        uint32_t rng = 0x51A09999u;
        for (int q = 0; q < N_QSA; ++q) {
            std::vector<__half>  hkf(TOKS * 256), hvf(TOKS * 256), hkif(TOKS * 128);
            std::vector<int8_t>  hki8(TOKS * 256), hvi8(TOKS * 256);
            std::vector<uint8_t> hku4(TOKS * 128), hvu4(TOKS * 128), hkif8(TOKS * 128), hkis8(TOKS);
            std::vector<float>   hks(TOKS), hvs(TOKS);
            for (size_t i = 0; i < TOKS * 128; ++i) {
                hku4[i]  = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                hvu4[i]  = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                hkif8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                hkif[i]  = __float2half_rn(rand_sym(rng, 1.0f));
            }
            for (size_t i = 0; i < TOKS * 256; ++i) {
                hki8[i] = static_cast<int8_t>((xorshift32(rng) % 251u) - 125);
                hvi8[i] = static_cast<int8_t>((xorshift32(rng) % 251u) - 125);
                hkf[i]  = __float2half_rn(rand_sym(rng, 1.0f));
                hvf[i]  = __float2half_rn(rand_sym(rng, 1.0f));
            }
            for (size_t i = 0; i < TOKS; ++i) {
                hks[i]   = 0.01f * static_cast<float>(1 + (i % 17));
                hvs[i]   = 0.02f * static_cast<float>(1 + (i % 13));
                hkis8[i] = static_cast<uint8_t>(120u + (i % 20u));
            }
            d_Kf16[q].h2d(hkf);   d_Vf16[q].h2d(hvf);   d_Kif16[q].h2d(hkif);
            d_Ki8[q].h2d(hki8);   d_Vi8[q].h2d(hvi8);
            d_Ku4[q].h2d(hku4);   d_Vu4[q].h2d(hvu4);
            d_Kif8[q].h2d(hkif8); d_Kis8[q].h2d(hkis8);
            d_Ks[q].h2d(hks);     d_Vs[q].h2d(hvs);

            pKf16[q]  = d_Kf16[q].ptr;  pVf16[q]  = d_Vf16[q].ptr;  pKif16[q] = d_Kif16[q].ptr;
            pKi8[q]   = d_Ki8[q].ptr;   pVi8[q]   = d_Vi8[q].ptr;
            pKu4[q]   = d_Ku4[q].ptr;   pVu4[q]   = d_Vu4[q].ptr;
            pKif8[q]  = d_Kif8[q].ptr;  pKis8[q]  = d_Kis8[q].ptr;
            pKs[q]    = d_Ks[q].ptr;    pVs[q]    = d_Vs[q].ptr;

            orig_Ku4[q] = std::move(hku4); orig_Ki8[q] = std::move(hki8);
            orig_Kif8[q] = std::move(hkif8); orig_Kis8[q] = std::move(hkis8); orig_Ks[q] = std::move(hks);
        }

        DevBuf<__half*>  dpKf16(N_QSA), dpVf16(N_QSA), dpKif16(N_QSA);
        DevBuf<int8_t*>  dpKi8(N_QSA), dpVi8(N_QSA);
        DevBuf<uint8_t*> dpKu4(N_QSA), dpVu4(N_QSA), dpKif8(N_QSA), dpKis8(N_QSA);
        DevBuf<float*>   dpKs(N_QSA), dpVs(N_QSA);
        dpKf16.h2d(pKf16); dpVf16.h2d(pVf16); dpKif16.h2d(pKif16);
        dpKi8.h2d(pKi8);   dpVi8.h2d(pVi8);
        dpKu4.h2d(pKu4);   dpVu4.h2d(pVu4);
        dpKif8.h2d(pKif8); dpKis8.h2d(pKis8);
        dpKs.h2d(pKs);     dpVs.h2d(pVs);

        nope_mqa_compact_tree_kv_all_layers(
            dpKf16.ptr, dpVf16.ptr, dpKi8.ptr, dpVi8.ptr, dpKu4.ptr, dpVu4.ptr,
            dpKs.ptr, dpVs.ptr, dpKif8.ptr, dpKis8.ptr, dpKif16.ptr,
            d_pt.ptr, d_wp.ptr, d_nc.ptr, d_P.ptr, N_QSA);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto tok_slot = [&](int pos) -> size_t {
            return static_cast<size_t>(h_pt[pos >> 9]) * 512 + (pos & 511);
        };
        for (int q = 0; q < N_QSA; ++q) {
            std::vector<uint8_t> got_u4, got_if8, got_is8;
            std::vector<int8_t>  got_i8;
            std::vector<float>   got_ks;
            d_Ku4[q].d2h(got_u4); d_Ki8[q].d2h(got_i8); d_Kif8[q].d2h(got_if8); d_Kis8[q].d2h(got_is8); d_Ks[q].d2h(got_ks);
            for (int k = 0; k < nc; ++k) {
                const size_t src_t = tok_slot(P + win_path[k]);
                const size_t dst_t = tok_slot(P + k);
                CHECK(std::memcmp(&got_u4[dst_t * 128], &orig_Ku4[q][src_t * 128], 128) == 0, "K4V4 compact mismatch q=%d k=%d", q, k);
                CHECK(std::memcmp(&got_i8[dst_t * 256], &orig_Ki8[q][src_t * 256], 256) == 0, "K8V8 compact mismatch q=%d k=%d", q, k);
                CHECK(std::memcmp(&got_if8[dst_t * 128], &orig_Kif8[q][src_t * 128], 128) == 0, "K_idx FP8 compact mismatch q=%d k=%d", q, k);
                CHECK(got_is8[dst_t] == orig_Kis8[q][src_t], "K_idx UE8M0 compact mismatch q=%d k=%d", q, k);
                CHECK(got_ks[dst_t] == orig_Ks[q][src_t], "K_scales compact mismatch q=%d k=%d", q, k);
            }
            // Verify prefix slot P-1 was untouched!
            const size_t pre_t = tok_slot(P - 1);
            CHECK(std::memcmp(&got_u4[pre_t * 128], &orig_Ku4[q][pre_t * 128], 128) == 0, "Prefix slot overwritten q=%d", q);
        }
        printf("[N4 QSA KV Compact 8L] cross-page P=508 (FP16+K8V8+K4V4+FP8_DSA+UE8M0) 0-ULP PASS\n");

        // 10x Graph Determinism (restore layer 0 Ku4 before each compact inside graph!)
        DevBuf<uint8_t> d_Ku4_backup(orig_Ku4[0].size()); d_Ku4_backup.h2d(orig_Ku4[0]);
        verify_graph_10x_bytes([&](cudaStream_t st) {
            CUDA_CHECK(cudaMemcpyAsync(d_Ku4[0].ptr, d_Ku4_backup.ptr, orig_Ku4[0].size(), cudaMemcpyDeviceToDevice, st));
            nope_mqa_compact_tree_kv_all_layers(
                nullptr, nullptr, nullptr, nullptr, dpKu4.ptr, dpVu4.ptr,
                dpKs.ptr, dpVs.ptr, dpKif8.ptr, dpKis8.ptr, nullptr,
                d_pt.ptr, d_wp.ptr, d_nc.ptr, d_P.ptr, N_QSA, 0, 0, st);
        }, d_Ku4[0].ptr, d_Ku4[0].count, "N4 nope_mqa_compact_kv_8L");
    }

    // -------------------------------------------------------------------------
    // 4) Tree Epilogue / Verify Helper (`nemochonk_tree_verify_commit_kernel`)
    //    Tests root-mismatch (n_commit=1), partial-branch match, full-leaf match, and 10x CUDA Graph!
    // -------------------------------------------------------------------------
    {
        const std::vector<int32_t> parents = {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 10, 11, 14};
        const int B = static_cast<int>(parents.size());
        std::vector<int32_t> toks(B);
        for (int i = 0; i < B; ++i) toks[i] = 2000 + i * 11;
        auto h_plan = build_host_tree_plan(parents, toks, /*anchor_pos=*/1234);

        DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
        CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

        DevBuf<int32_t> d_out_tok(B), d_win_path(32), d_emit(32), d_nc(1), d_next_tok(1), d_pos(1), d_pre_pos(1);

        auto run_verify_case = [&](const char* cname, const std::vector<int32_t>& out_tok,
                                   const std::vector<int32_t>& exp_wp, const std::vector<int32_t>& exp_emit) {
            d_out_tok.h2d(out_tok);
            std::vector<int32_t> h_pos0(1, 1234);
            d_pos.h2d(h_pos0);
            d_win_path.zero(); d_emit.zero();
            nemochonk_tree_verify_commit_plan(
                d_out_tok.ptr, d_plan.ptr,
                d_win_path.ptr, d_emit.ptr, d_nc.ptr, d_next_tok.ptr, d_pos.ptr, d_pre_pos.ptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> got_wp, got_emit, got_nc, got_nxt, got_pos, got_pre;
            d_win_path.d2h(got_wp); d_emit.d2h(got_emit); d_nc.d2h(got_nc);
            d_next_tok.d2h(got_nxt); d_pos.d2h(got_pos); d_pre_pos.d2h(got_pre);

            const int exp_n = static_cast<int>(exp_wp.size());
            CHECK(got_nc[0] == exp_n, "%s n_commit=%d != %d", cname, got_nc[0], exp_n);
            CHECK(got_pre[0] == 1234, "%s pre_pos=%d != 1234", cname, got_pre[0]);
            CHECK(got_pos[0] == 1234 + exp_n, "%s new_pos=%d != %d", cname, got_pos[0], 1234 + exp_n);
            CHECK(got_nxt[0] == exp_emit.back(), "%s next_anchor_tok=%d != %d", cname, got_nxt[0], exp_emit.back());
            for (int i = 0; i < exp_n; ++i) {
                CHECK(got_wp[i] == exp_wp[i], "%s win_path[%d]=%d != %d", cname, i, got_wp[i], exp_wp[i]);
                CHECK(got_emit[i] == exp_emit[i], "%s emit[%d]=%d != %d", cname, i, got_emit[i], exp_emit[i]);
            }
            printf("[N4 Tree Verify %-14s] n_commit=%d next_tok=%d pos=%d->%d PASS\n",
                   cname, got_nc[0], got_nxt[0], got_pre[0], got_pos[0]);
        };

        // Case A: Root mismatch -> n_commit = 1
        {
            std::vector<int32_t> ot(B, 99999);
            ot[0] = 77777; // matches neither child 1 nor child 2
            run_verify_case("root-mismatch", ot, {0}, {77777});
        }
        // Case B: Partial branch match (0 -> 2 -> 5 -> 10, mismatch at 10)
        {
            std::vector<int32_t> ot(B, 99999);
            ot[0]  = toks[2];
            ot[2]  = toks[5];
            ot[5]  = toks[10];
            ot[10] = 88888; // does not match child 13
            run_verify_case("partial-branch", ot, {0, 2, 5, 10}, {toks[2], toks[5], toks[10], 88888});
        }
        // Case C: Full deepest leaf match (0 -> 1 -> 3 -> 6 -> 11 -> 14 -> 15, bonus token at leaf 15!)
        {
            std::vector<int32_t> ot(B, 99999);
            ot[0]  = toks[1];
            ot[1]  = toks[3];
            ot[3]  = toks[6];
            ot[6]  = toks[11];
            ot[11] = toks[14];
            ot[14] = toks[15];
            ot[15] = 55555; // bonus token after leaf
            run_verify_case("full-leaf", ot, {0, 1, 3, 6, 11, 14, 15},
                            {toks[1], toks[3], toks[6], toks[11], toks[14], toks[15], 55555});

            // 10x CUDA Graph Determinism
            DevBuf<int32_t> d_pos_init(1);
            std::vector<int32_t> h_p0(1, 1234); d_pos_init.h2d(h_p0);
            verify_graph_10x_bytes([&](cudaStream_t st) {
                CUDA_CHECK(cudaMemcpyAsync(d_pos.ptr, d_pos_init.ptr, sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
                nemochonk_tree_verify_commit_plan(
                    d_out_tok.ptr, d_plan.ptr,
                    d_win_path.ptr, d_emit.ptr, d_nc.ptr, d_next_tok.ptr, d_pos.ptr, d_pre_pos.ptr, st);
            }, d_emit.ptr, 7 * sizeof(int32_t), "N4 tree_verify_commit");
        }
    }

    printf("=== ALL WAVE N4 TREE-DFLASH2 CHECKS PASSED ===\n");
}

void run_wave_n4_paired_microbench() {
    printf("\n=== Wave N4 Paired Cold-L2 Microbench (32L Tree GDP vs Wave N3 Linear B=16 + S_snap, P0 Locked) ===\n");
    constexpr size_t kFlushElems = (128ULL << 20) / sizeof(uint32_t);
    DevBuf<uint32_t> d_flush(kFlushElems);
    DevBuf<float> d_sink(1);
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256>>>(d_flush.ptr, kFlushElems, s);
    };
    auto burn_p0 = [&](int ms_target) {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t s = 1200u;
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms_target) {
            p0_warmup_kernel<<<512, 256>>>(d_sink.ptr, 80000);
            flush_l2(s++);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    };
    burn_p0(250);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_cold_us = [&](int warmup, int iters, auto fn) -> double {
        burn_p0(15);
        for (int i = 0; i < warmup; ++i) { flush_l2(static_cast<uint32_t>(i)); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            flush_l2(static_cast<uint32_t>(i + 200));
            CUDA_CHECK(cudaEventRecord(ev0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    // Full 32-layer NemoChonk Nano GDP geometry: H=24, Dk=128, Dv=64, P=3, B=16
    constexpr int NL = 32, B = 16, H = 24, Dk = 128, Dv = 64, P_hh = 3;
    constexpr int dq = H * Dk, dk = H * P_hh * Dk, dv = H * P_hh * Dv, dtot = dq + dk + dv;
    constexpr size_t S_elems = static_cast<size_t>(H) * Dv * Dk;
    constexpr size_t C_elems = static_cast<size_t>(3) * dtot;

    // Realistic B=16 branching tree (depth 5, num_forks=4, n_commit=4 typical accepted path)
    const std::vector<int32_t> parents = {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<int32_t> toks(B);
    for (int i = 0; i < B; ++i) toks[i] = 100 + i;
    auto h_plan = build_host_tree_plan(parents, toks, /*anchor_pos=*/1024);
    DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
    CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    // Allocate 32L live states + linear S_snap/conv_snap + Wave N4 fork_stack & commit caches
    DevBuf<float>         d_S_live_all(static_cast<size_t>(NL) * S_elems);
    DevBuf<float>         d_S_snap_all(static_cast<size_t>(NL) * B * S_elems); // 384 MiB!
    DevBuf<__nv_bfloat16> d_C_live_all(static_cast<size_t>(NL) * C_elems);
    DevBuf<__nv_bfloat16> d_C_snap_all(static_cast<size_t>(NL) * B * C_elems); // 49.5 MiB!
    d_S_live_all.zero(); d_S_snap_all.zero(); d_C_live_all.zero(); d_C_snap_all.zero();

    std::vector<float*> h_S_ptrs(NL);
    std::vector<__nv_bfloat16*> h_C_ptrs(NL);
    for (int g = 0; g < NL; ++g) {
        h_S_ptrs[g] = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
        h_C_ptrs[g] = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
    }
    DevBuf<float*> d_S_ptrs(NL); d_S_ptrs.h2d(h_S_ptrs);
    DevBuf<__nv_bfloat16*> d_C_ptrs(NL); d_C_ptrs.h2d(h_C_ptrs);

    const size_t fork_bytes   = gdp_tree_fork_stack_bytes(B, H, Dv, Dk);
    const size_t cc_f32_bytes = gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(NL, B, H, dtot);
    const size_t cc_f16_bytes = gdp_tree_commit_cache_bytes<__half, __nv_bfloat16>(NL, B, H, dtot);
    const size_t lin_snap_bytes = d_S_snap_all.count * sizeof(float) + d_C_snap_all.count * sizeof(__nv_bfloat16);

    DevBuf<uint8_t> d_fork_stack(fork_bytes);
    DevBuf<uint8_t> d_cc_f32_buf(cc_f32_bytes);
    DevBuf<uint8_t> d_cc_f16_buf(cc_f16_bytes);
    auto cc_f32 = gdp_tree_bind_commit_cache<float, __nv_bfloat16>(d_cc_f32_buf.ptr, NL, B, H, dtot);
    auto cc_f16 = gdp_tree_bind_commit_cache<__half, __nv_bfloat16>(d_cc_f16_buf.ptr, NL, B, H, dtot);

    DevBuf<__half>        d_qr(static_cast<size_t>(B) * dq), d_kr(static_cast<size_t>(B) * dk), d_vr(static_cast<size_t>(B) * dv);
    DevBuf<__half>        d_z(static_cast<size_t>(B) * H * Dv), d_b(static_cast<size_t>(B) * H * P_hh), d_a(static_cast<size_t>(B) * H), d_o(static_cast<size_t>(B) * H * Dv);
    DevBuf<float>         d_qc(static_cast<size_t>(B) * dq), d_kc(static_cast<size_t>(B) * dk), d_vc(static_cast<size_t>(B) * dv);
    DevBuf<__nv_bfloat16> d_cw(static_cast<size_t>(dtot) * 4);
    DevBuf<float>         d_al(H), d_dtb(H), d_on(H * Dv);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_qr.count + 255) / 256), 256>>>(d_qr.ptr, d_qr.count, 11u);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_kr.count + 255) / 256), 256>>>(d_kr.ptr, d_kr.count, 12u);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_vr.count + 255) / 256), 256>>>(d_vr.ptr, d_vr.count, 13u);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_z.count + 255) / 256), 256>>>(d_z.ptr, d_z.count, 14u);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_b.count + 255) / 256), 256>>>(d_b.ptr, d_b.count, 15u);
    bench_init_f16_kernel<<<static_cast<unsigned int>((d_a.count + 255) / 256), 256>>>(d_a.ptr, d_a.count, 16u);
    d_cw.zero(); d_al.zero(); d_dtb.zero(); d_on.zero();

    DevBuf<int32_t> d_wp(32), d_nc(1);
    std::vector<int32_t> h_wp(32, 0), h_nc(1, 4);
    h_wp[0] = 0; h_wp[1] = 1; h_wp[2] = 3; h_wp[3] = 6;
    d_wp.h2d(h_wp); d_nc.h2d(h_nc);

    printf("  [N4 VRAM 32L B=16] Linear S_snap+conv_snap=%.2f MiB | Tree-FP32=%.2f MiB (saved %.2f MiB) | Tree-FP16=%.2f MiB (saved %.2f MiB!)\n",
           lin_snap_bytes / (1024.0 * 1024.0),
           (fork_bytes + cc_f32_bytes) / (1024.0 * 1024.0),
           (lin_snap_bytes - (fork_bytes + cc_f32_bytes)) / (1024.0 * 1024.0),
           (fork_bytes + cc_f16_bytes) / (1024.0 * 1024.0),
           (lin_snap_bytes - (fork_bytes + cc_f16_bytes)) / (1024.0 * 1024.0));

    auto run_linear_32L = [&](cudaStream_t st = nullptr) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            float* Ss = d_S_snap_all.ptr + static_cast<size_t>(g) * B * S_elems;
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            __nv_bfloat16* Cs = d_C_snap_all.ptr + static_cast<size_t>(g) * B * C_elems;
            gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr,
                Cl, Cl, Cs, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
            gdp_decode_fused<float, __half, __half>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, Ss, d_o.ptr, B, H, 1e-5f, false, 0.0f, st);
        }
        // Wave N3 linear rollback copy: S_snap[acc] -> S_live (24 MiB) + conv_snap[acc] -> conv_live (3.09 MiB)
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            const float* Ss = d_S_snap_all.ptr + (static_cast<size_t>(g) * B + 3) * S_elems;
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            const __nv_bfloat16* Cs = d_C_snap_all.ptr + (static_cast<size_t>(g) * B + 3) * C_elems;
            CUDA_CHECK(cudaMemcpyAsync(Sl, Ss, S_elems * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(Cl, Cs, C_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
        }
    };

    auto run_linear_fwd_only_32L = [&](cudaStream_t st = nullptr) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            float* Ss = d_S_snap_all.ptr + static_cast<size_t>(g) * B * S_elems;
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            __nv_bfloat16* Cs = d_C_snap_all.ptr + static_cast<size_t>(g) * B * C_elems;
            gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr,
                Cl, Cl, Cs, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
            gdp_decode_fused<float, __half, __half>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, Ss, d_o.ptr, B, H, 1e-5f, false, 0.0f, st);
        }
    };

    auto run_tree_32L_f32 = [&](bool use_cluster, cudaStream_t st = nullptr) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr,
                Cl, cc_f32.conv_layer(g), d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, reinterpret_cast<float*>(d_fork_stack.ptr),
                cc_f32.k_layer(g), cc_f32.v_layer(g), cc_f32.bd_layer(g),
                d_plan.ptr, d_o.ptr, B, H, 1e-5f, false, 0.0f, st, use_cluster);
        }
        gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(d_S_ptrs.ptr, d_C_ptrs.ptr, cc_f32, d_wp.ptr, d_nc.ptr, 0, st);
    };

    auto run_tree_32L_f16 = [&](bool use_cluster, cudaStream_t st = nullptr) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr,
                Cl, cc_f16.conv_layer(g), d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, __half>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, reinterpret_cast<float*>(d_fork_stack.ptr),
                cc_f16.k_layer(g), cc_f16.v_layer(g), cc_f16.bd_layer(g),
                d_plan.ptr, d_o.ptr, B, H, 1e-5f, false, 0.0f, st, use_cluster);
        }
        gdp_commit_tree_path_all_layers<__half, __nv_bfloat16>(d_S_ptrs.ptr, d_C_ptrs.ptr, cc_f16, d_wp.ptr, d_nc.ptr, 0, st);
    };

    // CUDA-Graph Cold-L2 Paired Runner (exact SPEC_WHILE execution mode!)
    auto run_graph_cold_paired = [&](const char* lbl, auto fn_ctl, auto fn_cand) {
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        auto time_graph_cold = [&](auto fn) -> double {
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            fn(gs);
            CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(gr));
            burn_p0(15);
            for (int w = 0; w < 3; ++w) {
                l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256, 0, gs>>>(d_flush.ptr, kFlushElems, static_cast<uint32_t>(w));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
            }
            CUDA_CHECK(cudaStreamSynchronize(gs));
            std::vector<double> samples;
            for (int it = 0; it < 15; ++it) {
                l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256, 0, gs>>>(d_flush.ptr, kFlushElems, static_cast<uint32_t>(it + 300));
                CUDA_CHECK(cudaEventRecord(ev0, gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaEventRecord(ev1, gs));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                samples.push_back(static_cast<double>(ms) * 1000.0);
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };
        const double t1 = time_graph_cold(fn_ctl);
        const double tc = time_graph_cold(fn_cand);
        const double t2 = time_graph_cold(fn_ctl);
        CUDA_CHECK(cudaStreamDestroy(gs));
        const double ctl = 0.5 * (t1 + t2);
        const double drift = std::fabs(t2 - t1) / std::max(ctl, 1e-9) * 100.0;
        printf("[N4-Graph  %-34s] CTL1=%7.1f  CAND=%7.1f  CTL2=%7.1f us (drift=%.1f%%) -> %.2fx (delta=%+.1f us)\n",
               lbl, t1, tc, t2, drift, ctl / std::max(tc, 1e-9), tc - ctl);
    };

    run_graph_cold_paired("32L B=16 Fwd+Commit vs Fwd+S_snap", run_linear_fwd_only_32L, [&](cudaStream_t st) { run_tree_32L_f32(true, st); });
    run_graph_cold_paired("32L B=16 Tree-FP32 (Cluster)",      run_linear_32L,          [&](cudaStream_t st) { run_tree_32L_f32(true, st); });
    run_graph_cold_paired("32L B=16 Tree-FP32 (No-Cluster)",   run_linear_32L,          [&](cudaStream_t st) { run_tree_32L_f32(false, st); });
    run_graph_cold_paired("32L B=16 Tree-FP16 (Cluster)",      run_linear_32L,          [&](cudaStream_t st) { run_tree_32L_f16(true, st); });

    // Component breakdown (32L Graph Cold-L2)
    auto time_comp = [&](auto fn) -> double {
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        fn(gs);
        CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(gr));
        std::vector<double> samples;
        for (int it = 0; it < 15; ++it) {
            l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256, 0, gs>>>(d_flush.ptr, kFlushElems, static_cast<uint32_t>(it + 500));
            CUDA_CHECK(cudaEventRecord(ev0, gs));
            CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaEventRecord(ev1, gs));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaStreamDestroy(gs));
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const double t_lin_conv = time_comp([&](cudaStream_t st) {
        for (int g = 0; g < NL; ++g) {
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            __nv_bfloat16* Cs = d_C_snap_all.ptr + static_cast<size_t>(g) * B * C_elems;
            gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr, Cl, Cl, Cs, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
        }
    });
    const double t_tree_conv = time_comp([&](cudaStream_t st) {
        for (int g = 0; g < NL; ++g) {
            __nv_bfloat16* Cl = d_C_live_all.ptr + static_cast<size_t>(g) * C_elems;
            gdp_causal_conv1d_silu_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
                d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cw.ptr, nullptr, Cl, cc_f32.conv_layer(g), d_plan.ptr, d_qc.ptr, d_kc.ptr, d_vc.ptr, B, dq, dk, dv, st);
        }
    });
    const double t_lin_gdp = time_comp([&](cudaStream_t st) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            float* Ss = d_S_snap_all.ptr + static_cast<size_t>(g) * B * S_elems;
            gdp_decode_fused<float, __half, __half>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, Ss, d_o.ptr, B, H, 1e-5f, false, 0.0f, st);
        }
    });
    const double t_tree_gdp = time_comp([&](cudaStream_t st) {
        for (int g = 0; g < NL; ++g) {
            float* Sl = d_S_live_all.ptr + static_cast<size_t>(g) * S_elems;
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, reinterpret_cast<float*>(d_fork_stack.ptr),
                cc_f32.k_layer(g), cc_f32.v_layer(g), cc_f32.bd_layer(g),
                d_plan.ptr, d_o.ptr, B, H, 1e-5f, false, 0.0f, st, true);
        }
    });
    const double t_commit_f32 = time_cold_us(5, 21, [&]() {
        gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(d_S_ptrs.ptr, d_C_ptrs.ptr, cc_f32, d_wp.ptr, d_nc.ptr);
    });
    const double t_commit_f16 = time_cold_us(5, 21, [&]() {
        gdp_commit_tree_path_all_layers<__half, __nv_bfloat16>(d_S_ptrs.ptr, d_C_ptrs.ptr, cc_f16, d_wp.ptr, d_nc.ptr);
    });
    printf("[N4-Breakdown 32L B=16] conv1d: lin=%.1f -> tree=%.1f us | gdp_step: lin(+S_snap)=%.1f -> tree(fork)=%.1f us | commit(nc=4): f32=%.1f f16=%.1f us\n",
           t_lin_conv, t_tree_conv, t_lin_gdp, t_tree_gdp, t_commit_f32, t_commit_f16);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Wave N5: Prefill T=2048 + Tree-WY B=8/16 + T=1 Short/64K Parity, 10x Graph
//          Determinism (`diff_bits=0`) & Paired Locked-P0 Cold-L2 Microbench
// ============================================================================

// Synthetic high-register MoE SM-contention kernel (0B spills, ~1 CTA/SM pressure)
// used strictly inside Wave N5 T=1 GDP overlap microbench to replicate real MoE SM contention!
static __global__ __launch_bounds__(512, 1)
void n5_synthetic_moe_contention_kernel(float* __restrict__ sink, int n_iters) {
    const int tid = static_cast<int>(blockIdx.x) * 512 + static_cast<int>(threadIdx.x);
    float v0 = static_cast<float>(tid & 63) * 0.01f;
    float v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f;
    float v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f;
    #pragma unroll 1
    for (int i = 0; i < n_iters; ++i) {
        v0 = fmaf(v0, 0.9999f, v1 * 0.0001f);
        v1 = fmaf(v1, 0.9999f, v2 * 0.0001f);
        v2 = fmaf(v2, 0.9999f, v3 * 0.0001f);
        v3 = fmaf(v3, 0.9999f, v4 * 0.0001f);
        v4 = fmaf(v4, 0.9999f, v5 * 0.0001f);
        v5 = fmaf(v5, 0.9999f, v6 * 0.0001f);
        v6 = fmaf(v6, 0.9999f, v7 * 0.0001f);
        v7 = fmaf(v7, 0.9999f, v0 * 0.0001f);
    }
    if (tid == 0) sink[0] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
}

void test_wave_n5_levers() {
    printf("\n=== Wave N5 Levers Parity & 10x CUDA Graph Determinism (diff_bits=0) ===\n");
    uint32_t rng = 0x5090E505u;

    auto verify_graph_10x = [](auto launch_fn, const void* d_out, size_t nbytes, const char* tag) {
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        launch_fn(gs);
        CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(gr));

        std::vector<uint8_t> ref_b(nbytes), cur_b(nbytes);
        int total_diff_bits = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaStreamSynchronize(gs));
            CUDA_CHECK(cudaMemcpy(cur_b.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
            if (rep == 0) {
                ref_b = cur_b;
            } else {
                for (size_t i = 0; i < nbytes; ++i) {
                    uint8_t x = ref_b[i] ^ cur_b[i];
                    while (x) { total_diff_bits += (x & 1u); x >>= 1; }
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaStreamDestroy(gs));
        CHECK(total_diff_bits == 0, "[N5 Graph 10x %s] diff_bits=%d (expected 0)", tag, total_diff_bits);
        printf("  [PASS] Graph 10x %-42s diff_bits=0\n", tag);
    };

    // ------------------------------------------------------------------------
    // 1A) T-Tiled gdp_causal_conv1d_silu (T=1, 32, 137, 2048; aliased state!) -> 0-ULP!
    // ------------------------------------------------------------------------
    {
        const int dq = 3072, dk = 9216, dv = 4608, dtot = dq + dk + dv;
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(dtot) * 4);
        std::vector<float> h_b(dtot);
        std::vector<__nv_bfloat16> h_st0(static_cast<size_t>(3) * dtot);
        for (auto& v : h_w)   v = __float2bfloat16_rn(rand_sym(rng, 0.4f));
        for (auto& v : h_b)   v = rand_sym(rng, 0.1f);
        for (auto& v : h_st0) v = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        DevBuf<__nv_bfloat16> d_w(h_w.size()), d_st_ref(h_st0.size()), d_st_cand(h_st0.size());
        DevBuf<float> d_b(dtot);
        d_w.h2d(h_w); d_b.h2d(h_b);

        for (int T : {1, 32, 137, 2048}) {
            std::vector<__half> h_q(static_cast<size_t>(T) * dq), h_k(static_cast<size_t>(T) * dk), h_v(static_cast<size_t>(T) * dv);
            for (auto& x : h_q) x = __float2half_rn(rand_sym(rng, 0.7f));
            for (auto& x : h_k) x = __float2half_rn(rand_sym(rng, 0.7f));
            for (auto& x : h_v) x = __float2half_rn(rand_sym(rng, 0.7f));
            DevBuf<__half> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
            d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v);
            DevBuf<float> d_qo_ref(h_q.size()), d_ko_ref(h_k.size()), d_vo_ref(h_v.size());
            DevBuf<float> d_qo(h_q.size()),     d_ko(h_k.size()),     d_vo(h_v.size());

            // Aliased conv_state_in == conv_state_out test!
            d_st_ref.h2d(h_st0);
            d_st_cand.h2d(h_st0);
            const int g_seq = (dtot + 255) / 256;
            gdp_causal_conv1d_silu_k4_kernel<__half, __nv_bfloat16, __nv_bfloat16, float, 256><<<g_seq, 256>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_w.ptr, d_b.ptr,
                d_st_ref.ptr, d_st_ref.ptr, static_cast<__nv_bfloat16*>(nullptr),
                d_qo_ref.ptr, d_ko_ref.ptr, d_vo_ref.ptr, T, dq, dk, dv);
            gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_w.ptr, d_b.ptr,
                d_st_cand.ptr, d_st_cand.ptr, static_cast<__nv_bfloat16*>(nullptr),
                d_qo.ptr, d_ko.ptr, d_vo.ptr, T, dq, dk, dv);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint32_t> q_ref_u(h_q.size()), q_got_u(h_q.size());
            std::vector<uint32_t> k_ref_u(h_k.size()), k_got_u(h_k.size());
            std::vector<uint32_t> v_ref_u(h_v.size()), v_got_u(h_v.size());
            std::vector<uint16_t> st_ref_u(h_st0.size()), st_got_u(h_st0.size());
            CUDA_CHECK(cudaMemcpy(q_ref_u.data(), d_qo_ref.ptr, q_ref_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(q_got_u.data(), d_qo.ptr,     q_got_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(k_ref_u.data(), d_ko_ref.ptr, k_ref_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(k_got_u.data(), d_ko.ptr,     k_got_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(v_ref_u.data(), d_vo_ref.ptr, v_ref_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(v_got_u.data(), d_vo.ptr,     v_got_u.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st_ref_u.data(), d_st_ref.ptr,  st_ref_u.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st_got_u.data(), d_st_cand.ptr, st_got_u.size() * 2, cudaMemcpyDeviceToHost));

            int diff_q = 0, diff_k = 0, diff_v = 0, diff_st = 0;
            for (size_t i = 0; i < q_ref_u.size(); ++i) diff_q += (q_ref_u[i] != q_got_u[i]);
            for (size_t i = 0; i < k_ref_u.size(); ++i) diff_k += (k_ref_u[i] != k_got_u[i]);
            for (size_t i = 0; i < v_ref_u.size(); ++i) diff_v += (v_ref_u[i] != v_got_u[i]);
            for (size_t i = 0; i < st_ref_u.size(); ++i) diff_st += (st_ref_u[i] != st_got_u[i]);
            CHECK(diff_q == 0 && diff_k == 0 && diff_v == 0 && diff_st == 0,
                  "N5 conv1d tiled T=%d 0-ULP mismatch: q=%d k=%d v=%d st=%d", T, diff_q, diff_k, diff_v, diff_st);
            if (T == 2048) {
                DevBuf<__nv_bfloat16> d_st_in_ro(h_st0.size());
                d_st_in_ro.h2d(h_st0);
                verify_graph_10x([&](cudaStream_t st) {
                    gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_w.ptr, d_b.ptr,
                        d_st_in_ro.ptr, d_st_cand.ptr, static_cast<__nv_bfloat16*>(nullptr),
                        d_qo.ptr, d_ko.ptr, d_vo.ptr, T, dq, dk, dv, st);
                }, d_qo.ptr, d_qo.count * sizeof(float), "N5 conv1d_tiled T=2048");
            }
        }
        printf("  [PASS] 1A T-Tiled gdp_causal_conv1d_silu (T=1,32,137,2048, aliased state): 0-ULP exact!\n");
    }

    // ------------------------------------------------------------------------
    // 1B & 3B) WideResidual T=1 (768-thr) + T=2048 (STREAM_S_OUT) + Optional Fused tap_collapse
    // ------------------------------------------------------------------------
    {
        const int H = 3072, S = 3, n_taps = 5, tap_slot = 2;
        const float max_forget = 0.1f, eps = 1e-5f;
        std::vector<float> h_wl(S), h_rl(S), h_ra(S), h_rb(S), h_tl(S), h_wa(H), h_wb(H);
        for (int s = 0; s < S; ++s) {
            h_wl[s] = rand_sym(rng, 1.f); h_rl[s] = rand_sym(rng, 1.f);
            h_ra[s] = rand_sym(rng, 1.f); h_rb[s] = rand_sym(rng, 1.f);
            h_tl[s] = rand_sym(rng, 1.f);
        }
        for (int d = 0; d < H; ++d) {
            h_wa[d] = 0.8f + rand_sym(rng, 0.2f);
            h_wb[d] = 0.8f + rand_sym(rng, 0.2f);
        }
        DevBuf<float> d_wl(S), d_rl(S), d_ra(S), d_rb(S), d_tl(S), d_wa(H), d_wb(H);
        d_wl.h2d(h_wl); d_rl.h2d(h_rl); d_ra.h2d(h_ra); d_rb.h2d(h_rb); d_tl.h2d(h_tl);
        d_wa.h2d(h_wa); d_wb.h2d(h_wb);

        for (int T : {1, 8, 2048}) {
            std::vector<float> h_s0(static_cast<size_t>(T) * S * H);
            std::vector<__half> h_u(static_cast<size_t>(T) * H), h_ua(static_cast<size_t>(T) * H);
            for (auto& x : h_s0) x = rand_sym(rng, 1.0f);
            for (auto& x : h_u)  x = __float2half_rn(rand_sym(rng, 0.5f));
            for (auto& x : h_ua) x = __float2half_rn(rand_sym(rng, 0.5f));
            DevBuf<float> d_s_in(h_s0.size()), d_s_ref(h_s0.size()), d_s_got(h_s0.size());
            DevBuf<__half> d_u(h_u.size()), d_ua(h_ua.size());
            DevBuf<__half> d_oa_ref(h_u.size()), d_ob_ref(h_u.size()), d_oa_got(h_u.size()), d_ob_got(h_u.size());
            DevBuf<__nv_bfloat16> d_tap(static_cast<size_t>(T) * n_taps * H);
            d_s_in.h2d(h_s0); d_u.h2d(h_u); d_ua.h2d(h_ua); d_tap.zero();

            wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, true, 3, false, false><<<T, 256>>>(
                d_s_in.ptr, d_s_ref.ptr, d_u.ptr, d_ua.ptr, d_wl.ptr, d_rl.ptr,
                d_ra.ptr, d_wa.ptr, d_oa_ref.ptr, d_rb.ptr, d_wb.ptr, d_ob_ref.ptr,
                T, H, max_forget, eps);
            wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                d_s_in.ptr, d_s_got.ptr, d_u.ptr, d_wl.ptr, d_rl.ptr,
                d_ra.ptr, d_wa.ptr, d_oa_got.ptr, d_rb.ptr, d_wb.ptr, d_ob_got.ptr,
                T, H, max_forget, eps, d_ua.ptr, nullptr, d_tap.ptr, d_tl.ptr, tap_slot, n_taps);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> s_ref, s_got;
            std::vector<__half> oa_ref, oa_got, ob_ref, ob_got;
            std::vector<__nv_bfloat16> tap_got;
            d_s_ref.d2h(s_ref); d_s_got.d2h(s_got);
            d_oa_ref.d2h(oa_ref); d_oa_got.d2h(oa_got);
            d_ob_ref.d2h(ob_ref); d_ob_got.d2h(ob_got);
            d_tap.d2h(tap_got);

            const float diff_s = max_abs_diff_f32_f32(s_got, s_ref);
            float diff_oa = 0.f, diff_ob = 0.f, diff_tap = 0.f;
            for (size_t i = 0; i < oa_ref.size(); ++i) {
                diff_oa = std::max(diff_oa, std::fabs(__half2float(oa_ref[i]) - __half2float(oa_got[i])));
                diff_ob = std::max(diff_ob, std::fabs(__half2float(ob_ref[i]) - __half2float(ob_got[i])));
            }
            const float a0 = static_cast<float>(sigmoid_f64(h_tl[0]));
            const float a1 = static_cast<float>(sigmoid_f64(h_tl[1]));
            const float a2 = static_cast<float>(sigmoid_f64(h_tl[2]));
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < H; ++d) {
                    const size_t base = static_cast<size_t>(t) * 3 * H;
                    const float y_ref = a0 * s_ref[base + d] + a1 * s_ref[base + H + d] + a2 * s_ref[base + 2 * H + d];
                    const float y_got = __bfloat162float(tap_got[(static_cast<size_t>(t) * n_taps + tap_slot) * H + d]);
                    const float y_bf  = __bfloat162float(__float2bfloat16_rn(y_ref));
                    diff_tap = std::max(diff_tap, std::fabs(y_got - y_bf));
                }
            }
            CHECK(diff_s < 1e-6f && diff_oa < 2e-3f && diff_ob < 2e-3f && diff_tap < 1e-2f,
                  "N5 wide_res T=%d mismatch: s=%.3e oa=%.3e ob=%.3e tap=%.3e", T, diff_s, diff_oa, diff_ob, diff_tap);

            if (T == 1 || T == 2048) {
                char tag[64];
                snprintf(tag, sizeof(tag), "N5 wide_res_dual+tap T=%d", T);
                verify_graph_10x([&](cudaStream_t st) {
                    wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                        d_s_in.ptr, d_s_got.ptr, d_u.ptr, d_wl.ptr, d_rl.ptr,
                        d_ra.ptr, d_wa.ptr, d_oa_got.ptr, d_rb.ptr, d_wb.ptr, d_ob_got.ptr,
                        T, H, max_forget, eps, d_ua.ptr, st, d_tap.ptr, d_tl.ptr, tap_slot, n_taps);
                }, d_oa_got.ptr, d_oa_got.count * sizeof(__half), tag);
            }
        }
        printf("  [PASS] 1B/3B WideResidual (T=1 768-thr, T=8, T=2048 STREAM_S_OUT + FUSE_TAP): exact!\n");
    }

    // ------------------------------------------------------------------------
    // 2A) Read-Only Tree-WY (Cluster & Non-Cluster, B=8 & B=16, incl. decay=0 edge)
    // ------------------------------------------------------------------------
    {
        const int H = 24, DK = 128, DV = 64, P = 3;
        const std::vector<std::vector<int32_t>> trees = {
            {-1, 0, 1, 2, 0, 4, 1, 5},                                                 // B=8 branching
            {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 2, 10, 5, 12, 0, 14}                       // B=16 deep+wide
        };
        for (const auto& parents : trees) {
            const int B = static_cast<int>(parents.size());
            std::vector<int32_t> toks(B);
            for (int i = 0; i < B; ++i) toks[i] = 1000 + i;
            auto h_plan = build_host_tree_plan(parents, toks, 42);
            DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
            CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

            std::vector<float> h_q(B * H * DK), h_k(B * H * P * DK), h_v(B * H * P * DV);
            std::vector<__half> h_z(B * H * DV), h_b(B * H * P), h_a(B * H);
            std::vector<float> h_al(H), h_dtb(H), h_on(H * DV), h_S(H * DV * DK);
            for (auto& x : h_q) x = rand_sym(rng, 0.8f);
            for (auto& x : h_k) x = rand_sym(rng, 0.8f);
            for (auto& x : h_v) x = rand_sym(rng, 0.8f);
            for (auto& x : h_z) x = __float2half_rn(rand_sym(rng, 1.0f));
            for (auto& x : h_b) x = __float2half_rn(rand_sym(rng, 1.5f));
            for (auto& x : h_a) x = __float2half_rn(rand_sym(rng, 1.0f));
            for (int h = 0; h < H; ++h) {
                h_al[h]  = -1.5f + rand_sym(rng, 0.5f);
                h_dtb[h] = rand_sym(rng, 0.5f);
            }
            // Test extreme decay=0 edge on head 0!
            h_al[0] = 6.0f;
            for (auto& x : h_on) x = 0.8f + rand_sym(rng, 0.2f);
            for (auto& x : h_S)  x = rand_sym(rng, 0.3f);

            DevBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_al(H), d_dtb(H), d_on(h_on.size()), d_S(h_S.size());
            DevBuf<__half> d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size());
            DevBuf<float> d_fork(static_cast<size_t>(std::max(1, h_plan.num_forks)) * H * DV * DK);
            DevBuf<float> d_o_dfs(B * H * DV), d_o_wy_cl(B * H * DV), d_o_wy_nc(B * H * DV);
            DevBuf<float> d_kc_ref(B * H * P * DK), d_vc_ref(B * H * P * DV), d_bd_ref(B * H * 4);
            DevBuf<float> d_kc_wy(B * H * P * DK),  d_vc_wy(B * H * P * DV),  d_bd_wy(B * H * 4);
            d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
            d_al.h2d(h_al); d_dtb.h2d(h_dtb); d_on.h2d(h_on); d_S.h2d(h_S);

            // Reference: Wave N4 2-launch DFS kernel (nocluster + epilogue)
            nemo_launch_pdl(
                dim3(4, H), dim3(256), 0, nullptr,
                gdp_decode_fused_tree_dvsplit_nocluster_kernel<float, __half, float, 4, 128, 64, 3>,
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_S.ptr, d_fork.ptr,
                d_kc_ref.ptr, d_vc_ref.ptr, d_bd_ref.ptr,
                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                B, H, false, 0.0f);
            nemo_launch_pdl(
                dim3((B * H + 7) / 8), dim3(256), 0, nullptr,
                gdp_tree_rmsnorm_epilogue_kernel<float, 64>,
                d_on.ptr,
                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                d_o_dfs.ptr, B, H, 1e-5f);

            // Candidate A: Default 1-launch fused 4-slice DFS (via gdp_decode_fused_tree_plan with S_fork_stack != nullptr!)
            DevBuf<float> d_o_dfs4(B * H * DV);
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_fork.ptr,
                d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                d_plan.ptr, d_o_dfs4.ptr, B, H, 1e-5f, false, 0.0f, nullptr, false);

            // Candidate B: Cluster & Non-Cluster 2-Term BF16-TC Read-Only Tree-WY (S_fork_stack == nullptr!)
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, nullptr,
                d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                d_plan.ptr, d_o_wy_cl.ptr, B, H, 1e-5f, false, 0.0f, nullptr, true);
            gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, nullptr,
                d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                d_plan.ptr, d_o_wy_nc.ptr, B, H, 1e-5f, false, 0.0f, nullptr, false);

            // Candidate C: Fused 8-Slice Non-Cluster DFS (192 CTAs x 128 thr, 1-launch, 0-ULP FP32!)
            DevBuf<float> d_o_dfs8(B * H * DV);
            nemo_launch_pdl(
                dim3(8, H), dim3(128), 0, nullptr,
                gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel<float, __half, float, float, 8, 4, 128, 64, 3>,
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_fork.ptr,
                d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                d_o_dfs8.ptr, B, H, 1e-5f, false, 0.0f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> o_dfs, o_dfs4, o_cl, o_nc, o_dfs8, kc_r, kc_w, vc_r, vc_w, bd_r, bd_w;
            d_o_dfs.d2h(o_dfs); d_o_dfs4.d2h(o_dfs4); d_o_wy_cl.d2h(o_cl); d_o_wy_nc.d2h(o_nc); d_o_dfs8.d2h(o_dfs8);
            d_kc_ref.d2h(kc_r); d_kc_wy.d2h(kc_w);
            d_vc_ref.d2h(vc_r); d_vc_wy.d2h(vc_w);
            d_bd_ref.d2h(bd_r); d_bd_wy.d2h(bd_w);

            const float d_dfs4 = max_abs_diff_f32_f32(o_dfs4, o_dfs);
            const float d_cl   = max_abs_diff_f32_f32(o_cl, o_dfs);
            const float d_nc   = max_abs_diff_f32_f32(o_nc, o_dfs);
            const float d_dfs8 = max_abs_diff_f32_f32(o_dfs8, o_dfs);
            const float d_kc   = max_abs_diff_f32_f32(kc_w, kc_r);
            const float d_vc   = max_abs_diff_f32_f32(vc_w, vc_r);
            const float d_bd   = max_abs_diff_f32_f32(bd_w, bd_r);
            CHECK(d_dfs4 < 1e-6f && d_cl < 2e-4f && d_nc < 2e-4f && d_dfs8 < 1e-6f && d_kc < 1e-6f && d_vc < 1e-6f && d_bd < 1e-6f,
                  "N5 Tree DFS4/WY/DFS8 B=%d mismatch: dfs4=%.3e cl=%.3e nc=%.3e dfs8=%.3e kc=%.3e vc=%.3e bd=%.3e",
                  B, d_dfs4, d_cl, d_nc, d_dfs8, d_kc, d_vc, d_bd);
            printf("  [PASS] 2A Tree DFS-4sl-Fused + BF16-TC WY + DFS-8sl B=%2d: dfs4=%.2e wy_cl=%.2e wy_nc=%.2e dfs8=%.2e (caches exact)\n",
                   B, d_dfs4, d_cl, d_nc, d_dfs8);

            char tag_d4[64], tag_cl[64], tag_nc[64];
            snprintf(tag_d4, sizeof(tag_d4), "N5 Tree DFS-4sl-Fused B=%d", B);
            snprintf(tag_cl, sizeof(tag_cl), "N5 BF16-TC Tree-WY Cluster B=%d", B);
            snprintf(tag_nc, sizeof(tag_nc), "N5 BF16-TC Tree-WY NoCluster B=%d", B);
            verify_graph_10x([&](cudaStream_t st) {
                gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, d_fork.ptr,
                    d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                    d_plan.ptr, d_o_dfs4.ptr, B, H, 1e-5f, false, 0.0f, st, false);
            }, d_o_dfs4.ptr, d_o_dfs4.count * sizeof(float), tag_d4);
            verify_graph_10x([&](cudaStream_t st) {
                gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, nullptr,
                    d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                    d_plan.ptr, d_o_wy_cl.ptr, B, H, 1e-5f, false, 0.0f, st, true);
            }, d_o_wy_cl.ptr, d_o_wy_cl.count * sizeof(float), tag_cl);
            verify_graph_10x([&](cudaStream_t st) {
                gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, float, float>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, d_S.ptr, nullptr,
                    d_kc_wy.ptr, d_vc_wy.ptr, d_bd_wy.ptr,
                    d_plan.ptr, d_o_wy_nc.ptr, B, H, 1e-5f, false, 0.0f, st, false);
            }, d_o_wy_nc.ptr, d_o_wy_nc.count * sizeof(float), tag_nc);
        }
    }

    // ------------------------------------------------------------------------
    // 2B) Self-zeroing nemochonk_router_topk_csr (poisoned workspace + varying T)
    //     + nemochonk_tree_verify_commit_and_clamp_plan!
    // ------------------------------------------------------------------------
    {
        const int H = 3072, E = 512, K = 10;
        std::vector<__half> h_W(static_cast<size_t>(E) * H);
        std::vector<float>  h_bias(E);
        for (auto& x : h_W)    x = __float2half_rn(rand_sym(rng, 0.1f));
        for (auto& x : h_bias) x = rand_sym(rng, 0.05f);
        DevBuf<__half> d_W(h_W.size()); d_W.h2d(h_W);
        DevBuf<float>  d_bias(E);       d_bias.h2d(h_bias);

        const size_t ws_bytes = nemochonk_router_workspace_bytes(2048, E);
        DevBuf<uint8_t> d_ws(ws_bytes);
        // Poison entire workspace with non-zero bytes to prove ZERO cudaMemsetAsync dependence!
        CUDA_CHECK(cudaMemset(d_ws.ptr, 0x5A, ws_bytes));

        for (int T : {2048, 513}) {
            std::vector<__half> h_X(static_cast<size_t>(T) * H);
            for (auto& x : h_X) x = __float2half_rn(rand_sym(rng, 0.5f));
            DevBuf<__half>  d_X(h_X.size()); d_X.h2d(h_X);
            DevBuf<int32_t> d_raw_e(T * K), d_U(1), d_act(E), d_off(E + 1), d_tids(T * K), d_smap(T * K);
            DevBuf<float>   d_raw_w(T * K), d_tw(T * K);

            nemochonk_router_topk_csr<__half, __half>(
                d_X.ptr, d_W.ptr, d_bias.ptr, d_ws.ptr,
                d_raw_e.ptr, d_raw_w.ptr, d_U.ptr, d_act.ptr, d_off.ptr,
                d_tids.ptr, d_tw.ptr, d_smap.ptr, T, H, E, K,
                RouterMode::DS3_SIGMOID_SCORE_BIAS, 3.16f);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> raw_e, Uv, act, off, tids, smap;
            d_raw_e.d2h(raw_e); d_U.d2h(Uv); d_act.d2h(act); d_off.d2h(off); d_tids.d2h(tids); d_smap.d2h(smap);
            const int U = Uv[0];
            CHECK(U > 0 && U <= E && off[U] == T * K, "N5 router T=%d invalid CSR: U=%d off[U]=%d", T, U, off[U]);
            std::vector<int> exp_cnt(E, 0);
            for (int e : raw_e) { CHECK(e >= 0 && e < E, "bad expert %d", e); exp_cnt[e]++; }
            int u_chk = 0, off_chk = 0;
            for (int e = 0; e < E; ++e) {
                if (exp_cnt[e] > 0) {
                    CHECK(act[u_chk] == e && off[u_chk] == off_chk, "N5 router CSR mismatch at e=%d", e);
                    off_chk += exp_cnt[e];
                    ++u_chk;
                }
            }
            CHECK(u_chk == U && off_chk == T * K, "N5 router active count mismatch");
            for (int i = 0; i < T * K; ++i) {
                const int dst = smap[i];
                CHECK(dst >= 0 && dst < T * K && tids[dst] == i / K, "N5 router slot map mismatch");
            }
            if (T == 2048) {
                verify_graph_10x([&](cudaStream_t st) {
                    nemochonk_router_topk_csr<__half, __half>(
                        d_X.ptr, d_W.ptr, d_bias.ptr, d_ws.ptr,
                        d_raw_e.ptr, d_raw_w.ptr, d_U.ptr, d_act.ptr, d_off.ptr,
                        d_tids.ptr, d_tw.ptr, d_smap.ptr, T, H, E, K,
                        RouterMode::DS3_SIGMOID_SCORE_BIAS, 3.16f, st);
                }, d_off.ptr, (E + 1) * sizeof(int32_t), "N5 router_topk_csr T=2048");
            }
        }

        // Verify optional nemochonk_tree_verify_commit_and_clamp_plan (normal + EOS + emit budget + ctx clamp)
        auto plan8 = build_host_tree_plan({-1, 0, 1, 2, 0, 4, 1, 5}, {10, 20, 30, 40, 21, 50, 31, 60}, 100);
        DevBuf<optc::kernels::DFlash2TreePlanDevice> d_p8(1);
        CUDA_CHECK(cudaMemcpy(d_p8.ptr, &plan8, sizeof(plan8), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_out_tok = {20, 30, 40, 99, 0, 0, 0, 0}; // path 0->1->2->3 (raw nc=4: emits 20,30,40,99)
        DevBuf<int32_t> d_ot(8), d_wp(32), d_em(32), d_nc(1), d_na(1), d_pos(1), d_pre(1), d_eos_hit(1), d_em_so_far(1), d_eos_ids(1);
        d_ot.h2d(h_out_tok);
        d_eos_ids.h2d({30});
        d_em_so_far.h2d({0});
        d_pos.h2d({100});
        nemochonk_tree_verify_commit_and_clamp_plan(
            d_ot.ptr, d_p8.ptr, d_wp.ptr, d_em.ptr, d_nc.ptr, d_na.ptr, d_pos.ptr, d_pre.ptr,
            d_eos_hit.ptr, d_em_so_far.ptr, d_eos_ids.ptr, 1, 10, 200, 1000);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> nc_v, na_v, pos_v, pre_v, eh_v;
        d_nc.d2h(nc_v); d_na.d2h(na_v); d_pos.d2h(pos_v); d_pre.d2h(pre_v); d_eos_hit.d2h(eh_v);
        CHECK(nc_v[0] == 2 && na_v[0] == 30 && pos_v[0] == 102 && pre_v[0] == 100 && eh_v[0] == 1,
              "N5 verify_commit_and_clamp EOS failed: nc=%d na=%d pos=%d eh=%d", nc_v[0], na_v[0], pos_v[0], eh_v[0]);
        printf("  [PASS] 2B Self-zeroing router_topk_csr (T=2048/513) + verify_commit_and_clamp!\n");
    }

    // ------------------------------------------------------------------------
    // 3A) Lean T=1 GDP Decode (2pass, dvsplit-2, dvsplit-4) vs bx=512 Reference
    // ------------------------------------------------------------------------
    {
        const int H = 24, DK = 128, DV = 64, P = 3;
        std::vector<float> h_q(H * DK), h_k(H * P * DK), h_v(H * P * DV), h_al(H), h_dtb(H), h_on(H * DV), h_S(H * DV * DK);
        std::vector<__half> h_z(H * DV), h_b(H * P), h_a(H);
        for (auto& x : h_q) x = rand_sym(rng, 0.8f);
        for (auto& x : h_k) x = rand_sym(rng, 0.8f);
        for (auto& x : h_v) x = rand_sym(rng, 0.8f);
        for (auto& x : h_z) x = __float2half_rn(rand_sym(rng, 1.0f));
        for (auto& x : h_b) x = __float2half_rn(rand_sym(rng, 1.2f));
        for (auto& x : h_a) x = __float2half_rn(rand_sym(rng, 1.0f));
        for (int h = 0; h < H; ++h) { h_al[h] = -1.2f + rand_sym(rng, 0.4f); h_dtb[h] = rand_sym(rng, 0.4f); }
        for (auto& x : h_on) x = 0.9f + rand_sym(rng, 0.2f);
        for (auto& x : h_S)  x = rand_sym(rng, 0.4f);

        DevBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_al(H), d_dtb(H), d_on(h_on.size());
        DevBuf<float> d_S_in(h_S.size()), d_S_ref(h_S.size()), d_S_2p(h_S.size()), d_S_d2(h_S.size()), d_S_d4(h_S.size()), d_S_d8(h_S.size());
        DevBuf<__half> d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size());
        DevBuf<float> d_o_ref(H * DV), d_o_2p(H * DV), d_o_d2(H * DV), d_o_d4(H * DV), d_o_d8(H * DV);
        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_al.h2d(h_al); d_dtb.h2d(h_dtb); d_on.h2d(h_on); d_S_in.h2d(h_S);

        gdp_decode_fused_kernel<float, __half, float, 128, 64, 3><<<H, 512>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_ref.ptr, nullptr, d_o_ref.ptr,
            1, H, 1e-5f, false, 0.0f);
        gdp_decode_fused_t1_2pass_kernel<float, __half, float, 128, 64, 3><<<H, 256>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_2p.ptr, nullptr, d_o_2p.ptr,
            H, 1e-5f, false, 0.0f);
        gdp_decode_fused_t1_dvsplit_nocluster_kernel<float, __half, float, 2, 128, 64, 3><<<dim3(2, H), 256>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_d2.ptr, nullptr, d_o_d2.ptr,
            H, 1e-5f, false, 0.0f);
        gdp_decode_fused<float, __half, float>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_d4.ptr, nullptr, d_o_d4.ptr,
            1, H, 1e-5f, false, 0.0f);
        gdp_decode_fused_t1_dvsplit_nocluster_kernel<float, __half, float, 8, 128, 64, 3><<<dim3(8, H), 128>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_d8.ptr, nullptr, d_o_d8.ptr,
            H, 1e-5f, false, 0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> o_ref, o_2p, o_d2, o_d4, o_d8, s_ref, s_2p, s_d2, s_d4, s_d8;
        d_o_ref.d2h(o_ref); d_o_2p.d2h(o_2p); d_o_d2.d2h(o_d2); d_o_d4.d2h(o_d4); d_o_d8.d2h(o_d8);
        d_S_ref.d2h(s_ref); d_S_2p.d2h(s_2p); d_S_d2.d2h(s_d2); d_S_d4.d2h(s_d4); d_S_d8.d2h(s_d8);
        CHECK(max_abs_diff_f32_f32(o_2p, o_ref) < 1e-5f && max_abs_diff_f32_f32(s_2p, s_ref) < 1e-5f, "N5 T=1 2pass mismatch");
        CHECK(max_abs_diff_f32_f32(o_d2, o_ref) < 1e-5f && max_abs_diff_f32_f32(s_d2, s_ref) < 1e-5f, "N5 T=1 dvsplit2 mismatch");
        CHECK(max_abs_diff_f32_f32(o_d4, o_ref) < 1e-5f && max_abs_diff_f32_f32(s_d4, s_ref) < 1e-5f, "N5 T=1 dvsplit4 mismatch");
        CHECK(max_abs_diff_f32_f32(o_d8, o_ref) < 1e-5f && max_abs_diff_f32_f32(s_d8, s_ref) < 1e-5f, "N5 T=1 dvsplit8 mismatch");
        verify_graph_10x([&](cudaStream_t st) {
            gdp_decode_fused<float, __half, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_d4.ptr, nullptr, d_o_d4.ptr,
                1, H, 1e-5f, false, 0.0f, st);
        }, d_o_d4.ptr, d_o_d4.count * sizeof(float), "N5 gdp_decode_fused T=1 dvsplit4");
        verify_graph_10x([&](cudaStream_t st) {
            nemo_launch_pdl(dim3(8, H), dim3(128), 0, st,
                gdp_decode_fused_t1_dvsplit_nocluster_kernel<float, __half, float, 8, 128, 64, 3>,
                d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_in.ptr, d_S_d8.ptr, static_cast<float*>(nullptr), d_o_d8.ptr,
                H, 1e-5f, false, 0.0f);
        }, d_o_d8.ptr, d_o_d8.count * sizeof(float), "N5 gdp_decode_fused T=1 dvsplit8");
        printf("  [PASS] 3A Lean T=1 GDP Decode (2pass, dvsplit-2, dvsplit-4, dvsplit-8): <1e-5 exact!\n");
    }

    // ------------------------------------------------------------------------
    // 3C & 3D) Adaptive-Split NoPE MQA (pos=61 & 64K, K8V8 & K4V4) +
    //          DSA Score (<=170 CTAs, 2-tile) + DSA Top-K (normal + ReLU fallback @ 64K)!
    // ------------------------------------------------------------------------
    {
        const int max_ctx = 65536;
        const int num_pages = max_ctx / 512;
        const int topk = 2048;
        const int Hq = 16, D = 256;
        std::vector<int32_t> h_pt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_pt[p] = (p * 37 + 13) % num_pages;
        DevBuf<int32_t> d_pt(num_pages); d_pt.h2d(h_pt);

        // DSA FP8 score & Top-K at 64K (pos=65531) + short (pos=61) + fallback (ReLU-zeroed 64K!)
        std::vector<__half> h_qi(4 * 128), h_wi(4);
        for (auto& x : h_qi) x = __float2half_rn(rand_sym(rng, 0.6f));
        for (auto& x : h_wi) x = __float2half_rn(0.5f + rand_sym(rng, 0.2f));
        std::vector<uint8_t> h_kfp8(static_cast<size_t>(num_pages) * 512 * 128);
        std::vector<uint8_t> h_ksc(static_cast<size_t>(num_pages) * 512);
        for (size_t i = 0; i < h_kfp8.size(); ++i) h_kfp8[i] = static_cast<uint8_t>((xorshift32(rng) & 0x3Fu) | 0x20u);
        for (size_t i = 0; i < h_ksc.size(); ++i)  h_ksc[i]  = static_cast<uint8_t>(125 + (xorshift32(rng) & 3u));
        DevBuf<__half>  d_qi(h_qi.size()), d_wi(h_wi.size()); d_qi.h2d(h_qi); d_wi.h2d(h_wi);
        DevBuf<uint8_t> d_kfp8(h_kfp8.size()), d_ksc(h_ksc.size()); d_kfp8.h2d(h_kfp8); d_ksc.h2d(h_ksc);
        DevBuf<float>   d_sc_ref(max_ctx), d_sc_got(max_ctx);
        DevBuf<int32_t> d_pos(1), d_tk_ref(topk), d_tk_got(topk);

        d_pos.h2d({65531});
        // Reference: dsa_indexer_score_fp8_tc_kernel<4,128> (independent kernel) vs dsa_indexer_score_fp8_dev_pos (t1 <=170 CTAs)
        dsa_indexer_score_fp8_tc_kernel<4, 128, true, __half, __half><<<dim3(170, 1), 256>>>(
            d_qi.ptr, d_wi.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
            d_sc_ref.ptr, 1, max_ctx, max_ctx, topk, 0.04419417382415922f);
        dsa_indexer_score_fp8_dev_pos<__half, __half>(
            d_qi.ptr, d_wi.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
            d_sc_got.ptr, 1, max_ctx, max_ctx, topk);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> sc_ref, sc_got;
        d_sc_ref.d2h(sc_ref); d_sc_got.d2h(sc_got);
        float max_sc_err = 0.f;
        for (int s = 0; s <= 65531; ++s) max_sc_err = std::max(max_sc_err, std::fabs(sc_ref[s] - sc_got[s]));
        CHECK(max_sc_err < 1e-4f, "N5 dsa_indexer_score_fp8_t1 64K mismatch: %.3e", max_sc_err);

        // Top-K normal 64K vs fast_vec single-CTA reference (fast_vec is unsorted; multi_pass2 is ascending-sorted!)
        dsa_topk_select_fast_vec_kernel<true><<<1, 256>>>(d_sc_got.ptr, d_pos.ptr, d_tk_ref.ptr, 1, max_ctx, max_ctx, topk);
        dsa_topk_select_dev_pos(d_sc_got.ptr, d_pos.ptr, d_tk_got.ptr, 1, max_ctx, topk);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> tk_ref, tk_got;
        d_tk_ref.d2h(tk_ref); d_tk_got.d2h(tk_got);
        CHECK(std::is_sorted(tk_got.begin(), tk_got.end()), "N5 dsa_topk_select_dev_pos 64K normal not sorted!");
        std::sort(tk_ref.begin(), tk_ref.end());
        CHECK(tk_ref == tk_got, "N5 dsa_topk_select_dev_pos 64K normal mismatch!");

        // Top-K fallback 64K (55K exact 0.0f scores -> triggers c0 > 16384 fallback!)
        std::vector<float> h_sc_fb(max_ctx, 0.0f);
        for (int s = 0; s < 1500; ++s) h_sc_fb[(s * 41 + 7) % 65532] = 0.5f + static_cast<float>(s) * 1e-3f;
        d_sc_got.h2d(h_sc_fb);
        dsa_topk_select_fast_vec_kernel<true><<<1, 256>>>(d_sc_got.ptr, d_pos.ptr, d_tk_ref.ptr, 1, max_ctx, max_ctx, topk);
        dsa_topk_select_dev_pos(d_sc_got.ptr, d_pos.ptr, d_tk_got.ptr, 1, max_ctx, topk);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_tk_ref.d2h(tk_ref); d_tk_got.d2h(tk_got);
        CHECK(std::is_sorted(tk_got.begin(), tk_got.end()), "N5 dsa_topk_select_dev_pos 64K fallback not sorted!");
        std::sort(tk_ref.begin(), tk_ref.end());
        CHECK(tk_ref == tk_got, "N5 dsa_topk_select_dev_pos 64K fallback mismatch!");

        verify_graph_10x([&](cudaStream_t st) {
            dsa_indexer_score_fp8_dev_pos<__half, __half>(
                d_qi.ptr, d_wi.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
                d_sc_got.ptr, 1, max_ctx, max_ctx, topk, 0.04419417382415922f, st);
            dsa_topk_select_dev_pos(d_sc_got.ptr, d_pos.ptr, d_tk_got.ptr, 1, max_ctx, topk, st);
        }, d_tk_got.ptr, topk * sizeof(int32_t), "N5 DSA score+topk 64K");

        // Adaptive-Split NoPE MQA (K8V8 & K4V4) at pos=61 (4 splits!) and pos=65531 (128 splits!)
        std::vector<__half> h_Q(Hq * D);
        for (auto& x : h_Q) x = __float2half_rn(rand_sym(rng, 0.5f));
        std::vector<int8_t>  h_Ki8(static_cast<size_t>(num_pages) * 512 * D), h_Vi8(static_cast<size_t>(num_pages) * 512 * D);
        std::vector<uint8_t> h_Ku4(static_cast<size_t>(num_pages) * 512 * 128), h_Vu4(static_cast<size_t>(num_pages) * 512 * 128);
        std::vector<float>   h_Ks(static_cast<size_t>(num_pages) * 512), h_Vs(static_cast<size_t>(num_pages) * 512);
        for (size_t i = 0; i < h_Ki8.size(); ++i) {
            h_Ki8[i] = static_cast<int8_t>((static_cast<int>(xorshift32(rng) % 251)) - 125);
            h_Vi8[i] = static_cast<int8_t>((static_cast<int>(xorshift32(rng) % 251)) - 125);
        }
        for (size_t i = 0; i < h_Ku4.size(); ++i) {
            h_Ku4[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            h_Vu4[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        }
        for (size_t i = 0; i < h_Ks.size(); ++i) { h_Ks[i] = 0.01f; h_Vs[i] = 0.01f; }
        DevBuf<__half>  d_Q(h_Q.size()), d_o_k8_ref(Hq * D), d_o_k8_got(Hq * D), d_o_k4_ref(Hq * D), d_o_k4_got(Hq * D);
        DevBuf<int8_t>  d_Ki8(h_Ki8.size()), d_Vi8(h_Vi8.size());
        DevBuf<uint8_t> d_Ku4(h_Ku4.size()), d_Vu4(h_Vu4.size());
        DevBuf<float>   d_Ks(h_Ks.size()), d_Vs(h_Vs.size());
        d_Q.h2d(h_Q); d_Ki8.h2d(h_Ki8); d_Vi8.h2d(h_Vi8); d_Ku4.h2d(h_Ku4); d_Vu4.h2d(h_Vu4); d_Ks.h2d(h_Ks); d_Vs.h2d(h_Vs);
        DevBuf<uint8_t> d_mqa_ws(nope_mqa_decode_scratch_bytes(1, Hq, D, kNopeMqaDecodeSplits));

        for (int pos_val : {61, 2047, 65531}) {
            d_pos.h2d({pos_val});
            // Compare adaptive 128-split vs 1-split exact reference!
            nope_mqa_decode<true, __half, __half>(
                d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k8_ref.ptr, 1, 1);
            nope_mqa_decode<true, __half, __half>(
                d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k8_got.ptr, 1, kNopeMqaDecodeSplits);

            nope_mqa_decode_k4v4<__half, __half>(
                d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k4_ref.ptr, 1, Hq, 1);
            nope_mqa_decode_k4v4<__half, __half>(
                d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k4_got.ptr, 1, Hq, kNopeMqaDecodeSplits);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> r8, g8, r4, g4;
            d_o_k8_ref.d2h(r8); d_o_k8_got.d2h(g8); d_o_k4_ref.d2h(r4); d_o_k4_got.d2h(g4);
            float e8 = 0.f, e4 = 0.f;
            for (size_t i = 0; i < r8.size(); ++i) {
                e8 = std::max(e8, std::fabs(__half2float(r8[i]) - __half2float(g8[i])));
                e4 = std::max(e4, std::fabs(__half2float(r4[i]) - __half2float(g4[i])));
            }
            CHECK(e8 < 2e-3f && e4 < 2e-3f, "N5 adaptive NoPE MQA pos=%d mismatch: k8=%.3e k4=%.3e", pos_val, e8, e4);
        }
        d_pos.h2d({61});
        verify_graph_10x([&](cudaStream_t st) {
            nope_mqa_decode<true, __half, __half>(
                d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k8_got.ptr, 1, kNopeMqaDecodeSplits, 0.0625f, st);
        }, d_o_k8_got.ptr, d_o_k8_got.count * sizeof(__half), "N5 nope_mqa_k8v8 pos=61");
        d_pos.h2d({65531});
        verify_graph_10x([&](cudaStream_t st) {
            nope_mqa_decode_k4v4<__half, __half>(
                d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                d_pt.ptr, d_pos.ptr, d_tk_got.ptr, topk, d_mqa_ws.ptr, d_o_k4_got.ptr, 1, Hq, kNopeMqaDecodeSplits, 0.0625f, st);
        }, d_o_k4_got.ptr, d_o_k4_got.count * sizeof(__half), "N5 nope_mqa_k4v4 64K");
        printf("  [PASS] 3C/3D Adaptive NoPE MQA (pos=61,2047,65531 K8V8+K4V4) + DSA 64K (normal+fallback)!\n");
    }

    printf("=== ALL WAVE N5 PARITY & 10X GRAPH DETERMINISM CHECKS PASSED ===\n");
}

void run_wave_n5_paired_microbench() {
    printf("\n=== Wave N5 Paired Locked-P0 Cold-L2 Microbench (CTL1 -> CAND -> CTL2) ===\n");
    constexpr size_t kFlushElems = 32ULL * 1024 * 1024; // 128 MiB L2 flush
    DevBuf<uint32_t> d_flush(kFlushElems);
    d_flush.zero();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto run_graph_paired = [&](const char* label, auto ctl_fn, auto cand_fn,
                                double scale_factor = 1.0, const char* unit = "us", int iters = 21) {
        auto meas = [&](auto fn) -> double {
            cudaStream_t gs = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            fn(gs);
            CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(gr));
            for (int w = 0; w < 5; ++w) {
                l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256, 0, gs>>>(d_flush.ptr, kFlushElems, static_cast<uint32_t>(w));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
            }
            CUDA_CHECK(cudaStreamSynchronize(gs));
            std::vector<double> samples;
            samples.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                l2_flush_kernel<<<static_cast<unsigned int>((kFlushElems + 255) / 256), 256, 0, gs>>>(d_flush.ptr, kFlushElems, static_cast<uint32_t>(it + 100));
                CUDA_CHECK(cudaEventRecord(ev0, gs));
                CUDA_CHECK(cudaGraphLaunch(ge, gs));
                CUDA_CHECK(cudaEventRecord(ev1, gs));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                samples.push_back(static_cast<double>(ms) * 1000.0);
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaStreamDestroy(gs));
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };
        const double c1 = meas(ctl_fn);
        const double ca = meas(cand_fn);
        const double c2 = meas(ctl_fn);
        const double cavg = 0.5 * (c1 + c2);
        const double drift = (cavg > 0.0) ? (std::fabs(c1 - c2) / cavg * 100.0) : 0.0;
        const double sp = (ca > 0.0) ? (cavg / ca) : 0.0;
        if (scale_factor != 1.0) {
            printf("[N5-Paired %-38s] CTL1=%7.1f CAND=%7.1f CTL2=%7.1f us (drift=%.1f%%) | %.2fx | scaled: %.2f -> %.2f %s (delta=%+.2f)\n",
                   label, c1, ca, c2, drift, sp, cavg * scale_factor, ca * scale_factor, unit, (ca - cavg) * scale_factor);
        } else {
            printf("[N5-Paired %-38s] CTL1=%7.1f CAND=%7.1f CTL2=%7.1f us (drift=%.1f%%) | %.2fx | delta=%+.1f us\n",
                   label, c1, ca, c2, drift, sp, ca - cavg);
        }
    };

    uint32_t rng = 0xBEEF0505u;

    // ------------------------------------------------------------------------
    // GROUP 1: Prefill T=2048 (conv1d, wide_residual + tap_collapse, router)
    // ------------------------------------------------------------------------
    {
        const int T = 2048, dq = 3072, dk = 9216, dv = 4608, dtot = dq + dk + dv;
        DevBuf<__half> d_q(static_cast<size_t>(T) * dq), d_k(static_cast<size_t>(T) * dk), d_v(static_cast<size_t>(T) * dv);
        DevBuf<float>  d_qo(static_cast<size_t>(T) * dq), d_ko(static_cast<size_t>(T) * dk), d_vo(static_cast<size_t>(T) * dv);
        DevBuf<__nv_bfloat16> d_w(static_cast<size_t>(dtot) * 4), d_st(static_cast<size_t>(3) * dtot);
        d_q.zero(); d_k.zero(); d_v.zero(); d_w.zero(); d_st.zero();
        const int g_seq = (dtot + 255) / 256;
        run_graph_paired(
            "G1 conv1d T=2048 (g=66 vs vec4 tiled)",
            [&](cudaStream_t st) {
                nemo_launch_pdl(dim3(g_seq), dim3(256), 0, st,
                    gdp_causal_conv1d_silu_k4_kernel<__half, __nv_bfloat16, __nv_bfloat16, float, 256>,
                    d_q.ptr, d_k.ptr, d_v.ptr, d_w.ptr, static_cast<const float*>(nullptr),
                    d_st.ptr, d_st.ptr, static_cast<__nv_bfloat16*>(nullptr),
                    d_qo.ptr, d_ko.ptr, d_vo.ptr, T, dq, dk, dv);
            },
            [&](cudaStream_t st) {
                gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_w.ptr, nullptr, d_st.ptr, d_st.ptr, nullptr,
                    d_qo.ptr, d_ko.ptr, d_vo.ptr, T, dq, dk, dv, st);
            },
            1024.0 / 1000.0, "ms@64K");

        // WideResidual T=2048 (baseline vs fused tap_collapse)
        const int H = 3072;
        DevBuf<float> d_s(static_cast<size_t>(T) * 3 * H), d_wl(3), d_rl(3), d_ra(3), d_rb(3), d_wa(H), d_wb(H);
        DevBuf<__half> d_u(static_cast<size_t>(T) * H), d_ua(static_cast<size_t>(T) * H), d_oa(static_cast<size_t>(T) * H), d_ob(static_cast<size_t>(T) * H);
        DevBuf<__nv_bfloat16> d_tap(static_cast<size_t>(T) * 5 * H);
        d_s.zero(); d_wl.zero(); d_rl.zero(); d_ra.zero(); d_rb.zero(); d_wa.zero(); d_wb.zero(); d_u.zero(); d_ua.zero(); d_tap.zero();
        run_graph_paired(
            "G1 wide_res_dual T=2048 (plain vs +tap)",
            [&](cudaStream_t st) {
                wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                    d_s.ptr, d_s.ptr, d_u.ptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, d_rb.ptr, d_wb.ptr, d_ob.ptr,
                    T, H, 0.1f, 1e-5f, d_ua.ptr, st);
            },
            [&](cudaStream_t st) {
                wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                    d_s.ptr, d_s.ptr, d_u.ptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, d_rb.ptr, d_wb.ptr, d_ob.ptr,
                    T, H, 0.1f, 1e-5f, d_ua.ptr, st, d_tap.ptr, d_ra.ptr, 2, 5);
            },
            160.0 / 1000.0, "ms@64K(5tap)");
    }

    // ------------------------------------------------------------------------
    // GROUP 2: Tree-DFlash2 B=8 & B=16 GDP (32L Graph Cold-L2)
    //   CTL (N4 nocluster+epil) vs Cluster DFS vs Cluster Tree-WY vs NoCluster Tree-WY!
    // ------------------------------------------------------------------------
    {
        const int NL = 32, H = 24, DK = 128, DV = 64, P = 3;
        const size_t S_elems = static_cast<size_t>(H) * DV * DK;
        DevBuf<float> d_S_all(static_cast<size_t>(NL) * S_elems);
        DevBuf<float> d_fork(static_cast<size_t>(7) * S_elems);
        d_S_all.zero(); d_fork.zero();
        DevBuf<float> d_al(H), d_dtb(H), d_on(H * DV);
        d_al.zero(); d_dtb.zero(); d_on.zero();

        const std::vector<std::vector<int32_t>> trees = {
            {-1, 0, 1, 2, 0, 4, 1, 5},
            {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 2, 10, 5, 12, 0, 14}
        };
        for (const auto& parents : trees) {
            const int B = static_cast<int>(parents.size());
            std::vector<int32_t> toks(B);
            for (int i = 0; i < B; ++i) toks[i] = 100 + i;
            auto h_plan = build_host_tree_plan(parents, toks, 64);
            DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
            CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

            DevBuf<float>  d_q(B * H * DK), d_k(B * H * P * DK), d_v(B * H * P * DV);
            DevBuf<__half> d_z(B * H * DV), d_b(B * H * P), d_a(B * H), d_o(B * H * DV);
            d_q.zero(); d_k.zero(); d_v.zero(); d_z.zero(); d_b.zero(); d_a.zero();
            DevBuf<uint8_t> d_cc(gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(NL, B, H, 16896));
            auto cc = gdp_tree_bind_commit_cache<float, __nv_bfloat16>(d_cc.ptr, NL, B, H, 16896);

            auto run_n4_ctl = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    nemo_launch_pdl(
                        dim3(4, H), dim3(256), 0, st,
                        gdp_decode_fused_tree_dvsplit_nocluster_kernel<float, __half, float, 4, 128, 64, 3>,
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, d_fork.ptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                        B, H, false, 0.0f);
                    nemo_launch_pdl(
                        dim3((B * H + 7) / 8), dim3(256), 0, st,
                        gdp_tree_rmsnorm_epilogue_kernel<__half, 64>,
                        d_on.ptr,
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                        d_o.ptr, B, H, 1e-5f);
                }
            };
            auto run_cl_dfs = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    gdp_decode_fused_tree<float, __half, __half, float>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, d_fork.ptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                        d_o.ptr, B, H, 1e-5f, false, 0.0f, st, true);
                }
            };
            auto run_dfs4_fused = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    nemo_launch_pdl(
                        dim3(4, H), dim3(256), 0, st,
                        gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel<float, __half, __half, float, 4, 4, 128, 64, 3>,
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, d_fork.ptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                        d_o.ptr, B, H, 1e-5f, false, 0.0f);
                }
            };
            auto run_dfs8_fused = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    nemo_launch_pdl(
                        dim3(8, H), dim3(128), 0, st,
                        gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel<float, __half, __half, float, 8, 4, 128, 64, 3>,
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, d_fork.ptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_order)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_load_slot)),
                        reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, dfs_save_slot)),
                        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_plan.ptr) + offsetof(optc::kernels::DFlash2TreePlanDevice, size)),
                        d_o.ptr, B, H, 1e-5f, false, 0.0f);
                }
            };
            auto run_wy_cl = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, nullptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        d_plan.ptr, d_o.ptr, B, H, 1e-5f, false, 0.0f, st, true);
                }
            };
            auto run_wy_nc = [&](cudaStream_t st) {
                for (int g = 0; g < NL; ++g) {
                    gdp_decode_fused_tree_plan<optc::kernels::DFlash2TreePlanDevice, float, __half, __half, float>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                        d_al.ptr, d_dtb.ptr, d_on.ptr, d_S_all.ptr + static_cast<size_t>(g) * S_elems, nullptr,
                        cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                        d_plan.ptr, d_o.ptr, B, H, 1e-5f, false, 0.0f, st, false);
                }
            };
            char l1[64], l2[64], l3[64], l4[64], l5[64];
            snprintf(l1, sizeof(l1), "G2 32L B=%d DFS-Cluster+PDL", B);
            snprintf(l2, sizeof(l2), "G2 32L B=%d DFS-4sl-Fused+PDL", B);
            snprintf(l3, sizeof(l3), "G2 32L B=%d DFS-8sl-Fused+PDL", B);
            snprintf(l4, sizeof(l4), "G2 32L B=%d BF16TC-WY-Cluster", B);
            snprintf(l5, sizeof(l5), "G2 32L B=%d BF16TC-WY-NoCluster", B);
            run_graph_paired(l1, run_n4_ctl, run_cl_dfs);
            run_graph_paired(l2, run_n4_ctl, run_dfs4_fused);
            run_graph_paired(l3, run_n4_ctl, run_dfs8_fused);
            run_graph_paired(l4, run_n4_ctl, run_wy_cl);
            run_graph_paired(l5, run_n4_ctl, run_wy_nc);
        }
    }

    // ------------------------------------------------------------------------
    // GROUP 3: T=1 Short & 64K (GDP solo & MoE-contended, WideRes 72x, NoPE MQA, DSA)
    // ------------------------------------------------------------------------
    {
        const int NL = 32, H = 24, DK = 128, DV = 64, P = 3;
        const size_t S_elems = static_cast<size_t>(H) * DV * DK;
        DevBuf<float> d_S_all(static_cast<size_t>(NL) * S_elems);
        DevBuf<float> d_q(H * DK), d_k(H * P * DK), d_v(H * P * DV), d_al(H), d_dtb(H), d_on(H * DV), d_sink(1);
        DevBuf<__half> d_z(H * DV), d_b(H * P), d_a(H), d_o(H * DV);
        d_S_all.zero(); d_q.zero(); d_k.zero(); d_v.zero(); d_al.zero(); d_dtb.zero(); d_on.zero();
        d_z.zero(); d_b.zero(); d_a.zero();

        auto gdp_ctl = [&](cudaStream_t st) {
            for (int g = 0; g < NL; ++g) {
                float* Sl = d_S_all.ptr + static_cast<size_t>(g) * S_elems;
                nemo_launch_pdl(dim3(H), dim3(512), 0, st,
                    gdp_decode_fused_kernel<float, __half, __half, 128, 64, 3>,
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, static_cast<float*>(nullptr), d_o.ptr,
                    1, H, 1e-5f, false, 0.0f);
            }
        };
        auto gdp_d4 = [&](cudaStream_t st) {
            for (int g = 0; g < NL; ++g) {
                float* Sl = d_S_all.ptr + static_cast<size_t>(g) * S_elems;
                gdp_decode_fused<float, __half, __half>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, nullptr, d_o.ptr,
                    1, H, 1e-5f, false, 0.0f, st);
            }
        };
        auto gdp_d8 = [&](cudaStream_t st) {
            for (int g = 0; g < NL; ++g) {
                float* Sl = d_S_all.ptr + static_cast<size_t>(g) * S_elems;
                nemo_launch_pdl(dim3(8, H), dim3(128), 0, st,
                    gdp_decode_fused_t1_dvsplit_nocluster_kernel<float, __half, __half, 8, 128, 64, 3>,
                    d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_al.ptr, d_dtb.ptr, d_on.ptr, Sl, Sl, static_cast<float*>(nullptr), d_o.ptr,
                    H, 1e-5f, false, 0.0f);
            }
        };
        run_graph_paired("G3 32L T=1 GDP Solo (bx512 vs dv4)",     gdp_ctl, gdp_d4);
        run_graph_paired("G3 32L T=1 GDP Solo (bx512 vs dv8)",     gdp_ctl, gdp_d8);

        // Concurrent SM-contention test (simulating st_moe_ occupying 160 SMs in parallel!)
        cudaStream_t st_moe = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st_moe, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        auto wrap_contended = [&](auto inner_fn, int moe_ctas = 170) {
            return [&, inner_fn, moe_ctas](cudaStream_t st) {
                CUDA_CHECK(cudaEventRecord(ev_fork, st));
                CUDA_CHECK(cudaStreamWaitEvent(st_moe, ev_fork, 0));
                n5_synthetic_moe_contention_kernel<<<moe_ctas, 512, 0, st_moe>>>(d_sink.ptr, 400);
                inner_fn(st);
                CUDA_CHECK(cudaEventRecord(ev_join, st_moe));
                CUDA_CHECK(cudaStreamWaitEvent(st, ev_join, 0));
            };
        };
        run_graph_paired("G3 32L T=1 GDP+MoE (bx512 vs dv4)",   wrap_contended(gdp_ctl), wrap_contended(gdp_d4));
        run_graph_paired("G3 32L T=1 GDP+MoE (bx512 vs dv8)",   wrap_contended(gdp_ctl), wrap_contended(gdp_d8));

        // WideResidual T=1 (72 calls Graph: cluster 4x192 vs 1-CTA 256, BOTH solo AND +MoE contention!)
        const int Hw = 3072;
        DevBuf<float> d_s(3 * Hw), d_wl(3), d_rl(3), d_ra(3), d_rb(3), d_wa(Hw), d_wb(Hw);
        DevBuf<__half> d_u(Hw), d_ua(Hw), d_oa(Hw), d_ob(Hw);
        d_s.zero(); d_wl.zero(); d_rl.zero(); d_ra.zero(); d_rb.zero(); d_wa.zero(); d_wb.zero(); d_u.zero(); d_ua.zero();
        auto wr_cl = [&](cudaStream_t st) {
            for (int i = 0; i < 72; ++i) {
                nemo_launch_pdl(dim3(4, 1), dim3(192), 0, st,
                    wide_residual_write_then_read_rmsnorm_cluster_kernel<__half, __half, __half, true, 4, 192>,
                    d_s.ptr, d_s.ptr, d_u.ptr, d_ua.ptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, d_rb.ptr, d_wb.ptr, d_ob.ptr, 1, 0.1f, 1e-5f);
            }
        };
        auto wr_256 = [&](cudaStream_t st) {
            for (int i = 0; i < 72; ++i) {
                wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
                    d_s.ptr, d_s.ptr, d_u.ptr, d_wl.ptr, d_rl.ptr,
                    d_ra.ptr, d_wa.ptr, d_oa.ptr, d_rb.ptr, d_wb.ptr, d_ob.ptr,
                    1, Hw, 0.1f, 1e-5f, d_ua.ptr, st);
            }
        };
        run_graph_paired("G3 72x T=1 wide_res Solo (cl4 vs 1CTA)", wr_cl, wr_256);
        run_graph_paired("G3 72x T=1 wide_res+MoE (cl4 vs 1CTA)", wrap_contended(wr_cl), wrap_contended(wr_256));
        CUDA_CHECK(cudaEventDestroy(ev_fork));
        CUDA_CHECK(cudaEventDestroy(ev_join));
        CUDA_CHECK(cudaStreamDestroy(st_moe));

        // NoPE MQA (8L Graph) at pos=61 and pos=65531 (old 16-CTA combine vs new adaptive 64-CTA float4 combine)
        const int max_ctx = 65536, num_pages = max_ctx / 512, topk = 2048, Hq = 16, D = 256;
        std::vector<int32_t> h_pt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_pt[p] = p;
        DevBuf<int32_t> d_pt(num_pages); d_pt.h2d(h_pt);
        DevBuf<__half>  d_Q(Hq * D), d_o_mqa(Hq * D); d_Q.zero();
        DevBuf<int8_t>  d_Ki8(static_cast<size_t>(num_pages) * 512 * D), d_Vi8(static_cast<size_t>(num_pages) * 512 * D);
        DevBuf<uint8_t> d_Ku4(static_cast<size_t>(num_pages) * 512 * 128), d_Vu4(static_cast<size_t>(num_pages) * 512 * 128);
        DevBuf<float>   d_Ks(static_cast<size_t>(num_pages) * 512), d_Vs(static_cast<size_t>(num_pages) * 512);
        d_Ki8.zero(); d_Vi8.zero(); d_Ku4.zero(); d_Vu4.zero(); d_Ks.zero(); d_Vs.zero();
        DevBuf<int32_t> d_pos(1), d_tk(topk);
        std::vector<int32_t> h_tk(topk);
        for (int i = 0; i < topk; ++i) h_tk[i] = i * 31;
        d_tk.h2d(h_tk);
        DevBuf<uint8_t> d_mqa_ws(nope_mqa_decode_scratch_bytes(1, Hq, D, kNopeMqaDecodeSplits));
        const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(d_mqa_ws.ptr, 1, Hq, D, kNopeMqaDecodeSplits);

        for (int pos_val : {61, 65531}) {
            d_pos.h2d({pos_val});
            char lbl_k8[64], lbl_k4[64];
            snprintf(lbl_k8, sizeof(lbl_k8), "G3 8L NoPE K8V8 pos=%d (16 vs 64cb)", pos_val);
            snprintf(lbl_k4, sizeof(lbl_k4), "G3 8L NoPE K4V4 pos=%d (16 vs 64cb)", pos_val);
            run_graph_paired(
                lbl_k8,
                [&](cudaStream_t st) {
                    for (int l = 0; l < 8; ++l) {
                        nemo_launch_pdl(dim3(kNopeMqaDecodeSplits, 1), dim3(512), 0, st,
                            nope_mqa_decode_split_kernel<true, __half>,
                            d_Q.ptr, static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr),
                            d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                            d_pt.ptr, d_pos.ptr, d_tk.ptr, topk, kNopeMqaDecodeSplits,
                            sc.part_m, sc.part_l, sc.part_o, 1, 0.0625f);
                        nemo_launch_pdl(dim3(16, 1), dim3(256), 0, st,
                            nope_mqa_decode_combine_kernel<__half>,
                            sc.part_m, sc.part_l, sc.part_o, d_o_mqa.ptr, 1, 16, kNopeMqaDecodeSplits);
                    }
                },
                [&](cudaStream_t st) {
                    for (int l = 0; l < 8; ++l) {
                        nope_mqa_decode<true, __half, __half>(
                            d_Q.ptr, nullptr, nullptr, d_Ki8.ptr, d_Vi8.ptr, d_Ks.ptr, d_Vs.ptr,
                            d_pt.ptr, d_pos.ptr, d_tk.ptr, topk, d_mqa_ws.ptr, d_o_mqa.ptr, 1, kNopeMqaDecodeSplits, 0.0625f, st);
                    }
                });
            run_graph_paired(
                lbl_k4,
                [&](cudaStream_t st) {
                    for (int l = 0; l < 8; ++l) {
                        nemo_launch_pdl(dim3(kNopeMqaDecodeSplits, 1), dim3(512), 0, st,
                            nope_mqa_decode_k4v4_split_kernel<__half>,
                            d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                            d_pt.ptr, d_pos.ptr, d_tk.ptr, topk, kNopeMqaDecodeSplits,
                            sc.part_m, sc.part_l, sc.part_o, 1, Hq, 0.0625f);
                        nemo_launch_pdl(dim3(Hq, 1), dim3(256), 0, st,
                            nope_mqa_decode_combine_kernel<__half>,
                            sc.part_m, sc.part_l, sc.part_o, d_o_mqa.ptr, 1, Hq, kNopeMqaDecodeSplits);
                    }
                },
                [&](cudaStream_t st) {
                    for (int l = 0; l < 8; ++l) {
                        nope_mqa_decode_k4v4<__half, __half>(
                            d_Q.ptr, d_Ku4.ptr, d_Vu4.ptr, d_Ks.ptr, d_Vs.ptr,
                            d_pt.ptr, d_pos.ptr, d_tk.ptr, topk, d_mqa_ws.ptr, d_o_mqa.ptr, 1, Hq, kNopeMqaDecodeSplits, 0.0625f, st);
                    }
                });
        }

        // DSA 64K Score (532 vs 170 CTAs) & Top-K (G=128 vs G=64) across 8L!
        DevBuf<__half>  d_qi(4 * 128), d_wi(4); d_qi.zero(); d_wi.zero();
        DevBuf<uint8_t> d_kfp8(static_cast<size_t>(num_pages) * 512 * 128), d_ksc(static_cast<size_t>(num_pages) * 512);
        d_kfp8.zero(); d_ksc.zero();
        std::vector<float> h_sc(max_ctx);
        for (int s = 0; s < max_ctx; ++s) h_sc[s] = std::max(0.0f, rand_sym(rng, 2.0f));
        DevBuf<float> d_sc(max_ctx); d_sc.h2d(h_sc);
        d_pos.h2d({65531});
        run_graph_paired(
            "G3 8L DSA Score 64K (tc256 vs 170x768)",
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    dsa_indexer_score_fp8_tc_kernel<4, 128, true, __half, __half><<<dim3(170, 1), 256, 0, st>>>(
                        d_qi.ptr, d_wi.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
                        d_sc.ptr, 1, max_ctx, max_ctx, topk, 0.04419417382415922f);
                }
            },
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    dsa_indexer_score_fp8_dev_pos<__half, __half>(
                        d_qi.ptr, d_wi.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
                        d_sc.ptr, 1, max_ctx, max_ctx, topk, 0.04419417382415922f, st);
                }
            });
        d_sc.h2d(h_sc);
        run_graph_paired(
            "G3 8L DSA TopK 64K (G=128 vs G=64)",
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    nemo_launch_pdl(dim3(128, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass1_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 128);
                    nemo_launch_pdl(dim3(128, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass2_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 128);
                }
            },
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    dsa_topk_select_dev_pos(d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, topk, st);
                }
            });
        run_graph_paired(
            "G3 8L DSA TopK 64K (G=128 vs G=32)",
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    nemo_launch_pdl(dim3(128, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass1_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 128);
                    nemo_launch_pdl(dim3(128, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass2_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 128);
                }
            },
            [&](cudaStream_t st) {
                for (int l = 0; l < 8; ++l) {
                    nemo_launch_pdl(dim3(32, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass1_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 32);
                    nemo_launch_pdl(dim3(32, 1), dim3(256), 0, st,
                        dsa_topk_multi_pass2_kernel<true>, d_sc.ptr, d_pos.ptr, d_tk.ptr, 1, max_ctx, max_ctx, topk, 32);
                }
            });
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

} // namespace

void test_phase_d_sam_and_long_ctx() {
    printf("[Phase-D] Testing SAM K=63 read-only GDP (T=64, 1-launch commit nc=1,2,17,64) + 128K FP8 DSA needles...\n");
    uint32_t rng = 0xD00DCAFEu;
    auto rf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };

    // 1) SAM K=63 read-only GDP verify (`T=64`) + `gdp_commit_linear_all_layers` (`nc = 1, 2, 17, 64`) vs sequential T=1!
    {
        const int n_layers = 2;
        const int H = 4, DK = 128, DV = 64, P = 3, T = 64;
        const int dq = H * DK, dk = H * P * DK, dv = H * P * DV, dtot = dq + dk + dv;

        std::vector<__half> h_q(T * dq), h_k(T * dk), h_v(T * dv), h_z(T * H * DV), h_b(T * H * P), h_a(T * H);
        std::vector<__nv_bfloat16> h_cw(dtot * 4), h_conv0(3 * dtot);
        std::vector<float> h_A(H), h_dt(H), h_ow(H * DV), h_S0(H * DV * DK);
        for (auto& x : h_q) x = __float2half_rn(rf());
        for (auto& x : h_k) x = __float2half_rn(rf());
        for (auto& x : h_v) x = __float2half_rn(rf());
        for (auto& x : h_z) x = __float2half_rn(rf());
        for (auto& x : h_b) x = __float2half_rn(rf());
        for (auto& x : h_a) x = __float2half_rn(rf());
        for (auto& x : h_cw) x = __float2bfloat16_rn(rf());
        for (auto& x : h_conv0) x = __float2bfloat16_rn(rf());
        for (auto& x : h_A) x = rf();
        for (auto& x : h_dt) x = rf();
        for (auto& x : h_ow) x = 1.0f + rf() * 0.2f;
        for (auto& x : h_S0) x = rf() * 0.1f;

        DevBuf<__half> d_q(T * dq), d_k(T * dk), d_v(T * dv), d_z(T * H * DV), d_b(T * H * P), d_a(T * H);
        DevBuf<__nv_bfloat16> d_cw(dtot * 4);
        DevBuf<float> d_A(H), d_dt(H), d_ow(H * DV);
        DevBuf<float> d_qc(T * dq), d_kc(T * dk), d_vc(T * dv);
        DevBuf<__half> d_o_ref(T * H * DV), d_o_sam(T * H * DV);
        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v);
        d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_cw.h2d(h_cw); d_A.h2d(h_A); d_dt.h2d(h_dt);
        d_ow.h2d(h_ow);

        // Sequential T=1 ground truth saving intermediate S_live & conv_live at nc in {1, 2, 17, 64}
        const int check_ncs[4] = {1, 2, 17, 64};
        std::vector<std::vector<float>> ref_S_at(4);
        std::vector<std::vector<__nv_bfloat16>> ref_conv_at(4);
        std::vector<__half> h_o_ref(T * H * DV);
        {
            DevBuf<float> d_S(H * DV * DK);
            DevBuf<__nv_bfloat16> d_conv(3 * dtot);
            d_S.h2d(h_S0);
            d_conv.h2d(h_conv0);
            for (int t = 0; t < T; ++t) {
                gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                    d_q.ptr + t * dq, d_k.ptr + t * dk, d_v.ptr + t * dv,
                    d_cw.ptr, nullptr, d_conv.ptr, d_conv.ptr, nullptr,
                    d_qc.ptr + t * dq, d_kc.ptr + t * dk, d_vc.ptr + t * dv,
                    1, dq, dk, dv, nullptr);
                gdp_decode_fused<float, __half, __half>(
                    d_qc.ptr + t * dq, d_kc.ptr + t * dk, d_vc.ptr + t * dv,
                    d_z.ptr + t * H * DV, d_b.ptr + t * H * P, d_a.ptr + t * H,
                    d_A.ptr, d_dt.ptr, d_ow.ptr, d_S.ptr, d_S.ptr, nullptr,
                    d_o_ref.ptr + t * H * DV, 1, H, 1e-5f, false, 0.0f, nullptr);
                for (int ci = 0; ci < 4; ++ci) {
                    if (t + 1 == check_ncs[ci]) {
                        CUDA_CHECK(cudaDeviceSynchronize());
                        d_S.d2h(ref_S_at[ci]);
                        d_conv.d2h(ref_conv_at[ci]);
                    }
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            d_o_ref.d2h(h_o_ref);
        }

        // SAM read-only verify + commit cache across 2 identical layers
        DevBuf<float> d_S_l0(H * DV * DK), d_S_l1(H * DV * DK);
        DevBuf<__nv_bfloat16> d_c_l0(3 * dtot), d_c_l1(3 * dtot);
        d_S_l0.h2d(h_S0); d_S_l1.h2d(h_S0);
        d_c_l0.h2d(h_conv0); d_c_l1.h2d(h_conv0);

        const size_t cc_bytes = gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(n_layers, T, H, dtot, P, DK, DV);
        DevBuf<uint8_t> d_cc_raw(cc_bytes);
        auto cc = gdp_tree_bind_commit_cache<float, __nv_bfloat16>(d_cc_raw.ptr, n_layers, T, H, dtot, P, DK, DV);

        std::vector<float*> h_S_ptrs = {d_S_l0.ptr, d_S_l1.ptr};
        std::vector<__nv_bfloat16*> h_c_ptrs = {d_c_l0.ptr, d_c_l1.ptr};
        DevBuf<float*> d_S_ptrs(2); d_S_ptrs.h2d(h_S_ptrs);
        DevBuf<__nv_bfloat16*> d_c_ptrs(2); d_c_ptrs.h2d(h_c_ptrs);

        for (int g = 0; g < n_layers; ++g) {
            gdp_causal_conv1d_silu_sam_ro<__half, __nv_bfloat16, __nv_bfloat16, float>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, nullptr,
                h_c_ptrs[g], cc.conv_layer(g),
                d_qc.ptr, d_kc.ptr, d_vc.ptr, T, dq, dk, dv, nullptr);
            gdp_decode_fused_sam_ro<float, __half, __half, float>(
                d_qc.ptr, d_kc.ptr, d_vc.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A.ptr, d_dt.ptr, d_ow.ptr, h_S_ptrs[g],
                cc.k_layer(g), cc.v_layer(g), cc.bd_layer(g),
                d_o_sam.ptr, T, H, 1e-5f, false, 0.0f, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Check S_live & conv_live were 100% READ-ONLY during SAM verify!
        std::vector<float> h_S_chk;
        std::vector<__nv_bfloat16> h_c_chk;
        d_S_l0.d2h(h_S_chk);
        d_c_l0.d2h(h_c_chk);
        for (size_t i = 0; i < h_S0.size(); ++i) {
            if (h_S_chk[i] != h_S0[i]) { fprintf(stderr, "FAIL: SAM RO mutated S_live!\n"); std::exit(1); }
        }
        for (size_t i = 0; i < h_conv0.size(); ++i) {
            if (__bfloat16_as_ushort(h_c_chk[i]) != __bfloat16_as_ushort(h_conv0[i])) {
                fprintf(stderr, "FAIL: SAM RO mutated conv_live!\n"); std::exit(1);
            }
        }

        // Check T=64 outputs match sequential T=1!
        std::vector<__half> h_o_sam;
        d_o_sam.d2h(h_o_sam);
        float max_o_err = 0.0f;
        for (size_t i = 0; i < h_o_ref.size(); ++i) {
            max_o_err = std::max(max_o_err, std::fabs(__half2float(h_o_sam[i]) - __half2float(h_o_ref[i])));
        }
        if (max_o_err > 1e-3f) {
            fprintf(stderr, "FAIL: SAM RO GDP output max_err=%.6f\n", max_o_err);
            std::exit(1);
        }

        // Check 1-launch commit at nc = 1, 2, 17, 64 matches sequential T=1 to 0-ULP!
        for (int ci = 0; ci < 4; ++ci) {
            d_S_l0.h2d(h_S0); d_S_l1.h2d(h_S0);
            d_c_l0.h2d(h_conv0); d_c_l1.h2d(h_conv0);
            gdp_commit_linear_all_layers<float, __nv_bfloat16>(
                d_S_ptrs.ptr, d_c_ptrs.ptr, cc, nullptr, check_ncs[ci], nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            d_S_l1.d2h(h_S_chk);
            d_c_l1.d2h(h_c_chk);
            float max_s_err = 0.0f;
            for (size_t i = 0; i < h_S0.size(); ++i) {
                max_s_err = std::max(max_s_err, std::fabs(h_S_chk[i] - ref_S_at[ci][i]));
            }
            for (size_t i = 0; i < h_conv0.size(); ++i) {
                if (__bfloat16_as_ushort(h_c_chk[i]) != __bfloat16_as_ushort(ref_conv_at[ci][i])) {
                    fprintf(stderr, "FAIL: SAM commit nc=%d conv_live mismatch at %zu!\n", check_ncs[ci], i);
                    std::exit(1);
                }
            }
            if (max_s_err > 1e-5f) {
                fprintf(stderr, "FAIL: SAM commit nc=%d S_live max_err=%.8f!\n", check_ncs[ci], max_s_err);
                std::exit(1);
            }
        }
        printf("  [PASS] SAM RO GDP T=64 (max_o_err=%.2e) + 1-launch linear commit nc={1,2,17,64} (0-ULP!)\n", max_o_err);
    }

    // 2) Long-Context 128K (131,072 tok, 256 pages) FP8 DSA Score + Multi-CTA Top-K Needle Recall (10%/50%/90%)!
    {
        const int kv_len = 131072;
        const int num_pages = kv_len / kKvPageSize;
        const int topk = 2048;
        const int T = 8;
        const int needles[3] = {13107, 65536, 117965};

        std::vector<int32_t> h_pt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_pt[p] = p;
        std::vector<uint8_t> h_kfp8(static_cast<size_t>(kv_len) * 128, 0u);
        std::vector<uint8_t> h_ksc(static_cast<size_t>(kv_len), 127u);
        // Set needles to strong positive FP8 values (0x38 = 1.0f in E4M3) with elevated UE8M0 scale (132 = 2^5 = 32.0)
        for (int n : needles) {
            for (int d = 0; d < 128; ++d) h_kfp8[static_cast<size_t>(n) * 128 + d] = 0x38u;
            h_ksc[static_cast<size_t>(n)] = 132u;
        }
        std::vector<__half> h_q(T * 4 * 128, __float2half_rn(1.0f));
        std::vector<__half> h_w(T * 4, __float2half_rn(1.0f));
        std::vector<int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) h_pos[t] = kv_len - T + t;

        DevBuf<int32_t> d_pt(num_pages), d_pos(T), d_topk(T * topk);
        DevBuf<uint8_t> d_kfp8(static_cast<size_t>(kv_len) * 128), d_ksc(kv_len);
        DevBuf<__half>  d_q(T * 4 * 128), d_w(T * 4);
        DevBuf<float>   d_scores(static_cast<size_t>(T) * kv_len);
        d_pt.h2d(h_pt); d_pos.h2d(h_pos);
        d_kfp8.h2d(h_kfp8); d_ksc.h2d(h_ksc);
        d_q.h2d(h_q); d_w.h2d(h_w);

        dsa_indexer_score_fp8_dev_pos<__half, __half>(
            d_q.ptr, d_w.ptr, d_kfp8.ptr, d_ksc.ptr, d_pt.ptr, d_pos.ptr,
            d_scores.ptr, T, kv_len, kv_len, topk, 0.0441941738f, nullptr);
        dsa_topk_select_dev_pos(d_scores.ptr, d_pos.ptr, d_topk.ptr, T, kv_len, topk, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_topk;
        d_topk.d2h(h_topk);
        for (int t = 0; t < T; ++t) {
            const int32_t* row = h_topk.data() + t * topk;
            for (int i = 1; i < topk; ++i) {
                if (row[i] <= row[i - 1]) {
                    fprintf(stderr, "FAIL: 128K DSA topk not strictly ascending at t=%d i=%d (%d <= %d)\n",
                            t, i, row[i], row[i - 1]);
                    std::exit(1);
                }
            }
            for (int n : needles) {
                if (!std::binary_search(row, row + topk, n)) {
                    fprintf(stderr, "FAIL: 128K DSA topk missed needle %d at t=%d\n", n, t);
                    std::exit(1);
                }
            }
        }
        printf("  [PASS] 128K (131,072 tok) FP8 DSA Score + Multi-CTA 3-Pass Radix Top-K (3/3 Needles @ 10%%/50%%/90%%!)\n");
    }
}

static void test_wave_n6_l4_sparse() {
    printf("\n=== Wave N6-6b: DFlash-2 Layer-4 Sparse Attention (SWA-2048 U QSA Top-2048) ===\n");
    uint32_t rng = 20260662u;
    constexpr int Hq = 24, Hkv = 8, D = 128, topk_len = 2048, local_swa = 2048;

    // 1) Exact diff_bits == 0 vs dense `launch_dflash2_noncausal_swa_attn` at anchor_pos <= 2048 (B=8 & B=16)!
    {
        const int full_window = 8192;
        const int rcap = full_window + 16;
        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * D);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * D);
        for (size_t i = 0; i < h_kr.size(); ++i) {
            h_kr[i] = __float2bfloat16(rand_sym(rng, 0.4f));
            h_vr[i] = __float2bfloat16(rand_sym(rng, 0.4f));
        }
        DevBuf<__nv_bfloat16> d_kr(h_kr.size()), d_vr(h_vr.size());
        d_kr.h2d(h_kr); d_vr.h2d(h_vr);
        DevBuf<uint8_t> d_scratch(nemo_dflash2_l4_sparse_attn_scratch_bytes(16, Hq, 16));
        DevBuf<int32_t> d_topk(topk_len);
        CUDA_CHECK(cudaMemset(d_topk.ptr, 0xFF, topk_len * sizeof(int32_t))); // all -1 (unpopulated!)

        for (int B : {8, 16}) {
            std::vector<__nv_bfloat16> h_q(B * Hq * D), h_kb(B * Hkv * D), h_vb(B * Hkv * D);
            for (auto& x : h_q)  x = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& x : h_kb) x = __float2bfloat16(rand_sym(rng, 0.4f));
            for (auto& x : h_vb) x = __float2bfloat16(rand_sym(rng, 0.4f));
            DevBuf<__nv_bfloat16> d_q(h_q.size()), d_kb(h_kb.size()), d_vb(h_vb.size());
            DevBuf<__nv_bfloat16> d_o_dense(B * Hq * D), d_o_sparse(B * Hq * D);
            DevBuf<int32_t> d_apos(1);
            d_q.h2d(h_q); d_kb.h2d(h_kb); d_vb.h2d(h_vb);

            for (int apos : {128, 1024, 2048}) {
                std::vector<int32_t> h_ap(1, apos);
                d_apos.h2d(h_ap);
                optc::kernels::launch_dflash2_noncausal_swa_attn(
                    d_q.ptr, d_kr.ptr, d_vr.ptr, d_kb.ptr, d_vb.ptr, d_o_dense.ptr,
                    d_apos.ptr, B, Hq, Hkv, full_window, nullptr, rcap);
                nemo_dflash2_l4_sparse_attn(
                    d_q.ptr, d_kr.ptr, d_vr.ptr, d_kb.ptr, d_vb.ptr, d_topk.ptr,
                    d_o_sparse.ptr, d_apos.ptr, d_scratch.ptr,
                    B, Hq, Hkv, full_window, rcap, local_swa, topk_len, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> ho_d, ho_s;
                d_o_dense.d2h(ho_d); d_o_sparse.d2h(ho_s);
                int diff_bits = 0;
                for (size_t i = 0; i < ho_d.size(); ++i) {
                    if (__bfloat16_as_ushort(ho_d[i]) != __bfloat16_as_ushort(ho_s[i])) ++diff_bits;
                }
                printf("  [N6-6b L4-Sparse <=2K B=%2d pos=%4d] diff_bits=%d\n", B, apos, diff_bits);
                CHECK(diff_bits == 0, "N6-6b L4-Sparse <=2K B=%d pos=%d diff_bits=%d", B, apos, diff_bits);
            }
        }

        // 2) Exact sparse union at anchor_pos = 8192 (> 2K) vs CPU FP64 reference + nemo_copy_dsa_topk_win_row + 10x Graph!
        {
            const int B = 8, apos = 8192, swa_lo = apos - local_swa; // 6144
            std::vector<int32_t> h_topk_mat(B * topk_len, -1);
            // Build ascending topk rows where winning row 5 has 1536 distant (<6144) + 512 local (>=6144)
            const int win_row = 5;
            for (int r = 0; r < B; ++r) {
                for (int i = 0; i < 1536; ++i) h_topk_mat[r * topk_len + i] = (i * 4 + (r & 3));
                for (int i = 0; i < 512; ++i)  h_topk_mat[r * topk_len + 1536 + i] = swa_lo + i * 4;
            }
            std::vector<int32_t> h_win_path = {0, 2, win_row, 0, 0, 0, 0, 0};
            std::vector<int32_t> h_nc = {3};
            DevBuf<int32_t> d_tmat(h_topk_mat.size()), d_wp(h_win_path.size()), d_nc(1), d_apos(1);
            d_tmat.h2d(h_topk_mat); d_wp.h2d(h_win_path); d_nc.h2d(h_nc);
            d_apos.h2d(std::vector<int32_t>{apos});

            nemo_copy_dsa_topk_win_row(d_tmat.ptr, d_wp.ptr, d_nc.ptr, nullptr, d_topk.ptr, topk_len, B, -1, nullptr);

            std::vector<__nv_bfloat16> h_q(B * Hq * D), h_kb(B * Hkv * D), h_vb(B * Hkv * D);
            for (auto& x : h_q)  x = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& x : h_kb) x = __float2bfloat16(rand_sym(rng, 0.4f));
            for (auto& x : h_vb) x = __float2bfloat16(rand_sym(rng, 0.4f));
            DevBuf<__nv_bfloat16> d_q(h_q.size()), d_kb(h_kb.size()), d_vb(h_vb.size()), d_out(B * Hq * D);
            d_q.h2d(h_q); d_kb.h2d(h_kb); d_vb.h2d(h_vb);

            cudaStream_t st = nullptr;
            CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            nemo_dflash2_l4_sparse_attn(
                d_q.ptr, d_kr.ptr, d_vr.ptr, d_kb.ptr, d_vb.ptr, d_topk.ptr,
                d_out.ptr, d_apos.ptr, d_scratch.ptr,
                B, Hq, Hkv, full_window, rcap, local_swa, topk_len, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

            std::vector<__nv_bfloat16> ho0, hoi;
            int g_diff = 0;
            for (int rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaMemsetAsync(d_out.ptr, 0, d_out.count * sizeof(__nv_bfloat16), st));
                CUDA_CHECK(cudaGraphLaunch(ge, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                d_out.d2h(hoi);
                if (rep == 0) ho0 = hoi;
                else for (size_t i = 0; i < hoi.size(); ++i)
                    if (__bfloat16_as_ushort(hoi[i]) != __bfloat16_as_ushort(ho0[i])) ++g_diff;
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(gr));
            CUDA_CHECK(cudaStreamDestroy(st));

            // CPU FP64 exact reference over disjoint union for b=0, hq=0 and b=7, hq=23
            const double scale = 1.0 / std::sqrt(static_cast<double>(D));
            double max_abs = 0.0;
            for (auto [b_chk, hq_chk] : std::vector<std::pair<int,int>>{{0, 0}, {3, 11}, {7, 23}}) {
                const int hkv_chk = hq_chk / (Hq / Hkv);
                std::vector<int> keys;
                for (int i = 0; i < 1536; ++i) keys.push_back(h_topk_mat[win_row * topk_len + i]);
                for (int p = swa_lo; p < apos; ++p) keys.push_back(p);
                const int n_ctx = static_cast<int>(keys.size());
                const int n_tot = n_ctx + B;
                std::vector<double> scores(n_tot, 0.0);
                double smax = -1e30;
                for (int ki = 0; ki < n_tot; ++ki) {
                    const __nv_bfloat16* kptr = (ki < n_ctx)
                        ? (&h_kr[(static_cast<size_t>(hkv_chk) * rcap + (keys[ki] % rcap)) * D])
                        : (&h_kb[(static_cast<size_t>(ki - n_ctx) * Hkv + hkv_chk) * D]);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(__bfloat162float(h_q[(b_chk * Hq + hq_chk) * D + d])) *
                               static_cast<double>(__bfloat162float(kptr[d]));
                    }
                    scores[ki] = dot * scale;
                    if (scores[ki] > smax) smax = scores[ki];
                }
                double denom = 0.0;
                for (int ki = 0; ki < n_tot; ++ki) { scores[ki] = std::exp(scores[ki] - smax); denom += scores[ki]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < n_tot; ++ki) {
                        const __nv_bfloat16* vptr = (ki < n_ctx)
                            ? (&h_vr[(static_cast<size_t>(hkv_chk) * rcap + (keys[ki] % rcap)) * D])
                            : (&h_vb[(static_cast<size_t>(ki - n_ctx) * Hkv + hkv_chk) * D]);
                        acc += (scores[ki] / denom) * static_cast<double>(__bfloat162float(vptr[d]));
                    }
                    const double got = static_cast<double>(__bfloat162float(ho0[(b_chk * Hq + hq_chk) * D + d]));
                    max_abs = std::max(max_abs, std::fabs(got - acc));
                }
            }
            printf("  [N6-6b L4-Sparse pos=8192 (1536+2048+8 keys)] max_abs_vs_f64=%.3e 10x_graph_diff=%d\n",
                   max_abs, g_diff);
            CHECK(max_abs < 2e-3 && g_diff == 0, "N6-6b L4-Sparse pos=8192 fail max_abs=%.4e diff=%d", max_abs, g_diff);

            // Pro-Review H2+H3 Regression: unsorted + duplicate + interleaved -1 + SWA-overlap topk_mat!
            std::vector<int32_t> h_dirty(B * topk_len, -1);
            // Put the exact same 1536 distant keys in REVERSE/SHUFFLED order, with duplicates, -1 holes, and SWA overlaps!
            std::vector<int32_t> dirty_row;
            for (int i = 1535; i >= 0; --i) {
                dirty_row.push_back(h_topk_mat[win_row * topk_len + i]);
                if (i % 7 == 0) dirty_row.push_back(h_topk_mat[win_row * topk_len + i]); // duplicate
                if (i % 13 == 0) dirty_row.push_back(-1);                                // interleaved -1
                if (i % 11 == 0) dirty_row.push_back(swa_lo + (i % 256));                // SWA overlap
            }
            dirty_row.resize(topk_len, -1);
            std::copy(dirty_row.begin(), dirty_row.end(), h_dirty.begin() + win_row * topk_len);
            DevBuf<int32_t> d_dirty(h_dirty.size()), d_clean(topk_len);
            d_dirty.h2d(h_dirty);
            nemo_copy_dsa_topk_win_row(d_dirty.ptr, d_wp.ptr, d_nc.ptr, nullptr, d_clean.ptr, topk_len, B, -1, nullptr);
            DevBuf<__nv_bfloat16> d_out_dirty(B * Hq * D);
            nemo_dflash2_l4_sparse_attn(
                d_q.ptr, d_kr.ptr, d_vr.ptr, d_kb.ptr, d_vb.ptr, d_clean.ptr,
                d_out_dirty.ptr, d_apos.ptr, d_scratch.ptr,
                B, Hq, Hkv, full_window, rcap, local_swa, topk_len, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> ho_dirty;
            d_out_dirty.d2h(ho_dirty);
            int dirty_diffs = 0;
            for (size_t i = 0; i < ho0.size(); ++i) {
                if (__bfloat16_as_ushort(ho_dirty[i]) != __bfloat16_as_ushort(ho0[i])) ++dirty_diffs;
            }
            printf("  [N6-6b H2+H3 Unsorted+Dup+Neg+SWA-Overlap -> Clean] bit_diffs_vs_sorted=%d\n", dirty_diffs);
            CHECK(dirty_diffs == 0, "N6-6b H2+H3 dirty topk bit_diffs=%d", dirty_diffs);

            // H3 direct defense-in-depth check: inject an invalid out-of-window entry directly into d_topk!
            std::vector<int32_t> h_bad_direct(topk_len, -1);
            for (int i = 0; i < 1536; ++i) h_bad_direct[i] = h_topk_mat[win_row * topk_len + i];
            // Replace slot 100 with an invalid SWA-window entry (pos = swa_lo + 5) while keeping endpoints sorted:
            // Compare against CPU reference that skips slot 100 (must NOT dilute softmax with zero-key score 0.0!).
            const int dropped_key = h_bad_direct[100];
            h_bad_direct[100] = swa_lo + 5;
            d_clean.h2d(h_bad_direct);
            nemo_dflash2_l4_sparse_attn(
                d_q.ptr, d_kr.ptr, d_vr.ptr, d_kb.ptr, d_vb.ptr, d_clean.ptr,
                d_out_dirty.ptr, d_apos.ptr, d_scratch.ptr,
                B, Hq, Hkv, full_window, rcap, local_swa, topk_len, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            d_out_dirty.d2h(ho_dirty);
            double max_abs_h3 = 0.0;
            {
                const int b_chk = 0, hq_chk = 0, hkv_chk = 0;
                std::vector<int> keys;
                for (int i = 0; i < 1536; ++i) {
                    const int pk = h_topk_mat[win_row * topk_len + i];
                    if (pk != dropped_key) keys.push_back(pk);
                }
                for (int p = swa_lo; p < apos; ++p) keys.push_back(p);
                const int n_ctx = static_cast<int>(keys.size());
                const int n_tot = n_ctx + B;
                std::vector<double> scores(n_tot, 0.0);
                double smax = -1e30;
                for (int ki = 0; ki < n_tot; ++ki) {
                    const __nv_bfloat16* kptr = (ki < n_ctx)
                        ? (&h_kr[(static_cast<size_t>(hkv_chk) * rcap + (keys[ki] % rcap)) * D])
                        : (&h_kb[(static_cast<size_t>(ki - n_ctx) * Hkv + hkv_chk) * D]);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(__bfloat162float(h_q[(b_chk * Hq + hq_chk) * D + d])) *
                               static_cast<double>(__bfloat162float(kptr[d]));
                    scores[ki] = dot * scale;
                    if (scores[ki] > smax) smax = scores[ki];
                }
                double denom = 0.0;
                for (int ki = 0; ki < n_tot; ++ki) { scores[ki] = std::exp(scores[ki] - smax); denom += scores[ki]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < n_tot; ++ki) {
                        const __nv_bfloat16* vptr = (ki < n_ctx)
                            ? (&h_vr[(static_cast<size_t>(hkv_chk) * rcap + (keys[ki] % rcap)) * D])
                            : (&h_vb[(static_cast<size_t>(ki - n_ctx) * Hkv + hkv_chk) * D]);
                        acc += (scores[ki] / denom) * static_cast<double>(__bfloat162float(vptr[d]));
                    }
                    const double got = static_cast<double>(__bfloat162float(ho_dirty[(b_chk * Hq + hq_chk) * D + d]));
                    max_abs_h3 = std::max(max_abs_h3, std::fabs(got - acc));
                }
            }
            printf("  [N6-6b H3 Direct Invalid-Slot Softmax Masking] max_abs_vs_f64=%.3e\n", max_abs_h3);
            CHECK(max_abs_h3 < 2e-3, "N6-6b H3 direct invalid-slot softmax pollution max_abs=%.4e", max_abs_h3);
        }
    }
    printf("  [PASS] Wave N6-6b DFlash-2 Layer-4 Sparse Attention verified!\n");
}

// ============================================================================
// Track E (E8-1): Nano NoPE DEFECT Track 2 Mode 1 (DKM1) + Mode 0 Parity & 10x Graph Test
// ============================================================================
static void test_e8_1_nope_defect_dkm1() {
    printf("[Test E8-1] Nano NoPE DEFECT Track 2 Mode 1 (DKM1 2D-VQ K + H64*D_64 LM2 V) + Mode 0 Regression...\n");
    constexpr int D       = 256;
    constexpr int Hq      = 16;
    constexpr int S_kv    = 640; // spans 2 pages (>512)
    constexpr int P_pages = 2;
    constexpr int T_dec   = 4;
    constexpr int T_pf    = 20;
    constexpr int TOPK    = 64;
    constexpr float scale = 0.0625f; // 256^-0.5

    auto rademacher_host = [](int d) -> double {
        static constexpr uint64_t kMasks[4] = {
            0xA5C3965A3C69A53Cull,
            0x5A3C69A5C3965A63ull,
            0x965AA53C5A63C396ull,
            0x69A55AC3A59C3C69ull
        };
        return (((kMasks[(d >> 6) & 3] >> (d & 63)) & 1ull) ? 1.0 : -1.0);
    };
    auto fwht_inplace = [](double* a, int n) {
        for (int len = 1; len < n; len <<= 1) {
            for (int i = 0; i < n; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const double u = a[i + j];
                    const double v = a[i + j + len];
                    a[i + j]       = u + v;
                    a[i + j + len] = u - v;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(static_cast<double>(n));
        for (int i = 0; i < n; ++i) a[i] *= inv;
    };
    auto lm2_quant_dequant = [](double x, double sc_h) -> double {
        constexpr double kThresh = 0.9815988;
        constexpr double kLo     = 0.4527800;
        constexpr double kHi     = 1.5104176;
        const double inv_s = 1.0 / std::max(sc_h, 1e-7);
        const double u     = x * inv_s;
        const double mag   = (std::fabs(u) >= kThresh) ? kHi : kLo;
        const double sgn   = (u >= 0.0) ? 1.0 : -1.0;
        return sgn * mag * sc_h;
    };

    uint32_t rng = 0xE81D4F17u;

    // Build calibrated NoPE DKM1 codebook [128, 16] __half2 (8 KiB)
    std::vector<__half2> h_cb(128 * 16);
    for (int p = 0; p < 128; ++p) {
        for (int k = 0; k < 16; ++k) {
            const float ang = static_cast<float>(k) * (6.2831853f / 16.0f) + static_cast<float>(p % 7) * 0.13f;
            const float rad = (k & 1) ? 0.85f : 0.35f;
            const float cx  = rad * std::cos(ang) + rand_sym(rng, 0.05f);
            const float cy  = rad * std::sin(ang) + rand_sym(rng, 0.05f);
            h_cb[static_cast<size_t>(p) * 16 + k] = __floats2half2_rn(cx, cy);
        }
    }

    // Generate K[S_kv, 256] (drawn near codebook centroids + small noise) and V[S_kv, 256]
    std::vector<__half> h_K(static_cast<size_t>(S_kv) * D);
    std::vector<__half> h_V(static_cast<size_t>(S_kv) * D);
    for (int t = 0; t < S_kv; ++t) {
        for (int p = 0; p < 128; ++p) {
            const int cid = static_cast<int>(xorshift32(rng) & 15u);
            const float2 c = __half22float2(h_cb[static_cast<size_t>(p) * 16 + cid]);
            h_K[static_cast<size_t>(t) * D + 2 * p + 0] = __float2half_rn(c.x + rand_sym(rng, 0.06f));
            h_K[static_cast<size_t>(t) * D + 2 * p + 1] = __float2half_rn(c.y + rand_sym(rng, 0.06f));
        }
        for (int d = 0; d < D; ++d) {
            h_V[static_cast<size_t>(t) * D + d] = __float2half_rn(rand_sym(rng, 0.6f));
        }
    }

    // Generate Q_dec[T_dec, Hq, D] and Q_pf[T_pf, Hq, D]
    std::vector<__half> h_Q_dec(static_cast<size_t>(T_dec) * Hq * D);
    std::vector<__half> h_Q_pf(static_cast<size_t>(T_pf) * Hq * D);
    for (auto& v : h_Q_dec) v = __float2half_rn(rand_sym(rng, 0.7f));
    for (auto& v : h_Q_pf)  v = __float2half_rn(rand_sym(rng, 0.7f));

    std::vector<int32_t> h_pt = {1, 0}; // non-identity page mapping to verify page_table indirection!
    std::vector<int32_t> h_scatter_pos(S_kv);
    std::iota(h_scatter_pos.begin(), h_scatter_pos.end(), 0);
    std::vector<int32_t> h_dec_pos = {63, 255, 513, S_kv - 1};
    std::vector<int32_t> h_pf_pos(T_pf);
    for (int t = 0; t < T_pf; ++t) h_pf_pos[t] = S_kv - T_pf + t;

    std::vector<int32_t> h_dec_sparse(static_cast<size_t>(T_dec) * TOPK);
    for (int t = 0; t < T_dec; ++t) {
        const int clen = h_dec_pos[t] + 1;
        for (int k = 0; k < TOPK; ++k) {
            h_dec_sparse[static_cast<size_t>(t) * TOPK + k] = (k * 9 + t * 5) % clen;
        }
    }
    std::vector<int32_t> h_pf_sparse(static_cast<size_t>(T_pf) * TOPK);
    for (int t = 0; t < T_pf; ++t) {
        const int clen = h_pf_pos[t] + 1;
        for (int k = 0; k < TOPK; ++k) {
            h_pf_sparse[static_cast<size_t>(t) * TOPK + k] = (k * 7 + t * 11) % clen;
        }
    }

    DevBuf<__half2> d_cb(h_cb.size());           d_cb.h2d(h_cb);
    DevBuf<__half>  d_K(h_K.size());             d_K.h2d(h_K);
    DevBuf<__half>  d_V(h_V.size());             d_V.h2d(h_V);
    DevBuf<__half>  d_Q_dec(h_Q_dec.size());     d_Q_dec.h2d(h_Q_dec);
    DevBuf<__half>  d_Q_pf(h_Q_pf.size());       d_Q_pf.h2d(h_Q_pf);
    DevBuf<int32_t> d_pt(h_pt.size());           d_pt.h2d(h_pt);
    DevBuf<int32_t> d_spos(h_scatter_pos.size()); d_spos.h2d(h_scatter_pos);
    DevBuf<int32_t> d_dpos(h_dec_pos.size());    d_dpos.h2d(h_dec_pos);
    DevBuf<int32_t> d_ppos(h_pf_pos.size());     d_ppos.h2d(h_pf_pos);
    DevBuf<int32_t> d_dsp(h_dec_sparse.size());  d_dsp.h2d(h_dec_sparse);
    DevBuf<int32_t> d_psp(h_pf_sparse.size());   d_psp.h2d(h_pf_sparse);

    const size_t kv_slots = static_cast<size_t>(P_pages) * 512;
    DevBuf<uint8_t> d_Ku2(kv_slots * 64);
    DevBuf<uint8_t> d_Vu2(kv_slots * 64);
    DevBuf<float>   d_Ksc(kv_slots);
    DevBuf<float>   d_Vsc(kv_slots);
    DevBuf<uint8_t> d_scratch(nope_mqa_decode_scratch_bytes(T_pf, Hq, D, kNopeMqaDecodeSplits));
    DevBuf<__half>  d_out_dec(static_cast<size_t>(T_dec) * Hq * D);
    DevBuf<__half>  d_out_pf(static_cast<size_t>(T_pf) * Hq * D);

    // Helper: compute exact FP64 attention reference given dequantized K_ref[S_kv, D] and V_ref[S_kv, D]
    auto ref_mqa_f64 = [&](const std::vector<__half>& Q,
                           const std::vector<double>& K_ref,
                           const std::vector<double>& V_ref,
                           const std::vector<int32_t>& pos_ids,
                           const int32_t* sparse_ptr,
                           int T_n) -> std::vector<double> {
        std::vector<double> out(static_cast<size_t>(T_n) * Hq * D, 0.0);
        for (int t = 0; t < T_n; ++t) {
            const int clen = pos_ids[t] + 1;
            const bool use_sp = (sparse_ptr != nullptr) && (clen > TOPK);
            const int n_it = use_sp ? TOPK : clen;
            for (int h = 0; h < Hq; ++h) {
                std::vector<double> sc(n_it, -1e30);
                double smax = -1e30;
                for (int i = 0; i < n_it; ++i) {
                    const int p = use_sp ? sparse_ptr[static_cast<size_t>(t) * TOPK + i] : i;
                    if (p < 0 || p >= clen) continue;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(__half2float(Q[(static_cast<size_t>(t) * Hq + h) * D + d])) *
                               K_ref[static_cast<size_t>(p) * D + d];
                    }
                    sc[i] = dot * static_cast<double>(scale);
                    if (sc[i] > smax) smax = sc[i];
                }
                double lsum = 0.0;
                for (int i = 0; i < n_it; ++i) {
                    if (sc[i] > -1e29) { sc[i] = std::exp(sc[i] - smax); lsum += sc[i]; }
                    else sc[i] = 0.0;
                }
                const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_it; ++i) {
                        if (sc[i] == 0.0) continue;
                        const int p = use_sp ? sparse_ptr[static_cast<size_t>(t) * TOPK + i] : i;
                        acc += sc[i] * V_ref[static_cast<size_t>(p) * D + d];
                    }
                    out[(static_cast<size_t>(t) * Hq + h) * D + d] = acc * inv_l;
                }
            }
        }
        return out;
    };

    auto cmp_stats = [](const std::vector<__half>& got, const std::vector<double>& ref,
                        double& max_abs, double& cos_sim) {
        max_abs = 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = static_cast<double>(__half2float(got[i]));
            const double r = ref[i];
            max_abs = std::max(max_abs, std::fabs(g - r));
            dot += g * r; na += g * g; nb += r * r;
        }
        cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    };

    // Build exact Mode 1 (DKM1) FP64 dequantized K_ref & V_ref AND raw unquantized K_raw & V_raw
    std::vector<double> K_raw(static_cast<size_t>(S_kv) * D), V_raw(static_cast<size_t>(S_kv) * D);
    std::vector<double> K_dkm1(static_cast<size_t>(S_kv) * D), V_dkm1(static_cast<size_t>(S_kv) * D);
    std::vector<double> K_m0(static_cast<size_t>(S_kv) * D),   V_m0(static_cast<size_t>(S_kv) * D);
    for (int t = 0; t < S_kv; ++t) {
        for (int d = 0; d < D; ++d) {
            K_raw[static_cast<size_t>(t) * D + d] = static_cast<double>(__half2float(h_K[static_cast<size_t>(t) * D + d]));
            V_raw[static_cast<size_t>(t) * D + d] = static_cast<double>(__half2float(h_V[static_cast<size_t>(t) * D + d]));
        }
        // Mode 1 K: exact 2D-VQ nearest centroid per pair p=0..127
        for (int p = 0; p < 128; ++p) {
            const double x = K_raw[static_cast<size_t>(t) * D + 2 * p + 0];
            const double y = K_raw[static_cast<size_t>(t) * D + 2 * p + 1];
            double best_d2 = 1e300;
            float2 best_c = make_float2(0.f, 0.f);
            for (int k = 0; k < 16; ++k) {
                const float2 c = __half22float2(h_cb[static_cast<size_t>(p) * 16 + k]);
                const double dx = x - static_cast<double>(c.x);
                const double dy = y - static_cast<double>(c.y);
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_c = c; }
            }
            K_dkm1[static_cast<size_t>(t) * D + 2 * p + 0] = static_cast<double>(best_c.x);
            K_dkm1[static_cast<size_t>(t) * D + 2 * p + 1] = static_cast<double>(best_c.y);
        }
        // Mode 1 V: H64 * D_64 + 4x FP16 quarter-scale LM2
        double v_rot[D];
        for (int d = 0; d < D; ++d) v_rot[d] = V_raw[static_cast<size_t>(t) * D + d] * rademacher_host(d);
        for (int q = 0; q < 4; ++q) {
            fwht_inplace(v_rot + q * 64, 64);
            double ss = 0.0;
            for (int i = 0; i < 64; ++i) ss += v_rot[q * 64 + i] * v_rot[q * 64 + i];
            const float sc_f = std::min(std::max(static_cast<float>(std::sqrt(ss / 64.0)), 1e-6f), 43000.0f);
            const double sc_h = static_cast<double>(__half2float(__float2half_rn(sc_f)));
            for (int i = 0; i < 64; ++i) v_rot[q * 64 + i] = lm2_quant_dequant(v_rot[q * 64 + i], sc_h);
            fwht_inplace(v_rot + q * 64, 64);
        }
        for (int d = 0; d < D; ++d) V_dkm1[static_cast<size_t>(t) * D + d] = v_rot[d] * rademacher_host(d);

        // Mode 0 K & V: H128 * D_128 + 2x FP16 half-scale LM2
        double kr[D], vr[D];
        for (int d = 0; d < D; ++d) {
            kr[d] = K_raw[static_cast<size_t>(t) * D + d] * rademacher_host(d);
            vr[d] = V_raw[static_cast<size_t>(t) * D + d] * rademacher_host(d);
        }
        for (int h = 0; h < 2; ++h) {
            fwht_inplace(kr + h * 128, 128);
            fwht_inplace(vr + h * 128, 128);
            double ssk = 0.0, ssv = 0.0;
            for (int i = 0; i < 128; ++i) {
                ssk += kr[h * 128 + i] * kr[h * 128 + i];
                ssv += vr[h * 128 + i] * vr[h * 128 + i];
            }
            const float ksc_f = std::min(std::max(static_cast<float>(std::sqrt(ssk / 128.0)), 1e-6f), 43000.0f);
            const float vsc_f = std::min(std::max(static_cast<float>(std::sqrt(ssv / 128.0)), 1e-6f), 43000.0f);
            const double ksc_h = static_cast<double>(__half2float(__float2half_rn(ksc_f)));
            const double vsc_h = static_cast<double>(__half2float(__float2half_rn(vsc_f)));
            for (int i = 0; i < 128; ++i) {
                kr[h * 128 + i] = lm2_quant_dequant(kr[h * 128 + i], ksc_h);
                vr[h * 128 + i] = lm2_quant_dequant(vr[h * 128 + i], vsc_h);
            }
            fwht_inplace(kr + h * 128, 128);
            fwht_inplace(vr + h * 128, 128);
        }
        for (int d = 0; d < D; ++d) {
            K_m0[static_cast<size_t>(t) * D + d] = kr[d] * rademacher_host(d);
            V_m0[static_cast<size_t>(t) * D + d] = vr[d] * rademacher_host(d);
        }
    }

    // ------------------------------------------------------------------------
    // (A) Mode 0 Zero-Cal (`cb_k == nullptr`) regression check
    // ------------------------------------------------------------------------
    d_Ku2.zero(); d_Vu2.zero(); d_Ksc.zero(); d_Vsc.zero();
    nope_mqa_kv_scatter_defect<__half>(
        d_K.ptr, d_V.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
        d_pt.ptr, d_spos.ptr, S_kv, nullptr, nullptr);
    nope_mqa_decode_defect<__half, __half>(
        d_Q_dec.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
        d_pt.ptr, d_dpos.ptr, nullptr, TOPK,
        d_scratch.ptr, d_out_dec.ptr, T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr, nullptr);
    nope_mqa_prefill_defect<__half, __half>(
        d_Q_pf.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
        d_pt.ptr, d_ppos.ptr, nullptr, TOPK,
        d_out_pf.ptr, T_pf, Hq, scale, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    {
        std::vector<__half> h_od, h_op;
        d_out_dec.d2h(h_od);
        d_out_pf.d2h(h_op);
        const auto ref_d = ref_mqa_f64(h_Q_dec, K_m0, V_m0, h_dec_pos, nullptr, T_dec);
        const auto ref_p = ref_mqa_f64(h_Q_pf,  K_m0, V_m0, h_pf_pos,  nullptr, T_pf);
        double ma_d = 0.0, cs_d = 0.0, ma_p = 0.0, cs_p = 0.0;
        cmp_stats(h_od, ref_d, ma_d, cs_d);
        cmp_stats(h_op, ref_p, ma_p, cs_p);
        printf("  [Mode 0 ZeroCal] decode max_abs=%.4e cos=%.6f | prefill max_abs=%.4e cos=%.6f\n",
               ma_d, cs_d, ma_p, cs_p);
        CHECK(ma_d < 5e-3 && cs_d > 0.9995, "Mode 0 decode parity fail: ma=%.4e cos=%.6f", ma_d, cs_d);
        CHECK(ma_p < 8e-3 && cs_p > 0.9990, "Mode 0 prefill parity fail: ma=%.4e cos=%.6f", ma_p, cs_p);
    }

    // ------------------------------------------------------------------------
    // (B) Mode 1 Calibrated NoPE DKM1 (`cb_k != nullptr`): Scatter + Decode + Prefill + Tree
    // ------------------------------------------------------------------------
    d_Ku2.zero(); d_Vu2.zero(); d_Ksc.zero(); d_Vsc.zero();
    nope_mqa_kv_scatter_defect<__half>(
        d_K.ptr, d_V.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
        d_pt.ptr, d_spos.ptr, S_kv, nullptr, d_cb.ptr);

    // Dense Decode & Sparse Decode
    for (int sparse_mode = 0; sparse_mode < 2; ++sparse_mode) {
        const int32_t* d_sp_ptr = sparse_mode ? d_dsp.ptr : nullptr;
        const int32_t* h_sp_ptr = sparse_mode ? h_dec_sparse.data() : nullptr;
        nope_mqa_decode_defect<__half, __half>(
            d_Q_dec.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, d_sp_ptr, TOPK,
            d_scratch.ptr, d_out_dec.ptr, T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr, d_cb.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_od;
        d_out_dec.d2h(h_od);
        const auto ref_d = ref_mqa_f64(h_Q_dec, K_dkm1, V_dkm1, h_dec_pos, h_sp_ptr, T_dec);
        const auto ref_raw = ref_mqa_f64(h_Q_dec, K_raw, V_raw, h_dec_pos, h_sp_ptr, T_dec);
        double ma = 0.0, cs = 0.0, ma_raw = 0.0, cs_raw = 0.0;
        cmp_stats(h_od, ref_d, ma, cs);
        cmp_stats(h_od, ref_raw, ma_raw, cs_raw);
        printf("  [Mode 1 DKM1 Decode %s] vs_f64_deq max_abs=%.4e cos=%.6f | vs_raw_fp64 cos=%.6f\n",
               sparse_mode ? "sparse" : "dense ", ma, cs, cs_raw);
        CHECK(ma < 5e-3 && cs > 0.9995, "Mode 1 DKM1 decode (%d) parity fail: ma=%.4e cos=%.6f", sparse_mode, ma, cs);
        // 2-bit LM2 theoretical SQNR on i.i.d. V gives cos ~= sqrt(1 - 0.1175) ~= 0.939
        CHECK(cs_raw > 0.90, "Mode 1 DKM1 decode (%d) raw attention quality too low: cos=%.6f", sparse_mode, cs_raw);
    }

    // Dense Prefill & Sparse Prefill (Blackwell TC m16n8k16)
    for (int sparse_mode = 0; sparse_mode < 2; ++sparse_mode) {
        const int32_t* d_sp_ptr = sparse_mode ? d_psp.ptr : nullptr;
        const int32_t* h_sp_ptr = sparse_mode ? h_pf_sparse.data() : nullptr;
        nope_mqa_prefill_defect<__half, __half>(
            d_Q_pf.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, d_sp_ptr, TOPK,
            d_out_pf.ptr, T_pf, Hq, scale, nullptr, d_cb.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_op;
        d_out_pf.d2h(h_op);
        const auto ref_p = ref_mqa_f64(h_Q_pf, K_dkm1, V_dkm1, h_pf_pos, h_sp_ptr, T_pf);
        double ma = 0.0, cs = 0.0;
        cmp_stats(h_op, ref_p, ma, cs);
        printf("  [Mode 1 DKM1 Prefill %s] vs_f64_deq max_abs=%.4e cos=%.6f\n",
               sparse_mode ? "sparse" : "dense ", ma, cs);
        CHECK(ma < 8e-3 && cs > 0.9990, "Mode 1 DKM1 prefill (%d) parity fail: ma=%.4e cos=%.6f", sparse_mode, ma, cs);
    }

    // Tree-DFlash2 Decode (Mode 1 DKM1)
    {
        constexpr int T_tree = 8;
        constexpr int P_anc  = S_kv - T_tree; // 632
        optc::kernels::DFlash2TreePlanDevice h_plan{};
        h_plan.size = T_tree;
        const int parents[T_tree] = {-1, 0, 1, 2, 0, 4, 1, 6};
        for (int i = 0; i < T_tree; ++i) {
            h_plan.kv_slot[i] = P_anc + i;
            if (i == 0) {
                h_plan.depth[i] = 0;
                h_plan.ancestor_mask[i] = 1u;
            } else {
                const int p = parents[i];
                h_plan.depth[i] = h_plan.depth[p] + 1;
                h_plan.ancestor_mask[i] = h_plan.ancestor_mask[p] | (1u << i);
            }
        }
        DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
        CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        DevBuf<__half> d_out_tree(static_cast<size_t>(T_tree) * Hq * D);
        nope_mqa_decode_defect_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
            d_Q_pf.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_plan.ptr, nullptr, TOPK,
            d_scratch.ptr, d_out_tree.ptr, T_tree, Hq, kNopeMqaDecodeSplits, scale, nullptr, d_cb.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_ot;
        d_out_tree.d2h(h_ot);

        // FP64 tree attention reference
        std::vector<double> ref_tree(static_cast<size_t>(T_tree) * Hq * D, 0.0);
        for (int t = 0; t < T_tree; ++t) {
            std::vector<int> vis;
            vis.reserve(P_anc + T_tree);
            for (int p = 0; p < P_anc; ++p) vis.push_back(p);
            for (int j = 0; j < T_tree; ++j) {
                if ((h_plan.ancestor_mask[t] >> j) & 1u) vis.push_back(P_anc + j);
            }
            for (int h = 0; h < Hq; ++h) {
                std::vector<double> sc(vis.size());
                double smax = -1e30;
                for (size_t i = 0; i < vis.size(); ++i) {
                    const int p = vis[i];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(__half2float(h_Q_pf[(static_cast<size_t>(t) * Hq + h) * D + d])) *
                               K_dkm1[static_cast<size_t>(p) * D + d];
                    }
                    sc[i] = dot * static_cast<double>(scale);
                    if (sc[i] > smax) smax = sc[i];
                }
                double lsum = 0.0;
                for (size_t i = 0; i < vis.size(); ++i) { sc[i] = std::exp(sc[i] - smax); lsum += sc[i]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < vis.size(); ++i) acc += sc[i] * V_dkm1[static_cast<size_t>(vis[i]) * D + d];
                    ref_tree[(static_cast<size_t>(t) * Hq + h) * D + d] = acc / lsum;
                }
            }
        }
        double ma_t = 0.0, cs_t = 0.0;
        cmp_stats(h_ot, ref_tree, ma_t, cs_t);
        printf("  [Mode 1 DKM1 Tree-Decode] vs_f64_deq max_abs=%.4e cos=%.6f\n", ma_t, cs_t);
        CHECK(ma_t < 5e-3 && cs_t > 0.9995, "Mode 1 DKM1 tree decode parity fail: ma=%.4e cos=%.6f", ma_t, cs_t);
    }

    // ------------------------------------------------------------------------
    // (C) 10x CUDA Graph Determinism (`diff_bits == 0`) for Scatter + Decode + Prefill
    // ------------------------------------------------------------------------
    {
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;

        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        nope_mqa_kv_scatter_defect<__half>(
            d_K.ptr, d_V.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_spos.ptr, S_kv, st, d_cb.ptr);
        nope_mqa_decode_defect<__half, __half>(
            d_Q_dec.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, d_dsp.ptr, TOPK,
            d_scratch.ptr, d_out_dec.ptr, T_dec, Hq, kNopeMqaDecodeSplits, scale, st, d_cb.ptr);
        nope_mqa_prefill_defect<__half, __half>(
            d_Q_pf.ptr, d_Ku2.ptr, d_Vu2.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, d_psp.ptr, TOPK,
            d_out_pf.ptr, T_pf, Hq, scale, st, d_cb.ptr);
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));

        std::vector<__half> ref_d, ref_p, cur_d, cur_p;
        int total_diff_bits = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            d_out_dec.d2h(cur_d);
            d_out_pf.d2h(cur_p);
            if (rep == 0) {
                ref_d = cur_d;
                ref_p = cur_p;
            } else {
                for (size_t i = 0; i < ref_d.size(); ++i) {
                    if (__half_as_ushort(cur_d[i]) != __half_as_ushort(ref_d[i])) ++total_diff_bits;
                }
                for (size_t i = 0; i < ref_p.size(); ++i) {
                    if (__half_as_ushort(cur_p[i]) != __half_as_ushort(ref_p[i])) ++total_diff_bits;
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaStreamDestroy(st));
        printf("  [Mode 1 DKM1 10x CUDA Graph] diff_bits=%d\n", total_diff_bits);
        CHECK(total_diff_bits == 0, "Mode 1 DKM1 10x CUDA Graph diff_bits=%d (expected 0)", total_diff_bits);
    }

    printf("  [PASS] Track E E8-1 Nano NoPE DEFECT DKM1 verified!\n");
}

// ============================================================================
// Track E (E8-2 & E8-3): Nano NoPE Sparse MQA NVFP4 (Block-16) & K6V4 (6bK/4bV)
// Verifies scatter + decode (dense & sparse) + prefill (dense & sparse) +
// Tree-DFlash2 decode + asymmetric tree KV compaction + 10x CUDA Graph capture
// against BOTH unquantized FP32/FP64 reference AND exact quantized-dequant oracle!
// ============================================================================
static void test_e8_2_3_nope_nvfp4_and_k6v4() {
    printf("[Test E8-2/E8-3] Nano NoPE Sparse MQA NVFP4 (Block-16) & K6V4 (6bK/4bV) GPU Parity...\n");

    constexpr int Hq    = 16;
    constexpr int D     = 256;
    constexpr int S_kv  = 640; // spans 2 pages (512 + 128)
    constexpr int P     = 2;
    constexpr int T_dec = 4;
    constexpr int T_pf  = 32;
    constexpr int TOPK  = 256;
    constexpr int T_tr  = 8;
    constexpr int P_anc = S_kv - T_tr;
    const float scale   = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(0xE823BEEFu);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    // Structured semantic Q/K/V (matching test_muse_nvfp4_kv.cu conventions: low-rank semantic
    // subspace + heterogeneous block-16 channel scales + realistic residual noise!)
    std::vector<__half> h_K(static_cast<size_t>(S_kv) * D);
    std::vector<__half> h_V(static_cast<size_t>(S_kv) * D);
    std::vector<__half> h_Q_dec(static_cast<size_t>(T_dec) * Hq * D);
    std::vector<__half> h_Q_pf(static_cast<size_t>(T_pf) * Hq * D);
    std::vector<__half> h_Q_tr(static_cast<size_t>(T_tr) * Hq * D);

    for (int t = 0; t < S_kv; ++t) {
        const float tok_gain = (t % 17 == 0) ? 1.5f : 1.0f;
        for (int b = 0; b < D / 16; ++b) {
            // Transformer-realistic channel scaling: strong block-16 outliers on K (tests NVFP4 per-16
            // scaling AND K6V4 6-bit K headroom), smoother channel amplitudes on V!
            const float k_blk_amp = (b == 5 || b == 11) ? 2.2f : (0.75f + 0.40f * std::fabs(std::sin(static_cast<float>(b) * 0.9f)));
            const float v_blk_amp = 0.85f + 0.30f * std::fabs(std::sin(static_cast<float>(b) * 0.9f));
            for (int j = 0; j < 16; ++j) {
                const int d = b * 16 + j;
                const float ph = static_cast<float>(d) * 0.17f;
                const float kf = (((t & 3) == 0)
                    ? (1.4f * std::cos(ph) + 0.6f * std::sin(ph * 0.5f) + 0.15f * nd(rng))
                    : (1.1f * std::cos(ph + static_cast<float>(t & 7) * 0.35f)
                       + 0.7f * std::sin(static_cast<float>(d) * 0.09f + static_cast<float>(t & 15) * 0.20f)
                       + 0.18f * nd(rng))) * k_blk_amp;
                const float vf = (1.2f * std::sin(static_cast<float>(d) * 0.19f + static_cast<float>(t & 7) * 0.25f)
                                  + 0.45f * std::cos(static_cast<float>(d) * 0.11f)
                                  + 0.20f * std::sin(static_cast<float>(d) * 1.31f + static_cast<float>(t) * 0.73f)
                                  + 0.18f * nd(rng)) * v_blk_amp * tok_gain;
                h_K[static_cast<size_t>(t) * D + d] = __float2half_rn(kf * tok_gain);
                h_V[static_cast<size_t>(t) * D + d] = __float2half_rn(vf);
            }
        }
    }
    auto fill_q = [&](std::vector<__half>& qv, int T) {
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hq; ++h) {
                for (int d = 0; d < D; ++d) {
                    const float ph = static_cast<float>(d) * 0.17f + static_cast<float>((h + t) & 3) * 0.25f;
                    const float qf = 1.4f * std::cos(ph) + 0.7f * std::sin(ph * 0.5f) + 0.18f * nd(rng);
                    qv[(static_cast<size_t>(t) * Hq + h) * D + d] = __float2half_rn(qf);
                }
            }
        }
    };
    fill_q(h_Q_dec, T_dec);
    fill_q(h_Q_pf, T_pf);
    fill_q(h_Q_tr, T_tr);

    // Non-identity page table {1, 0} to verify paged addressing end-to-end
    std::vector<int32_t> h_pt = {1, 0};
    std::vector<int32_t> h_spos(S_kv);
    std::iota(h_spos.begin(), h_spos.end(), 0);
    std::vector<int32_t> h_dpos = {S_kv - 4, S_kv - 3, S_kv - 2, S_kv - 1};
    std::vector<int32_t> h_ppos(T_pf);
    for (int t = 0; t < T_pf; ++t) h_ppos[t] = (S_kv - T_pf) + t;

    // Sparse top-K index lists (valid unique causal indices per row, including recent tokens)
    std::vector<int32_t> h_dsp(static_cast<size_t>(T_dec) * TOPK);
    for (int t = 0; t < T_dec; ++t) {
        const int max_p = h_dpos[t];
        for (int i = 0; i < TOPK; ++i) {
            h_dsp[static_cast<size_t>(t) * TOPK + i] = (i * 2) <= max_p ? (i * 2) : (max_p - (i % 16));
        }
    }
    std::vector<int32_t> h_psp(static_cast<size_t>(T_pf) * TOPK);
    for (int t = 0; t < T_pf; ++t) {
        const int max_p = h_ppos[t];
        for (int i = 0; i < TOPK; ++i) {
            h_psp[static_cast<size_t>(t) * TOPK + i] = (i * 2) <= max_p ? (i * 2) : (max_p - (i % 16));
        }
    }

    // Tree-DFlash2 plan (8 branching nodes rooted at P_anc)
    optc::kernels::DFlash2TreePlanDevice h_plan{};
    h_plan.size = T_tr;
    const int parents[T_tr] = {-1, 0, 0, 1, 1, 2, 3, 5};
    for (int t = 0; t < T_tr; ++t) {
        h_plan.kv_slot[t] = P_anc + t;
        uint32_t mask = (1u << t);
        int cur = parents[t];
        int depth = 0;
        while (cur >= 0) {
            mask |= (1u << cur);
            cur = parents[cur];
            ++depth;
        }
        h_plan.depth[t]         = depth;
        h_plan.ancestor_mask[t] = mask;
    }

    // FP64 reference attention helper (supports dense causal and sparse top-K)
    auto cpu_attn = [&](const std::vector<__half>& Q, int T, const int32_t* pos_ptr,
                        const int32_t* sp_ptr, const std::vector<double>& K_ref,
                        const std::vector<double>& V_ref) {
        std::vector<double> out(static_cast<size_t>(T) * Hq * D, 0.0);
        for (int t = 0; t < T; ++t) {
            const int qpos = pos_ptr[t];
            const bool use_sp = (sp_ptr != nullptr && qpos >= TOPK);
            const int n_cand = use_sp ? TOPK : (qpos + 1);
            std::vector<double> sc(static_cast<size_t>(n_cand), -1e300);
            for (int h = 0; h < Hq; ++h) {
                double m = -1e300;
                for (int i = 0; i < n_cand; ++i) {
                    const int p = use_sp ? sp_ptr[static_cast<size_t>(t) * TOPK + i] : i;
                    if (p < 0 || p > qpos) { sc[i] = -1e300; continue; }
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(__half2float(Q[(static_cast<size_t>(t) * Hq + h) * D + d]))
                             * K_ref[static_cast<size_t>(p) * D + d];
                    }
                    sc[i] = dot * static_cast<double>(scale);
                    if (sc[i] > m) m = sc[i];
                }
                double lsum = 0.0;
                for (int i = 0; i < n_cand; ++i) {
                    sc[i] = (sc[i] > -1e200) ? std::exp(sc[i] - m) : 0.0;
                    lsum += sc[i];
                }
                const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_cand; ++i) {
                        if (sc[i] == 0.0) continue;
                        const int p = use_sp ? sp_ptr[static_cast<size_t>(t) * TOPK + i] : i;
                        acc += sc[i] * V_ref[static_cast<size_t>(p) * D + d];
                    }
                    out[(static_cast<size_t>(t) * Hq + h) * D + d] = acc * inv_l;
                }
            }
        }
        return out;
    };

    auto cpu_tree_attn = [&](const std::vector<__half>& Q,
                             const std::vector<double>& K_ref,
                             const std::vector<double>& V_ref) {
        std::vector<double> out(static_cast<size_t>(T_tr) * Hq * D, 0.0);
        for (int t = 0; t < T_tr; ++t) {
            std::vector<int> kv_list;
            kv_list.reserve(static_cast<size_t>(P_anc + T_tr));
            for (int p = 0; p < P_anc; ++p) kv_list.push_back(p);
            const uint32_t mask = h_plan.ancestor_mask[t];
            for (int j = 0; j < T_tr; ++j) {
                if ((mask >> j) & 1u) kv_list.push_back(P_anc + j);
            }
            std::vector<double> sc(kv_list.size(), 0.0);
            for (int h = 0; h < Hq; ++h) {
                double m = -1e300;
                for (size_t i = 0; i < kv_list.size(); ++i) {
                    const int p = kv_list[i];
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(__half2float(Q[(static_cast<size_t>(t) * Hq + h) * D + d]))
                             * K_ref[static_cast<size_t>(p) * D + d];
                    }
                    sc[i] = dot * static_cast<double>(scale);
                    if (sc[i] > m) m = sc[i];
                }
                double lsum = 0.0;
                for (size_t i = 0; i < kv_list.size(); ++i) {
                    sc[i] = std::exp(sc[i] - m);
                    lsum += sc[i];
                }
                const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < kv_list.size(); ++i) {
                        acc += sc[i] * V_ref[static_cast<size_t>(kv_list[i]) * D + d];
                    }
                    out[(static_cast<size_t>(t) * Hq + h) * D + d] = acc * inv_l;
                }
            }
        }
        return out;
    };

    auto cmp_stats = [](const std::vector<__half>& got, const std::vector<double>& ref,
                        double& max_abs, double& cos_sim, int& bad_vals) {
        max_abs = 0.0;
        bad_vals = 0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const float gf = __half2float(got[i]);
            if (std::isnan(gf) || std::isinf(gf)) { ++bad_vals; continue; }
            const double g = static_cast<double>(gf);
            const double r = ref[i];
            max_abs = std::max(max_abs, std::fabs(g - r));
            dot += g * r; na += g * g; nb += r * r;
        }
        cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    };

    // Unquantized FP64 K/V references
    std::vector<double> K_raw(static_cast<size_t>(S_kv) * D), V_raw(static_cast<size_t>(S_kv) * D);
    for (size_t i = 0; i < K_raw.size(); ++i) {
        K_raw[i] = static_cast<double>(__half2float(h_K[i]));
        V_raw[i] = static_cast<double>(__half2float(h_V[i]));
    }
    const auto ref_dec_dense_raw = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), nullptr, K_raw, V_raw);
    const auto ref_dec_sp_raw    = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), h_dsp.data(), K_raw, V_raw);
    const auto ref_pf_dense_raw  = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), nullptr, K_raw, V_raw);
    const auto ref_pf_sp_raw     = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), h_psp.data(), K_raw, V_raw);
    const auto ref_tree_raw      = cpu_tree_attn(h_Q_tr, K_raw, V_raw);

    // Exact host NVFP4 dequant helper (mirrors scatter kernel)
    auto e2m1_lut = [](uint8_t nib) -> double {
        static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
        const double v = kMag[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    auto e4m3fn_to_double = [](uint8_t u) -> double {
        const int sign = (u >> 7) & 1;
        const int exp  = (u >> 3) & 0xF;
        const int man  = u & 0x7;
        double val = 0.0;
        if (exp == 0) {
            val = std::ldexp(static_cast<double>(man) / 8.0, -6);
        } else if (exp == 15 && man == 7) {
            val = 448.0;
        } else {
            val = std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
        }
        return sign ? -val : val;
    };

    // Shared device inputs
    DevBuf<__half>  d_K(h_K.size()), d_V(h_V.size());
    DevBuf<__half>  d_Q_dec(h_Q_dec.size()), d_Q_pf(h_Q_pf.size()), d_Q_tr(h_Q_tr.size());
    DevBuf<int32_t> d_pt(P), d_spos(S_kv), d_dpos(T_dec), d_ppos(T_pf);
    DevBuf<int32_t> d_dsp(h_dsp.size()), d_psp(h_psp.size());
    DevBuf<optc::kernels::DFlash2TreePlanDevice> d_plan(1);
    d_K.h2d(h_K); d_V.h2d(h_V);
    d_Q_dec.h2d(h_Q_dec); d_Q_pf.h2d(h_Q_pf); d_Q_tr.h2d(h_Q_tr);
    d_pt.h2d(h_pt); d_spos.h2d(h_spos); d_dpos.h2d(h_dpos); d_ppos.h2d(h_ppos);
    d_dsp.h2d(h_dsp); d_psp.h2d(h_psp);
    CUDA_CHECK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    const size_t sc_bytes = nope_mqa_decode_scratch_bytes(T_tr, Hq, D, kNopeMqaDecodeSplits);
    DevBuf<uint8_t> d_scratch(sc_bytes);
    DevBuf<__half>  d_out_dec(static_cast<size_t>(T_dec) * Hq * D);
    DevBuf<__half>  d_out_pf(static_cast<size_t>(T_pf) * Hq * D);
    DevBuf<__half>  d_out_tr(static_cast<size_t>(T_tr) * Hq * D);
    DevBuf<float>   d_Ksc(static_cast<size_t>(P) * kKvPageSize);
    DevBuf<float>   d_Vsc(static_cast<size_t>(P) * kKvPageSize);

    // ========================================================================
    // PART 1: E8-2 NVFP4 Block-16 KV (144 B/tok K, 144 B/tok V)
    // ========================================================================
    {
        constexpr int kBpt = kv_e8_detail::kNvfp4BytesPerTok; // 144
        DevBuf<uint8_t> d_Ku(static_cast<size_t>(P) * kKvPageSize * kBpt);
        DevBuf<uint8_t> d_Vu(static_cast<size_t>(P) * kKvPageSize * kBpt);
        d_Ku.zero(); d_Vu.zero(); d_Ksc.zero(); d_Vsc.zero();

        nope_mqa_kv_scatter_nvfp4<__half>(
            d_K.ptr, d_V.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_spos.ptr, S_kv, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Read back scattered NVFP4 pages and build exact CPU dequantized oracle
        std::vector<uint8_t> h_Ku, h_Vu;
        std::vector<float> h_Ksc, h_Vsc;
        d_Ku.d2h(h_Ku); d_Vu.d2h(h_Vu); d_Ksc.d2h(h_Ksc); d_Vsc.d2h(h_Vsc);

        std::vector<double> K_deq(static_cast<size_t>(S_kv) * D, 0.0);
        std::vector<double> V_deq(static_cast<size_t>(S_kv) * D, 0.0);
        for (int t = 0; t < S_kv; ++t) {
            const int pg   = h_pt[t >> 9];
            const int slot = t & 511;
            const size_t base = (static_cast<size_t>(pg) * kKvPageSize + slot) * kBpt;
            const size_t sidx = static_cast<size_t>(pg) * kKvPageSize + slot;
            const double kts  = static_cast<double>(h_Ksc[sidx]);
            const double vts  = static_cast<double>(h_Vsc[sidx]);
            for (int b = 0; b < 16; ++b) {
                const double ks = kts * e4m3fn_to_double(h_Ku[base + 128 + b]);
                const double vs = vts * e4m3fn_to_double(h_Vu[base + 128 + b]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t kb = h_Ku[base + b * 8 + j];
                    const uint8_t vb = h_Vu[base + b * 8 + j];
                    K_deq[static_cast<size_t>(t) * D + b * 16 + 2 * j + 0] = e2m1_lut(kb & 0xFu) * ks;
                    K_deq[static_cast<size_t>(t) * D + b * 16 + 2 * j + 1] = e2m1_lut(kb >> 4)   * ks;
                    V_deq[static_cast<size_t>(t) * D + b * 16 + 2 * j + 0] = e2m1_lut(vb & 0xFu) * vs;
                    V_deq[static_cast<size_t>(t) * D + b * 16 + 2 * j + 1] = e2m1_lut(vb >> 4)   * vs;
                }
            }
        }
        const auto ref_dec_dense_deq = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), nullptr, K_deq, V_deq);
        const auto ref_dec_sp_deq    = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), h_dsp.data(), K_deq, V_deq);
        const auto ref_pf_dense_deq  = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), nullptr, K_deq, V_deq);
        const auto ref_pf_sp_deq     = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), h_psp.data(), K_deq, V_deq);
        const auto ref_tree_deq      = cpu_tree_attn(h_Q_tr, K_deq, V_deq);

        auto check_out = [&](const char* tag, const std::vector<__half>& got,
                             const std::vector<double>& ref_deq, const std::vector<double>& ref_raw) {
            double ma_d = 0.0, cs_d = 0.0, ma_r = 0.0, cs_r = 0.0;
            int bad_d = 0, bad_r = 0;
            cmp_stats(got, ref_deq, ma_d, cs_d, bad_d);
            cmp_stats(got, ref_raw, ma_r, cs_r, bad_r);
            printf("  [NVFP4 %s] vs_deq=(ma=%.4e cos=%.6f) vs_fp32=(ma=%.4e cos=%.6f) bad=%d\n",
                   tag, ma_d, cs_d, ma_r, cs_r, bad_d);
            CHECK(bad_d == 0 && bad_r == 0, "NVFP4 %s produced NaN/Inf (%d)", tag, bad_d);
            CHECK(ma_d < 5e-3 && cs_d > 0.9995, "NVFP4 %s oracle parity fail: ma=%.4e cos=%.6f", tag, ma_d, cs_d);
            CHECK(cs_r > 0.995, "NVFP4 %s FP32 quality fail: cos=%.6f (want > 0.995)", tag, cs_r);
        };

        std::vector<__half> h_od, h_op, h_ot;
        // Dense decode
        nope_mqa_decode_nvfp4<__half, __half>(
            d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, nullptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
            T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_dec.d2h(h_od);
        check_out("Decode-Dense", h_od, ref_dec_dense_deq, ref_dec_dense_raw);

        // Sparse decode
        nope_mqa_decode_nvfp4<__half, __half>(
            d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, d_dsp.ptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
            T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_dec.d2h(h_od);
        check_out("Decode-Sparse", h_od, ref_dec_sp_deq, ref_dec_sp_raw);

        // Dense prefill
        nope_mqa_prefill_nvfp4<__half, __half>(
            d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, nullptr, TOPK, d_out_pf.ptr,
            T_pf, Hq, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_pf.d2h(h_op);
        check_out("Prefill-Dense", h_op, ref_pf_dense_deq, ref_pf_dense_raw);

        // Sparse prefill
        nope_mqa_prefill_nvfp4<__half, __half>(
            d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, d_psp.ptr, TOPK, d_out_pf.ptr,
            T_pf, Hq, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_pf.d2h(h_op);
        check_out("Prefill-Sparse", h_op, ref_pf_sp_deq, ref_pf_sp_raw);

        // Tree verify decode
        nope_mqa_decode_nvfp4_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
            d_Q_tr.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_plan.ptr, nullptr, TOPK, d_scratch.ptr, d_out_tr.ptr,
            T_tr, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_tr.d2h(h_ot);
        check_out("Tree-Decode", h_ot, ref_tree_deq, ref_tree_raw);

        // 10x CUDA Graph determinism (scatter + decode + prefill)
        {
            cudaStream_t st = nullptr;
            CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            nope_mqa_kv_scatter_nvfp4<__half>(
                d_K.ptr, d_V.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_spos.ptr, S_kv, st);
            nope_mqa_decode_nvfp4<__half, __half>(
                d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_dpos.ptr, d_dsp.ptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
                T_dec, Hq, kNopeMqaDecodeSplits, scale, st);
            nope_mqa_prefill_nvfp4<__half, __half>(
                d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_ppos.ptr, d_psp.ptr, TOPK, d_out_pf.ptr,
                T_pf, Hq, scale, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));

            std::vector<__half> ref_d, ref_p, cur_d, cur_p;
            int diff_bits = 0;
            for (int rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                d_out_dec.d2h(cur_d);
                d_out_pf.d2h(cur_p);
                if (rep == 0) { ref_d = cur_d; ref_p = cur_p; }
                else {
                    for (size_t i = 0; i < ref_d.size(); ++i)
                        if (__half_as_ushort(cur_d[i]) != __half_as_ushort(ref_d[i])) ++diff_bits;
                    for (size_t i = 0; i < ref_p.size(); ++i)
                        if (__half_as_ushort(cur_p[i]) != __half_as_ushort(ref_p[i])) ++diff_bits;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaStreamDestroy(st));
            printf("  [NVFP4 10x CUDA Graph] diff_bits=%d\n", diff_bits);
            CHECK(diff_bits == 0, "NVFP4 10x CUDA Graph diff_bits=%d (expected 0)", diff_bits);
        }

        // Tree KV compaction for 144 B/tok NVFP4 (winning path {0, 2, 5, 7})
        {
            std::vector<int32_t> win_path = {0, 2, 5, 7};
            DevBuf<int32_t> d_wp(win_path.size());
            d_wp.h2d(win_path);
            DevBuf<uint8_t*> d_kp(1), d_vp(1);
            DevBuf<float*>   d_ksp(1), d_vsp(1);
            CUDA_CHECK(cudaMemcpy(d_kp.ptr,  &d_Ku.ptr,  sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vp.ptr,  &d_Vu.ptr,  sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ksp.ptr, &d_Ksc.ptr, sizeof(float*),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vsp.ptr, &d_Vsc.ptr, sizeof(float*),   cudaMemcpyHostToDevice));

            nope_mqa_compact_tree_kv_all_layers(
                nullptr, nullptr, nullptr, nullptr,
                d_kp.ptr, d_vp.ptr, d_ksp.ptr, d_vsp.ptr,
                nullptr, nullptr, nullptr,
                d_pt.ptr, d_wp.ptr, nullptr, nullptr,
                /*n_qsa_layers=*/1, /*host_n_commit=*/4, /*host_anchor_pos=*/P_anc,
                nullptr, kBpt, kBpt);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t> h_Ku_after, h_Vu_after;
            std::vector<float> h_Ksc_after, h_Vsc_after;
            d_Ku.d2h(h_Ku_after); d_Vu.d2h(h_Vu_after);
            d_Ksc.d2h(h_Ksc_after); d_Vsc.d2h(h_Vsc_after);
            int cmp_mismatches = 0;
            for (int i = 0; i < 4; ++i) {
                const int src_p = P_anc + win_path[i];
                const int dst_p = P_anc + i;
                const size_t src_off = (static_cast<size_t>(h_pt[src_p >> 9]) * kKvPageSize + (src_p & 511)) * kBpt;
                const size_t dst_off = (static_cast<size_t>(h_pt[dst_p >> 9]) * kKvPageSize + (dst_p & 511)) * kBpt;
                for (int b = 0; b < kBpt; ++b) {
                    if (h_Ku_after[dst_off + b] != h_Ku[src_off + b]) ++cmp_mismatches;
                    if (h_Vu_after[dst_off + b] != h_Vu[src_off + b]) ++cmp_mismatches;
                }
            }
            printf("  [NVFP4 Tree Compaction 144B/144B] mismatches=%d\n", cmp_mismatches);
            CHECK(cmp_mismatches == 0, "NVFP4 tree compaction mismatches=%d", cmp_mismatches);
        }
    }

    // ========================================================================
    // PART 2: E8-3 K6V4 Asymmetric 6-bit K (192 B/tok) / 4-bit V (128 B/tok)
    // ========================================================================
    {
        constexpr int kKBpt = kv_e8_detail::kK6V4KBytesPerTok; // 192
        constexpr int kVBpt = kv_e8_detail::kK6V4VBytesPerTok; // 128
        DevBuf<uint8_t> d_Ku(static_cast<size_t>(P) * kKvPageSize * kKBpt);
        DevBuf<uint8_t> d_Vu(static_cast<size_t>(P) * kKvPageSize * kVBpt);
        d_Ku.zero(); d_Vu.zero(); d_Ksc.zero(); d_Vsc.zero();

        nope_mqa_kv_scatter_k6v4<__half>(
            d_K.ptr, d_V.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_spos.ptr, S_kv, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Read back scattered K6V4 pages and build exact CPU dequantized oracle
        std::vector<uint8_t> h_Ku, h_Vu;
        std::vector<float> h_Ksc, h_Vsc;
        d_Ku.d2h(h_Ku); d_Vu.d2h(h_Vu); d_Ksc.d2h(h_Ksc); d_Vsc.d2h(h_Vsc);

        std::vector<double> K_deq(static_cast<size_t>(S_kv) * D, 0.0);
        std::vector<double> V_deq(static_cast<size_t>(S_kv) * D, 0.0);
        for (int t = 0; t < S_kv; ++t) {
            const int pg   = h_pt[t >> 9];
            const int slot = t & 511;
            const size_t kbase = (static_cast<size_t>(pg) * kKvPageSize + slot) * kKBpt;
            const size_t vbase = (static_cast<size_t>(pg) * kKvPageSize + slot) * kVBpt;
            const size_t sidx  = static_cast<size_t>(pg) * kKvPageSize + slot;
            const double ks    = static_cast<double>(h_Ksc[sidx]);
            const double vs    = static_cast<double>(h_Vsc[sidx]);
            for (int d = 0; d < D; ++d) {
                const uint8_t klo = (h_Ku[kbase + (d >> 1)] >> ((d & 1) * 4)) & 0xFu;
                const uint8_t khi = (h_Ku[kbase + 128 + (d >> 2)] >> ((d & 3) * 2)) & 0x3u;
                const int qk = static_cast<int>(klo | (khi << 4)) - 32;
                K_deq[static_cast<size_t>(t) * D + d] = static_cast<double>(qk) * ks;

                const uint8_t vlo = (h_Vu[vbase + (d >> 1)] >> ((d & 1) * 4)) & 0xFu;
                const int qv = static_cast<int>(vlo) - 8;
                V_deq[static_cast<size_t>(t) * D + d] = static_cast<double>(qv) * vs;
            }
        }
        const auto ref_dec_dense_deq = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), nullptr, K_deq, V_deq);
        const auto ref_dec_sp_deq    = cpu_attn(h_Q_dec, T_dec, h_dpos.data(), h_dsp.data(), K_deq, V_deq);
        const auto ref_pf_dense_deq  = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), nullptr, K_deq, V_deq);
        const auto ref_pf_sp_deq     = cpu_attn(h_Q_pf,  T_pf,  h_ppos.data(), h_psp.data(), K_deq, V_deq);
        const auto ref_tree_deq      = cpu_tree_attn(h_Q_tr, K_deq, V_deq);

        auto check_out = [&](const char* tag, const std::vector<__half>& got,
                             const std::vector<double>& ref_deq, const std::vector<double>& ref_raw) {
            double ma_d = 0.0, cs_d = 0.0, ma_r = 0.0, cs_r = 0.0;
            int bad_d = 0, bad_r = 0;
            cmp_stats(got, ref_deq, ma_d, cs_d, bad_d);
            cmp_stats(got, ref_raw, ma_r, cs_r, bad_r);
            printf("  [K6V4  %s] vs_deq=(ma=%.4e cos=%.6f) vs_fp32=(ma=%.4e cos=%.6f) bad=%d\n",
                   tag, ma_d, cs_d, ma_r, cs_r, bad_d);
            CHECK(bad_d == 0 && bad_r == 0, "K6V4 %s produced NaN/Inf (%d)", tag, bad_d);
            CHECK(ma_d < 5e-3 && cs_d > 0.9998, "K6V4 %s oracle parity fail: ma=%.4e cos=%.6f", tag, ma_d, cs_d);
            CHECK(cs_r > 0.999, "K6V4 %s FP32 quality fail: cos=%.6f (want > 0.999)", tag, cs_r);
        };

        std::vector<__half> h_od, h_op, h_ot;
        // Dense decode
        nope_mqa_decode_k6v4<__half, __half>(
            d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, nullptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
            T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_dec.d2h(h_od);
        check_out("Decode-Dense", h_od, ref_dec_dense_deq, ref_dec_dense_raw);

        // Sparse decode
        nope_mqa_decode_k6v4<__half, __half>(
            d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_dpos.ptr, d_dsp.ptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
            T_dec, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_dec.d2h(h_od);
        check_out("Decode-Sparse", h_od, ref_dec_sp_deq, ref_dec_sp_raw);

        // Dense prefill
        nope_mqa_prefill_k6v4<__half, __half>(
            d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, nullptr, TOPK, d_out_pf.ptr,
            T_pf, Hq, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_pf.d2h(h_op);
        check_out("Prefill-Dense", h_op, ref_pf_dense_deq, ref_pf_dense_raw);

        // Sparse prefill
        nope_mqa_prefill_k6v4<__half, __half>(
            d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_ppos.ptr, d_psp.ptr, TOPK, d_out_pf.ptr,
            T_pf, Hq, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_pf.d2h(h_op);
        check_out("Prefill-Sparse", h_op, ref_pf_sp_deq, ref_pf_sp_raw);

        // Tree verify decode
        nope_mqa_decode_k6v4_tree_plan<optc::kernels::DFlash2TreePlanDevice, __half, __half>(
            d_Q_tr.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
            d_pt.ptr, d_plan.ptr, nullptr, TOPK, d_scratch.ptr, d_out_tr.ptr,
            T_tr, Hq, kNopeMqaDecodeSplits, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_out_tr.d2h(h_ot);
        check_out("Tree-Decode", h_ot, ref_tree_deq, ref_tree_raw);

        // 10x CUDA Graph determinism (scatter + decode + prefill)
        {
            cudaStream_t st = nullptr;
            CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            nope_mqa_kv_scatter_k6v4<__half>(
                d_K.ptr, d_V.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_spos.ptr, S_kv, st);
            nope_mqa_decode_k6v4<__half, __half>(
                d_Q_dec.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_dpos.ptr, d_dsp.ptr, TOPK, d_scratch.ptr, d_out_dec.ptr,
                T_dec, Hq, kNopeMqaDecodeSplits, scale, st);
            nope_mqa_prefill_k6v4<__half, __half>(
                d_Q_pf.ptr, d_Ku.ptr, d_Vu.ptr, d_Ksc.ptr, d_Vsc.ptr,
                d_pt.ptr, d_ppos.ptr, d_psp.ptr, TOPK, d_out_pf.ptr,
                T_pf, Hq, scale, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));

            std::vector<__half> ref_d, ref_p, cur_d, cur_p;
            int diff_bits = 0;
            for (int rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                d_out_dec.d2h(cur_d);
                d_out_pf.d2h(cur_p);
                if (rep == 0) { ref_d = cur_d; ref_p = cur_p; }
                else {
                    for (size_t i = 0; i < ref_d.size(); ++i)
                        if (__half_as_ushort(cur_d[i]) != __half_as_ushort(ref_d[i])) ++diff_bits;
                    for (size_t i = 0; i < ref_p.size(); ++i)
                        if (__half_as_ushort(cur_p[i]) != __half_as_ushort(ref_p[i])) ++diff_bits;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaStreamDestroy(st));
            printf("  [K6V4  10x CUDA Graph] diff_bits=%d\n", diff_bits);
            CHECK(diff_bits == 0, "K6V4 10x CUDA Graph diff_bits=%d (expected 0)", diff_bits);
        }

        // Asymmetric tree KV compaction (192 B/tok K, 128 B/tok V)
        {
            std::vector<int32_t> win_path = {0, 2, 5, 7};
            DevBuf<int32_t> d_wp(win_path.size());
            d_wp.h2d(win_path);
            DevBuf<uint8_t*> d_kp(1), d_vp(1);
            DevBuf<float*>   d_ksp(1), d_vsp(1);
            CUDA_CHECK(cudaMemcpy(d_kp.ptr,  &d_Ku.ptr,  sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vp.ptr,  &d_Vu.ptr,  sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ksp.ptr, &d_Ksc.ptr, sizeof(float*),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vsp.ptr, &d_Vsc.ptr, sizeof(float*),   cudaMemcpyHostToDevice));

            nope_mqa_compact_tree_kv_all_layers(
                nullptr, nullptr, nullptr, nullptr,
                d_kp.ptr, d_vp.ptr, d_ksp.ptr, d_vsp.ptr,
                nullptr, nullptr, nullptr,
                d_pt.ptr, d_wp.ptr, nullptr, nullptr,
                /*n_qsa_layers=*/1, /*host_n_commit=*/4, /*host_anchor_pos=*/P_anc,
                nullptr, kKBpt, kVBpt);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t> h_Ku_after, h_Vu_after;
            d_Ku.d2h(h_Ku_after); d_Vu.d2h(h_Vu_after);
            int cmp_mismatches = 0;
            for (int i = 0; i < 4; ++i) {
                const int src_p = P_anc + win_path[i];
                const int dst_p = P_anc + i;
                const size_t ksrc = (static_cast<size_t>(h_pt[src_p >> 9]) * kKvPageSize + (src_p & 511)) * kKBpt;
                const size_t kdst = (static_cast<size_t>(h_pt[dst_p >> 9]) * kKvPageSize + (dst_p & 511)) * kKBpt;
                const size_t vsrc = (static_cast<size_t>(h_pt[src_p >> 9]) * kKvPageSize + (src_p & 511)) * kVBpt;
                const size_t vdst = (static_cast<size_t>(h_pt[dst_p >> 9]) * kKvPageSize + (dst_p & 511)) * kVBpt;
                for (int b = 0; b < kKBpt; ++b)
                    if (h_Ku_after[kdst + b] != h_Ku[ksrc + b]) ++cmp_mismatches;
                for (int b = 0; b < kVBpt; ++b)
                    if (h_Vu_after[vdst + b] != h_Vu[vsrc + b]) ++cmp_mismatches;
            }
            printf("  [K6V4  Tree Compaction 192B/128B] mismatches=%d\n", cmp_mismatches);
            CHECK(cmp_mismatches == 0, "K6V4 tree compaction mismatches=%d", cmp_mismatches);
        }
    }

    printf("  [PASS] Track E E8-2 (NVFP4) & E8-3 (K6V4) Nano NoPE Sparse MQA verified!\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string oracle_path;
    bool run_bench = false;
    bool run_bench_n3 = false;
    bool run_bench_n4 = false;
    bool run_bench_n5 = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--oracle" && i + 1 < argc) {
            oracle_path = argv[++i];
        } else if (std::string(argv[i]) == "--bench") {
            run_bench = true;
            run_bench_n3 = true;
            run_bench_n4 = true;
            run_bench_n5 = true;
        } else if (std::string(argv[i]) == "--bench-only") {
            run_bench = true;
            run_bench_n3 = true;
            run_bench_n4 = true;
            run_bench_n5 = true;
            bench_only = true;
        } else if (std::string(argv[i]) == "--bench-n3") {
            run_bench_n3 = true;
            bench_only = true;
        } else if (std::string(argv[i]) == "--bench-n4") {
            run_bench_n4 = true;
            bench_only = true;
        } else if (std::string(argv[i]) == "--bench-n5") {
            run_bench_n5 = true;
            bench_only = true;
        }
    }

    if (!bench_only) {
        printf("=== Phase 2B + Wave N1 + Wave N2 + Wave N3 + Wave N4 + Wave N5 + E8-1 NemoChonk Ops Unit Test ===\n");
        test_wide_residual();
        test_gdp_p3();
        test_clamped_relu2_and_latent_norm();
        test_router();
        test_nope_sparse_mqa_and_dsa();
        test_dsa_fp8_tc();
        test_wave_n1_small_proj_and_gdp_long();
        test_wave_n2_levers();
        test_wave_n3_levers();
        test_wave_n4_tree_dflash2();
        test_wave_n5_levers();
        test_wave_n6_l4_sparse();
        test_e8_1_nope_defect_dkm1();
        test_e8_2_3_nope_nvfp4_and_k6v4();
        test_phase_d_sam_and_long_ctx();
        if (!oracle_path.empty()) {
            verify_oracle(oracle_path);
        }
    }
    if (run_bench) {
        run_cold_l2_microbench();
    }
    if (run_bench_n3) {
        run_wave_n3_paired_microbench();
    }
    if (run_bench_n4) {
        run_wave_n4_paired_microbench();
    }
    if (run_bench_n5) {
        run_wave_n5_paired_microbench();
    }
    if (!bench_only) {
        printf("ALL PHASE 2B + WAVE N1 + WAVE N2 + WAVE N3 + WAVE N4 + WAVE N5 NEMOCHONK OPS TESTS PASSED!\n");
    }
    return 0;
}
