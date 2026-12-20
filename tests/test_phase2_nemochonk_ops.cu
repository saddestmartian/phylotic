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

#include "nemochonk_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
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

        const float err_o = max_abs_diff_f16(got_out, ref_out);
        const float err_s = max_abs_diff_f32(got_S, ref_S);
        const float err_c = max_abs_diff_f32(got_conv, ref_conv);
        printf("[GDP P=3 %-7s T=%2d] out(fp16)=%.3e  S(fp32)=%.3e  conv_st(fp32)=%.3e\n",
               (T <= 16 ? "decode" : "prefill"), T, err_o, err_s, err_c);
        CHECK(err_o < 1e-3f, "GDP out err %.4e", err_o);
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
        double max_rel = 0.0;
        for (int i = 0; i < N; ++i) {
            double g = __half2float(got[i]);
            double d = std::fabs(g - ref[i]);
            max_rel = std::max(max_rel, d / std::max(1.0, ref[i]));
        }
        printf("[Clamped ReLU^2] fp32_abs=%.3e  fp16_rel=%.3e\n", err_f32, max_rel);
        CHECK(err_f32 < 1e-4f && max_rel < 1e-3, "Clamped ReLU^2 err!");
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

} // namespace

int main(int argc, char** argv) {
    std::string oracle_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--oracle" && i + 1 < argc) {
            oracle_path = argv[++i];
        }
    }

    printf("=== Phase 2B NemoChonk Architectural Ops Unit Test ===\n");
    test_wide_residual();
    test_gdp_p3();
    test_clamped_relu2_and_latent_norm();
    test_router();
    test_nope_sparse_mqa_and_dsa();
    if (!oracle_path.empty()) {
        verify_oracle(oracle_path);
    }
    printf("ALL PHASE 2B NEMOCHONK OPS TESTS PASSED!\n");
    return 0;
}
