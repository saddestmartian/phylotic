// Nano Prefill & Steering L1 GPU Parity Test (`tests/test_n8_prefill_parity.cu`)
// Direct element-by-element A/B verification of Nano ops and inline steering kernels:
//   1. GDP WY prefill fast stage1 & stage2_dv4_cluster vs baseline (36 checks, exact 0.0 tol)
//   2. WideResidual write+read RMSNorm `HAS_ACTIVE_T` propagation (`d_active_T < T_cap`, exact 0.0 tol)
//   3. GDP fused tree decode (`TB_MAX=8`) vs baseline (`TB_MAX=4`, exact 0.0 tol)
//   4. 256T ldmatrix + FP32 P@V K8V8 Flash-MQA prefill vs baseline (VRAM dense/sparse, Hq<16, Cold-KV linear/mapped/sparse, exact 0.0 tol)
//   5. Inline FP16 Rank-1 steering kernel (scale=0 bit-exact no-op, per-row mixed scales, d_active_T, strided out_col_offset)
// Never exits early — runs all 5 suites and prints exact max_abs, rel_l2, and worst mismatch coordinates.

#include "nemochonk_ops.cuh"
#include "nemochonk_rank1_f16.cuh"

namespace optc::nemo_launch {
extern void launch_n8_nope_mqa_prefill_k8v8_parity_ab(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream);

extern void launch_n8_cold_kv_v2_prefill_k8v8_parity_ab(
    const __half* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids, const int32_t* sparse_idx,
    int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream);
} // namespace optc::nemo_launch

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace optc::kernels::nemochonk;

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_err)); \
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

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    size_t n_gt    = 0;
    size_t n_nan   = 0;
    size_t worst_idx = 0;
    double worst_fast = 0.0;
    double worst_ref  = 0.0;
};

template <typename T>
inline double elem_to_f64(T v) {
    if constexpr (std::is_same_v<T, __half>) {
        return static_cast<double>(__half2float(v));
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return static_cast<double>(__bfloat162float(v));
    } else {
        return static_cast<double>(v);
    }
}

template <typename T>
DiffStats compare_vec(const char* label, const std::vector<T>& fast, const std::vector<T>& ref,
                      double thresh, int dim1, int dim2, int max_print = 5) {
    DiffStats st{};
    double sum_sq_diff = 0.0;
    double sum_sq_ref  = 0.0;
    int printed = 0;
    for (size_t i = 0; i < fast.size(); ++i) {
        const double a = elem_to_f64(fast[i]);
        const double b = elem_to_f64(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.n_nan;
            if (printed < max_print) {
                const size_t stride12 = static_cast<size_t>(dim1) * dim2;
                const size_t i0 = (stride12 > 0) ? (i / stride12) : i;
                const size_t rem = (stride12 > 0) ? (i % stride12) : 0;
                const size_t i1 = (dim2 > 0) ? (rem / dim2) : rem;
                const size_t i2 = (dim2 > 0) ? (rem % dim2) : 0;
                printf("    [NON-FINITE %s] idx=%zu (%zu,%zu,%zu) fast=%g ref=%g\n",
                       label, i, i0, i1, i2, a, b);
                ++printed;
            }
            continue;
        }
        const double d = std::fabs(a - b);
        sum_sq_diff += d * d;
        sum_sq_ref  += b * b;
        if (d > st.max_abs) {
            st.max_abs    = d;
            st.worst_idx  = i;
            st.worst_fast = a;
            st.worst_ref  = b;
        }
        if (d > thresh) {
            ++st.n_gt;
            if (printed < max_print) {
                const size_t stride12 = static_cast<size_t>(dim1) * dim2;
                const size_t i0 = (stride12 > 0) ? (i / stride12) : i;
                const size_t rem = (stride12 > 0) ? (i % stride12) : 0;
                const size_t i1 = (dim2 > 0) ? (rem / dim2) : rem;
                const size_t i2 = (dim2 > 0) ? (rem % dim2) : 0;
                printf("    [DIFF %s] idx=%zu (%zu,%zu,%zu) fast=%.6f ref=%.6f diff=%.6g\n",
                       label, i, i0, i1, i2, a, b, d);
                ++printed;
            }
        }
    }
    st.rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_diff / sum_sq_ref) : std::sqrt(sum_sq_diff);
    const size_t stride12 = static_cast<size_t>(dim1) * dim2;
    const size_t w0 = (stride12 > 0) ? (st.worst_idx / stride12) : st.worst_idx;
    const size_t wrem = (stride12 > 0) ? (st.worst_idx % stride12) : 0;
    const size_t w1 = (dim2 > 0) ? (wrem / dim2) : wrem;
    const size_t w2 = (dim2 > 0) ? (wrem % dim2) : 0;
    const bool ok = (st.n_nan == 0 && st.max_abs <= thresh);
    printf("  [%s] %-38s max_abs=%.3e rel_l2=%.3e n_gt=%zu nan=%zu worst=(%zu,%zu,%zu: %.6f vs %.6f)\n",
           ok ? "PASS" : "FAIL", label, st.max_abs, st.rel_l2, st.n_gt, st.n_nan,
           w0, w1, w2, st.worst_fast, st.worst_ref);
    return st;
}

int test_n8_p4_gdp_wy_prefill() {
    printf("\n=== [1/3] N8-P4 gdp_prefill_wy_ct32_stage1_fast & stage2_dv4_cluster_fast ===\n");
    int fails = 0;
    constexpr int H = 24, DK = 128, DV = 64, P = 3, CT = 32, CL = 96;
    uint32_t rng = 0xDEADBEEFu;

    (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage1_kernel<float, __half>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage1_fast_kernel<float, __half>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

    for (int T : {36, 64, 512}) {
        printf("\n  --- GDP WY T=%d (H=%d, nc=%d) ---\n", T, H, (T + CT - 1) / CT);
        const int nc = (T + CT - 1) / CT;
        const size_t ws_bytes = gdp_prefill_workspace_bytes_ct32_f16(T, H, DK, DV, P);

        std::vector<float>  h_q(static_cast<size_t>(T) * H * DK);
        std::vector<float>  h_k(static_cast<size_t>(T) * H * P * DK);
        std::vector<float>  h_v(static_cast<size_t>(T) * H * P * DV);
        std::vector<__half> h_z(static_cast<size_t>(T) * H * DV);
        std::vector<__half> h_b(static_cast<size_t>(T) * H * P);
        std::vector<__half> h_a(static_cast<size_t>(T) * H);
        std::vector<float>  h_Alog(H), h_dt(H), h_ow(H * DV), h_Sin(H * DV * DK);
        for (auto& x : h_q)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_k)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_v)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_z)    x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_b)    x = __float2half_rn(rand_sym(rng, 1.0f));
        for (auto& x : h_a)    x = __float2half_rn(rand_sym(rng, 1.0f));
        for (auto& x : h_Alog) x = -1.5f + rand_sym(rng, 0.5f);
        for (auto& x : h_dt)   x = rand_sym(rng, 0.5f);
        for (auto& x : h_ow)   x = 1.0f + rand_sym(rng, 0.3f);
        for (auto& x : h_Sin)  x = rand_sym(rng, 0.5f);

        DevBuf<float>  d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
        DevBuf<__half> d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size());
        DevBuf<float>  d_Alog(H), d_dt(H), d_ow(H * DV), d_Sin(H * DV * DK);
        DevBuf<uint8_t> d_ws_ref(ws_bytes), d_ws_fast(ws_bytes), d_ws_e2c(ws_bytes);
        DevBuf<float>  d_Sout_ref(H * DV * DK), d_Sout_s2iso(H * DV * DK), d_Sout_e2e(H * DV * DK), d_Sout_e2c(H * DV * DK);
        DevBuf<__half> d_out_ref(static_cast<size_t>(T) * H * DV);
        DevBuf<__half> d_out_s2iso(static_cast<size_t>(T) * H * DV);
        DevBuf<__half> d_out_e2e(static_cast<size_t>(T) * H * DV);
        DevBuf<__half> d_out_e2c(static_cast<size_t>(T) * H * DV);

        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v);
        d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_Alog.h2d(h_Alog); d_dt.h2d(h_dt); d_ow.h2d(h_ow); d_Sin.h2d(h_Sin);
        d_ws_ref.zero(); d_ws_fast.zero(); d_ws_e2c.zero();

        const GdpPrefillWorkspaceF16 ws_r   = gdp_bind_prefill_workspace_ct32_f16(d_ws_ref.ptr, T, H, DK, DV, P);
        const GdpPrefillWorkspaceF16 ws_f   = gdp_bind_prefill_workspace_ct32_f16(d_ws_fast.ptr, T, H, DK, DV, P);
        const GdpPrefillWorkspaceF16 ws_e2c = gdp_bind_prefill_workspace_ct32_f16(d_ws_e2c.ptr, T, H, DK, DV, P);

        dim3 g1(nc, H);
        dim3 g2(4, H);
        gdp_prefill_wy_ct32_stage1_kernel<float, __half><<<g1, 256, 0, nullptr>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_a.ptr, d_Alog.ptr, d_dt.ptr,
            ws_r.UT, ws_r.W, ws_r.KsT, ws_r.Qs, ws_r.QK, ws_r.U_scale, ws_r.ks_sc, ws_r.G_last,
            T, H, true, -20.0f);
        gdp_prefill_wy_ct32_stage1_fast_kernel<float, __half><<<g1, 256, 0, nullptr>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_a.ptr, d_Alog.ptr, d_dt.ptr,
            ws_f.UT, ws_f.W, ws_f.KsT, ws_f.Qs, ws_f.QK, ws_f.U_scale, ws_f.ks_sc, ws_f.G_last,
            T, H, true, -20.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto cmp_dev_f32 = [&](const char* name, const float* pf, const float* pr, size_t n, int d1, int d2, double tol) {
            std::vector<float> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(float), cudaMemcpyDeviceToHost));
            const auto st = compare_vec(name, vf, vr, tol, d1, d2);
            if (st.n_nan > 0 || st.max_abs > tol) ++fails;
        };
        auto cmp_dev_f16 = [&](const char* name, const __half* pf, const __half* pr, size_t n, int d1, int d2, double tol) {
            std::vector<__half> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(__half), cudaMemcpyDeviceToHost));
            const auto st = compare_vec(name, vf, vr, tol, d1, d2);
            if (st.n_nan > 0 || st.max_abs > tol) ++fails;
        };
        auto cmp_dev_i16 = [&](const char* name, const int16_t* pf, const int16_t* pr, size_t n, int d1, int d2, double tol) {
            std::vector<int16_t> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(int16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(int16_t), cudaMemcpyDeviceToHost));
            const auto st = compare_vec(name, vf, vr, tol, d1, d2);
            if (st.n_nan > 0 || st.max_abs > tol) ++fails;
        };

        cmp_dev_f32("S1 ws_G_last",  ws_f.G_last,  ws_r.G_last,  static_cast<size_t>(nc) * H, 1, H, 0.0);
        cmp_dev_f32("S1 ws_ks_sc",   ws_f.ks_sc,   ws_r.ks_sc,   static_cast<size_t>(nc) * H * CL, H, CL, 0.0);
        cmp_dev_f32("S1 ws_Qs",      ws_f.Qs,      ws_r.Qs,      static_cast<size_t>(nc) * H * CT * DK, CT, DK, 0.0);
        cmp_dev_f32("S1 ws_QK",      ws_f.QK,      ws_r.QK,      static_cast<size_t>(nc) * H * CT * CL, CT, CL, 0.0);
        cmp_dev_f16("S1 ws_KsT",     ws_f.KsT,     ws_r.KsT,     static_cast<size_t>(nc) * H * DK * CL, DK, CL, 0.0);
        cmp_dev_f16("S1 ws_W",       ws_f.W,       ws_r.W,       static_cast<size_t>(nc) * H * CL * DK, CL, DK, 0.0);
        cmp_dev_f32("S1 ws_U_scale", ws_f.U_scale, ws_r.U_scale, static_cast<size_t>(nc) * H * DV, H, DV, 0.0);
        cmp_dev_i16("S1 ws_UT",      ws_f.UT,      ws_r.UT,      static_cast<size_t>(nc) * H * DV * CL, DV, CL, 0.0);

        gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, false><<<g2, 256, 0, nullptr>>>(
            ws_r.UT, ws_r.W, ws_r.KsT, ws_r.Qs, ws_r.QK, ws_r.U_scale, ws_r.ks_sc, ws_r.G_last,
            d_z.ptr, d_ow.ptr, d_Sin.ptr, d_Sout_ref.ptr, d_out_ref.ptr, T, H, nc, 1e-5f);
        gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false><<<g2, 256, 0, nullptr>>>(
            ws_r.UT, ws_r.W, ws_r.KsT, ws_r.Qs, ws_r.QK, ws_r.U_scale, ws_r.ks_sc, ws_r.G_last,
            d_z.ptr, d_ow.ptr, d_Sin.ptr, d_Sout_s2iso.ptr, d_out_s2iso.ptr, T, H, nc, 1e-5f);
        gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false><<<g2, 256, 0, nullptr>>>(
            ws_f.UT, ws_f.W, ws_f.KsT, ws_f.Qs, ws_f.QK, ws_f.U_scale, ws_f.ks_sc, ws_f.G_last,
            d_z.ptr, d_ow.ptr, d_Sin.ptr, d_Sout_e2e.ptr, d_out_e2e.ptr, T, H, nc, 1e-5f);
        // Wave E2c-N2 (`PRE_SPLIT_QSQK=true`): exact 0-ULP pre-split BF16-hi/lo ws_Qs/ws_QK + pipelined cp.async!
        (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage1_fast_kernel<float, __half, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        gdp_prefill_wy_ct32_stage1_fast_kernel<float, __half, true><<<g1, 256, 0, nullptr>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_a.ptr, d_Alog.ptr, d_dt.ptr,
            ws_e2c.UT, ws_e2c.W, ws_e2c.KsT, ws_e2c.Qs, ws_e2c.QK, ws_e2c.U_scale, ws_e2c.ks_sc, ws_e2c.G_last,
            T, H, true, -20.0f);
        gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false, true><<<g2, 256, 0, nullptr>>>(
            ws_e2c.UT, ws_e2c.W, ws_e2c.KsT, ws_e2c.Qs, ws_e2c.QK, ws_e2c.U_scale, ws_e2c.ks_sc, ws_e2c.G_last,
            d_z.ptr, d_ow.ptr, d_Sin.ptr, d_Sout_e2c.ptr, d_out_e2c.ptr, T, H, nc, 1e-5f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> or_v, os2_v, oe2e_v, oe2c_v;
        std::vector<float> sr_v, ss2_v, se2e_v, se2c_v;
        d_out_ref.d2h(or_v); d_out_s2iso.d2h(os2_v); d_out_e2e.d2h(oe2e_v); d_out_e2c.d2h(oe2c_v);
        d_Sout_ref.d2h(sr_v); d_Sout_s2iso.d2h(ss2_v); d_Sout_e2e.d2h(se2e_v); d_Sout_e2c.d2h(se2c_v);

        auto check_exact = [&](const char* lbl, const auto& fv, const auto& rv, int d1, int d2) {
            const auto st = compare_vec(lbl, fv, rv, 0.0, d1, d2);
            if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
        };
        check_exact("S2-iso out (ws_ref)",        os2_v,  or_v, H, DV);
        check_exact("S2-iso S_out(ws_ref)",       ss2_v,  sr_v, DV, DK);
        check_exact("S1+S2 E2E out",              oe2e_v, or_v, H, DV);
        check_exact("S1+S2 E2E S_out",            se2e_v, sr_v, DV, DK);
        check_exact("E2c PRE_SPLIT_QSQK out",     oe2c_v, or_v, H, DV);
        check_exact("E2c PRE_SPLIT_QSQK S_out",   se2c_v, sr_v, DV, DK);
    }
    return fails;
}

int test_n8_d1_active_t_propagation() {
    printf("\n=== [2/3] N8-D1 wide_residual_write_then_read_rmsnorm HAS_ACTIVE_T ===\n");
    int fails = 0;
    constexpr int T_cap = 16;
    constexpr int H = 3072;
    uint32_t rng = 0x11223344u;

    std::vector<float> h_streams(static_cast<size_t>(T_cap) * 3 * H);
    std::vector<__half> h_upd(static_cast<size_t>(T_cap) * H), h_add(static_cast<size_t>(T_cap) * H);
    std::vector<float> h_w(3), h_ret(3), h_ra(3), h_rb(3), h_rtap(3), h_wa(H), h_wb(H);
    for (auto& x : h_streams) x = rand_sym(rng, 2.0f);
    for (auto& x : h_upd) x = __float2half_rn(rand_sym(rng, 1.5f));
    for (auto& x : h_add) x = __float2half_rn(rand_sym(rng, 1.0f));
    for (int i = 0; i < 3; ++i) {
        h_w[i] = rand_sym(rng, 1.0f); h_ret[i] = rand_sym(rng, 1.0f);
        h_ra[i] = rand_sym(rng, 1.0f); h_rb[i] = rand_sym(rng, 1.0f);
        h_rtap[i] = rand_sym(rng, 1.0f);
    }
    for (int i = 0; i < H; ++i) {
        h_wa[i] = 1.0f + rand_sym(rng, 0.3f);
        h_wb[i] = 1.0f + rand_sym(rng, 0.3f);
    }

    DevBuf<float> d_sin(h_streams.size()), d_sout_ref(h_streams.size()), d_sout_act(h_streams.size());
    DevBuf<__half> d_upd(h_upd.size()), d_add(h_add.size());
    DevBuf<float> d_w(3), d_ret(3), d_ra(3), d_rb(3), d_rtap(3), d_wa(H), d_wb(H);
    DevBuf<__half> d_oa_ref(static_cast<size_t>(T_cap) * H), d_oa_act(static_cast<size_t>(T_cap) * H);
    DevBuf<__half> d_ob_ref(static_cast<size_t>(T_cap) * H), d_ob_act(static_cast<size_t>(T_cap) * H);
    DevBuf<__nv_bfloat16> d_tap_ref(static_cast<size_t>(T_cap) * 2 * H), d_tap_act(static_cast<size_t>(T_cap) * 2 * H);
    DevBuf<int32_t> d_act_T(1);

    d_sin.h2d(h_streams); d_upd.h2d(h_upd); d_add.h2d(h_add);
    d_w.h2d(h_w); d_ret.h2d(h_ret); d_ra.h2d(h_ra); d_rb.h2d(h_rb); d_rtap.h2d(h_rtap);
    d_wa.h2d(h_wa); d_wb.h2d(h_wb);

    for (int T_act : {3, 5, 8}) {
        std::vector<int32_t> h_t = {T_act};
        d_act_T.h2d(h_t);
        d_sout_ref.zero(); d_sout_act.zero();
        d_oa_ref.zero();   d_oa_act.zero();
        d_ob_ref.zero();   d_ob_act.zero();
        d_tap_ref.zero();  d_tap_act.zero();

        wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
            d_sin.ptr, d_sout_ref.ptr, d_upd.ptr, d_w.ptr, d_ret.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_ref.ptr, d_rb.ptr, d_wb.ptr, d_ob_ref.ptr,
            T_act, H, 0.1f, 1e-5f, d_add.ptr, nullptr, d_tap_ref.ptr, d_rtap.ptr, 1, 2, nullptr);
        wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
            d_sin.ptr, d_sout_act.ptr, d_upd.ptr, d_w.ptr, d_ret.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_act.ptr, d_rb.ptr, d_wb.ptr, d_ob_act.ptr,
            T_cap, H, 0.1f, 1e-5f, d_add.ptr, nullptr, d_tap_act.ptr, d_rtap.ptr, 1, 2, d_act_T.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> so_r, so_a;
        std::vector<__half> oa_r, oa_a, ob_r, ob_a;
        std::vector<__nv_bfloat16> tp_r, tp_a;
        d_sout_ref.d2h(so_r); d_sout_act.d2h(so_a);
        d_oa_ref.d2h(oa_r);   d_oa_act.d2h(oa_a);
        d_ob_ref.d2h(ob_r);   d_ob_act.d2h(ob_a);
        d_tap_ref.d2h(tp_r);  d_tap_act.d2h(tp_a);

        char tag[64];
        snprintf(tag, sizeof(tag), "D1 T_act=%d/16 streams_out", T_act);
        if (compare_vec(tag, so_a, so_r, 0.0, 3, H).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "D1 T_act=%d/16 out_a", T_act);
        if (compare_vec(tag, oa_a, oa_r, 0.0, 1, H).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "D1 T_act=%d/16 out_b", T_act);
        if (compare_vec(tag, ob_a, ob_r, 0.0, 1, H).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "D1 T_act=%d/16 tap_out", T_act);
        if (compare_vec(tag, tp_a, tp_r, 0.0, 2, H).max_abs > 0.0) ++fails;
    }
    return fails;
}

int test_n8_d3_gdp_decode_fast() {
    printf("\n=== [3/3] N8-D3 gdp_decode_fused_tree_dvsplit_nocluster_fused_fast_kernel ===\n");
    int fails = 0;
    constexpr int H = 24, DK = 128, DV = 64, P = 3;
    uint32_t rng = 0xCAFEBABEu;

    // Two branching tree plans matching DFlash-2 DEDC:
    //  Case 0: T_cap=8,  tree_size=6 (fits inside single TB_MAX=8 barrier!)
    //  Case 1: T_cap=16, tree_size=11 (spans 2 TB_MAX=8 batches vs 3 TB_MAX=4 batches!)
    struct TreeCase {
        int T_cap;
        int tree_size;
        std::vector<int32_t> dfs_order;
        std::vector<int8_t>  load_slot;
        std::vector<int8_t>  save_slot;
        const char* name;
    };
    std::vector<TreeCase> cases = {
        {8,  6,  {0, 1, 2, 3, 4, 5},              {-1, -1, -1, 0, -1, 1},                     {0, 1, -1, -1, -1, -1},                     "D3 tree T_cap=8 size=6"},
        {16, 11, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {-1, -1, -1, 0, -1, 1, -1, 0, -1, 2, -1}, {0, 1, -1, 2, -1, -1, -1, -1, -1, -1, -1}, "D3 tree T_cap=16 size=11"},
    };

    for (const auto& c : cases) {
        std::vector<float>  h_q(static_cast<size_t>(c.T_cap) * H * DK);
        std::vector<float>  h_k(static_cast<size_t>(c.T_cap) * H * P * DK);
        std::vector<float>  h_v(static_cast<size_t>(c.T_cap) * H * P * DV);
        std::vector<__half> h_z(static_cast<size_t>(c.T_cap) * H * DV);
        std::vector<__half> h_b(static_cast<size_t>(c.T_cap) * H * P);
        std::vector<__half> h_a(static_cast<size_t>(c.T_cap) * H);
        std::vector<float>  h_Alog(H), h_dt(H), h_ow(H * DV), h_Sin(H * DV * DK);
        for (auto& x : h_q)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_k)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_v)    x = rand_sym(rng, 1.5f);
        for (auto& x : h_z)    x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_b)    x = __float2half_rn(rand_sym(rng, 1.0f));
        for (auto& x : h_a)    x = __float2half_rn(rand_sym(rng, 1.0f));
        for (auto& x : h_Alog) x = -1.5f + rand_sym(rng, 0.5f);
        for (auto& x : h_dt)   x = rand_sym(rng, 0.5f);
        for (auto& x : h_ow)   x = 1.0f + rand_sym(rng, 0.3f);
        for (auto& x : h_Sin)  x = rand_sym(rng, 0.5f);

        DevBuf<float>  d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
        DevBuf<__half> d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size());
        DevBuf<float>  d_Alog(H), d_dt(H), d_ow(H * DV), d_Sin(H * DV * DK);
        DevBuf<float>  d_fork_r(static_cast<size_t>(4) * H * DV * DK);
        DevBuf<float>  d_fork_f(static_cast<size_t>(4) * H * DV * DK);
        DevBuf<float>  d_kn_r(static_cast<size_t>(c.T_cap) * H * P * DK);
        DevBuf<float>  d_kn_f(static_cast<size_t>(c.T_cap) * H * P * DK);
        DevBuf<float>  d_vt_r(static_cast<size_t>(c.T_cap) * H * P * DV);
        DevBuf<float>  d_vt_f(static_cast<size_t>(c.T_cap) * H * P * DV);
        DevBuf<float>  d_bd_r(static_cast<size_t>(c.T_cap) * H * 4);
        DevBuf<float>  d_bd_f(static_cast<size_t>(c.T_cap) * H * 4);
        DevBuf<__half> d_out_r(static_cast<size_t>(c.T_cap) * H * DV);
        DevBuf<__half> d_out_f(static_cast<size_t>(c.T_cap) * H * DV);
        DevBuf<int32_t> d_dfs(c.dfs_order.size()), d_tsize(1);
        DevBuf<int8_t>  d_load(c.load_slot.size()), d_save(c.save_slot.size());

        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v);
        d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_Alog.h2d(h_Alog); d_dt.h2d(h_dt); d_ow.h2d(h_ow); d_Sin.h2d(h_Sin);
        d_dfs.h2d(c.dfs_order); d_load.h2d(c.load_slot); d_save.h2d(c.save_slot);
        d_tsize.h2d(std::vector<int32_t>{c.tree_size});
        d_fork_r.zero(); d_fork_f.zero();
        d_kn_r.zero();   d_kn_f.zero();
        d_vt_r.zero();   d_vt_f.zero();
        d_bd_r.zero();   d_bd_f.zero();
        d_out_r.zero();  d_out_f.zero();

        dim3 grid(4, H);
        nemo_launch_pdl(grid, dim3(256), 0, nullptr,
            gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel<float, __half, __half, float, 4, 4, 128, 64, 3>,
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_Alog.ptr, d_dt.ptr, d_ow.ptr, d_Sin.ptr, d_fork_r.ptr,
            d_kn_r.ptr, d_vt_r.ptr, d_bd_r.ptr,
            d_dfs.ptr, d_load.ptr, d_save.ptr, d_tsize.ptr,
            d_out_r.ptr, c.T_cap, H, 1e-5f, true, -20.0f);
        nemo_launch_pdl(grid, dim3(256), 0, nullptr,
            gdp_decode_fused_tree_dvsplit_nocluster_fused_fast_kernel<float, __half, __half, float, 8, 128, 64, 3>,
            d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_Alog.ptr, d_dt.ptr, d_ow.ptr, d_Sin.ptr, d_fork_f.ptr,
            d_kn_f.ptr, d_vt_f.ptr, d_bd_f.ptr,
            d_dfs.ptr, d_load.ptr, d_save.ptr, d_tsize.ptr,
            d_out_f.ptr, c.T_cap, H, 1e-5f, true, -20.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> or_v, of_v;
        std::vector<float> knr, knf, vtr, vtf, bdr, bdf;
        d_out_r.d2h(or_v); d_out_f.d2h(of_v);
        d_kn_r.d2h(knr);   d_kn_f.d2h(knf);
        d_vt_r.d2h(vtr);   d_vt_f.d2h(vtf);
        d_bd_r.d2h(bdr);   d_bd_f.d2h(bdf);

        char tag[64];
        snprintf(tag, sizeof(tag), "%s out", c.name);
        if (compare_vec(tag, of_v, or_v, 0.0, H, DV).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "%s k_norm", c.name);
        if (compare_vec(tag, knf, knr, 0.0, P, DK).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "%s v_tilde", c.name);
        if (compare_vec(tag, vtf, vtr, 0.0, P, DV).max_abs > 0.0) ++fails;
        snprintf(tag, sizeof(tag), "%s beta_decay", c.name);
        if (compare_vec(tag, bdf, bdr, 0.0, H, 4).max_abs > 0.0) ++fails;
    }
    return fails;
}

int test_nope_mqa_prefill_k8v8_fast() {
    printf("\n=== [4/5] 256T ldmatrix + FP32 P@V K8V8 Flash-MQA prefill vs 128T baseline ===\n");
    int fails = 0;
    constexpr int D  = 256;
    constexpr float scale = 1.0f / 16.0f;
    uint32_t rng = 0x99AABBCCu;

    // (A) VRAM paged K8V8: dense T=16, 36, 64, 512, partial Hq=8, AND sparse kv_len=2560, topk=2048 (exact 0.0 tol!)
    struct Case { int T; int Hq; int base_pos; int kv_len; int topk; bool sparse; const char* name; };
    std::vector<Case> cases = {
        {16,  16, 0,    16,   2048, false, "VRAM dense T=16 Hq=16"},
        {36,  16, 0,    36,   2048, false, "VRAM dense T=36 Hq=16"},
        {36,   8, 0,    36,   2048, false, "VRAM dense T=36 Hq=8 (Hq<16)"},
        {64,  16, 100,  164,  2048, false, "VRAM dense T=64 pos+100"},
        {512, 16, 0,    512,  2048, false, "VRAM dense T=512"},
        {64,  16, 2496, 2560, 2048, true,  "VRAM sparse T=64 kv=2560 topk=2048"},
    };
    for (const auto& c : cases) {
        const int num_pages = (c.kv_len + 511) / 512;
        std::vector<__half> h_Q(static_cast<size_t>(c.T) * c.Hq * D);
        std::vector<int8_t> h_K(static_cast<size_t>(num_pages) * 512 * D);
        std::vector<int8_t> h_V(static_cast<size_t>(num_pages) * 512 * D);
        std::vector<float>  h_Ks(static_cast<size_t>(num_pages) * 512);
        std::vector<float>  h_Vs(static_cast<size_t>(num_pages) * 512);
        std::vector<int32_t> h_pt(num_pages);
        std::vector<int32_t> h_pos(c.T);
        for (auto& x : h_Q)  x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_K)  x = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 256u) - 128);
        for (auto& x : h_V)  x = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 256u) - 128);
        for (auto& x : h_Ks) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (auto& x : h_Vs) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (int p = 0; p < num_pages; ++p) h_pt[p] = (num_pages - 1 - p);
        for (int t = 0; t < c.T; ++t) h_pos[t] = c.base_pos + t;

        std::vector<int32_t> h_sp;
        if (c.sparse) {
            h_sp.resize(static_cast<size_t>(c.T) * c.topk);
            for (int t = 0; t < c.T; ++t) {
                const int clen = h_pos[t] + 1;
                for (int k = 0; k < c.topk; ++k) {
                    h_sp[static_cast<size_t>(t) * c.topk + k] = (k * 37 + t * 13) % clen;
                }
            }
        }

        DevBuf<__half> d_Q(h_Q.size()), d_out_r(h_Q.size()), d_out_f(h_Q.size());
        DevBuf<int8_t> d_K(h_K.size()), d_V(h_V.size());
        DevBuf<float>  d_Ks(h_Ks.size()), d_Vs(h_Vs.size());
        DevBuf<int32_t> d_pt(h_pt.size()), d_pos(h_pos.size()), d_sp(h_sp.size());
        d_Q.h2d(h_Q); d_K.h2d(h_K); d_V.h2d(h_V); d_Ks.h2d(h_Ks); d_Vs.h2d(h_Vs);
        d_pt.h2d(h_pt); d_pos.h2d(h_pos);
        if (c.sparse) d_sp.h2d(h_sp);
        d_out_r.zero(); d_out_f.zero();

        optc::nemo_launch::launch_n8_nope_mqa_prefill_k8v8_parity_ab(
            d_Q.ptr, d_K.ptr, d_V.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos.ptr,
            c.sparse ? d_sp.ptr : nullptr, c.topk, d_out_r.ptr, c.T, c.Hq, scale, false, nullptr);
        optc::nemo_launch::launch_n8_nope_mqa_prefill_k8v8_parity_ab(
            d_Q.ptr, d_K.ptr, d_V.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos.ptr,
            c.sparse ? d_sp.ptr : nullptr, c.topk, d_out_f.ptr, c.T, c.Hq, scale, true, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> out_r, out_f;
        d_out_r.d2h(out_r); d_out_f.d2h(out_f);
        auto st = compare_vec(c.name, out_f, out_r, 0.0, c.Hq, D);
        if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
    }

    // (B) Cold-KV 8-tok micro-page linear, mapped dense, AND mapped sparse (exact 0.0 tol!)
    struct ColdCase { int T; int base_pos; int kv_len; int topk; bool mapped; bool sparse; const char* name; };
    std::vector<ColdCase> cold_cases = {
        {64,  0,    64,   2048, false, false, "Cold-KV linear T=64"},
        {512, 0,    512,  2048, true,  false, "Cold-KV mapped T=512"},
        {64,  2496, 2560, 2048, true,  true,  "Cold-KV mapped sparse T=64 kv=2560"},
    };
    constexpr int Hq_cold = 16;
    for (const auto& c : cold_cases) {
        const int max_blks = (c.kv_len + 7) / 8;
        std::vector<__half>  h_Q(static_cast<size_t>(c.T) * Hq_cold * D);
        std::vector<uint8_t> h_kv(static_cast<size_t>(max_blks) * 4096);
        std::vector<float>   h_sc(static_cast<size_t>(max_blks) * 16);
        std::vector<int32_t> h_b2s(max_blks), h_pos(c.T);
        for (auto& x : h_Q)  x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_kv) x = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        for (auto& x : h_sc) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (int b = 0; b < max_blks; ++b) h_b2s[b] = (max_blks - 1 - b);
        for (int t = 0; t < c.T; ++t) h_pos[t] = c.base_pos + t;

        std::vector<int32_t> h_sp;
        if (c.sparse) {
            h_sp.resize(static_cast<size_t>(c.T) * c.topk);
            for (int t = 0; t < c.T; ++t) {
                const int clen = h_pos[t] + 1;
                for (int k = 0; k < c.topk; ++k) {
                    h_sp[static_cast<size_t>(t) * c.topk + k] = (k * 41 + t * 17) % clen;
                }
            }
        }

        DevBuf<__half>  d_Q(h_Q.size()), d_out_r(h_Q.size()), d_out_f(h_Q.size());
        DevBuf<uint8_t> d_kv(h_kv.size());
        DevBuf<float>   d_sc(h_sc.size());
        DevBuf<int32_t> d_b2s(h_b2s.size()), d_pos(h_pos.size()), d_sp(h_sp.size());
        d_Q.h2d(h_Q); d_kv.h2d(h_kv); d_sc.h2d(h_sc); d_b2s.h2d(h_b2s); d_pos.h2d(h_pos);
        if (c.sparse) d_sp.h2d(h_sp);
        d_out_r.zero(); d_out_f.zero();

        const int32_t* b2s_ptr = c.mapped ? d_b2s.ptr : nullptr;
        const int32_t* sp_ptr  = c.sparse ? d_sp.ptr  : nullptr;
        optc::nemo_launch::launch_n8_cold_kv_v2_prefill_k8v8_parity_ab(
            d_Q.ptr, d_kv.ptr, d_sc.ptr, b2s_ptr, max_blks, d_pos.ptr,
            sp_ptr, c.topk, d_out_r.ptr, c.T, Hq_cold, scale, false, nullptr);
        optc::nemo_launch::launch_n8_cold_kv_v2_prefill_k8v8_parity_ab(
            d_Q.ptr, d_kv.ptr, d_sc.ptr, b2s_ptr, max_blks, d_pos.ptr,
            sp_ptr, c.topk, d_out_f.ptr, c.T, Hq_cold, scale, true, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> out_r, out_f;
        d_out_r.d2h(out_r); d_out_f.d2h(out_f);
        auto st = compare_vec(c.name, out_f, out_r, 0.0, Hq_cold, D);
        if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
    }
    return fails;
}

int test_nano_rank1_f16_steering() {
    printf("\n=== [5/5] Inline FP16 Rank-1 steering kernel (scale=0 bit-exact + CPU oracle + d_active_T + strided) ===\n");
    int fails = 0;
    constexpr int T = 8, K = 1536, N = 3072;
    uint32_t rng = 0x51525354u;

    std::vector<__half> h_x(static_cast<size_t>(T) * K);
    std::vector<__half> h_o_init(static_cast<size_t>(T) * N);
    std::vector<float>  h_a(K), h_b(N);
    for (auto& x : h_x)      x = __float2half_rn(rand_sym(rng, 1.5f));
    for (auto& x : h_o_init) x = __float2half_rn(rand_sym(rng, 2.0f));
    for (auto& x : h_a)      x = rand_sym(rng, 0.05f);
    for (auto& x : h_b)      x = rand_sym(rng, 0.5f);

    DevBuf<__half> d_x(h_x.size()), d_o(h_o_init.size());
    DevBuf<float>  d_a(h_a.size()), d_b(h_b.size()), d_sscale(1), d_rscales(T);
    d_x.h2d(h_x); d_a.h2d(h_a); d_b.h2d(h_b);

    // (A) scale == 0.0f via device scalar -> 100% bit-exact no-op
    d_o.h2d(h_o_init);
    d_sscale.h2d(std::vector<float>{0.0f});
    launch_nemo_rank1_add_f16_inplace_inline(
        d_x.ptr, d_o.ptr, d_a.ptr, d_b.ptr, nullptr, d_sscale.ptr, 0.0f,
        T, K, N, K, N, 0, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> h_o_zero;
    d_o.d2h(h_o_zero);
    {
        auto st = compare_vec("Rank1-f16 scale=0 bit-exact", h_o_zero, h_o_init, 0.0, 1, N);
        if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
    }

    // (B) Per-row mixed scales [0, 1.0, -0.5, 0, 0.75, 0, 1.25, -1.0] vs FP32 CPU oracle,
    //     with strict 0.0 bit-exact assertion on zero-scale rows {0, 3, 5}!
    std::vector<float> h_rs = {0.0f, 1.0f, -0.5f, 0.0f, 0.75f, 0.0f, 1.25f, -1.0f};
    d_o.h2d(h_o_init);
    d_rscales.h2d(h_rs);
    launch_nemo_rank1_add_f16_inplace_inline(
        d_x.ptr, d_o.ptr, d_a.ptr, d_b.ptr, d_rscales.ptr, nullptr, 0.0f,
        T, K, N, K, N, 0, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> h_o_gpu, h_o_ref(h_o_init);
    d_o.d2h(h_o_gpu);
    for (int r = 0; r < T; ++r) {
        if (h_rs[static_cast<size_t>(r)] == 0.0f) continue;
        double dot = 0.0;
        for (int c = 0; c < K; ++c) {
            dot += static_cast<double>(__half2float(h_x[static_cast<size_t>(r) * K + c])) * static_cast<double>(h_a[c]);
        }
        const float coeff = static_cast<float>(dot) * h_rs[static_cast<size_t>(r)];
        for (int c = 0; c < N; ++c) {
            const float v = __half2float(h_o_init[static_cast<size_t>(r) * N + c]) + coeff * h_b[c];
            h_o_ref[static_cast<size_t>(r) * N + c] = __float2half_rn(v);
        }
    }
    std::vector<__half> zero_rows_gpu, zero_rows_init;
    for (int r : {0, 3, 5}) {
        zero_rows_gpu.insert(zero_rows_gpu.end(), h_o_gpu.begin() + r * N, h_o_gpu.begin() + (r + 1) * N);
        zero_rows_init.insert(zero_rows_init.end(), h_o_init.begin() + r * N, h_o_init.begin() + (r + 1) * N);
    }
    {
        auto st = compare_vec("Rank1-f16 zero-scale rows bit-exact", zero_rows_gpu, zero_rows_init, 0.0, 1, N);
        if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
    }
    {
        auto st = compare_vec("Rank1-f16 per-row mixed scales", h_o_gpu, h_o_ref, 2e-3, 1, N);
        if (st.n_nan > 0 || st.max_abs > 2e-3) ++fails;
    }

    // (C) Dynamic `d_active_T = 3 < T = 8` + non-zero strided `out_col_offset = 1024`, `N_slice = 1536`
    constexpr int N_slice = 1536, col_off = 1024, active_t = 3;
    DevBuf<int32_t> d_act_t(1);
    d_act_t.h2d(std::vector<int32_t>{active_t});
    d_sscale.h2d(std::vector<float>{0.75f});
    d_o.h2d(h_o_init);
    launch_nemo_rank1_add_f16_inplace_inline(
        d_x.ptr, d_o.ptr, d_a.ptr, d_b.ptr, nullptr, d_sscale.ptr, 0.0f,
        T, K, N_slice, K, N, col_off, nullptr, d_act_t.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> h_o_act, h_o_act_ref(h_o_init);
    d_o.d2h(h_o_act);
    for (int r = 0; r < active_t; ++r) {
        double dot = 0.0;
        for (int c = 0; c < K; ++c) {
            dot += static_cast<double>(__half2float(h_x[static_cast<size_t>(r) * K + c])) * static_cast<double>(h_a[c]);
        }
        const float coeff = static_cast<float>(dot) * 0.75f;
        for (int c = 0; c < N_slice; ++c) {
            const size_t idx = static_cast<size_t>(r) * N + col_off + c;
            h_o_act_ref[idx] = __float2half_rn(__half2float(h_o_init[idx]) + coeff * h_b[c]);
        }
    }
    // Untouched prefix/suffix columns on active rows and all rows >= active_t MUST be 0.0 bit-exact!
    std::vector<__half> untouched_gpu, untouched_init;
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < N; ++c) {
            const bool inside = (r < active_t) && (c >= col_off) && (c < col_off + N_slice);
            if (!inside) {
                untouched_gpu.push_back(h_o_act[static_cast<size_t>(r) * N + c]);
                untouched_init.push_back(h_o_init[static_cast<size_t>(r) * N + c]);
            }
        }
    }
    {
        auto st = compare_vec("Rank1-f16 active_T+stride untouched", untouched_gpu, untouched_init, 0.0, 1, 1);
        if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
    }
    {
        auto st = compare_vec("Rank1-f16 active_T+stride active", h_o_act, h_o_act_ref, 2e-3, 1, N);
        if (st.n_nan > 0 || st.max_abs > 2e-3) ++fails;
    }
    return fails;
}

} // anonymous namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int fails = 0;
    fails += test_n8_p4_gdp_wy_prefill();
    fails += test_n8_d1_active_t_propagation();
    fails += test_n8_d3_gdp_decode_fast();
    fails += test_nope_mqa_prefill_k8v8_fast();
    fails += test_nano_rank1_f16_steering();
    printf("\n=== SUMMARY: total_failed_checks = %d ===\n", fails);
    return (fails == 0) ? 0 : 1;
}
