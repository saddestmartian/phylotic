// Wave N8 L1 GPU Parity Test (`tests/test_n8_prefill_parity.cu`)
// Direct element-by-element A/B verification of the shipped Wave N8 ops kernels (`kernels/nemochonk_ops.cuh`):
//   1. `N8-P4` `gdp_prefill_wy_ct32_stage1_fast_kernel` & `stage2_dv4_cluster_fast_kernel` vs legacy (36 checks, exact `0.0` tol!)
//   2. `N8-D1` `wide_residual_write_then_read_rmsnorm` `HAS_ACTIVE_T` propagation (`d_active_T < T_cap`, exact `0.0` tol!)
//   3. `N8-D3` `gdp_decode_fused_tree_dvsplit_nocluster_fused_fast_kernel` (`TB_MAX=8`) vs legacy (`TB_MAX=4`, exact `0.0` tol!)
// Never exits early — runs all 3 suites and prints exact max_abs, rel_l2, and worst mismatch coordinates.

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
        DevBuf<uint8_t> d_ws_ref(ws_bytes), d_ws_fast(ws_bytes);
        DevBuf<float>  d_Sout_ref(H * DV * DK), d_Sout_s2iso(H * DV * DK), d_Sout_e2e(H * DV * DK);
        DevBuf<__half> d_out_ref(static_cast<size_t>(T) * H * DV);
        DevBuf<__half> d_out_s2iso(static_cast<size_t>(T) * H * DV);
        DevBuf<__half> d_out_e2e(static_cast<size_t>(T) * H * DV);

        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v);
        d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_Alog.h2d(h_Alog); d_dt.h2d(h_dt); d_ow.h2d(h_ow); d_Sin.h2d(h_Sin);
        d_ws_ref.zero(); d_ws_fast.zero();

        const GdpPrefillWorkspaceF16 ws_r = gdp_bind_prefill_workspace_ct32_f16(d_ws_ref.ptr, T, H, DK, DV, P);
        const GdpPrefillWorkspaceF16 ws_f = gdp_bind_prefill_workspace_ct32_f16(d_ws_fast.ptr, T, H, DK, DV, P);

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
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> or_v, os2_v, oe2e_v;
        std::vector<float> sr_v, ss2_v, se2e_v;
        d_out_ref.d2h(or_v); d_out_s2iso.d2h(os2_v); d_out_e2e.d2h(oe2e_v);
        d_Sout_ref.d2h(sr_v); d_Sout_s2iso.d2h(ss2_v); d_Sout_e2e.d2h(se2e_v);

        auto check_exact = [&](const char* lbl, const auto& fv, const auto& rv, int d1, int d2) {
            const auto st = compare_vec(lbl, fv, rv, 0.0, d1, d2);
            if (st.n_nan > 0 || st.max_abs > 0.0) ++fails;
        };
        check_exact("S2-iso out (ws_ref)",  os2_v,  or_v, H, DV);
        check_exact("S2-iso S_out(ws_ref)", ss2_v,  sr_v, DV, DK);
        check_exact("S1+S2 E2E out",        oe2e_v, or_v, H, DV);
        check_exact("S1+S2 E2E S_out",      se2e_v, sr_v, DV, DK);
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

} // anonymous namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int fails = 0;
    fails += test_n8_p4_gdp_wy_prefill();
    fails += test_n8_d1_active_t_propagation();
    fails += test_n8_d3_gdp_decode_fast();
    printf("\n=== SUMMARY: total_failed_checks = %d ===\n", fails);
    return (fails == 0) ? 0 : 1;
}
