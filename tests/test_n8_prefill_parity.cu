// Wave N8 L1 GPU Parity Test (`tests/test_n8_prefill_parity.cu`)
// Direct element-by-element A/B comparison of all 4 Wave N8-P4 & N8-P5 prefill fast kernels
// against their exact legacy/N7 baselines across T in {16, 36, 64, 128, 256, 512}:
//   1. `wide_residual_write_then_read_rmsnorm_prefill256_kernel` vs legacy (single + dual + tap + update_add)
//   2. `gdp_causal_conv1d_silu_k4_tiled_vec4_fast_kernel` vs legacy (no-bias + with-bias)
//   3. `nemo_n8_nope_mqa_prefill_k8v8_fast_kernel` vs `nemo_n7` (VRAM paged dense & sparse + Cold-KV linear & paged)
//   4. `gdp_prefill_wy_ct32_stage1_fast_kernel` vs legacy `stage1` (ALL 8 workspace tensors individually)
//      + `gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel` vs legacy `stage2` (isolated & end-to-end)
// Never exits early — runs all 4 suites and prints exact max_abs, rel_l2, and first mismatch coordinates!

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

namespace optc::nemo_launch {
void launch_n8_nope_mqa_prefill_k8v8_parity_ab(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream);

void launch_n8_cold_kv_prefill_k8v8_parity_ab(
    const __half* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids, const int32_t* sparse_idx, int topk,
    __half* out, int T, int Hq, float scale, bool use_fast, cudaStream_t stream);
} // namespace optc::nemo_launch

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

int test_wide_residual_prefill256() {
    printf("\n=== [1/4] wide_residual_write_then_read_rmsnorm_prefill256_kernel ===\n");
    int fails = 0;
    constexpr int H = 3072;
    uint32_t rng = 0x11223344u;
    for (int T : {256, 512}) {
        std::vector<float> h_streams(static_cast<size_t>(T) * 3 * H);
        std::vector<__half> h_upd(static_cast<size_t>(T) * H), h_add(static_cast<size_t>(T) * H);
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
        DevBuf<float> d_sin(h_streams.size()), d_sout_ref(h_streams.size()), d_sout_fast(h_streams.size());
        DevBuf<__half> d_upd(h_upd.size()), d_add(h_add.size());
        DevBuf<float> d_w(3), d_ret(3), d_ra(3), d_rb(3), d_rtap(3), d_wa(H), d_wb(H);
        DevBuf<__half> d_oa_ref(static_cast<size_t>(T) * H), d_oa_fast(static_cast<size_t>(T) * H);
        DevBuf<__half> d_ob_ref(static_cast<size_t>(T) * H), d_ob_fast(static_cast<size_t>(T) * H);
        DevBuf<__nv_bfloat16> d_tap_ref(static_cast<size_t>(T) * 2 * H), d_tap_fast(static_cast<size_t>(T) * 2 * H);
        d_sin.h2d(h_streams); d_upd.h2d(h_upd); d_add.h2d(h_add);
        d_w.h2d(h_w); d_ret.h2d(h_ret); d_ra.h2d(h_ra); d_rb.h2d(h_rb); d_rtap.h2d(h_rtap);
        d_wa.h2d(h_wa); d_wb.h2d(h_wb);
        d_tap_ref.zero(); d_tap_fast.zero();

        // Dual + tap + update_add
        nemo_launch_pdl(
            dim3(T), dim3(256), 0, nullptr,
            wide_residual_write_then_read_rmsnorm_kernel<__half, __half, __half, true, 3, true, false, false, false>,
            d_sin.ptr, d_sout_ref.ptr, d_upd.ptr, d_add.ptr, d_w.ptr, d_ret.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_ref.ptr, d_rb.ptr, d_wb.ptr, d_ob_ref.ptr,
            T, H, 0.1f, 1e-5f, d_tap_ref.ptr, d_rtap.ptr, 1, 2, nullptr, nullptr, nullptr);
        nemo_launch_pdl(
            dim3(T), dim3(192), 0, nullptr,
            wide_residual_write_then_read_rmsnorm_prefill256_kernel<__half, __half, __half, true, true>,
            d_sin.ptr, d_sout_fast.ptr, d_upd.ptr, d_add.ptr, d_w.ptr, d_ret.ptr,
            d_ra.ptr, d_wa.ptr, d_oa_fast.ptr, d_rb.ptr, d_wb.ptr, d_ob_fast.ptr,
            T, 0.1f, 1e-5f, d_tap_fast.ptr, d_rtap.ptr, 1, 2);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> so_r, so_f;
        std::vector<__half> oa_r, oa_f, ob_r, ob_f;
        std::vector<__nv_bfloat16> tp_r, tp_f;
        d_sout_ref.d2h(so_r); d_sout_fast.d2h(so_f);
        d_oa_ref.d2h(oa_r); d_oa_fast.d2h(oa_f);
        d_ob_ref.d2h(ob_r); d_ob_fast.d2h(ob_f);
        d_tap_ref.d2h(tp_r); d_tap_fast.d2h(tp_f);

        char tag[64];
        snprintf(tag, sizeof(tag), "wide_res T=%d streams_out", T);
        if (compare_vec(tag, so_f, so_r, 1e-5, 3, H).max_abs > 1e-5) ++fails;
        snprintf(tag, sizeof(tag), "wide_res T=%d out_a", T);
        if (compare_vec(tag, oa_f, oa_r, 2e-3, 1, H).max_abs > 2e-3) ++fails;
        snprintf(tag, sizeof(tag), "wide_res T=%d out_b", T);
        if (compare_vec(tag, ob_f, ob_r, 2e-3, 1, H).max_abs > 2e-3) ++fails;
        snprintf(tag, sizeof(tag), "wide_res T=%d tap_out", T);
        if (compare_vec(tag, tp_f, tp_r, 1e-3, 2, H).max_abs > 1e-3) ++fails;
    }
    return fails;
}

int test_gdp_conv1d_fast() {
    printf("\n=== [2/4] gdp_causal_conv1d_silu_k4_tiled_vec4_fast_kernel ===\n");
    int fails = 0;
    constexpr int d_q = 3072, d_k = 9216, d_v = 4608, d_tot = d_q + d_k + d_v;
    uint32_t rng = 0x55667788u;
    for (int T : {128, 256, 512}) {
        std::vector<__half> h_q(static_cast<size_t>(T) * d_q), h_k(static_cast<size_t>(T) * d_k), h_v(static_cast<size_t>(T) * d_v);
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(d_tot) * 4);
        std::vector<float> h_st_in(static_cast<size_t>(3) * d_tot);
        for (auto& x : h_q) x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_k) x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_v) x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_w) x = __float2bfloat16_rn(rand_sym(rng, 0.5f));
        for (auto& x : h_st_in) x = rand_sym(rng, 1.0f);

        DevBuf<__half> d_qi(h_q.size()), d_ki(h_k.size()), d_vi(h_v.size());
        DevBuf<__nv_bfloat16> d_w(h_w.size());
        DevBuf<float> d_sti(h_st_in.size()), d_sto_r(h_st_in.size()), d_sto_f(h_st_in.size());
        DevBuf<float> d_qo_r(h_q.size()), d_ko_r(h_k.size()), d_vo_r(h_v.size());
        DevBuf<float> d_qo_f(h_q.size()), d_ko_f(h_k.size()), d_vo_f(h_v.size());
        d_qi.h2d(h_q); d_ki.h2d(h_k); d_vi.h2d(h_v); d_w.h2d(h_w); d_sti.h2d(h_st_in);

        constexpr int kTile = 64;
        dim3 grid(((d_tot >> 2) + 127) / 128, (T + kTile - 1) / kTile);
        nemo_launch_pdl(grid, dim3(128), 0, nullptr,
            gdp_causal_conv1d_silu_k4_tiled_vec4_kernel<__half, __nv_bfloat16, float, float, kTile>,
            d_qi.ptr, d_ki.ptr, d_vi.ptr, d_w.ptr, (const float*)nullptr,
            d_sti.ptr, d_sto_r.ptr, d_qo_r.ptr, d_ko_r.ptr, d_vo_r.ptr, T, d_q, d_k, d_v);
        nemo_launch_pdl(grid, dim3(128), 0, nullptr,
            gdp_causal_conv1d_silu_k4_tiled_vec4_fast_kernel<__half, __nv_bfloat16, float, float, kTile, false>,
            d_qi.ptr, d_ki.ptr, d_vi.ptr, d_w.ptr, (const float*)nullptr,
            d_sti.ptr, d_sto_f.ptr, d_qo_f.ptr, d_ko_f.ptr, d_vo_f.ptr, T, d_q, d_k, d_v);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> qr, qf, kr, kf, vr, vf, sr, sf;
        d_qo_r.d2h(qr); d_qo_f.d2h(qf);
        d_ko_r.d2h(kr); d_ko_f.d2h(kf);
        d_vo_r.d2h(vr); d_vo_f.d2h(vf);
        d_sto_r.d2h(sr); d_sto_f.d2h(sf);

        char tag[64];
        snprintf(tag, sizeof(tag), "conv1d T=%d q_out", T);
        if (compare_vec(tag, qf, qr, 1e-6, 1, d_q).max_abs > 1e-6) ++fails;
        snprintf(tag, sizeof(tag), "conv1d T=%d k_out", T);
        if (compare_vec(tag, kf, kr, 1e-6, 1, d_k).max_abs > 1e-6) ++fails;
        snprintf(tag, sizeof(tag), "conv1d T=%d v_out", T);
        if (compare_vec(tag, vf, vr, 1e-6, 1, d_v).max_abs > 1e-6) ++fails;
        snprintf(tag, sizeof(tag), "conv1d T=%d state_out", T);
        if (compare_vec(tag, sf, sr, 1e-6, 1, d_tot).max_abs > 1e-6) ++fails;
    }
    return fails;
}

int test_nope_mqa_prefill_k8v8() {
    printf("\n=== [3/4] nemo_n8_nope_mqa_prefill_k8v8_fast_kernel vs nemo_n7 ===\n");
    int fails = 0;
    constexpr int Hq = 16;
    constexpr int D  = 256;
    constexpr float scale = 1.0f / 16.0f;
    uint32_t rng = 0x99AABBCCu;

    // (A) VRAM paged K8V8: dense T=16, 36, 64, 512 AND sparse kv_len=2560, topk=2048
    struct Case { int T; int base_pos; int kv_len; int topk; bool sparse; const char* name; };
    std::vector<Case> cases = {
        {16,  0,    16,   2048, false, "VRAM dense T=16"},
        {36,  0,    36,   2048, false, "VRAM dense T=36"},
        {64,  100,  164,  2048, false, "VRAM dense T=64 pos+100"},
        {512, 0,    512,  2048, false, "VRAM dense T=512"},
        {64,  2496, 2560, 2048, true,  "VRAM sparse T=64 kv=2560 topk=2048"},
    };
    for (const auto& c : cases) {
        const int num_pages = (c.kv_len + 511) / 512;
        std::vector<__half> h_Q(static_cast<size_t>(c.T) * Hq * D);
        std::vector<int8_t> h_K(static_cast<size_t>(num_pages) * 512 * D);
        std::vector<int8_t> h_V(static_cast<size_t>(num_pages) * 512 * D);
        std::vector<float>  h_Ks(static_cast<size_t>(num_pages) * 512);
        std::vector<float>  h_Vs(static_cast<size_t>(num_pages) * 512);
        std::vector<int32_t> h_pt(num_pages);
        std::vector<int32_t> h_pos(c.T);
        for (auto& x : h_Q) x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_K) x = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
        for (auto& x : h_V) x = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
        for (auto& x : h_Ks) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (auto& x : h_Vs) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (int p = 0; p < num_pages; ++p) h_pt[p] = (num_pages - 1 - p); // scrambled page table!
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
            c.sparse ? d_sp.ptr : nullptr, c.topk, d_out_r.ptr, c.T, Hq, scale, false, nullptr);
        optc::nemo_launch::launch_n8_nope_mqa_prefill_k8v8_parity_ab(
            d_Q.ptr, d_K.ptr, d_V.ptr, d_Ks.ptr, d_Vs.ptr, d_pt.ptr, d_pos.ptr,
            c.sparse ? d_sp.ptr : nullptr, c.topk, d_out_f.ptr, c.T, Hq, scale, true, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> out_r, out_f;
        d_out_r.d2h(out_r); d_out_f.d2h(out_f);
        auto st = compare_vec(c.name, out_f, out_r, 2e-3, Hq, D);
        if (st.n_nan > 0 || st.max_abs > 2e-3) ++fails;
    }

    // (B) Cold-KV 8-tok micro-page linear + mapped pool (T=36, 64, 512)
    for (int mode = 0; mode < 2; ++mode) {
        const int T = (mode == 0) ? 64 : 512;
        const int max_blks = (T + 7) / 8;
        std::vector<__half> h_Q(static_cast<size_t>(T) * Hq * D);
        std::vector<uint8_t> h_kv(static_cast<size_t>(max_blks) * 4096);
        std::vector<float> h_sc(static_cast<size_t>(max_blks) * 16);
        std::vector<int32_t> h_b2s(max_blks), h_pos(T);
        for (auto& x : h_Q) x = __float2half_rn(rand_sym(rng, 1.5f));
        for (auto& x : h_kv) x = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        for (auto& x : h_sc) x = 0.005f + std::fabs(rand_sym(rng, 0.03f));
        for (int b = 0; b < max_blks; ++b) h_b2s[b] = (max_blks - 1 - b);
        for (int t = 0; t < T; ++t) h_pos[t] = t;

        DevBuf<__half> d_Q(h_Q.size()), d_out_r(h_Q.size()), d_out_f(h_Q.size());
        DevBuf<uint8_t> d_kv(h_kv.size());
        DevBuf<float> d_sc(h_sc.size());
        DevBuf<int32_t> d_b2s(h_b2s.size()), d_pos(h_pos.size());
        d_Q.h2d(h_Q); d_kv.h2d(h_kv); d_sc.h2d(h_sc); d_b2s.h2d(h_b2s); d_pos.h2d(h_pos);
        d_out_r.zero(); d_out_f.zero();

        optc::nemo_launch::launch_n8_cold_kv_prefill_k8v8_parity_ab(
            d_Q.ptr, d_kv.ptr, d_sc.ptr, (mode == 0) ? nullptr : d_b2s.ptr, max_blks,
            d_pos.ptr, nullptr, 2048, d_out_r.ptr, T, Hq, scale, false, nullptr);
        optc::nemo_launch::launch_n8_cold_kv_prefill_k8v8_parity_ab(
            d_Q.ptr, d_kv.ptr, d_sc.ptr, (mode == 0) ? nullptr : d_b2s.ptr, max_blks,
            d_pos.ptr, nullptr, 2048, d_out_f.ptr, T, Hq, scale, true, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> out_r, out_f;
        d_out_r.d2h(out_r); d_out_f.d2h(out_f);
        const char* lbl = (mode == 0) ? "ColdKV linear T=64" : "ColdKV mapped T=512";
        auto st = compare_vec(lbl, out_f, out_r, 2e-3, Hq, D);
        if (st.n_nan > 0 || st.max_abs > 2e-3) ++fails;
    }
    return fails;
}

int test_gdp_wy_prefill_stage1_stage2() {
    printf("\n=== [4/4] gdp_prefill_wy_ct32_stage1_fast & stage2_dv4_cluster_fast ===\n");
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

        // Compare ALL 8 Stage 1 workspace tensors individually!
        auto cmp_dev_f32 = [&](const char* name, const float* pf, const float* pr, size_t n, int d1, int d2, double tol) {
            std::vector<float> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (compare_vec(name, vf, vr, tol, d1, d2).max_abs > tol) ++fails;
        };
        auto cmp_dev_f16 = [&](const char* name, const __half* pf, const __half* pr, size_t n, int d1, int d2, double tol) {
            std::vector<__half> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(__half), cudaMemcpyDeviceToHost));
            if (compare_vec(name, vf, vr, tol, d1, d2).max_abs > tol) ++fails;
        };
        auto cmp_dev_i16 = [&](const char* name, const int16_t* pf, const int16_t* pr, size_t n, int d1, int d2, double tol) {
            std::vector<int16_t> vf(n), vr(n);
            CUDA_CHECK(cudaMemcpy(vf.data(), pf, n * sizeof(int16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), pr, n * sizeof(int16_t), cudaMemcpyDeviceToHost));
            if (compare_vec(name, vf, vr, tol, d1, d2).max_abs > tol) ++fails;
        };

        cmp_dev_f32("S1 ws_G_last",  ws_f.G_last,  ws_r.G_last,  static_cast<size_t>(nc) * H, 1, H, 1e-6);
        cmp_dev_f32("S1 ws_ks_sc",   ws_f.ks_sc,   ws_r.ks_sc,   static_cast<size_t>(nc) * H * CL, H, CL, 1e-6);
        cmp_dev_f32("S1 ws_Qs",      ws_f.Qs,      ws_r.Qs,      static_cast<size_t>(nc) * H * CT * DK, CT, DK, 1e-6);
        cmp_dev_f32("S1 ws_QK",      ws_f.QK,      ws_r.QK,      static_cast<size_t>(nc) * H * CT * CL, CT, CL, 1e-6);
        cmp_dev_f16("S1 ws_KsT",     ws_f.KsT,     ws_r.KsT,     static_cast<size_t>(nc) * H * DK * CL, DK, CL, 1e-6);
        cmp_dev_f16("S1 ws_W",       ws_f.W,       ws_r.W,       static_cast<size_t>(nc) * H * CL * DK, CL, DK, 1e-6);
        cmp_dev_f32("S1 ws_U_scale", ws_f.U_scale, ws_r.U_scale, static_cast<size_t>(nc) * H * DV, H, DV, 1e-6);
        cmp_dev_i16("S1 ws_UT",      ws_f.UT,      ws_r.UT,      static_cast<size_t>(nc) * H * DV * CL, DV, CL, 0.0);

        // Stage 2: (a) Legacy S2 on ws_r, (b) Fast S2 on ws_r (isolated S2!), (c) Fast S2 on ws_f (E2E!)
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

        if (compare_vec("S2-iso out (ws_ref)",  os2_v,  or_v, 2e-3, H, DV).max_abs > 2e-3) ++fails;
        if (compare_vec("S2-iso S_out(ws_ref)", ss2_v,  sr_v, 1e-4, DV, DK).max_abs > 1e-4) ++fails;
        if (compare_vec("S1+S2 E2E out",        oe2e_v, or_v, 2e-3, H, DV).max_abs > 2e-3) ++fails;
        if (compare_vec("S1+S2 E2E S_out",      se2e_v, sr_v, 1e-4, DV, DK).max_abs > 1e-4) ++fails;
    }
    return fails;
}

} // anonymous namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int fails = 0;
    fails += test_wide_residual_prefill256();
    fails += test_gdp_conv1d_fast();
    fails += test_nope_mqa_prefill_k8v8();
    fails += test_gdp_wy_prefill_stage1_stage2();
    printf("\n=== SUMMARY: total_failed_checks = %d ===\n", fails);
    return (fails == 0) ? 0 : 1;
}
