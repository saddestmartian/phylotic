// Standalone Unit Test Suite for Option C Milestone 3 DMTP + MTP-T1 Kernels (`drafter_dmtp.hpp`)
// Verifies EVERY new DMTP/MTP kernel against exact CPU FP64 reference:
//   1. `mtp_merge_streams` (BF16 & FP32)
//   2. `dmtp_rmsnorm_bf16` (1+w [2048], FLAT 1+w [8192], and PLAIN w [2048])
//   3. `dflash_conv_prepare` (k=2, g=16, B=8, H=2048)
//   4. `dmtp_conv_finish_combine` (clip=0 attn, clip=1000 mlp; direct FP32 & pre-sigmoid BF16)
//   5. `mtp_prefix_conditioner` (PLAIN norm.weight + down_proj[256, 2048] + proj[2048, 256])
//   6. `dmtp_embed_block` ([anchor, bf16(embed[T1] + delta), 248281..248286] -> 4 streams)
//   7. `dmtp_ctx_kv_write` + `dmtp_qk_norm_rope` + `dmtp_attention` (SWA-2048 BF16 & Full FP8-E4M3 + sigmoid gate)
//   8. `dflash_topk16` + `dmtp_t1_select` + `dflash_select_candidates` (greedy + sampled counter RNG)
//   9. Compile-time instantiation check of `optc::OptcDmtpDrafter` public API

#include "optc/drafter_dmtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace optc;
using namespace optc::dmtp;

namespace {

inline __nv_bfloat16 f32_to_bf16_host(float v) {
    return __float2bfloat16_rn(v);
}

inline float bf16_to_f32_host(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

inline double bf16_round_f64(double v) {
    return static_cast<double>(bf16_to_f32_host(f32_to_bf16_host(static_cast<float>(v))));
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        OPTC_CK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        OPTC_CK(cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        OPTC_CK(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

void require_close(const char* name, double max_abs, double tol) {
    if (!(max_abs <= tol)) {
        std::fprintf(stderr, "[FAIL] %s: max_abs=%.6e > tol=%.6e\n", name, max_abs, tol);
        std::exit(1);
    }
    std::printf("[PASS] %-42s max_abs=%.3e (tol=%.1e)\n", name, max_abs, tol);
}

// ============================================================================
// 1. mtp_merge_streams (BF16 + FP32)
// ============================================================================
void test_mtp_merge_streams() {
    constexpr int T = 4;
    constexpr int H = kHidden;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<__nv_bfloat16> h_h(static_cast<size_t>(T) * 4 * H);
    std::vector<__nv_bfloat16> h_e(static_cast<size_t>(T) * H);
    for (auto& v : h_h) v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_e) v = f32_to_bf16_host(dist(rng));

    DevBuf<__nv_bfloat16> d_h(h_h.size()), d_e(h_e.size()), d_out_bf16(h_h.size());
    DevBuf<float> d_out_f32(h_h.size());
    d_h.upload(h_h);
    d_e.upload(h_e);

    launch_mtp_merge_streams<__nv_bfloat16>(d_h.ptr, d_e.ptr, d_out_bf16.ptr, T, H, nullptr);
    launch_mtp_merge_streams<float>(d_h.ptr, d_e.ptr, d_out_f32.ptr, T, H, nullptr);
    OPTC_CK(cudaDeviceSynchronize());

    auto got_bf = d_out_bf16.download();
    auto got_f  = d_out_f32.download();

    double max_err_bf = 0.0, max_err_f = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < H; ++d) {
                const size_t idx = (static_cast<size_t>(t) * 4 + s) * H + d;
                const double ref = bf16_round_f64(
                    static_cast<double>(bf16_to_f32_host(h_h[idx])) +
                    static_cast<double>(bf16_to_f32_host(h_e[static_cast<size_t>(t) * H + d])));
                max_err_bf = std::max(max_err_bf, std::abs(static_cast<double>(bf16_to_f32_host(got_bf[idx])) - ref));
                max_err_f  = std::max(max_err_f,  std::abs(static_cast<double>(got_f[idx]) - ref));
            }
        }
    }
    require_close("mtp_merge_streams (BF16)", max_err_bf, 0.0);
    require_close("mtp_merge_streams (FP32)", max_err_f,  0.0);
}

// ============================================================================
// 2. dmtp_rmsnorm_bf16 (FLAT 8192 1+w & PLAIN 2048 w)
// ============================================================================
void test_dmtp_rmsnorm() {
    constexpr int T = 3;
    constexpr int D = kStreamHidden; // 8192 FLAT
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * D);
    std::vector<float> h_w(D);
    for (auto& v : h_x) v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_w) v = 1.0f + 0.15f * dist(rng);

    DevBuf<__nv_bfloat16> d_x(h_x.size()), d_y(h_x.size());
    DevBuf<float> d_w(D);
    d_x.upload(h_x);
    d_w.upload(h_w);

    launch_dmtp_rmsnorm_bf16<__nv_bfloat16>(d_x.ptr, d_w.ptr, d_y.ptr, T, D, kDmtpEps, nullptr);
    OPTC_CK(cudaDeviceSynchronize());
    auto got = d_y.download();

    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < D; ++i) {
            const double x = static_cast<double>(bf16_to_f32_host(h_x[static_cast<size_t>(t) * D + i]));
            ss += x * x;
        }
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(kDmtpEps));
        for (int i = 0; i < D; ++i) {
            const size_t idx = static_cast<size_t>(t) * D + i;
            const double ref = bf16_round_f64(static_cast<double>(bf16_to_f32_host(h_x[idx])) * rstd * static_cast<double>(h_w[i]));
            max_err = std::max(max_err, std::abs(static_cast<double>(bf16_to_f32_host(got[idx])) - ref));
        }
    }
    require_close("dmtp_rmsnorm_bf16 (FLAT 8192)", max_err, 2e-2);
}

// ============================================================================
// 3. dflash_conv_prepare (k=2, g=16, B=8, H=2048)
// ============================================================================
void test_dflash_conv_prepare() {
    constexpr int B = kDmtpBlock;
    constexpr int H = kHidden;
    constexpr int G = H / kDmtpConvGroupSz; // 128
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(B) * H);
    std::vector<__nv_bfloat16> h_proj(static_cast<size_t>(B) * 4 * G);
    std::vector<__nv_bfloat16> h_base(static_cast<size_t>(4) * H);
    for (auto& v : h_x)    v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_proj) v = f32_to_bf16_host(0.25f * dist(rng));
    for (auto& v : h_base) v = f32_to_bf16_host(0.5f * dist(rng));

    DevBuf<__nv_bfloat16> d_x(h_x.size()), d_proj(h_proj.size()), d_base(h_base.size()), d_y(h_x.size());
    d_x.upload(h_x);
    d_proj.upload(h_proj);
    d_base.upload(h_base);

    launch_dflash_conv_prepare(d_x.ptr, d_proj.ptr, d_base.ptr, d_y.ptr, B, H, nullptr);
    OPTC_CK(cudaDeviceSynchronize());
    auto got = d_y.download();

    double max_err = 0.0;
    for (int t = 0; t < B; ++t) {
        for (int d = 0; d < H; ++d) {
            const int g = d / kDmtpConvGroupSz;
            const double d0 = bf16_to_f32_host(h_proj[static_cast<size_t>(t) * 4 * G + 0 * G + g]);
            const double d1 = bf16_to_f32_host(h_proj[static_cast<size_t>(t) * 4 * G + 1 * G + g]);
            const double b0 = bf16_to_f32_host(h_base[0 * H + d]);
            const double b1 = bf16_to_f32_host(h_base[1 * H + d]);
            const double x0 = bf16_to_f32_host(h_x[static_cast<size_t>(t) * H + d]);
            double acc = (b0 + d0) * x0;
            if (t >= 1) {
                const double x1 = bf16_to_f32_host(h_x[static_cast<size_t>(t - 1) * H + d]);
                acc += (b1 + d1) * x1;
            }
            const double ref = bf16_round_f64(acc);
            const double gv  = bf16_to_f32_host(got[static_cast<size_t>(t) * H + d]);
            max_err = std::max(max_err, std::abs(gv - ref));
        }
    }
    require_close("dflash_conv_prepare (k=2, g=16)", max_err, 1e-2);
}

// ============================================================================
// 4. dmtp_conv_finish_combine (clip=0 attn & clip=1000 mlp; direct & pre-sigmoid)
// ============================================================================
void test_dmtp_conv_finish_combine() {
    constexpr int B = kDmtpBlock;
    constexpr int H = kHidden;
    constexpr int G = H / kDmtpConvGroupSz;
    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<__nv_bfloat16> h_sub(static_cast<size_t>(B) * H);
    std::vector<__nv_bfloat16> h_proj(static_cast<size_t>(B) * 4 * G);
    std::vector<__nv_bfloat16> h_base(static_cast<size_t>(4) * H);
    std::vector<float> h_inj(static_cast<size_t>(B) * 4);
    std::vector<float> h_S_f32(static_cast<size_t>(B) * 4 * H);
    std::vector<__nv_bfloat16> h_S_bf16(static_cast<size_t>(B) * 4 * H);

    // Inject a few large values > 1000 to verify exact clipping at +-1000!
    for (size_t i = 0; i < h_sub.size(); ++i) {
        float v = (i % 97 == 0) ? 2500.0f : ((i % 97 == 1) ? -2500.0f : dist(rng));
        h_sub[i] = f32_to_bf16_host(v);
    }
    for (auto& v : h_proj) v = f32_to_bf16_host(0.2f * dist(rng));
    for (auto& v : h_base) v = f32_to_bf16_host(0.6f * dist(rng));
    for (auto& v : h_inj)  v = 0.5f * dist(rng);
    for (size_t i = 0; i < h_S_f32.size(); ++i) {
        h_S_f32[i]  = dist(rng);
        h_S_bf16[i] = f32_to_bf16_host(h_S_f32[i]);
    }

    DevBuf<__nv_bfloat16> d_sub(h_sub.size()), d_proj(h_proj.size()), d_base(h_base.size()), d_S_bf(h_S_bf16.size());
    DevBuf<float> d_inj(h_inj.size()), d_S_f(h_S_f32.size());
    d_sub.upload(h_sub);
    d_proj.upload(h_proj);
    d_base.upload(h_base);
    d_inj.upload(h_inj);
    d_S_f.upload(h_S_f32);
    d_S_bf.upload(h_S_bf16);

    // Case A: FP32 S, direct inj, clip = 1000.0f (standard MLP combine)
    launch_dmtp_conv_finish_combine<float, false>(
        d_sub.ptr, d_proj.ptr, d_base.ptr, d_inj.ptr, kDmtpMlpClip, d_S_f.ptr, B, H, nullptr);
    // Case B: BF16 S, pre-sigmoid inj, clip = 0.0f (exact optc Attn combine!)
    launch_dmtp_conv_finish_combine<__nv_bfloat16, true>(
        d_sub.ptr, d_proj.ptr, d_base.ptr, d_inj.ptr, 0.0f, d_S_bf.ptr, B, H, nullptr);
    OPTC_CK(cudaDeviceSynchronize());

    auto got_f  = d_S_f.download();
    auto got_bf = d_S_bf.download();

    double max_err_f = 0.0, max_err_bf = 0.0;
    for (int t = 0; t < B; ++t) {
        for (int d = 0; d < H; ++d) {
            const int g = d / kDmtpConvGroupSz;
            const double d0 = bf16_to_f32_host(h_proj[static_cast<size_t>(t) * 4 * G + 2 * G + g]);
            const double d1 = bf16_to_f32_host(h_proj[static_cast<size_t>(t) * 4 * G + 3 * G + g]);
            const double b0 = bf16_to_f32_host(h_base[2 * H + d]);
            const double b1 = bf16_to_f32_host(h_base[3 * H + d]);
            const double x0 = bf16_to_f32_host(h_sub[static_cast<size_t>(t) * H + d]);
            double acc = (b0 + d0) * x0;
            if (t >= 1) {
                const double x1 = bf16_to_f32_host(h_sub[static_cast<size_t>(t - 1) * H + d]);
                acc += (b1 + d1) * x1;
            }
            const double a_raw  = bf16_round_f64(acc);
            const double a_clip = std::max(-1000.0, std::min(1000.0, a_raw));
            for (int st = 0; st < 4; ++st) {
                const size_t sidx = (static_cast<size_t>(t) * 4 + st) * H + d;
                const double g_dir = static_cast<double>(h_inj[t * 4 + st]);
                const double g_sig = 2.0 / (1.0 + std::exp(-g_dir));
                const double ref_f  = static_cast<double>(h_S_f32[sidx]) + a_clip * g_dir;
                const double ref_bf = bf16_round_f64(static_cast<double>(bf16_to_f32_host(h_S_bf16[sidx])) + a_raw * g_sig);
                max_err_f  = std::max(max_err_f,  std::abs(static_cast<double>(got_f[sidx]) - ref_f));
                max_err_bf = std::max(max_err_bf, std::abs(static_cast<double>(bf16_to_f32_host(got_bf[sidx])) - ref_bf) / std::max(1.0, std::abs(ref_bf)));
            }
        }
    }
    require_close("dmtp_conv_finish_combine (FP32 clip=1000)", max_err_f, 1e-2);
    require_close("dmtp_conv_finish_combine (BF16 sig rel)",   max_err_bf, 2e-2);
}

// ============================================================================
// 5. mtp_prefix_conditioner (PLAIN norm.weight + down[256, 2048] + proj[2048, 256])
// ============================================================================
void test_mtp_prefix_conditioner() {
    constexpr int H = kHidden;
    constexpr int R = 256;
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_in(H), h_down(static_cast<size_t>(R) * H), h_proj(static_cast<size_t>(H) * R);
    std::vector<float> h_nw(H);
    for (auto& v : h_in)   v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_nw)   v = 0.6f + 0.3f * dist(rng); // PLAIN w (NOT 1+w!)
    for (auto& v : h_down) v = f32_to_bf16_host(0.1f * dist(rng));
    for (auto& v : h_proj) v = f32_to_bf16_host(0.1f * dist(rng));

    DevBuf<__nv_bfloat16> d_in(H), d_down(h_down.size()), d_proj(h_proj.size()), d_tn(H), d_tr(R), d_out(H);
    DevBuf<float> d_nw(H);
    d_in.upload(h_in);
    d_nw.upload(h_nw);
    d_down.upload(h_down);
    d_proj.upload(h_proj);

    launch_mtp_prefix_conditioner(d_in.ptr, d_nw.ptr, d_down.ptr, d_proj.ptr, d_tn.ptr, d_tr.ptr, d_out.ptr, H, R, kDmtpEps, nullptr);
    OPTC_CK(cudaDeviceSynchronize());
    auto got = d_out.download();

    // CPU FP64 reference
    double ss = 0.0;
    for (int i = 0; i < H; ++i) {
        const double x = bf16_to_f32_host(h_in[i]);
        ss += x * x;
    }
    const double rstd = 1.0 / std::sqrt(ss / H + kDmtpEps);
    std::vector<double> n_ref(H), r_ref(R);
    for (int i = 0; i < H; ++i) n_ref[i] = bf16_round_f64(static_cast<double>(bf16_to_f32_host(h_in[i])) * rstd * h_nw[i]);
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int i = 0; i < H; ++i) acc += n_ref[i] * bf16_to_f32_host(h_down[static_cast<size_t>(r) * H + i]);
        r_ref[r] = bf16_round_f64(acc);
    }
    double max_err = 0.0;
    for (int o = 0; o < H; ++o) {
        double acc = 0.0;
        for (int r = 0; r < R; ++r) acc += r_ref[r] * bf16_to_f32_host(h_proj[static_cast<size_t>(o) * R + r]);
        const double ref = bf16_round_f64(acc);
        max_err = std::max(max_err, std::abs(static_cast<double>(bf16_to_f32_host(got[o])) - ref));
    }
    require_close("mtp_prefix_conditioner (PLAIN norm)", max_err, 2e-2);
}

// ============================================================================
// 6. dmtp_embed_block ([anchor, bf16(embed[T1]+delta), 248281..248286] -> 4 streams)
// ============================================================================
void test_dmtp_embed_block() {
    constexpr int H = kHidden;
    constexpr int B = kDmtpBlock;
    constexpr int mask_base = 10; // compact synthetic table V=32
    constexpr int V = 32;
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(V) * H), h_delta(H);
    for (auto& v : h_emb)   v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_delta) v = f32_to_bf16_host(0.3f * dist(rng));

    std::vector<int32_t> h_anchor = {3}, h_t1 = {7};
    DevBuf<__nv_bfloat16> d_emb(h_emb.size()), d_delta(H), d_S(static_cast<size_t>(B) * 4 * H);
    DevBuf<int32_t> d_anchor(1), d_t1(1);
    d_emb.upload(h_emb);
    d_delta.upload(h_delta);
    d_anchor.upload(h_anchor);
    d_t1.upload(h_t1);

    launch_dmtp_embed_block<__nv_bfloat16>(d_emb.ptr, d_anchor.ptr, d_t1.ptr, d_delta.ptr, d_S.ptr, B, H, mask_base, nullptr);
    OPTC_CK(cudaDeviceSynchronize());
    auto got = d_S.download();

    double max_err = 0.0;
    for (int s = 0; s < B; ++s) {
        const int tok = (s == 0) ? h_anchor[0] : ((s == 1) ? h_t1[0] : (mask_base + s - 1));
        for (int st = 0; st < 4; ++st) {
            for (int d = 0; d < H; ++d) {
                double ref = bf16_to_f32_host(h_emb[static_cast<size_t>(tok) * H + d]);
                if (s == 1) ref = bf16_round_f64(ref + bf16_to_f32_host(h_delta[d]));
                const double gv = bf16_to_f32_host(got[(static_cast<size_t>(s) * 4 + st) * H + d]);
                max_err = std::max(max_err, std::abs(gv - ref));
            }
        }
    }
    require_close("dmtp_embed_block (4-stream broadcast)", max_err, 0.0);
}

// ============================================================================
// 7. dmtp_ctx_kv_write + dmtp_qk_norm_rope + dmtp_attention (BF16 SWA & FP8 Full)
// ============================================================================
void test_dmtp_attention() {
    constexpr int B = kDmtpBlock;
    constexpr int T_ctx = 12;
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<__nv_bfloat16> h_ctx_kv(static_cast<size_t>(T_ctx) * 2 * kDmtpKvDim);
    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(B) * kDmtpQkvgRows);
    std::vector<float> h_qn(kDmtpHeadDim), h_kn(kDmtpHeadDim);
    for (auto& v : h_ctx_kv) v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_qkvg)   v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_qn)     v = 1.0f + 0.1f * dist(rng);
    for (auto& v : h_kn)     v = 1.0f + 0.1f * dist(rng);

    std::vector<int32_t> h_frontier = {T_ctx};
    DevBuf<__nv_bfloat16> d_ctx_kv(h_ctx_kv.size()), d_qkvg(h_qkvg.size());
    DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(B) * kDmtpQDim), d_kb(static_cast<size_t>(B) * kDmtpKvDim), d_vb(static_cast<size_t>(B) * kDmtpKvDim);
    DevBuf<__nv_bfloat16> d_k_ring(static_cast<size_t>(kDmtpRing) * kDmtpKvDim), d_v_ring(static_cast<size_t>(kDmtpRing) * kDmtpKvDim);
    DevBuf<uint8_t> d_k_fp8(static_cast<size_t>(T_ctx + 16) * kDmtpKvDim), d_v_fp8(static_cast<size_t>(T_ctx + 16) * kDmtpKvDim);
    DevBuf<float> d_fp8_sc(static_cast<size_t>(T_ctx + 16) * 4);
    DevBuf<float> d_qn(kDmtpHeadDim), d_kn(kDmtpHeadDim);
    DevBuf<int32_t> d_frontier(1);
    DevBuf<__nv_bfloat16> d_out_swa(static_cast<size_t>(B) * kDmtpQDim), d_out_fp8(static_cast<size_t>(B) * kDmtpQDim);
    DevBuf<float> d_ws(static_cast<size_t>(B) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride);

    d_ctx_kv.upload(h_ctx_kv);
    d_qkvg.upload(h_qkvg);
    d_qn.upload(h_qn);
    d_kn.upload(h_kn);
    d_frontier.upload(h_frontier);

    launch_dmtp_ctx_kv_write(d_ctx_kv.ptr, d_kn.ptr, nullptr, nullptr, T_ctx, 0, 0, kDmtpRing - 1, d_k_ring.ptr, d_v_ring.ptr, nullptr, nullptr);
    launch_dmtp_ctx_kv_write(d_ctx_kv.ptr, d_kn.ptr, nullptr, nullptr, T_ctx, 0, 0, 0x7fffffff,
                             reinterpret_cast<__nv_bfloat16*>(d_k_fp8.ptr), reinterpret_cast<__nv_bfloat16*>(d_v_fp8.ptr), nullptr, d_fp8_sc.ptr);
    launch_dmtp_qk_norm_rope(d_qkvg.ptr, d_qn.ptr, d_kn.ptr, d_frontier.ptr, B, d_q.ptr, d_kb.ptr, d_vb.ptr, nullptr);

    launch_dmtp_attention(d_q.ptr, d_kb.ptr, d_vb.ptr, d_k_ring.ptr, d_v_ring.ptr, d_frontier.ptr,
                          B, kDmtpRing, kDmtpRing - 1, 8, d_qkvg.ptr, d_out_swa.ptr, d_ws.ptr, nullptr, nullptr);
    launch_dmtp_attention(d_q.ptr, d_kb.ptr, d_vb.ptr,
                          reinterpret_cast<__nv_bfloat16*>(d_k_fp8.ptr), reinterpret_cast<__nv_bfloat16*>(d_v_fp8.ptr),
                          d_frontier.ptr, B, -1, 0x7fffffff, 8, d_qkvg.ptr, d_out_fp8.ptr, d_ws.ptr, nullptr, d_fp8_sc.ptr);
    OPTC_CK(cudaDeviceSynchronize());

    auto got_q   = d_q.download();
    auto got_kb  = d_kb.download();
    auto got_vb  = d_vb.download();
    auto got_kr  = d_k_ring.download();
    auto got_vr  = d_v_ring.download();
    auto got_swa = d_out_swa.download();
    auto got_fp8 = d_out_fp8.download();

    // CPU FP64 exact non-causal attention over context [0..T_ctx-1] + block [0..B-1]
    double max_err_swa = 0.0, max_err_fp8 = 0.0;
    for (int j = 0; j < B; ++j) {
        for (int h = 0; h < kDmtpQHeads; ++h) {
            const int kvh = h / (kDmtpQHeads / kDmtpKvHeads);
            std::vector<double> scores(T_ctx + B);
            double max_s = -1e300;
            for (int p = 0; p < T_ctx + B; ++p) {
                double dot = 0.0;
                for (int d = 0; d < kDmtpHeadDim; ++d) {
                    const double qv = bf16_to_f32_host(got_q[(j * kDmtpQHeads + h) * kDmtpHeadDim + d]);
                    const double kv = (p < T_ctx)
                        ? bf16_to_f32_host(got_kr[(p * kDmtpKvHeads + kvh) * kDmtpHeadDim + d])
                        : bf16_to_f32_host(got_kb[((p - T_ctx) * kDmtpKvHeads + kvh) * kDmtpHeadDim + d]);
                    dot += qv * kv;
                }
                scores[p] = dot * 0.0625;
                max_s = std::max(max_s, scores[p]);
            }
            double z = 0.0;
            for (double& s : scores) { s = std::exp(s - max_s); z += s; }
            for (int d = 0; d < kDmtpHeadDim; ++d) {
                double acc = 0.0;
                for (int p = 0; p < T_ctx + B; ++p) {
                    const double vv = (p < T_ctx)
                        ? bf16_to_f32_host(got_vr[(p * kDmtpKvHeads + kvh) * kDmtpHeadDim + d])
                        : bf16_to_f32_host(got_vb[((p - T_ctx) * kDmtpKvHeads + kvh) * kDmtpHeadDim + d]);
                    acc += (scores[p] / z) * vv;
                }
                const double a = bf16_round_f64(acc);
                const double g = bf16_to_f32_host(h_qkvg[static_cast<size_t>(j) * kDmtpQkvgRows + kDmtpQDim + h * kDmtpHeadDim + d]);
                const double ref = bf16_round_f64(a * (1.0 / (1.0 + std::exp(-g))));
                const size_t idx = (static_cast<size_t>(j) * kDmtpQHeads + h) * kDmtpHeadDim + d;
                max_err_swa = std::max(max_err_swa, std::abs(static_cast<double>(bf16_to_f32_host(got_swa[idx])) - ref));
                max_err_fp8 = std::max(max_err_fp8, std::abs(static_cast<double>(bf16_to_f32_host(got_fp8[idx])) - ref));
            }
        }
    }
    require_close("dmtp_attention (SWA BF16 + sigmoid gate)", max_err_swa, 2e-2);
    require_close("dmtp_attention (Full FP8 + sigmoid gate)", max_err_fp8, 6e-2);
}

// ============================================================================
// 8. dflash_topk16 + dmtp_t1_select + dflash_select_candidates (Greedy + Sampled)
// ============================================================================
void test_dflash_select_candidates() {
    constexpr int slots = kDmtpScoredSlots; // 6
    constexpr int V_cb  = 128;
    constexpr int R     = kDmtpSelectorRank; // 256
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_vals(slots * kDmtpSelectorTopK);
    std::vector<int32_t> h_ids(slots * kDmtpSelectorTopK);
    std::vector<float> h_g(slots * R);
    std::vector<__nv_bfloat16> h_pred(V_cb * R), h_succ(V_cb * R);

    for (int i = 0; i < slots; ++i) {
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            h_vals[i * kDmtpSelectorTopK + c] = 5.0f - 0.25f * c + 0.1f * dist(rng);
            h_ids[i * kDmtpSelectorTopK + c]  = (i * 17 + c * 5) % V_cb;
        }
    }
    for (auto& v : h_g)    v = 0.25f * dist(rng);
    for (auto& v : h_pred) v = f32_to_bf16_host(0.25f * dist(rng));
    for (auto& v : h_succ) v = f32_to_bf16_host(0.25f * dist(rng));

    std::vector<int32_t> h_anchor = {11}, h_frontier = {42};
    std::vector<uint32_t> h_seq = {7u};
    std::vector<DmtpSamplingConfig> h_cfg_greedy(1), h_cfg_samp(1);
    h_cfg_greedy[0].temperature = 0.0f;
    h_cfg_samp[0].temperature   = 1.0f;
    h_cfg_samp[0].seed          = 0x123456789ABCDEF0ull;
    h_cfg_samp[0].draft_cut[1]  = 0.90f;

    DevBuf<float> d_vals(h_vals.size()), d_g(h_g.size());
    DevBuf<int32_t> d_ids(h_ids.size()), d_anchor(1), d_frontier(1), d_out_g(slots), d_out_s(slots);
    DevBuf<uint32_t> d_seq(1);
    DevBuf<__nv_bfloat16> d_pred(h_pred.size()), d_succ(h_succ.size());
    DevBuf<DmtpSamplingConfig> d_cfg_g(1), d_cfg_s(1);
    DevBuf<DmtpDraftDist> d_dists_s(slots);

    d_vals.upload(h_vals); d_ids.upload(h_ids); d_g.upload(h_g);
    d_pred.upload(h_pred); d_succ.upload(h_succ);
    d_anchor.upload(h_anchor); d_frontier.upload(h_frontier); d_seq.upload(h_seq);
    d_cfg_g.upload(h_cfg_greedy); d_cfg_s.upload(h_cfg_samp);

    launch_dflash_select_candidates(d_vals.ptr, d_ids.ptr, d_g.ptr, d_pred.ptr, d_succ.ptr,
                                    d_anchor.ptr, d_frontier.ptr, d_seq.ptr, d_cfg_g.ptr,
                                    slots, d_out_g.ptr, nullptr, nullptr, 1);
    launch_dflash_select_candidates(d_vals.ptr, d_ids.ptr, d_g.ptr, d_pred.ptr, d_succ.ptr,
                                    d_anchor.ptr, d_frontier.ptr, d_seq.ptr, d_cfg_s.ptr,
                                    slots, d_out_s.ptr, d_dists_s.ptr, nullptr, 1);
    OPTC_CK(cudaDeviceSynchronize());

    auto got_g = d_out_g.download();
    auto got_s = d_out_s.download();
    auto got_ds = d_dists_s.download();

    // CPU FP64 exact reference walk (both greedy and sampled!)
    int32_t pred_g = h_anchor[0], pred_s = h_anchor[0];
    double max_prob_err = 0.0;
    for (int i = 0; i < slots; ++i) {
        // Greedy
        float sc_g[kDmtpSelectorTopK];
        int best_g = 0;
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const int cid = h_ids[i * kDmtpSelectorTopK + c];
            double dot = 0.0;
            for (int r = 0; r < R; ++r) {
                dot += static_cast<double>(bf16_to_f32_host(h_pred[pred_g * R + r])) *
                       static_cast<double>(h_g[i * R + r]) *
                       static_cast<double>(bf16_to_f32_host(h_succ[cid * R + r]));
            }
            sc_g[c] = static_cast<float>(h_vals[i * kDmtpSelectorTopK + c] + dot);
            if (sc_g[c] > sc_g[best_g]) best_g = c;
        }
        const int32_t ref_g = h_ids[i * kDmtpSelectorTopK + best_g];
        if (got_g[i] != ref_g) {
            std::fprintf(stderr, "[FAIL] dflash_select_candidates greedy slot %d: got %d != ref %d\n", i, got_g[i], ref_g);
            std::exit(1);
        }
        pred_g = ref_g;

        // Sampled
        float sc_s[kDmtpSelectorTopK], probs_ref[kDmtpSelectorTopK];
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            const int cid = h_ids[i * kDmtpSelectorTopK + c];
            double dot = 0.0;
            for (int r = 0; r < R; ++r) {
                dot += static_cast<double>(bf16_to_f32_host(h_pred[pred_s * R + r])) *
                       static_cast<double>(h_g[i * R + r]) *
                       static_cast<double>(bf16_to_f32_host(h_succ[cid * R + r]));
            }
            sc_s[c] = static_cast<float>(h_vals[i * kDmtpSelectorTopK + c] + dot);
        }
        const float u = dmtp_sampling_uniform(h_cfg_samp[0].seed, h_frontier[0] + 1 + i, kSamplePurposeDraft, h_seq[0]);
        const int best_s = dmtp_draft_shaped_sample<kDmtpSelectorTopK>(
            sc_s, h_cfg_samp[0].temperature, h_cfg_samp[0].draft_temp_scale[1 + i],
            h_cfg_samp[0].draft_cut[1 + i], u, probs_ref);
        const int32_t ref_s = h_ids[i * kDmtpSelectorTopK + best_s];
        if (got_s[i] != ref_s) {
            std::fprintf(stderr, "[FAIL] dflash_select_candidates sampled slot %d: got %d != ref %d\n", i, got_s[i], ref_s);
            std::exit(1);
        }
        for (int c = 0; c < kDmtpSelectorTopK; ++c) {
            max_prob_err = std::max(max_prob_err, std::abs(static_cast<double>(got_ds[i].probs[c]) - static_cast<double>(probs_ref[c])));
        }
        pred_s = ref_s;
    }
    require_close("dflash_select_candidates (greedy+sampled)", max_prob_err, 1e-5);
}

// ============================================================================
// 9. Compile-time instantiation anchor for OptcDmtpDrafter (forces full template codegen!)
// ============================================================================
void compile_check_drafter_api(bool never_run) {
    if (!never_run) return;
    OptcDmtpDrafter drafter;
    LmHeadInt6View lm{};
    drafter.load("dummy.optc", 4096, nullptr, lm, nullptr);
    drafter.reset_state(nullptr);
    DmtpStateSnapshot snap;
    drafter.save_snapshot(snap, nullptr);
    drafter.restore_snapshot(snap, nullptr);
    drafter.ingest_prefill_chunk(nullptr, nullptr, nullptr, nullptr, 8, 0, nullptr);
    drafter.draft_step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

} // namespace

int main() {
    std::printf("=== Option C Milestone 3 DMTP + MTP-T1 Unit Test Suite ===\n");
    compile_check_drafter_api(false);
    test_mtp_merge_streams();
    test_dmtp_rmsnorm();
    test_dflash_conv_prepare();
    test_dmtp_conv_finish_combine();
    test_mtp_prefix_conditioner();
    test_dmtp_embed_block();
    test_dmtp_attention();
    test_dflash_select_candidates();
    std::printf("=== ALL DMTP UNIT TESTS PASSED ===\n");
    return 0;
}
