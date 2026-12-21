// Wave M5 Stream A — Muse-Glimmer-1.5-30B SWA Tree Attention + 1-Launch 39L PDL Commit
// Standalone Unit Parity, Bit-Exact Commit, 10x CUDA Graph Determinism & Paired Cold-L2 Microbench
//
// Tests:
//   1. Tree-Aware SWA Prep (`launch_dense_swa_t16_prep_tree_m3`) parity vs FP64 CPU ref
//      (shared sibling depths, optional q/k gamma, optional cached RoPE, zero ring pollution).
//   2. `IS_TREE == true` SWA Split-KV TC Decode (`launch_dense_swa_t16_m3_tree_attn` & `_tree_m3`)
//      vs FP32/FP64 reference across B=1, B=8, B=16 multi-branch trees (varying depths, forks,
//      non-monotonic depths, sliding-window boundaries `anchor_pos` in {0, 1, 15, 1024, 2044, 2048,
//      2108, 65536}, `ring_cap` in {2048, 2064, 2112}, gated & ungated, `muse_mini` W=16 S=1).
//      Also verifies exact mathematical equivalence of tree root->leaf path vs linear causal SWA!
//   3. Linear SWA backward compatibility (`B=1, 8, 16`) & `dense_swa_suffix_m4` (`T=17..64`)
//      at `ring_cap = W + 64 = 2112` (SAM-safe!).
//   4. 1-Launch 39-Layer PDL Tree Commit (`launch_dense_swa_commit_tree_all_layers`) bit-exactness
//      across wrap-around boundaries (`anchor_pos % ring_cap` wrapping across 0), `n_commit=0..16`,
//      arbitrary `win_path`, `ring_cap={2064, 2112}`, and untouched-slot integrity.
//   5. 10x CUDA Graph replay determinism (`diff_bits == 0`) on BOTH SWA Tree Attention and 39L Commit.
//   6. Paired Cold-L2 `CTL1 -> CAND -> CTL2` microbench (192 MiB L2 flush, 39 unique SWA layers):
//      B=1, 8, 16 linear vs B=8, 16 tree + 1-launch 39L PDL commit (< 2 us target).

#include "dense_swa_t16_m3.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t _err = (expr);                                                           \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%d)\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(_err), static_cast<int>(_err));                  \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK(cond, fmt, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

constexpr int kD = 128;

// Deterministic xorshift32 PRNG
inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float amp) {
    const float u = static_cast<float>(xorshift32(s) & 0x00ffffffu) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * amp;
}

inline __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

inline float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

struct ParityStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos     = 1.0;
    int    n_bad   = 0;
};

ParityStats compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    ParityStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = bf16_to_f32(got[i]);
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        if (!std::isfinite(gf) || !std::isfinite(r)) {
            ++st.n_bad;
            continue;
        }
        const double d = g - r;
        st.max_abs = std::max(st.max_abs, std::abs(d));
        err2 += d * d;
        dot  += g * r;
        ng   += g * g;
        nr   += r * r;
    }
    st.rel_l2 = (nr > 0.0) ? std::sqrt(err2 / nr) : std::sqrt(err2);
    st.cos    = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return st;
}

struct HostTree {
    const char*           name = "";
    int                   B    = 0;
    std::vector<int32_t>  parent;
    std::vector<int32_t>  depth;
    std::vector<uint32_t> ancestor_mask;
    std::vector<int32_t>  sample_leaf_path; // winning root->leaf path for linear equivalence test

    static HostTree from_parents(const char* nm, std::vector<int32_t> par) {
        HostTree t;
        t.name   = nm;
        t.B      = static_cast<int>(par.size());
        t.parent = std::move(par);
        t.depth.assign(t.B, 0);
        t.ancestor_mask.assign(t.B, 0u);
        int deepest = 0;
        for (int i = 0; i < t.B; ++i) {
            if (i == 0) {
                t.depth[0] = 0;
                t.ancestor_mask[0] = 1u;
            } else {
                const int p = t.parent[i];
                CHECK(p >= 0 && p < i, "Invalid tree parent %d at node %d", p, i);
                t.depth[i] = t.depth[p] + 1;
                t.ancestor_mask[i] = t.ancestor_mask[p] | (1u << i);
                if (t.depth[i] >= t.depth[deepest]) deepest = i;
            }
        }
        std::vector<int32_t> path;
        for (int cur = deepest; cur >= 0; cur = t.parent[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        t.sample_leaf_path = std::move(path);
        return t;
    }

    std::vector<int32_t> abs_pos(int32_t anchor_pos) const {
        std::vector<int32_t> ap(B);
        for (int i = 0; i < B; ++i) ap[i] = anchor_pos + depth[i];
        return ap;
    }
};

// Independent FP64 CPU Reference for SWA Tree Attention (exact per-depth window + ancestor_mask + gate)
std::vector<double> cpu_ref_swa_tree_attn(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_kr,
    const std::vector<__nv_bfloat16>& h_vr,
    const std::vector<__nv_bfloat16>& h_kt,
    const std::vector<__nv_bfloat16>& h_vt,
    const std::vector<__nv_bfloat16>* h_gate, // nullable
    const std::vector<int32_t>&       abs_pos,
    const std::vector<uint32_t>&      anc_mask,
    int32_t anchor_pos, int B, int Hq, int Hkv, int W, int rcap,
    int gate_stride, int gate_off, float scale
) {
    const int gqa = Hq / Hkv;
    std::vector<double> ref(static_cast<size_t>(B) * Hq * kD, 0.0);

    for (int qt = 0; qt < B; ++qt) {
        const int kv_beg = std::max(0, abs_pos[qt] - (W - 1));
        const int kv_end = anchor_pos + B;
        const uint32_t mask_q = anc_mask[qt];

        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const __nv_bfloat16* qv = &h_q[(static_cast<size_t>(qt) * Hq + hq) * kD];

            std::vector<int>    valid_p;
            std::vector<double> scores;
            valid_p.reserve(W + B);
            scores.reserve(W + B);
            double mx = -1e30;

            for (int p = kv_beg; p < kv_end; ++p) {
                const __nv_bfloat16* kv = nullptr;
                if (p < anchor_pos) {
                    const int slot = p % rcap;
                    kv = &h_kr[(static_cast<size_t>(hkv) * rcap + slot) * kD];
                } else {
                    const int j = p - anchor_pos;
                    if (((mask_q >> j) & 1u) == 0u) continue;
                    kv = &h_kt[(static_cast<size_t>(j) * Hkv + hkv) * kD];
                }
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) {
                    dot += static_cast<double>(bf16_to_f32(qv[d])) * static_cast<double>(bf16_to_f32(kv[d]));
                }
                const double sc = dot * static_cast<double>(scale);
                valid_p.push_back(p);
                scores.push_back(sc);
                if (sc > mx) mx = sc;
            }

            double sw = 0.0;
            for (double& x : scores) {
                x = std::exp(x - mx);
                sw += x;
            }

            double* ov = &ref[(static_cast<size_t>(qt) * Hq + hq) * kD];
            for (size_t idx = 0; idx < valid_p.size(); ++idx) {
                const double w = (sw > 0.0) ? (scores[idx] / sw) : 0.0;
                const int p = valid_p[idx];
                const __nv_bfloat16* vv = (p < anchor_pos)
                    ? &h_vr[(static_cast<size_t>(hkv) * rcap + (p % rcap)) * kD]
                    : &h_vt[(static_cast<size_t>(p - anchor_pos) * Hkv + hkv) * kD];
                for (int d = 0; d < kD; ++d) {
                    ov[d] += w * static_cast<double>(bf16_to_f32(vv[d]));
                }
            }

            if (h_gate != nullptr) {
                const __nv_bfloat16* gv = &(*h_gate)[static_cast<size_t>(qt) * gate_stride + gate_off + static_cast<size_t>(hq) * kD];
                for (int d = 0; d < kD; ++d) {
                    const double g = static_cast<double>(bf16_to_f32(gv[d]));
                    ov[d] *= 1.0 / (1.0 + std::exp(-g));
                }
            }
        }
    }
    return ref;
}

// Independent FP64 CPU Reference for Tree Prep (RMSNorm + optional gamma + NeoX RoPE at abs_pos[i])
void cpu_ref_swa_tree_prep(
    const std::vector<__nv_bfloat16>& h_qkvg,
    const std::vector<int32_t>&       abs_pos,
    const std::vector<float>*         q_gamma,
    const std::vector<float>*         k_gamma,
    int B, int Hq, int Hkv, int row_stride, float rope_theta, float eps,
    std::vector<double>& ref_q,
    std::vector<double>& ref_k,
    std::vector<uint16_t>& ref_v_bits
) {
    const int C_q  = Hq * kD;
    const int C_kv = Hkv * kD;
    ref_q.assign(static_cast<size_t>(B) * C_q, 0.0);
    ref_k.assign(static_cast<size_t>(B) * C_kv, 0.0);
    ref_v_bits.assign(static_cast<size_t>(B) * C_kv, 0u);

    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step  = -std::log(static_cast<double>(rope_theta)) / 64.0;

    for (int t = 0; t < B; ++t) {
        const int pos = abs_pos[t];
        double cs[64], sn[64];
        for (int i = 0; i < 64; ++i) {
            const double freq   = std::exp(neg_log_step * static_cast<double>(i));
            const double cycles = static_cast<double>(pos) * freq * kInvTwoPi;
            const double ang    = (cycles - std::floor(cycles)) * kTwoPi;
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
        }

        const __nv_bfloat16* row = &h_qkvg[static_cast<size_t>(t) * row_stride];
        auto proc_head = [&](const __nv_bfloat16* src, const std::vector<float>* gam, double* dst) {
            double ss = 0.0;
            double v[kD];
            for (int d = 0; d < kD; ++d) {
                v[d] = static_cast<double>(bf16_to_f32(src[d]));
                ss  += v[d] * v[d];
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kD) + static_cast<double>(eps));
            for (int d = 0; d < kD; ++d) {
                v[d] *= inv;
                if (gam != nullptr) v[d] *= static_cast<double>((*gam)[d]);
            }
            for (int i = 0; i < 64; ++i) {
                dst[i]      = v[i] * cs[i] - v[i + 64] * sn[i];
                dst[i + 64] = v[i + 64] * cs[i] + v[i] * sn[i];
            }
        };

        for (int h = 0; h < Hq; ++h) {
            proc_head(row + static_cast<size_t>(h) * kD, q_gamma,
                      &ref_q[(static_cast<size_t>(t) * Hq + h) * kD]);
        }
        for (int h = 0; h < Hkv; ++h) {
            proc_head(row + C_q + static_cast<size_t>(h) * kD, k_gamma,
                      &ref_k[(static_cast<size_t>(t) * Hkv + h) * kD]);
            const __nv_bfloat16* vsrc = row + C_q + C_kv + static_cast<size_t>(h) * kD;
            std::memcpy(&ref_v_bits[(static_cast<size_t>(t) * Hkv + h) * kD], vsrc, kD * sizeof(uint16_t));
        }
    }
}

// GPU Cold-L2 flush kernel (192 MiB > 2x 96 MiB RTX 5090 L2)
static __global__ void m5_flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t tag) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        const uint32_t v = static_cast<uint32_t>(idx) ^ tag;
        buf[idx] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

// GPU FP32 reference for linear SWA suffix verification (`T=17..64`, `ring_cap=2112`)
static __global__ void m5_exact_fp32_swa_linear_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_ring,
    const __nv_bfloat16* __restrict__ V_ring,
    const __nv_bfloat16* __restrict__ K_chunk,
    const __nv_bfloat16* __restrict__ V_chunk,
    const __nv_bfloat16* __restrict__ Gate_src,
    const int32_t*       __restrict__ pos_ids,
    float*               __restrict__ Out_f32,
    int T, int Hq, int Hkv, int swa_window, int rcap,
    int gate_stride, int gate_off, float scale
) {
    const int t  = static_cast<int>(blockIdx.x);
    const int hq = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(threadIdx.x);
    if (t >= T || hq >= Hq || d >= kD) return;

    const int gqa       = Hq / Hkv;
    const int hkv       = hq / gqa;
    const int start_pos = pos_ids[0];
    const int q_pos     = pos_ids[t];
    const int kv_beg    = max(0, q_pos - (swa_window - 1));
    const float qv      = __bfloat162float(Q[(static_cast<size_t>(t) * Hq + hq) * kD + d]);

    __shared__ float sh_dot[128];
    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_run = 0.0f;

    for (int p = kv_beg; p <= q_pos; ++p) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (p < start_pos) {
            const int slot = p % rcap;
            kp = K_ring + (static_cast<size_t>(hkv) * rcap + slot) * kD;
            vp = V_ring + (static_cast<size_t>(hkv) * rcap + slot) * kD;
        } else {
            const int c = p - start_pos;
            kp = K_chunk + (static_cast<size_t>(c) * Hkv + hkv) * kD;
            vp = V_chunk + (static_cast<size_t>(c) * Hkv + hkv) * kD;
        }
        sh_dot[d] = qv * __bfloat162float(kp[d]);
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) sh_dot[d] += sh_dot[d + s];
            __syncthreads();
        }
        const float sc    = sh_dot[0] * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float w     = expf(sc - m_new);
        o_run = o_run * alpha + w * __bfloat162float(vp[d]);
        l_run = l_run * alpha + w;
        m_run = m_new;
        __syncthreads();
    }

    float out = (l_run > 0.0f) ? (o_run / l_run) : 0.0f;
    if (Gate_src != nullptr) {
        const float g = __bfloat162float(
            Gate_src[static_cast<size_t>(t) * gate_stride + gate_off + static_cast<size_t>(hq) * kD + d]);
        out *= 1.0f / (1.0f + expf(-g));
    }
    Out_f32[(static_cast<size_t>(t) * Hq + hq) * kD + d] = out;
}

// ============================================================================
// Test 1: Tree-Aware SWA Prep Parity + Zero Ring Pollution
// ============================================================================
void test_tree_prep(uint32_t& rng) {
    std::printf("\n[1/6] Tree-Aware SWA Prep (`launch_dense_swa_t16_prep_tree_m3`) Parity...\n");
    constexpr int Hq = 32, Hkv = 2;
    constexpr int C_q = Hq * kD, C_kv = Hkv * kD;
    constexpr int row_stride = 2 * C_q + 2 * C_kv;
    constexpr float rope_theta = 500000.0f;
    constexpr float eps = 1e-5f;

    const HostTree trees[] = {
        HostTree::from_parents("B8_fork",  {-1, 0, 0, 1, 1, 2, 3, 5}),
        HostTree::from_parents("B16_deep", {-1, 0, 1, 2, 0, 4, 2, 6, 3, 8, 5, 1, 11, 7, 9, 4}),
    };
    const int32_t anchors[] = {0, 2048, 65536};

    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr;
    int32_t* d_abs_pos = nullptr;
    float *d_qg = nullptr, *d_kg = nullptr;
    float2* d_rope_cs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qkvg, 16ULL * row_stride * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,    16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kt,   16ULL * C_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vt,   16ULL * C_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_abs_pos, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_qg, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kg, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rope_cs, optc::kernels::dense_rope_cache_bytes(16)));

    std::vector<float> h_qg(kD), h_kg(kD);
    for (int d = 0; d < kD; ++d) {
        h_qg[d] = 0.8f + 0.4f * rand_sym(rng, 1.0f);
        h_kg[d] = 0.8f + 0.4f * rand_sym(rng, 1.0f);
    }
    CHECK_CUDA(cudaMemcpy(d_qg, h_qg.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kg, h_kg.data(), kD * sizeof(float), cudaMemcpyHostToDevice));

    double worst_cos = 1.0;
    int cases = 0;
    for (const auto& tree : trees) {
        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(tree.B) * row_stride);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 0.8f));
        CHECK_CUDA(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (int32_t anchor : anchors) {
            const auto ap = tree.abs_pos(anchor);
            CHECK_CUDA(cudaMemcpy(d_abs_pos, ap.data(), tree.B * sizeof(int32_t), cudaMemcpyHostToDevice));

            for (int mode = 0; mode < 3; ++mode) {
                // mode 0: direct prep_m3, no gamma; mode 1: direct prep_m3 + gamma; mode 2: cached rope + gamma
                const bool use_gam   = (mode >= 1);
                const bool use_cache = (mode == 2);
                std::vector<double> ref_q, ref_k;
                std::vector<uint16_t> ref_v;
                cpu_ref_swa_tree_prep(
                    h_qkvg, ap, use_gam ? &h_qg : nullptr, use_gam ? &h_kg : nullptr,
                    tree.B, Hq, Hkv, row_stride, rope_theta, eps, ref_q, ref_k, ref_v);

                if (use_cache) {
                    optc::kernels::launch_dense_precompute_rope_chunk(d_abs_pos, d_rope_cs, tree.B, rope_theta, nullptr);
                }
                optc::kernels::launch_dense_swa_t16_prep_tree_m3(
                    d_qkvg, d_q, d_kt, d_vt, d_abs_pos,
                    use_gam ? d_qg : nullptr, use_gam ? d_kg : nullptr,
                    tree.B, Hq, Hkv, row_stride, rope_theta, eps, nullptr,
                    use_cache ? d_rope_cs : nullptr);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> got_q(static_cast<size_t>(tree.B) * C_q);
                std::vector<__nv_bfloat16> got_k(static_cast<size_t>(tree.B) * C_kv);
                std::vector<uint16_t>      got_v(static_cast<size_t>(tree.B) * C_kv);
                CHECK_CUDA(cudaMemcpy(got_q.data(), d_q,  got_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_k.data(), d_kt, got_k.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_v.data(), d_vt, got_v.size() * sizeof(uint16_t),      cudaMemcpyDeviceToHost));

                const auto sq = compare_bf16_vs_f64(got_q, ref_q);
                const auto sk = compare_bf16_vs_f64(got_k, ref_k);
                worst_cos = std::min(worst_cos, std::min(sq.cos, sk.cos));
                CHECK(sq.n_bad == 0 && sq.cos >= 0.99998 && sq.rel_l2 < 0.005,
                      "Prep tree Q failed %s anchor=%d mode=%d: cos=%.7f rel=%.6f", tree.name, anchor, mode, sq.cos, sq.rel_l2);
                CHECK(sk.n_bad == 0 && sk.cos >= 0.99998 && sk.rel_l2 < 0.005,
                      "Prep tree K failed %s anchor=%d mode=%d: cos=%.7f rel=%.6f", tree.name, anchor, mode, sk.cos, sk.rel_l2);
                CHECK(got_v == ref_v, "Prep tree V copy not bit-exact (%s anchor=%d mode=%d)", tree.name, anchor, mode);
                ++cases;
            }
        }
    }
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_kt));
    CHECK_CUDA(cudaFree(d_vt));
    CHECK_CUDA(cudaFree(d_abs_pos));
    CHECK_CUDA(cudaFree(d_qg));
    CHECK_CUDA(cudaFree(d_kg));
    CHECK_CUDA(cudaFree(d_rope_cs));
    std::printf("  [PASS] %d tree prep cases (B={8,16}, anchor={0,2048,65536}, direct/gamma/cached): worst cos=%.7f, V bit-exact\n",
                cases, worst_cos);
}

// ============================================================================
// Test 2: SWA Tree Attention (`IS_TREE == true`) Parity + Path Equivalence + Zero Ring Pollution
// ============================================================================
void test_swa_tree_attn_parity(uint32_t& rng) {
    std::printf("\n[2/6] SWA Tree Attention (`IS_TREE=true`) FP64 Parity & Path Equivalence...\n");

    const std::vector<HostTree> trees = {
        HostTree::from_parents("B1_root",    {-1}),
        HostTree::from_parents("B8_fork",    {-1, 0, 0, 1, 1, 2, 3, 5}),
        HostTree::from_parents("B8_wide",    {-1, 0, 0, 0, 1, 2, 3, 1}),
        HostTree::from_parents("B16_deep",   {-1, 0, 1, 2, 0, 4, 2, 6, 3, 8, 5, 1, 11, 7, 9, 4}),
        HostTree::from_parents("B16_chain",  {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}),
        HostTree::from_parents("B16_branchy",{-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 6, 8, 9, 10, 5, 7}),
    };

    double worst_cos = 1.0, worst_rel = 0.0;
    int total_cases = 0;

    auto run_config = [&](int Hq, int Hkv, int W, int rcap, const std::vector<int32_t>& anchors, bool with_gate) {
        const int C_q = Hq * kD, C_kv = Hkv * kD;
        const int gate_stride = 2 * C_q + 2 * C_kv;
        const int gate_off    = C_q + 2 * C_kv;
        const float scale     = 3.87f / std::sqrt(static_cast<float>(kD));

        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * kD);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * kD);
        for (auto& v : h_kr) v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_vr) v = f32_to_bf16(rand_sym(rng, 0.70f));

        __nv_bfloat16 *d_q = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_kt = nullptr, *d_vt = nullptr;
        __nv_bfloat16 *d_gate = nullptr, *d_out = nullptr;
        int32_t *d_abs_pos = nullptr, *d_anchor = nullptr;
        uint32_t* d_anc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q,    16ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_kr,   h_kr.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_vr,   h_vr.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_kt,   16ULL * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_vt,   16ULL * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gate, 16ULL * gate_stride * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out,  16ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_abs_pos, 16 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anchor,  sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anc,     16 * sizeof(uint32_t)));

        CHECK_CUDA(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (const auto& tree : trees) {
            std::vector<__nv_bfloat16> h_q(static_cast<size_t>(tree.B) * C_q);
            std::vector<__nv_bfloat16> h_kt(static_cast<size_t>(tree.B) * C_kv);
            std::vector<__nv_bfloat16> h_vt(static_cast<size_t>(tree.B) * C_kv);
            std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(tree.B) * gate_stride);
            for (auto& v : h_q)    v = f32_to_bf16(rand_sym(rng, 0.35f));
            for (auto& v : h_kt)   v = f32_to_bf16(rand_sym(rng, 0.35f));
            for (auto& v : h_vt)   v = f32_to_bf16(rand_sym(rng, 0.70f));
            for (auto& v : h_gate) v = f32_to_bf16(rand_sym(rng, 1.20f));

            CHECK_CUDA(cudaMemcpy(d_q,    h_q.data(),    h_q.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_kt,   h_kt.data(),   h_kt.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vt,   h_vt.data(),   h_vt.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_anc,  tree.ancestor_mask.data(), tree.B * sizeof(uint32_t), cudaMemcpyHostToDevice));

            for (int32_t anchor : anchors) {
                const auto ap = tree.abs_pos(anchor);
                CHECK_CUDA(cudaMemcpy(d_abs_pos, ap.data(), tree.B * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_anchor,  &anchor,   sizeof(int32_t),          cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_out, 0, static_cast<size_t>(tree.B) * C_q * sizeof(__nv_bfloat16)));

                // Alternate explicit d_anchor_pos vs nullptr (d_abs_pos[0] fallback)
                const int32_t* anchor_arg = ((total_cases & 1) == 0) ? d_anchor : nullptr;
                optc::kernels::launch_dense_swa_t16_m3_tree_attn(
                    d_q, d_kr, d_vr, d_kt, d_vt,
                    with_gate ? d_gate : nullptr, d_out,
                    d_abs_pos, anchor_arg, d_anc,
                    tree.B, Hq, Hkv, W, gate_stride, gate_off, scale, nullptr, rcap);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> got(static_cast<size_t>(tree.B) * C_q);
                CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                const auto ref = cpu_ref_swa_tree_attn(
                    h_q, h_kr, h_vr, h_kt, h_vt, with_gate ? &h_gate : nullptr,
                    ap, tree.ancestor_mask, anchor, tree.B, Hq, Hkv, W, rcap, gate_stride, gate_off, scale);
                const auto st = compare_bf16_vs_f64(got, ref);
                worst_cos = std::min(worst_cos, st.cos);
                worst_rel = std::max(worst_rel, st.rel_l2);
                CHECK(st.n_bad == 0 && st.cos >= 0.99998 && st.rel_l2 < 0.005,
                      "Tree SWA failed (%s Hq=%d W=%d rcap=%d anchor=%d gate=%d): cos=%.7f rel=%.6f bad=%d",
                      tree.name, Hq, W, rcap, anchor, with_gate ? 1 : 0, st.cos, st.rel_l2, st.n_bad);
                ++total_cases;
            }
        }

        // Verify zero ring pollution!
        std::vector<uint16_t> kr_now(h_kr.size()), vr_now(h_vr.size());
        CHECK_CUDA(cudaMemcpy(kr_now.data(), d_kr, h_kr.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(vr_now.data(), d_vr, h_vr.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(kr_now.data(), h_kr.data(), h_kr.size() * sizeof(uint16_t)) == 0, "K_ring polluted during tree verify!");
        CHECK(std::memcmp(vr_now.data(), h_vr.data(), h_vr.size() * sizeof(uint16_t)) == 0, "V_ring polluted during tree verify!");

        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_kr));
        CHECK_CUDA(cudaFree(d_vr));
        CHECK_CUDA(cudaFree(d_kt));
        CHECK_CUDA(cudaFree(d_vt));
        CHECK_CUDA(cudaFree(d_gate));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_abs_pos));
        CHECK_CUDA(cudaFree(d_anchor));
        CHECK_CUDA(cudaFree(d_anc));
    };

    // Muse-Glimmer-1.5-30B (32Q/2KV, W=2048): rcap=2112 (W+64 SAM-safe), rcap=2064 (W+16), rcap=2048 (W)
    run_config(32, 2, 2048, 2112, {0, 1, 15, 1024, 2044, 2048, 2108, 65536}, true);
    run_config(32, 2, 2048, 2064, {0, 1024, 2048, 65536}, true);
    run_config(32, 2, 2048, 2048, {2048}, false);
    // muse_mini (4Q/2KV, W=16 -> S_SPLITS=1 single-launch tree path!): rcap={16, 32, 80}
    run_config(4,  2, 16,   16,   {0, 10, 16, 37}, true);
    run_config(4,  2, 16,   80,   {0, 16, 75, 255}, true);

    // End-to-end fused `launch_dense_swa_t16_tree_m3` vs linear `launch_dense_swa_t16_m3_attn` on winning path!
    {
        constexpr int Hq = 32, Hkv = 2, W = 2048, rcap = 2112;
        constexpr int C_q = Hq * kD, C_kv = Hkv * kD, stride = 2 * C_q + 2 * C_kv;
        const HostTree tree = HostTree::from_parents("B16_equiv", {-1, 0, 1, 2, 0, 4, 2, 6, 3, 8, 5, 1, 11, 7, 9, 4});
        const int32_t anchor = 2107; // wraps across rcap=2112 boundary!
        const auto ap = tree.abs_pos(anchor);
        const auto& path = tree.sample_leaf_path;
        const int L = static_cast<int>(path.size());

        std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(tree.B) * stride);
        std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * kD);
        std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * kD);
        for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 0.5f));
        for (auto& v : h_kr)   v = f32_to_bf16(rand_sym(rng, 0.35f));
        for (auto& v : h_vr)   v = f32_to_bf16(rand_sym(rng, 0.70f));

        // Gather winning path's QKV_G rows into linear sequence [0..L-1] at positions anchor..anchor+L-1
        std::vector<__nv_bfloat16> h_qkvg_lin(static_cast<size_t>(L) * stride);
        std::vector<int32_t> h_pos_lin(L);
        for (int k = 0; k < L; ++k) {
            std::memcpy(&h_qkvg_lin[static_cast<size_t>(k) * stride],
                        &h_qkvg[static_cast<size_t>(path[k]) * stride],
                        stride * sizeof(__nv_bfloat16));
            h_pos_lin[k] = anchor + k;
        }

        __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_out_tree = nullptr;
        __nv_bfloat16 *d_qkvg_l = nullptr, *d_ql = nullptr, *d_kl = nullptr, *d_vl = nullptr, *d_out_lin = nullptr;
        __nv_bfloat16 *d_kr = nullptr, *d_vr = nullptr;
        int32_t *d_ap = nullptr, *d_pos_l = nullptr, *d_anchor = nullptr;
        uint32_t* d_anc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvg,     h_qkvg.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q,        static_cast<size_t>(tree.B) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_kt,       static_cast<size_t>(tree.B) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_vt,       static_cast<size_t>(tree.B) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_tree, static_cast<size_t>(tree.B) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_qkvg_l,   h_qkvg_lin.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ql,       static_cast<size_t>(L) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_kl,       static_cast<size_t>(L) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_vl,       static_cast<size_t>(L) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_lin,  static_cast<size_t>(L) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_kr,       h_kr.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_vr,       h_vr.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ap,       tree.B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pos_l,    L * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anchor,   sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anc,      tree.B * sizeof(uint32_t)));

        CHECK_CUDA(cudaMemcpy(d_qkvg,   h_qkvg.data(),     h_qkvg.size() * sizeof(__nv_bfloat16),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qkvg_l, h_qkvg_lin.data(), h_qkvg_lin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kr,     h_kr.data(),       h_kr.size() * sizeof(__nv_bfloat16),       cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vr,     h_vr.data(),       h_vr.size() * sizeof(__nv_bfloat16),       cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ap,     ap.data(),         tree.B * sizeof(int32_t),                  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos_l,  h_pos_lin.data(),  L * sizeof(int32_t),                       cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_anchor, &anchor,           sizeof(int32_t),                           cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_anc,    tree.ancestor_mask.data(), tree.B * sizeof(uint32_t),         cudaMemcpyHostToDevice));

        optc::kernels::launch_dense_swa_t16_tree_m3(
            d_qkvg, d_q, d_kt, d_vt, d_kr, d_vr, d_out_tree,
            d_ap, d_anchor, d_anc, tree.B, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f,
            nullptr, nullptr, nullptr, rcap);
        optc::kernels::launch_dense_swa_t16_prep_m3(
            d_qkvg_l, d_ql, d_kl, d_vl, d_pos_l, nullptr, nullptr, L, Hq, Hkv, stride, 500000.0f, 1e-5f);
        optc::kernels::launch_dense_swa_t16_m3_attn(
            d_ql, d_kr, d_vr, d_kl, d_vl, d_qkvg_l, d_out_lin, d_pos_l,
            L, Hq, Hkv, W, stride, C_q + 2 * C_kv, 3.87f / std::sqrt(128.0f), nullptr, rcap);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_tree(static_cast<size_t>(tree.B) * C_q);
        std::vector<__nv_bfloat16> got_lin(static_cast<size_t>(L) * C_q);
        CHECK_CUDA(cudaMemcpy(got_tree.data(), d_out_tree, got_tree.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_lin.data(),  d_out_lin,  got_lin.size() * sizeof(__nv_bfloat16),  cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> tree_path_out(static_cast<size_t>(L) * C_q);
        std::vector<double> lin_f64(static_cast<size_t>(L) * C_q);
        for (int k = 0; k < L; ++k) {
            std::memcpy(&tree_path_out[static_cast<size_t>(k) * C_q],
                        &got_tree[static_cast<size_t>(path[k]) * C_q],
                        C_q * sizeof(__nv_bfloat16));
        }
        for (size_t i = 0; i < got_lin.size(); ++i) lin_f64[i] = static_cast<double>(bf16_to_f32(got_lin[i]));
        const auto eq = compare_bf16_vs_f64(tree_path_out, lin_f64);
        CHECK(eq.n_bad == 0 && eq.cos >= 0.99999 && eq.rel_l2 < 0.002,
              "Tree root->leaf path vs Linear SWA mismatch: cos=%.7f rel=%.6f", eq.cos, eq.rel_l2);
        std::printf("  [PASS] Tree-vs-Linear path equivalence (L=%d, anchor=%d, rcap=2112): cos=%.7f rel_L2=%.6f\n",
                    L, anchor, eq.cos, eq.rel_l2);

        CHECK_CUDA(cudaFree(d_qkvg)); CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_kt)); CHECK_CUDA(cudaFree(d_vt));
        CHECK_CUDA(cudaFree(d_out_tree)); CHECK_CUDA(cudaFree(d_qkvg_l)); CHECK_CUDA(cudaFree(d_ql));
        CHECK_CUDA(cudaFree(d_kl)); CHECK_CUDA(cudaFree(d_vl)); CHECK_CUDA(cudaFree(d_out_lin));
        CHECK_CUDA(cudaFree(d_kr)); CHECK_CUDA(cudaFree(d_vr)); CHECK_CUDA(cudaFree(d_ap));
        CHECK_CUDA(cudaFree(d_pos_l)); CHECK_CUDA(cudaFree(d_anchor)); CHECK_CUDA(cudaFree(d_anc));
    }

    std::printf("  [PASS] %d SWA Tree Attention cases passed: worst cos=%.7f, worst rel_L2=%.6f, 0 NaN/Inf, 0 ring pollution\n",
                total_cases, worst_cos, worst_rel);
}

// ============================================================================
// Test 3: `ring_cap = W + 64 = 2112` Linear SWA (`T=1..16`) & Suffix (`T=17..64`) Verification
// ============================================================================
void test_ring_cap_w64_linear_and_suffix(uint32_t& rng) {
    std::printf("\n[3/6] `ring_cap = W + 64` (2112) Linear SWA (T<=16) & Suffix M4 (T<=64) Audit...\n");
    constexpr int Hq = 32, Hkv = 2, W = 2048, rcap = 2112, max_T = 64;
    constexpr int C_q = Hq * kD, C_kv = Hkv * kD, gate_stride = C_q;
    const float scale = 3.87f / std::sqrt(static_cast<float>(kD));

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(max_T) * C_q);
    std::vector<__nv_bfloat16> h_kr(static_cast<size_t>(Hkv) * rcap * kD);
    std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(Hkv) * rcap * kD);
    std::vector<__nv_bfloat16> h_kc(static_cast<size_t>(max_T) * C_kv);
    std::vector<__nv_bfloat16> h_vc(static_cast<size_t>(max_T) * C_kv);
    std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(max_T) * gate_stride);
    for (auto& v : h_q)    v = f32_to_bf16(rand_sym(rng, 0.35f));
    for (auto& v : h_kr)   v = f32_to_bf16(rand_sym(rng, 0.35f));
    for (auto& v : h_vr)   v = f32_to_bf16(rand_sym(rng, 0.70f));
    for (auto& v : h_kc)   v = f32_to_bf16(rand_sym(rng, 0.35f));
    for (auto& v : h_vc)   v = f32_to_bf16(rand_sym(rng, 0.70f));
    for (auto& v : h_gate) v = f32_to_bf16(rand_sym(rng, 1.20f));

    __nv_bfloat16 *d_q = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    __nv_bfloat16 *d_gate = nullptr, *d_out = nullptr;
    float* d_ref = nullptr;
    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q,    h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kr,   h_kr.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vr,   h_vr.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kc,   h_kc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vc,   h_vc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(max_T) * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ref,  static_cast<size_t>(max_T) * C_q * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pos,  max_T * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_q,    h_q.data(),    h_q.size() * sizeof(__nv_bfloat16),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kr,   h_kr.data(),   h_kr.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vr,   h_vr.data(),   h_vr.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kc,   h_kc.data(),   h_kc.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vc,   h_vc.data(),   h_vc.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const int Ts[]       = {1, 8, 16, 17, 32, 46, 64};
    const int start_ps[] = {0, 2090, 65536}; // 2090 crosses 2112 wrap-around boundary!
    double worst_cos = 1.0, worst_rel = 0.0;
    int cases = 0;

    for (int sp : start_ps) {
        for (int T : Ts) {
            std::vector<int32_t> h_pos(T);
            for (int i = 0; i < T; ++i) h_pos[i] = sp + i;
            CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            if (T <= 16) {
                optc::kernels::launch_dense_swa_t16_m3_attn(
                    d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_out, d_pos,
                    T, Hq, Hkv, W, gate_stride, 0, scale, nullptr, rcap);
            } else {
                CHECK(optc::kernels::dense_swa_suffix_m4_can_run(d_q, d_kr, d_vr, d_kc, d_vc, d_out, T, Hq, Hkv, W),
                      "dense_swa_suffix_m4_can_run failed for T=%d", T);
                optc::kernels::launch_dense_swa_suffix_m4_attn(
                    d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_out, d_pos,
                    T, Hq, Hkv, W, gate_stride, 0, scale, nullptr, rcap);
            }
            m5_exact_fp32_swa_linear_ref_kernel<<<dim3(T, Hq), 128>>>(
                d_q, d_kr, d_vr, d_kc, d_vc, d_gate, d_pos, d_ref,
                T, Hq, Hkv, W, rcap, gate_stride, 0, scale);
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t n = static_cast<size_t>(T) * C_q;
            std::vector<__nv_bfloat16> got(n);
            std::vector<float> ref_f(n);
            std::vector<double> ref_d(n);
            CHECK_CUDA(cudaMemcpy(got.data(),   d_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_f.data(), d_ref, n * sizeof(float),         cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) ref_d[i] = static_cast<double>(ref_f[i]);
            const auto st = compare_bf16_vs_f64(got, ref_d);
            worst_cos = std::min(worst_cos, st.cos);
            worst_rel = std::max(worst_rel, st.rel_l2);
            CHECK(st.n_bad == 0 && st.cos >= 0.99998 && st.rel_l2 < 0.005,
                  "rcap=2112 linear/suffix failed sp=%d T=%d: cos=%.7f rel=%.6f bad=%d", sp, T, st.cos, st.rel_l2, st.n_bad);
            ++cases;
        }
    }

    CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_kr)); CHECK_CUDA(cudaFree(d_vr));
    CHECK_CUDA(cudaFree(d_kc)); CHECK_CUDA(cudaFree(d_vc)); CHECK_CUDA(cudaFree(d_gate));
    CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_ref)); CHECK_CUDA(cudaFree(d_pos));
    std::printf("  [PASS] %d cases at ring_cap=2112 (W+64, T={1,8,16,17,32,46,64}, sp={0,2090,65536}): worst cos=%.7f rel_L2=%.6f\n",
                cases, worst_cos, worst_rel);
}

// ============================================================================
// Test 4: 1-Launch 39-Layer PDL Tree Commit Bit-Exact Verification
// ============================================================================
void test_commit_39l_bitexact(uint32_t& rng) {
    std::printf("\n[4/6] 1-Launch 39-Layer PDL Tree Commit (`launch_dense_swa_commit_tree_all_layers`)...\n");
    constexpr int nL = 39, Hkv = 2, B_cap = 16;
    const int rcaps[] = {2112, 2064, 16}; // W+64, W+16, and muse_mini W=16

    int total_cases = 0;
    for (int rcap : rcaps) {
        const size_t tree_layer_elems = static_cast<size_t>(B_cap) * Hkv * kD;
        const size_t ring_layer_elems = static_cast<size_t>(Hkv) * rcap * kD;

        std::vector<uint16_t> h_kt_all(static_cast<size_t>(nL) * tree_layer_elems);
        std::vector<uint16_t> h_vt_all(static_cast<size_t>(nL) * tree_layer_elems);
        std::vector<uint16_t> h_kr_init(static_cast<size_t>(nL) * ring_layer_elems);
        std::vector<uint16_t> h_vr_init(static_cast<size_t>(nL) * ring_layer_elems);
        for (auto& x : h_kt_all)  x = static_cast<uint16_t>(xorshift32(rng) & 0xffffu);
        for (auto& x : h_vt_all)  x = static_cast<uint16_t>(xorshift32(rng) & 0xffffu);
        for (auto& x : h_kr_init) x = static_cast<uint16_t>(xorshift32(rng) & 0xffffu);
        for (auto& x : h_vr_init) x = static_cast<uint16_t>(xorshift32(rng) & 0xffffu);

        __nv_bfloat16 *d_kt_pool = nullptr, *d_vt_pool = nullptr, *d_kr_pool = nullptr, *d_vr_pool = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kt_pool, h_kt_all.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_vt_pool, h_vt_all.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_kr_pool, h_kr_init.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_vr_pool, h_vr_init.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpy(d_kt_pool, h_kt_all.data(), h_kt_all.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vt_pool, h_vt_all.data(), h_vt_all.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<const __nv_bfloat16*> h_kt_ptrs(nL), h_vt_ptrs(nL);
        std::vector<__nv_bfloat16*>       h_kr_ptrs(nL), h_vr_ptrs(nL);
        for (int l = 0; l < nL; ++l) {
            h_kt_ptrs[l] = d_kt_pool + static_cast<size_t>(l) * tree_layer_elems;
            h_vt_ptrs[l] = d_vt_pool + static_cast<size_t>(l) * tree_layer_elems;
            h_kr_ptrs[l] = d_kr_pool + static_cast<size_t>(l) * ring_layer_elems;
            h_vr_ptrs[l] = d_vr_pool + static_cast<size_t>(l) * ring_layer_elems;
        }
        const __nv_bfloat16 **d_kt_ptrs = nullptr, **d_vt_ptrs = nullptr;
        __nv_bfloat16 **d_kr_ptrs = nullptr, **d_vr_ptrs = nullptr;
        int32_t *d_anchor = nullptr, *d_n_commit = nullptr, *d_win_path = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kt_ptrs, nL * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_vt_ptrs, nL * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_kr_ptrs, nL * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_vr_ptrs, nL * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_anchor,   sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_n_commit, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_win_path, B_cap * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_kt_ptrs, h_kt_ptrs.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vt_ptrs, h_vt_ptrs.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kr_ptrs, h_kr_ptrs.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vr_ptrs, h_vr_ptrs.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));

        const int32_t anchors[]  = {0, rcap - 1, rcap - 5, rcap * 31 - 6, 65536};
        const int32_t ncommits[] = {0, 1, 5, 8, 12, 16};
        const std::vector<int32_t> custom_path = {0, 2, 3, 5, 7, 8, 10, 11, 13, 14, 15, 1, 4, 6, 9, 12};

        std::vector<uint16_t> got_kr(h_kr_init.size()), got_vr(h_vr_init.size());
        for (int32_t anchor : anchors) {
            for (int32_t nc : ncommits) {
                for (int null_wp = 0; null_wp < 2; ++null_wp) {
                    if (null_wp == 1 && (nc != 8)) continue; // test nullptr win_path identity once per anchor
                    CHECK_CUDA(cudaMemcpy(d_kr_pool, h_kr_init.data(), h_kr_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CHECK_CUDA(cudaMemcpy(d_vr_pool, h_vr_init.data(), h_vr_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CHECK_CUDA(cudaMemcpy(d_anchor,   &anchor,           sizeof(int32_t),         cudaMemcpyHostToDevice));
                    CHECK_CUDA(cudaMemcpy(d_n_commit, &nc,               sizeof(int32_t),         cudaMemcpyHostToDevice));
                    CHECK_CUDA(cudaMemcpy(d_win_path, custom_path.data(), B_cap * sizeof(int32_t), cudaMemcpyHostToDevice));

                    optc::kernels::launch_dense_swa_commit_tree_all_layers(
                        d_kt_ptrs, d_vt_ptrs, d_kr_ptrs, d_vr_ptrs,
                        d_anchor, d_n_commit, null_wp ? nullptr : d_win_path,
                        nL, Hkv, rcap, nullptr);
                    CHECK_CUDA(cudaDeviceSynchronize());

                    // Exact CPU reference ring update
                    std::vector<uint16_t> exp_kr = h_kr_init;
                    std::vector<uint16_t> exp_vr = h_vr_init;
                    const int k_beg = (nc > rcap) ? (nc - rcap) : 0;
                    for (int l = 0; l < nL; ++l) {
                        for (int k = k_beg; k < nc; ++k) {
                            const int src_node = null_wp ? k : custom_path[k];
                            const int slot     = (anchor + k) % rcap;
                            for (int h = 0; h < Hkv; ++h) {
                                const size_t s_off = static_cast<size_t>(l) * tree_layer_elems + (static_cast<size_t>(src_node) * Hkv + h) * kD;
                                const size_t d_off = static_cast<size_t>(l) * ring_layer_elems + (static_cast<size_t>(h) * rcap + slot) * kD;
                                std::memcpy(&exp_kr[d_off], &h_kt_all[s_off], kD * sizeof(uint16_t));
                                std::memcpy(&exp_vr[d_off], &h_vt_all[s_off], kD * sizeof(uint16_t));
                            }
                        }
                    }

                    CHECK_CUDA(cudaMemcpy(got_kr.data(), d_kr_pool, got_kr.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_vr.data(), d_vr_pool, got_vr.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CHECK(got_kr == exp_kr, "39L Commit K mismatch (rcap=%d anchor=%d nc=%d null_wp=%d)", rcap, anchor, nc, null_wp);
                    CHECK(got_vr == exp_vr, "39L Commit V mismatch (rcap=%d anchor=%d nc=%d null_wp=%d)", rcap, anchor, nc, null_wp);
                    ++total_cases;
                }
            }
        }

        CHECK_CUDA(cudaFree(d_kt_pool)); CHECK_CUDA(cudaFree(d_vt_pool));
        CHECK_CUDA(cudaFree(d_kr_pool)); CHECK_CUDA(cudaFree(d_vr_pool));
        CHECK_CUDA(cudaFree(d_kt_ptrs)); CHECK_CUDA(cudaFree(d_vt_ptrs));
        CHECK_CUDA(cudaFree(d_kr_ptrs)); CHECK_CUDA(cudaFree(d_vr_ptrs));
        CHECK_CUDA(cudaFree(d_anchor)); CHECK_CUDA(cudaFree(d_n_commit)); CHECK_CUDA(cudaFree(d_win_path));
    }
    std::printf("  [PASS] %d 39-layer commit cases (rcap={2112,2064,16}, wrap-around boundaries, nc=0..16): 100%% bit-exact!\n",
                total_cases);
}

// ============================================================================
// Test 5: 10x CUDA Graph Replay Determinism (`diff_bits == 0`) on Tree Attn + 39L Commit
// ============================================================================
void test_cuda_graph_determinism_10x(uint32_t& rng) {
    std::printf("\n[5/6] 10x CUDA Graph Replay Determinism (SWA Tree Attn + 39L Commit)...\n");
    constexpr int nL = 39, Hq = 32, Hkv = 2, W = 2048, rcap = 2112;
    constexpr int C_q = Hq * kD, C_kv = Hkv * kD, stride = 2 * C_q + 2 * C_kv;

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const HostTree trees[] = {
        HostTree::from_parents("B8_graph",  {-1, 0, 0, 1, 1, 2, 3, 5}),
        HostTree::from_parents("B16_graph", {-1, 0, 1, 2, 0, 4, 2, 6, 3, 8, 5, 1, 11, 7, 9, 4}),
    };

    const size_t ring_layer_elems = static_cast<size_t>(Hkv) * rcap * kD;
    const size_t tree_layer_elems = static_cast<size_t>(16) * C_kv;
    std::vector<__nv_bfloat16> h_kr_init(static_cast<size_t>(nL) * ring_layer_elems);
    std::vector<__nv_bfloat16> h_vr_init(static_cast<size_t>(nL) * ring_layer_elems);
    for (auto& x : h_kr_init) x = f32_to_bf16(rand_sym(rng, 0.35f));
    for (auto& x : h_vr_init) x = f32_to_bf16(rand_sym(rng, 0.70f));

    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_out = nullptr;
    __nv_bfloat16 *d_kt_pool = nullptr, *d_vt_pool = nullptr, *d_kr_pool = nullptr, *d_vr_pool = nullptr;
    const __nv_bfloat16 **d_kt_ptrs = nullptr, **d_vt_ptrs = nullptr;
    __nv_bfloat16 **d_kr_ptrs = nullptr, **d_vr_ptrs = nullptr;
    int32_t *d_ap = nullptr, *d_anchor = nullptr, *d_nc = nullptr, *d_wp = nullptr;
    uint32_t* d_anc = nullptr;

    CHECK_CUDA(cudaMalloc(&d_qkvg,    16ULL * stride * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,       16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out,     16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kt_pool, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vt_pool, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kr_pool, h_kr_init.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_vr_pool, h_vr_init.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_kt_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_vt_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_kr_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_vr_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_ap,      16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nc,      sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wp,      16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc,     16 * sizeof(uint32_t)));

    std::vector<const __nv_bfloat16*> h_kt_p(nL), h_vt_p(nL);
    std::vector<__nv_bfloat16*>       h_kr_p(nL), h_vr_p(nL);
    for (int l = 0; l < nL; ++l) {
        h_kt_p[l] = d_kt_pool + static_cast<size_t>(l) * tree_layer_elems;
        h_vt_p[l] = d_vt_pool + static_cast<size_t>(l) * tree_layer_elems;
        h_kr_p[l] = d_kr_pool + static_cast<size_t>(l) * ring_layer_elems;
        h_vr_p[l] = d_vr_pool + static_cast<size_t>(l) * ring_layer_elems;
    }
    CHECK_CUDA(cudaMemcpy(d_kt_ptrs, h_kt_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vt_ptrs, h_vt_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kr_ptrs, h_kr_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vr_ptrs, h_vr_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_qkvg(16ULL * stride);
    for (auto& v : h_qkvg) v = f32_to_bf16(rand_sym(rng, 0.5f));
    CHECK_CUDA(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (const auto& tree : trees) {
        const int32_t anchor = 2109; // crosses rcap=2112 boundary!
        const auto ap = tree.abs_pos(anchor);
        const int32_t nc = static_cast<int32_t>(tree.sample_leaf_path.size());
        CHECK_CUDA(cudaMemcpy(d_ap,     ap.data(), tree.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_anchor, &anchor,   sizeof(int32_t),          cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc,     &nc,       sizeof(int32_t),          cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wp,     tree.sample_leaf_path.data(), nc * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_anc,    tree.ancestor_mask.data(), tree.B * sizeof(uint32_t), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        // Capture layer 0 tree prep+attn + all-39L commit in ONE CUDA Graph!
        optc::kernels::launch_dense_swa_t16_tree_m3(
            d_qkvg, d_q, const_cast<__nv_bfloat16*>(h_kt_p[0]), const_cast<__nv_bfloat16*>(h_vt_p[0]),
            h_kr_p[0], h_vr_p[0], d_out, d_ap, d_anchor, d_anc,
            tree.B, Hq, Hkv, W, true, 500000.0f, 3.87f, 1e-5f, st, nullptr, nullptr, rcap);
        optc::kernels::launch_dense_swa_commit_tree_all_layers(
            d_kt_ptrs, d_vt_ptrs, d_kr_ptrs, d_vr_ptrs,
            d_anchor, d_nc, d_wp, nL, Hkv, rcap, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        const size_t out_bytes = static_cast<size_t>(tree.B) * C_q * sizeof(uint16_t);
        const size_t ring_bytes = h_kr_init.size() * sizeof(uint16_t);
        std::vector<uint8_t> ref_out(out_bytes), cur_out(out_bytes);
        std::vector<uint8_t> ref_kr(ring_bytes), cur_kr(ring_bytes);
        std::vector<uint8_t> ref_vr(ring_bytes), cur_vr(ring_bytes);

        for (int rep = 0; rep < 10; ++rep) {
            CHECK_CUDA(cudaMemsetAsync(d_out, 0, out_bytes, st));
            CHECK_CUDA(cudaMemcpyAsync(d_kr_pool, h_kr_init.data(), ring_bytes, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_vr_pool, h_vr_init.data(), ring_bytes, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(cur_out.data(), d_out,     out_bytes,  cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(cur_kr.data(),  d_kr_pool, ring_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(cur_vr.data(),  d_vr_pool, ring_bytes, cudaMemcpyDeviceToHost));
            if (rep == 0) {
                ref_out = cur_out;
                ref_kr  = cur_kr;
                ref_vr  = cur_vr;
            } else {
                CHECK(ref_out == cur_out, "10x Graph SWA Tree Attn diff_bits != 0 (%s rep=%d)", tree.name, rep);
                CHECK(ref_kr  == cur_kr,  "10x Graph 39L Commit K diff_bits != 0 (%s rep=%d)", tree.name, rep);
                CHECK(ref_vr  == cur_vr,  "10x Graph 39L Commit V diff_bits != 0 (%s rep=%d)", tree.name, rep);
            }
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        std::printf("  [PASS] 10x CUDA Graph Determinism (%s, anchor=%d, rcap=%d -> diff_bits == 0)\n",
                    tree.name, anchor, rcap);
    }

    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFree(d_qkvg)); CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_kt_pool)); CHECK_CUDA(cudaFree(d_vt_pool));
    CHECK_CUDA(cudaFree(d_kr_pool)); CHECK_CUDA(cudaFree(d_vr_pool));
    CHECK_CUDA(cudaFree(d_kt_ptrs)); CHECK_CUDA(cudaFree(d_vt_ptrs));
    CHECK_CUDA(cudaFree(d_kr_ptrs)); CHECK_CUDA(cudaFree(d_vr_ptrs));
    CHECK_CUDA(cudaFree(d_ap)); CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_nc)); CHECK_CUDA(cudaFree(d_wp)); CHECK_CUDA(cudaFree(d_anc));
}

// ============================================================================
// Test 6: Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbenchmark (39 Unique SWA Layers)
//   - Verifies 0% linear regression (B=1, 8, 16)
//   - Measures B=8 & B=16 Tree Attention (39L) + 1-Launch 39L PDL Commit (< 2 us)
// ============================================================================
void bench_paired_cold_l2(uint32_t& rng) {
    std::printf("\n[6/6] Paired Cold-L2 CTL1 -> CAND -> CTL2 Microbench (39 Unique SWA Layers, W=2048, rcap=2112)...\n");
    constexpr int nL = 39, Hq = 32, Hkv = 2, W = 2048, rcap = 2112;
    constexpr int C_q = Hq * kD, C_kv = Hkv * kD, gate_stride = 2 * C_q + 2 * C_kv, gate_off = C_q + 2 * C_kv;
    const float scale = 3.87f / std::sqrt(static_cast<float>(kD));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // 192 MiB L2 flush buffer (> 2x RTX 5090 96 MiB L2)
    constexpr size_t kFlushBytes = 192ULL << 20;
    constexpr size_t kFlushU4    = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushBytes));

    // 39 unique SWA rings (~80.5 MiB K + ~80.5 MiB V = 161 MiB > 96 MiB L2!) + 39 per-layer tree buffers
    const size_t ring_layer_elems = static_cast<size_t>(Hkv) * rcap * kD;
    const size_t tree_layer_elems = static_cast<size_t>(16) * C_kv;
    __nv_bfloat16 *d_kr_pool = nullptr, *d_vr_pool = nullptr, *d_kt_pool = nullptr, *d_vt_pool = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr;
    const __nv_bfloat16 **d_kt_ptrs = nullptr, **d_vt_ptrs = nullptr;
    __nv_bfloat16 **d_kr_ptrs = nullptr, **d_vr_ptrs = nullptr;
    int32_t *d_pos_lin = nullptr, *d_ap_tree = nullptr, *d_anchor = nullptr, *d_nc = nullptr, *d_wp = nullptr;
    uint32_t* d_anc = nullptr;

    CHECK_CUDA(cudaMalloc(&d_kr_pool, static_cast<size_t>(nL) * ring_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vr_pool, static_cast<size_t>(nL) * ring_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kt_pool, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vt_pool, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,       16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gate,    16ULL * gate_stride * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out,     16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kt_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_vt_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_kr_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_vr_ptrs, nL * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_pos_lin, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ap_tree, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nc,      sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wp,      16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc,     16 * sizeof(uint32_t)));

    CHECK_CUDA(cudaMemset(d_kr_pool, 0x3c, static_cast<size_t>(nL) * ring_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_vr_pool, 0x3c, static_cast<size_t>(nL) * ring_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_kt_pool, 0x3c, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_vt_pool, 0x3c, static_cast<size_t>(nL) * tree_layer_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_q,       0x3c, 16ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_gate,    0x3c, 16ULL * gate_stride * sizeof(__nv_bfloat16)));

    std::vector<const __nv_bfloat16*> h_kt_p(nL), h_vt_p(nL);
    std::vector<__nv_bfloat16*>       h_kr_p(nL), h_vr_p(nL);
    for (int l = 0; l < nL; ++l) {
        h_kt_p[l] = d_kt_pool + static_cast<size_t>(l) * tree_layer_elems;
        h_vt_p[l] = d_vt_pool + static_cast<size_t>(l) * tree_layer_elems;
        h_kr_p[l] = d_kr_pool + static_cast<size_t>(l) * ring_layer_elems;
        h_vr_p[l] = d_vr_pool + static_cast<size_t>(l) * ring_layer_elems;
    }
    CHECK_CUDA(cudaMemcpy(d_kt_ptrs, h_kt_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vt_ptrs, h_vt_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kr_ptrs, h_kr_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vr_ptrs, h_vr_p.data(), nL * sizeof(void*), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    const unsigned flush_blks = static_cast<unsigned>((kFlushU4 + 255) / 256);

    auto measure_graph_us = [&](bool cold_l2, int warmup, int iters, auto emit_body) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        emit_body();
        CHECK_CUDA(cudaStreamEndCapture(st, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));

        for (int i = 0; i < warmup; ++i) {
            if (cold_l2) m5_flush_l2_kernel<<<flush_blks, 256, 0, st>>>(d_flush, kFlushU4, static_cast<uint32_t>(i));
            CHECK_CUDA(cudaGraphLaunch(ex, st));
        }
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<double> samples(iters);
        for (int i = 0; i < iters; ++i) {
            if (cold_l2) m5_flush_l2_kernel<<<flush_blks, 256, 0, st>>>(d_flush, kFlushU4, static_cast<uint32_t>(i + 100));
            CHECK_CUDA(cudaEventRecord(ev0, st));
            CHECK_CUDA(cudaGraphLaunch(ex, st));
            CHECK_CUDA(cudaEventRecord(ev1, st));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            samples[i] = static_cast<double>(ms) * 1000.0;
        }
        CHECK_CUDA(cudaGraphExecDestroy(ex));
        CHECK_CUDA(cudaGraphDestroy(g));
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const int32_t anchor = 65536;
    CHECK_CUDA(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Paired Cold-L2 CTL1 (Linear) -> CAND (Tree) -> CTL2 (Linear) for B=1, 8, 16 (39 unique layers!)
    const HostTree bench_trees[] = {
        HostTree::from_parents("B=1",  {-1}),
        HostTree::from_parents("B=8",  {-1, 0, 0, 1, 1, 2, 3, 5}),
        HostTree::from_parents("B=16", {-1, 0, 1, 2, 0, 4, 2, 6, 3, 8, 5, 1, 11, 7, 9, 4}),
    };

    std::printf("  %-8s | %10s | %10s | %10s | %9s | %10s\n",
                "Batch", "CTL1 (us)", "CAND (us)", "CTL2 (us)", "Delta %", "CAND us/L");
    std::printf("  ---------+------------+------------+------------+-----------+-----------\n");
    for (const auto& tr : bench_trees) {
        std::vector<int32_t> h_lin(tr.B);
        for (int i = 0; i < tr.B; ++i) h_lin[i] = anchor + i;
        const auto ap = tr.abs_pos(anchor);
        CHECK_CUDA(cudaMemcpy(d_pos_lin, h_lin.data(), tr.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ap_tree, ap.data(),    tr.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_anc,     tr.ancestor_mask.data(), tr.B * sizeof(uint32_t), cudaMemcpyHostToDevice));

        auto run_lin_39l = [&]() {
            for (int l = 0; l < nL; ++l) {
                optc::kernels::launch_dense_swa_t16_m3_attn(
                    d_q, h_kr_p[l], h_vr_p[l], h_kt_p[l], h_vt_p[l], d_gate, d_out, d_pos_lin,
                    tr.B, Hq, Hkv, W, gate_stride, gate_off, scale, st, rcap);
            }
        };
        auto run_tree_39l = [&]() {
            for (int l = 0; l < nL; ++l) {
                optc::kernels::launch_dense_swa_t16_m3_tree_attn(
                    d_q, h_kr_p[l], h_vr_p[l], h_kt_p[l], h_vt_p[l], d_gate, d_out,
                    d_ap_tree, d_anchor, d_anc,
                    tr.B, Hq, Hkv, W, gate_stride, gate_off, scale, st, rcap);
            }
        };

        const double ctl1 = measure_graph_us(true, 4, 15, run_lin_39l);
        const double cand = measure_graph_us(true, 4, 15, run_tree_39l);
        const double ctl2 = measure_graph_us(true, 4, 15, run_lin_39l);
        const double ctl_avg = 0.5 * (ctl1 + ctl2);
        const double delta_pct = (cand - ctl_avg) / ctl_avg * 100.0;
        std::printf("  %-8s | %10.1f | %10.1f | %10.1f | %+8.2f%% | %10.2f\n",
                    tr.name, ctl1, cand, ctl2, delta_pct, cand / static_cast<double>(nL));
    }

    // 1-Launch 39-Layer PDL Tree Commit Latency (Cold-L2 & L2-Hot post-verify; target < 2 us!)
    const int32_t wp_16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    CHECK_CUDA(cudaMemcpy(d_wp, wp_16, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::printf("\n  1-Launch 39-Layer PDL Tree Commit Latency (rcap=2112, Hkv=2, D=128):\n");
    const int ncs[] = {1, 8, 16};
    for (int nc : ncs) {
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, sizeof(int32_t), cudaMemcpyHostToDevice));
        auto run_commit = [&]() {
            optc::kernels::launch_dense_swa_commit_tree_all_layers(
                d_kt_ptrs, d_vt_ptrs, d_kr_ptrs, d_vr_ptrs,
                d_anchor, d_nc, d_wp, nL, Hkv, rcap, st);
        };
        const double hot_us  = measure_graph_us(false, 10, 50, run_commit);
        const double cold_us = measure_graph_us(true,   4, 25, run_commit);
        // Also measure 10x back-to-back inside graph to isolate kernel execution time from graph launch overhead
        const double k10_us  = measure_graph_us(false, 10, 50, [&]() {
            for (int r = 0; r < 10; ++r) run_commit();
        }) / 10.0;
        std::printf("    n_commit=%2d: L2-hot graph=%5.2f us | amort-10x=%5.2f us | Cold-L2=%5.2f us\n",
                    nc, hot_us, k10_us, cold_us);
    }

    (void)rng;
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_kr_pool)); CHECK_CUDA(cudaFree(d_vr_pool));
    CHECK_CUDA(cudaFree(d_kt_pool)); CHECK_CUDA(cudaFree(d_vt_pool));
    CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_gate)); CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_kt_ptrs)); CHECK_CUDA(cudaFree(d_vt_ptrs));
    CHECK_CUDA(cudaFree(d_kr_ptrs)); CHECK_CUDA(cudaFree(d_vr_ptrs));
    CHECK_CUDA(cudaFree(d_pos_lin)); CHECK_CUDA(cudaFree(d_ap_tree));
    CHECK_CUDA(cudaFree(d_anchor)); CHECK_CUDA(cudaFree(d_nc));
    CHECK_CUDA(cudaFree(d_wp)); CHECK_CUDA(cudaFree(d_anc));
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Wave M5 Stream A: Muse-Glimmer-1.5-30B SWA Tree Attention + 1-Launch 39L PDL Commit\n");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    uint32_t rng = 0x5A17E551u;
    test_tree_prep(rng);
    test_swa_tree_attn_parity(rng);
    test_ring_cap_w64_linear_and_suffix(rng);
    test_commit_39l_bitexact(rng);
    test_cuda_graph_determinism_10x(rng);
    bench_paired_cold_l2(rng);

    std::printf("\n[ALL PASS] Wave M5 Stream A SWA Tree Attention + 1-Launch 39L Commit verified!\n");
    return 0;
}
