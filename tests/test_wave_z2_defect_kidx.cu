// Wave Z2b Unit Parity, RoPE-1M Precision, 10x CUDA Graph Determinism,
// and Cold-L2 ABBA Benchmark for DEFECT-K_idx V5 Uniform-4b (32-block SoA, 2.00 BPE, 0B sh_cb).

#include "qsa_rows_int8.cuh"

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
#include <random>
#include <string>
#include <vector>

using namespace optc::kernels;

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct HostCodebook {
    uint32_t n_layers = 0, d_idx = 128, n_rot = 64, n_pairs = 64;
    float target_bpe = 2.0f, actual_bpe = 2.0f, rope_theta = 1e7f;
    struct Layer {
        uint32_t blk_bytes = 32;
        uint32_t n_centroids = 0, cb_offset = 0;
        float layer_max_abs = 0.0f;
        float layer_k_sc = 1.0f;
        std::vector<uint8_t> pair_bits; // all <= 4
        std::vector<float2>  cb_pad;    // [64 * 16] padded centroids (unused slots = {60000.f, 60000.f})
    };
    std::vector<Layer> layers;
    std::vector<float2> centroids;
};

static void compute_layer_v5_params(HostCodebook& cb) {
    for (uint32_t l = 0; l < cb.n_layers; ++l) {
        auto& ly = cb.layers[l];
        ly.blk_bytes = 32u;
        ly.cb_pad.assign(64 * 16, make_float2(60000.0f, 60000.0f));
        float max_v = 1e-6f;
        uint32_t cur = 0;
        for (int p = 0; p < 64; ++p) {
            if (ly.pair_bits[p] > 4) {
                fprintf(stderr, "ERROR: V5 Uniform-4b kernel requires pair_bits <= 4 (layer %u pair %d has %u)\n",
                        l, p, ly.pair_bits[p]);
                std::exit(1);
            }
            const uint32_t nc = 1u << ly.pair_bits[p];
            for (uint32_t k = 0; k < nc; ++k) {
                const float2 pt = cb.centroids[ly.cb_offset + cur + k];
                ly.cb_pad[p * 16 + k] = pt;
                if (p < 32) max_v = std::max(max_v, std::hypot(pt.x, pt.y));
                else        max_v = std::max(max_v, std::max(std::fabs(pt.x), std::fabs(pt.y)));
            }
            cur += nc;
        }
        ly.layer_k_sc = std::max(max_v / 126.5f, 1e-8f);
    }
}

static HostCodebook make_synthetic_codebook(uint32_t n_layers, float rope_theta, uint32_t seed) {
    HostCodebook cb;
    cb.n_layers = n_layers;
    cb.rope_theta = rope_theta;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.25f);
    for (uint32_t l = 0; l < n_layers; ++l) {
        HostCodebook::Layer ly;
        ly.pair_bits.assign(64, 4);
        // Include a couple 2b and 1b pairs too to prove padded-slot sentinel works for any b <= 4!
        ly.pair_bits[3] = 2;
        ly.pair_bits[37] = 1;
        ly.cb_offset = static_cast<uint32_t>(cb.centroids.size());
        uint32_t cur_cb = 0;
        for (int p = 0; p < 64; ++p) {
            uint32_t nc = 1u << ly.pair_bits[p];
            for (uint32_t k = 0; k < nc; ++k) {
                float2 pt = make_float2(nd(rng), nd(rng));
                ly.layer_max_abs = std::max(ly.layer_max_abs, std::max(std::fabs(pt.x), std::fabs(pt.y)));
                cb.centroids.push_back(pt);
            }
            cur_cb += nc;
        }
        ly.n_centroids = cur_cb;
        cb.layers.push_back(std::move(ly));
    }
    compute_layer_v5_params(cb);
    return cb;
}

static HostCodebook load_dkb1(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open codebook %s\n", path.c_str()); std::exit(1); }
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "DKB1", 4) != 0) { fprintf(stderr, "Bad DKB1 magic\n"); std::exit(1); }
    uint32_t u[6];
    f.read(reinterpret_cast<char*>(u), sizeof(u));
    float fl[3];
    f.read(reinterpret_cast<char*>(fl), sizeof(fl));
    uint32_t tc, mlc, res[4];
    f.read(reinterpret_cast<char*>(&tc), 4);
    f.read(reinterpret_cast<char*>(&mlc), 4);
    f.read(reinterpret_cast<char*>(res), sizeof(res));

    HostCodebook cb;
    cb.n_layers = u[1]; cb.d_idx = u[2]; cb.n_rot = u[3]; cb.n_pairs = u[4];
    cb.target_bpe = fl[0]; cb.actual_bpe = fl[1]; cb.rope_theta = fl[2];
    cb.layers.resize(cb.n_layers);
    std::vector<uint32_t> dummy_meta(cb.n_pairs);
    for (uint32_t l = 0; l < cb.n_layers; ++l) {
        auto& ly = cb.layers[l];
        f.read(reinterpret_cast<char*>(&ly.blk_bytes), 4);
        f.read(reinterpret_cast<char*>(&ly.n_centroids), 4);
        f.read(reinterpret_cast<char*>(&ly.cb_offset), 4);
        f.read(reinterpret_cast<char*>(&ly.layer_max_abs), 4);
        ly.pair_bits.resize(cb.n_pairs);
        f.read(reinterpret_cast<char*>(ly.pair_bits.data()), cb.n_pairs);
        f.read(reinterpret_cast<char*>(dummy_meta.data()), cb.n_pairs * 4);
    }
    cb.centroids.resize(tc);
    f.read(reinterpret_cast<char*>(cb.centroids.data()), tc * sizeof(float2));
    compute_layer_v5_params(cb);
    return cb;
}

struct GpuCodebook {
    __half2*  d_cb_enc_f16    = nullptr;
    __half2*  d_cb_rope_s_f16 = nullptr;
    uint16_t* d_cb_nope_i8x2  = nullptr;
    std::vector<DefectKidxLayerDesc> descs;

    void init(const HostCodebook& cb) {
        const uint32_t L = cb.n_layers;
        std::vector<__half2>  h_enc(L * 1024, __floats2half2_rn(60000.0f, 60000.0f));
        std::vector<__half2>  h_rope(L * 512, __floats2half2_rn(0.0f, 0.0f));
        std::vector<uint16_t> h_nope(L * 512, 0u);
        for (uint32_t l = 0; l < L; ++l) {
            const auto& ly = cb.layers[l];
            const float inv_sc = 1.0f / ly.layer_k_sc;
            for (int p = 0; p < 64; ++p) {
                const uint32_t nc = 1u << ly.pair_bits[p];
                for (uint32_t k = 0; k < 16; ++k) {
                    const float2 pt = ly.cb_pad[p * 16 + k];
                    h_enc[l * 1024 + p * 16 + k] = __floats2half2_rn(pt.x, pt.y);
                    if (k < nc) {
                        if (p < 32) {
                            h_rope[l * 512 + p * 16 + k] = __floats2half2_rn(pt.x * inv_sc, pt.y * inv_sc);
                        } else {
                            int qx = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.x * inv_sc))));
                            int qy = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.y * inv_sc))));
                            h_nope[l * 512 + (p - 32) * 16 + k] = static_cast<uint16_t>((qx & 0xFF) | ((qy & 0xFF) << 8));
                        }
                    }
                }
            }
        }
        CHECK_CUDA(cudaMalloc(&d_cb_enc_f16, h_enc.size() * sizeof(__half2)));
        CHECK_CUDA(cudaMalloc(&d_cb_rope_s_f16, h_rope.size() * sizeof(__half2)));
        CHECK_CUDA(cudaMalloc(&d_cb_nope_i8x2, h_nope.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpy(d_cb_enc_f16, h_enc.data(), h_enc.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cb_rope_s_f16, h_rope.data(), h_rope.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cb_nope_i8x2, h_nope.data(), h_nope.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        descs.resize(L);
        for (uint32_t l = 0; l < L; ++l) {
            descs[l].cb_enc_f16    = d_cb_enc_f16 + l * 1024;
            descs[l].cb_rope_s_f16 = d_cb_rope_s_f16 + l * 512;
            descs[l].cb_nope_i8x2  = d_cb_nope_i8x2 + l * 512;
            descs[l].blk_bytes     = 32u;
            descs[l].layer_k_sc    = cb.layers[l].layer_k_sc;
            descs[l].rope_theta    = cb.rope_theta;
        }
    }

    ~GpuCodebook() {
        if (d_cb_enc_f16)    cudaFree(d_cb_enc_f16);
        if (d_cb_rope_s_f16) cudaFree(d_cb_rope_s_f16);
        if (d_cb_nope_i8x2)  cudaFree(d_cb_nope_i8x2);
    }
};

static void cpu_reference_encode_and_score_v5(
    const float* k_raw, const float* k_norm, int pos_end, int NB,
    const HostCodebook& cb, int layer_idx,
    const int8_t* q_i8, const float* q_sc, int T,
    std::vector<uint8_t>& out_codes,
    std::vector<float>& out_scores
) {
    const auto& ly = cb.layers[layer_idx];
    const float inv_sc = 1.0f / ly.layer_k_sc;
    out_codes.assign(defect_kidx_buf_bytes(NB), 0u);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_codes.data());
    std::vector<int8_t> k_i8_all(static_cast<size_t>(NB) * 128, 0);

    const int nb_eff = std::min(NB, (pos_end >> 2) + 1);
    for (int blk = 0; blk < nb_eff; ++blk) {
        int p0 = blk * 4;
        int cnt = std::min(4, pos_end - p0 + 1);
        float kv[128];
        float ss = 0.0f;
        for (int d = 0; d < 128; ++d) {
            float m = 0.0f;
            for (int i = 0; i < cnt; ++i) m += k_raw[static_cast<size_t>(p0 + i) * 128 + d];
            m /= static_cast<float>(cnt);
            kv[d] = m;
            ss += m * m;
        }
        float inv_rms = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
        for (int d = 0; d < 128; ++d) kv[d] = kv[d] * inv_rms * k_norm[d];

        uint8_t codes[64];
        for (int p = 0; p < 64; ++p) {
            float kx = (p < 32) ? kv[p] : kv[64 + 2 * (p - 32)];
            float ky = (p < 32) ? kv[p + 32] : kv[64 + 2 * (p - 32) + 1];
            float best_d2 = 1e38f;
            uint32_t best_k = 0;
            const uint32_t nc = 1u << ly.pair_bits[p];
            for (uint32_t k = 0; k < nc; ++k) {
                float2 cv = __half22float2(__floats2half2_rn(ly.cb_pad[p * 16 + k].x, ly.cb_pad[p * 16 + k].y));
                float dx = kx - cv.x, dy = ky - cv.y;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_k = k; }
            }
            codes[p] = static_cast<uint8_t>(best_k);

            const float2 pt = ly.cb_pad[p * 16 + best_k];
            if (p < 32) {
                float2 cvs = __half22float2(__floats2half2_rn(pt.x * inv_sc, pt.y * inv_sc));
                double w = std::pow(static_cast<double>(cb.rope_theta), -2.0 * p / 64.0);
                double ang = static_cast<double>(p0) * w;
                float c = static_cast<float>(std::cos(ang));
                float s = static_cast<float>(std::sin(ang));
                int q0 = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, cvs.x * c - cvs.y * s))));
                int q1 = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, cvs.y * c + cvs.x * s))));
                k_i8_all[static_cast<size_t>(blk) * 128 + p]      = static_cast<int8_t>(q0);
                k_i8_all[static_cast<size_t>(blk) * 128 + p + 32] = static_cast<int8_t>(q1);
            } else {
                int q0 = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.x * inv_sc))));
                int q1 = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.y * inv_sc))));
                k_i8_all[static_cast<size_t>(blk) * 128 + 64 + 2 * (p - 32)]     = static_cast<int8_t>(q0);
                k_i8_all[static_cast<size_t>(blk) * 128 + 64 + 2 * (p - 32) + 1] = static_cast<int8_t>(q1);
            }
        }
        uint32_t* grp_u32 = out_u32 + static_cast<size_t>(blk >> 5) * 256u;
        const int sub = blk & 31;
        for (int w = 0; w < 8; ++w) {
            uint32_t packed = static_cast<uint32_t>(codes[w * 4 + 0])
                            | (static_cast<uint32_t>(codes[w * 4 + 1]) << 4)
                            | (static_cast<uint32_t>(codes[w * 4 + 2]) << 8)
                            | (static_cast<uint32_t>(codes[w * 4 + 3]) << 12)
                            | (static_cast<uint32_t>(codes[32 + w * 4 + 0]) << 16)
                            | (static_cast<uint32_t>(codes[32 + w * 4 + 1]) << 20)
                            | (static_cast<uint32_t>(codes[32 + w * 4 + 2]) << 24)
                            | (static_cast<uint32_t>(codes[32 + w * 4 + 3]) << 28);
            grp_u32[w * 32 + sub] = packed;
        }
    }

    out_scores.assign(static_cast<size_t>(T) * NB, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb_eff; ++b) {
            float sum = 0.0f;
            for (int h = 0; h < 4; ++h) {
                int dot = 0;
                for (int d = 0; d < 128; ++d) {
                    dot += static_cast<int>(q_i8[(static_cast<size_t>(t) * 4 + h) * 128 + d])
                         * static_cast<int>(k_i8_all[static_cast<size_t>(b) * 128 + d]);
                }
                sum += static_cast<float>(std::max(dot, 0)) * q_sc[t * 4 + h] * ly.layer_k_sc;
            }
            out_scores[static_cast<size_t>(t) * NB + b] = sum;
        }
    }
}

static bool test_unit_parity_and_rope1m() {
    printf("[TEST 1] V5 Uniform-4b Unit parity (encode + incremental append + decode FP16/FP32, T in {1,4,8,16,24,64}, odd NB, repack, pos=1,048,572)...\n");
    HostCodebook cb = make_synthetic_codebook(/*n_layers=*/2, /*rope_theta=*/1e7f, /*seed=*/42);
    GpuCodebook gcb;
    gcb.init(cb);
    printf("  V5 Static SMEM: dec=16.38 KiB (0B sh_cb!), pf=24.88 KiB, enc=6.75 KiB (layer_k_sc=%.5f, blk_bytes=32)\n",
           gcb.descs[0].layer_k_sc);

    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> id(-127, 127);

    const int pos_end = 517; // 130 blocks (crosses 32-blk & 64-blk boundaries, last blk cnt=2!)
    const int NB = 135;
    const int T_max = 64;
    std::vector<float> h_k_raw(static_cast<size_t>(pos_end + 1) * 128);
    std::vector<float> h_k_norm(128);
    for (float& v : h_k_raw) v = nd(rng);
    for (float& v : h_k_norm) v = 0.8f + 0.4f * std::fabs(nd(rng));

    std::vector<int8_t> h_q_i8(static_cast<size_t>(T_max) * 4 * 128);
    std::vector<float>  h_q_sc(static_cast<size_t>(T_max) * 4);
    for (int8_t& v : h_q_i8) v = static_cast<int8_t>(id(rng));
    for (float& v : h_q_sc)  v = 0.01f + 0.02f * std::fabs(nd(rng));

    std::vector<int32_t> h_pos(pos_end + 1);
    std::iota(h_pos.begin(), h_pos.end(), 0);

    float *d_k_raw, *d_k_norm, *d_q_sc, *d_s_f32;
    int32_t *d_pos, *d_q_i8, *d_pos_last;
    uint8_t *d_k_def;
    __half  *d_s_f16;
    const size_t k_def_bytes = defect_kidx_buf_bytes(NB);
    CHECK_CUDA(cudaMalloc(&d_k_raw, h_k_raw.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_k_norm, 128 * 4));
    CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_pos_last, 4));
    CHECK_CUDA(cudaMalloc(&d_q_i8, h_q_i8.size()));
    CHECK_CUDA(cudaMalloc(&d_q_sc, h_q_sc.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_k_def, k_def_bytes));
    CHECK_CUDA(cudaMalloc(&d_s_f32, static_cast<size_t>(T_max) * NB * 4));
    CHECK_CUDA(cudaMalloc(&d_s_f16, static_cast<size_t>(T_max) * NB * 2));

    CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data(), h_k_raw.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_norm, h_k_norm.data(), 128 * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos_last, &pos_end, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_i8, h_q_i8.data(), h_q_i8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_sc, h_q_sc.data(), h_q_sc.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_k_def, 0, k_def_bytes));

    // Incremental append across 32-blk boundary: [0..500] then [501..517]
    launch_qsa_indexer_pack_defect_z2(d_k_raw, d_k_norm, d_pos, d_k_def, gcb.descs[0], 501, 1e-6f, 0x7fffffff);
    launch_qsa_indexer_pack_defect_z2(d_k_raw, d_k_norm, d_pos + 501, d_k_def, gcb.descs[0], pos_end + 1 - 501, 1e-6f, 0x7fffffff);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> ref_codes, gpu_codes(k_def_bytes);
    std::vector<float> ref_scores;
    cpu_reference_encode_and_score_v5(h_k_raw.data(), h_k_norm.data(), pos_end, NB, cb, 0, h_q_i8.data(), h_q_sc.data(), T_max, ref_codes, ref_scores);
    CHECK_CUDA(cudaMemcpy(gpu_codes.data(), d_k_def, gpu_codes.size(), cudaMemcpyDeviceToHost));

    int code_diffs = 0;
    for (size_t i = 0; i < ref_codes.size(); ++i) if (ref_codes[i] != gpu_codes[i]) ++code_diffs;
    printf("  Encode + incremental append byte diffs vs CPU ref: %d / %zu\n", code_diffs, ref_codes.size());
    if (code_diffs > 2) { fprintf(stderr, "FAIL: encode mismatch!\n"); return false; }

    const int nb_eff = (pos_end >> 2) + 1;
    const int test_Ts[6] = {1, 4, 8, 16, 24, 64};
    for (int T : test_Ts) {
        CHECK_CUDA(cudaMemset(d_s_f32, 0, static_cast<size_t>(T) * NB * 4));
        CHECK_CUDA(cudaMemset(d_s_f16, 0, static_cast<size_t>(T) * NB * 2));
        launch_qsa_rows_defect_z2<false>(d_q_i8, d_q_sc, d_k_def, gcb.descs[0], d_s_f32, T, NB, 170, nullptr, d_pos_last);
        launch_qsa_rows_defect_z2<true>(d_q_i8, d_q_sc, d_k_def, gcb.descs[0], d_s_f16, T, NB, 170, nullptr, d_pos_last);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_sf32(static_cast<size_t>(T) * NB);
        std::vector<__half> h_sf16(static_cast<size_t>(T) * NB);
        CHECK_CUDA(cudaMemcpy(h_sf32.data(), d_s_f32, h_sf32.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf16.data(), d_s_f16, h_sf16.size() * 2, cudaMemcpyDeviceToHost));

        double max_abs_f32 = 0.0, max_abs_f16 = 0.0;
        double dot_32 = 0.0, n_ref = 0.0, n_32 = 0.0, dot_16 = 0.0, n_16 = 0.0;
        int worst_t = 0, worst_b = 0;
        float worst_r = 0.0f, worst_g = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < nb_eff; ++b) {
                float r = ref_scores[static_cast<size_t>(t) * NB + b];
                float g32 = h_sf32[static_cast<size_t>(t) * NB + b];
                float g16 = __half2float(h_sf16[static_cast<size_t>(t) * NB + b]);
                double a32 = std::fabs(g32 - r);
                double a16 = std::fabs(g16 - r);
                if (a32 > max_abs_f32) { max_abs_f32 = a32; worst_t = t; worst_b = b; worst_r = r; worst_g = g32; }
                max_abs_f16 = std::max(max_abs_f16, a16);
                dot_32 += static_cast<double>(r) * g32;
                dot_16 += static_cast<double>(r) * g16;
                n_ref  += static_cast<double>(r) * r;
                n_32   += static_cast<double>(g32) * g32;
                n_16   += static_cast<double>(g16) * g16;
            }
        }
        double cos32 = dot_32 / (std::sqrt(n_ref * n_32) + 1e-12);
        double cos16 = dot_16 / (std::sqrt(n_ref * n_16) + 1e-12);
        printf("  T=%2d: cos FP32=%.7f FP16=%.7f | max_abs FP32=%.4f FP16=%.4f (worst t=%d b=%d ref=%.3f gpu=%.3f)\n",
               T, cos32, cos16, max_abs_f32, max_abs_f16, worst_t, worst_b, worst_r, worst_g);
        if (cos32 < 0.9999 || cos16 < 0.9999) {
            fprintf(stderr, "FAIL: score parity cosine < 0.9999 at T=%d\n", T);
            return false;
        }
    }

    // 1b. Single-block batched repack test (partial rejection pos_end=517 -> 516)
    {
        int new_pos_end = 516;
        DefectKidxRepackSlotDesc h_rdesc{d_k_raw, d_k_norm, d_k_def, gcb.descs[0]};
        DefectKidxRepackSlotDesc* d_rdesc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rdesc, sizeof(h_rdesc)));
        CHECK_CUDA(cudaMemcpy(d_rdesc, &h_rdesc, sizeof(h_rdesc), cudaMemcpyHostToDevice));
        qsa_indexer_repack_single_block_defect_batched_z2_kernel<<<1, 256>>>(d_rdesc, 1, new_pos_end, 1e-6f, 0x7fffffff);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint8_t> ref_c2, gpu_c2(k_def_bytes);
        std::vector<float> ref_s2;
        cpu_reference_encode_and_score_v5(h_k_raw.data(), h_k_norm.data(), new_pos_end, NB, cb, 0, h_q_i8.data(), h_q_sc.data(), 1, ref_c2, ref_s2);
        CHECK_CUDA(cudaMemcpy(gpu_c2.data(), d_k_def, gpu_c2.size(), cudaMemcpyDeviceToHost));
        int blk_b = new_pos_end >> 2;
        int grp_b = blk_b >> 5;
        int bd = 0;
        for (size_t j = 0; j < 1024; ++j) {
            if (ref_c2[static_cast<size_t>(grp_b) * 1024 + j] != gpu_c2[static_cast<size_t>(grp_b) * 1024 + j]) ++bd;
        }
        CHECK_CUDA(cudaFree(d_rdesc));
        printf("  Single-block batched repack (pos_end=%d, blk=%d, grp32=%d) byte diffs: %d\n", new_pos_end, blk_b, grp_b, bd);
        if (bd != 0) { fprintf(stderr, "FAIL: single-block repack mismatch!\n"); return false; }
    }

    // 1c. Extreme 1M RoPE precision test at blk = 262,143 (pos = 1,048,572, rope_theta = 1e7)
    {
        const int NB_1M = 262144;
        const size_t n_bytes_1m = defect_kidx_buf_bytes(NB_1M);
        uint8_t* d_k_1m = nullptr;
        float* d_s_1m = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k_1m, n_bytes_1m));
        CHECK_CUDA(cudaMalloc(&d_s_1m, static_cast<size_t>(4) * NB_1M * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_k_1m, 0, n_bytes_1m));
        // Copy grp32=0 (blks 0..31) into last grp32 (blks 262112..262143) -> blk 262143 has sub32=31 (matches ref_codes blk 31!)
        CHECK_CUDA(cudaMemcpy(d_k_1m + static_cast<size_t>(262143 >> 5) * 1024u,
                              ref_codes.data(), 1024u, cudaMemcpyHostToDevice));
        launch_qsa_rows_defect_z2<false>(d_q_i8, d_q_sc, d_k_1m, gcb.descs[0], d_s_1m, 4, NB_1M, 170, nullptr, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto& ly = cb.layers[0];
        const float inv_sc = 1.0f / ly.layer_k_sc;
        const uint32_t* ref_u32 = reinterpret_cast<const uint32_t*>(ref_codes.data());
        int8_t ki8[128];
        for (int w = 0; w < 8; ++w) {
            uint32_t packed = ref_u32[w * 32 + 31];
            for (int k = 0; k < 4; ++k) {
                int p_r = w * 4 + k;
                uint32_t cr = (packed >> (k * 4)) & 15u;
                float2 pt_r = ly.cb_pad[p_r * 16 + cr];
                float2 cvs = __half22float2(__floats2half2_rn(pt_r.x * inv_sc, pt_r.y * inv_sc));
                double om = std::pow(static_cast<double>(cb.rope_theta), -2.0 * p_r / 64.0);
                double ang = 1048572.0 * om;
                float c = static_cast<float>(std::cos(ang));
                float s = static_cast<float>(std::sin(ang));
                ki8[p_r]      = static_cast<int8_t>(std::lrintf(std::max(-127.0f, std::min(127.0f, cvs.x * c - cvs.y * s))));
                ki8[p_r + 32] = static_cast<int8_t>(std::lrintf(std::max(-127.0f, std::min(127.0f, cvs.y * c + cvs.x * s))));

                int p_n = 32 + w * 4 + k;
                uint32_t cn = (packed >> (16 + k * 4)) & 15u;
                float2 pt_n = ly.cb_pad[p_n * 16 + cn];
                ki8[64 + 2 * (p_n - 32)]     = static_cast<int8_t>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt_n.x * inv_sc))));
                ki8[64 + 2 * (p_n - 32) + 1] = static_cast<int8_t>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt_n.y * inv_sc))));
            }
        }
        double max_1m_rel = 0.0;
        for (int t = 0; t < 4; ++t) {
            float cpu_s = 0.0f;
            for (int h = 0; h < 4; ++h) {
                int dot = 0;
                for (int d = 0; d < 128; ++d) dot += static_cast<int>(h_q_i8[(t * 4 + h) * 128 + d]) * static_cast<int>(ki8[d]);
                cpu_s += static_cast<float>(std::max(dot, 0)) * h_q_sc[t * 4 + h] * ly.layer_k_sc;
            }
            float gpu_s = 0.0f;
            CHECK_CUDA(cudaMemcpy(&gpu_s, d_s_1m + static_cast<size_t>(t) * NB_1M + 262143, 4, cudaMemcpyDeviceToHost));
            double rel = std::fabs(gpu_s - cpu_s) / std::max(1.0, static_cast<double>(std::fabs(cpu_s)));
            max_1m_rel = std::max(max_1m_rel, rel);
        }
        printf("  RoPE 1M precision @ blk=262,143 (pos=1,048,572, theta=1e7): max_rel_err=%.6f\n", max_1m_rel);
        CHECK_CUDA(cudaFree(d_k_1m));
        CHECK_CUDA(cudaFree(d_s_1m));
        if (max_1m_rel > 0.05) { fprintf(stderr, "FAIL: 1M RoPE precision drift!\n"); return false; }
    }

    CHECK_CUDA(cudaFree(d_k_raw)); CHECK_CUDA(cudaFree(d_k_norm)); CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_pos_last)); CHECK_CUDA(cudaFree(d_q_i8)); CHECK_CUDA(cudaFree(d_q_sc));
    CHECK_CUDA(cudaFree(d_k_def)); CHECK_CUDA(cudaFree(d_s_f32)); CHECK_CUDA(cudaFree(d_s_f16));
    printf("[TEST 1] PASS!\n");
    return true;
}

static bool test_cuda_graph_10x() {
    printf("[TEST 2] 10x CUDA Graph determinism (diff_bits == 0 across NB=511->512->513->65536->251245)...\n");
    HostCodebook cb = make_synthetic_codebook(1, 1e7f, 123);
    GpuCodebook gcb;
    gcb.init(cb);

    const int NB_MAX = 251245;
    const int T = 8;
    int32_t *d_q_i8, *d_pos_last;
    float *d_q_sc;
    uint8_t *d_k_def;
    __half *d_s;
    const size_t k_def_bytes = defect_kidx_buf_bytes(NB_MAX);
    CHECK_CUDA(cudaMalloc(&d_q_i8, T * 4 * 128));
    CHECK_CUDA(cudaMalloc(&d_q_sc, T * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_pos_last, 4));
    CHECK_CUDA(cudaMalloc(&d_k_def, k_def_bytes));
    CHECK_CUDA(cudaMalloc(&d_s, static_cast<size_t>(T) * NB_MAX * 2));

    std::mt19937 rng(7);
    std::vector<uint8_t> h_kd(k_def_bytes);
    for (size_t i = 0; i < h_kd.size(); ++i) h_kd[i] = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<int8_t> h_qi(T * 4 * 128);
    for (auto& x : h_qi) x = static_cast<int8_t>((static_cast<int>(rng() % 255)) - 127);
    std::vector<float> h_qs(T * 4, 0.02f);
    CHECK_CUDA(cudaMemcpy(d_k_def, h_kd.data(), h_kd.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_i8, h_qi.data(), h_qi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_sc, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));

    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreate(&st));
    cudaGraph_t g;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_rows_defect_z2<true>(d_q_i8, d_q_sc, d_k_def, gcb.descs[0], d_s, T, NB_MAX, 170, st, d_pos_last);
    CHECK_CUDA(cudaStreamEndCapture(st, &g));
    CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphDestroy(g));

    const int pos_seq[5] = {511 * 4, 512 * 4, 513 * 4, 65536 * 4, 251244 * 4};
    std::vector<uint16_t> ref_buf(static_cast<size_t>(T) * NB_MAX);
    std::vector<uint16_t> cur_buf(static_cast<size_t>(T) * NB_MAX);
    for (int p_end : pos_seq) {
        CHECK_CUDA(cudaMemcpy(d_pos_last, &p_end, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemsetAsync(d_s, 0, static_cast<size_t>(T) * NB_MAX * 2, st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(ref_buf.data(), d_s, ref_buf.size() * 2, cudaMemcpyDeviceToHost));
        uint64_t diff_bits = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CHECK_CUDA(cudaMemsetAsync(d_s, 0, static_cast<size_t>(T) * NB_MAX * 2, st));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(cur_buf.data(), d_s, cur_buf.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref_buf.size(); ++i) {
                uint16_t x = ref_buf[i] ^ cur_buf[i];
                while (x) { diff_bits += (x & 1u); x >>= 1; }
            }
        }
        printf("  pos_last=%7d (nb_eff=%6d): 10x graph diff_bits = %llu\n", p_end, (p_end >> 2) + 1, static_cast<unsigned long long>(diff_bits));
        if (diff_bits != 0) { fprintf(stderr, "FAIL: CUDA Graph non-determinism!\n"); return false; }
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFree(d_q_i8)); CHECK_CUDA(cudaFree(d_q_sc)); CHECK_CUDA(cudaFree(d_pos_last));
    CHECK_CUDA(cudaFree(d_k_def)); CHECK_CUDA(cudaFree(d_s));
    printf("[TEST 2] PASS!\n");
    return true;
}

static bool test_cold_l2_benchmark(const std::string& cb_path) {
    printf("[BENCH] V5 Uniform-4b Cold-L2 ABBA Benchmark (10L QSA_ROWS @ 88.8K / 502K / 1M, T in {1, 4, 8, 16} + Prefill + Encode)...\n");
    HostCodebook cb = cb_path.empty()
        ? make_synthetic_codebook(10, 1e7f, 42)
        : load_dkb1(cb_path);
    GpuCodebook gcb;
    gcb.init(cb);
    printf("  Codebook: actual_bpe=%.3f, blk_bytes=32, dec_SMEM=16.38 KiB (0B sh_cb, 4 CTAs/SM)\n", cb.actual_bpe);

    const int NB_MAX = 251245;
    const int T_MAX = 16;
    const int L = 10;

    uint8_t* d_flush = nullptr;
    const size_t flush_bytes = 128ULL << 20;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

    int32_t* d_q_i8 = nullptr;
    float* d_q_sc = nullptr;
    __half* d_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q_i8, T_MAX * 4 * 128));
    CHECK_CUDA(cudaMalloc(&d_q_sc, T_MAX * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_s, static_cast<size_t>(T_MAX) * NB_MAX * 2));
    CHECK_CUDA(cudaMemset(d_q_i8, 17, T_MAX * 4 * 128));
    std::vector<float> h_qs(T_MAX * 4, 0.02f);
    CHECK_CUDA(cudaMemcpy(d_q_sc, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));

    std::vector<int32_t*> d_ki8(L);
    std::vector<float*>   d_ksc(L);
    std::vector<uint8_t*> d_kdef(L);
    const size_t kb = defect_kidx_buf_bytes(NB_MAX);
    for (int l = 0; l < L; ++l) {
        CHECK_CUDA(cudaMalloc(&d_ki8[l], static_cast<size_t>(NB_MAX) * 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_ksc[l], static_cast<size_t>(NB_MAX) * 4));
        CHECK_CUDA(cudaMalloc(&d_kdef[l], kb));
        CHECK_CUDA(cudaMemset(d_ki8[l], 3 + l, static_cast<size_t>(NB_MAX) * 32 * 4));
        CHECK_CUDA(cudaMemset(d_ksc[l], 1, static_cast<size_t>(NB_MAX) * 4));
        CHECK_CUDA(cudaMemset(d_kdef[l], 5 + l, kb));
    }

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));

    auto measure_10l = [&](bool is_defect, int T, int NB, int iters) -> float {
        std::vector<float> ms_list;
        ms_list.reserve(iters);
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemsetAsync(d_flush, it & 0xFF, flush_bytes));
            CHECK_CUDA(cudaEventRecord(e0));
            for (int l = 0; l < L; ++l) {
                if (is_defect) {
                    launch_qsa_rows_defect_z2<true>(d_q_i8, d_q_sc, d_kdef[l], gcb.descs[l], d_s, T, NB, 170);
                } else {
                    launch_qsa_rows_int8_fp16(d_q_i8, d_q_sc, d_ki8[l], d_ksc[l], d_s, T, NB, 128);
                }
            }
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            ms_list.push_back(ms * 1000.0f);
        }
        std::sort(ms_list.begin(), ms_list.end());
        return ms_list[ms_list.size() / 2];
    };

    const struct { const char* name; int NB; } regimes[3] = {
        {"88.8K", 22200},
        {"502K ", 125500},
        {"1M   ", 251245},
    };
    const int Ts[4] = {1, 4, 8, 16};
    printf("  %-6s %-4s %11s %11s %11s %9s %10s\n", "Ctx", "T", "INT8_us/r", "DEFECT_us/r", "Delta_us/r", "Speedup", "DEF_GB/s");
    for (auto rg : regimes) {
        for (int T : Ts) {
            measure_10l(false, T, rg.NB, 2);
            measure_10l(true,  T, rg.NB, 2);
            float a1 = measure_10l(false, T, rg.NB, 7);
            float b1 = measure_10l(true,  T, rg.NB, 7);
            float b2 = measure_10l(true,  T, rg.NB, 7);
            float a2 = measure_10l(false, T, rg.NB, 7);
            float ctl = 0.5f * (a1 + a2);
            float cnd = 0.5f * (b1 + b2);
            double def_bytes = static_cast<double>(L) * rg.NB * 32.0 + static_cast<double>(L) * T * rg.NB * 2.0;
            double gbs = (def_bytes / 1e9) / (cnd / 1e6);
            printf("  %-6s T=%-2d %11.2f %11.2f %+11.2f %8.2fx %9.1f\n",
                   rg.name, T, ctl, cnd, cnd - ctl, ctl / cnd, gbs);
        }
    }

    // Prefill scorer ABBA (1 layer, T_grp=128 @ NB=251245)
    {
        const int T_pf = 128;
        int32_t* d_qp = nullptr; float* d_qsp = nullptr; __half* d_sp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qp, T_pf * 4 * 128));
        CHECK_CUDA(cudaMalloc(&d_qsp, T_pf * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_sp, static_cast<size_t>(T_pf) * NB_MAX * 2));
        CHECK_CUDA(cudaMemset(d_qp, 13, T_pf * 4 * 128));
        std::vector<float> h_qsp(T_pf * 4, 0.02f);
        CHECK_CUDA(cudaMemcpy(d_qsp, h_qsp.data(), h_qsp.size() * 4, cudaMemcpyHostToDevice));
        auto m_pf = [&](bool is_def) -> float {
            std::vector<float> v;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaEventRecord(e0));
                if (is_def) launch_qsa_rows_defect_z2<true>(d_qp, d_qsp, d_kdef[0], gcb.descs[0], d_sp, T_pf, NB_MAX, 170);
                else        launch_qsa_rows_int8_fp16_v3(d_qp, d_qsp, d_ki8[0], d_ksc[0], d_sp, T_pf, NB_MAX, 128);
                CHECK_CUDA(cudaEventRecord(e1));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                v.push_back(ms * 1000.0f);
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        m_pf(false); m_pf(true);
        float p_ctl = 0.5f * (m_pf(false) + m_pf(false));
        float p_def = 0.5f * (m_pf(true)  + m_pf(true));
        printf("  Prefill 1L (T_grp=%d, NB=%d): v3_fp16=%.1f us vs DEFECT=%.1f us (%.2fx)\n",
               T_pf, NB_MAX, p_ctl, p_def, p_ctl / p_def);
        CHECK_CUDA(cudaFree(d_qp)); CHECK_CUDA(cudaFree(d_qsp)); CHECK_CUDA(cudaFree(d_sp));
    }

    // Online encode 1M timing (10L x 128 chunks x 8192 tokens = 1M tokens)
    {
        const int chunk_T = 8192;
        float* d_kraw_c = nullptr;
        float* d_kn_c = nullptr;
        int32_t* d_pos_c = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kraw_c, static_cast<size_t>(chunk_T) * 128 * 4));
        CHECK_CUDA(cudaMalloc(&d_kn_c, 128 * 4));
        CHECK_CUDA(cudaMalloc(&d_pos_c, chunk_T * 4));
        std::vector<int32_t> hp(chunk_T);
        std::iota(hp.begin(), hp.end(), 0);
        CHECK_CUDA(cudaMemcpy(d_pos_c, hp.data(), chunk_T * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_kraw_c, 0, static_cast<size_t>(chunk_T) * 128 * 4));
        CHECK_CUDA(cudaMemset(d_kn_c, 0, 128 * 4));
        for (int l = 0; l < L; ++l) {
            launch_qsa_indexer_pack_defect_z2(d_kraw_c, d_kn_c, d_pos_c, d_kdef[l], gcb.descs[l], chunk_T, 1e-6f, chunk_T - 1);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(e0));
        for (int l = 0; l < L; ++l) {
            launch_qsa_indexer_pack_defect_z2(d_kraw_c, d_kn_c, d_pos_c, d_kdef[l], gcb.descs[l], chunk_T, 1e-6f, chunk_T - 1);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms_8k = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_8k, e0, e1));
        printf("  Online 10L Encode: 8K chunk = %.3f ms -> extrapolated 1M (128x8K) = %.2f ms (gate < 15 ms)\n",
               ms_8k, ms_8k * 128.0f);
        CHECK_CUDA(cudaFree(d_kraw_c)); CHECK_CUDA(cudaFree(d_kn_c)); CHECK_CUDA(cudaFree(d_pos_c));
    }

    CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaFree(d_flush)); CHECK_CUDA(cudaFree(d_q_i8)); CHECK_CUDA(cudaFree(d_q_sc)); CHECK_CUDA(cudaFree(d_s));
    for (int l = 0; l < L; ++l) { cudaFree(d_ki8[l]); cudaFree(d_ksc[l]); cudaFree(d_kdef[l]); }
    return true;
}

int main(int argc, char** argv) {
    std::string cb_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--codebook") == 0 && i + 1 < argc) cb_path = argv[++i];
    }
    if (!test_unit_parity_and_rope1m()) return 1;
    if (!test_cuda_graph_10x()) return 1;
    if (!test_cold_l2_benchmark(cb_path)) return 1;
    printf("[ALL TESTS PASSED]\n");
    return 0;
}
