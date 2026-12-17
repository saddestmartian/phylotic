// Milestone 4 Unit Test: Self-Contained `optc::LoopAdapter`
// Verifies:
//   1. Pure C++20 safetensors + JSON sidecar loading (direct path, auto-resolved mlx/default_t{2,3},
//      `*_tanh` and fallback raw gates, `rms_match` vs `mul_ref_rms`, `delta_rms_match` on/off).
//   2. Exact CPU FP64 reference vs GPU kernels (`apply_workspace_entry` & `apply_cross_pass_mixer`)
//      across T = 1, 8, 32, 128 (exercising TILE_M=1/8 wide-K GEMV, warp GEMV, and sm_120a BF16 TC m16n8k16).
//   3. 100% CUDA-Graph capture + replay bit-for-bit equivalence vs eager GPU execution.
//   4. Optional real sidecar load + CPU FP64 parity when `--loop-dir <path> [--depth <2|3>]` is passed.

#include "optc/loop_adapter.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHc = optc::kLoopHcCount;      // 4
constexpr int kH  = optc::kLoopHiddenSize;   // 2048
constexpr int kSH = optc::kLoopStreamWidth;  // 8192

inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

inline uint16_t f64_to_bf16_bits(double v) noexcept {
    return optc::loop_detail::f32_to_bf16_rn_host(static_cast<float>(v));
}

inline double bf16_bits_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(optc::loop_detail::bf16_to_f32_host(bits));
}

// Minimal safetensors writer for self-contained synthetic unit tests
struct StWriteTensor {
    std::string name;
    std::string dtype; // "F32" or "BF16"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StWriteTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        const uint64_t end = offset + static_cast<uint64_t>(t.data.size());
        hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
        offset = end;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while ((hdr_str.size() % 8) != 0) hdr_str.push_back(' ');

    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("failed to write " + path.string());
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
    }
    if (!out) throw std::runtime_error("short write on " + path.string());
}

StWriteTensor make_f32_tensor(const std::string& name, const std::vector<int64_t>& shape,
                              const std::vector<float>& vals) {
    StWriteTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = shape;
    t.data.resize(vals.size() * sizeof(float));
    std::memcpy(t.data.data(), vals.data(), t.data.size());
    return t;
}

StWriteTensor make_bf16_tensor(const std::string& name, const std::vector<int64_t>& shape,
                               const std::vector<uint16_t>& vals) {
    StWriteTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = shape;
    t.data.resize(vals.size() * sizeof(uint16_t));
    std::memcpy(t.data.data(), vals.data(), t.data.size());
    return t;
}

// Host mirror of adapter weights for exact FP64 CPU reference
struct HostLoopWeights {
    optc::LoopConfig cfg;
    std::vector<double> norm_s_1p;   // [8192]
    std::vector<double> norm_a_1p;   // [8192]
    std::vector<uint16_t> entry_a;   // [entry_rank, 16384] transposed row-major
    std::vector<uint16_t> entry_b;   // [8192, entry_rank]  transposed row-major
    std::vector<std::vector<double>> gs_tanh; // [num_passes-1][8192]
    std::vector<std::vector<double>> gm_eff;  // [num_passes-1][8192]

    struct HostMixer {
        int layer_idx = -1;
        std::vector<double> norm_1p;   // [8192]
        std::vector<uint16_t> mix_a;   // [mixer_rank, 8192]
        std::vector<uint16_t> mix_b;   // [8192, mixer_rank]
        std::vector<std::vector<double>> gamma_eff;
        std::vector<std::vector<double>> one_plus_dkappa_eff;
    };
    std::vector<HostMixer> mixers;

    const HostMixer& mixer_for(int li) const {
        for (const auto& m : mixers) {
            if (m.layer_idx == li) return m;
        }
        throw std::runtime_error("HostLoopWeights: mixer not found for layer " + std::to_string(li));
    }
};

// Exact CPU FP64 linear: Y[M, N] = bf16(X[M, K] @ W[N, K]^T)
std::vector<uint16_t> cpu_bf16_linear_fp64(
    const std::vector<uint16_t>& X, const std::vector<uint16_t>& W,
    int M, int N, int K
) {
    std::vector<uint16_t> Y(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = X.data() + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wr = W.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += bf16_bits_to_f64(xr[k]) * bf16_bits_to_f64(wr[k]);
            }
            Y[static_cast<size_t>(m) * N + n] = f64_to_bf16_bits(acc);
        }
    }
    return Y;
}

// Exact CPU FP64 reference for WorkspaceEntry
std::vector<uint16_t> cpu_workspace_entry_fp64(
    const HostLoopWeights& w,
    const std::vector<uint16_t>& anchor_bf16,
    const std::vector<uint16_t>& s_prev_bf16,
    int pass_idx,
    int T
) {
    const double eps = static_cast<double>(w.cfg.eps);
    const auto& gs = w.gs_tanh.at(static_cast<size_t>(pass_idx - 1));
    const auto& gm = w.gm_eff.at(static_cast<size_t>(pass_idx - 1));

    std::vector<uint16_t> cat(static_cast<size_t>(T) * (2 * kSH));
    std::vector<double> mixed(static_cast<size_t>(T) * kSH);
    std::vector<double> rms_a_arr(static_cast<size_t>(T) * kHc);

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHc; ++h) {
            const size_t base = static_cast<size_t>(t) * kSH + static_cast<size_t>(h) * kH;
            const size_t woff = static_cast<size_t>(h) * kH;

            double sum_a2 = 0.0, sum_s2 = 0.0;
            for (int d = 0; d < kH; ++d) {
                const double av = bf16_bits_to_f64(anchor_bf16[base + d]);
                const double sv = bf16_bits_to_f64(s_prev_bf16[base + d]);
                sum_a2 += av * av;
                sum_s2 += sv * sv;
            }
            const double rms_a = std::sqrt(sum_a2 / kH + eps);
            const double rms_s = std::sqrt(sum_s2 / kH + eps);
            rms_a_arr[static_cast<size_t>(t) * kHc + h] = rms_a;

            std::vector<double> ns(kH);
            double sum_ns2 = 0.0;
            const size_t cat_s = static_cast<size_t>(t) * (2 * kSH) + woff;
            const size_t cat_a = cat_s + kSH;
            for (int d = 0; d < kH; ++d) {
                const double av = bf16_bits_to_f64(anchor_bf16[base + d]);
                const double sv = bf16_bits_to_f64(s_prev_bf16[base + d]);
                const double v_ns = (sv / rms_s) * w.norm_s_1p[woff + d];
                const double v_na = (av / rms_a) * w.norm_a_1p[woff + d];
                ns[d] = v_ns;
                sum_ns2 += v_ns * v_ns;
                cat[cat_s + d] = f64_to_bf16_bits(v_ns);
                cat[cat_a + d] = f64_to_bf16_bits(v_na);
            }

            const double s_scale = w.cfg.mul_ref_rms
                                       ? rms_a
                                       : (rms_a / std::sqrt(sum_ns2 / kH + eps));
            for (int d = 0; d < kH; ++d) {
                const double av = bf16_bits_to_f64(anchor_bf16[base + d]);
                const double shat = ns[d] * s_scale;
                mixed[base + d] = av + gs[woff + d] * (shat - av);
            }
        }
    }

    auto mid   = cpu_bf16_linear_fp64(cat, w.entry_a, T, w.cfg.entry_rank, 2 * kSH);
    auto delta = cpu_bf16_linear_fp64(mid, w.entry_b, T, kSH, w.cfg.entry_rank);

    std::vector<uint16_t> out(static_cast<size_t>(T) * kSH);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHc; ++h) {
            const size_t base = static_cast<size_t>(t) * kSH + static_cast<size_t>(h) * kH;
            const size_t woff = static_cast<size_t>(h) * kH;
            double scale = 1.0;
            if (w.cfg.delta_rms_match) {
                double sum_d2 = 0.0;
                for (int d = 0; d < kH; ++d) {
                    const double dv = bf16_bits_to_f64(delta[base + d]);
                    sum_d2 += dv * dv;
                }
                scale = rms_a_arr[static_cast<size_t>(t) * kHc + h] / std::sqrt(sum_d2 / kH + eps);
            }
            for (int d = 0; d < kH; ++d) {
                const double dv = bf16_bits_to_f64(delta[base + d]);
                const double v = mixed[base + d] + gm[woff + d] * (dv * scale);
                out[base + d] = f64_to_bf16_bits(v);
            }
        }
    }
    return out;
}

// Exact CPU FP64 reference for CrossPassMixer
std::vector<uint16_t> cpu_cross_pass_mixer_fp64(
    const HostLoopWeights& w,
    const std::vector<uint16_t>& x_in_bf16,
    const std::vector<uint16_t>& s_prev_bf16,
    int li,
    int pass_idx,
    int T
) {
    const double eps = static_cast<double>(w.cfg.eps);
    const auto& m = w.mixer_for(li);
    const auto& gamma = m.gamma_eff.at(static_cast<size_t>(pass_idx - 1));
    const auto& dk    = m.one_plus_dkappa_eff.at(static_cast<size_t>(pass_idx - 1));

    std::vector<uint16_t> u(static_cast<size_t>(T) * kSH);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHc; ++h) {
            const size_t base = static_cast<size_t>(t) * kSH + static_cast<size_t>(h) * kH;
            const size_t woff = static_cast<size_t>(h) * kH;
            double sum_m2 = 0.0;
            for (int d = 0; d < kH; ++d) {
                const double mv = bf16_bits_to_f64(s_prev_bf16[base + d]);
                sum_m2 += mv * mv;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_m2 / kH + eps);
            for (int d = 0; d < kH; ++d) {
                const double mv = bf16_bits_to_f64(s_prev_bf16[base + d]);
                u[base + d] = f64_to_bf16_bits(mv * inv_rms * m.norm_1p[woff + d]);
            }
        }
    }

    auto mid   = cpu_bf16_linear_fp64(u, m.mix_a, T, w.cfg.mixer_rank, kSH);
    auto delta = cpu_bf16_linear_fp64(mid, m.mix_b, T, kSH, w.cfg.mixer_rank);

    std::vector<uint16_t> out(static_cast<size_t>(T) * kSH);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHc; ++h) {
            const size_t base = static_cast<size_t>(t) * kSH + static_cast<size_t>(h) * kH;
            const size_t woff = static_cast<size_t>(h) * kH;
            double scale = 1.0;
            if (w.cfg.delta_rms_match) {
                double sum_x2 = 0.0, sum_d2 = 0.0;
                for (int d = 0; d < kH; ++d) {
                    const double xv = bf16_bits_to_f64(x_in_bf16[base + d]);
                    const double dv = bf16_bits_to_f64(delta[base + d]);
                    sum_x2 += xv * xv;
                    sum_d2 += dv * dv;
                }
                scale = std::sqrt(sum_x2 / kH + eps) / std::sqrt(sum_d2 / kH + eps);
            }
            for (int d = 0; d < kH; ++d) {
                const double xv = bf16_bits_to_f64(x_in_bf16[base + d]);
                const double dv = bf16_bits_to_f64(delta[base + d]);
                const double v = dk[woff + d] * xv + gamma[woff + d] * (dv * scale);
                out[base + d] = f64_to_bf16_bits(v);
            }
        }
    }
    return out;
}

struct ErrorStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cos_sim = 0.0;
    int non_finite = 0;
};

ErrorStats compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    ErrorStats st;
    double sum_sq = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = bf16_bits_to_f64(ref[i]);
        const double g = bf16_bits_to_f64(got[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++st.non_finite;
            continue;
        }
        const double diff = std::abs(r - g);
        if (diff > st.max_abs) st.max_abs = diff;
        sum_sq += diff * diff;
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    st.rmse = std::sqrt(sum_sq / static_cast<double>(ref.size()));
    st.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return st;
}

// Loads HostLoopWeights directly from a real sidecar directory for CPU FP64 cross-check
HostLoopWeights load_host_weights(const std::filesystem::path& bundle_dir, int depth) {
    HostLoopWeights hw;
    std::ifstream jsin(bundle_dir / "loop_adapter_mlx.json", std::ios::binary);
    if (!jsin) throw std::runtime_error("cannot open json in " + bundle_dir.string());
    const std::string js_text((std::istreambuf_iterator<char>(jsin)), std::istreambuf_iterator<char>());
    int file_passes = 0;
    std::string err;
    if (!optc::loop_detail::parse_loop_config_json(js_text, hw.cfg, file_passes, err)) {
        throw std::runtime_error("json parse failed: " + err);
    }
    hw.cfg.num_passes = (depth > 0) ? depth : file_passes;

    optc::loop_detail::SafetensorsReader sf(bundle_dir / "loop_adapter_mlx.safetensors");
    hw.cfg.entry_rank = static_cast<int>(sf.at("workspace_entry.entry_a_t").shape[1]);
    if (!hw.cfg.mixer_layers.empty()) {
        hw.cfg.mixer_rank = static_cast<int>(
            sf.at("mixer." + std::to_string(hw.cfg.mixer_layers.front()) + ".mix_a_t").shape[1]);
    }

    uint64_t bytes = 0;
    auto to_f64 = [](const std::vector<float>& v, double bias = 0.0) {
        std::vector<double> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]) + bias;
        return out;
    };

    hw.norm_s_1p = to_f64(optc::loop_detail::read_f32_vec(sf, "workspace_entry.norm_s.weight", kSH, bytes), 1.0);
    hw.norm_a_1p = to_f64(optc::loop_detail::read_f32_vec(sf, "workspace_entry.norm_a.weight", kSH, bytes), 1.0);
    hw.entry_a = optc::loop_detail::read_bf16_transposed(sf, "workspace_entry.entry_a_t", 2 * kSH, hw.cfg.entry_rank, bytes);
    hw.entry_b = optc::loop_detail::read_bf16_transposed(sf, "workspace_entry.entry_b_t", hw.cfg.entry_rank, kSH, bytes);

    for (int p = 1; p < hw.cfg.num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        std::vector<float> gs = sf.contains(pfx + "gs_tanh")
                                    ? optc::loop_detail::read_f32_vec(sf, pfx + "gs_tanh", kSH, bytes)
                                    : optc::loop_detail::read_f32_vec(sf, pfx + "gs", kSH, bytes);
        if (!sf.contains(pfx + "gs_tanh")) {
            for (float& v : gs) v = std::tanh(v);
        }
        hw.gs_tanh.push_back(to_f64(gs));

        std::vector<float> gm;
        if (hw.cfg.delta_rms_match && sf.contains(pfx + "gm_tanh")) {
            gm = optc::loop_detail::read_f32_vec(sf, pfx + "gm_tanh", kSH, bytes);
        } else if (sf.contains(pfx + "gm")) {
            gm = optc::loop_detail::read_f32_vec(sf, pfx + "gm", kSH, bytes);
            if (hw.cfg.delta_rms_match && !hw.cfg.sushi_compat) {
                for (float& v : gm) v = std::tanh(v);
            }
        } else {
            gm = optc::loop_detail::read_f32_vec(sf, pfx + "gm_tanh", kSH, bytes);
        }
        hw.gm_eff.push_back(to_f64(gm));
    }

    for (int lid : hw.cfg.mixer_layers) {
        HostLoopWeights::HostMixer hm;
        hm.layer_idx = lid;
        const std::string mpfx = "mixer." + std::to_string(lid) + ".";
        hm.norm_1p = to_f64(optc::loop_detail::read_f32_vec(sf, mpfx + "norm.weight", kSH, bytes), 1.0);
        hm.mix_a = optc::loop_detail::read_bf16_transposed(sf, mpfx + "mix_a_t", kSH, hw.cfg.mixer_rank, bytes);
        hm.mix_b = optc::loop_detail::read_bf16_transposed(sf, mpfx + "mix_b_t", hw.cfg.mixer_rank, kSH, bytes);
        for (int p = 1; p < hw.cfg.num_passes; ++p) {
            const std::string ppfx = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            std::vector<float> gamma;
            if (hw.cfg.delta_rms_match && sf.contains(ppfx + "gamma_tanh")) {
                gamma = optc::loop_detail::read_f32_vec(sf, ppfx + "gamma_tanh", kSH, bytes);
            } else if (sf.contains(ppfx + "gamma")) {
                gamma = optc::loop_detail::read_f32_vec(sf, ppfx + "gamma", kSH, bytes);
                if (hw.cfg.delta_rms_match && !hw.cfg.sushi_compat) {
                    for (float& v : gamma) v = std::tanh(v);
                }
            } else {
                gamma = optc::loop_detail::read_f32_vec(sf, ppfx + "gamma_tanh", kSH, bytes);
            }
            hm.gamma_eff.push_back(to_f64(gamma));

            std::vector<float> dk;
            if (hw.cfg.delta_rms_match && sf.contains(ppfx + "one_plus_dkappa_tanh")) {
                dk = optc::loop_detail::read_f32_vec(sf, ppfx + "one_plus_dkappa_tanh", kSH, bytes);
            } else if (sf.contains(ppfx + "one_plus_dkappa")) {
                dk = optc::loop_detail::read_f32_vec(sf, ppfx + "one_plus_dkappa", kSH, bytes);
                if (hw.cfg.delta_rms_match && !hw.cfg.sushi_compat) {
                    for (float& v : dk) v = 1.0f + std::tanh(v - 1.0f);
                }
            } else {
                dk = optc::loop_detail::read_f32_vec(sf, ppfx + "one_plus_dkappa_tanh", kSH, bytes);
            }
            hm.one_plus_dkappa_eff.push_back(to_f64(dk));
        }
        hw.mixers.push_back(std::move(hm));
    }
    return hw;
}

void write_synthetic_sidecar(
    const std::filesystem::path& bundle_dir,
    int num_passes,
    const std::vector<int>& mixer_layers,
    bool mul_ref_rms,
    bool delta_rms_match,
    bool use_raw_gate_fallback,
    uint32_t seed
) {
    std::filesystem::create_directories(bundle_dir);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto rand_f32 = [&](size_t n, float scale, float bias = 0.0f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = nd(rng) * scale + bias;
        return v;
    };
    auto rand_bf16 = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng) * scale);
        return v;
    };

    const int rank = 128;
    std::ostringstream js;
    js << "{\n"
       << "  \"num_passes\": " << num_passes << ",\n"
       << "  \"core_start\": 12,\n"
       << "  \"core_end\": 28,\n"
       << "  \"hc_count\": 4,\n"
       << "  \"hidden_size\": 2048,\n"
       << "  \"entry_rank\": " << rank << ",\n"
       << "  \"mixer_rank\": " << rank << ",\n"
       << "  \"s_hat_mode\": \"" << (mul_ref_rms ? "mul_ref_rms" : "rms_match") << "\",\n"
       << "  \"mixer_source\": \"core_exit\",\n"
       << "  \"delta_rms_match\": " << (delta_rms_match ? "true" : "false") << ",\n"
       << "  \"eps\": 1e-6,\n"
       << "  \"mixer_layers\": [";
    for (size_t i = 0; i < mixer_layers.size(); ++i) {
        if (i > 0) js << ", ";
        js << mixer_layers[i];
    }
    js << "]\n}\n";

    {
        std::ofstream jout(bundle_dir / "loop_adapter_mlx.json", std::ios::binary | std::ios::trunc);
        jout << js.str();
    }

    std::vector<StWriteTensor> tensors;
    tensors.push_back(make_f32_tensor("workspace_entry.norm_s.weight", {kHc, kH}, rand_f32(kSH, 0.15f)));
    tensors.push_back(make_f32_tensor("workspace_entry.norm_a.weight", {kHc, kH}, rand_f32(kSH, 0.15f)));
    tensors.push_back(make_bf16_tensor("workspace_entry.entry_a_t", {2 * kSH, rank}, rand_bf16(static_cast<size_t>(2 * kSH) * rank, 0.02f)));
    tensors.push_back(make_bf16_tensor("workspace_entry.entry_b_t", {rank, kSH}, rand_bf16(static_cast<size_t>(rank) * kSH, 0.05f)));

    for (int p = 1; p < num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        if (use_raw_gate_fallback) {
            tensors.push_back(make_f32_tensor(pfx + "gs", {kHc, kH}, rand_f32(kSH, 0.4f)));
            tensors.push_back(make_f32_tensor(pfx + "gm", {kHc, kH}, rand_f32(kSH, 0.3f)));
        } else {
            auto gs = rand_f32(kSH, 0.4f);
            for (float& v : gs) v = std::tanh(v);
            auto gm = rand_f32(kSH, 0.3f);
            for (float& v : gm) v = std::tanh(v);
            tensors.push_back(make_f32_tensor(pfx + "gs_tanh", {kHc, kH}, gs));
            tensors.push_back(make_f32_tensor(pfx + "gm_tanh", {kHc, kH}, gm));
        }
    }

    for (int lid : mixer_layers) {
        const std::string mpfx = "mixer." + std::to_string(lid) + ".";
        tensors.push_back(make_f32_tensor(mpfx + "norm.weight", {kHc, kH}, rand_f32(kSH, 0.15f)));
        tensors.push_back(make_bf16_tensor(mpfx + "mix_a_t", {kSH, rank}, rand_bf16(static_cast<size_t>(kSH) * rank, 0.025f)));
        tensors.push_back(make_bf16_tensor(mpfx + "mix_b_t", {rank, kSH}, rand_bf16(static_cast<size_t>(rank) * kSH, 0.05f)));

        for (int p = 1; p < num_passes; ++p) {
            const std::string ppfx = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            if (use_raw_gate_fallback) {
                tensors.push_back(make_f32_tensor(ppfx + "gamma", {kHc, kH}, rand_f32(kSH, 0.3f)));
                tensors.push_back(make_f32_tensor(ppfx + "one_plus_dkappa", {kHc, kH}, rand_f32(kSH, 0.2f, 1.0f)));
            } else {
                auto gm = rand_f32(kSH, 0.3f);
                for (float& v : gm) v = std::tanh(v);
                auto dk = rand_f32(kSH, 0.2f);
                for (float& v : dk) v = 1.0f + std::tanh(v);
                tensors.push_back(make_f32_tensor(ppfx + "gamma_tanh", {kHc, kH}, gm));
                tensors.push_back(make_f32_tensor(ppfx + "one_plus_dkappa_tanh", {kHc, kH}, dk));
            }
        }
    }

    write_safetensors(bundle_dir / "loop_adapter_mlx.safetensors", tensors);
}

bool verify_adapter_against_cpu(
    optc::LoopAdapter& adapter,
    const HostLoopWeights& hw,
    const std::vector<int>& test_Ts,
    const char* label
) {
    const int max_T = *std::max_element(test_Ts.begin(), test_Ts.end());
    adapter.allocate_scratch(max_T);

    __nv_bfloat16* d_anchor_in = nullptr;
    __nv_bfloat16* d_s_prev_in = nullptr;
    __nv_bfloat16* d_x         = nullptr;
    const size_t max_bytes = static_cast<size_t>(max_T) * kSH * sizeof(__nv_bfloat16);
    check_cuda(cudaMalloc(&d_anchor_in, max_bytes), "malloc d_anchor_in");
    check_cuda(cudaMalloc(&d_s_prev_in, max_bytes), "malloc d_s_prev_in");
    check_cuda(cudaMalloc(&d_x, max_bytes), "malloc d_x");

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "stream create");

    std::mt19937 rng(20261215u);
    std::normal_distribution<float> nd(0.0f, 1.2f);

    bool all_ok = true;
    for (int T : test_Ts) {
        const size_t elems = static_cast<size_t>(T) * kSH;
        const size_t bytes = elems * sizeof(uint16_t);
        std::vector<uint16_t> h_anchor(elems), h_s_prev(elems), h_x_init(elems), h_gpu_out(elems);
        for (size_t i = 0; i < elems; ++i) {
            h_anchor[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng));
            h_s_prev[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng));
            h_x_init[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng));
        }

        check_cuda(cudaMemcpyAsync(d_anchor_in, h_anchor.data(), bytes, cudaMemcpyHostToDevice, st), "H2D anchor");
        check_cuda(cudaMemcpyAsync(d_s_prev_in, h_s_prev.data(), bytes, cudaMemcpyHostToDevice, st), "H2D s_prev");
        adapter.save_anchor(d_anchor_in, T, st);
        adapter.save_s_prev(d_s_prev_in, T, st);

        for (int p = 1; p < hw.cfg.num_passes; ++p) {
            // 1) WorkspaceEntry parity
            adapter.apply_workspace_entry(d_x, p, T, st);
            check_cuda(cudaMemcpyAsync(h_gpu_out.data(), d_x, bytes, cudaMemcpyDeviceToHost, st), "D2H entry");
            check_cuda(cudaStreamSynchronize(st), "sync entry");

            auto ref_entry = cpu_workspace_entry_fp64(hw, h_anchor, h_s_prev, p, T);
            auto st_entry  = compare_bf16(ref_entry, h_gpu_out);
            const bool ok_e = (st_entry.non_finite == 0) && (st_entry.cos_sim > 0.9998) && (st_entry.max_abs < 0.12);
            std::printf("[%s] WorkspaceEntry T=%3d pass=%d : max_abs=%.5f rmse=%.6f cos=%.8f %s\n",
                        label, T, p, st_entry.max_abs, st_entry.rmse, st_entry.cos_sim, ok_e ? "PASS" : "FAIL");
            if (!ok_e) all_ok = false;

            // 2) CrossPassMixer parity (all mixer layers for T <= 32, first+last for T=128)
            for (size_t mi = 0; mi < hw.cfg.mixer_layers.size(); ++mi) {
                if (T > 32 && mi > 0 && mi + 1 < hw.cfg.mixer_layers.size()) continue;
                const int lid = hw.cfg.mixer_layers[mi];
                check_cuda(cudaMemcpyAsync(d_x, h_x_init.data(), bytes, cudaMemcpyHostToDevice, st), "H2D x_init");
                adapter.apply_cross_pass_mixer(d_x, lid, p, T, st);
                check_cuda(cudaMemcpyAsync(h_gpu_out.data(), d_x, bytes, cudaMemcpyDeviceToHost, st), "D2H mixer");
                check_cuda(cudaStreamSynchronize(st), "sync mixer");

                auto ref_mix = cpu_cross_pass_mixer_fp64(hw, h_x_init, h_s_prev, lid, p, T);
                auto st_mix  = compare_bf16(ref_mix, h_gpu_out);
                const bool ok_m = (st_mix.non_finite == 0) && (st_mix.cos_sim > 0.9998) && (st_mix.max_abs < 0.12);
                std::printf("[%s] CrossPassMixer T=%3d pass=%d L=%2d : max_abs=%.5f rmse=%.6f cos=%.8f %s\n",
                            label, T, p, lid, st_mix.max_abs, st_mix.rmse, st_mix.cos_sim, ok_m ? "PASS" : "FAIL");
                if (!ok_m) all_ok = false;
            }
        }
    }

    // 3) Async CrossPassMixer (`st_aux` precompute + `st_main` finish) Bit-Exact Parity & Dual-Stream CUDA Graph Replay
    {
        cudaStream_t st_aux = nullptr;
        check_cuda(cudaStreamCreate(&st_aux), "create st_aux");
        for (int T : {1, 8, 16, 32}) {
            if (T > max_T) continue;
            const size_t elems = static_cast<size_t>(T) * kSH;
            const size_t bytes = elems * sizeof(uint16_t);
            std::vector<uint16_t> h_a(elems), h_s(elems), h_eager(elems), h_async(elems), h_graph(elems);
            for (size_t i = 0; i < elems; ++i) {
                h_a[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng));
                h_s[i] = optc::loop_detail::f32_to_bf16_rn_host(nd(rng));
            }
            check_cuda(cudaMemcpyAsync(d_anchor_in, h_a.data(), bytes, cudaMemcpyHostToDevice, st), "H2D g_a");
            check_cuda(cudaMemcpyAsync(d_s_prev_in, h_s.data(), bytes, cudaMemcpyHostToDevice, st), "H2D g_s");
            check_cuda(cudaStreamSynchronize(st), "sync pre-graph");

            const int lid = hw.cfg.mixer_layers.front();
            // Eager synchronous run
            adapter.save_anchor(d_anchor_in, T, st);
            adapter.save_s_prev(d_s_prev_in, T, st);
            adapter.apply_workspace_entry(d_x, 1, T, st);
            adapter.apply_cross_pass_mixer(d_x, lid, 1, T, st);
            check_cuda(cudaMemcpyAsync(h_eager.data(), d_x, bytes, cudaMemcpyDeviceToHost, st), "D2H eager");
            check_cuda(cudaStreamSynchronize(st), "sync eager");

            // Eager dual-stream async CrossPassMixer run (must be bit-exact vs sync!)
            check_cuda(cudaMemsetAsync(d_x, 0, bytes, st), "zero d_x async");
            adapter.save_anchor(d_anchor_in, T, st);
            adapter.save_s_prev(d_s_prev_in, T, st);
            adapter.apply_workspace_entry(d_x, 1, T, st);
            cudaEvent_t ev_after_entry = nullptr;
            check_cuda(cudaEventCreateWithFlags(&ev_after_entry, cudaEventDisableTiming), "ev_after_entry");
            check_cuda(cudaEventRecord(ev_after_entry, st), "rec after_entry");
            check_cuda(cudaStreamWaitEvent(st_aux, ev_after_entry, 0), "wait after_entry");
            adapter.launch_mixer_precompute_async(lid, 1, T, st_aux, /*wait_s_prev=*/false);
            adapter.launch_mixer_finish(d_x, lid, 1, T, st, /*wait_precompute=*/true);
            check_cuda(cudaMemcpyAsync(h_async.data(), d_x, bytes, cudaMemcpyDeviceToHost, st), "D2H async");
            check_cuda(cudaStreamSynchronize(st), "sync async");
            const bool async_exact = (h_eager == h_async);

            // Dual-stream CUDA Graph capture + replay (fork st -> st_aux -> join st)
            check_cuda(cudaMemsetAsync(d_x, 0, bytes, st), "zero d_x graph");
            check_cuda(cudaStreamSynchronize(st), "sync zero");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin capture");
            adapter.save_anchor(d_anchor_in, T, st);
            adapter.save_s_prev(d_s_prev_in, T, st);
            adapter.apply_workspace_entry(d_x, 1, T, st);
            check_cuda(cudaEventRecord(ev_after_entry, st), "rec cap");
            check_cuda(cudaStreamWaitEvent(st_aux, ev_after_entry, 0), "wait cap");
            adapter.launch_mixer_precompute_async(lid, 1, T, st_aux, /*wait_s_prev=*/false);
            adapter.launch_mixer_finish(d_x, lid, 1, T, st, /*wait_precompute=*/true);
            check_cuda(cudaStreamEndCapture(st, &graph), "end capture");
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
            check_cuda(cudaGraphLaunch(exec, st), "launch graph");
            check_cuda(cudaMemcpyAsync(h_graph.data(), d_x, bytes, cudaMemcpyDeviceToHost, st), "D2H graph");
            check_cuda(cudaStreamSynchronize(st), "sync graph");
            check_cuda(cudaGraphExecDestroy(exec), "destroy exec");
            check_cuda(cudaGraphDestroy(graph), "destroy graph");
            check_cuda(cudaEventDestroy(ev_after_entry), "destroy ev_after_entry");

            const bool graph_exact = (h_eager == h_graph);
            std::printf("[%s] Async+CudaGraphReplay T=%3d : async_bit_exact=%s graph_bit_exact=%s\n",
                        label, T, async_exact ? "PASS" : "FAIL", graph_exact ? "PASS" : "FAIL");
            if (!async_exact || !graph_exact) all_ok = false;
        }
        check_cuda(cudaStreamDestroy(st_aux), "destroy st_aux");
    }

    check_cuda(cudaStreamDestroy(st), "destroy stream");
    check_cuda(cudaFree(d_x), "free d_x");
    check_cuda(cudaFree(d_s_prev_in), "free d_s_prev_in");
    check_cuda(cudaFree(d_anchor_in), "free d_anchor_in");
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    std::string real_loop_dir;
    int real_depth = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--loop-dir" && i + 1 < argc) {
            real_loop_dir = argv[++i];
        } else if (a == "--depth" && i + 1 < argc) {
            real_depth = std::atoi(argv[++i]);
        }
    }

    bool ok = true;
    const auto tmp_root = std::filesystem::temp_directory_path() / "optc_loop_adapter_unit_tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);

    try {
        // --------------------------------------------------------------------
        // Test 1: Synthetic default_t3 (`rms_match`, `delta_rms_match=true`, `*_tanh` gates)
        //         Auto-resolved from `<tmp_root>/mlx/default_t3`
        // --------------------------------------------------------------------
        const auto t3_dir = tmp_root / "mlx" / "default_t3";
        write_synthetic_sidecar(t3_dir, /*num_passes=*/3, {15, 19, 23, 27},
                                /*mul_ref_rms=*/false, /*delta_rms_match=*/true,
                                /*use_raw_gate_fallback=*/false, /*seed=*/101u);

        optc::LoopAdapter adapter_t3;
        if (!adapter_t3.load(tmp_root.string(), 3)) {
            std::fprintf(stderr, "FAIL: adapter_t3.load failed: %s\n", adapter_t3.last_error().c_str());
            return 1;
        }
        if (adapter_t3.num_passes() != 3 || adapter_t3.core_start() != 12 || adapter_t3.core_end() != 28 ||
            !adapter_t3.is_mixer_layer(15) || !adapter_t3.is_mixer_layer(27) || adapter_t3.is_mixer_layer(12)) {
            std::fprintf(stderr, "FAIL: unexpected config/mixer_layer flags on adapter_t3\n");
            return 1;
        }
        std::printf("[synthetic-t3] Loaded from %s (weights=%.2f MiB)\n",
                    adapter_t3.resolved_dir().c_str(),
                    static_cast<double>(adapter_t3.weight_vram_bytes()) / (1024.0 * 1024.0));

        auto hw_t3 = load_host_weights(t3_dir, 3);
        if (!verify_adapter_against_cpu(adapter_t3, hw_t3, {1, 2, 4, 8, 12, 16, 32, 128}, "synthetic-t3")) {
            ok = false;
        }

        // Cold-L2 Microbenchmark of Loop-2 Pass (1x WorkspaceEntry + 4x CrossPassMixer) & Mixer Finish-only cost
        {
            const size_t l2_bytes = 128ULL << 20;
            uint8_t* d_l2 = nullptr;
            __nv_bfloat16 *d_a = nullptr, *d_s = nullptr, *d_x = nullptr;
            check_cuda(cudaMalloc(&d_l2, l2_bytes), "malloc l2");
            check_cuda(cudaMalloc(&d_a, 16ULL * kSH * sizeof(__nv_bfloat16)), "malloc bench a");
            check_cuda(cudaMalloc(&d_s, 16ULL * kSH * sizeof(__nv_bfloat16)), "malloc bench s");
            check_cuda(cudaMalloc(&d_x, 16ULL * kSH * sizeof(__nv_bfloat16)), "malloc bench x");
            check_cuda(cudaMemset(d_a, 0x3c, 16ULL * kSH * sizeof(__nv_bfloat16)), "init a");
            check_cuda(cudaMemset(d_s, 0x3c, 16ULL * kSH * sizeof(__nv_bfloat16)), "init s");
            check_cuda(cudaMemset(d_x, 0x3c, 16ULL * kSH * sizeof(__nv_bfloat16)), "init x");

            cudaStream_t st = nullptr;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            check_cuda(cudaStreamCreate(&st), "bench stream");
            check_cuda(cudaEventCreate(&ev0), "bench ev0");
            check_cuda(cudaEventCreate(&ev1), "bench ev1");

            std::printf("\n=== Cold-L2 Loop-2 Overhead Microbench (OPTC_LOOP_TC_SMALL_T=%d, OPTC_LOOP_MIXER_ASYNC=%d) ===\n",
                        optc::loop_kernels::loop_tc_small_t_enabled() ? 1 : 0,
                        optc::loop_kernels::loop_mixer_async_enabled() ? 1 : 0);
            std::printf("  T | Entry (us) | 4xMixerSync (us) | 4xFinishOnly (us) | TotalSync (ms) | TotalAsync (ms) | AsyncSave (ms)\n");
            std::printf("----+------------+------------------+-------------------+----------------+-----------------+---------------\n");

            for (int T : {1, 4, 8, 12, 16}) {
                adapter_t3.save_anchor(d_a, T, st);
                adapter_t3.save_s_prev(d_s, T, st);
                for (int w = 0; w < 3; ++w) {
                    adapter_t3.apply_workspace_entry(d_x, 1, T, st);
                    for (int lid : {15, 19, 23, 27}) adapter_t3.apply_cross_pass_mixer(d_x, lid, 1, T, st);
                }
                check_cuda(cudaStreamSynchronize(st), "bench warmup");

                constexpr int ITERS = 25;
                double us_entry = 0.0, us_4mix = 0.0, us_4fin = 0.0;
                for (int it = 0; it < ITERS; ++it) {
                    check_cuda(cudaMemsetAsync(d_l2, it & 0xff, l2_bytes, st), "flush l2");
                    check_cuda(cudaEventRecord(ev0, st), "ev0 e");
                    adapter_t3.apply_workspace_entry(d_x, 1, T, st);
                    check_cuda(cudaEventRecord(ev1, st), "ev1 e");
                    check_cuda(cudaEventSynchronize(ev1), "sync e");
                    float ms = 0.0f; check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "el e");
                    us_entry += ms * 1000.0;

                    check_cuda(cudaMemsetAsync(d_l2, (it + 1) & 0xff, l2_bytes, st), "flush l2 m");
                    check_cuda(cudaEventRecord(ev0, st), "ev0 m");
                    for (int lid : {15, 19, 23, 27}) adapter_t3.apply_cross_pass_mixer(d_x, lid, 1, T, st);
                    check_cuda(cudaEventRecord(ev1, st), "ev1 m");
                    check_cuda(cudaEventSynchronize(ev1), "sync m");
                    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "el m");
                    us_4mix += ms * 1000.0;

                    check_cuda(cudaMemsetAsync(d_l2, (it + 2) & 0xff, l2_bytes, st), "flush l2 f");
                    check_cuda(cudaEventRecord(ev0, st), "ev0 f");
                    for (int lid : {15, 19, 23, 27}) adapter_t3.launch_mixer_finish(d_x, lid, 1, T, st, false);
                    check_cuda(cudaEventRecord(ev1, st), "ev1 f");
                    check_cuda(cudaEventSynchronize(ev1), "sync f");
                    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "el f");
                    us_4fin += ms * 1000.0;
                }
                us_entry /= ITERS;
                us_4mix  /= ITERS;
                us_4fin  /= ITERS;
                const double tot_sync_ms  = (us_entry + us_4mix) / 1000.0;
                const double tot_async_ms = (us_entry + us_4fin) / 1000.0;
                std::printf(" %2d | %10.1f | %16.1f | %17.1f | %14.3f | %15.3f | %+14.3f\n",
                            T, us_entry, us_4mix, us_4fin, tot_sync_ms, tot_async_ms, tot_async_ms - tot_sync_ms);
            }

            check_cuda(cudaEventDestroy(ev1), "ev1 d");
            check_cuda(cudaEventDestroy(ev0), "ev0 d");
            check_cuda(cudaStreamDestroy(st), "st d");
            check_cuda(cudaFree(d_x), "free x");
            check_cuda(cudaFree(d_s), "free s");
            check_cuda(cudaFree(d_a), "free a");
            check_cuda(cudaFree(d_l2), "free l2");
        }

        // --------------------------------------------------------------------
        // Test 2: Synthetic fallback mode (`mul_ref_rms=true`, `delta_rms_match=false`, raw gates)
        //         Direct directory path loading
        // --------------------------------------------------------------------
        const auto fb_dir = tmp_root / "direct_fallback";
        write_synthetic_sidecar(fb_dir, /*num_passes=*/2, {15, 23},
                                /*mul_ref_rms=*/true, /*delta_rms_match=*/false,
                                /*use_raw_gate_fallback=*/true, /*seed=*/202u);

        optc::LoopAdapter adapter_fb;
        if (!adapter_fb.load(fb_dir.string(), 2)) {
            std::fprintf(stderr, "FAIL: adapter_fb.load failed: %s\n", adapter_fb.last_error().c_str());
            return 1;
        }
        auto hw_fb = load_host_weights(fb_dir, 2);
        if (!verify_adapter_against_cpu(adapter_fb, hw_fb, {1, 8, 32}, "synthetic-fb")) {
            ok = false;
        }

        // --------------------------------------------------------------------
        // Test 3: Optional real sidecar check (`--loop-dir <path>`)
        // --------------------------------------------------------------------
        if (!real_loop_dir.empty()) {
            optc::LoopAdapter real_adapter;
            if (!real_adapter.load(real_loop_dir, real_depth)) {
                std::fprintf(stderr, "FAIL: real_adapter.load(%s, %d) failed: %s\n",
                             real_loop_dir.c_str(), real_depth, real_adapter.last_error().c_str());
                ok = false;
            } else {
                const auto& rc = real_adapter.config();
                std::printf("[real-sidecar] Loaded %s : num_passes=%d core=[%d,%d) rank=%d/%d "
                            "mul_ref_rms=%d delta_rms_match=%d mixers=%zu weights=%.2f MiB\n",
                            real_adapter.resolved_dir().c_str(), rc.num_passes, rc.core_start, rc.core_end,
                            rc.entry_rank, rc.mixer_rank, int(rc.mul_ref_rms), int(rc.delta_rms_match),
                            rc.mixer_layers.size(),
                            static_cast<double>(real_adapter.weight_vram_bytes()) / (1024.0 * 1024.0));
                auto hw_real = load_host_weights(std::filesystem::path(real_adapter.resolved_dir()), real_depth);
                if (!verify_adapter_against_cpu(real_adapter, hw_real, {1, 8, 32, 128}, "real-sidecar")) {
                    ok = false;
                }
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", ex.what());
        ok = false;
    }

    std::filesystem::remove_all(tmp_root, ec);
    std::printf("\n=== test_loop_adapter_unit: %s ===\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
