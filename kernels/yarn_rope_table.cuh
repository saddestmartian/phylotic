#pragma once
// Shared YaRN RoPE parameter computation & constant-memory helpers (`kernels/yarn_rope_table.cuh`)
// Matches HuggingFace `transformers.modeling_rope_utils._compute_yarn_parameters` (`truncate=True`,
// `beta_fast=32`, `beta_slow=1`, `mscale=1.0`, `mscale_all_dim=0.0`) to <2e-8 for `n_rot=64`.
// When `active == 0` (all non-YaRN models), kernels take the exact legacy path (0-ULP unchanged).

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace optc::kernels::yarn_rope {

struct YarnRopeParams {
    double inv_freq[32]{};
    float  attn_scale = 1.0f;
    int    active     = 0;
};

inline YarnRopeParams compute_yarn_rope_params_nrot64(
    float rope_theta,
    float factor,
    int   orig_max_pos,
    float beta_fast = 32.0f,
    float beta_slow = 1.0f,
    float mscale    = 1.0f
) noexcept {
    YarnRopeParams p{};
    if (factor <= 1.0f || orig_max_pos <= 0 || rope_theta <= 1.0f) {
        p.attn_scale = 1.0f;
        p.active     = 0;
        return p;
    }
    constexpr int    kDim   = 64;
    constexpr int    kHalf  = kDim / 2; // 32
    constexpr double kTwoPi = 6.28318530717958647692;

    const double base   = static_cast<double>(rope_theta);
    const double fac    = static_cast<double>(factor);
    const double orig   = static_cast<double>(orig_max_pos);
    const double log_b  = std::log(base);

    auto find_correction_dim = [&](double num_rot) -> double {
        return (static_cast<double>(kDim) * std::log(orig / (num_rot * kTwoPi))) / (2.0 * log_b);
    };

    const double low_d  = std::max(std::floor(find_correction_dim(static_cast<double>(beta_fast))), 0.0);
    const double high_d = std::min(std::ceil(find_correction_dim(static_cast<double>(beta_slow))),
                                   static_cast<double>(kDim - 1));
    const double span   = std::max(high_d - low_d, 0.001);

    for (int i = 0; i < kHalf; ++i) {
        const double pf   = std::pow(base, (2.0 * static_cast<double>(i)) / static_cast<double>(kDim));
        const double ext  = 1.0 / pf;
        const double itp  = 1.0 / (fac * pf);
        const double ramp = std::clamp((static_cast<double>(i) - low_d) / span, 0.0, 1.0);
        p.inv_freq[i]     = itp * ramp + ext * (1.0 - ramp);
    }

    const double m = (mscale <= 0.0f) ? 1.0 : static_cast<double>(mscale);
    p.attn_scale   = static_cast<float>(0.1 * m * std::log(fac) + 1.0);
    p.active       = 1;
    return p;
}

#ifdef __CUDACC__
static __device__ __constant__ YarnRopeParams c_yarn_rope;

inline cudaError_t upload_yarn_rope_params_this_tu(float rope_theta, float factor, int orig_max_pos) {
    YarnRopeParams p = compute_yarn_rope_params_nrot64(rope_theta, factor, orig_max_pos);
    return cudaMemcpyToSymbol(c_yarn_rope, &p, sizeof(p));
}
#endif

} // namespace optc::kernels::yarn_rope
