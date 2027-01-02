#pragma once
// Shared D=128 KV Compression Codecs (K4V4 + 2-Bit DEFECT H128) & HF-Exact YaRN RoPE
// (`kernels/shared_d128_kv_codecs.cuh`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, CUDA 13.2)
//
// Serves BOTH Runner #7 (`minimax_m2`: 48Q/8KV D=128, full-proj QK-norm, partial RoPE rot=64)
// AND Runner #6 (`afmoe`: 32Q/48Q / 8KV D=128, per-head QK-norm, SWA RoPE rot=128 + Global NoPE).
//
// Memory footprints per head-token (K + V total; average per K/V tensor in parens):
//   - BF16   : 512 B K+V (256 B/tensor)
//   - K8V8   : 264 B K+V (132 B/tensor)
//   - K4V4   : 136 B K+V ( 68 B/tensor -> 1.94x smaller than K8V8; 200K MiniMax = 12.87 GiB!)
//   - K4V2   : 102 B K+V ( 51 B/tensor -> 4-bit H128 K + 2-bit H128 V; 128K MiniMax = 6.18 GiB, 200K = 9.65 GiB!)
//   - DEFECT :  68 B K+V ( 34 B/tensor -> 3.88x smaller than K8V8; 200K MiniMax =  6.43 GiB!)
//
// Mathematical & Hardware Invariants:
//   - Orthogonal Rademacher-Hadamard transform `Q_rot = H128 * (D_128 * Q)`:
//       `dot(Q_rot, K_rot) == dot(Q, K)` (exact orthogonality; K NEVER needs inverse FWHT in dot loop!)
//       `sum_j p_j V_j == D_128 * (H128 * sum_j p_j V_rot_j)` (inverse FWHT happens ONCE on final 128-elem O!)
//   - GQA-aware Split-KV T=1 decode & Causal Prefill: 1 CTA per (split/tok, kv_head) shares a single
//     coalesced SMEM tile load across all `gqa = n_q / n_kv` Q heads (6x KV bandwidth cut on MiniMax-M2.7!).
//   - HF-Exact YaRN (`transformers.modeling_rope_utils._compute_yarn_parameters`) for arbitrary even
//     `rotary_dim` in [2..128] (including 64 and 128) with 2M-safe double-precision phase reduction.
//   - Strictly 0 B stack frame, 0 B spill stores/loads, <= 8 KiB static SMEM, 0 SASS `[R+UR]` traps!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace optc::d128_kv {

// ============================================================================
// Codec Enumeration & Exact Memory Sizing Helpers
// ============================================================================
enum class KvCodecKind : uint8_t {
    BF16   = 0,
    K8V8   = 1,
    K4V4   = 2,
    DEFECT = 3,
    K4V2   = 4,
};

static constexpr int kHeadDim            = 128;
static constexpr int kK4V4U32PerHead     = 16;  // 16 * 4 B = 64 B (128 x 4-bit offset-8)
static constexpr int kDefectU32PerHead   = 8;   //  8 * 4 B = 32 B (128 x 2-bit Lloyd-Max)
static constexpr int kDefaultCodecSplits = 32;  // 32 splits x 8 KV heads = 256 CTAs on 170-SM RTX 5090

__host__ __device__ constexpr size_t kv_k_data_bytes_per_head_token(KvCodecKind kind) noexcept {
    switch (kind) {
        case KvCodecKind::BF16:   return 256ULL;
        case KvCodecKind::K8V8:   return 128ULL;
        case KvCodecKind::K4V4:   return 64ULL;
        case KvCodecKind::K4V2:   return 64ULL;
        case KvCodecKind::DEFECT: return 32ULL;
    }
    return 128ULL;
}

__host__ __device__ constexpr size_t kv_v_data_bytes_per_head_token(KvCodecKind kind) noexcept {
    switch (kind) {
        case KvCodecKind::BF16:   return 256ULL;
        case KvCodecKind::K8V8:   return 128ULL;
        case KvCodecKind::K4V4:   return 64ULL;
        case KvCodecKind::K4V2:   return 32ULL;
        case KvCodecKind::DEFECT: return 32ULL;
    }
    return 128ULL;
}

__host__ __device__ constexpr size_t kv_k_scale_bytes_per_head_token(KvCodecKind kind) noexcept {
    switch (kind) {
        case KvCodecKind::BF16:   return 0ULL;
        case KvCodecKind::K8V8:   return sizeof(float);  // 4 B
        case KvCodecKind::K4V4:   return sizeof(float);  // 4 B
        case KvCodecKind::K4V2:   return sizeof(float);  // 4 B
        case KvCodecKind::DEFECT: return sizeof(__half); // 2 B
    }
    return 0ULL;
}

__host__ __device__ constexpr size_t kv_v_scale_bytes_per_head_token(KvCodecKind kind) noexcept {
    switch (kind) {
        case KvCodecKind::BF16:   return 0ULL;
        case KvCodecKind::K8V8:   return sizeof(float);  // 4 B
        case KvCodecKind::K4V4:   return sizeof(float);  // 4 B
        case KvCodecKind::K4V2:   return sizeof(__half); // 2 B
        case KvCodecKind::DEFECT: return sizeof(__half); // 2 B
    }
    return 0ULL;
}

// Backward-compatible symmetric helpers (use `_k_` / `_v_` helpers above for asymmetric codecs like K4V2).
__host__ __device__ constexpr size_t kv_data_bytes_per_head_token(KvCodecKind kind) noexcept {
    return kv_k_data_bytes_per_head_token(kind);
}

__host__ __device__ constexpr size_t kv_scale_bytes_per_head_token(KvCodecKind kind) noexcept {
    return kv_k_scale_bytes_per_head_token(kind);
}

__host__ __device__ constexpr size_t kv_total_bytes_per_head_token_kv(KvCodecKind kind) noexcept {
    return kv_k_data_bytes_per_head_token(kind) + kv_k_scale_bytes_per_head_token(kind)
         + kv_v_data_bytes_per_head_token(kind) + kv_v_scale_bytes_per_head_token(kind);
}

// ============================================================================
// HF-Exact YaRN RoPE Parameters (`rotary_dim` in [2..128], even)
// Matches `transformers.modeling_rope_utils._compute_yarn_parameters` to <1e-7.
// ============================================================================
struct alignas(16) YarnD128Params {
    double inv_freq[64]{};
    float  attn_scale = 1.0f;
    int    rotary_dim = 64;
    int    active     = 0;
    int    _pad       = 0;
};

struct YarnD128Config {
    float factor         = 1.0f;
    int   orig_max_pos   = 0;
    float beta_fast      = 32.0f;
    float beta_slow      = 1.0f;
    float mscale         = 1.0f;
    float mscale_all_dim = 0.0f;
    bool  active         = false;
};

inline double yarn_get_mscale(double scale, double mscale_val) noexcept {
    if (scale <= 1.0) return 1.0;
    return 0.1 * mscale_val * std::log(scale) + 1.0;
}

inline YarnD128Params compute_yarn_d128_params(
    float rope_theta,
    int   rotary_dim,
    float factor,
    int   orig_max_pos,
    float beta_fast      = 32.0f,
    float beta_slow      = 1.0f,
    float mscale         = 1.0f,
    float mscale_all_dim = 0.0f
) noexcept {
    YarnD128Params p{};
    p.rotary_dim = rotary_dim;
    p.attn_scale = 1.0f;
    p.active     = 0;
    if (rope_theta <= 1.0f || rotary_dim <= 0 || rotary_dim > 128 || (rotary_dim & 1) != 0) {
        return p;
    }

    const int    half_dim = rotary_dim >> 1;
    const double dim_d    = static_cast<double>(rotary_dim);
    const double base     = static_cast<double>(rope_theta);

    // Always populate exact FP64 base inv_freq so native non-YaRN 64K-204.8K RoPE avoids
    // --use_fast_math powf/sinf phase drift even when factor <= 1.0f (active == 0)!
    for (int i = 0; i < half_dim; ++i) {
        p.inv_freq[i] = 1.0 / std::pow(base, (2.0 * static_cast<double>(i)) / dim_d);
    }
    if (factor <= 1.0f || orig_max_pos <= 0) {
        return p;
    }

    constexpr double kTwoPi = 6.28318530717958647692;
    const double fac   = static_cast<double>(factor);
    const double orig  = static_cast<double>(orig_max_pos);
    const double log_b = std::log(base);

    auto find_correction_dim = [&](double num_rot) -> double {
        return (dim_d * std::log(orig / (num_rot * kTwoPi))) / (2.0 * log_b);
    };

    // HF `truncate=True` correction range
    const double low_d  = std::max(std::floor(find_correction_dim(static_cast<double>(beta_fast))), 0.0);
    const double high_d = std::min(std::ceil(find_correction_dim(static_cast<double>(beta_slow))), dim_d - 1.0);
    const double span   = std::max(high_d - low_d, 0.001);

    for (int i = 0; i < half_dim; ++i) {
        const double ext  = p.inv_freq[i];
        const double itp  = ext / fac;
        const double ramp = std::clamp((static_cast<double>(i) - low_d) / span, 0.0, 1.0);
        p.inv_freq[i]     = itp * ramp + ext * (1.0 - ramp);
    }

    // HF attention_factor:
    //   if mscale > 0 and mscale_all_dim > 0: get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
    //   else:                                 get_mscale(factor, mscale > 0 ? mscale : 1.0)
    const double m_eff = (mscale > 0.0f) ? static_cast<double>(mscale) : 1.0;
    double attn_sc = yarn_get_mscale(fac, m_eff);
    if (mscale > 0.0f && mscale_all_dim > 0.0f) {
        attn_sc /= yarn_get_mscale(fac, static_cast<double>(mscale_all_dim));
    }
    p.attn_scale = static_cast<float>(attn_sc);
    p.active     = 1;
    return p;
}

inline YarnD128Config resolve_yarn_env_overrides(
    const YarnD128Config& meta_cfg,
    int default_orig_max_pos
) noexcept {
    YarnD128Config cfg = meta_cfg;
    if (cfg.orig_max_pos <= 0) cfg.orig_max_pos = default_orig_max_pos;

    auto read_env_f = [](const char* name, float& dst) -> bool {
        const char* v = std::getenv(name);
        if (!v || !*v) return false;
        char* endp = nullptr;
        const double parsed = std::strtod(v, &endp);
        if (endp == v || !std::isfinite(parsed)) return false;
        dst = static_cast<float>(parsed);
        return true;
    };
    auto read_env_i = [](const char* name, int& dst) -> bool {
        const char* v = std::getenv(name);
        if (!v || !*v) return false;
        char* endp = nullptr;
        const long long parsed = std::strtoll(v, &endp, 10);
        if (endp == v || parsed <= 0 || parsed > 16777216LL) return false;
        dst = static_cast<int>(parsed);
        return true;
    };

    float env_fac = 0.0f;
    if (read_env_f("OPTC_YARN_FACTOR", env_fac)) {
        cfg.factor = env_fac;
    }
    (void)read_env_i("OPTC_YARN_ORIG_MAX_POS", cfg.orig_max_pos);
    (void)read_env_f("OPTC_YARN_BETA_FAST", cfg.beta_fast);
    (void)read_env_f("OPTC_YARN_BETA_SLOW", cfg.beta_slow);
    (void)read_env_f("OPTC_YARN_MSCALE", cfg.mscale);
    (void)read_env_f("OPTC_YARN_MSCALE_ALL_DIM", cfg.mscale_all_dim);

    cfg.active = (cfg.factor > 1.0f && cfg.orig_max_pos > 0);
    return cfg;
}

// ============================================================================
// Device Primitives: Warp Reductions, Balanced Rademacher, Exact FWHT128,
// Offset-8 Symmetric INT4 (K4V4), Optimal Gaussian 2-Bit Lloyd-Max (DEFECT)
// ============================================================================
namespace detail {

static constexpr float    kAttnScaleD128      = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float    kAttnScaleD128Log2E = 0.12751742856262813f; // (1 / sqrt(128)) * log2(e)
static constexpr float    kNegInf             = -3.402823466e+38f;
static constexpr float    kLm2Thresh          = 0.9815988f;
static constexpr uint32_t kLm2LoBits          = 0x3EE7D2C5u; // +0.4527800f
static constexpr uint32_t kLm2HiBits          = 0x3FC1555Eu; // +1.5104176f

inline bool parse_env_bool_flag(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (!raw) return default_val;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw + std::strlen(raw);
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0) return default_val;

    auto eq_ci = [&](const char* lit) noexcept -> bool {
        const size_t n = std::strlen(lit);
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            char c = raw[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no") || eq_ci("f") || eq_ci("n")) return false;
    if (eq_ci("1") || eq_ci("true")  || eq_ci("on")  || eq_ci("yes") || eq_ci("t") || eq_ci("y")) return true;
    return default_val;
}

// XOR-swizzled SMEM offset for D=128 BF16 (16 chunks of 16B per row -> 0 bank conflicts on ldmatrix!)
__device__ __forceinline__ int swz128_chunk(int row, int c8) {
    return (c8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ void ldmatrix_x4_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

// Balanced deterministic Rademacher sign mask for D=128 (exact 64 +1s and 64 -1s!)
__device__ __forceinline__ float rademacher_sign_d128(int d) {
    const uint64_t m = (d < 64) ? 0xA5C3965A3C69A53Cull : 0x5A3C69A5C3965A63ull;
    return ((m >> (d & 63)) & 1ull) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void apply_rademacher_4(float (&v)[4], int d0) {
    v[0] *= rademacher_sign_d128(d0 + 0);
    v[1] *= rademacher_sign_d128(d0 + 1);
    v[2] *= rademacher_sign_d128(d0 + 2);
    v[3] *= rademacher_sign_d128(d0 + 3);
}

// Exact normalized FWHT-128 across 32 lanes x 4 consecutive dims/lane (`d = lane*4 + 0..3`).
// ZERO SMEM, 2 register butterflies + 5 warp XOR shuffles. Exact symmetric involution (H128 * H128 = I).
__device__ __forceinline__ void fwht128_warp_4(float (&v)[4], int lane, float extra_scale = 1.0f) {
    // Stage 0 (stride 1 within lane)
    {
        const float a0 = v[0], b0 = v[1];
        const float a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    // Stage 1 (stride 2 within lane)
    {
        const float a0 = v[0], b0 = v[2];
        const float a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    // Stages 2..6 (strides 4, 8, 16, 32, 64 across 32 warp lanes)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.08838834764831845f * extra_scale; // 1 / sqrt(128)
    v[0] *= sc; v[1] *= sc; v[2] *= sc; v[3] *= sc;
}

// Forward orthogonal transform: y = H128 * (D_128 * x)
__device__ __forceinline__ void hadamard_rademacher_fwd_warp_4(float (&v)[4], int lane) {
    apply_rademacher_4(v, lane * 4);
    fwht128_warp_4(v, lane, 1.0f);
}

// Inverse orthogonal transform: x = D_128 * (H128 * y) * extra_scale
__device__ __forceinline__ void hadamard_rademacher_inv_warp_4(
    float (&v)[4], int lane, float extra_scale = 1.0f
) {
    fwht128_warp_4(v, lane, extra_scale);
    apply_rademacher_4(v, lane * 4);
}

// ----------------------------------------------------------------------------
// K4V4 (D=128): Offset-8 symmetric INT4 (`q in [-7..+7]`, `u = q + 8 in [1..15]`)
//   - 4 dims/lane -> 1 uint16_t/lane -> 16 uint32_t (64 B) coalesced across warp!
//   - FP32 per-head scale (4 B)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float compute_k4v4_scale_warp_4(const float (&v)[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float ss   = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    amax = warp_max(amax);
    ss   = warp_sum(ss);
    const float rms     = sqrtf(ss * (1.0f / 128.0f));
    // Gaussian-optimal clip at 2.65*RMS when no extreme spike; preserves impulse/outlier heads!
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.65f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-8f);
}

__device__ __forceinline__ uint16_t pack4_s4_u16(const float (&v)[4], float inv_sc) {
    const uint32_t u0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[0] * inv_sc))) + 8);
    const uint32_t u1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[1] * inv_sc))) + 8);
    const uint32_t u2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[2] * inv_sc))) + 8);
    const uint32_t u3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[3] * inv_sc))) + 8);
    return static_cast<uint16_t>(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
}

__device__ __forceinline__ void store_warp_u16_as_u32x16(uint32_t* dst_u32, uint16_t val, int lane) {
    const uint32_t lo = static_cast<uint32_t>(val);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
    if ((lane & 1) == 0) {
        dst_u32[lane >> 1] = lo | (hi << 16);
    }
}

__device__ __forceinline__ void unpack4_s4_u16(uint32_t u16, float (&out)[4]) {
    out[0] = static_cast<float>(static_cast<int>((u16      ) & 0xFu) - 8);
    out[1] = static_cast<float>(static_cast<int>((u16 >>  4) & 0xFu) - 8);
    out[2] = static_cast<float>(static_cast<int>((u16 >>  8) & 0xFu) - 8);
    out[3] = static_cast<float>(static_cast<int>((u16 >> 12) & 0xFu) - 8);
}

// ----------------------------------------------------------------------------
// 2-Bit DEFECT (H128): Optimal Gaussian Lloyd-Max 2-bit + FP16 RMS Scale
//   - 4 dims/lane -> 1 uint8_t/lane -> 8 uint32_t (32 B) coalesced across warp!
//   - FP16 per-head scale (2 B)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float compute_defect_rms_warp_4(const float (&v)[4]) {
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    ss = warp_sum(ss);
    return fminf(fmaxf(sqrtf(ss * (1.0f / 128.0f)), 1e-6f), 43000.0f);
}

__device__ __forceinline__ uint8_t pack4_lm2_u8(const float (&v)[4], float inv_sigma) {
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = v[i] * inv_sigma;
        const uint32_t code = (u >= 0.0f ? 2u : 0u) | (fabsf(u) >= kLm2Thresh ? 1u : 0u);
        packed |= (code << (2 * i));
    }
    return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ void store_warp_u8_as_u32x8(uint32_t* dst_u32, uint8_t val, int lane) {
    const uint32_t b0  = static_cast<uint32_t>(val);
    const uint32_t b1  = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t p01 = b0 | (b1 << 8);
    const uint32_t p23 = __shfl_xor_sync(0xFFFFFFFFu, p01, 2);
    if ((lane & 3) == 0) {
        dst_u32[lane >> 2] = p01 | (p23 << 16);
    }
}

__device__ __forceinline__ float decode_lm2_1(uint32_t code2) {
    const uint32_t mag  = (code2 & 1u) ? kLm2HiBits : kLm2LoBits;
    const uint32_t sign = ((~code2) & 2u) << 30;
    return __uint_as_float(mag | sign);
}

__device__ __forceinline__ void unpack4_lm2_u8(uint32_t u8, float (&out)[4]) {
    out[0] = decode_lm2_1((u8     ) & 3u);
    out[1] = decode_lm2_1((u8 >> 2) & 3u);
    out[2] = decode_lm2_1((u8 >> 4) & 3u);
    out[3] = decode_lm2_1((u8 >> 6) & 3u);
}

// Fast 8-dim dequantize straight into 16B BF16 `uint4` for XOR-swizzled TC SMEM tiles
__device__ __forceinline__ uint4 unpack8_s4_scaled_bf16x8(uint32_t w, float sc) {
    auto pair_bf16 = [&](uint32_t lo_nib, uint32_t hi_nib) -> uint32_t {
        const float f0 = static_cast<float>(static_cast<int>(lo_nib) - 8) * sc;
        const float f1 = static_cast<float>(static_cast<int>(hi_nib) - 8) * sc;
        const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&b);
    };
    return make_uint4(
        pair_bf16((w      ) & 0xFu, (w >>  4) & 0xFu),
        pair_bf16((w >>  8) & 0xFu, (w >> 12) & 0xFu),
        pair_bf16((w >> 16) & 0xFu, (w >> 20) & 0xFu),
        pair_bf16((w >> 24) & 0xFu, (w >> 28) & 0xFu));
}

__device__ __forceinline__ uint4 unpack8_lm2_scaled_bf16x8(uint16_t w, float sc) {
    const uint32_t u = static_cast<uint32_t>(w);
    auto pair_bf16 = [&](uint32_t c0, uint32_t c1) -> uint32_t {
        const float f0 = decode_lm2_1(c0) * sc;
        const float f1 = decode_lm2_1(c1) * sc;
        const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&b);
    };
    return make_uint4(
        pair_bf16((u      ) & 3u, (u >>  2) & 3u),
        pair_bf16((u >>  4) & 3u, (u >>  6) & 3u),
        pair_bf16((u >>  8) & 3u, (u >> 10) & 3u),
        pair_bf16((u >> 12) & 3u, (u >> 14) & 3u));
}

// ----------------------------------------------------------------------------
// 2M-Safe Double-Precision Phase Reduction & Warp Neox RoPE (rotary_dim = 0/32/64/128)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void rope_sincos_f64(
    int pos, double inv_freq, float& s_out, float& c_out
) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double turns = static_cast<double>(pos) * inv_freq * kInvTwoPi;
    const double red   = (turns - rint(turns)) * kTwoPi;
    sincosf(static_cast<float>(red), &s_out, &c_out);
}

// Applies Neox RoPE on 4 consecutive dims/lane (`d = lane*4 + 0..3`).
// Fast register-only shuffle for `rotary_dim in {0, 8, 16, 32, 64, 128}` (zero SMEM!).
// Uses exact FP64 inv_freq + 2M-safe FP64 phase reduction for BOTH YaRN and native non-YaRN paths
// so 128K-204.8K+ positions have zero --use_fast_math powf/sinf phase drift!
__device__ __forceinline__ void apply_neox_rope_warp_4(
    float (&v)[4],
    int lane,
    int pos,
    int rotary_dim,
    float rope_theta,
    const YarnD128Params* __restrict__ yarn_params
) {
    if (rotary_dim <= 0) return;

    const bool  has_table = (yarn_params != nullptr && yarn_params->rotary_dim == rotary_dim);
    const bool  yarn_on   = (has_table && yarn_params->active != 0);
    const float attn_sc   = yarn_on ? yarn_params->attn_scale : 1.0f;

    // Warp XOR mask for half-rotation: valid for rotary_dim in {8, 16, 32, 64, 128}
    const int  half_rot   = rotary_dim >> 1;
    const int  half_lanes = half_rot >> 2;
    const int  rot_lanes  = rotary_dim >> 2;
    const bool in_rot     = (lane < rot_lanes);
    const bool is_hi      = (lane >= half_lanes);
    const int  pair_base  = (lane & (half_lanes - 1)) * 4;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, v[k], half_lanes);
        if (in_rot) {
            const int pair_idx = pair_base + k;
            const double inv_f = has_table
                ? __ldg(&yarn_params->inv_freq[pair_idx])
                : pow(static_cast<double>(rope_theta),
                      -2.0 * static_cast<double>(pair_idx) / static_cast<double>(rotary_dim));
            float s, c;
            rope_sincos_f64(pos, inv_f, s, c);
            if (yarn_on) {
                s *= attn_sc;
                c *= attn_sc;
            } else {
                // Match PyTorch MiniMaxM2RotaryEmbedding / AfmoeRotaryEmbedding BF16 cos/sin cast
                c = __bfloat162float(__float2bfloat16(c));
                s = __bfloat162float(__float2bfloat16(s));
            }
            const float x0 = is_hi ? partner : v[k];
            const float x1 = is_hi ? v[k]    : partner;
            v[k] = is_hi ? fmaf(x1, c, x0 * s) : fmaf(x0, c, -x1 * s);
        }
    }
}

// Warp-level load/store of 4 BF16 dims/lane (`uint2` = 8 bytes/lane = 256 B coalesced!)
__device__ __forceinline__ void load_bf16_4(const __nv_bfloat16* row, int lane, float (&out)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row + lane * 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ void store_bf16_4(__nv_bfloat16* row, int lane, const float (&v)[4]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(row + lane * 4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1));
}

// Encode & store 128-dim K and V vectors into the chosen KV codec at `(slot, kvh)`
template <KvCodecKind CODEC>
__device__ __forceinline__ void encode_store_kv_warp_4(
    float (&kf)[4],
    float (&vf)[4],
    int lane,
    void* __restrict__ K_cache,
    void* __restrict__ K_sc,
    void* __restrict__ V_cache,
    void* __restrict__ V_sc,
    size_t head_tok_idx
) {
    if constexpr (CODEC == KvCodecKind::BF16) {
        __nv_bfloat16* kd = reinterpret_cast<__nv_bfloat16*>(K_cache) + head_tok_idx * 128ULL;
        __nv_bfloat16* vd = reinterpret_cast<__nv_bfloat16*>(V_cache) + head_tok_idx * 128ULL;
        store_bf16_4(kd, lane, kf);
        store_bf16_4(vd, lane, vf);
    } else if constexpr (CODEC == KvCodecKind::K8V8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] = __bfloat162float(__float2bfloat16(kf[i]));
        const float km = warp_max(fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3]))));
        const float vm = warp_max(fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))));
        const float ksc = fmaxf(km * (1.0f / 448.0f), 1e-8f);
        const float vsc = fmaxf(vm * (1.0f / 448.0f), 1e-8f);
        if (lane == 0) {
            reinterpret_cast<float*>(K_sc)[head_tok_idx] = ksc;
            reinterpret_cast<float*>(V_sc)[head_tok_idx] = vsc;
        }
        const float ik = 1.0f / ksc;
        const float iv = 1.0f / vsc;
        const uint32_t kp =
              static_cast<uint32_t>(f32_to_fp8_e4m3(kf[0] * ik))
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(kf[1] * ik)) << 8)
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(kf[2] * ik)) << 16)
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(kf[3] * ik)) << 24);
        const uint32_t vp =
              static_cast<uint32_t>(f32_to_fp8_e4m3(vf[0] * iv))
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(vf[1] * iv)) << 8)
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(vf[2] * iv)) << 16)
            | (static_cast<uint32_t>(f32_to_fp8_e4m3(vf[3] * iv)) << 24);
        reinterpret_cast<uint32_t*>(K_cache)[head_tok_idx * 32ULL + static_cast<size_t>(lane)] = kp;
        reinterpret_cast<uint32_t*>(V_cache)[head_tok_idx * 32ULL + static_cast<size_t>(lane)] = vp;
    } else if constexpr (CODEC == KvCodecKind::K4V4) {
        // Round post-RoPE K to BF16 to match model dtype, then apply H128 * D_128 + offset-8 INT4
        #pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] = __bfloat162float(__float2bfloat16(kf[i]));
        hadamard_rademacher_fwd_warp_4(kf, lane);
        hadamard_rademacher_fwd_warp_4(vf, lane);

        const float ksc = compute_k4v4_scale_warp_4(kf);
        const float vsc = compute_k4v4_scale_warp_4(vf);
        if (lane == 0) {
            reinterpret_cast<float*>(K_sc)[head_tok_idx] = ksc;
            reinterpret_cast<float*>(V_sc)[head_tok_idx] = vsc;
        }
        const uint16_t k16 = pack4_s4_u16(kf, 1.0f / ksc);
        const uint16_t v16 = pack4_s4_u16(vf, 1.0f / vsc);
        uint32_t* kd = reinterpret_cast<uint32_t*>(K_cache) + head_tok_idx * kK4V4U32PerHead;
        uint32_t* vd = reinterpret_cast<uint32_t*>(V_cache) + head_tok_idx * kK4V4U32PerHead;
        store_warp_u16_as_u32x16(kd, k16, lane);
        store_warp_u16_as_u32x16(vd, v16, lane);
    } else if constexpr (CODEC == KvCodecKind::K4V2) {
        // Asymmetric high-SNR K4V2: 4-bit H128 K (FP32 scale) + 2-bit Lloyd-Max H128 V (FP16 scale)
        #pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] = __bfloat162float(__float2bfloat16(kf[i]));
        hadamard_rademacher_fwd_warp_4(kf, lane);
        hadamard_rademacher_fwd_warp_4(vf, lane);

        const float  ksc   = compute_k4v4_scale_warp_4(kf);
        const float  vsc_f = compute_defect_rms_warp_4(vf);
        const __half vsc_h = __float2half_rn(vsc_f);
        if (lane == 0) {
            reinterpret_cast<float*>(K_sc)[head_tok_idx]  = ksc;
            reinterpret_cast<__half*>(V_sc)[head_tok_idx] = vsc_h;
        }
        const uint16_t k16 = pack4_s4_u16(kf, 1.0f / ksc);
        const uint8_t  v8  = pack4_lm2_u8(vf, 1.0f / fmaxf(__half2float(vsc_h), 1e-7f));
        uint32_t* kd = reinterpret_cast<uint32_t*>(K_cache) + head_tok_idx * kK4V4U32PerHead;
        uint32_t* vd = reinterpret_cast<uint32_t*>(V_cache) + head_tok_idx * kDefectU32PerHead;
        store_warp_u16_as_u32x16(kd, k16, lane);
        store_warp_u8_as_u32x8(vd, v8, lane);
    } else if constexpr (CODEC == KvCodecKind::DEFECT) {
        // Round post-RoPE K to BF16, then apply H128 * D_128 + 2-bit Lloyd-Max + FP16 scale
        #pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] = __bfloat162float(__float2bfloat16(kf[i]));
        hadamard_rademacher_fwd_warp_4(kf, lane);
        hadamard_rademacher_fwd_warp_4(vf, lane);

        const float ksc_f  = compute_defect_rms_warp_4(kf);
        const float vsc_f  = compute_defect_rms_warp_4(vf);
        const __half ksc_h = __float2half_rn(ksc_f);
        const __half vsc_h = __float2half_rn(vsc_f);
        if (lane == 0) {
            reinterpret_cast<__half*>(K_sc)[head_tok_idx] = ksc_h;
            reinterpret_cast<__half*>(V_sc)[head_tok_idx] = vsc_h;
        }
        const uint8_t k8 = pack4_lm2_u8(kf, 1.0f / fmaxf(__half2float(ksc_h), 1e-7f));
        const uint8_t v8 = pack4_lm2_u8(vf, 1.0f / fmaxf(__half2float(vsc_h), 1e-7f));
        uint32_t* kd = reinterpret_cast<uint32_t*>(K_cache) + head_tok_idx * kDefectU32PerHead;
        uint32_t* vd = reinterpret_cast<uint32_t*>(V_cache) + head_tok_idx * kDefectU32PerHead;
        store_warp_u8_as_u32x8(kd, k8, lane);
        store_warp_u8_as_u32x8(vd, v8, lane);
    }
}

} // namespace detail

// ============================================================================
// 1. Fused (Optional Per-Head QK-Norm) + Partial/Full Neox RoPE (w/ YaRN)
//    + K4V4 / 2-Bit DEFECT / K8V8 / BF16 KV Cache Store
//
//    Grid:  dim3(T, n_q + n_kv)
//    Block: 32 (1 warp per (token, head) -> ZERO SMEM, ZERO __syncthreads()!)
//
//    - DO_PER_HEAD_QKNORM == false: MiniMax-M2 (Q/K already full-proj normed)
//    - DO_PER_HEAD_QKNORM == true : AFMoE (per-head q_norm[128], k_norm[128])
// ============================================================================
template <KvCodecKind CODEC, bool DO_PER_HEAD_QKNORM>
__global__ void __launch_bounds__(32, 16) d128_rope_kv_store_kernel(
    __nv_bfloat16*        __restrict__ Q_io,        // [T, n_q, 128] (updated in-place)
    const __nv_bfloat16*  __restrict__ K_in,        // [T, n_kv, 128]
    const __nv_bfloat16*  __restrict__ V_in,        // [T, n_kv, 128]
    const float*          __restrict__ q_norm,      // [128] (used iff DO_PER_HEAD_QKNORM)
    const float*          __restrict__ k_norm,      // [128] (used iff DO_PER_HEAD_QKNORM)
    void*                 __restrict__ K_cache,     // [cap, n_kv, ...]
    void*                 __restrict__ K_sc,        // [cap, n_kv] (float or __half)
    void*                 __restrict__ V_cache,     // [cap, n_kv, ...]
    void*                 __restrict__ V_sc,        // [cap, n_kv] (float or __half)
    const int32_t*        __restrict__ d_pos,       // optional device pos ptr (nullptr => pos_offset)
    int pos_offset, int n_q, int n_kv, int cap,
    bool is_ring, int rotary_dim, float rope_theta, float eps,
    const YarnD128Params* __restrict__ yarn_params
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x; // 0..31
    const int pos  = (d_pos != nullptr ? d_pos[0] : pos_offset) + t;

    const bool is_q = (h < n_q);
    const int  kh   = h - n_q;

    float v[4];
    if (is_q) {
        __nv_bfloat16* qrow = Q_io + (static_cast<size_t>(t) * n_q + h) * 128ULL;
        detail::load_bf16_4(qrow, lane, v);
        if constexpr (DO_PER_HEAD_QKNORM) {
            const float ss = detail::warp_sum(
                fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3]))));
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            const float4 nw = *reinterpret_cast<const float4*>(q_norm + lane * 4);
            v[0] = __bfloat162float(__float2bfloat16(v[0] * inv * nw.x));
            v[1] = __bfloat162float(__float2bfloat16(v[1] * inv * nw.y));
            v[2] = __bfloat162float(__float2bfloat16(v[2] * inv * nw.z));
            v[3] = __bfloat162float(__float2bfloat16(v[3] * inv * nw.w));
        }
        detail::apply_neox_rope_warp_4(v, lane, pos, rotary_dim, rope_theta, yarn_params);
        detail::store_bf16_4(qrow, lane, v);
    } else {
        const __nv_bfloat16* krow = K_in + (static_cast<size_t>(t) * n_kv + kh) * 128ULL;
        const __nv_bfloat16* vrow = V_in + (static_cast<size_t>(t) * n_kv + kh) * 128ULL;
        detail::load_bf16_4(krow, lane, v);
        if constexpr (DO_PER_HEAD_QKNORM) {
            const float ss = detail::warp_sum(
                fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3]))));
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            const float4 nw = *reinterpret_cast<const float4*>(k_norm + lane * 4);
            v[0] = __bfloat162float(__float2bfloat16(v[0] * inv * nw.x));
            v[1] = __bfloat162float(__float2bfloat16(v[1] * inv * nw.y));
            v[2] = __bfloat162float(__float2bfloat16(v[2] * inv * nw.z));
            v[3] = __bfloat162float(__float2bfloat16(v[3] * inv * nw.w));
        }
        detail::apply_neox_rope_warp_4(v, lane, pos, rotary_dim, rope_theta, yarn_params);

        float vf[4];
        detail::load_bf16_4(vrow, lane, vf);
        const int slot = is_ring ? (pos % cap) : pos;
        const size_t head_tok_idx = static_cast<size_t>(slot) * n_kv + kh;
        detail::encode_store_kv_warp_4<CODEC>(v, vf, lane, K_cache, K_sc, V_cache, V_sc, head_tok_idx);
    }
}

// Standalone Post-RoPE KV Encode & Store Kernel (`Grid = dim3(T, n_kv)`, `Block = 32`)
template <KvCodecKind CODEC>
__global__ void __launch_bounds__(32, 16) d128_post_rope_kv_store_kernel(
    const __nv_bfloat16* __restrict__ K_in,    // [T, n_kv, 128] (post-RoPE)
    const __nv_bfloat16* __restrict__ V_in,    // [T, n_kv, 128]
    void*                __restrict__ K_cache, // [cap, n_kv, ...]
    void*                __restrict__ K_sc,    // [cap, n_kv]
    void*                __restrict__ V_cache, // [cap, n_kv, ...]
    void*                __restrict__ V_sc,    // [cap, n_kv]
    const int32_t*       __restrict__ d_pos,   // optional device pos ptr
    int pos_offset, int n_kv, int cap, bool is_ring
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int kh   = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;
    const int pos  = (d_pos != nullptr ? d_pos[0] : pos_offset) + t;
    const int slot = is_ring ? (pos % cap) : pos;

    float kf[4], vf[4];
    detail::load_bf16_4(K_in + (static_cast<size_t>(t) * n_kv + kh) * 128ULL, lane, kf);
    detail::load_bf16_4(V_in + (static_cast<size_t>(t) * n_kv + kh) * 128ULL, lane, vf);
    const size_t head_tok_idx = static_cast<size_t>(slot) * n_kv + kh;
    detail::encode_store_kv_warp_4<CODEC>(kf, vf, lane, K_cache, K_sc, V_cache, V_sc, head_tok_idx);
}

// ============================================================================
// Runtime Feature Switches (whitespace-trimmed exact whole-token match)
//   - OPTC_D128_CODEC_TC_PREFILL=1 (default ON; =0 exact rollback to legacy prefill)
//   - OPTC_D128_K4V2=1             (optional env promotion of K4V4 -> K4V2)
// ============================================================================
inline bool& optc_d128_codec_tc_prefill_state() noexcept {
    static bool enabled = detail::parse_env_bool_flag("OPTC_D128_CODEC_TC_PREFILL", true);
    return enabled;
}
inline bool optc_d128_codec_tc_prefill_enabled() noexcept {
    return optc_d128_codec_tc_prefill_state();
}
inline void optc_set_d128_codec_tc_prefill(bool en) noexcept {
    optc_d128_codec_tc_prefill_state() = en;
}

inline bool optc_d128_k4v2_env_enabled() noexcept {
    return detail::parse_env_bool_flag("OPTC_D128_K4V2", false);
}

// ============================================================================
// 2. GQA-Aware Split-KV T=1 FlashDecoding for K4V4, K4V2 & 2-Bit DEFECT (H128)
//
//    Grid:  dim3(N_SPLITS, n_kv, (gqa + 7) / 8)
//    Block: (gqa <= 4) ? 128 : 256  (1 warp per Q head in GQA group!)
//    SMEM:  K4V4 = 4,352 B | K4V2 = 3,328 B | DEFECT = 2,304 B  (<= 4.25 KiB!)
//
//    All Q heads sharing `kvh` read EACH KV token from VRAM ONCE via SMEM!
//    Q is rotated ONCE via `H128 * D_128`; K never needs inverse FWHT;
//    V accumulates in rotated space and inverse FWHT runs ONCE in Reduce!
// ============================================================================
template <KvCodecKind CODEC, int N_SPLITS>
__global__ void __launch_bounds__(256, 4) d128_kv_codec_split_t1_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ K_sc,    // [cap, n_kv] float (K4V4/K4V2) or __half (DEFECT)
    const void*          __restrict__ V_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ V_sc,    // [cap, n_kv] float (K4V4) or __half (DEFECT/K4V2)
    float*               __restrict__ part_m,  // [n_q, N_SPLITS]
    float*               __restrict__ part_l,  // [n_q, N_SPLITS]
    float*               __restrict__ part_o,  // [n_q, N_SPLITS, 128] (rotated space!)
    const int32_t*       __restrict__ d_pos,   // [1] device pos ptr (nullptr => pos_offset)
    int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    static_assert(CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::DEFECT || CODEC == KvCodecKind::K4V2,
                  "d128_kv_codec_split_t1_kernel supports K4V4, K4V2, and DEFECT");
    constexpr int  BKV      = 32;
    constexpr bool kKIs4Bit = (CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::K4V2);
    constexpr bool kVIs4Bit = (CODEC == KvCodecKind::K4V4);
    constexpr int  kKWords  = kKIs4Bit ? kK4V4U32PerHead : kDefectU32PerHead;
    constexpr int  kVWords  = kVIs4Bit ? kK4V4U32PerHead : kDefectU32PerHead;

    __shared__ uint32_t s_k[BKV * kKWords];
    __shared__ uint32_t s_v[BKV * kVWords];
    __shared__ float    s_ksc[BKV];
    __shared__ float    s_vsc[BKV];

    const int sp      = static_cast<int>(blockIdx.x);
    const int kvh     = static_cast<int>(blockIdx.y);
    const int gqa     = n_q / n_kv;
    const int g_base  = static_cast<int>(blockIdx.z) * 8;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const int  g_idx     = g_base + wid;
    const bool warp_live = (g_idx < gqa);
    const int  qh        = kvh * gqa + g_idx;

    const int q_pos    = (d_pos != nullptr) ? d_pos[0] : pos_offset;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;
    const int total_kv = kv_end - kv_start;
    const int chunk    = (total_kv + N_SPLITS - 1) / N_SPLITS;
    const int my_start = kv_start + sp * chunk;
    const int my_end   = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (warp_live && lane == 0) {
            part_m[qh * N_SPLITS + sp] = detail::kNegInf;
            part_l[qh * N_SPLITS + sp] = 0.0f;
        }
        return;
    }

    // Load & rotate each active warp's Q head ONCE (`H128 * D_128`)
    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp_live) {
        detail::load_bf16_4(Q + static_cast<size_t>(qh) * 128ULL, lane, q);
        detail::hadamard_rademacher_fwd_warp_4(q, lane);
    }

    float m_i = detail::kNegInf;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K_cache);
    const uint32_t* V_u32 = reinterpret_cast<const uint32_t*>(V_cache);
    const float*    K_sf  = reinterpret_cast<const float*>(K_sc);
    const float*    V_sf  = reinterpret_cast<const float*>(V_sc);
    const __half*   K_sh  = reinterpret_cast<const __half*>(K_sc);
    const __half*   V_sh  = reinterpret_cast<const __half*>(V_sc);

    const int total_k_words = BKV * kKWords;
    const int total_v_words = BKV * kVWords;

    for (int tile_start = my_start; tile_start < my_end; tile_start += BKV) {
        const int tile_n = min(BKV, my_end - tile_start);

        // Cooperatively load `tile_n` packed K & V tokens into SMEM (1x global load for ALL `gqa` heads!)
        for (int idx = tid; idx < total_k_words; idx += blockDim.x) {
            const int j = idx / kKWords;
            const int w = idx - j * kKWords;
            if (j < tile_n) {
                const int kv_pos = tile_start + j;
                const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kKWords + w;
                s_k[idx] = __ldg(K_u32 + off);
            }
        }
        for (int idx = tid; idx < total_v_words; idx += blockDim.x) {
            const int j = idx / kVWords;
            const int w = idx - j * kVWords;
            if (j < tile_n) {
                const int kv_pos = tile_start + j;
                const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kVWords + w;
                s_v[idx] = __ldg(V_u32 + off);
            }
        }
        if (tid < tile_n) {
            const int kv_pos = tile_start + tid;
            const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
            const size_t sc_off = static_cast<size_t>(slot) * n_kv + kvh;
            if constexpr (kKIs4Bit) {
                s_ksc[tid] = __ldg(K_sf + sc_off);
            } else {
                s_ksc[tid] = __half2float(__ldg(K_sh + sc_off));
            }
            if constexpr (kVIs4Bit) {
                s_vsc[tid] = __ldg(V_sf + sc_off);
            } else {
                s_vsc[tid] = __half2float(__ldg(V_sh + sc_off));
            }
        }
        __syncthreads();

        if (warp_live) {
            int j = 0;
            // 4-token pipelined unroll: 1x exp_old rescale per 4 tokens + interleaved warp shuffles!
            for (; j + 3 < tile_n; j += 4) {
                float kf0[4], kf1[4], kf2[4], kf3[4];
                float vf0[4], vf1[4], vf2[4], vf3[4];
                if constexpr (kKIs4Bit) {
                    const int woff = lane >> 1;
                    const bool hi  = (lane & 1) != 0;
                    const uint32_t kw0 = s_k[(j + 0) * kKWords + woff];
                    const uint32_t kw1 = s_k[(j + 1) * kKWords + woff];
                    const uint32_t kw2 = s_k[(j + 2) * kKWords + woff];
                    const uint32_t kw3 = s_k[(j + 3) * kKWords + woff];
                    detail::unpack4_s4_u16(hi ? (kw0 >> 16) : (kw0 & 0xFFFFu), kf0);
                    detail::unpack4_s4_u16(hi ? (kw1 >> 16) : (kw1 & 0xFFFFu), kf1);
                    detail::unpack4_s4_u16(hi ? (kw2 >> 16) : (kw2 & 0xFFFFu), kf2);
                    detail::unpack4_s4_u16(hi ? (kw3 >> 16) : (kw3 & 0xFFFFu), kf3);
                } else {
                    const int woff = lane >> 2;
                    const int sh   = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((s_k[(j + 0) * kKWords + woff] >> sh) & 0xFFu, kf0);
                    detail::unpack4_lm2_u8((s_k[(j + 1) * kKWords + woff] >> sh) & 0xFFu, kf1);
                    detail::unpack4_lm2_u8((s_k[(j + 2) * kKWords + woff] >> sh) & 0xFFu, kf2);
                    detail::unpack4_lm2_u8((s_k[(j + 3) * kKWords + woff] >> sh) & 0xFFu, kf3);
                }
                if constexpr (kVIs4Bit) {
                    const int woff = lane >> 1;
                    const bool hi  = (lane & 1) != 0;
                    const uint32_t vw0 = s_v[(j + 0) * kVWords + woff];
                    const uint32_t vw1 = s_v[(j + 1) * kVWords + woff];
                    const uint32_t vw2 = s_v[(j + 2) * kVWords + woff];
                    const uint32_t vw3 = s_v[(j + 3) * kVWords + woff];
                    detail::unpack4_s4_u16(hi ? (vw0 >> 16) : (vw0 & 0xFFFFu), vf0);
                    detail::unpack4_s4_u16(hi ? (vw1 >> 16) : (vw1 & 0xFFFFu), vf1);
                    detail::unpack4_s4_u16(hi ? (vw2 >> 16) : (vw2 & 0xFFFFu), vf2);
                    detail::unpack4_s4_u16(hi ? (vw3 >> 16) : (vw3 & 0xFFFFu), vf3);
                } else {
                    const int woff = lane >> 2;
                    const int sh   = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((s_v[(j + 0) * kVWords + woff] >> sh) & 0xFFu, vf0);
                    detail::unpack4_lm2_u8((s_v[(j + 1) * kVWords + woff] >> sh) & 0xFFu, vf1);
                    detail::unpack4_lm2_u8((s_v[(j + 2) * kVWords + woff] >> sh) & 0xFFu, vf2);
                    detail::unpack4_lm2_u8((s_v[(j + 3) * kVWords + woff] >> sh) & 0xFFu, vf3);
                }

                float d0 = fmaf(q[0], kf0[0], fmaf(q[1], kf0[1], fmaf(q[2], kf0[2], q[3] * kf0[3])));
                float d1 = fmaf(q[0], kf1[0], fmaf(q[1], kf1[1], fmaf(q[2], kf1[2], q[3] * kf1[3])));
                float d2 = fmaf(q[0], kf2[0], fmaf(q[1], kf2[1], fmaf(q[2], kf2[2], q[3] * kf2[3])));
                float d3 = fmaf(q[0], kf3[0], fmaf(q[1], kf3[1], fmaf(q[2], kf3[2], q[3] * kf3[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
                }
                d0 *= s_ksc[j + 0] * detail::kAttnScaleD128Log2E;
                d1 *= s_ksc[j + 1] * detail::kAttnScaleD128Log2E;
                d2 *= s_ksc[j + 2] * detail::kAttnScaleD128Log2E;
                d3 *= s_ksc[j + 3] * detail::kAttnScaleD128Log2E;

                const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                const float m_new   = fmaxf(m_i, m_blk);
                const float exp_old = (l_i > 0.0f) ? detail::ex2_approx(m_i - m_new) : 0.0f;
                const float w0 = detail::ex2_approx(d0 - m_new);
                const float w1 = detail::ex2_approx(d1 - m_new);
                const float w2 = detail::ex2_approx(d2 - m_new);
                const float w3 = detail::ex2_approx(d3 - m_new);

                const float pv0 = w0 * s_vsc[j + 0];
                const float pv1 = w1 * s_vsc[j + 1];
                const float pv2 = w2 * s_vsc[j + 2];
                const float pv3 = w3 * s_vsc[j + 3];

                l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
                o0 = fmaf(pv3, vf3[0], fmaf(pv2, vf2[0], fmaf(pv1, vf1[0], fmaf(pv0, vf0[0], o0 * exp_old))));
                o1 = fmaf(pv3, vf3[1], fmaf(pv2, vf2[1], fmaf(pv1, vf1[1], fmaf(pv0, vf0[1], o1 * exp_old))));
                o2 = fmaf(pv3, vf3[2], fmaf(pv2, vf2[2], fmaf(pv1, vf1[2], fmaf(pv0, vf0[2], o2 * exp_old))));
                o3 = fmaf(pv3, vf3[3], fmaf(pv2, vf2[3], fmaf(pv1, vf1[3], fmaf(pv0, vf0[3], o3 * exp_old))));
                m_i = m_new;
            }
            for (; j < tile_n; ++j) {
                float kf[4], vf[4];
                if constexpr (kKIs4Bit) {
                    const uint32_t kw  = s_k[j * kKWords + (lane >> 1)];
                    const uint32_t k16 = (lane & 1) ? (kw >> 16) : (kw & 0xFFFFu);
                    detail::unpack4_s4_u16(k16, kf);
                } else {
                    const uint32_t kw = s_k[j * kKWords + (lane >> 2)];
                    const int sh      = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((kw >> sh) & 0xFFu, kf);
                }
                if constexpr (kVIs4Bit) {
                    const uint32_t vw  = s_v[j * kVWords + (lane >> 1)];
                    const uint32_t v16 = (lane & 1) ? (vw >> 16) : (vw & 0xFFFFu);
                    detail::unpack4_s4_u16(v16, vf);
                } else {
                    const uint32_t vw = s_v[j * kVWords + (lane >> 2)];
                    const int sh      = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((vw >> sh) & 0xFFu, vf);
                }

                const float ksc = s_ksc[j];
                const float vsc = s_vsc[j];
                const float local_dot = fmaf(q[0], kf[0], fmaf(q[1], kf[1], fmaf(q[2], kf[2], q[3] * kf[3])));
                const float dot = detail::warp_sum(local_dot) * (ksc * detail::kAttnScaleD128Log2E);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = (l_i > 0.0f) ? detail::ex2_approx(m_i - m_new) : 0.0f;
                const float p     = detail::ex2_approx(dot - m_new);
                const float pv    = p * vsc;

                l_i = l_i * alpha + p;
                o0  = fmaf(pv, vf[0], o0 * alpha);
                o1  = fmaf(pv, vf[1], o1 * alpha);
                o2  = fmaf(pv, vf[2], o2 * alpha);
                o3  = fmaf(pv, vf[3], o3 * alpha);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    (void)n_warps;
    if (warp_live) {
        if (lane == 0) {
            part_m[qh * N_SPLITS + sp] = m_i;
            part_l[qh * N_SPLITS + sp] = l_i;
        }
        float* po = part_o + (static_cast<size_t>(qh) * N_SPLITS + sp) * 128ULL + lane * 4;
        *reinterpret_cast<float4*>(po) = make_float4(o0, o1, o2, o3);
    }
}

// Split-KV Reduce + Single Inverse FWHT128 on Final Output Vector
//   Grid: n_q, Block: 32 (1 warp per Q head, 4 dims/lane, ZERO SMEM!)
template <int N_SPLITS, bool INV_HADAMARD = true>
__global__ void __launch_bounds__(32, 16) d128_kv_codec_split_reduce_t1_kernel(
    const float*   __restrict__ part_m, // [n_q, N_SPLITS]
    const float*   __restrict__ part_l, // [n_q, N_SPLITS]
    const float*   __restrict__ part_o, // [n_q, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out     // [n_q, 128]
) {
    const int qh   = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31

    float m_all = detail::kNegInf;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        if (part_l[qh * N_SPLITS + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[qh * N_SPLITS + s]);
        }
    }

    float l_all = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        const float ls = part_l[qh * N_SPLITS + s];
        if (ls > 0.0f) {
            const float sc = detail::ex2_approx(part_m[qh * N_SPLITS + s] - m_all);
            l_all += ls * sc;
            const float4 po = *reinterpret_cast<const float4*>(
                part_o + (static_cast<size_t>(qh) * N_SPLITS + s) * 128ULL + lane * 4);
            acc[0] = fmaf(po.x, sc, acc[0]);
            acc[1] = fmaf(po.y, sc, acc[1]);
            acc[2] = fmaf(po.z, sc, acc[2]);
            acc[3] = fmaf(po.w, sc, acc[3]);
        }
    }

    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    if constexpr (INV_HADAMARD) {
        detail::hadamard_rademacher_inv_warp_4(acc, lane, inv_l);
    } else {
        acc[0] *= inv_l; acc[1] *= inv_l; acc[2] *= inv_l; acc[3] *= inv_l;
    }
    detail::store_bf16_4(out + static_cast<size_t>(qh) * 128ULL, lane, acc);
}

// ============================================================================
// 3a. Legacy GQA-Aware Causal Prefill for K4V4, K4V2 & 2-Bit DEFECT (H128)
//     Supports `window_size == 0` (full causal) and `window_size > 0` (SWA ring/linear).
//     Retained as `OPTC_D128_CODEC_TC_PREFILL=0` bit-exact rollback path.
//
//     Grid:  dim3(T, n_kv, (gqa + 7) / 8)
//     Block: (gqa <= 4) ? 128 : 256 (1 warp per Q head in GQA group!)
//     SMEM:  K4V4 = 4,352 B | K4V2 = 3,328 B | DEFECT = 2,304 B
// ============================================================================
template <KvCodecKind CODEC>
__global__ void __launch_bounds__(256, 4) d128_kv_codec_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ K_sc,    // [cap, n_kv] float (K4V4/K4V2) or __half (DEFECT)
    const void*          __restrict__ V_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ V_sc,    // [cap, n_kv] float (K4V4) or __half (DEFECT/K4V2)
    __nv_bfloat16*       __restrict__ out,     // [T, n_q, 128]
    int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    static_assert(CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::DEFECT || CODEC == KvCodecKind::K4V2,
                  "d128_kv_codec_prefill_kernel supports K4V4, K4V2, and DEFECT");
    constexpr int  BKV      = 32;
    constexpr bool kKIs4Bit = (CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::K4V2);
    constexpr bool kVIs4Bit = (CODEC == KvCodecKind::K4V4);
    constexpr int  kKWords  = kKIs4Bit ? kK4V4U32PerHead : kDefectU32PerHead;
    constexpr int  kVWords  = kVIs4Bit ? kK4V4U32PerHead : kDefectU32PerHead;

    __shared__ uint32_t s_k[BKV * kKWords];
    __shared__ uint32_t s_v[BKV * kVWords];
    __shared__ float    s_ksc[BKV];
    __shared__ float    s_vsc[BKV];

    const int t      = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int gqa    = n_q / n_kv;
    const int g_base = static_cast<int>(blockIdx.z) * 8;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    const int  g_idx     = g_base + wid;
    const bool warp_live = (g_idx < gqa);
    const int  qh        = kvh * gqa + g_idx;

    const int q_pos    = pos_offset + t;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;

    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp_live) {
        detail::load_bf16_4(Q + (static_cast<size_t>(t) * n_q + qh) * 128ULL, lane, q);
        detail::hadamard_rademacher_fwd_warp_4(q, lane);
    }

    float m_i = detail::kNegInf;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K_cache);
    const uint32_t* V_u32 = reinterpret_cast<const uint32_t*>(V_cache);
    const float*    K_sf  = reinterpret_cast<const float*>(K_sc);
    const float*    V_sf  = reinterpret_cast<const float*>(V_sc);
    const __half*   K_sh  = reinterpret_cast<const __half*>(K_sc);
    const __half*   V_sh  = reinterpret_cast<const __half*>(V_sc);

    const int total_k_words = BKV * kKWords;
    const int total_v_words = BKV * kVWords;

    for (int tile_start = kv_start; tile_start < kv_end; tile_start += BKV) {
        const int tile_n = min(BKV, kv_end - tile_start);

        for (int idx = tid; idx < total_k_words; idx += blockDim.x) {
            const int j = idx / kKWords;
            const int w = idx - j * kKWords;
            if (j < tile_n) {
                const int kv_pos = tile_start + j;
                const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kKWords + w;
                s_k[idx] = __ldg(K_u32 + off);
            }
        }
        for (int idx = tid; idx < total_v_words; idx += blockDim.x) {
            const int j = idx / kVWords;
            const int w = idx - j * kVWords;
            if (j < tile_n) {
                const int kv_pos = tile_start + j;
                const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kVWords + w;
                s_v[idx] = __ldg(V_u32 + off);
            }
        }
        if (tid < tile_n) {
            const int kv_pos = tile_start + tid;
            const int slot   = is_ring ? (kv_pos % cap) : kv_pos;
            const size_t sc_off = static_cast<size_t>(slot) * n_kv + kvh;
            if constexpr (kKIs4Bit) {
                s_ksc[tid] = __ldg(K_sf + sc_off);
            } else {
                s_ksc[tid] = __half2float(__ldg(K_sh + sc_off));
            }
            if constexpr (kVIs4Bit) {
                s_vsc[tid] = __ldg(V_sf + sc_off);
            } else {
                s_vsc[tid] = __half2float(__ldg(V_sh + sc_off));
            }
        }
        __syncthreads();

        if (warp_live) {
            int j = 0;
            for (; j + 3 < tile_n; j += 4) {
                float kf0[4], kf1[4], kf2[4], kf3[4];
                float vf0[4], vf1[4], vf2[4], vf3[4];
                if constexpr (kKIs4Bit) {
                    const int woff = lane >> 1;
                    const bool hi  = (lane & 1) != 0;
                    const uint32_t kw0 = s_k[(j + 0) * kKWords + woff];
                    const uint32_t kw1 = s_k[(j + 1) * kKWords + woff];
                    const uint32_t kw2 = s_k[(j + 2) * kKWords + woff];
                    const uint32_t kw3 = s_k[(j + 3) * kKWords + woff];
                    detail::unpack4_s4_u16(hi ? (kw0 >> 16) : (kw0 & 0xFFFFu), kf0);
                    detail::unpack4_s4_u16(hi ? (kw1 >> 16) : (kw1 & 0xFFFFu), kf1);
                    detail::unpack4_s4_u16(hi ? (kw2 >> 16) : (kw2 & 0xFFFFu), kf2);
                    detail::unpack4_s4_u16(hi ? (kw3 >> 16) : (kw3 & 0xFFFFu), kf3);
                } else {
                    const int woff = lane >> 2;
                    const int sh   = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((s_k[(j + 0) * kKWords + woff] >> sh) & 0xFFu, kf0);
                    detail::unpack4_lm2_u8((s_k[(j + 1) * kKWords + woff] >> sh) & 0xFFu, kf1);
                    detail::unpack4_lm2_u8((s_k[(j + 2) * kKWords + woff] >> sh) & 0xFFu, kf2);
                    detail::unpack4_lm2_u8((s_k[(j + 3) * kKWords + woff] >> sh) & 0xFFu, kf3);
                }
                if constexpr (kVIs4Bit) {
                    const int woff = lane >> 1;
                    const bool hi  = (lane & 1) != 0;
                    const uint32_t vw0 = s_v[(j + 0) * kVWords + woff];
                    const uint32_t vw1 = s_v[(j + 1) * kVWords + woff];
                    const uint32_t vw2 = s_v[(j + 2) * kVWords + woff];
                    const uint32_t vw3 = s_v[(j + 3) * kVWords + woff];
                    detail::unpack4_s4_u16(hi ? (vw0 >> 16) : (vw0 & 0xFFFFu), vf0);
                    detail::unpack4_s4_u16(hi ? (vw1 >> 16) : (vw1 & 0xFFFFu), vf1);
                    detail::unpack4_s4_u16(hi ? (vw2 >> 16) : (vw2 & 0xFFFFu), vf2);
                    detail::unpack4_s4_u16(hi ? (vw3 >> 16) : (vw3 & 0xFFFFu), vf3);
                } else {
                    const int woff = lane >> 2;
                    const int sh   = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((s_v[(j + 0) * kVWords + woff] >> sh) & 0xFFu, vf0);
                    detail::unpack4_lm2_u8((s_v[(j + 1) * kVWords + woff] >> sh) & 0xFFu, vf1);
                    detail::unpack4_lm2_u8((s_v[(j + 2) * kVWords + woff] >> sh) & 0xFFu, vf2);
                    detail::unpack4_lm2_u8((s_v[(j + 3) * kVWords + woff] >> sh) & 0xFFu, vf3);
                }

                float d0 = fmaf(q[0], kf0[0], fmaf(q[1], kf0[1], fmaf(q[2], kf0[2], q[3] * kf0[3])));
                float d1 = fmaf(q[0], kf1[0], fmaf(q[1], kf1[1], fmaf(q[2], kf1[2], q[3] * kf1[3])));
                float d2 = fmaf(q[0], kf2[0], fmaf(q[1], kf2[1], fmaf(q[2], kf2[2], q[3] * kf2[3])));
                float d3 = fmaf(q[0], kf3[0], fmaf(q[1], kf3[1], fmaf(q[2], kf3[2], q[3] * kf3[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
                }
                d0 *= s_ksc[j + 0] * detail::kAttnScaleD128Log2E;
                d1 *= s_ksc[j + 1] * detail::kAttnScaleD128Log2E;
                d2 *= s_ksc[j + 2] * detail::kAttnScaleD128Log2E;
                d3 *= s_ksc[j + 3] * detail::kAttnScaleD128Log2E;

                const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                const float m_new   = fmaxf(m_i, m_blk);
                const float exp_old = (l_i > 0.0f) ? detail::ex2_approx(m_i - m_new) : 0.0f;
                const float w0 = detail::ex2_approx(d0 - m_new);
                const float w1 = detail::ex2_approx(d1 - m_new);
                const float w2 = detail::ex2_approx(d2 - m_new);
                const float w3 = detail::ex2_approx(d3 - m_new);

                const float pv0 = w0 * s_vsc[j + 0];
                const float pv1 = w1 * s_vsc[j + 1];
                const float pv2 = w2 * s_vsc[j + 2];
                const float pv3 = w3 * s_vsc[j + 3];

                l_i  = l_i * exp_old + ((w0 + w1) + (w2 + w3));
                o[0] = fmaf(pv3, vf3[0], fmaf(pv2, vf2[0], fmaf(pv1, vf1[0], fmaf(pv0, vf0[0], o[0] * exp_old))));
                o[1] = fmaf(pv3, vf3[1], fmaf(pv2, vf2[1], fmaf(pv1, vf1[1], fmaf(pv0, vf0[1], o[1] * exp_old))));
                o[2] = fmaf(pv3, vf3[2], fmaf(pv2, vf2[2], fmaf(pv1, vf1[2], fmaf(pv0, vf0[2], o[2] * exp_old))));
                o[3] = fmaf(pv3, vf3[3], fmaf(pv2, vf2[3], fmaf(pv1, vf1[3], fmaf(pv0, vf0[3], o[3] * exp_old))));
                m_i  = m_new;
            }
            for (; j < tile_n; ++j) {
                float kf[4], vf[4];
                if constexpr (kKIs4Bit) {
                    const uint32_t kw  = s_k[j * kKWords + (lane >> 1)];
                    const uint32_t k16 = (lane & 1) ? (kw >> 16) : (kw & 0xFFFFu);
                    detail::unpack4_s4_u16(k16, kf);
                } else {
                    const uint32_t kw = s_k[j * kKWords + (lane >> 2)];
                    const int sh      = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((kw >> sh) & 0xFFu, kf);
                }
                if constexpr (kVIs4Bit) {
                    const uint32_t vw  = s_v[j * kVWords + (lane >> 1)];
                    const uint32_t v16 = (lane & 1) ? (vw >> 16) : (vw & 0xFFFFu);
                    detail::unpack4_s4_u16(v16, vf);
                } else {
                    const uint32_t vw = s_v[j * kVWords + (lane >> 2)];
                    const int sh      = (lane & 3) * 8;
                    detail::unpack4_lm2_u8((vw >> sh) & 0xFFu, vf);
                }

                const float ksc = s_ksc[j];
                const float vsc = s_vsc[j];
                const float local_dot = fmaf(q[0], kf[0], fmaf(q[1], kf[1], fmaf(q[2], kf[2], q[3] * kf[3])));
                const float dot = detail::warp_sum(local_dot) * (ksc * detail::kAttnScaleD128Log2E);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = (l_i > 0.0f) ? detail::ex2_approx(m_i - m_new) : 0.0f;
                const float p     = detail::ex2_approx(dot - m_new);
                const float pv    = p * vsc;

                l_i  = l_i * alpha + p;
                o[0] = fmaf(pv, vf[0], o[0] * alpha);
                o[1] = fmaf(pv, vf[1], o[1] * alpha);
                o[2] = fmaf(pv, vf[2], o[2] * alpha);
                o[3] = fmaf(pv, vf[3], o[3] * alpha);
                m_i  = m_new;
            }
        }
        __syncthreads();
    }

    if (warp_live) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        detail::hadamard_rademacher_inv_warp_4(o, lane, inv_l);
        detail::store_bf16_4(out + (static_cast<size_t>(t) * n_q + qh) * 128ULL, lane, o);
    }
}

// ============================================================================
// 3b. `256T ldmatrix` Tensor-Core FlashAttention Prefill for K4V4, K4V2 & DEFECT
//     - 256 threads (8 warps x 16 Q-vectors = `BQ=128`, `BKV=32`, `D=128`).
//     - Applies `H128 * D_128` ONCE to Q on load into XOR-swizzled `sh_qe.q`.
//     - Dequantizes packed K4/K2 & V4/V2 straight into XOR-swizzled BF16 `sh_k`/`sh_v`.
//     - Runs `m16n8k16` BF16 TC with FP32 accumulators (`Q@K^T` and `P@V`).
//     - Applies inverse `D_128 * H128` ONCE to normalized FP32 output `O` in epilogue!
//     - Supports BOTH full causal (`window_size == 0`) AND SWA ring/linear (`window_size > 0`).
//     - Exact `49,152 B` (48.0 KiB) static SMEM (2 CTAs/SM), `0 B` spills, `0 B` stack!
//     - Gated by `OPTC_D128_CODEC_TC_PREFILL=1` (default ON; `=0` rollback to 3a).
// ============================================================================
template <KvCodecKind CODEC>
__global__ void __launch_bounds__(256, 2) d128_kv_codec_prefill_tc_256t_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ K_sc,    // [cap, n_kv] float (K4V4/K4V2) or __half (DEFECT)
    const void*          __restrict__ V_cache, // [cap, n_kv, 16 or 8] uint32_t
    const void*          __restrict__ V_sc,    // [cap, n_kv] float (K4V4) or __half (DEFECT/K4V2)
    __nv_bfloat16*       __restrict__ out,     // [T, n_q, 128]
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    static_assert(CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::DEFECT || CODEC == KvCodecKind::K4V2,
                  "d128_kv_codec_prefill_tc_256t_kernel supports K4V4, K4V2, and DEFECT");
    constexpr int  kWarps   = 8;
    constexpr int  BQ       = kWarps * 16; // 128 Q-vectors per CTA
    constexpr int  BKV      = 32;          // 32 KV tokens per tile
    constexpr int  D        = kHeadDim;
    constexpr bool kKIs4Bit = (CODEC == KvCodecKind::K4V4 || CODEC == KvCodecKind::K4V2);
    constexpr bool kVIs4Bit = (CODEC == KvCodecKind::K4V4);

    const int gqa     = n_q / n_kv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * BQ;
    const int kvh     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || kvh >= n_kv) return;

    const int tid  = threadIdx.x; // 0..255
    const int wp   = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    // Exact 49,152 B (48.0 KiB) static SMEM: 32 KiB Q/epilogue union + 8 KiB K + 8 KiB V!
    __shared__ union {
        alignas(16) __nv_bfloat16 q[kWarps][16][D]; // 32,768 B
        alignas(16) float         ep[kWarps][8][D]; // 32,768 B
    } sh_qe;
    __shared__ alignas(16) __nv_bfloat16 sh_k[BKV][D]; // 8,192 B
    __shared__ alignas(16) __nv_bfloat16 sh_v[BKV][D]; // 8,192 B

    // 1. Each warp loads & rotates its 16 Q-vectors ONCE via `H128 * D_128` into XOR-swizzled `sh_qe.q`
    {
        const int c8   = lane >> 1;       // 0..15 (16B chunk = 8 BF16)
        const int half = (lane & 1) << 2; // 0 or 4 BF16 offset within chunk
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_base + wp * 16 + r;
            uint2 q_packed = make_uint2(0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = kvh * gqa + lq;
                float qf[4];
                detail::load_bf16_4(Q + (static_cast<size_t>(qt) * n_q + hq) * D, lane, qf);
                detail::hadamard_rademacher_fwd_warp_4(qf, lane);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(qf[0], qf[1]);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(qf[2], qf[3]);
                q_packed = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1));
            }
            const int swz_col = detail::swz128_chunk(r, c8) + half;
            *reinterpret_cast<uint2*>(&sh_qe.q[wp][r][swz_col]) = q_packed;
        }
    }
    __syncwarp();

    // 2. CTA-level, warp-level, and per-lane row causal + SWA bounds
    const int q_first       = q_base;
    const int q_last        = min(total_q - 1, q_base + BQ - 1);
    const int q_pos_cta_min = pos_offset + (q_first / gqa);
    const int q_pos_cta_max = pos_offset + (q_last / gqa);
    const int kv_beg_cta    = (window_size > 0 && q_pos_cta_min >= window_size)
                            ? (q_pos_cta_min - window_size + 1) : 0;
    const int kv_end_cta    = q_pos_cta_max + 1;

    const int  w_first      = q_base + wp * 16;
    const bool w_valid      = (w_first < total_q);
    const bool w_full       = (w_first + 15 < total_q);
    const int  w_last       = w_valid ? min(total_q - 1, w_first + 15) : 0;
    const int  w_q_pos_min  = w_valid ? (pos_offset + (w_first / gqa)) : 0;
    const int  w_q_pos_max  = w_valid ? (pos_offset + (w_last / gqa)) : -1;
    const int  w_kv_beg_min = (w_valid && window_size > 0 && w_q_pos_min >= window_size)
                            ? (w_q_pos_min - window_size + 1) : 0;
    const int  w_kv_beg_max = (w_valid && window_size > 0 && w_q_pos_max >= window_size)
                            ? (w_q_pos_max - window_size + 1) : 0;

    const int q_idx_lo  = w_first + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int q_pos_lo  = (q_idx_lo < total_q) ? (pos_offset + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi  = (q_idx_hi < total_q) ? (pos_offset + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0)
                        ? ((window_size > 0 && q_pos_lo >= window_size) ? (q_pos_lo - window_size + 1) : 0)
                        : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0)
                        ? ((window_size > 0 && q_pos_hi >= window_size) ? (q_pos_hi - window_size + 1) : 0)
                        : 0x3fffffff;

    // Online softmax state (log2 domain -> 1-instruction MUFU.EX2) & FP32 accumulators (in H128 domain)
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K_cache);
    const uint16_t* K_u16 = reinterpret_cast<const uint16_t*>(K_cache);
    const uint32_t* V_u32 = reinterpret_cast<const uint32_t*>(V_cache);
    const uint16_t* V_u16 = reinterpret_cast<const uint16_t*>(V_cache);
    const float*    K_sf  = reinterpret_cast<const float*>(K_sc);
    const float*    V_sf  = reinterpret_cast<const float*>(V_sc);
    const __half*   K_sh  = reinterpret_cast<const __half*>(K_sc);
    const __half*   V_sh  = reinterpret_cast<const __half*>(V_sc);

    const int ld_c8 = tid & 15; // 0..15
    const int ld_r0 = tid >> 4; // 0..15
    const int rq    = lane & 15;
    const int cq_h  = lane >> 4;
    const int rk    = lane & 7;
    const int ck_h  = (lane >> 3) & 1;
    const int rv    = lane & 15;

    // 3. Main BKV=32 KV tile loop
    for (int tile_kv0 = kv_beg_cta; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);

        // 3a) 256 threads cooperatively dequantize packed K4/K2 & V4/V2 into XOR-swizzled BF16 SMEM
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tk = p * 16 + ld_r0;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const int kv_pos   = tile_kv0 + tk;
                const int slot     = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t kv_id = static_cast<size_t>(slot) * n_kv + kvh;
                if constexpr (kKIs4Bit) {
                    const float    ks = __ldg(K_sf + kv_id);
                    const uint32_t kw = __ldg(K_u32 + kv_id * 16ULL + ld_c8);
                    kv_val = detail::unpack8_s4_scaled_bf16x8(kw, ks);
                } else {
                    const float    ks = __half2float(__ldg(K_sh + kv_id));
                    const uint16_t kw = __ldg(K_u16 + kv_id * 16ULL + ld_c8);
                    kv_val = detail::unpack8_lm2_scaled_bf16x8(kw, ks);
                }
                if constexpr (kVIs4Bit) {
                    const float    vs = __ldg(V_sf + kv_id);
                    const uint32_t vw = __ldg(V_u32 + kv_id * 16ULL + ld_c8);
                    vv_val = detail::unpack8_s4_scaled_bf16x8(vw, vs);
                } else {
                    const float    vs = __half2float(__ldg(V_sh + kv_id));
                    const uint16_t vw = __ldg(V_u16 + kv_id * 16ULL + ld_c8);
                    vv_val = detail::unpack8_lm2_scaled_bf16x8(vw, vs);
                }
            }
            const int swz_c = detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh_k[tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh_v[tk][swz_c]) = vv_val;
        }
        __syncthreads();

        // 3b) Warp-uniform tile overlap skip
        const bool warp_active = w_valid && (tile_kv0 <= w_q_pos_max) && ((tile_kv0 + tile_n - 1) >= w_kv_beg_min);
        if (warp_active) {
            // S[16, 32] = Q_rot[16, 128] @ K_rot[32, 128]^T via ldmatrix + m16n8k16 FP32-accum TC
            float s[4][4] = {};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh_qe.q[wp][rq][detail::swz128_chunk(rq, kd * 2 + cq_h)]));
                detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    const int r_k = nt * 8 + rk;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh_k[r_k][detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                    detail::ldmatrix_x2_bf16(b0, b1, ak);
                    detail::mma_m16n8k16_bf16(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }

            // Online softmax (unmasked interior fast-path vs exact causal/SWA boundary path)
            uint32_t pa[2][4];
            const bool fully_unmasked = w_full && (tile_n == BKV) &&
                                        (tile_kv0 >= w_kv_beg_max) &&
                                        ((tile_kv0 + BKV - 1) <= w_q_pos_min);
            if (fully_unmasked) {
                float mt_lo = -1e30f;
                float mt_hi = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= detail::kAttnScaleD128Log2E;
                    s[nt][1] *= detail::kAttnScaleD128Log2E;
                    s[nt][2] *= detail::kAttnScaleD128Log2E;
                    s[nt][3] *= detail::kAttnScaleD128Log2E;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

                const float mn_lo = fmaxf(m_lo, mt_lo);
                const float mn_hi = fmaxf(m_hi, mt_hi);
                const float al_lo = (l_lo > 0.0f) ? detail::ex2_approx(m_lo - mn_lo) : 0.0f;
                const float al_hi = (l_hi > 0.0f) ? detail::ex2_approx(m_hi - mn_hi) : 0.0f;

                if (l_lo > 0.0f || l_hi > 0.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = n0 + 1;
                    const float p00 = detail::ex2_approx(s[n0][0] - mn_lo);
                    const float p01 = detail::ex2_approx(s[n0][1] - mn_lo);
                    const float p10 = detail::ex2_approx(s[n1][0] - mn_lo);
                    const float p11 = detail::ex2_approx(s[n1][1] - mn_lo);
                    ps_lo += (p00 + p01) + (p10 + p11);

                    const float p02 = detail::ex2_approx(s[n0][2] - mn_hi);
                    const float p03 = detail::ex2_approx(s[n0][3] - mn_hi);
                    const float p12 = detail::ex2_approx(s[n1][2] - mn_hi);
                    const float p13 = detail::ex2_approx(s[n1][3] - mn_hi);
                    ps_hi += (p02 + p03) + (p12 + p13);

                    pa[ks][0] = detail::pack_f2_bf162_u32(p00, p01);
                    pa[ks][1] = detail::pack_f2_bf162_u32(p02, p03);
                    pa[ks][2] = detail::pack_f2_bf162_u32(p10, p11);
                    pa[ks][3] = detail::pack_f2_bf162_u32(p12, p13);
                }
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 2);
                l_lo = fmaf(l_lo, al_lo, ps_lo);
                m_lo = mn_lo;
                l_hi = fmaf(l_hi, al_hi, ps_hi);
                m_hi = mn_hi;
            } else {
                float mt_lo = -1e30f;
                float mt_hi = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tk0 = nt * 8 + t4 * 2;
                    const int tk1 = tk0 + 1;
                    const int p0  = tile_kv0 + tk0;
                    const int p1  = tile_kv0 + tk1;
                    const bool v0_lo = (tk0 < tile_n) && (p0 >= kv_beg_lo) && (p0 <= q_pos_lo);
                    const bool v1_lo = (tk1 < tile_n) && (p1 >= kv_beg_lo) && (p1 <= q_pos_lo);
                    const bool v0_hi = (tk0 < tile_n) && (p0 >= kv_beg_hi) && (p0 <= q_pos_hi);
                    const bool v1_hi = (tk1 < tile_n) && (p1 >= kv_beg_hi) && (p1 <= q_pos_hi);
                    s[nt][0] = v0_lo ? (s[nt][0] * detail::kAttnScaleD128Log2E) : -1e30f;
                    s[nt][1] = v1_lo ? (s[nt][1] * detail::kAttnScaleD128Log2E) : -1e30f;
                    s[nt][2] = v0_hi ? (s[nt][2] * detail::kAttnScaleD128Log2E) : -1e30f;
                    s[nt][3] = v1_hi ? (s[nt][3] * detail::kAttnScaleD128Log2E) : -1e30f;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

                const bool  any_lo = (mt_lo > -1e29f);
                const bool  any_hi = (mt_hi > -1e29f);
                const float mn_lo  = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi  = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const float al_lo  = any_lo ? ((l_lo > 0.0f) ? detail::ex2_approx(m_lo - mn_lo) : 0.0f) : 1.0f;
                const float al_hi  = any_hi ? ((l_hi > 0.0f) ? detail::ex2_approx(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = n0 + 1;
                    const float p00 = (s[n0][0] > -1e29f) ? detail::ex2_approx(s[n0][0] - mn_lo) : 0.0f;
                    const float p01 = (s[n0][1] > -1e29f) ? detail::ex2_approx(s[n0][1] - mn_lo) : 0.0f;
                    const float p10 = (s[n1][0] > -1e29f) ? detail::ex2_approx(s[n1][0] - mn_lo) : 0.0f;
                    const float p11 = (s[n1][1] > -1e29f) ? detail::ex2_approx(s[n1][1] - mn_lo) : 0.0f;
                    ps_lo += (p00 + p01) + (p10 + p11);

                    const float p02 = (s[n0][2] > -1e29f) ? detail::ex2_approx(s[n0][2] - mn_hi) : 0.0f;
                    const float p03 = (s[n0][3] > -1e29f) ? detail::ex2_approx(s[n0][3] - mn_hi) : 0.0f;
                    const float p12 = (s[n1][2] > -1e29f) ? detail::ex2_approx(s[n1][2] - mn_hi) : 0.0f;
                    const float p13 = (s[n1][3] > -1e29f) ? detail::ex2_approx(s[n1][3] - mn_hi) : 0.0f;
                    ps_hi += (p02 + p03) + (p12 + p13);

                    pa[ks][0] = detail::pack_f2_bf162_u32(p00, p01);
                    pa[ks][1] = detail::pack_f2_bf162_u32(p02, p03);
                    pa[ks][2] = detail::pack_f2_bf162_u32(p10, p11);
                    pa[ks][3] = detail::pack_f2_bf162_u32(p12, p13);
                }
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 2);
                if (any_lo) {
                    l_lo = fmaf(l_lo, al_lo, ps_lo);
                    m_lo = mn_lo;
                }
                if (any_hi) {
                    l_hi = fmaf(l_hi, al_hi, ps_hi);
                    m_hi = mn_hi;
                }
            }

            // O_rot[16, 128] += P[16, 32] @ V_rot[32, 128] via ldmatrix.x2.trans + m16n8k16 FP32-accum TC
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int r_v = ks * 16 + rv;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    uint32_t vb0, vb1;
                    const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh_v[r_v][detail::swz128_chunk(r_v, dt)]));
                    detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                    detail::mma_m16n8k16_bf16(
                        o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                        pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    // Ensure all warps finished reading `sh_qe.q` before aliasing `sh_qe.ep`
    __syncthreads();

    if (!w_valid) return;

    // 4. Epilogue: normalize FP32 `O_rot`, apply single inverse `D_128 * H128`, coalesced BF16 store!
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const bool live_l = (half == 0) ? (l_lo > 0.0f) : (l_hi > 0.0f);
        const float inv   = (half == 0) ? inv_lo : inv_hi;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const float v0 = (half == 0) ? o[dt][0] : o[dt][2];
            const float v1 = (half == 0) ? o[dt][1] : o[dt][3];
            sh_qe.ep[wp][g][dt * 8 + t4 * 2 + 0] = live_l ? (v0 * inv) : 0.0f;
            sh_qe.ep[wp][g][dt * 8 + t4 * 2 + 1] = live_l ? (v1 * inv) : 0.0f;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = w_first + half * 8 + r;
            if (q_idx >= total_q) break; // Warp-uniform break: all 32 lanes execute FWHT together!
            const int qt = q_idx / gqa;
            const int lq = q_idx - qt * gqa;
            const int hq = kvh * gqa + lq;

            float ov[4] = {
                sh_qe.ep[wp][r][lane * 4 + 0],
                sh_qe.ep[wp][r][lane * 4 + 1],
                sh_qe.ep[wp][r][lane * 4 + 2],
                sh_qe.ep[wp][r][lane * 4 + 3]
            };
            detail::hadamard_rademacher_inv_warp_4(ov, lane, 1.0f);
            detail::store_bf16_4(out + (static_cast<size_t>(qt) * n_q + hq) * D, lane, ov);
        }
        __syncwarp();
    }
}

// ============================================================================
// 4. Clean Host Launch Helpers (shared by MiniMax-M2, AFMoE, and unit tests)
// ============================================================================
template <KvCodecKind CODEC, int N_SPLITS = kDefaultCodecSplits>
inline void launch_d128_kv_codec_decode_t1(
    const __nv_bfloat16* Q,
    const void* K_cache, const void* K_sc,
    const void* V_cache, const void* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    const int32_t* d_pos, int pos_offset,
    int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream
) {
    const int gqa        = n_q / n_kv;
    const int gqa_groups = (gqa + 7) / 8;
    const int block_t    = (gqa <= 4) ? 128 : 256;
    d128_kv_codec_split_t1_kernel<CODEC, N_SPLITS>
        <<<dim3(N_SPLITS, n_kv, gqa_groups), block_t, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o,
            d_pos, pos_offset, n_q, n_kv, cap, window_size, is_ring);
    d128_kv_codec_split_reduce_t1_kernel<N_SPLITS, true>
        <<<n_q, 32, 0, stream>>>(part_m, part_l, part_o, out);
}

template <KvCodecKind CODEC>
inline void launch_d128_kv_codec_prefill(
    const __nv_bfloat16* Q,
    const void* K_cache, const void* K_sc,
    const void* V_cache, const void* V_sc,
    __nv_bfloat16* out,
    int T, int pos_offset,
    int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream
) {
    if (T <= 0 || n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0) return;
    const int gqa = n_q / n_kv;
    if (optc_d128_codec_tc_prefill_enabled()) {
        const int total_q = T * gqa;
        const dim3 grid((total_q + 127) / 128, n_kv);
        d128_kv_codec_prefill_tc_256t_kernel<CODEC><<<grid, 256, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, out,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring);
    } else {
        const int gqa_groups = (gqa + 7) / 8;
        const int block_t    = (gqa <= 4) ? 128 : 256;
        d128_kv_codec_prefill_kernel<CODEC>
            <<<dim3(T, n_kv, gqa_groups), block_t, 0, stream>>>(
                Q, K_cache, K_sc, V_cache, V_sc, out,
                pos_offset, n_q, n_kv, cap, window_size, is_ring);
    }
}

} // namespace optc::d128_kv
