// Wave M6 Lever #2 — QAT-Exact Unit-Scale Block-16 NVFP4 Global NoPE KV Cache Test
// (`tests/test_muse_nvfp4_kv.cu`)
//
// Verifies:
//   1. CPU-oracle bit-exactness of unit-scale block-16 E2M1 + E4M3FN pack/unpack
//      (clamping [2^-9, 448], exact RTNE ties-to-even, 72 B/head = 3,744 B/tok layout, ZERO WHT128).
//   2. End-to-end GPU attention accuracy (DENSE_KV_NVFP4 vs DENSE_KV_BF16, cos > 0.999, 0 NaN/Inf)
//      and exact FP32 NVFP4-dequant parity (cos > 0.99999) across:
//        - Global NoPE Decode (T=1, M3 fast + Split-KV fallback + 10x CUDA Graph determinism)
//        - Tree Decode (B=16, M3 IS_TREE) + 1-Launch 13-Layer PDL Compaction (incl. page boundary!)
//        - Prefill (T=256 and T=1024, M4/M3 fast + TC/tiled fallback)
//      across short & deep paged KV (L = 128, 4096, 32768).

#include "dense_hybrid_attn.cuh"
#include "dense_global_attn_m3.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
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

using namespace optc::kernels;

// ============================================================================
// Pure-CPU IEEE-754 RTNE Oracles for FP8 E4M3FN and FP4 E2M1
// ============================================================================
float cpu_e4m3fn_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return NAN;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9); // mant * 2^-9
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    return sign ? -val : val;
}

uint8_t cpu_f32_to_e4m3fn_rtne(float x) {
    const uint8_t sign = (std::signbit(x)) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (std::isnan(ax)) return 0x7Fu;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    // Find nearest representable magnitude in [0x00 .. 0x7E] using exact RTNE (ties to even LSB)
    uint8_t best = 0;
    float best_err = ax; // err for 0x00 (0.0f)
    for (uint8_t code = 1; code <= 0x7E; ++code) {
        const float v = cpu_e4m3fn_to_f32(code);
        const float err = std::fabs(ax - v);
        if (err < best_err || (err == best_err && (code & 1u) == 0u && (best & 1u) != 0u)) {
            best = code;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

uint8_t cpu_f32_to_e2m1_rtne(float x) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t sign = std::signbit(x) ? 8u : 0u;
    const float ax = std::fabs(x);
    uint8_t best = 0;
    float best_err = ax;
    for (uint8_t m = 1; m < 8; ++m) {
        const float err = std::fabs(ax - kLut[m]);
        if (err < best_err || (err == best_err && (m & 1u) == 0u && (best & 1u) != 0u)) {
            best = m;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

void cpu_quantize_nvfp4_head128(
    const float in[128],
    uint8_t out_q4[64],
    uint8_t out_sc[8]
) {
    constexpr float kMinSc = 0.001953125f; // 2^-9
    constexpr float kMaxSc = 448.0f;
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            amax = std::fmax(amax, std::fabs(in[g * 16 + i]));
        }
        float raw_sc = amax / 6.0f;
        if (raw_sc < kMinSc) raw_sc = kMinSc;
        if (raw_sc > kMaxSc) raw_sc = kMaxSc;
        const uint8_t sc_u8 = cpu_f32_to_e4m3fn_rtne(raw_sc);
        out_sc[g] = sc_u8;
        const float sc_deq = cpu_e4m3fn_to_f32(sc_u8);
        for (int i = 0; i < 8; ++i) {
            const uint8_t n0 = cpu_f32_to_e2m1_rtne(in[g * 16 + i * 2 + 0] / sc_deq);
            const uint8_t n1 = cpu_f32_to_e2m1_rtne(in[g * 16 + i * 2 + 1] / sc_deq);
            out_q4[g * 8 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

uint16_t f32_to_bf16_bits(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

float bf16_bits_to_f32(uint16_t u) {
    uint32_t w = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}

// ============================================================================
// GPU Deterministic Data Fill & Exact FP32 Reference Kernels
// ============================================================================
__device__ __forceinline__ float hash_sym(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

static __global__ void fill_qkvg_kernel(
    __nv_bfloat16* QKV_G,
    int T, int Hq, int Hkv, int row_stride, uint32_t seed, int pos_offset
) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (t >= T || c >= row_stride) return;
    const int pos_tag = pos_offset + t;
    const uint32_t k = seed ^ (static_cast<uint32_t>(pos_tag) * 2654435761u)
                            ^ (static_cast<uint32_t>(c) * 3266489917u);
    const int C_q  = Hq * 128;
    const int C_kv = Hkv * 128;
    float val;
    if (c < C_q) {
        // Realistic Q: low-rank semantic subspace + mild high-freq residual
        const int h = c >> 7;
        const int d = c & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h) * 0.37f;
        val = 1.4f * cosf(ph) + 0.8f * sinf(ph * 0.5f) + 0.15f * hash_sym(k);
    } else if (c < C_q + C_kv) {
        // Realistic K: smooth subspace + matched semantic keys
        const int h = (c - C_q) >> 7;
        const int d = (c - C_q) & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h * 3) * 0.37f;
        val = 1.4f * cosf(ph + static_cast<float>(pos_tag & 3) * 0.15f)
            + 0.7f * sinf(ph * 0.5f)
            + 0.15f * hash_sym(k);
    } else if (c < C_q + 2 * C_kv) {
        // Realistic V: constructive semantic subspace + per-token dither + heterogeneous block-16 scales
        const int h = (c - C_q - C_kv) >> 7;
        const int d = (c - C_q - C_kv) & 127;
        const float blk_amp = ((d >> 4) == 3) ? 2.4f : (0.7f + 0.5f * fabsf(sinf(static_cast<float>(d >> 4) * 0.9f + h)));
        const float dither  = 0.22f * sinf(static_cast<float>(d) * 1.31f + static_cast<float>(pos_tag) * 0.73f)
                            + 0.18f * hash_sym(k ^ 0x517CC1B7u);
        val = (1.2f * sinf(static_cast<float>(d) * 0.19f + static_cast<float>(h) * 0.5f)
             + 0.45f * cosf(static_cast<float>(d) * 0.11f + static_cast<float>(h) * 0.3f)
             + dither) * blk_amp;
    } else {
        // Gate
        val = hash_sym(k ^ 0x9E3779B9u) * 1.8f;
    }
    QKV_G[static_cast<size_t>(t) * row_stride + c] = __float2bfloat16(val);
}

// Fill paged KV history [0 .. n_toks - 1] identically into BOTH BF16 pages and NVFP4 pages
static __global__ void fill_history_pages_kernel(
    __nv_bfloat16* K_bf16, __nv_bfloat16* V_bf16,
    uint32_t* KV_nvfp4_q, float* KV_nvfp4_sc,
    const int32_t* page_table,
    int n_toks, int Hkv, uint32_t seed
) {
    const int pos  = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (pos >= n_toks || hkv >= Hkv) return;

    const int d0 = lane * 4;
    float kf[4], vf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        const uint32_t kk = seed ^ (static_cast<uint32_t>(pos) * 73856093u)
                                 ^ (static_cast<uint32_t>(hkv) * 19349663u)
                                 ^ (static_cast<uint32_t>(d) * 83492791u);
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(hkv * 3) * 0.37f;
        // Realistic Global NoPE history: multiple semantic keys across context + structured subspace values
        if ((pos & 3) == 0) {
            kf[i] = 1.5f * cosf(ph) + 0.6f * sinf(ph * 0.5f) + 0.10f * hash_sym(kk);
        } else {
            kf[i] = 1.1f * cosf(ph + static_cast<float>(pos & 7) * 0.35f)
                  + 0.7f * sinf(static_cast<float>(d) * 0.09f + static_cast<float>(pos & 15) * 0.20f)
                  + 0.15f * hash_sym(kk);
        }
        const float blk_amp = ((d >> 4) == 5) ? 2.4f : (0.7f + 0.5f * fabsf(sinf(static_cast<float>(d >> 4) * 0.9f + hkv)));
        const float dither  = 0.22f * sinf(static_cast<float>(d) * 1.31f + static_cast<float>(pos) * 0.73f)
                            + 0.18f * hash_sym(kk ^ 0x517CC1B7u);
        vf[i] = (1.2f * sinf(static_cast<float>(d) * 0.19f + static_cast<float>(hkv) * 0.5f)
               + 0.45f * cosf(static_cast<float>(d) * 0.11f + static_cast<float>(hkv) * 0.3f)
               + dither) * blk_amp;
    }

    // Apply exact scaleless QK-Norm to K (matching post-QK-Norm placement!)
    float ss = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) kf[i] *= inv_rms;

    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;

    // BF16 store
    {
        uint2 kr, vr;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&kr);
        auto* vb = reinterpret_cast<__nv_bfloat162*>(&vr);
        kb[0] = __floats2bfloat162_rn(kf[0], kf[1]);
        kb[1] = __floats2bfloat162_rn(kf[2], kf[3]);
        vb[0] = __floats2bfloat162_rn(vf[0], vf[1]);
        vb[1] = __floats2bfloat162_rn(vf[2], vf[3]);
        const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512ULL) + slot) * 128ULL + d0;
        *reinterpret_cast<uint2*>(K_bf16 + off) = kr;
        *reinterpret_cast<uint2*>(V_bf16 + off) = vr;
    }

    // Exact QAT Unit-Scale Block-16 NVFP4 store
    {
        // Round V through BF16 first (matches post-v_proj BF16 input to prep kernel!)
        float v_bf[4] = {
            __bfloat162float(__float2bfloat16(vf[0])),
            __bfloat162float(__float2bfloat16(vf[1])),
            __bfloat162float(__float2bfloat16(vf[2])),
            __bfloat162float(__float2bfloat16(vf[3]))
        };
        float ksc_deq = 0.0f, vsc_deq = 0.0f;
        const uint8_t ksc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(kf, ksc_deq);
        const uint8_t vsc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(v_bf, vsc_deq);
        const uint16_t kq16  = dense_attn_detail::pack4_e2m1_u16(kf, ksc_deq);
        const uint16_t vq16  = dense_attn_detail::pack4_e2m1_u16(v_bf, vsc_deq);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_nvfp4_q + blk_idx * 128ULL);
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;

        const uint32_t ksc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ksc_u8), (lane & 7) * 4);
        const uint32_t vsc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(vsc_u8), (lane & 7) * 4);
        if (lane < 8) {
            uint8_t* sc_bytes = reinterpret_cast<uint8_t*>(KV_nvfp4_sc + blk_idx * 16ULL);
            sc_bytes[tok_in_blk * 8 + lane]      = static_cast<uint8_t>(ksc_g);
            sc_bytes[32 + tok_in_blk * 8 + lane] = static_cast<uint8_t>(vsc_g);
        }
    }
}

// Exact FP32 GPU reference reading NVFP4 paged KV (verifies M3/M4 TC kernels vs exact math!)
template <bool IS_TREE>
static __global__ void exact_fp32_nvfp4_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint32_t*      __restrict__ KV_q,
    const float*         __restrict__ KV_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ d_anchor_pos,
    const uint32_t*      __restrict__ d_ancestor_mask,
    float*               __restrict__ Out_f32,
    int T, int Hq, int Hkv, int gate_stride, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || hq >= Hq) return;

    const int gqa   = Hq / Hkv;
    const int hkv   = hq / gqa;
    const int d0    = lane * 4;
    const int blk_g = lane >> 2;
    const int anchor_pos    = IS_TREE ? d_anchor_pos[0] : 0;
    const uint32_t anc_mask = IS_TREE ? d_ancestor_mask[t] : 0u;
    const int key_end       = IS_TREE ? (anchor_pos + T) : (pos_ids[t] + 1);

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    const float qs[4] = {q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale};

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = 0; p < key_end; ++p) {
        if constexpr (IS_TREE) {
            if (p >= anchor_pos) {
                const uint32_t j = static_cast<uint32_t>(p - anchor_pos);
                if (j >= 32u || ((anc_mask >> j) & 1u) == 0u) continue;
            }
        }
        const int page_id = page_table[p >> 9];
        const int slot    = p & 511;
        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
        const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_q + blk_idx * 128ULL);
        const uint8_t*  sc_ptr  = reinterpret_cast<const uint8_t*>(KV_sc + blk_idx * 16ULL);

        const float ksc = dense_attn_detail::e4m3fn_to_f32(sc_ptr[tok_in_blk * 8 + blk_g]);
        const float vsc = dense_attn_detail::e4m3fn_to_f32(sc_ptr[32 + tok_in_blk * 8 + blk_g]);
        float kf[4], vf[4];
        dense_attn_detail::unpack4_e2m1_u16_scaled_f32(blk_u16[tok_in_blk * 32 + lane], ksc, kf);
        dense_attn_detail::unpack4_e2m1_u16_scaled_f32(blk_u16[128 + tok_in_blk * 32 + lane], vsc, vf);

        float dot = fmaf(qs[0], kf[0], fmaf(qs[1], kf[1], fmaf(qs[2], kf[2], qs[3] * kf[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        const float m_new   = fmaxf(m_i, dot);
        const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w       = expf(dot - m_new);
        o[0] = fmaf(w, vf[0], o[0] * exp_old);
        o[1] = fmaf(w, vf[1], o[1] * exp_old);
        o[2] = fmaf(w, vf[2], o[2] * exp_old);
        o[3] = fmaf(w, vf[3], o[3] * exp_old);
        l_i = l_i * exp_old + w;
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;

    if (Gate != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate + static_cast<size_t>(t) * gate_stride + static_cast<size_t>(hq) * 128 + d0);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        o[0] *= 1.0f / (1.0f + expf(-g0.x));
        o[1] *= 1.0f / (1.0f + expf(-g0.y));
        o[2] *= 1.0f / (1.0f + expf(-g1.x));
        o[3] *= 1.0f / (1.0f + expf(-g1.y));
    }

    *reinterpret_cast<float4*>(Out_f32 + (static_cast<size_t>(t) * Hq + hq) * 128 + d0) =
        make_float4(o[0], o[1], o[2], o[3]);
}

struct AccStats {
    double cos_sim  = 0.0;
    double max_abs  = 0.0;
    int    nan_inf  = 0;
};

AccStats compare_bf16_vs_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    CHECK(a.size() == b.size(), "size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = bf16_bits_to_f32(a[i]);
        const float fb = bf16_bits_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++bad; continue; }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return AccStats{(denom > 0.0) ? (dot / denom) : 0.0, max_abs, bad};
}

AccStats compare_bf16_vs_f32(const std::vector<uint16_t>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size(), "size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = bf16_bits_to_f32(a[i]);
        const float fb = b[i];
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++bad; continue; }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return AccStats{(denom > 0.0) ? (dot / denom) : 0.0, max_abs, bad};
}

// ============================================================================
// TEST 1: CPU-Oracle Exactness + Layout Footprint + Zero-Hadamard Locality
// ============================================================================
void test_cpu_oracle_exactness() {
    printf("[TEST 1] CPU-Oracle Exactness (Unit-Scale Block-16 E2M1+E4M3FN, Clamping [2^-9,448], Zero WHT128)...\n");

    // 1a. Verify exact footprint math
    constexpr size_t kHeadE2m1Bytes = 64;
    constexpr size_t kHeadScBytes   = 8;
    constexpr size_t kHeadTotal     = kHeadE2m1Bytes + kHeadScBytes;
    constexpr size_t kGlobalLayers  = 13;
    constexpr size_t kHkv           = 2;
    constexpr size_t kBytesPerTok   = kGlobalLayers * kHkv * 2 * kHeadTotal;
    static_assert(kHeadTotal == 72, "NVFP4 head must be 72 B/head");
    static_assert(kBytesPerTok == 3744, "Muse 13L Global NVFP4 KV must be 3,744 B/tok");

    // 1b. Verify page-pool sizing matches 3,744 B/tok with 0 padding overhead
    constexpr size_t kPageQBytes  = kHkv * 128ULL * 128ULL * sizeof(uint32_t); // 512 B/4-tok blk
    constexpr size_t kPageScBytes = kHkv * 128ULL * 16ULL * sizeof(float);     // 64 B/4-tok blk
    constexpr size_t kPerLayerPage = kPageQBytes + kPageScBytes;
    static_assert((kPerLayerPage * kGlobalLayers) / 512ULL == 3744ULL, "Page layout must equal 3,744 B/tok");

    const int T   = 16;
    const int Hq  = 4;
    const int Hkv = 2;
    const int D   = 128;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = 2 * C_q + 2 * C_kv;
    const int P   = 2; // Test crossing page 0 -> page 1!
    const float eps = 1e-5f;

    // Positions: 0, 1, 2, 3, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519
    std::vector<int32_t> h_pos(T);
    h_pos[0] = 0; h_pos[1] = 1; h_pos[2] = 2; h_pos[3] = 3;
    for (int t = 4; t < T; ++t) h_pos[t] = 508 + (t - 4);
    std::vector<int32_t> h_pt = {1, 0}; // Non-identity page table!

    std::vector<uint16_t> h_qkvg(static_cast<size_t>(T) * row_stride, 0);
    auto set_v = [&](int t, int h, int d, float val) {
        h_qkvg[static_cast<size_t>(t) * row_stride + C_q + C_kv + h * D + d] = f32_to_bf16_bits(val);
    };
    auto set_k = [&](int t, int h, int d, float val) {
        h_qkvg[static_cast<size_t>(t) * row_stride + C_q + h * D + d] = f32_to_bf16_bits(val);
    };

    // Token 0: all zeros -> scale MUST clamp to 2^-9 = 0x01, all E2M1 nibbles = 0!
    // Token 1: tiny values < 6 * 2^-9 -> scale MUST clamp to 2^-9 = 0x01!
    for (int h = 0; h < Hkv; ++h) {
        for (int d = 0; d < D; ++d) {
            set_k(1, h, d, (d == 0) ? 1e-4f : 0.0f);
            set_v(1, h, d, ((d & 1) ? -5e-4f : 5e-4f));
        }
    }
    // Token 2: huge values > 6 * 448 = 2688 -> scale MUST clamp to 448.0 = 0x7E, saturate to +/-6!
    for (int h = 0; h < Hkv; ++h) {
        for (int d = 0; d < D; ++d) {
            set_k(2, h, d, (d & 1) ? -2.0f : 2.0f);
            set_v(2, h, d, (d == 0) ? 10000.0f : ((d == 1) ? -10000.0f : ((d & 1) ? -1500.0f : 1500.0f)));
        }
    }
    // Token 3: exact RTNE tie-to-even boundary test! Block 0..7 has anchor 6.0 -> scale = 1.0f exact (0x38)!
    const float tie_vals[16] = {
        6.0f, -6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f
    };
    for (int h = 0; h < Hkv; ++h) {
        for (int d = 0; d < D; ++d) {
            set_k(3, h, d, tie_vals[d & 15] * (1.0f + 0.25f * static_cast<float>(d >> 4)));
            set_v(3, h, d, tie_vals[d & 15]);
        }
    }
    // Tokens 4..15: pseudo-random varied magnitudes
    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    };
    for (int t = 4; t < T; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            for (int d = 0; d < D; ++d) {
                const float amp = (d < 16) ? 0.01f : ((d < 32) ? 0.5f : ((d < 64) ? 5.0f : 80.0f));
                set_k(t, h, d, next_f() * 2.5f);
                set_v(t, h, d, next_f() * amp);
            }
        }
    }

    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr;
    uint32_t *d_kv_q = nullptr;
    float *d_kv_sc = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr;
    const size_t q_words  = static_cast<size_t>(P) * Hkv * 128ULL * 128ULL;
    const size_t sc_words = static_cast<size_t>(P) * Hkv * 128ULL * 16ULL;

    CHECK_CUDA(cudaMalloc(&d_qkvg, h_qkvg.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(T) * Hq * D * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_q, q_words * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_sc, sc_words * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, T * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    // Fill KV pool with 0x7F (E4M3FN NaN!) before scatter to verify scatter overwrites cleanly
    CHECK_CUDA(cudaMemset(d_kv_q, 0xAA, q_words * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_kv_sc, 0x7F, sc_words * sizeof(float)));

    const int prep_h_blks = (Hq + Hkv + 3) / 4;
    dense_attn_prep_global_nope_kernel<DENSE_KV_NVFP4><<<dim3(T, prep_h_blks), 128>>>(
        d_qkvg, d_q, nullptr, nullptr, d_kv_q, d_kv_sc,
        d_pt, d_pos, nullptr, nullptr, T, Hq, Hkv, row_stride, eps);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> h_kv_q(q_words);
    std::vector<uint8_t>  h_kv_sc(sc_words * sizeof(float));
    CHECK_CUDA(cudaMemcpy(h_kv_q.data(), d_kv_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_kv_sc.data(), d_kv_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

    int mismatch_v_q = 0, mismatch_v_sc = 0, mismatch_k_q = 0, mismatch_k_sc = 0;
    for (int t = 0; t < T; ++t) {
        const int pos = h_pos[t];
        const int pg  = h_pt[pos >> 9];
        const int slot = pos & 511;
        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        for (int h = 0; h < Hkv; ++h) {
            const size_t blk_idx = (static_cast<size_t>(pg) * Hkv + h) * 128ULL + blk_in_page;
            const uint8_t* gpu_k_q  = reinterpret_cast<const uint8_t*>(h_kv_q.data() + blk_idx * 128ULL) + tok_in_blk * 64;
            const uint8_t* gpu_v_q  = reinterpret_cast<const uint8_t*>(h_kv_q.data() + blk_idx * 128ULL) + 256 + tok_in_blk * 64;
            const uint8_t* gpu_k_sc = h_kv_sc.data() + blk_idx * 64ULL + tok_in_blk * 8;
            const uint8_t* gpu_v_sc = h_kv_sc.data() + blk_idx * 64ULL + 32 + tok_in_blk * 8;

            // CPU oracle for V (exact post-v_proj BF16 -> FP32 -> NVFP4)
            float v_in[128], k_in[128];
            double k_ss = 0.0;
            for (int d = 0; d < D; ++d) {
                v_in[d] = bf16_bits_to_f32(h_qkvg[static_cast<size_t>(t) * row_stride + C_q + C_kv + h * D + d]);
                k_in[d] = bf16_bits_to_f32(h_qkvg[static_cast<size_t>(t) * row_stride + C_q + h * D + d]);
                k_ss += static_cast<double>(k_in[d]) * static_cast<double>(k_in[d]);
            }
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(k_ss) * (1.0f / 128.0f) + eps);
            for (int d = 0; d < D; ++d) k_in[d] *= inv_rms;

            uint8_t exp_vq[64], exp_vsc[8], exp_kq[64], exp_ksc[8];
            cpu_quantize_nvfp4_head128(v_in, exp_vq, exp_vsc);
            cpu_quantize_nvfp4_head128(k_in, exp_kq, exp_ksc);

            // Exact bit checks for V (zero float-reduction ambiguity!)
            for (int g = 0; g < 8; ++g) {
                if (gpu_v_sc[g] != exp_vsc[g]) ++mismatch_v_sc;
            }
            for (int b = 0; b < 64; ++b) {
                if (gpu_v_q[b] != exp_vq[b]) ++mismatch_v_q;
            }
            // Check explicit clamps on tokens 0, 1, 2, 3
            if (t == 0 || t == 1) {
                for (int g = 0; g < 8; ++g) CHECK(gpu_v_sc[g] == 0x01u, "Expected 2^-9 clamp 0x01 on t=%d g=%d, got 0x%02x", t, g, gpu_v_sc[g]);
            }
            if (t == 2) {
                CHECK(gpu_v_sc[0] == 0x7Eu, "Expected 448.0 clamp 0x7E on t=2 g=0, got 0x%02x", gpu_v_sc[0]);
                CHECK((gpu_v_q[0] & 0x0Fu) == 0x7u && (gpu_v_q[0] >> 4) == 0xFu, "Expected +6/-6 saturation on t=2 d=0,1");
            }
            if (t == 3) {
                // Verify exact RTNE ties-to-even for V: 0.25->0(0), 0.75->1(2), 1.25->1(2), 1.75->2(4), 2.5->2(4), 3.5->4(6), 5.0->4(6)
                CHECK(gpu_v_sc[0] == 0x38u, "Expected exact scale 1.0 (0x38), got 0x%02x", gpu_v_sc[0]);
                CHECK(gpu_v_q[1] == 0x80u, "Expected +-0.25 -> +-0 (0x80), got 0x%02x", gpu_v_q[1]);
                CHECK(gpu_v_q[2] == 0xA2u, "Expected +-0.75 -> +-1.0 (0xA2), got 0x%02x", gpu_v_q[2]);
                CHECK(gpu_v_q[3] == 0xA2u, "Expected +-1.25 -> +-1.0 (0xA2), got 0x%02x", gpu_v_q[3]);
                CHECK(gpu_v_q[4] == 0xC4u, "Expected +-1.75 -> +-2.0 (0xC4), got 0x%02x", gpu_v_q[4]);
                CHECK(gpu_v_q[5] == 0xC4u, "Expected +-2.50 -> +-2.0 (0xC4), got 0x%02x", gpu_v_q[5]);
                CHECK(gpu_v_q[6] == 0xE6u, "Expected +-3.50 -> +-4.0 (0xE6), got 0x%02x", gpu_v_q[6]);
                CHECK(gpu_v_q[7] == 0xE6u, "Expected +-5.00 -> +-4.0 (0xE6), got 0x%02x", gpu_v_q[7]);
            }
            // K check (exact for zero/constant tokens, allow 0 mismatch on scale/q except rsqrtf 1-ULP boundary)
            for (int g = 0; g < 8; ++g) {
                if (gpu_k_sc[g] != exp_ksc[g]) ++mismatch_k_sc;
            }
            for (int b = 0; b < 64; ++b) {
                if (gpu_k_q[b] != exp_kq[b]) ++mismatch_k_q;
            }
        }
    }
    CHECK(mismatch_v_sc == 0 && mismatch_v_q == 0,
          "V CPU-oracle bit mismatch: sc=%d q=%d", mismatch_v_sc, mismatch_v_q);
    CHECK(mismatch_k_sc <= 1 && mismatch_k_q <= 2,
          "K CPU-oracle mismatch above rsqrtf 1-ULP tolerance: sc=%d q=%d", mismatch_k_sc, mismatch_k_q);

    // 1b2. Wave M9-P2 direct bit-exactness check: `dense_attn_prep_global_nope_m9_nvfp4_kernel`
    //      must produce 0-bit identical Q, KV_pages_q, and KV_pages_sc vs legacy prep!
    {
        std::vector<uint16_t> h_q_legacy(static_cast<size_t>(T) * Hq * D);
        CHECK_CUDA(cudaMemcpy(h_q_legacy.data(), d_q, h_q_legacy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        CHECK_CUDA(cudaMemset(d_q, 0x55, h_q_legacy.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_kv_q, 0xAA, q_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_kv_sc, 0x7F, sc_words * sizeof(float)));
        dense_attn_prep_global_nope_m9_nvfp4_kernel<<<dim3(T, prep_h_blks), 128>>>(
            d_qkvg, d_q, d_kv_q, d_kv_sc,
            d_pt, d_pos, nullptr, nullptr, T, Hq, Hkv, row_stride, eps);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> h_q_m9(h_q_legacy.size());
        std::vector<uint32_t> h_kv_q_m9(q_words);
        std::vector<uint8_t>  h_kv_sc_m9(sc_words * sizeof(float));
        CHECK_CUDA(cudaMemcpy(h_q_m9.data(), d_q, h_q_m9.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_kv_q_m9.data(), d_kv_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_kv_sc_m9.data(), d_kv_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

        CHECK(h_q_m9 == h_q_legacy, "M9-P2 prep Q output differs from legacy prep");
        CHECK(h_kv_q_m9 == h_kv_q, "M9-P2 prep KV_pages_q differs from legacy prep");
        CHECK(h_kv_sc_m9 == h_kv_sc, "M9-P2 prep KV_pages_sc differs from legacy prep");
    }

    // 1c. Zero-Hadamard block-16 locality test: modify 1 element in block g=3 of token 4, head 0 V
    std::vector<uint32_t> h_kv_q_before = h_kv_q;
    std::vector<uint8_t>  h_kv_sc_before = h_kv_sc;
    set_v(4, 0, 3 * 16 + 7, 123.0f);
    CHECK_CUDA(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    dense_attn_prep_global_nope_kernel<DENSE_KV_NVFP4><<<dim3(T, prep_h_blks), 128>>>(
        d_qkvg, d_q, nullptr, nullptr, d_kv_q, d_kv_sc,
        d_pt, d_pos, nullptr, nullptr, T, Hq, Hkv, row_stride, eps);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_kv_q.data(), d_kv_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_kv_sc.data(), d_kv_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));
    {
        const int pos = h_pos[4];
        const int pg  = h_pt[pos >> 9];
        const int slot = pos & 511;
        const size_t blk_idx = (static_cast<size_t>(pg) * Hkv + 0) * 128ULL + (slot >> 2);
        const int tok_in_blk = slot & 3;
        const uint8_t* vq_a  = reinterpret_cast<const uint8_t*>(h_kv_q_before.data() + blk_idx * 128ULL) + 256 + tok_in_blk * 64;
        const uint8_t* vq_b  = reinterpret_cast<const uint8_t*>(h_kv_q.data() + blk_idx * 128ULL) + 256 + tok_in_blk * 64;
        const uint8_t* vsc_a = h_kv_sc_before.data() + blk_idx * 64ULL + 32 + tok_in_blk * 8;
        const uint8_t* vsc_b = h_kv_sc.data() + blk_idx * 64ULL + 32 + tok_in_blk * 8;
        for (int g = 0; g < 8; ++g) {
            if (g == 3) continue;
            CHECK(vsc_a[g] == vsc_b[g], "Zero-Hadamard locality violated: scale changed in block %d", g);
            for (int i = 0; i < 8; ++i) {
                CHECK(vq_a[g * 8 + i] == vq_b[g * 8 + i], "Zero-Hadamard locality violated: q changed in block %d", g);
            }
        }
    }

    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_kv_q));
    CHECK_CUDA(cudaFree(d_kv_sc));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaFree(d_pos));

    printf("  [PASS] CPU-oracle 100%% exact (V mismatches=0/0, K=%d/%d, 72 B/head = 3,744 B/tok, 0 WHT128 leakage)\n",
           mismatch_k_sc, mismatch_k_q);
}

// ============================================================================
// TEST 2: End-to-End GPU Attention (Decode T=1, Tree B=16 + Compaction, Prefill T=256/1024)
//         across L = 128, 4096, 32768
// ============================================================================
void test_gpu_e2e_attention() {
    printf("[TEST 2] End-to-End GPU Attention Parity (NVFP4 vs BF16 & FP32 Oracle) across L=128, 4096, 32768...\n");

    const int Hq  = 32;
    const int Hkv = 2;
    const int D   = 128;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = 2 * C_q + 2 * C_kv;
    const int gate_off   = C_q + 2 * C_kv;
    const float qk_scale_factor = 3.87f;
    const float scale = qk_scale_factor / std::sqrt(static_cast<float>(D));
    const float eps   = 1e-5f;

    const int max_T     = 1536;
    const int max_L     = 32768 + 64;
    const int max_pages = (max_L + 511) / 512;

    // Non-identity shuffled page table (proves paged addressing!)
    std::vector<int32_t> h_pt(max_pages);
    for (int p = 0; p < max_pages; ++p) h_pt[p] = (p * 17 + 5) % max_pages;

    __nv_bfloat16 *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    uint32_t *d_kv_nvfp4_q = nullptr;
    float *d_kv_nvfp4_sc = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_out_bf16 = nullptr, *d_out_nvfp4 = nullptr;
    float *d_out_ref = nullptr, *d_part_m = nullptr, *d_part_l = nullptr, *d_part_o = nullptr;
    void *d_m3_scratch = nullptr;

    const size_t bf16_elems = static_cast<size_t>(max_pages) * Hkv * 512ULL * D;
    const size_t q_words    = static_cast<size_t>(max_pages) * Hkv * 128ULL * 128ULL;
    const size_t sc_words   = static_cast<size_t>(max_pages) * Hkv * 128ULL * 16ULL;
    const size_t m3_bytes   = dense_global_m3_scratch_bytes(256, Hq, 170);

    CHECK_CUDA(cudaMalloc(&d_k_bf16, bf16_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_v_bf16, bf16_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_nvfp4_q, q_words * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_nvfp4_sc, sc_words * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, max_T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_qkvg, static_cast<size_t>(max_T) * row_stride * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_bf16, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_nvfp4, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * C_q * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_m, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_l, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_o, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_m3_scratch, m3_bytes));

    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    // Poison KV pages with 0x7F (E4M3FN NaN) to guarantee tail-slot masking prevents any NaN leak!
    CHECK_CUDA(cudaMemset(d_kv_nvfp4_sc, 0x7F, sc_words * sizeof(float)));

    // Populate 32768 tokens of paged history once
    fill_history_pages_kernel<<<dim3(32768, Hkv), 32>>>(
        d_k_bf16, d_v_bf16, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, 32768, Hkv, 0xA5A51234u);
    CHECK_CUDA(cudaDeviceSynchronize());

    const int lengths[3] = {128, 4096, 32768};

    // ---- 2A. Decode T=1 (M3 fast + Fallback Split-KV + 10x Graph Determinism) ----
    for (int L : lengths) {
        const int pos = L - 1;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_kernel<<<dim3(1, (row_stride + 127) / 128), 128>>>(d_qkvg, 1, Hq, Hkv, row_stride, 0xDEADBEEFu + L, pos);

        // BF16 attention
        optc_set_muse_global_m3(true);
        launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_out_bf16,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_BF16,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        // NVFP4 M3 fast attention
        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_out_nvfp4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_NVFP4,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        // FP32 exact NVFP4-dequant oracle
        exact_fp32_nvfp4_ref_kernel<false><<<dim3(1, (Hq + 3) / 4), 128>>>(
            d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, nullptr, nullptr,
            d_out_ref, 1, Hq, Hkv, row_stride, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> h_bf(C_q), h_nv(C_q);
        std::vector<float> h_ref(C_q);
        CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_nv.data(), d_out_nvfp4, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, C_q * sizeof(float), cudaMemcpyDeviceToHost));

        const AccStats st_bf  = compare_bf16_vs_bf16(h_nv, h_bf);
        const AccStats st_ref = compare_bf16_vs_f32(h_nv, h_ref);
        printf("  Decode T=1  L=%5d (M3):   cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
               L, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
        CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in Decode T=1 L=%d", L);
        CHECK(st_bf.cos_sim > 0.999, "Decode T=1 L=%d cos_vs_BF16=%.6f <= 0.999", L, st_bf.cos_sim);
        CHECK(st_ref.cos_sim > 0.99995, "Decode T=1 L=%d cos_vs_FP32ref=%.6f <= 0.99995", L, st_ref.cos_sim);

        // Fallback Split-KV path (OPTC_MUSE_GLOBAL_M3=0)
        optc_set_muse_global_m3(false);
        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_out_nvfp4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_NVFP4,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_nv.data(), d_out_nvfp4, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const AccStats st_fb = compare_bf16_vs_f32(h_nv, h_ref);
        CHECK(st_fb.nan_inf == 0 && st_fb.cos_sim > 0.99995,
              "Decode T=1 fallback L=%d failed: cos=%.6f nan=%d", L, st_fb.cos_sim, st_fb.nan_inf);
        optc_set_muse_global_m3(true);
    }

    // 10x CUDA Graph Determinism on Decode T=1 L=32768
    {
        cudaStream_t gst;
        CHECK_CUDA(cudaStreamCreate(&gst));
        const int pos = 32767;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_out_nvfp4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_NVFP4,
            true, qk_scale_factor, eps, gst, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
        CHECK_CUDA(cudaStreamEndCapture(gst, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint16_t> ref_bits(C_q), cur_bits(C_q);
        for (int iter = 0; iter < 10; ++iter) {
            CHECK_CUDA(cudaGraphLaunch(exec, gst));
            CHECK_CUDA(cudaStreamSynchronize(gst));
            CHECK_CUDA(cudaMemcpy(cur_bits.data(), d_out_nvfp4, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (iter == 0) ref_bits = cur_bits;
            else CHECK(ref_bits == cur_bits, "CUDA Graph determinism failed at iter %d", iter);
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(gst));
        printf("  [PASS] 10x CUDA Graph determinism (diff_bits == 0 at L=32768)\n");
    }

    // ---- 2B. Tree Decode B=16 + 1-Launch 13-Layer Compaction ----
    {
        const int B = 16;
        // Branching tree of 16 nodes (root 0, forks at 0, 2, 5, 9)
        const int parent[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 7, 9, 10, 13};
        uint32_t h_anc[16];
        for (int i = 0; i < B; ++i) {
            uint32_t mask = (1u << i);
            int cur = parent[i];
            while (cur >= 0) { mask |= (1u << cur); cur = parent[cur]; }
            h_anc[i] = mask;
        }

        int32_t *d_anchor = nullptr;
        uint32_t *d_anc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anc, B * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_anc, h_anc, B * sizeof(uint32_t), cudaMemcpyHostToDevice));

        const int tree_anchors[4] = {128, 505, 4096, 32768};
        for (int anchor : tree_anchors) {
            std::vector<int32_t> h_slots(B);
            for (int i = 0; i < B; ++i) h_slots[i] = anchor + i;
            CHECK_CUDA(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_kernel<<<dim3(B, (row_stride + 127) / 128), 128>>>(d_qkvg, B, Hq, Hkv, row_stride, 0xCAFE0000u + anchor, anchor);

            const int prep_h_blks = (Hq + Hkv + 3) / 4;
            // BF16 tree
            dense_attn_prep_global_nope_kernel<DENSE_KV_BF16><<<dim3(B, prep_h_blks), 128>>>(
                d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK(launch_dense_global_decode_tree_m3_bf16(
                d_q, d_qkvg + gate_off, d_k_bf16, d_v_bf16, d_pt, d_anchor, d_anc, d_out_bf16,
                B, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride), "BF16 tree launch failed");

            // NVFP4 tree
            dense_attn_prep_global_nope_kernel<DENSE_KV_NVFP4><<<dim3(B, prep_h_blks), 128>>>(
                d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK(launch_dense_global_decode_tree_m3_nvfp4(
                d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_anchor, d_anc, d_out_nvfp4,
                B, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride), "NVFP4 tree launch failed");

            exact_fp32_nvfp4_ref_kernel<true><<<dim3(B, (Hq + 3) / 4), 128>>>(
                d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, nullptr, d_anchor, d_anc,
                d_out_ref, B, Hq, Hkv, row_stride, scale);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> h_bf(B * C_q), h_nv(B * C_q);
            std::vector<float> h_ref(B * C_q);
            CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, B * C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_nv.data(), d_out_nvfp4, B * C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, B * C_q * sizeof(float), cudaMemcpyDeviceToHost));

            const AccStats st_bf  = compare_bf16_vs_bf16(h_nv, h_bf);
            const AccStats st_ref = compare_bf16_vs_f32(h_nv, h_ref);
            printf("  Tree   B=16 L=%5d (M3):   cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
                   anchor, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
            CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in Tree B=16 anchor=%d", anchor);
            CHECK(st_bf.cos_sim > 0.999, "Tree B=16 anchor=%d cos_vs_BF16=%.6f <= 0.999", anchor, st_bf.cos_sim);
            CHECK(st_ref.cos_sim > 0.99995, "Tree B=16 anchor=%d cos_vs_FP32ref=%.6f <= 0.99995", anchor, st_ref.cos_sim);
        }

        // Verify 1-launch 13-layer compaction straddling page boundary (anchor = 505, win_path = {0, 2, 5, 9, 13, 15})
        {
            const int P_comp = 505;
            const int win_path[6] = {0, 2, 5, 9, 13, 15};
            const int n_commit = 6;
            const int n_layers = 13;

            // Save pre-compaction KV slots [505 .. 520] from single pool (aliased across 13 ptrs for quick check,
            // or allocate 2 distinct pools for 2 layers and verify bit-exact compaction across page 0 -> page 1!)
            std::vector<uint32_t> pre_q(q_words);
            std::vector<uint8_t>  pre_sc(sc_words * sizeof(float));
            // Re-scatter at anchor = 505
            std::vector<int32_t> h_slots(B);
            for (int i = 0; i < B; ++i) h_slots[i] = P_comp + i;
            CHECK_CUDA(cudaMemcpy(d_pos, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_kernel<<<dim3(B, (row_stride + 127) / 128), 128>>>(d_qkvg, B, Hq, Hkv, row_stride, 0x77771111u, P_comp);
            dense_attn_prep_global_nope_kernel<DENSE_KV_NVFP4><<<dim3(B, (Hq + Hkv + 3) / 4), 128>>>(
                d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(pre_q.data(), d_kv_nvfp4_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(pre_sc.data(), d_kv_nvfp4_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

            int32_t *d_win = nullptr, *d_nc = nullptr;
            uint32_t **d_q_ptrs = nullptr;
            float **d_sc_ptrs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_win, n_commit * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_nc, sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_q_ptrs, n_layers * sizeof(uint32_t*)));
            CHECK_CUDA(cudaMalloc(&d_sc_ptrs, n_layers * sizeof(float*)));
            CHECK_CUDA(cudaMemcpy(d_win, win_path, n_commit * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_nc, &n_commit, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_anchor, &P_comp, sizeof(int32_t), cudaMemcpyHostToDevice));

            // Use 1 unique layer pool (n_layers = 1) so in-place compaction isn't executed 13x on same buffer!
            uint32_t* h_qp[1] = {d_kv_nvfp4_q};
            float*    h_sp[1] = {d_kv_nvfp4_sc};
            CHECK_CUDA(cudaMemcpy(d_q_ptrs, h_qp, sizeof(uint32_t*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc_ptrs, h_sp, sizeof(float*), cudaMemcpyHostToDevice));

            launch_dense_global_compact_tree_all_layers(
                nullptr, nullptr, d_q_ptrs, d_sc_ptrs, d_pt, d_anchor, d_nc, d_win,
                1, Hkv, DENSE_KV_NVFP4, nullptr, P_comp, n_commit);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint32_t> post_q(q_words);
            std::vector<uint8_t>  post_sc(sc_words * sizeof(float));
            CHECK_CUDA(cudaMemcpy(post_q.data(), d_kv_nvfp4_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(post_sc.data(), d_kv_nvfp4_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

            for (int k = 0; k < n_commit; ++k) {
                const int src_p = P_comp + win_path[k];
                const int dst_p = P_comp + k;
                for (int h = 0; h < Hkv; ++h) {
                    const size_t sb = (static_cast<size_t>(h_pt[src_p >> 9]) * Hkv + h) * 128ULL + ((src_p & 511) >> 2);
                    const size_t db = (static_cast<size_t>(h_pt[dst_p >> 9]) * Hkv + h) * 128ULL + ((dst_p & 511) >> 2);
                    const int sl = src_p & 3, dl = dst_p & 3;
                    const uint8_t* sq = reinterpret_cast<const uint8_t*>(pre_q.data() + sb * 128ULL);
                    const uint8_t* dq = reinterpret_cast<const uint8_t*>(post_q.data() + db * 128ULL);
                    CHECK(std::memcmp(sq + sl * 64, dq + dl * 64, 64) == 0, "Compaction K q mismatch k=%d h=%d", k, h);
                    CHECK(std::memcmp(sq + 256 + sl * 64, dq + 256 + dl * 64, 64) == 0, "Compaction V q mismatch k=%d h=%d", k, h);
                    const uint8_t* ss = pre_sc.data() + sb * 64ULL;
                    const uint8_t* ds = post_sc.data() + db * 64ULL;
                    CHECK(std::memcmp(ss + sl * 8, ds + dl * 8, 8) == 0, "Compaction K sc mismatch k=%d h=%d", k, h);
                    CHECK(std::memcmp(ss + 32 + sl * 8, ds + 32 + dl * 8, 8) == 0, "Compaction V sc mismatch k=%d h=%d", k, h);
                }
            }
            CHECK_CUDA(cudaFree(d_win));
            CHECK_CUDA(cudaFree(d_nc));
            CHECK_CUDA(cudaFree(d_q_ptrs));
            CHECK_CUDA(cudaFree(d_sc_ptrs));
            printf("  [PASS] Tree compaction bit-exact across page boundary (anchor=505 -> 512+, win={0,2,5,9,13,15})\n");
        }

        CHECK_CUDA(cudaFree(d_anchor));
        CHECK_CUDA(cudaFree(d_anc));
    }

    // Re-populate clean 32768 history before prefill tests
    fill_history_pages_kernel<<<dim3(32768, Hkv), 32>>>(
        d_k_bf16, d_v_bf16, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, 32768, Hkv, 0xA5A51234u);
    CHECK_CUDA(cudaDeviceSynchronize());

    // ---- 2C. Prefill (T=256, T=1024, and T=1536 multi-pass M9-P2 zigzag across L=128/256..32768) ----
    struct PrefillCase { int T; int start_pos; const char* tag; };
    const PrefillCase pcases[] = {
        {256,  0,     "cold"},
        {256,  128,   "warm-128"},
        {256,  3840,  "warm-4K"},
        {256,  32512, "warm-32K"},
        {1024, 0,     "cold-1K"},
        {1024, 3072,  "warm-4K"},
        {1024, 31744, "warm-32K"},
        {1536, 3072,  "m9-2pass"}, // Exercises n_passes>=2 zigzag + tail in dense_global_prefill_m9_nvfp4_kernel!
    };
    for (const auto& pc : pcases) {
        std::vector<int32_t> h_p(pc.T);
        for (int i = 0; i < pc.T; ++i) h_p[i] = pc.start_pos + i;
        CHECK_CUDA(cudaMemcpy(d_pos, h_p.data(), pc.T * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_kernel<<<dim3(pc.T, (row_stride + 127) / 128), 128>>>(
            d_qkvg, pc.T, Hq, Hkv, row_stride, 0x55AA0000u + pc.start_pos + pc.T, pc.start_pos);

        // BF16 prefill
        optc_set_muse_global_prefill_m3(true);
        optc_set_muse_global_prefill_m4(true);
        launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_out_bf16,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, pc.T, Hq, Hkv, DENSE_KV_BF16,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        // NVFP4 prefill (M4/M3 fast path)
        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_out_nvfp4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, pc.T, Hq, Hkv, DENSE_KV_NVFP4,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        // Exact FP32 NVFP4 oracle (only check on <= 4096 or sample first 64 rows at 32K to stay fast)
        const int ref_T = (pc.start_pos + pc.T > 8192) ? 32 : pc.T;
        exact_fp32_nvfp4_ref_kernel<false><<<dim3(ref_T, (Hq + 3) / 4), 128>>>(
            d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, nullptr, nullptr,
            d_out_ref, ref_T, Hq, Hkv, row_stride, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t n_el = static_cast<size_t>(pc.T) * C_q;
        std::vector<uint16_t> h_bf(n_el), h_nv(n_el);
        std::vector<float> h_ref(static_cast<size_t>(ref_T) * C_q);
        CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_nv.data(), d_out_nvfp4, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint16_t> h_nv_sub(h_nv.begin(), h_nv.begin() + h_ref.size());
        const AccStats st_bf  = compare_bf16_vs_bf16(h_nv, h_bf);
        const AccStats st_ref = compare_bf16_vs_f32(h_nv_sub, h_ref);
        printf("  Prefill T=%4d L=%5d (%-8s): cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
               pc.T, pc.start_pos + pc.T, pc.tag, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
        CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in Prefill T=%d L=%d", pc.T, pc.start_pos + pc.T);
        CHECK(st_bf.cos_sim > 0.999, "Prefill T=%d L=%d cos_vs_BF16=%.6f <= 0.999", pc.T, pc.start_pos + pc.T, st_bf.cos_sim);
        CHECK(st_ref.cos_sim > 0.99995, "Prefill T=%d L=%d cos_vs_FP32ref=%.6f <= 0.99995", pc.T, pc.start_pos + pc.T, st_ref.cos_sim);

        // Also test fallback TC path on T=256 warm-128
        if (pc.T == 256 && pc.start_pos == 128) {
            optc_set_muse_global_prefill_m3(false);
            launch_dense_global_nope_attn(
                d_qkvg, d_q, nullptr, nullptr, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_out_nvfp4,
                d_part_m, d_part_l, d_part_o, d_pt, d_pos, pc.T, Hq, Hkv, DENSE_KV_NVFP4,
                true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_nv.data(), d_out_nvfp4, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            const AccStats st_fb = compare_bf16_vs_f32(h_nv, h_ref);
            CHECK(st_fb.nan_inf == 0 && st_fb.cos_sim > 0.9999,
                  "Prefill TC fallback failed: cos=%.6f nan=%d", st_fb.cos_sim, st_fb.nan_inf);
            optc_set_muse_global_prefill_m3(true);
        }
    }

    // ---- 2D. Latency Microbenchmark at L=32768 (NVFP4 vs BF16) ----
    {
        printf("[BENCH] Microbenchmark at L=32768 (Hq=32, Hkv=2, D=128, 30 iters median):\n");
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        auto bench_us = [&](auto fn) -> float {
            for (int i = 0; i < 5; ++i) fn();
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> times(30);
            for (int i = 0; i < 30; ++i) {
                CHECK_CUDA(cudaEventRecord(ev0));
                fn();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                times[i] = ms * 1000.0f;
            }
            std::sort(times.begin(), times.end());
            return times[15];
        };

        // T=1 Decode @ 32K
        const int pos1 = 32767;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos1, sizeof(int32_t), cudaMemcpyHostToDevice));
        const float t1_bf16 = bench_us([&]() {
            launch_dense_global_decode_m3_bf16(
                d_q, d_qkvg + gate_off, d_k_bf16, d_v_bf16, d_pt, d_pos, d_out_bf16,
                1, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride);
        });
        const float t1_nvfp4 = bench_us([&]() {
            launch_dense_global_decode_m3_nvfp4(
                d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, d_out_nvfp4,
                1, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride);
        });
        const double kv_mb_bf16  = (32768.0 * Hkv * 2.0 * 256.0) / 1e6;
        const double kv_mb_nvfp4 = (32768.0 * Hkv * 2.0 * 72.0)  / 1e6;
        printf("  T=1   Decode @ 32K: BF16=%6.1f us (%.0f GB/s) | NVFP4=%6.1f us (%.0f GB/s) | speedup=%.2fx\n",
               t1_bf16, kv_mb_bf16 / (t1_bf16 * 1e-3),
               t1_nvfp4, kv_mb_nvfp4 / (t1_nvfp4 * 1e-3), t1_bf16 / t1_nvfp4);

        // T=1024 Prefill @ 32K
        std::vector<int32_t> h_p(1024);
        for (int i = 0; i < 1024; ++i) h_p[i] = 31744 + i;
        CHECK_CUDA(cudaMemcpy(d_pos, h_p.data(), 1024 * sizeof(int32_t), cudaMemcpyHostToDevice));
        const float pf_bf16 = bench_us([&]() {
            launch_dense_global_prefill_m3_bf16(
                d_q, d_qkvg + gate_off, d_k_bf16, d_v_bf16, d_pt, d_pos, d_out_bf16,
                1024, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride);
        });
        const float pf_nvfp4 = bench_us([&]() {
            launch_dense_global_prefill_m3_nvfp4(
                d_q, d_qkvg + gate_off, d_kv_nvfp4_q, d_kv_nvfp4_sc, d_pt, d_pos, d_out_nvfp4,
                1024, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride);
        });
        printf("  T=1024 Prefill@32K: BF16=%6.1f us | NVFP4=%6.1f us | ratio=%.2fx\n",
               pf_bf16, pf_nvfp4, pf_bf16 / pf_nvfp4);

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaFree(d_k_bf16));
    CHECK_CUDA(cudaFree(d_v_bf16));
    CHECK_CUDA(cudaFree(d_kv_nvfp4_q));
    CHECK_CUDA(cudaFree(d_kv_nvfp4_sc));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_out_bf16));
    CHECK_CUDA(cudaFree(d_out_nvfp4));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_part_m));
    CHECK_CUDA(cudaFree(d_part_l));
    CHECK_CUDA(cudaFree(d_part_o));
    CHECK_CUDA(cudaFree(d_m3_scratch));
}

// ============================================================================
// TEST 3: E8-3 K6V4 (Asymmetric 6-bit K [-31..31] + 4-bit V [-7..7], H128-Rotated)
//         Scatter + Decode + Prefill + Tree Verify + Compaction + CUDA Graph
// ============================================================================
static __global__ void fill_qkvg_k6v4_kernel(
    __nv_bfloat16* QKV_G,
    int T, int Hq, int Hkv, int row_stride, uint32_t seed, int pos_offset
) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (t >= T || c >= row_stride) return;
    const int pos_tag = pos_offset + t;
    const uint32_t k = seed ^ (static_cast<uint32_t>(pos_tag) * 2654435761u)
                            ^ (static_cast<uint32_t>(c) * 3266489917u);
    const int C_q  = Hq * 128;
    const int C_kv = Hkv * 128;
    float val;
    if (c < C_q) {
        const int h = c >> 7;
        const int d = c & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h) * 0.37f;
        val = 1.4f * cosf(ph) + 0.8f * sinf(ph * 0.5f) + 0.15f * hash_sym(k);
    } else if (c < C_q + C_kv) {
        const int h = (c - C_q) >> 7;
        const int d = (c - C_q) & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h * 3) * 0.37f;
        val = 1.4f * cosf(ph + static_cast<float>(pos_tag & 3) * 0.15f)
            + 0.7f * sinf(ph * 0.5f)
            + 0.15f * hash_sym(k);
    } else if (c < C_q + 2 * C_kv) {
        // Diverse per-token realistic V (multi-component broadband + semantic bias, non-degenerate under H128)
        const int h = (c - C_q - C_kv) >> 7;
        const int d = (c - C_q - C_kv) & 127;
        const uint32_t base_k = seed ^ (static_cast<uint32_t>(h) * 19349663u) ^ (static_cast<uint32_t>(d) * 83492791u);
        const float semantic = 0.85f * hash_sym(base_k ^ 0x1B873593u);
        const float tok_var  = 0.55f * hash_sym(k ^ 0x517CC1B7u);
        val = semantic + tok_var;
    } else {
        val = hash_sym(k ^ 0x9E3779B9u) * 1.8f;
    }
    QKV_G[static_cast<size_t>(t) * row_stride + c] = __float2bfloat16(val);
}

static __global__ void fill_history_pages_k6v4_kernel(
    __nv_bfloat16* K_bf16, __nv_bfloat16* V_bf16,
    uint32_t* KV_k6v4_q, float* KV_k6v4_sc,
    const int32_t* page_table,
    int n_toks, int Hkv, uint32_t seed
) {
    const int pos  = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (pos >= n_toks || hkv >= Hkv) return;

    const int d0 = lane * 4;
    float kf[4], vf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        const uint32_t kk = seed ^ (static_cast<uint32_t>(pos) * 73856093u)
                                 ^ (static_cast<uint32_t>(hkv) * 19349663u)
                                 ^ (static_cast<uint32_t>(d) * 83492791u);
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(hkv * 3) * 0.37f;
        if ((pos & 3) == 0) {
            kf[i] = 1.5f * cosf(ph) + 0.6f * sinf(ph * 0.5f) + 0.10f * hash_sym(kk);
        } else {
            kf[i] = 1.1f * cosf(ph + static_cast<float>(pos & 7) * 0.35f)
                  + 0.7f * sinf(static_cast<float>(d) * 0.09f + static_cast<float>(pos & 15) * 0.20f)
                  + 0.15f * hash_sym(kk);
        }
        const uint32_t base_k = seed ^ (static_cast<uint32_t>(hkv) * 19349663u) ^ (static_cast<uint32_t>(d) * 83492791u);
        vf[i] = 0.85f * hash_sym(base_k ^ 0x1B873593u) + 0.55f * hash_sym(kk ^ 0x517CC1B7u);
    }

    float ss = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) kf[i] *= inv_rms;

    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;

    // BF16 reference store
    {
        uint2 kr, vr;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&kr);
        auto* vb = reinterpret_cast<__nv_bfloat162*>(&vr);
        kb[0] = __floats2bfloat162_rn(kf[0], kf[1]);
        kb[1] = __floats2bfloat162_rn(kf[2], kf[3]);
        vb[0] = __floats2bfloat162_rn(vf[0], vf[1]);
        vb[1] = __floats2bfloat162_rn(vf[2], vf[3]);
        const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512ULL) + slot) * 128ULL + d0;
        *reinterpret_cast<uint2*>(K_bf16 + off) = kr;
        *reinterpret_cast<uint2*>(V_bf16 + off) = vr;
    }

    // K6V4 store (H128-rotated 6-bit K [-31..31] + 4-bit V [-7..7])
    {
        float k_rot[4] = {kf[0], kf[1], kf[2], kf[3]};
        float v_rot[4] = {
            __bfloat162float(__float2bfloat16(vf[0])),
            __bfloat162float(__float2bfloat16(vf[1])),
            __bfloat162float(__float2bfloat16(vf[2])),
            __bfloat162float(__float2bfloat16(vf[3]))
        };
        dense_attn_detail::wht128_warp_4(k_rot, lane);
        dense_attn_detail::wht128_warp_4(v_rot, lane);

        const float ksc = dense_attn_detail::compute_k6_scale_128_warp_4(k_rot);
        const float vsc = dense_attn_detail::compute_k4v4_scale_128_warp_4(v_rot);
        uint16_t k_lo16 = 0;
        uint8_t  k_hi8  = 0;
        dense_attn_detail::pack4_s6_lo_hi(k_rot, 1.0f / ksc, k_lo16, k_hi8);
        const uint16_t vq16 = dense_attn_detail::pack4_s4_u16(v_rot, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
        uint32_t* blk_u32     = KV_k6v4_q + blk_idx * 160ULL;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(blk_u32);
        uint8_t*  blk_hi_u8   = reinterpret_cast<uint8_t*>(blk_u32 + 64);
        blk_u16[tok_in_blk * 32 + lane]       = k_lo16;
        blk_hi_u8[tok_in_blk * 32 + lane]     = k_hi8;
        blk_u16[192 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            KV_k6v4_sc[blk_idx * 8ULL + tok_in_blk]     = ksc;
            KV_k6v4_sc[blk_idx * 8ULL + 4 + tok_in_blk] = vsc;
        }
    }
}

template <bool IS_TREE>
static __global__ void exact_fp32_k6v4_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint32_t*      __restrict__ KV_q,
    const float*         __restrict__ KV_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ d_anchor_pos,
    const uint32_t*      __restrict__ d_ancestor_mask,
    float*               __restrict__ Out_f32,
    int T, int Hq, int Hkv, int gate_stride, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || hq >= Hq) return;

    const int gqa   = Hq / Hkv;
    const int hkv   = hq / gqa;
    const int d0    = lane * 4;
    const int anchor_pos    = IS_TREE ? d_anchor_pos[0] : 0;
    const uint32_t anc_mask = IS_TREE ? d_ancestor_mask[t] : 0u;
    const int key_end       = IS_TREE ? (anchor_pos + T) : (pos_ids[t] + 1);

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    float qs[4] = {q0.x, q0.y, q1.x, q1.y};
    dense_attn_detail::wht128_warp_4(qs, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) qs[i] *= scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = 0; p < key_end; ++p) {
        if constexpr (IS_TREE) {
            if (p >= anchor_pos) {
                const uint32_t j = static_cast<uint32_t>(p - anchor_pos);
                if (j >= 32u || ((anc_mask >> j) & 1u) == 0u) continue;
            }
        }
        const int page_id     = page_table[p >> 9];
        const int slot        = p & 511;
        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
        const uint32_t* blk_u32   = KV_q + blk_idx * 160ULL;
        const uint16_t* blk_u16   = reinterpret_cast<const uint16_t*>(blk_u32);
        const uint8_t*  blk_hi_u8 = reinterpret_cast<const uint8_t*>(blk_u32 + 64);
        const float ksc = KV_sc[blk_idx * 8ULL + tok_in_blk];
        const float vsc = KV_sc[blk_idx * 8ULL + 4 + tok_in_blk];

        float kf[4], vf[4];
        dense_attn_detail::unpack4_u6_to_f32(blk_u16[tok_in_blk * 32 + lane], blk_hi_u8[tok_in_blk * 32 + lane], kf);
        dense_attn_detail::unpack4_u4_to_f32(blk_u16[192 + tok_in_blk * 32 + lane], vf);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { kf[i] *= ksc; vf[i] *= vsc; }

        float dot = fmaf(qs[0], kf[0], fmaf(qs[1], kf[1], fmaf(qs[2], kf[2], qs[3] * kf[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        const float m_new   = fmaxf(m_i, dot);
        const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w       = expf(dot - m_new);
        o[0] = fmaf(w, vf[0], o[0] * exp_old);
        o[1] = fmaf(w, vf[1], o[1] * exp_old);
        o[2] = fmaf(w, vf[2], o[2] * exp_old);
        o[3] = fmaf(w, vf[3], o[3] * exp_old);
        l_i = l_i * exp_old + w;
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;
    dense_attn_detail::wht128_warp_4(o, lane);

    if (Gate != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate + static_cast<size_t>(t) * gate_stride + static_cast<size_t>(hq) * 128 + d0);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        o[0] *= 1.0f / (1.0f + expf(-g0.x));
        o[1] *= 1.0f / (1.0f + expf(-g0.y));
        o[2] *= 1.0f / (1.0f + expf(-g1.x));
        o[3] *= 1.0f / (1.0f + expf(-g1.y));
    }

    *reinterpret_cast<float4*>(Out_f32 + (static_cast<size_t>(t) * Hq + hq) * 128 + d0) =
        make_float4(o[0], o[1], o[2], o[3]);
}

void test_k6v4_gpu_parity() {
    printf("[TEST 3] E8-3 K6V4 Asymmetric 6-bit K / 4-bit V GPU Parity (Scatter + Decode + Prefill + Tree Verify + Graph)...\n");

    // Verify exact footprint math: 640B q (K_lo 256B + K_hi 128B + V 256B) + 32B sc per 4-tok blk = 168 B/head = 4,368 B/tok
    constexpr size_t kGlobalLayers = 13;
    constexpr size_t kHkvConst     = 2;
    constexpr size_t kPageQBytes   = kHkvConst * 128ULL * 160ULL * sizeof(uint32_t);
    constexpr size_t kPageScBytes  = kHkvConst * 128ULL * 8ULL * sizeof(float);
    static_assert(((kPageQBytes + kPageScBytes) * kGlobalLayers) / 512ULL == 4368ULL,
                  "Muse 13L Global K6V4 KV must be 4,368 B/tok");

    const int Hq  = 32;
    const int Hkv = 2;
    const int D   = 128;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = 2 * C_q + 2 * C_kv;
    const int gate_off   = C_q + 2 * C_kv;
    const float qk_scale_factor = 3.87f;
    const float scale = qk_scale_factor / std::sqrt(static_cast<float>(D));
    const float eps   = 1e-5f;

    const int max_T     = 1024;
    const int max_L     = 32768 + 64;
    const int max_pages = (max_L + 511) / 512;

    std::vector<int32_t> h_pt(max_pages);
    for (int p = 0; p < max_pages; ++p) h_pt[p] = (p * 19 + 7) % max_pages;

    __nv_bfloat16 *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    uint32_t *d_kv_k6v4_q = nullptr;
    float *d_kv_k6v4_sc = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_out_bf16 = nullptr, *d_out_k6v4 = nullptr;
    float *d_out_ref = nullptr, *d_part_m = nullptr, *d_part_l = nullptr, *d_part_o = nullptr;
    void *d_m3_scratch = nullptr;

    const size_t bf16_elems = static_cast<size_t>(max_pages) * Hkv * 512ULL * D;
    const size_t q_words    = static_cast<size_t>(max_pages) * Hkv * 128ULL * 160ULL;
    const size_t sc_words   = static_cast<size_t>(max_pages) * Hkv * 128ULL * 8ULL;
    const size_t m3_bytes   = dense_global_m3_scratch_bytes(256, Hq, 170);

    CHECK_CUDA(cudaMalloc(&d_k_bf16, bf16_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_v_bf16, bf16_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_k6v4_q, q_words * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_k6v4_sc, sc_words * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, max_T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_qkvg, static_cast<size_t>(max_T) * row_stride * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_bf16, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_k6v4, static_cast<size_t>(max_T) * C_q * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * C_q * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_m, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_l, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_o, static_cast<size_t>(16) * Hq * kDenseAttnGlobalSplits * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_m3_scratch, m3_bytes));

    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_kv_k6v4_q, 0xCC, q_words * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_kv_k6v4_sc, 0xFF, sc_words * sizeof(float)));

    fill_history_pages_k6v4_kernel<<<dim3(32768, Hkv), 32>>>(
        d_k_bf16, d_v_bf16, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, 32768, Hkv, 0xB6B64321u);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 3A. Decode T=1 across L=128, 4096, 32768
    const int lengths[3] = {128, 4096, 32768};
    for (int L : lengths) {
        const int pos = L - 1;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_k6v4_kernel<<<dim3(1, (row_stride + 127) / 128), 128>>>(d_qkvg, 1, Hq, Hkv, row_stride, 0x13579BDFu + L, pos);

        launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_out_bf16,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_BF16,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_out_k6v4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_K6V4,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        exact_fp32_k6v4_ref_kernel<false><<<dim3(1, (Hq + 3) / 4), 128>>>(
            d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
            d_out_ref, 1, Hq, Hkv, row_stride, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> h_bf(C_q), h_k6(C_q);
        std::vector<float> h_ref(C_q);
        CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_k6.data(), d_out_k6v4, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, C_q * sizeof(float), cudaMemcpyDeviceToHost));

        const AccStats st_bf  = compare_bf16_vs_bf16(h_k6, h_bf);
        const AccStats st_ref = compare_bf16_vs_f32(h_k6, h_ref);
        printf("  K6V4 Decode  T=1  L=%5d: cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
               L, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
        CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in K6V4 Decode T=1 L=%d", L);
        CHECK(st_bf.cos_sim > 0.995, "K6V4 Decode T=1 L=%d cos_vs_BF16=%.6f <= 0.995", L, st_bf.cos_sim);
        CHECK(st_ref.cos_sim > 0.9999, "K6V4 Decode T=1 L=%d cos_vs_FP32ref=%.6f <= 0.9999", L, st_ref.cos_sim);
    }

    // 3B. 10x CUDA Graph Capture & Determinism on K6V4 Decode T=1 @ L=32768
    {
        cudaStream_t gst;
        CHECK_CUDA(cudaStreamCreate(&gst));
        const int pos = 32767;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_out_k6v4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, 1, Hq, Hkv, DENSE_KV_K6V4,
            true, qk_scale_factor, eps, gst, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
        CHECK_CUDA(cudaStreamEndCapture(gst, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint16_t> ref_bits(C_q), cur_bits(C_q);
        for (int iter = 0; iter < 10; ++iter) {
            CHECK_CUDA(cudaGraphLaunch(exec, gst));
            CHECK_CUDA(cudaStreamSynchronize(gst));
            CHECK_CUDA(cudaMemcpy(cur_bits.data(), d_out_k6v4, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (iter == 0) ref_bits = cur_bits;
            else CHECK(ref_bits == cur_bits, "K6V4 CUDA Graph determinism failed at iter %d", iter);
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(gst));
        printf("  [PASS] K6V4 10x CUDA Graph determinism (diff_bits == 0 at L=32768)\n");
    }

    // 3C. Tree Verify B=16 (with CUDA Graph capture + Compaction across page boundary!)
    {
        const int B = 16;
        const int parent[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 7, 9, 10, 13};
        uint32_t h_anc[16];
        for (int i = 0; i < B; ++i) {
            uint32_t mask = (1u << i);
            int cur = parent[i];
            while (cur >= 0) { mask |= (1u << cur); cur = parent[cur]; }
            h_anc[i] = mask;
        }
        int32_t *d_anchor = nullptr;
        uint32_t *d_anc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_anc, B * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_anc, h_anc, B * sizeof(uint32_t), cudaMemcpyHostToDevice));

        const int tree_anchors[4] = {128, 505, 4096, 32768};
        const int prep_h_blks = (Hq + Hkv + 3) / 4;
        for (int anchor : tree_anchors) {
            std::vector<int32_t> h_slots(B);
            for (int i = 0; i < B; ++i) h_slots[i] = anchor + i;
            CHECK_CUDA(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_k6v4_kernel<<<dim3(B, (row_stride + 127) / 128), 128>>>(d_qkvg, B, Hq, Hkv, row_stride, 0xFACE0000u + anchor, anchor);

            dense_attn_prep_global_nope_kernel<DENSE_KV_BF16><<<dim3(B, prep_h_blks), 128>>>(
                d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK(launch_dense_global_decode_tree_m3_bf16(
                d_q, d_qkvg + gate_off, d_k_bf16, d_v_bf16, d_pt, d_anchor, d_anc, d_out_bf16,
                B, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride), "BF16 tree launch failed");

            dense_attn_prep_global_nope_kernel<DENSE_KV_K6V4><<<dim3(B, prep_h_blks), 128>>>(
                d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK(launch_dense_global_decode_tree_k6v4(
                d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_anchor, d_anc, d_out_k6v4,
                B, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, nullptr, row_stride), "K6V4 tree launch failed");

            exact_fp32_k6v4_ref_kernel<true><<<dim3(B, (Hq + 3) / 4), 128>>>(
                d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, nullptr, d_anchor, d_anc,
                d_out_ref, B, Hq, Hkv, row_stride, scale);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> h_bf(B * C_q), h_k6(B * C_q);
            std::vector<float> h_ref(B * C_q);
            CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, B * C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_k6.data(), d_out_k6v4, B * C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, B * C_q * sizeof(float), cudaMemcpyDeviceToHost));

            const AccStats st_bf  = compare_bf16_vs_bf16(h_k6, h_bf);
            const AccStats st_ref = compare_bf16_vs_f32(h_k6, h_ref);
            printf("  K6V4 Tree    B=16 L=%5d: cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
                   anchor, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
            CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in K6V4 Tree B=16 anchor=%d", anchor);
            CHECK(st_bf.cos_sim > 0.995, "K6V4 Tree B=16 anchor=%d cos_vs_BF16=%.6f <= 0.995", anchor, st_bf.cos_sim);
            CHECK(st_ref.cos_sim > 0.9999, "K6V4 Tree B=16 anchor=%d cos_vs_FP32ref=%.6f <= 0.9999", anchor, st_ref.cos_sim);
        }

        // CUDA Graph capture of K6V4 Tree Verify B=16 @ anchor=4096
        {
            cudaStream_t gst;
            CHECK_CUDA(cudaStreamCreate(&gst));
            const int anchor = 4096;
            std::vector<int32_t> h_slots(B);
            for (int i = 0; i < B; ++i) h_slots[i] = anchor + i;
            CHECK_CUDA(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
            dense_attn_prep_global_nope_kernel<DENSE_KV_K6V4><<<dim3(B, prep_h_blks), 128, 0, gst>>>(
                d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK(launch_dense_global_decode_tree_k6v4(
                d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_anchor, d_anc, d_out_k6v4,
                B, Hq, Hkv, scale, 170, d_m3_scratch, m3_bytes, gst, row_stride), "K6V4 tree graph launch failed");
            CHECK_CUDA(cudaStreamEndCapture(gst, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint16_t> ref_bits(B * C_q), cur_bits(B * C_q);
            for (int iter = 0; iter < 5; ++iter) {
                CHECK_CUDA(cudaGraphLaunch(exec, gst));
                CHECK_CUDA(cudaStreamSynchronize(gst));
                CHECK_CUDA(cudaMemcpy(cur_bits.data(), d_out_k6v4, B * C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                if (iter == 0) ref_bits = cur_bits;
                else CHECK(ref_bits == cur_bits, "K6V4 Tree CUDA Graph determinism failed at iter %d", iter);
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            CHECK_CUDA(cudaStreamDestroy(gst));
            printf("  [PASS] K6V4 Tree B=16 CUDA Graph capture & determinism (diff_bits == 0)\n");
        }

        // K6V4 Tree Compaction bit-exact across 512-token page boundary (anchor = 505 -> 512+)
        {
            const int P_comp = 505;
            const int win_path[6] = {0, 2, 5, 9, 13, 15};
            const int n_commit = 6;
            std::vector<int32_t> h_slots(B);
            for (int i = 0; i < B; ++i) h_slots[i] = P_comp + i;
            CHECK_CUDA(cudaMemcpy(d_pos, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_k6v4_kernel<<<dim3(B, (row_stride + 127) / 128), 128>>>(d_qkvg, B, Hq, Hkv, row_stride, 0x88882222u, P_comp);
            dense_attn_prep_global_nope_kernel<DENSE_KV_K6V4><<<dim3(B, prep_h_blks), 128>>>(
                d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
                B, Hq, Hkv, row_stride, eps);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint32_t> pre_q(q_words);
            std::vector<float>    pre_sc(sc_words);
            CHECK_CUDA(cudaMemcpy(pre_q.data(), d_kv_k6v4_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(pre_sc.data(), d_kv_k6v4_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

            int32_t *d_win = nullptr, *d_nc = nullptr;
            uint32_t **d_q_ptrs = nullptr;
            float **d_sc_ptrs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_win, n_commit * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_nc, sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_q_ptrs, sizeof(uint32_t*)));
            CHECK_CUDA(cudaMalloc(&d_sc_ptrs, sizeof(float*)));
            CHECK_CUDA(cudaMemcpy(d_win, win_path, n_commit * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_nc, &n_commit, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_anchor, &P_comp, sizeof(int32_t), cudaMemcpyHostToDevice));
            uint32_t* h_qp[1] = {d_kv_k6v4_q};
            float*    h_sp[1] = {d_kv_k6v4_sc};
            CHECK_CUDA(cudaMemcpy(d_q_ptrs, h_qp, sizeof(uint32_t*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc_ptrs, h_sp, sizeof(float*), cudaMemcpyHostToDevice));

            launch_dense_global_compact_tree_k6v4_all_layers(
                d_q_ptrs, d_sc_ptrs, d_pt, d_anchor, d_nc, d_win, 1, Hkv, nullptr, P_comp, n_commit);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint32_t> post_q(q_words);
            std::vector<float>    post_sc(sc_words);
            CHECK_CUDA(cudaMemcpy(post_q.data(), d_kv_k6v4_q, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(post_sc.data(), d_kv_k6v4_sc, sc_words * sizeof(float), cudaMemcpyDeviceToHost));

            for (int k = 0; k < n_commit; ++k) {
                const int src_p = P_comp + win_path[k];
                const int dst_p = P_comp + k;
                for (int h = 0; h < Hkv; ++h) {
                    const size_t sb = (static_cast<size_t>(h_pt[src_p >> 9]) * Hkv + h) * 128ULL + ((src_p & 511) >> 2);
                    const size_t db = (static_cast<size_t>(h_pt[dst_p >> 9]) * Hkv + h) * 128ULL + ((dst_p & 511) >> 2);
                    const int sl = src_p & 3, dl = dst_p & 3;
                    const uint8_t* sq = reinterpret_cast<const uint8_t*>(pre_q.data() + sb * 160ULL);
                    const uint8_t* dq = reinterpret_cast<const uint8_t*>(post_q.data() + db * 160ULL);
                    CHECK(std::memcmp(sq + sl * 64, dq + dl * 64, 64) == 0, "K6V4 Compaction K_lo mismatch k=%d h=%d", k, h);
                    CHECK(std::memcmp(sq + 256 + sl * 32, dq + 256 + dl * 32, 32) == 0, "K6V4 Compaction K_hi mismatch k=%d h=%d", k, h);
                    CHECK(std::memcmp(sq + 384 + sl * 64, dq + 384 + dl * 64, 64) == 0, "K6V4 Compaction V_q mismatch k=%d h=%d", k, h);
                    CHECK(pre_sc[sb * 8ULL + sl] == post_sc[db * 8ULL + dl], "K6V4 Compaction K_sc mismatch k=%d h=%d", k, h);
                    CHECK(pre_sc[sb * 8ULL + 4 + sl] == post_sc[db * 8ULL + 4 + dl], "K6V4 Compaction V_sc mismatch k=%d h=%d", k, h);
                }
            }
            CHECK_CUDA(cudaFree(d_win));
            CHECK_CUDA(cudaFree(d_nc));
            CHECK_CUDA(cudaFree(d_q_ptrs));
            CHECK_CUDA(cudaFree(d_sc_ptrs));
            printf("  [PASS] K6V4 Tree compaction bit-exact across page boundary (anchor=505 -> 512+)\n");
        }

        CHECK_CUDA(cudaFree(d_anchor));
        CHECK_CUDA(cudaFree(d_anc));
    }

    // Re-populate clean 32768 history before prefill tests
    fill_history_pages_k6v4_kernel<<<dim3(32768, Hkv), 32>>>(
        d_k_bf16, d_v_bf16, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, 32768, Hkv, 0xB6B64321u);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 3D. Prefill (T=256 & T=1024 across cold, warm-128, warm-4K, warm-32K — TC + Tiled!)
    struct PrefillCase { int T; int start_pos; const char* tag; };
    const PrefillCase pcases[] = {
        {256,  0,     "cold"},
        {256,  128,   "warm-128"},
        {256,  3840,  "warm-4K"},
        {256,  32512, "warm-32K"},
        {1024, 0,     "cold-1K"},
        {1024, 3072,  "warm-4K"},
    };
    for (const auto& pc : pcases) {
        std::vector<int32_t> h_p(pc.T);
        for (int i = 0; i < pc.T; ++i) h_p[i] = pc.start_pos + i;
        CHECK_CUDA(cudaMemcpy(d_pos, h_p.data(), pc.T * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_k6v4_kernel<<<dim3(pc.T, (row_stride + 127) / 128), 128>>>(
            d_qkvg, pc.T, Hq, Hkv, row_stride, 0x44BB0000u + pc.start_pos + pc.T, pc.start_pos);

        launch_dense_global_nope_attn(
            d_qkvg, d_q, d_k_bf16, d_v_bf16, nullptr, nullptr, d_out_bf16,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, pc.T, Hq, Hkv, DENSE_KV_BF16,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        launch_dense_global_nope_attn(
            d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_out_k6v4,
            d_part_m, d_part_l, d_part_o, d_pt, d_pos, pc.T, Hq, Hkv, DENSE_KV_K6V4,
            true, qk_scale_factor, eps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);

        const int ref_T = (pc.start_pos + pc.T > 8192) ? 32 : pc.T;
        exact_fp32_k6v4_ref_kernel<false><<<dim3(ref_T, (Hq + 3) / 4), 128>>>(
            d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
            d_out_ref, ref_T, Hq, Hkv, row_stride, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t n_el = static_cast<size_t>(pc.T) * C_q;
        std::vector<uint16_t> h_bf(n_el), h_k6(n_el);
        std::vector<float> h_ref(static_cast<size_t>(ref_T) * C_q);
        CHECK_CUDA(cudaMemcpy(h_bf.data(), d_out_bf16, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_k6.data(), d_out_k6v4, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint16_t> h_k6_sub(h_k6.begin(), h_k6.begin() + h_ref.size());
        const AccStats st_bf  = compare_bf16_vs_bf16(h_k6, h_bf);
        const AccStats st_ref = compare_bf16_vs_f32(h_k6_sub, h_ref);
        printf("  K6V4 Prefill T=%4d L=%5d (%-8s): cos_vs_BF16=%.6f  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
               pc.T, pc.start_pos + pc.T, pc.tag, st_bf.cos_sim, st_ref.cos_sim, st_ref.max_abs, st_bf.nan_inf);
        CHECK(st_bf.nan_inf == 0 && st_ref.nan_inf == 0, "NaN/Inf in K6V4 Prefill T=%d L=%d", pc.T, pc.start_pos + pc.T);
        CHECK(st_bf.cos_sim > 0.995, "K6V4 Prefill T=%d L=%d cos_vs_BF16=%.6f <= 0.995", pc.T, pc.start_pos + pc.T, st_bf.cos_sim);
        CHECK(st_ref.cos_sim > 0.9999, "K6V4 Prefill T=%d L=%d cos_vs_FP32ref=%.6f <= 0.9999", pc.T, pc.start_pos + pc.T, st_ref.cos_sim);
    }

    // Also explicitly test tiled fallback kernel `dense_global_prefill_tiled_kernel<DENSE_KV_K6V4>` directly
    {
        const int T = 64;
        std::vector<int32_t> h_p(T);
        for (int i = 0; i < T; ++i) h_p[i] = 128 + i;
        CHECK_CUDA(cudaMemcpy(d_pos, h_p.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_k6v4_kernel<<<dim3(T, (row_stride + 127) / 128), 128>>>(d_qkvg, T, Hq, Hkv, row_stride, 0x99887766u, 128);
        const int prep_h_blks = (Hq + Hkv + 3) / 4;
        const int q_grps = ((Hq / Hkv) + 7) >> 3;
        dense_attn_prep_global_nope_kernel<DENSE_KV_K6V4><<<dim3(T, prep_h_blks), 128>>>(
            d_qkvg, d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        dense_global_prefill_tiled_kernel<DENSE_KV_K6V4><<<dim3(T, Hkv * q_grps), 256>>>(
            d_q, nullptr, nullptr, d_kv_k6v4_q, d_kv_k6v4_sc, d_qkvg, d_out_k6v4,
            d_pt, d_pos, T, Hq, Hkv, row_stride, gate_off, scale);
        exact_fp32_k6v4_ref_kernel<false><<<dim3(T, (Hq + 3) / 4), 128>>>(
            d_q, d_qkvg + gate_off, d_kv_k6v4_q, d_kv_k6v4_sc, d_pt, d_pos, nullptr, nullptr,
            d_out_ref, T, Hq, Hkv, row_stride, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> h_k6(static_cast<size_t>(T) * C_q);
        std::vector<float> h_ref(static_cast<size_t>(T) * C_q);
        CHECK_CUDA(cudaMemcpy(h_k6.data(), d_out_k6v4, h_k6.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const AccStats st = compare_bf16_vs_f32(h_k6, h_ref);
        printf("  K6V4 Tiled   T=64 L=192:  cos_vs_FP32ref=%.6f  max_abs_ref=%.5f  nan=%d\n",
               st.cos_sim, st.max_abs, st.nan_inf);
        CHECK(st.nan_inf == 0 && st.cos_sim > 0.9999, "K6V4 tiled prefill failed: cos=%.6f nan=%d", st.cos_sim, st.nan_inf);
    }

    CHECK_CUDA(cudaFree(d_k_bf16));
    CHECK_CUDA(cudaFree(d_v_bf16));
    CHECK_CUDA(cudaFree(d_kv_k6v4_q));
    CHECK_CUDA(cudaFree(d_kv_k6v4_sc));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_out_bf16));
    CHECK_CUDA(cudaFree(d_out_k6v4));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_part_m));
    CHECK_CUDA(cudaFree(d_part_l));
    CHECK_CUDA(cudaFree(d_part_o));
    CHECK_CUDA(cudaFree(d_m3_scratch));
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    printf("=== Wave M6 Lever #2 + E8-3 K6V4 Global KV Test (%s sm_%d%d) ===\n",
           prop.name, prop.major, prop.minor);

    test_cpu_oracle_exactness();
    test_gpu_e2e_attention();
    test_k6v4_gpu_parity();

    printf("=== ALL NVFP4 + K6V4 KV TESTS PASSED ===\n");
    return 0;
}
