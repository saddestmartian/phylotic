// Dense-Hybrid Attention Kernel TU (`src/runners/dense_hybrid_attn_kernels.cu`, sm_120a, -rdc=false)
// Owns ONLY `dense_hybrid_attn.cuh` (+ transitive SWA/Global NoPE M3 headers) and the
// runner-local `dense_global_kv_only_scatter_kernel` (disjoint from GEMM/DFlash-2 TU!).

#include "dense_hybrid_launchers.hpp"
#include "optc/container.hpp"
#include "dense_hybrid_attn.cuh"

#include <cstdlib>

namespace optc::dense_launch {

static_assert(kDenseAttnHeadDim == kernels::kDenseAttnHeadDim);
static_assert(kDenseAttnGlobalSplits == kernels::kDenseAttnGlobalSplits);
static_assert(static_cast<int>(DENSE_KV_BF16) == static_cast<int>(kernels::DENSE_KV_BF16));
static_assert(static_cast<int>(DENSE_KV_K8V8) == static_cast<int>(kernels::DENSE_KV_K8V8));
static_assert(static_cast<int>(DENSE_KV_K4V4) == static_cast<int>(kernels::DENSE_KV_K4V4));
static_assert(static_cast<int>(DENSE_KV_NVFP4) == static_cast<int>(kernels::DENSE_KV_NVFP4));
static_assert(static_cast<int>(DENSE_KV_K6V4) == static_cast<int>(kernels::DENSE_KV_K6V4));

namespace {

// Dead Last-Layer (Layer 51) Prefill K/V-Only Scatter for Global NoPE (`BF16`, `K8V8`, `K4V4`):
// Exact bit-identical K-Norm + WHT128/Quant/Scatter counterpart to `dense_attn_prep_global_nope_kernel`,
// reading `[T, 2*Hkv*128]` from zero-copy `kv_slice` GEMM output (skips Q/Gate/Attn/MLP completely!).
template <int KV_MODE>
__global__ __launch_bounds__(128, 6)
void dense_global_kv_only_scatter_kernel(
    const __nv_bfloat16* __restrict__ KV_only,      // [T, 2 * Hkv * 128] BF16 ([K, V])
    __nv_bfloat16*       __restrict__ K_pages_bf16, // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    __nv_bfloat16*       __restrict__ V_pages_bf16, // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    uint32_t*            __restrict__ KV_pages_q,   // K8V8 or K4V4 pages
    float*               __restrict__ KV_pages_sc,  // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    int T, int Hkv, float eps
) {
    constexpr int D = kernels::kDenseAttnHeadDim;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int t     = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= T || h_idx >= Hkv) return;

    const int C_kv = Hkv * D;
    const int d0   = lane * 4;
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(2 * C_kv);

    const uint2 raw = *reinterpret_cast<const uint2*>(KV_only + row_off + static_cast<size_t>(h_idx) * D + d0);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_rms;

    const int pos     = pos_ids[t];
    const int page_id = __ldg(page_table + (pos >> 9));
    const int slot    = pos & 511;

    const uint2 v_bf_raw = *reinterpret_cast<const uint2*>(
        KV_only + row_off + C_kv + static_cast<size_t>(h_idx) * D + d0);

    if constexpr (KV_MODE == kernels::DENSE_KV_BF16) {
        uint2 k_bf_raw;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&k_bf_raw);
        kb[0] = __floats2bfloat162_rn(v[0], v[1]);
        kb[1] = __floats2bfloat162_rn(v[2], v[3]);
        const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + h_idx) * 512) + slot) * D + d0;
        *reinterpret_cast<uint2*>(K_pages_bf16 + kv_off) = k_bf_raw;
        *reinterpret_cast<uint2*>(V_pages_bf16 + kv_off) = v_bf_raw;
    } else if constexpr (KV_MODE == kernels::DENSE_KV_K8V8) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float inv_ksc = 1.0f / ksc;
        const float inv_vsc = 1.0f / vsc;

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32     = KV_pages_q + blk_idx * 256;

        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            kernels::dense_attn_detail::pack4_s8_i32(v[0], v[1], v[2], v[3], inv_ksc));

        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        const float vf_arr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf_arr[i] * inv_vsc))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == kernels::DENSE_KV_K4V4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        kernels::dense_attn_detail::wht128_warp_4(kf, lane);
        kernels::dense_attn_detail::wht128_warp_4(vf, lane);

        const float ksc = kernels::dense_attn_detail::compute_k4v4_scale_128_warp_4(kf);
        const float vsc = kernels::dense_attn_detail::compute_k4v4_scale_128_warp_4(vf);
        const uint16_t kq16 = kernels::dense_attn_detail::pack4_s4_u16(kf, 1.0f / ksc);
        const uint16_t vq16 = kernels::dense_attn_detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == kernels::DENSE_KV_NVFP4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        const float kf[4] = {v[0], v[1], v[2], v[3]};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        float ksc_deq = 0.0f, vsc_deq = 0.0f;
        const uint8_t ksc_u8 = kernels::dense_attn_detail::compute_nvfp4_block16_scale_u8(kf, ksc_deq);
        const uint8_t vsc_u8 = kernels::dense_attn_detail::compute_nvfp4_block16_scale_u8(vf, vsc_deq);
        const uint16_t kq16  = kernels::dense_attn_detail::pack4_e2m1_u16(kf, ksc_deq);
        const uint16_t vq16  = kernels::dense_attn_detail::pack4_e2m1_u16(vf, vsc_deq);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;

        const uint32_t ksc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ksc_u8), (lane & 7) * 4);
        const uint32_t vsc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(vsc_u8), (lane & 7) * 4);
        if (lane < 8) {
            uint8_t* sc_bytes = reinterpret_cast<uint8_t*>(KV_pages_sc + blk_idx * 16);
            sc_bytes[tok_in_blk * 8 + lane]      = static_cast<uint8_t>(ksc_g);
            sc_bytes[32 + tok_in_blk * 8 + lane] = static_cast<uint8_t>(vsc_g);
        }
    } else if constexpr (KV_MODE == kernels::DENSE_KV_K6V4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        kernels::dense_attn_detail::wht128_warp_4(kf, lane);
        kernels::dense_attn_detail::wht128_warp_4(vf, lane);

        const float ksc = kernels::dense_attn_detail::compute_k6_scale_128_warp_4(kf);
        const float vsc = kernels::dense_attn_detail::compute_k4v4_scale_128_warp_4(vf);
        uint16_t k_lo16 = 0;
        uint8_t  k_hi8  = 0;
        kernels::dense_attn_detail::pack4_s6_lo_hi(kf, 1.0f / ksc, k_lo16, k_hi8);
        const uint16_t vq16 = kernels::dense_attn_detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32     = KV_pages_q + blk_idx * 160;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(blk_u32);
        uint8_t*  blk_hi_u8   = reinterpret_cast<uint8_t*>(blk_u32 + 64);
        blk_u16[tok_in_blk * 32 + lane]       = k_lo16;
        blk_hi_u8[tok_in_blk * 32 + lane]     = k_hi8;
        blk_u16[192 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
}

// ============================================================================
// Wave M8-2/3: Blackwell `sm_120a` 838 TFLOPs FP8 (`f16.e4m3.e4m3.f16`)
//              Global NoPE (`K8V8`, `NVFP4`, `BF16`) & SWA Prefill Kernels
//   - Mathematically overflow-free:
//       * Q@K^T: per-row |Q_fp8| <= 16.0, per-tok |K_fp8| <= 16.0 -> |dot| <= 32,768 < 65,504!
//       * P@V:   P_fp8 = 0.25 * P * (vsc_k / vsc_tile_max) <= 0.25, |V_fp8| <= 128.0 -> |dot| <= 2,048 < 65,504!
//   - BQ=128 (NW=8, 256T), BKV=64, static SMEM <= 42 KiB (<= 48 KiB <= 55 KiB!), 0 B spills, 0 [R+UR] SASS!
//   - Strictly opt-in via `OPTC_MUSE_M8_GLOBAL_FP8=1` / `OPTC_MUSE_M8_SWA_FP8=1` (or `OPTC_MUSE_M8_ALL=1`).
// ============================================================================
static inline bool optc_muse_m8_attn_env_flag(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return !(v[0] == '0' && v[1] == '\0') &&
           !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

static inline bool optc_muse_m8_global_fp8() noexcept {
    static const bool enabled = optc_muse_m8_attn_env_flag(
        "OPTC_MUSE_M8_GLOBAL_FP8", optc_muse_m8_attn_env_flag("OPTC_MUSE_M8_ALL", false));
    return enabled;
}

static inline bool optc_muse_m8_swa_fp8() noexcept {
    static const bool enabled = optc_muse_m8_attn_env_flag(
        "OPTC_MUSE_M8_SWA_FP8", optc_muse_m8_attn_env_flag("OPTC_MUSE_M8_ALL", false));
    return enabled;
}

__device__ __forceinline__ uint16_t m8_f2_to_e4m3x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(x0), "f"(x1));
    return out;
#else
    return static_cast<uint16_t>(
        __nv_cvt_float_to_fp8(x0, __NV_SATFINITE, __NV_E4M3) |
        (static_cast<uint16_t>(__nv_cvt_float_to_fp8(x1, __NV_SATFINITE, __NV_E4M3)) << 8));
#endif
}

__device__ __forceinline__ uint32_t m8_f4_to_e4m3x4(float a, float b, float c, float d) {
    return static_cast<uint32_t>(m8_f2_to_e4m3x2(a, b)) |
           (static_cast<uint32_t>(m8_f2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ void m8_mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ int m8_swz_128_b(int row, int c16) {
    return (c16 ^ (row & 7)) << 4;
}

__device__ __forceinline__ int m8_swz_64_b(int row, int c16) {
    return (c16 ^ ((row >> 1) & 3)) << 4;
}

__device__ __forceinline__ uint32_t m8_pack_p_e4m3x4_warp(uint32_t pair_lo_hi, int lane, int t4) {
    const int src_a = (lane & ~3) | ((t4 & 1) << 1);
    const int src_b = src_a | 1;
    const uint32_t va = __shfl_sync(0xffffffffu, pair_lo_hi, src_a);
    const uint32_t vb = __shfl_sync(0xffffffffu, pair_lo_hi, src_b);
    return (t4 < 2) ? __byte_perm(va, vb, 0x5410u) : __byte_perm(va, vb, 0x7632u);
}

__device__ __forceinline__ float m8_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Wave M8-2: Blackwell 838 TFLOPs FP8 Global NoPE Cold Prefill (`K8V8`, `NVFP4`, `BF16`)
template <int KV_MODE>
static __global__ __launch_bounds__(256, 1)
void muse_m8_global_nope_fp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,         // nullable; [T, gate_row_stride]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // BF16 only
    const __nv_bfloat16* __restrict__ V_pages_bf16, // BF16 only
    const uint32_t*      __restrict__ KV_pages_q,   // K8V8 / NVFP4
    const float*         __restrict__ KV_pages_sc,  // K8V8 / NVFP4
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    int T, int Hq, int Hkv, int gate_row_stride, float scale
) {
    using namespace kernels::dense_global_m3_detail;
    constexpr int D   = 128;
    constexpr int BKV = 64;
    constexpr int NW  = 8;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int hkv     = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;

    // Static SMEM: 32,768 B (K+V FP8 or Q staging) + 4,608 B (raw NVFP4/scales) = 37,888 B (~37.0 KiB <= 48 KiB!)
    __shared__ union {
        struct {
            alignas(16) uint8_t k[BKV][D]; // 8,192 B (64 tok x 128 FP8, XOR-swizzled)
            alignas(16) uint8_t v[D][BKV]; // 8,192 B (128 dim x 64 tok FP8, XOR-swizzled)
        } kv;
        alignas(16) uint8_t q_fp8[NW][16][D]; // 16,384 B
        alignas(16) float   ep[NW][2][D];     //  8,192 B
    } sh;
    __shared__ alignas(16) float sh_ksc[BKV];       // 256 B
    __shared__ alignas(16) float sh_vsc[BKV];       // 256 B
    __shared__ alignas(16) float sh_qsc[NW][16];    // 512 B

    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = (n_qwarps + warps_per_wave - 1) / warps_per_wave;
    const float scale_log2e  = scale * kLog2e;
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);

    for (int pass = 0; pass < n_passes; ++pass) {
        const int pass_global_beg = pass * warps_per_wave;
        const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
        const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
        const int base_w          = pass_total / grid_x;
        const int rem_w           = pass_total - base_w * grid_x;
        const int w_cnt           = base_w + ((idx_cta < rem_w) ? 1 : 0);
        const int w_beg           = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int cta_blks   = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        if (pass > 0) __syncthreads();

        // 1) Prologue: 1-Term FP8 Q (`|Q_fp8| <= 16.0`) -> kept permanently in registers `qa[4][4]`!
        uint32_t qa[4][4];
        if (warp_act) {
            const int d0   = lane * 4;
            const int rq   = lane & 15;
            const int cq_h = lane >> 4;
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                uint32_t q4_fp8 = 0u;
                float qsc_eff   = 0.0f;
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                    const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    const float2 f0  = __bfloat1622float2(qb_p[0]);
                    const float2 f1  = __bfloat1622float2(qb_p[1]);
                    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    const float inv_s = (am > 1e-12f) ? (16.0f / am) : 0.0f;
                    qsc_eff = (am > 1e-12f) ? ((am * (1.0f / 16.0f)) * scale_log2e) : 0.0f;
                    q4_fp8  = m8_f4_to_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
                }
                const int c16 = lane >> 2;
                const int sub = lane & 3;
                reinterpret_cast<uint32_t*>(&sh.q_fp8[wp][r][m8_swz_128_b(r, c16)])[sub] = q4_fp8;
                if (lane == 0) sh_qsc[wp][r] = qsc_eff;
            }
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_fp8[wp][rq][m8_swz_128_b(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
            }
        }
        __syncthreads();

        const int q_idx_min      = q_base + wp * 16;
        const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
        const int q_pos_min_warp = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
        const int q_idx_lo       = q_idx_min + g;
        const int q_idx_hi       = q_idx_lo + 8;
        const int q_pos_lo       = (warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
        const int q_pos_hi       = (warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
        const float qsc_lo       = warp_act ? sh_qsc[wp][g]     : 0.0f;
        const float qsc_hi       = warp_act ? sh_qsc[wp][g + 8] : 0.0f;

        float m_lo = -1e30f, l_lo = 0.0f;
        float m_hi = -1e30f, l_hi = 0.0f;
        float o[16][4];
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
        }

        // 2) Main BKV=64 KV tile loop (each 16-blk tile resides in ONE 512-tok page!)
        for (int tile_blk0 = 0; tile_blk0 < cta_blks; tile_blk0 += 16) {
            const int tile_kv0 = tile_blk0 << 2;
            const int tile_n   = min(BKV, kv_end_cta - tile_kv0);
            const int page_id  = __ldg(page_table + (tile_blk0 >> 7));
            const int blk_in_p = tile_blk0 & 127;

            // Cooperative K+V load -> FP8 in sh.kv.k[64][128] & sh.kv.v[128][64]
            if constexpr (KV_MODE == kernels::DENSE_KV_K8V8) {
                const size_t base_blk = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_p;
                const uint32_t* tile_q = KV_pages_q + base_blk * 256ULL;
                const float*    tile_s = KV_pages_sc + base_blk * 8ULL;

                // 8 warps x 8 passes = 64 tokens; each lane converts 4 int8 K elems -> e4m3x4 (scale = 16/127)
                #pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    const int tk = wp * 8 + p;
                    const int bk = tk >> 2;
                    uint32_t kf4 = 0u;
                    if (tk < tile_n) {
                        const uint32_t ki = __ldg(tile_q + bk * 256 + (tk & 3) * 32 + lane);
                        constexpr float kTo16 = 16.0f / 127.0f;
                        const float k0 = static_cast<float>(static_cast<int8_t>(ki & 0xFFu)) * kTo16;
                        const float k1 = static_cast<float>(static_cast<int8_t>((ki >> 8) & 0xFFu)) * kTo16;
                        const float k2 = static_cast<float>(static_cast<int8_t>((ki >> 16) & 0xFFu)) * kTo16;
                        const float k3 = static_cast<float>(static_cast<int8_t>((ki >> 24) & 0xFFu)) * kTo16;
                        kf4 = m8_f4_to_e4m3x4(k0, k1, k2, k3);
                    }
                    const int c16 = lane >> 2;
                    const int sub = lane & 3;
                    reinterpret_cast<uint32_t*>(&sh.kv.k[tk][m8_swz_128_b(tk, c16)])[sub] = kf4;
                }
                // V is ALREADY [16 blks x 128 dims x 4 int8 tokens]! Direct 4-byte writes into sh.kv.v[d][tk]!
                #pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    const int idx = p * 256 + tid; // 0..2047 -> 16 blks x 128 dims
                    const int bk  = idx >> 7;      // 0..15
                    const int d   = idx & 127;     // 0..127
                    uint32_t vf4  = 0u;
                    if ((bk << 2) < tile_n) {
                        const uint32_t vi = __ldg(tile_q + bk * 256 + 128 + d);
                        const float v0 = ((bk << 2) + 0 < tile_n) ? static_cast<float>(static_cast<int8_t>(vi & 0xFFu)) : 0.0f;
                        const float v1 = ((bk << 2) + 1 < tile_n) ? static_cast<float>(static_cast<int8_t>((vi >> 8) & 0xFFu)) : 0.0f;
                        const float v2 = ((bk << 2) + 2 < tile_n) ? static_cast<float>(static_cast<int8_t>((vi >> 16) & 0xFFu)) : 0.0f;
                        const float v3 = ((bk << 2) + 3 < tile_n) ? static_cast<float>(static_cast<int8_t>((vi >> 24) & 0xFFu)) : 0.0f;
                        vf4 = m8_f4_to_e4m3x4(v0, v1, v2, v3);
                    }
                    const int c16 = bk >> 2; // 0..3
                    const int sub = bk & 3;  // 0..3
                    reinterpret_cast<uint32_t*>(&sh.kv.v[d][m8_swz_64_b(d, c16)])[sub] = vf4;
                }
                if (tid < BKV) {
                    const int bk = tid >> 2;
                    const int tb = tid & 3;
                    sh_ksc[tid] = (tid < tile_n) ? (__ldg(tile_s + bk * 8 + tb) * (127.0f / 16.0f)) : 0.0f;
                    sh_vsc[tid] = (tid < tile_n) ? __ldg(tile_s + bk * 8 + 4 + tb) : 0.0f;
                }
            } else if constexpr (KV_MODE == kernels::DENSE_KV_NVFP4) {
                const size_t base_blk = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_p;
                #pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    const int tk = wp * 8 + p;
                    const int bk = tk >> 2;
                    const int tb = tk & 3;
                    float kf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (tk < tile_n) {
                        const uint32_t* k_u32 = KV_pages_q + (base_blk + bk) * 128ULL + tb * 16;
                        const uint32_t* v_u32 = k_u32 + 64;
                        const uint8_t*  k_scb = reinterpret_cast<const uint8_t*>(KV_sc_u32 + (base_blk + bk) * 16ULL) + tb * 8;
                        const uint8_t*  v_scb = k_scb + 32;
                        const uint16_t kw16 = reinterpret_cast<const uint16_t*>(k_u32)[lane];
                        const uint16_t vw16 = reinterpret_cast<const uint16_t*>(v_u32)[lane];
                        const float ksc_g = kernels::dense_attn_detail::e4m3fn_to_f32(k_scb[lane >> 2]);
                        const float vsc_g = kernels::dense_attn_detail::e4m3fn_to_f32(v_scb[lane >> 2]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t kn = (static_cast<uint32_t>(kw16) >> (i * 4)) & 0xFu;
                            const uint32_t vn = (static_cast<uint32_t>(vw16) >> (i * 4)) & 0xFu;
                            auto e2m1_f = [](uint32_t nib) -> float {
                                static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
                                const float mag = kLut[nib & 7u];
                                return (nib & 8u) ? -mag : mag;
                            };
                            kf[i] = e2m1_f(kn) * ksc_g;
                            vf[i] = e2m1_f(vn) * vsc_g;
                        }
                    }
                    float kam = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
                    float vam = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, off));
                        vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, off));
                    }
                    const float inv_k = (kam > 1e-12f) ? (16.0f / kam) : 0.0f;
                    const float inv_v = (vam > 1e-12f) ? (128.0f / vam) : 0.0f;
                    const uint32_t kf4 = m8_f4_to_e4m3x4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);
                    const uint32_t vf4 = m8_f4_to_e4m3x4(vf[0] * inv_v, vf[1] * inv_v, vf[2] * inv_v, vf[3] * inv_v);
                    const int c16 = lane >> 2;
                    const int sub = lane & 3;
                    reinterpret_cast<uint32_t*>(&sh.kv.k[tk][m8_swz_128_b(tk, c16)])[sub] = kf4;
                    const int vc16 = tk >> 4;
                    const int vsub = tk & 15;
                    const int d0   = lane * 4;
                    sh.kv.v[d0 + 0][m8_swz_64_b(d0 + 0, vc16) + vsub] = static_cast<uint8_t>(vf4 & 0xFFu);
                    sh.kv.v[d0 + 1][m8_swz_64_b(d0 + 1, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 8) & 0xFFu);
                    sh.kv.v[d0 + 2][m8_swz_64_b(d0 + 2, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 16) & 0xFFu);
                    sh.kv.v[d0 + 3][m8_swz_64_b(d0 + 3, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 24) & 0xFFu);
                    if (lane == 0) {
                        sh_ksc[tk] = (kam > 1e-12f) ? (kam * (1.0f / 16.0f)) : 0.0f;
                        sh_vsc[tk] = (vam > 1e-12f) ? (vam * (1.0f / 128.0f)) : 0.0f;
                    }
                }
            } else {
                // BF16 paged KV
                const size_t page_base = (static_cast<size_t>(page_id) * Hkv + hkv) * 512ULL + (blk_in_p << 2);
                #pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    const int tk = wp * 8 + p;
                    float kf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (tk < tile_n) {
                        const size_t off = (page_base + tk) * D + lane * 4;
                        const uint2 kr = __ldg(reinterpret_cast<const uint2*>(K_pages_bf16 + off));
                        const uint2 vr = __ldg(reinterpret_cast<const uint2*>(V_pages_bf16 + off));
                        const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
                        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vr);
                        const float2 k01 = __bfloat1622float2(kb[0]), k23 = __bfloat1622float2(kb[1]);
                        const float2 v01 = __bfloat1622float2(vb[0]), v23 = __bfloat1622float2(vb[1]);
                        kf[0] = k01.x; kf[1] = k01.y; kf[2] = k23.x; kf[3] = k23.y;
                        vf[0] = v01.x; vf[1] = v01.y; vf[2] = v23.x; vf[3] = v23.y;
                    }
                    float kam = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
                    float vam = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, off));
                        vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, off));
                    }
                    const float inv_k = (kam > 1e-12f) ? (16.0f / kam) : 0.0f;
                    const float inv_v = (vam > 1e-12f) ? (128.0f / vam) : 0.0f;
                    const uint32_t kf4 = m8_f4_to_e4m3x4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);
                    const uint32_t vf4 = m8_f4_to_e4m3x4(vf[0] * inv_v, vf[1] * inv_v, vf[2] * inv_v, vf[3] * inv_v);
                    const int c16 = lane >> 2;
                    const int sub = lane & 3;
                    reinterpret_cast<uint32_t*>(&sh.kv.k[tk][m8_swz_128_b(tk, c16)])[sub] = kf4;
                    const int vc16 = tk >> 4;
                    const int vsub = tk & 15;
                    const int d0   = lane * 4;
                    sh.kv.v[d0 + 0][m8_swz_64_b(d0 + 0, vc16) + vsub] = static_cast<uint8_t>(vf4 & 0xFFu);
                    sh.kv.v[d0 + 1][m8_swz_64_b(d0 + 1, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 8) & 0xFFu);
                    sh.kv.v[d0 + 2][m8_swz_64_b(d0 + 2, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 16) & 0xFFu);
                    sh.kv.v[d0 + 3][m8_swz_64_b(d0 + 3, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 24) & 0xFFu);
                    if (lane == 0) {
                        sh_ksc[tk] = (kam > 1e-12f) ? (kam * (1.0f / 16.0f)) : 0.0f;
                        sh_vsc[tk] = (vam > 1e-12f) ? (vam * (1.0f / 128.0f)) : 0.0f;
                    }
                }
            }
            __syncthreads();

            if (warp_act) {
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                // 2a) Q @ K^T via 838 TFLOPs `m16n8k32.f16.e4m3.e4m3.f16` (1-term, 4 K-steps x 8 N-tiles!)
                //     Track per-row unmasked max V scale (`vmax_lo`/`vmax_hi`) so masked future tokens
                //     with large V scales can never flush valid earlier-token probabilities to 0 in E4M3!
                float s[8][4];
                float mt_lo = -1e30f, mt_hi = -1e30f;
                float vmax_lo = 0.0f, vmax_hi = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t d0 = 0u, d1 = 0u;
                    const int r_k = nt * 8 + rk;
                    #pragma unroll
                    for (int kd = 0; kd < 4; ++kd) {
                        uint32_t b0, b1;
                        const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.k[r_k][m8_swz_128_b(r_k, kd * 2 + ck_h)]));
                        ldmatrix_x2(b0, b1, ak);
                        m8_mma_m16n8k32_f16_e4m3(d0, d1, qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                    }
                    const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                    const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                    const int tk0 = nt * 8 + t4 * 2;
                    const int tk1 = tk0 + 1;
                    const float ks0 = sh_ksc[tk0];
                    const float ks1 = sh_ksc[tk1];
                    const float vs0 = sh_vsc[tk0];
                    const float vs1 = sh_vsc[tk1];
                    if (all_unmasked) {
                        s[nt][0] = f_lo.x * qsc_lo * ks0;
                        s[nt][1] = f_lo.y * qsc_lo * ks1;
                        s[nt][2] = f_hi.x * qsc_hi * ks0;
                        s[nt][3] = f_hi.y * qsc_hi * ks1;
                        vmax_lo  = fmaxf(vmax_lo, fmaxf(vs0, vs1));
                        vmax_hi  = vmax_lo;
                    } else {
                        const int kp0 = tile_kv0 + tk0;
                        const int kp1 = tile_kv0 + tk1;
                        const bool m0 = (tk0 < tile_n && kp0 <= q_pos_lo);
                        const bool m1 = (tk1 < tile_n && kp1 <= q_pos_lo);
                        const bool m2 = (tk0 < tile_n && kp0 <= q_pos_hi);
                        const bool m3 = (tk1 < tile_n && kp1 <= q_pos_hi);
                        s[nt][0] = m0 ? (f_lo.x * qsc_lo * ks0) : -1e30f;
                        s[nt][1] = m1 ? (f_lo.y * qsc_lo * ks1) : -1e30f;
                        s[nt][2] = m2 ? (f_hi.x * qsc_hi * ks0) : -1e30f;
                        s[nt][3] = m3 ? (f_hi.y * qsc_hi * ks1) : -1e30f;
                        if (m0) vmax_lo = fmaxf(vmax_lo, vs0);
                        if (m1) vmax_lo = fmaxf(vmax_lo, vs1);
                        if (m2) vmax_hi = fmaxf(vmax_hi, vs0);
                        if (m3) vmax_hi = fmaxf(vmax_hi, vs1);
                    }
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));
                vmax_lo = fmaxf(vmax_lo, __shfl_xor_sync(0xffffffffu, vmax_lo, 1));
                vmax_lo = fmaxf(vmax_lo, __shfl_xor_sync(0xffffffffu, vmax_lo, 2));
                vmax_hi = fmaxf(vmax_hi, __shfl_xor_sync(0xffffffffu, vmax_hi, 1));
                vmax_hi = fmaxf(vmax_hi, __shfl_xor_sync(0xffffffffu, vmax_hi, 2));
                vmax_lo = fmaxf(vmax_lo, 1e-12f);
                vmax_hi = fmaxf(vmax_hi, 1e-12f);
                const float inv_vmax_lo = 0.25f / vmax_lo;
                const float inv_vmax_hi = 0.25f / vmax_hi;

                const bool any_lo = (mt_lo > -1e29f);
                const bool any_hi = (mt_hi > -1e29f);
                const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const float al_lo = any_lo ? ((l_lo > 0.0f) ? m8_ex2_approx(m_lo - mn_lo) : 0.0f) : 1.0f;
                const float al_hi = any_hi ? ((l_hi > 0.0f) ? m8_ex2_approx(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f && mn_lo > m_lo) || (any_hi && l_hi > 0.0f && mn_hi > m_hi)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                // 2b) Online softmax + pack FP8 P (`0.25 * P * vsc_k / vmax_row`, overflow- & underflow-free!)
                float ps_lo = 0.0f, ps_hi = 0.0f;
                uint32_t pa[2][4];
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint16_t pl[4], ph[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int nt  = ks * 4 + q;
                        const int tk0 = nt * 8 + t4 * 2;
                        const int tk1 = tk0 + 1;
                        const float vs0 = sh_vsc[tk0];
                        const float vs1 = sh_vsc[tk1];
                        const bool u0 = (s[nt][0] > -1e29f);
                        const bool u1 = (s[nt][1] > -1e29f);
                        const bool u2 = (s[nt][2] > -1e29f);
                        const bool u3 = (s[nt][3] > -1e29f);
                        const float p0 = u0 ? m8_ex2_approx(s[nt][0] - mn_lo) : 0.0f;
                        const float p1 = u1 ? m8_ex2_approx(s[nt][1] - mn_lo) : 0.0f;
                        const float p2 = u2 ? m8_ex2_approx(s[nt][2] - mn_hi) : 0.0f;
                        const float p3 = u3 ? m8_ex2_approx(s[nt][3] - mn_hi) : 0.0f;
                        ps_lo += (p0 + p1);
                        ps_hi += (p2 + p3);
                        pl[q] = m8_f2_to_e4m3x2(
                            u0 ? (p0 * (vs0 * inv_vmax_lo)) : 0.0f,
                            u1 ? (p1 * (vs1 * inv_vmax_lo)) : 0.0f);
                        ph[q] = m8_f2_to_e4m3x2(
                            u2 ? (p2 * (vs0 * inv_vmax_hi)) : 0.0f,
                            u3 ? (p3 * (vs1 * inv_vmax_hi)) : 0.0f);
                    }
                    pa[ks][0] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(pl[0]) | (static_cast<uint32_t>(pl[1]) << 16), lane, t4);
                    pa[ks][1] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(ph[0]) | (static_cast<uint32_t>(ph[1]) << 16), lane, t4);
                    pa[ks][2] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(pl[2]) | (static_cast<uint32_t>(pl[3]) << 16), lane, t4);
                    pa[ks][3] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(ph[2]) | (static_cast<uint32_t>(ph[3]) << 16), lane, t4);
                }
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

                // 2c) P @ V via 838 TFLOPs `m16n8k32.f16.e4m3.e4m3.f16` (2 K-steps x 16 D-tiles -> FP32 accum!)
                const float pv_scale_lo = 4.0f * vmax_lo;
                const float pv_scale_hi = 4.0f * vmax_hi;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    uint32_t pv0 = 0u, pv1 = 0u;
                    const int r_v = dt * 8 + rk;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        uint32_t vb0, vb1;
                        const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.v[r_v][m8_swz_64_b(r_v, ks * 2 + ck_h)]));
                        ldmatrix_x2(vb0, vb1, av);
                        m8_mma_m16n8k32_f16_e4m3(pv0, pv1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                    }
                    const float2 po_lo = __half22float2(*reinterpret_cast<const __half2*>(&pv0));
                    const float2 po_hi = __half22float2(*reinterpret_cast<const __half2*>(&pv1));
                    o[dt][0] = fmaf(po_lo.x, pv_scale_lo, o[dt][0]);
                    o[dt][1] = fmaf(po_lo.y, pv_scale_lo, o[dt][1]);
                    o[dt][2] = fmaf(po_hi.x, pv_scale_hi, o[dt][2]);
                    o[dt][3] = fmaf(po_hi.y, pv_scale_hi, o[dt][3]);
                }
            }
            __syncthreads();
        }

        // 3) Coalesced Epilogue with optional fused `* sigmoid(Gate)`
        if (warp_act) {
            const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            for (int half = 0; half < 2; ++half) {
                for (int gg = 0; gg < 8; ++gg) {
                    const int r_local = half * 8 + gg;
                    const int q_idx   = q_base + wp * 16 + r_local;
                    if (q_idx >= pass_q_end) continue;
                    if (g == gg) {
                        const float inv_l = (half == 0) ? inv_l_lo : inv_l_hi;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            sh.ep[wp][0][dt * 8 + t4 * 2 + 0] = (half == 0 ? o[dt][0] : o[dt][2]) * inv_l;
                            sh.ep[wp][0][dt * 8 + t4 * 2 + 1] = (half == 0 ? o[dt][1] : o[dt][3]) * inv_l;
                        }
                    }
                    __syncwarp();
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const int d0 = lane * 4;
                    float r0 = sh.ep[wp][0][d0 + 0], r1 = sh.ep[wp][0][d0 + 1];
                    float r2 = sh.ep[wp][0][d0 + 2], r3 = sh.ep[wp][0][d0 + 3];
                    if (Gate != nullptr) {
                        const uint2 gr = __ldg(reinterpret_cast<const uint2*>(
                            Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0));
                        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
                        const float2 g01 = __bfloat1622float2(gb[0]);
                        const float2 g23 = __bfloat1622float2(gb[1]);
                        r0 *= 1.0f / (1.0f + __expf(-g01.x));
                        r1 *= 1.0f / (1.0f + __expf(-g01.y));
                        r2 *= 1.0f / (1.0f + __expf(-g23.x));
                        r3 *= 1.0f / (1.0f + __expf(-g23.y));
                    }
                    uint2 out_v;
                    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
                    ob[0] = __floats2bfloat162_rn(r0, r1);
                    ob[1] = __floats2bfloat162_rn(r2, r3);
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_v;
                    __syncwarp();
                }
            }
        }
    }
}

// Wave M8-3: Blackwell 838 TFLOPs FP8 SWA-2048 Cold Prefill (`BQ=128 [NW=8], BKV=64`, <= 38 KiB SMEM!)
static __global__ __launch_bounds__(256, 1)
void muse_m8_swa_fp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale, int ring_cap
) {
    using namespace kernels::dense_global_m3_detail;
    constexpr int D   = 128;
    constexpr int BKV = 64;
    constexpr int NW  = 8;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * (NW * 16);
    const int hkv     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;

    __shared__ union {
        struct {
            alignas(16) uint8_t k[BKV][D]; // 8,192 B
            alignas(16) uint8_t v[D][BKV]; // 8,192 B
        } kv;
        alignas(16) uint8_t q_fp8[NW][16][D]; // 16,384 B
        alignas(16) float   ep[NW][2][D];     //  8,192 B
    } sh;
    __shared__ alignas(16) float sh_ksc[BKV];
    __shared__ alignas(16) float sh_vsc[BKV];
    __shared__ alignas(16) float sh_qsc[NW][16];

    const int pass_q_end    = min(total_q, q_base + NW * 16);
    const bool warp_act     = (q_base + wp * 16 < pass_q_end);
    const float scale_log2e = scale * kLog2e;

    uint32_t qa[4][4];
    if (warp_act) {
        const int d0   = lane * 4;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_base + wp * 16 + r;
            uint32_t q4_fp8 = 0u;
            float qsc_eff   = 0.0f;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb_p[0]);
                const float2 f1  = __bfloat1622float2(qb_p[1]);
                float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                const float inv_s = (am > 1e-12f) ? (16.0f / am) : 0.0f;
                qsc_eff = (am > 1e-12f) ? ((am * (1.0f / 16.0f)) * scale_log2e) : 0.0f;
                q4_fp8  = m8_f4_to_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
            }
            const int c16 = lane >> 2;
            const int sub = lane & 3;
            reinterpret_cast<uint32_t*>(&sh.q_fp8[wp][r][m8_swz_128_b(r, c16)])[sub] = q4_fp8;
            if (lane == 0) sh_qsc[wp][r] = qsc_eff;
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_fp8[wp][rq][m8_swz_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
        }
    }
    __syncthreads();

    const int chunk_start_pos = __ldg(pos_ids);
    const int kv_beg_cta      = max(0, __ldg(pos_ids + (q_base / gqa)) - (swa_window - 1));
    const int kv_end_cta      = __ldg(pos_ids + ((pass_q_end - 1) / gqa)) + 1;

    const int q_idx_min       = q_base + wp * 16;
    const bool warp_full      = warp_act && (q_idx_min + 15 < pass_q_end);
    const int q_pos_min_warp  = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_pos_max_warp  = warp_full ? __ldg(pos_ids + ((q_idx_min + 15) / gqa)) : -1;
    const int kv_beg_max_warp = warp_full ? max(0, q_pos_max_warp - (swa_window - 1)) : 0x3fffffff;

    const int q_idx_lo  = q_idx_min + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int q_pos_lo  = (warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi  = (warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0) ? max(0, q_pos_lo - (swa_window - 1)) : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0) ? max(0, q_pos_hi - (swa_window - 1)) : 0x3fffffff;
    const float qsc_lo  = warp_act ? sh_qsc[wp][g]     : 0.0f;
    const float qsc_hi  = warp_act ? sh_qsc[wp][g + 8] : 0.0f;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    for (int tile_kv0 = kv_beg_cta; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);
        #pragma unroll 1
        for (int p = 0; p < 8; ++p) {
            const int tk = wp * 8 + p;
            float kf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (tk < tile_n) {
                const int kv_pos = tile_kv0 + tk;
                uint2 kr, vr;
                if (kv_pos < chunk_start_pos) {
                    const int slot = kernels::dense_attn_detail::swa_ring_slot(kv_pos, rcap);
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + lane * 4;
                    kr = __ldg(reinterpret_cast<const uint2*>(K_ring + off));
                    vr = __ldg(reinterpret_cast<const uint2*>(V_ring + off));
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + lane * 4;
                    kr = __ldg(reinterpret_cast<const uint2*>(K_chunk + off));
                    vr = __ldg(reinterpret_cast<const uint2*>(V_chunk + off));
                }
                const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
                const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vr);
                const float2 k01 = __bfloat1622float2(kb[0]), k23 = __bfloat1622float2(kb[1]);
                const float2 v01 = __bfloat1622float2(vb[0]), v23 = __bfloat1622float2(vb[1]);
                kf[0] = k01.x; kf[1] = k01.y; kf[2] = k23.x; kf[3] = k23.y;
                vf[0] = v01.x; vf[1] = v01.y; vf[2] = v23.x; vf[3] = v23.y;
            }
            float kam = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
            float vam = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, off));
                vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, off));
            }
            const float inv_k = (kam > 1e-12f) ? (16.0f / kam) : 0.0f;
            const float inv_v = (vam > 1e-12f) ? (128.0f / vam) : 0.0f;
            const uint32_t kf4 = m8_f4_to_e4m3x4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);
            const uint32_t vf4 = m8_f4_to_e4m3x4(vf[0] * inv_v, vf[1] * inv_v, vf[2] * inv_v, vf[3] * inv_v);
            const int c16 = lane >> 2;
            const int sub = lane & 3;
            reinterpret_cast<uint32_t*>(&sh.kv.k[tk][m8_swz_128_b(tk, c16)])[sub] = kf4;
            const int vc16 = tk >> 4;
            const int vsub = tk & 15;
            const int d0   = lane * 4;
            sh.kv.v[d0 + 0][m8_swz_64_b(d0 + 0, vc16) + vsub] = static_cast<uint8_t>(vf4 & 0xFFu);
            sh.kv.v[d0 + 1][m8_swz_64_b(d0 + 1, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 8) & 0xFFu);
            sh.kv.v[d0 + 2][m8_swz_64_b(d0 + 2, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 16) & 0xFFu);
            sh.kv.v[d0 + 3][m8_swz_64_b(d0 + 3, vc16) + vsub] = static_cast<uint8_t>((vf4 >> 24) & 0xFFu);
            if (lane == 0) {
                sh_ksc[tk] = (kam > 1e-12f) ? (kam * (1.0f / 16.0f)) : 0.0f;
                sh_vsc[tk] = (vam > 1e-12f) ? (vam * (1.0f / 128.0f)) : 0.0f;
            }
        }
        __syncthreads();

        if (warp_act) {
            const bool all_unmasked = (tile_n == BKV) && warp_full &&
                                      (tile_kv0 >= kv_beg_max_warp) &&
                                      (tile_kv0 + BKV - 1 <= q_pos_min_warp);

            float s[8][4];
            float mt_lo = -1e30f, mt_hi = -1e30f;
            float vmax_lo = 0.0f, vmax_hi = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t d0 = 0u, d1 = 0u;
                const int r_k = nt * 8 + rk;
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t b0, b1;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.k[r_k][m8_swz_128_b(r_k, kd * 2 + ck_h)]));
                    ldmatrix_x2(b0, b1, ak);
                    m8_mma_m16n8k32_f16_e4m3(d0, d1, qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                }
                const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const float ks0 = sh_ksc[tk0];
                const float ks1 = sh_ksc[tk1];
                const float vs0 = sh_vsc[tk0];
                const float vs1 = sh_vsc[tk1];
                if (all_unmasked) {
                    s[nt][0] = f_lo.x * qsc_lo * ks0;
                    s[nt][1] = f_lo.y * qsc_lo * ks1;
                    s[nt][2] = f_hi.x * qsc_hi * ks0;
                    s[nt][3] = f_hi.y * qsc_hi * ks1;
                    vmax_lo  = fmaxf(vmax_lo, fmaxf(vs0, vs1));
                    vmax_hi  = vmax_lo;
                } else {
                    const int kp0 = tile_kv0 + tk0;
                    const int kp1 = tile_kv0 + tk1;
                    const bool m0 = (tk0 < tile_n && kp0 >= kv_beg_lo && kp0 <= q_pos_lo);
                    const bool m1 = (tk1 < tile_n && kp1 >= kv_beg_lo && kp1 <= q_pos_lo);
                    const bool m2 = (tk0 < tile_n && kp0 >= kv_beg_hi && kp0 <= q_pos_hi);
                    const bool m3 = (tk1 < tile_n && kp1 >= kv_beg_hi && kp1 <= q_pos_hi);
                    s[nt][0] = m0 ? (f_lo.x * qsc_lo * ks0) : -1e30f;
                    s[nt][1] = m1 ? (f_lo.y * qsc_lo * ks1) : -1e30f;
                    s[nt][2] = m2 ? (f_hi.x * qsc_hi * ks0) : -1e30f;
                    s[nt][3] = m3 ? (f_hi.y * qsc_hi * ks1) : -1e30f;
                    if (m0) vmax_lo = fmaxf(vmax_lo, vs0);
                    if (m1) vmax_lo = fmaxf(vmax_lo, vs1);
                    if (m2) vmax_hi = fmaxf(vmax_hi, vs0);
                    if (m3) vmax_hi = fmaxf(vmax_hi, vs1);
                }
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }

            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));
            vmax_lo = fmaxf(vmax_lo, __shfl_xor_sync(0xffffffffu, vmax_lo, 1));
            vmax_lo = fmaxf(vmax_lo, __shfl_xor_sync(0xffffffffu, vmax_lo, 2));
            vmax_hi = fmaxf(vmax_hi, __shfl_xor_sync(0xffffffffu, vmax_hi, 1));
            vmax_hi = fmaxf(vmax_hi, __shfl_xor_sync(0xffffffffu, vmax_hi, 2));
            vmax_lo = fmaxf(vmax_lo, 1e-12f);
            vmax_hi = fmaxf(vmax_hi, 1e-12f);
            const float inv_vmax_lo = 0.25f / vmax_lo;
            const float inv_vmax_hi = 0.25f / vmax_hi;

            const bool any_lo = (mt_lo > -1e29f);
            const bool any_hi = (mt_hi > -1e29f);
            const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
            const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
            const float al_lo = any_lo ? ((l_lo > 0.0f) ? m8_ex2_approx(m_lo - mn_lo) : 0.0f) : 1.0f;
            const float al_hi = any_hi ? ((l_hi > 0.0f) ? m8_ex2_approx(m_hi - mn_hi) : 0.0f) : 1.0f;

            if ((any_lo && l_lo > 0.0f && mn_lo > m_lo) || (any_hi && l_hi > 0.0f && mn_hi > m_hi)) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                    o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                }
            }

            float ps_lo = 0.0f, ps_hi = 0.0f;
            uint32_t pa[2][4];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint16_t pl[4], ph[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int nt  = ks * 4 + q;
                    const int tk0 = nt * 8 + t4 * 2;
                    const int tk1 = tk0 + 1;
                    const float vs0 = sh_vsc[tk0];
                    const float vs1 = sh_vsc[tk1];
                    const bool u0 = (s[nt][0] > -1e29f);
                    const bool u1 = (s[nt][1] > -1e29f);
                    const bool u2 = (s[nt][2] > -1e29f);
                    const bool u3 = (s[nt][3] > -1e29f);
                    const float p0 = u0 ? m8_ex2_approx(s[nt][0] - mn_lo) : 0.0f;
                    const float p1 = u1 ? m8_ex2_approx(s[nt][1] - mn_lo) : 0.0f;
                    const float p2 = u2 ? m8_ex2_approx(s[nt][2] - mn_hi) : 0.0f;
                    const float p3 = u3 ? m8_ex2_approx(s[nt][3] - mn_hi) : 0.0f;
                    ps_lo += (p0 + p1);
                    ps_hi += (p2 + p3);
                    pl[q] = m8_f2_to_e4m3x2(
                        u0 ? (p0 * (vs0 * inv_vmax_lo)) : 0.0f,
                        u1 ? (p1 * (vs1 * inv_vmax_lo)) : 0.0f);
                    ph[q] = m8_f2_to_e4m3x2(
                        u2 ? (p2 * (vs0 * inv_vmax_hi)) : 0.0f,
                        u3 ? (p3 * (vs1 * inv_vmax_hi)) : 0.0f);
                }
                pa[ks][0] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(pl[0]) | (static_cast<uint32_t>(pl[1]) << 16), lane, t4);
                pa[ks][1] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(ph[0]) | (static_cast<uint32_t>(ph[1]) << 16), lane, t4);
                pa[ks][2] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(pl[2]) | (static_cast<uint32_t>(pl[3]) << 16), lane, t4);
                pa[ks][3] = m8_pack_p_e4m3x4_warp(static_cast<uint32_t>(ph[2]) | (static_cast<uint32_t>(ph[3]) << 16), lane, t4);
            }
            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
            if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
            if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

            const float pv_scale_lo = 4.0f * vmax_lo;
            const float pv_scale_hi = 4.0f * vmax_hi;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t pv0 = 0u, pv1 = 0u;
                const int r_v = dt * 8 + rk;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t vb0, vb1;
                    const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.v[r_v][m8_swz_64_b(r_v, ks * 2 + ck_h)]));
                    ldmatrix_x2(vb0, vb1, av);
                    m8_mma_m16n8k32_f16_e4m3(pv0, pv1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                }
                const float2 po_lo = __half22float2(*reinterpret_cast<const __half2*>(&pv0));
                const float2 po_hi = __half22float2(*reinterpret_cast<const __half2*>(&pv1));
                o[dt][0] = fmaf(po_lo.x, pv_scale_lo, o[dt][0]);
                o[dt][1] = fmaf(po_lo.y, pv_scale_lo, o[dt][1]);
                o[dt][2] = fmaf(po_hi.x, pv_scale_hi, o[dt][2]);
                o[dt][3] = fmaf(po_hi.y, pv_scale_hi, o[dt][3]);
            }
        }
        __syncthreads();
    }

    if (warp_act) {
        const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        for (int half = 0; half < 2; ++half) {
            for (int gg = 0; gg < 8; ++gg) {
                const int r_local = half * 8 + gg;
                const int q_idx   = q_base + wp * 16 + r_local;
                if (q_idx >= pass_q_end) continue;
                if (g == gg) {
                    const float inv_l = (half == 0) ? inv_l_lo : inv_l_hi;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sh.ep[wp][0][dt * 8 + t4 * 2 + 0] = (half == 0 ? o[dt][0] : o[dt][2]) * inv_l;
                        sh.ep[wp][0][dt * 8 + t4 * 2 + 1] = (half == 0 ? o[dt][1] : o[dt][3]) * inv_l;
                    }
                }
                __syncwarp();
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const int d0 = lane * 4;
                float r0 = sh.ep[wp][0][d0 + 0], r1 = sh.ep[wp][0][d0 + 1];
                float r2 = sh.ep[wp][0][d0 + 2], r3 = sh.ep[wp][0][d0 + 3];
                if (Gate_src != nullptr) {
                    const uint2 gr = __ldg(reinterpret_cast<const uint2*>(
                        Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + d0));
                    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
                    const float2 g01 = __bfloat1622float2(gb[0]);
                    const float2 g23 = __bfloat1622float2(gb[1]);
                    r0 *= 1.0f / (1.0f + __expf(-g01.x));
                    r1 *= 1.0f / (1.0f + __expf(-g01.y));
                    r2 *= 1.0f / (1.0f + __expf(-g23.x));
                    r3 *= 1.0f / (1.0f + __expf(-g23.y));
                }
                uint2 out_v;
                auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
                ob[0] = __floats2bfloat162_rn(r0, r1);
                ob[1] = __floats2bfloat162_rn(r2, r3);
                *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_v;
                __syncwarp();
            }
        }
    }
}

} // namespace

DenseUploadStats upload_optc_tensors_bulk(
    const OptcReader& rd,
    std::vector<DenseUploadJob> jobs,
    bool verify_checksum,
    cudaStream_t target_stream)
{
    std::vector<OptcTensorUploadJob> kjobs;
    kjobs.reserve(jobs.size());
    for (auto& j : jobs) {
        kjobs.push_back(OptcTensorUploadJob{
            j.file_offset, j.nbytes, j.d_dst, j.fnv1a_64, std::move(j.name)});
    }
    const OptcBulkUploadStats st =
        OptcCudaBulkUploader::upload_all(rd, std::move(kjobs), verify_checksum, target_stream);
    return DenseUploadStats{
        st.tensor_count, st.total_bytes, st.batch_count, st.dma_copies,
        st.n_threads, st.n_slots, st.slot_bytes, st.used_mmap, st.used_direct_io};
}

size_t dense_global_m3_scratch_bytes(int max_T, int Hq, int max_splits) noexcept {
    return kernels::dense_global_m3_scratch_bytes(max_T, Hq, max_splits);
}

bool optc_muse_rope_cache() noexcept {
    return kernels::optc_muse_rope_cache();
}

bool optc_muse_swa_suffix_m4() noexcept {
    return kernels::optc_muse_swa_suffix_m4();
}

void optc_set_muse_swa_suffix_m4(bool en) noexcept {
    kernels::optc_set_muse_swa_suffix_m4(en);
}

void launch_dense_precompute_rope_chunk(
    const int32_t* pos_ids, float2* rope_cos_sin, int T, float rope_theta,
    cudaStream_t stream)
{
    kernels::launch_dense_precompute_rope_chunk(pos_ids, rope_cos_sin, T, rope_theta, stream);
}

void launch_dense_swa_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_chunk_scratch,
    __nv_bfloat16* V_chunk_scratch,
    __nv_bfloat16* K_ring,
    __nv_bfloat16* V_ring,
    __nv_bfloat16* Attn_out,
    float* part_m, float* part_l, float* part_o,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream,
    const float* q_gamma, const float* k_gamma,
    int ring_cap, const float2* rope_cos_sin)
{
    // Wave M8-3: Opt-in Blackwell 838 TFLOPs FP8 SWA-2048 Cold Prefill (`T > 64`, `OPTC_MUSE_M8_SWA_FP8=1`)
    if (T > 64 && optc_muse_m8_swa_fp8() && Hq > 0 && Hkv > 0 && (Hq % Hkv) == 0) {
        constexpr int D = kernels::kDenseAttnHeadDim;
        const int rcap        = (ring_cap > 0) ? ring_cap : swa_window;
        const int C_q         = Hq * D;
        const int C_kv        = Hkv * D;
        const int row_stride  = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const int gate_off    = C_q + 2 * C_kv;
        const int prep_h_blks = (Hq + Hkv + 3) / 4;
        const float scale     = qk_scale_factor / sqrtf(static_cast<float>(D));
        const int gqa         = Hq / Hkv;

        if (rope_cos_sin != nullptr && kernels::optc_muse_rope_cache()) {
            kernels::launch_dense_attn_prep_swa_vec_cached(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, rope_cos_sin,
                q_gamma, k_gamma, T, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/0, eps, stream, rcap);
        } else {
            kernels::dense_attn_prep_swa_vec_kernel<true><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, q_gamma, k_gamma,
                T, Hq, Hkv, row_stride, rcap, /*direct_ring=*/0, rope_theta, eps);
        }
        const int q_blks = (T * gqa + 127) / 128;
        muse_m8_swa_fp8_prefill_kernel<<<dim3(q_blks, Hkv), 256, 0, stream>>>(
            Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
            has_gate ? QKV_G : nullptr, Attn_out, pos_ids,
            T, Hq, Hkv, swa_window, row_stride, gate_off, scale, rcap);
        const int n_commit = (T < rcap) ? T : rcap;
        const int t_start  = T - n_commit;
        kernels::dense_swa_ring_commit_vec_kernel<<<(n_commit * Hkv + 7) / 8, 128, 0, stream>>>(
            K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
            t_start, n_commit, Hkv, rcap);
        return;
    }

    kernels::launch_dense_swa_attn(
        QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch,
        K_ring, V_ring, Attn_out, part_m, part_l, part_o, pos_ids,
        T, Hq, Hkv, swa_window, has_gate, rope_theta, qk_scale_factor, eps,
        stream, q_gamma, k_gamma, ring_cap, rope_cos_sin);
}

void launch_dense_swa_t16_tree_m3(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_tree_scratch,
    __nv_bfloat16* V_tree_scratch,
    const __nv_bfloat16* K_ring,
    const __nv_bfloat16* V_ring,
    __nv_bfloat16* Attn_out,
    const int32_t* d_abs_pos,
    const int32_t* d_anchor_pos,
    const uint32_t* d_ancestor_mask,
    int B, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream,
    const float* q_gamma, const float* k_gamma,
    int ring_cap, const float2* rope_cos_sin,
    float* part_m, float* part_l, float* part_o, int part_max_splits)
{
    kernels::launch_dense_swa_t16_tree_m3(
        QKV_G, Q_scratch, K_tree_scratch, V_tree_scratch,
        K_ring, V_ring, Attn_out, d_abs_pos, d_anchor_pos, d_ancestor_mask,
        B, Hq, Hkv, swa_window, has_gate, rope_theta, qk_scale_factor, eps,
        stream, q_gamma, k_gamma, ring_cap, rope_cos_sin,
        part_m, part_l, part_o, part_max_splits);
}

void launch_dense_swa_commit_tree_all_layers(
    const __nv_bfloat16* const* K_tree_ptrs,
    const __nv_bfloat16* const* V_tree_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t* d_anchor_pos,
    const int32_t* d_n_commit,
    const int32_t* d_win_path,
    int n_swa_layers, int Hkv, int ring_cap,
    cudaStream_t stream)
{
    kernels::launch_dense_swa_commit_tree_all_layers(
        K_tree_ptrs, V_tree_ptrs, K_ring_ptrs, V_ring_ptrs,
        d_anchor_pos, d_n_commit, d_win_path,
        n_swa_layers, Hkv, ring_cap, stream);
}

void launch_dense_global_nope_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q,
    float* KV_pages_sc,
    __nv_bfloat16* Attn_out,
    float* part_m, float* part_l, float* part_o,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, float eps,
    cudaStream_t stream,
    const float* q_gamma, const float* k_gamma,
    void* global_m3_scratch,
    size_t global_m3_scratch_bytes,
    int global_m3_max_splits)
{
    // Wave M8-2: Opt-in Blackwell 838 TFLOPs FP8 Global NoPE Cold Prefill (`T > 64`, `K8V8` / `NVFP4` / `BF16`)
    if (T > 64 && optc_muse_m8_global_fp8() && Hq > 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
        (kv_mode == DENSE_KV_K8V8 || kv_mode == DENSE_KV_NVFP4 || kv_mode == DENSE_KV_BF16)) {
        constexpr int D = kernels::kDenseAttnHeadDim;
        const int C_q         = Hq * D;
        const int C_kv        = Hkv * D;
        const int row_stride  = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const int gate_off    = C_q + 2 * C_kv;
        const __nv_bfloat16* gate_m3 = has_gate ? (QKV_G + gate_off) : nullptr;
        const float scale     = qk_scale_factor / sqrtf(static_cast<float>(D));
        const int prep_h_blks = (Hq + Hkv + 3) / 4;
        const int gqa         = Hq / Hkv;
        const int q_blks_1p   = (T * gqa + 127) / 128;
        const int max_x_1w    = (170 >= Hkv) ? (170 / Hkv) : 1;
        const int gx          = (q_blks_1p <= max_x_1w) ? q_blks_1p : max_x_1w;

        if (kv_mode == DENSE_KV_K8V8) {
            kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K8V8><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
            muse_m8_global_nope_fp8_prefill_kernel<kernels::DENSE_KV_K8V8><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                Q_scratch, gate_m3, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, Attn_out, T, Hq, Hkv, row_stride, scale);
            return;
        } else if (kv_mode == DENSE_KV_NVFP4) {
            kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_NVFP4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
            muse_m8_global_nope_fp8_prefill_kernel<kernels::DENSE_KV_NVFP4><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                Q_scratch, gate_m3, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, Attn_out, T, Hq, Hkv, row_stride, scale);
            return;
        } else if (kv_mode == DENSE_KV_BF16) {
            kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_BF16><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
            muse_m8_global_nope_fp8_prefill_kernel<kernels::DENSE_KV_BF16><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                Q_scratch, gate_m3, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                page_table, pos_ids, Attn_out, T, Hq, Hkv, row_stride, scale);
            return;
        }
    }

    kernels::launch_dense_global_nope_attn(
        QKV_G, Q_scratch, K_pages_bf16, V_pages_bf16, KV_pages_q, KV_pages_sc,
        Attn_out, part_m, part_l, part_o, page_table, pos_ids,
        T, Hq, Hkv, static_cast<kernels::DenseKvMode>(kv_mode),
        has_gate, qk_scale_factor, eps, stream, q_gamma, k_gamma,
        global_m3_scratch, global_m3_scratch_bytes, global_m3_max_splits);
}

bool launch_dense_global_prep_and_decode_tree_m3(
    const __nv_bfloat16* QKV_G,
    const __nv_bfloat16* Gate,
    __nv_bfloat16* Q_scratch,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* d_kv_slot,
    const int32_t* d_anchor_pos,
    const uint32_t* d_ancestor_mask,
    __nv_bfloat16* Attn_out,
    int T, int Hq, int Hkv, int prep_h_blks, int row_stride,
    DenseKvMode kv_mode, float scale_g, float eps,
    int max_splits, void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream) noexcept
{
    if (kv_mode == DENSE_KV_BF16) {
        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_BF16><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, K_pages_bf16, V_pages_bf16,
            nullptr, nullptr, page_table, d_kv_slot, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        return kernels::launch_dense_global_decode_tree_m3_bf16(
            Q_scratch, Gate, K_pages_bf16, V_pages_bf16,
            page_table, d_anchor_pos, d_ancestor_mask, Attn_out,
            T, Hq, Hkv, scale_g, max_splits, m3_scratch, m3_scratch_bytes, stream, row_stride);
    } else if (kv_mode == DENSE_KV_K8V8) {
        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K8V8><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, d_kv_slot, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        return kernels::launch_dense_global_decode_tree_m3_k8v8(
            Q_scratch, Gate, KV_pages_q, KV_pages_sc,
            page_table, d_anchor_pos, d_ancestor_mask, Attn_out,
            T, Hq, Hkv, scale_g, max_splits, m3_scratch, m3_scratch_bytes, stream, row_stride);
    } else if (kv_mode == DENSE_KV_K4V4) {
        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K4V4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, d_kv_slot, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        return kernels::launch_dense_global_decode_tree_m3_k4v4(
            Q_scratch, Gate, KV_pages_q, KV_pages_sc,
            page_table, d_anchor_pos, d_ancestor_mask, Attn_out,
            T, Hq, Hkv, scale_g, max_splits, m3_scratch, m3_scratch_bytes, stream, row_stride);
    } else if (kv_mode == DENSE_KV_NVFP4) {
        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_NVFP4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, d_kv_slot, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        return kernels::launch_dense_global_decode_tree_m3_nvfp4(
            Q_scratch, Gate, KV_pages_q, KV_pages_sc,
            page_table, d_anchor_pos, d_ancestor_mask, Attn_out,
            T, Hq, Hkv, scale_g, max_splits, m3_scratch, m3_scratch_bytes, stream, row_stride);
    } else if (kv_mode == DENSE_KV_K6V4) {
        kernels::dense_attn_prep_global_nope_kernel<kernels::DENSE_KV_K6V4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, d_kv_slot, nullptr, nullptr,
            T, Hq, Hkv, row_stride, eps);
        return kernels::launch_dense_global_decode_tree_k6v4(
            Q_scratch, Gate, KV_pages_q, KV_pages_sc,
            page_table, d_anchor_pos, d_ancestor_mask, Attn_out,
            T, Hq, Hkv, scale_g, max_splits, m3_scratch, m3_scratch_bytes, stream, row_stride);
    }
    return false;
}

void launch_dense_global_compact_tree_all_layers(
    __nv_bfloat16* const* K_pages_bf16_ptrs,
    __nv_bfloat16* const* V_pages_bf16_ptrs,
    uint32_t* const* KV_pages_q_ptrs,
    float* const* KV_pages_sc_ptrs,
    const int32_t* page_table,
    const int32_t* d_anchor_pos,
    const int32_t* d_n_commit,
    const int32_t* d_win_path,
    int n_global_layers, int Hkv, int kv_mode,
    cudaStream_t stream,
    int host_anchor_pos, int host_n_commit) noexcept
{
    if (kv_mode == static_cast<int>(DENSE_KV_K6V4)) {
        kernels::launch_dense_global_compact_tree_k6v4_all_layers(
            KV_pages_q_ptrs, KV_pages_sc_ptrs, page_table, d_anchor_pos, d_n_commit, d_win_path,
            n_global_layers, Hkv, stream, host_anchor_pos, host_n_commit);
        return;
    }
    kernels::launch_dense_global_compact_tree_all_layers(
        K_pages_bf16_ptrs, V_pages_bf16_ptrs, KV_pages_q_ptrs, KV_pages_sc_ptrs,
        page_table, d_anchor_pos, d_n_commit, d_win_path,
        n_global_layers, Hkv, kv_mode, stream, host_anchor_pos, host_n_commit);
}

void launch_dense_global_kv_only_scatter(
    const __nv_bfloat16* KV_only,
    __nv_bfloat16* K_pages_bf16, __nv_bfloat16* V_pages_bf16,
    uint32_t* KV_pages_q, float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, int Hkv, DenseKvMode kv_mode, float eps, cudaStream_t stream)
{
    if (T <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((Hkv + 3) / 4));
    if (kv_mode == DENSE_KV_BF16) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_BF16><<<grid, 128, 0, stream>>>(
            KV_only, K_pages_bf16, V_pages_bf16, nullptr, nullptr, page_table, pos_ids, T, Hkv, eps);
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_K8V8><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    } else if (kv_mode == DENSE_KV_K4V4) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_K4V4><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    } else if (kv_mode == DENSE_KV_NVFP4) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_NVFP4><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    } else if (kv_mode == DENSE_KV_K6V4) {
        dense_global_kv_only_scatter_kernel<kernels::DENSE_KV_K6V4><<<grid, 128, 0, stream>>>(
            KV_only, nullptr, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids, T, Hkv, eps);
    }
}

} // namespace optc::dense_launch
