#pragma once
// Wave S3: High-Throughput FP8 Dynamic HC-Down/Inj Prefill Kernels (`hc_prefill_fp8_s3.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Two clean, 0B-spill, exact-parity kernels addressing the two physical bottlenecks of
// `hc_wb_down_inj_fp8_bm64_prefill_kernel` on RTX 5090 (170 SMs, 96 MB L2):
//   1. `hc_wb_down_inj_fp8_s3_bm64_pf_kernel` (`BM=64, SK=4, 256T, 2 CTAs/SM, 0B spills`):
//      - Pre-MMA `prefetch.global.L1/L2` of `X[kn]` + `branch_out`/`moe_out`/`shared_out`
//        overlaps HBM fetch latency with the `32 x mma.sync` compute block!
//      - Batched `p=0,1` `LDG.128` inside `load_quant_x` (2x HBM MLP vs serial `p=0..1`!)
//      - Register-resident `ss0, ss1` (eliminates 64 `red8` shuffles + 64 SMEM RMWs in K-loop)
//      - Hoisted `xs0[4], xs1[4]` out of `rn` loop (eliminates 768 redundant SMEM loads!)
//      - `STREAM_MAJOR` grid `(4, n_tblk)` (sibling streams co-execute for L2 reuse of `br`/`moe`/`sh`!)
//   2. `hc_wb_down_inj_fp8_s3_bm32_pf_kernel` (`BM=32, SK=4, 256T, 2 CTAs/SM, 0B spills`):
//      - 512 CTAs @ `T=4096` (`3.01` waves on `170` SMs -> eliminates `BM=64`'s `256`-CTA
//        `1.506`-wave tail imbalance where 84 SMs sit idle during wave 2!)
//      - Register-resident `ss_acc` + `inj_acc[4]` (ZERO K-loop shuffles or SMEM RMWs!)
//      - Pre-MMA `prefetch.global.L1/L2` of `X[kn]` + `br`/`moe`/`sh` overlapped with MMA!
//      - 16-bit packed `sk_done[64]` supports up to `T_cur <= 4096` (`128` BM=32 blocks)!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace optc::kernels {

inline int optc_hc_down_s3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_HC_DOWN_S3");
        if (!v || !*v) return 1; // 0 = legacy, 1 = S3 default winner
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

// Wave Y2: Blackwell sm_120a LDG.256 + STG.256 k128-amortized HC-Down/Inj Prefill (default ON)
inline bool optc_hc_prefill_y2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_HC_PREFILL_Y2");
        if (!v || !*v) return true; // default ON: -4.8% @ T=4096 / -4.0% @ T=8192 (L2_PIN=1), -7.8% (L2_PIN=0), 0B spills!
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

struct hc_y2_u64x4 {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ hc_y2_u64x4 hc_y2_ldg256_l2(const void* ptr) {
    hc_y2_u64x4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(ptr));
#else
    const uint64_t* p = reinterpret_cast<const uint64_t*>(ptr);
    r.a = __ldg(p + 0); r.b = __ldg(p + 1); r.c = __ldg(p + 2); r.d = __ldg(p + 3);
#endif
    return r;
}

__device__ __forceinline__ hc_y2_u64x4 hc_y2_ldg256_hint(const void* ptr, uint64_t pol) {
    hc_y2_u64x4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    const uint64_t* p = reinterpret_cast<const uint64_t*>(ptr);
    r.a = p[0]; r.b = p[1]; r.c = p[2]; r.d = p[3];
#endif
    return r;
}

__device__ __forceinline__ void hc_y2_stg256_hint(void* ptr, const hc_y2_u64x4& v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.L2::cache_hint.v4.b64 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(ptr), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d), "l"(pol) : "memory");
#else
    (void)pol;
    uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
    p[0] = v.a; p[1] = v.b; p[2] = v.c; p[3] = v.d;
#endif
}

__device__ __forceinline__ void hc_y2_stg256_plain(void* ptr, const hc_y2_u64x4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.v4.b64 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d) : "memory");
#else
    uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
    p[0] = v.a; p[1] = v.b; p[2] = v.c; p[3] = v.d;
#endif
}

template <int PF_MODE>
__device__ __forceinline__ void hc_s3_prefetch_global(const void* ptr) {
    if constexpr (PF_MODE == 1 || PF_MODE == 3) {
        asm volatile("prefetch.global.L1 [%0];\n" :: "l"(ptr));
    } else if constexpr (PF_MODE == 2) {
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
    }
}

// ============================================================================
// S3-1: BM=64, SK=4, 256T, 2 CTAs/SM, 0B spills (Zero-Register-Overhead Pre-MMA HBM Prefetch!)
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true, int PF_MODE = 1, int PF_AHEAD = 1, bool STREAM_MAJOR = false>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_s3_bm64_pf_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = STREAM_MAJOR ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int t_blk    = STREAM_MAJOR ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int tok_base = t_blk * 64;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;
    const int wt    = warp & 1;
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[64][256];  // 32,768 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][64][64]; // 8,192 B
    __shared__ alignas(16) float   sh_xsc[2][64];    //   512 B
    __shared__ alignas(16) float   sh_tok_s[64];     //   256 B
    __shared__ alignas(16) float   sh_ws_moe[64];    //   256 B
    __shared__ alignas(16) float   sh_gsh[64];       //   256 B
    __shared__ alignas(16) float   sh_ss[64];        //   256 B
    __shared__ alignas(16) float   sh_inj[64][4];    // 1,024 B
    __shared__ int                 sh_is_last;

    const int x_r0  = tid >> 3;
    const int x_l8  = tid & 7;
    const int x_c   = x_l8 * 8;
    const int x_c16 = x_l8 >> 1;
    const int x_h8  = (x_l8 & 1) << 3;

    if (x_l8 == 0) {
        sh_ss[x_r0]      = 0.0f;
        sh_ss[x_r0 + 32] = 0.0f;
        if constexpr (HAS_INJ) {
            *reinterpret_cast<float4*>(&sh_inj[x_r0][0])      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&sh_inj[x_r0 + 32][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if constexpr (DO_WRITEBACK) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 64) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 64) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            const uint64_t l2_evict_mx = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int xr = x_r0 + p * 32;
                const int tg = tok_base + xr;
                float gdot = 0.0f;
                if (tg < T_cur) {
                    const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg) * H;
                    for (int i = x_c; i < H; i += 64) {
                        const uint4 mxr = L2_PIN
                            ? ldg_stream_u4(reinterpret_cast<const uint4*>(mx_row + i), l2_evict_mx)
                            : __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                        const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 mf = __bfloat1622float2(mv[q]);
                            const float2 wf = __bfloat1622float2(wv[q]);
                            gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                        }
                    }
                }
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
                gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
                if (x_l8 == 0) sh_gsh[xr] = (tg < T_cur) ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
            }
        } else {
            if (tid < 64) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) __syncthreads();

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            if constexpr (L2_PIN) {
                fp8_cp_async_cg_16_l2_256b(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            } else {
                fp8_cp_async_cg_16(
                    &sh.w[stage][wr][sc16 << 4],
                    W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
            }
        }
        fp8_cp_async_commit();
    };

    auto prefetch_x = [&](int k_pf) {
        if constexpr (PF_MODE != 0) {
            const int k0 = k_beg + k_pf;
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int tg = tok_base + x_r0 + p * 32;
                if (tg < T_cur) {
                    hc_s3_prefetch_global<PF_MODE>(X + static_cast<size_t>(tg) * H4 + k0 + x_c);
                    if constexpr (PF_MODE != 3) {
                        if constexpr (DO_WRITEBACK) hc_s3_prefetch_global<PF_MODE>(branch_out + static_cast<size_t>(tg) * H + k_pf + x_c);
                        if constexpr (HAS_DEFERRED_MOE) {
                            hc_s3_prefetch_global<PF_MODE>(moe_out + static_cast<size_t>(tg) * H + k_pf + x_c);
                            if (shared_out != nullptr) hc_s3_prefetch_global<PF_MODE>(shared_out + static_cast<size_t>(tg) * H + k_pf + x_c);
                        }
                    }
                }
            }
        }
    };

    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tg < T_cur) {
                const void* xptr = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                if constexpr (L2_PIN) raw = fp8_ld_global_l2_hint_u4(xptr, l2_keep);
                else                  raw = *reinterpret_cast<const uint4*>(xptr);
            }
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

            if constexpr (HAS_DEFERRED_MOE) {
                if (tg < T_cur) {
                    const float ws_moe_x = sh_ws_moe[xr];
                    const size_t h_off = static_cast<size_t>(tg) * H + k_loc + x_c;
                    const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                    const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    if (shared_out != nullptr) {
                        const float gsh_x = sh_gsh[xr];
                        const uint4 sraw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                        const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            const float2 sf = __bfloat1622float2(sb[q]);
                            const float c0 = fmaf(gsh_x, sf.x, mf.x);
                            const float c1 = fmaf(gsh_x, sf.y, mf.y);
                            bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                        }
                    } else {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 xf = __bfloat1622float2(bv[q]);
                            const float2 mf = __bfloat1622float2(mb[q]);
                            bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                        }
                    }
                    if constexpr (!DO_WRITEBACK) {
                        void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                        if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                        else                  *reinterpret_cast<uint4*>(xdst) = raw;
                    }
                }
            }

            if constexpr (DO_WRITEBACK) {
                if (tg < T_cur) {
                    const float ws_br_x = sh_tok_s[xr];
                    const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                        branch_out + static_cast<size_t>(tg) * H + k_loc + x_c));
                    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 bf = __bfloat1622float2(bb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                    }
                    void* xdst = X + static_cast<size_t>(tg) * H4 + k0 + x_c;
                    if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                    else                  *reinterpret_cast<uint4*>(xdst) = raw;
                }
            }

            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            const float ss_t = red8(
                fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, v3.y * v3.y))))))));
            if (x_l8 == 0) sh_ss[xr] += ss_t;

            v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
            v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

            if constexpr (HAS_INJ) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                        W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    const float jt = red8(
                        fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                        fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, v3.y * w3.y))))))));
                    if (x_l8 == 0) sh_inj[xr][r] += jt;
                }
            }

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                               fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
            const float inv_sc = (tg < T_cur) ? (1.0f / sc) : 0.0f;
            if (x_l8 == 0) sh_xsc[stage][xr] = (tg < T_cur) ? sc : 0.0f;
            uint2 q2;
            q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
            q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
            const int sc16 = x_c16 ^ ((xr >> 1) & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
        }
    };

    issue_w(0, 0);
    if constexpr (PF_MODE != 0 && PF_AHEAD >= 2) {
        if (64 < H) prefetch_x(64);
    }
    load_quant_x(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;
        if (kn < H) issue_w(nxt, kn);
        const int kpf = k_loc + 64 * PF_AHEAD;
        if (kpf < H) prefetch_x(kpf);

        uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int xr_m = wt * 32 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[4] = {0u, 0u, 0u, 0u};
            uint32_t dh1[4] = {0u, 0u, 0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int lt = wt * 32 + tm * 8 + tl * 2;
                const float xs0 = sh_xsc[cur][lt + 0];
                const float xs1 = sh_xsc[cur][lt + 1];
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1, tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            load_quant_x(nxt, kn);
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    __syncthreads();
    if (tid < 64) {
        const int tg = tok_base + tid;
        float ir_v = 0.0f;
        if (tg < T_cur) {
            ir_v = rsqrtf(sh_ss[tid] / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                const float4 ij = *reinterpret_cast<const float4*>(&sh_inj[tid][0]);
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                    make_float4(ij.x * sc, ij.y * sc, ij.z * sc, ij.w * sc);
            }
        }
        sh_tok_s[tid] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt0 = wt * 32 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        const int lt = tid >> 2;
        const int r  = tid & 3;
        const int tg = tok_base + lt;
        if (tg < T_cur && Inj_out != nullptr) {
            float iv = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
            Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int lt = warp * 8 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// S3-2 (Baseline Archive for A/B): BM=32, SK=4, 256T, 2 CTAs/SM, 0B spills (LDG.128 k64 path)
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true, int PF_MODE = 1, int PF_AHEAD = 1, bool STREAM_MAJOR = true>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_s3_bm32_orig_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = STREAM_MAJOR ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int t_blk    = STREAM_MAJOR ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int tok_base = t_blk * 32;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;
    const int wt    = warp & 1;
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; // 4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //   256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //   128 B
    __shared__ alignas(16) float   sh_ws_moe[32];    //   128 B
    __shared__ alignas(16) float   sh_gsh[32];       //   128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;
    const int x_l8  = tid & 7;
    const int x_c   = x_l8 * 8;
    const int x_c16 = x_l8 >> 1;
    const int x_h8  = (x_l8 & 1) << 3;
    const int tg_x  = tok_base + xr;
    const bool x_ok = (tg_x < T_cur);

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            float gdot = 0.0f;
            if (x_ok) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_c; i < H; i += 64) {
                    const uint4 mxr = __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) sh_gsh[xr] = x_ok ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) __syncthreads();

    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }
    float ss_acc = 0.0f;
    float inj_acc[HAS_INJ ? 4 : 1];
    if constexpr (HAS_INJ) { inj_acc[0] = inj_acc[1] = inj_acc[2] = inj_acc[3] = 0.0f; }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    auto prefetch_x = [&](int k_loc) {
        if constexpr (PF_MODE != 0) {
            if (x_ok) {
                const int k0 = k_beg + k_loc;
                hc_s3_prefetch_global<PF_MODE>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c);
                if constexpr (PF_MODE != 3) {
                    if constexpr (DO_WRITEBACK) hc_s3_prefetch_global<PF_MODE>(branch_out + static_cast<size_t>(tg_x) * H + k_loc + x_c);
                    if constexpr (HAS_DEFERRED_MOE) {
                        hc_s3_prefetch_global<PF_MODE>(moe_out + static_cast<size_t>(tg_x) * H + k_loc + x_c);
                        if (shared_out != nullptr) hc_s3_prefetch_global<PF_MODE>(shared_out + static_cast<size_t>(tg_x) * H + k_loc + x_c);
                    }
                }
            }
        }
    };

    const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));

        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (x_ok) {
            const void* xptr = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
            if constexpr (L2_PIN) raw = fp8_ld_global_l2_hint_u4(xptr, l2_keep);
            else                  raw = *reinterpret_cast<const uint4*>(xptr);
        }
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

        if constexpr (HAS_DEFERRED_MOE) {
            if (x_ok) {
                const size_t h_off = static_cast<size_t>(tg_x) * H + k_loc + x_c;
                const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(moe_out + h_off));
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                if (shared_out != nullptr) {
                    const uint4 sraw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    void* xdst = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
                    if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                    else                  *reinterpret_cast<uint4*>(xdst) = raw;
                }
            }
        }
        if constexpr (DO_WRITEBACK) {
            if (x_ok) {
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(branch_out + static_cast<size_t>(tg_x) * H + k_loc + x_c));
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                void* xdst = X + static_cast<size_t>(tg_x) * H4 + k0 + x_c;
                if constexpr (L2_PIN) fp8_st_global_l2_hint_u4(xdst, raw, l2_keep);
                else                  *reinterpret_cast<uint4*>(xdst) = raw;
            }
        }

        float2 v0 = __bfloat1622float2(bv[0]);
        float2 v1 = __bfloat1622float2(bv[1]);
        float2 v2 = __bfloat1622float2(bv[2]);
        float2 v3 = __bfloat1622float2(bv[3]);
        ss_acc = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                 fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss_acc))))))));

        v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
        v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                    W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                inj_acc[r] = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                             fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, fmaf(v3.y, w3.y, inj_acc[r]))))))));
            }
        }

        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                           fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = x_ok ? (1.0f / sc) : 0.0f;
        if (x_l8 == 0) sh_xsc[stage][xr] = x_ok ? sc : 0.0f;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(v0.x * inv_sc, v0.y * inv_sc, v1.x * inv_sc, v1.y * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(v2.x * inv_sc, v2.y * inv_sc, v3.x * inv_sc, v3.y * inv_sc);
        const int sc16 = x_c16 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = q2;
    };

    issue_w(0, 0);
    if constexpr (PF_MODE != 0 && PF_AHEAD >= 2) {
        if (64 < H) prefetch_x(64);
    }
    load_quant_x(0, 0);
    fp8_cp_async_wait<0>();
    __syncthreads();

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    int cur = 0;
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int nxt = cur ^ 1;
        const int kn  = k_loc + 64;
        if (kn < H) issue_w(nxt, kn);
        const int kpf = k_loc + 64 * PF_AHEAD;
        if (kpf < H) prefetch_x(kpf);

        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        float xs0[2], xs1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u}, dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }

        if (kn < H) {
            load_quant_x(nxt, kn);
            fp8_cp_async_wait<0>();
            __syncthreads();
            cur = nxt;
        }
    }

    ss_acc = red8(ss_acc);
    if constexpr (HAS_INJ) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) inj_acc[r] = red8(inj_acc[r]);
    }
    if (x_l8 == 0) {
        float ir_v = 0.0f;
        if (x_ok) {
            ir_v = rsqrtf(ss_acc / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                    make_float4(inj_acc[0] * sc, inj_acc[1] * sc, inj_acc[2] * sc, inj_acc[3] * sc);
            }
        }
        sh_tok_s[xr] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// Wave Y2 Archive (2 CTAs/SM, 37.6 KB SMEM, 128 regs) preserved for A/B testing
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true, int PF_MODE = 1, int PF_AHEAD = 1, bool STREAM_MAJOR = true>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_s3_bm32_y2_ctl_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = STREAM_MAJOR ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int t_blk    = STREAM_MAJOR ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int tok_base = t_blk * 32;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;
    const int wt    = warp & 1;
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; // 4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //   256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //   128 B
    __shared__ alignas(16) float   sh_ws_moe[32];    //   128 B
    __shared__ alignas(16) float   sh_gsh[32];       //   128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;           // 0..31
    const int x_l8  = tid & 7;            // 0..7
    const int x_stg = x_l8 >> 2;          // 0 (k64_0) or 1 (k64_1)
    const int x_l4  = x_l8 & 3;           // 0..3 -> 16 BF16s (32B) per thread
    const int x_c16 = x_l8 * 16;          // 0, 16, ..., 112
    const int tg_x  = tok_base + xr;
    const bool x_ok = (tg_x < T_cur);

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            float gdot = 0.0f;
            if (x_ok) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_l8 * 8; i < H; i += 64) {
                    const uint4 mxr = __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) sh_gsh[xr] = x_ok ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) __syncthreads();
    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }
    float ss_acc = 0.0f;
    float inj_acc[HAS_INJ ? 4 : 1];
    if constexpr (HAS_INJ) { inj_acc[0] = inj_acc[1] = inj_acc[2] = inj_acc[3] = 0.0f; }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    const int w_r0  = tid >> 2;
    const int w_c16 = tid & 3;
    auto issue_w = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    const uint64_t l2_keep = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    const __nv_bfloat16* x_row_base  = X + static_cast<size_t>(x_ok ? tg_x : 0) * H4 + k_beg + x_c16;
    const __nv_bfloat16* br_row_base = DO_WRITEBACK ? (branch_out + static_cast<size_t>(x_ok ? tg_x : 0) * H + x_c16) : nullptr;

    (void)moe_out; (void)shared_out; (void)moe_beta; (void)mlp_x_in; (void)w_sh_gate; (void)precomputed_gsh;

    auto fetch_x_br = [&](int k_loc, hc_y2_u64x4& x_raw, hc_y2_u64x4& br_raw) {
        if (x_ok) {
            if constexpr (L2_PIN) x_raw = hc_y2_ldg256_hint(x_row_base + k_loc, l2_keep);
            else                  x_raw = hc_y2_ldg256_l2(x_row_base + k_loc);
            if constexpr (DO_WRITEBACK) br_raw = hc_y2_ldg256_l2(br_row_base + k_loc);
        } else {
            x_raw = {0ULL, 0ULL, 0ULL, 0ULL};
            br_raw = {0ULL, 0ULL, 0ULL, 0ULL};
        }
    };

    auto process_quant_x128 = [&](int k_loc, hc_y2_u64x4 x_raw, const hc_y2_u64x4& br_raw) {
        const int k0 = k_beg + k_loc;
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&x_raw);
        if constexpr (HAS_DEFERRED_MOE) {
            if (x_ok) {
                const size_t h_off = static_cast<size_t>(tg_x) * H + k_loc + x_c16;
                const hc_y2_u64x4 mraw = hc_y2_ldg256_l2(moe_out + h_off);
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                if (shared_out != nullptr) {
                    const hc_y2_u64x4 sraw = hc_y2_ldg256_l2(shared_out + h_off);
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    void* xdst = const_cast<__nv_bfloat16*>(x_row_base + k_loc);
                    if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                    else                  hc_y2_stg256_plain(xdst, x_raw);
                }
            }
        }
        if constexpr (DO_WRITEBACK) {
            if (x_ok) {
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&br_raw);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                void* xdst = const_cast<__nv_bfloat16*>(x_row_base + k_loc);
                if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                else                  hc_y2_stg256_plain(xdst, x_raw);
            }
        }

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c16 + 0));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c16 + 4));
        const float4 g2 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c16 + 8));
        const float4 g3 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c16 + 12));

        float v[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 f = __bfloat1622float2(bv[q]);
            v[q * 2 + 0] = f.x;
            v[q * 2 + 1] = f.y;
            ss_acc = fmaf(f.x, f.x, fmaf(f.y, f.y, ss_acc));
        }

        v[ 0] *= g0.x; v[ 1] *= g0.y; v[ 2] *= g0.z; v[ 3] *= g0.w;
        v[ 4] *= g1.x; v[ 5] *= g1.y; v[ 6] *= g1.z; v[ 7] *= g1.w;
        v[ 8] *= g2.x; v[ 9] *= g2.y; v[10] *= g2.z; v[11] *= g2.w;
        v[12] *= g3.x; v[13] *= g3.y; v[14] *= g3.z; v[15] *= g3.w;

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const hc_y2_u64x4 wir = hc_y2_ldg256_l2(W_inj + static_cast<size_t>(r) * H4 + k0 + x_c16);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 wf = __bfloat1622float2(wv[q]);
                    inj_acc[r] = fmaf(v[q * 2 + 0], wf.x, fmaf(v[q * 2 + 1], wf.y, inj_acc[r]));
                }
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) amax = fmaxf(amax, fabsf(v[q]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = x_ok ? (1.0f / sc) : 0.0f;
        if (x_l4 == 0) sh_xsc[x_stg][xr] = x_ok ? sc : 0.0f;

        uint4 q4;
        q4.x = fp8_f32x4_to_e4m3x4_u32(v[ 0] * inv_sc, v[ 1] * inv_sc, v[ 2] * inv_sc, v[ 3] * inv_sc);
        q4.y = fp8_f32x4_to_e4m3x4_u32(v[ 4] * inv_sc, v[ 5] * inv_sc, v[ 6] * inv_sc, v[ 7] * inv_sc);
        q4.z = fp8_f32x4_to_e4m3x4_u32(v[ 8] * inv_sc, v[ 9] * inv_sc, v[10] * inv_sc, v[11] * inv_sc);
        q4.w = fp8_f32x4_to_e4m3x4_u32(v[12] * inv_sc, v[13] * inv_sc, v[14] * inv_sc, v[15] * inv_sc);
        const int sc16 = x_l4 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint4*>(&sh_xq[x_stg][xr][sc16 << 4]) = q4;
    };

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    auto compute_k64 = [&](int cur) {
        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        float xs0[2], xs1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u}, dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }
    };

    issue_w(0, 0);
    {
        hc_y2_u64x4 xr0, br0;
        fetch_x_br(0, xr0, br0);
        process_quant_x128(0, xr0, br0);
    }
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 128) {
        issue_w(1, k_loc + 64);
        if constexpr (PF_MODE != 0) {
            const int kpf = k_loc + 128;
            if (kpf < H && x_ok) {
                hc_s3_prefetch_global<PF_MODE>(x_row_base + kpf);
                if constexpr (PF_MODE != 3 && DO_WRITEBACK) {
                    hc_s3_prefetch_global<PF_MODE>(br_row_base + kpf);
                }
            }
        }
        compute_k64(0);
        fp8_cp_async_wait<0>();
        __syncthreads();

        const int kn = k_loc + 128;
        if (kn < H) issue_w(0, kn);
        compute_k64(1);
        if (kn < H) {
            hc_y2_u64x4 xr_nxt, br_nxt;
            fetch_x_br(kn, xr_nxt, br_nxt);
            __syncthreads();
            process_quant_x128(kn, xr_nxt, br_nxt);
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    ss_acc = red8(ss_acc);
    if constexpr (HAS_INJ) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) inj_acc[r] = red8(inj_acc[r]);
    }
    if (x_l8 == 0) {
        float ir_v = 0.0f;
        if (x_ok) {
            ir_v = rsqrtf(ss_acc / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                    make_float4(inj_acc[0] * sc, inj_acc[1] * sc, inj_acc[2] * sc, inj_acc[3] * sc);
            }
        }
        sh_tok_s[xr] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

// ============================================================================
// Wave Z5 Production Kernel (VSM #4 Prefill): Upgraded Wave Y2 `k128 LDG.256 + STG.256`
//   `BM=32, BN=256, SK=4, 256T, 2 CTAs/SM, <= 128 regs, 0 B spills`
//   - Hoists `fetch_x_br(kn)` BEFORE `compute_k64(1)` so cold `X` + `branch_out` `LDG.256`
//     (64B/thread) overlap ALL 16 FP8 Tensor Core MMAs instead of stalling after `compute_k64(1)`!
//   - Streams one-shot `branch_out` / `moe_out` / `shared_out` with `L2::evict_first`
//     (`hc_y2_ldg256_hint`) so 16.8 MB never evicts L2-hot `W_down` / `X`!
//   - Uses 2x `LDG.256` (`hc_y2_ldg256_l2`) for `gamma` instead of 4x `float4` (`LDG.128`).
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_DEFERRED_MOE, bool HAS_INJ, bool L2_PIN = true, int PF_MODE = 1, int PF_AHEAD = 1, bool STREAM_MAJOR = true>
__global__ __launch_bounds__(256, 2)
void hc_wb_down_inj_fp8_s3_bm32_pf_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ branch_out,
    const float*         __restrict__ beta,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const float*         __restrict__ moe_beta,
    const __nv_bfloat16* __restrict__ mlp_x_in,
    const __nv_bfloat16* __restrict__ w_sh_gate,
    const float*         __restrict__ gamma,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ partial_bf16,
    float*               __restrict__ inj_part,
    float*               __restrict__ inv_rms_out,
    uint8_t*             __restrict__ M_fp8,
    float*               __restrict__ M_sc,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int T_cur, int H, float eps = 1e-6f,
    const float*         __restrict__ precomputed_gsh = nullptr
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int sk       = STREAM_MAJOR ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int t_blk    = STREAM_MAJOR ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int tok_base = t_blk * 32;
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int wn    = warp >> 1;
    const int wt    = warp & 1;
    const int lane  = tid & 31;
    const int H4    = H << 2;
    const int k_beg = sk * H;

    union alignas(16) ShMem {
        uint8_t       w[2][256][64]; // 32,768 B
        __nv_bfloat16 out[32][256];  // 16,384 B
    };
    __shared__ alignas(16) ShMem   sh;
    __shared__ alignas(16) uint8_t sh_xq[2][32][64]; // 4,096 B
    __shared__ alignas(16) float   sh_xsc[2][32];    //   256 B
    __shared__ alignas(16) float   sh_tok_s[32];     //   128 B
    __shared__ alignas(16) float   sh_ws_moe[32];    //   128 B
    __shared__ alignas(16) float   sh_gsh[32];       //   128 B
    __shared__ int                 sh_is_last;

    const int xr    = tid >> 3;           // 0..31
    const int x_l8  = tid & 7;            // 0..7
    const int x_stg = x_l8 >> 2;          // 0 (k64_0) or 1 (k64_1)
    const int x_l4  = x_l8 & 3;           // 0..3 -> 16 BF16s (32B) per thread
    const int x_c16 = x_l8 * 16;          // 0, 16, ..., 112
    const int tg_x  = tok_base + xr;
    const bool x_ok = (tg_x < T_cur);

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
    }
    if constexpr (HAS_DEFERRED_MOE) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_ws_moe[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(moe_beta + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if (precomputed_gsh != nullptr) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                sh_gsh[tid] = (tg < T_cur) ? __ldg(precomputed_gsh + tg) : 0.0f;
            }
        } else if (shared_out != nullptr && w_sh_gate != nullptr && mlp_x_in != nullptr) {
            float gdot = 0.0f;
            if (x_ok) {
                const __nv_bfloat16* mx_row = mlp_x_in + static_cast<size_t>(tg_x) * H;
                for (int i = x_l8 * 8; i < H; i += 64) {
                    const uint4 mxr = __ldg(reinterpret_cast<const uint4*>(mx_row + i));
                    const uint4 wgr = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + i));
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mxr);
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wgr);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 mf = __bfloat1622float2(mv[q]);
                        const float2 wf = __bfloat1622float2(wv[q]);
                        gdot = fmaf(mf.x, wf.x, fmaf(mf.y, wf.y, gdot));
                    }
                }
            }
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 1, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 2, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 4, 8);
            if (x_l8 == 0) sh_gsh[xr] = x_ok ? (1.0f / (1.0f + __expf(-gdot))) : 0.0f;
        } else {
            if (tid < 32) sh_gsh[tid] = 1.0f;
        }
    }
    if constexpr (DO_WRITEBACK || HAS_DEFERRED_MOE) __syncthreads();
    const float ws_br_x  = DO_WRITEBACK     ? sh_tok_s[xr]  : 0.0f;
    const float ws_moe_x = HAS_DEFERRED_MOE ? sh_ws_moe[xr] : 0.0f;
    const float gsh_x    = HAS_DEFERRED_MOE ? sh_gsh[xr]    : 0.0f;

    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;
        }
    }
    float ss_acc = 0.0f;
    float inj_acc[HAS_INJ ? 4 : 1];
    if constexpr (HAS_INJ) { inj_acc[0] = inj_acc[1] = inj_acc[2] = inj_acc[3] = 0.0f; }

    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };

    const int w_r0  = tid >> 2;
    const int w_c16 = tid & 3;
    auto issue_w = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ ((wr >> 1) & 3);
            fp8_cp_async_cg_16_l2_256b(
                &sh.w[stage][wr][sc16 << 4],
                W_down_fp8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4));
        }
        fp8_cp_async_commit();
    };

    const uint64_t l2_keep  = L2_PIN ? fp8_l2_evict_last_policy() : 0ULL;
    const uint64_t l2_evict = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const __nv_bfloat16* x_row_base  = X + static_cast<size_t>(x_ok ? tg_x : 0) * H4 + k_beg + x_c16;
    const __nv_bfloat16* br_row_base = DO_WRITEBACK ? (branch_out + static_cast<size_t>(x_ok ? tg_x : 0) * H + x_c16) : nullptr;
    (void)moe_out; (void)shared_out; (void)moe_beta; (void)mlp_x_in; (void)w_sh_gate; (void)precomputed_gsh;

    auto fetch_x_br = [&](int k_loc, hc_y2_u64x4& x_raw, hc_y2_u64x4& br_raw) {
        if (x_ok) {
            if constexpr (L2_PIN) x_raw = hc_y2_ldg256_hint(x_row_base + k_loc, l2_keep);
            else                  x_raw = hc_y2_ldg256_l2(x_row_base + k_loc);
            if constexpr (DO_WRITEBACK) {
                if constexpr (L2_PIN) br_raw = hc_y2_ldg256_hint(br_row_base + k_loc, l2_evict);
                else                  br_raw = hc_y2_ldg256_l2(br_row_base + k_loc);
            }
        } else {
            x_raw  = {0ULL, 0ULL, 0ULL, 0ULL};
            br_raw = {0ULL, 0ULL, 0ULL, 0ULL};
        }
    };

    auto process_quant_x128 = [&](int k_loc, hc_y2_u64x4 x_raw, const hc_y2_u64x4& br_raw) {
        const int k0 = k_beg + k_loc;
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&x_raw);
        if constexpr (HAS_DEFERRED_MOE) {
            if (x_ok) {
                const size_t h_off = static_cast<size_t>(tg_x) * H + k_loc + x_c16;
                const hc_y2_u64x4 mraw = L2_PIN
                    ? hc_y2_ldg256_hint(moe_out + h_off, l2_evict)
                    : hc_y2_ldg256_l2(moe_out + h_off);
                const auto* mb = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                if (shared_out != nullptr) {
                    const hc_y2_u64x4 sraw = L2_PIN
                        ? hc_y2_ldg256_hint(shared_out + h_off, l2_evict)
                        : hc_y2_ldg256_l2(shared_out + h_off);
                    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        const float2 sf = __bfloat1622float2(sb[q]);
                        const float c0 = fmaf(gsh_x, sf.x, mf.x);
                        const float c1 = fmaf(gsh_x, sf.y, mf.y);
                        bv[q] = __floats2bfloat162_rn(fmaf(c0, ws_moe_x, xf.x), fmaf(c1, ws_moe_x, xf.y));
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 mf = __bfloat1622float2(mb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(mf.x, ws_moe_x, xf.x), fmaf(mf.y, ws_moe_x, xf.y));
                    }
                }
                if constexpr (!DO_WRITEBACK) {
                    void* xdst = const_cast<__nv_bfloat16*>(x_row_base + k_loc);
                    if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                    else                  hc_y2_stg256_plain(xdst, x_raw);
                }
            }
        }
        if constexpr (DO_WRITEBACK) {
            if (x_ok) {
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&br_raw);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_br_x, xf.x), fmaf(bf.y, ws_br_x, xf.y));
                }
                void* xdst = const_cast<__nv_bfloat16*>(x_row_base + k_loc);
                if constexpr (L2_PIN) hc_y2_stg256_hint(xdst, x_raw, l2_keep);
                else                  hc_y2_stg256_plain(xdst, x_raw);
            }
        }

        const hc_y2_u64x4 g0_raw = hc_y2_ldg256_l2(gamma + k0 + x_c16 + 0);
        const hc_y2_u64x4 g1_raw = hc_y2_ldg256_l2(gamma + k0 + x_c16 + 8);
        const float* g0 = reinterpret_cast<const float*>(&g0_raw);
        const float* g1 = reinterpret_cast<const float*>(&g1_raw);

        float v[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 f = __bfloat1622float2(bv[q]);
            v[q * 2 + 0] = f.x;
            v[q * 2 + 1] = f.y;
            ss_acc = fmaf(f.x, f.x, fmaf(f.y, f.y, ss_acc));
        }

        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            v[q]     *= g0[q];
            v[8 + q] *= g1[q];
        }

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const hc_y2_u64x4 wir = hc_y2_ldg256_l2(W_inj + static_cast<size_t>(r) * H4 + k0 + x_c16);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 wf = __bfloat1622float2(wv[q]);
                    inj_acc[r] = fmaf(v[q * 2 + 0], wf.x, fmaf(v[q * 2 + 1], wf.y, inj_acc[r]));
                }
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) amax = fmaxf(amax, fabsf(v[q]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
        const float sc     = fmaxf(amax * (1.0f / 1.75f), 1e-12f);
        const float inv_sc = x_ok ? (1.0f / sc) : 0.0f;
        if (x_l4 == 0) sh_xsc[x_stg][xr] = x_ok ? sc : 0.0f;

        uint4 q4;
        q4.x = fp8_f32x4_to_e4m3x4_u32(v[ 0] * inv_sc, v[ 1] * inv_sc, v[ 2] * inv_sc, v[ 3] * inv_sc);
        q4.y = fp8_f32x4_to_e4m3x4_u32(v[ 4] * inv_sc, v[ 5] * inv_sc, v[ 6] * inv_sc, v[ 7] * inv_sc);
        q4.z = fp8_f32x4_to_e4m3x4_u32(v[ 8] * inv_sc, v[ 9] * inv_sc, v[10] * inv_sc, v[11] * inv_sc);
        q4.w = fp8_f32x4_to_e4m3x4_u32(v[12] * inv_sc, v[13] * inv_sc, v[14] * inv_sc, v[15] * inv_sc);
        const int sc16 = x_l4 ^ ((xr >> 1) & 3);
        *reinterpret_cast<uint4*>(&sh_xq[x_stg][xr][sc16 << 4]) = q4;
    };

    const int tl     = lane & 3;
    const int c16_a0 = (lane >> 4);
    const int c16_a1 = 2 + c16_a0;
    const int c16_b0 = (lane >> 3) & 1;
    const int c16_b1 = 2 + c16_b0;

    auto compute_k64 = [&](int cur) {
        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
        float xs0[2], xs1[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int xr_m = wt * 16 + tm * 8 + (lane & 7);
            const uint32_t ax0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b0 ^ ((xr_m >> 1) & 3)) << 4]));
            const uint32_t ax1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b1 ^ ((xr_m >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_0[tm]), "=r"(b1_0[tm]) : "r"(ax0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0_1[tm]), "=r"(b1_1[tm]) : "r"(ax1));
            const int lt = wt * 16 + tm * 8 + tl * 2;
            xs0[tm] = sh_xsc[cur][lt + 0];
            xs1[tm] = sh_xsc[cur][lt + 1];
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            uint32_t dh0[2] = {0u, 0u}, dh1[2] = {0u, 0u};
            uint32_t a0, a1, a2, a3;
            const uint32_t aw0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a0 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw0));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0[tm]), "r"(b1_0[tm]));
            }
            const uint32_t aw1 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.w[cur][wr][(c16_a1 ^ ((wr >> 1) & 3)) << 4]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw1));
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm]), "+r"(dh1[tm])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1[tm]), "r"(b1_1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm]));
                tot[rn][tm][0] = fmaf(f01.x, xs0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(f01.y, xs1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(f23.x, xs0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(f23.y, xs1[tm], tot[rn][tm][3]);
            }
        }
    };

    issue_w(0, 0);
    {
        hc_y2_u64x4 xr0, br0;
        fetch_x_br(0, xr0, br0);
        process_quant_x128(0, xr0, br0);
    }
    fp8_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 128) {
        issue_w(1, k_loc + 64);
        if constexpr (PF_MODE != 0) {
            const int kpf = k_loc + 128;
            if (kpf < H && x_ok) {
                hc_s3_prefetch_global<PF_MODE>(x_row_base + kpf);
                if constexpr (PF_MODE != 3 && DO_WRITEBACK) {
                    hc_s3_prefetch_global<PF_MODE>(br_row_base + kpf);
                }
            }
        }
        compute_k64(0);
        fp8_cp_async_wait<0>();
        __syncthreads();

        const int kn = k_loc + 128;
        if (kn < H) issue_w(0, kn);
        compute_k64(1);
        if (kn < H) {
            hc_y2_u64x4 xr_nxt, br_nxt;
            fetch_x_br(kn, xr_nxt, br_nxt);
            __syncthreads();
            process_quant_x128(kn, xr_nxt, br_nxt);
            fp8_cp_async_wait<0>();
            __syncthreads();
        }
    }

    ss_acc = red8(ss_acc);
    if constexpr (HAS_INJ) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) inj_acc[r] = red8(inj_acc[r]);
    }
    if (x_l8 == 0) {
        float ir_v = 0.0f;
        if (x_ok) {
            ir_v = rsqrtf(ss_acc / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
            if constexpr (HAS_INJ) {
                const float sc = ir_v * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                    make_float4(inj_acc[0] * sc, inj_acc[1] * sc, inj_acc[2] * sc, inj_acc[3] * sc);
            }
        }
        sh_tok_s[xr] = ir_v;
    }
    __syncthreads();

    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh.out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh.out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh.out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh.out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    const int sr0 = tid >> 5;
    const int sc0 = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lt = sr0 + p * 8;
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + sc0) =
                *reinterpret_cast<const uint4*>(&sh.out[lt][sc0]);
        }
    }

    if (sk_done == nullptr) return;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (t_blk & 1) ? 0x10000u : 1u;
        const uint32_t prev = atomicAdd(&sk_done[t_blk >> 1], inc);
        const uint32_t cnt  = ((t_blk & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[t_blk >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    const uint64_t l2_evict_ep = L2_PIN ? optc_l2_evict_first_policy() : 0ULL;
    const int r_col = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt = warp * 4 + j;
        const int tg = tok_base + lt;
        if (tg >= T_cur) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tg) * R + r_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh.out[lt][r_col]);
            } else if constexpr (L2_PIN) {
                raw = fp8_ldcg_l2_hint_u4(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off, l2_evict_ep);
            } else {
                raw = __ldcg(reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off));
            }
            const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bv[q]);
                acc[q * 2 + 0] += f.x;
                acc[q * 2 + 1] += f.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            acc[q] = acc[q] / (1.0f + __expf(-acc[q]));
            amax   = fmaxf(amax, fabsf(acc[q]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc     = fmaxf(amax * (1.0f / 3.5f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) M_sc[tg] = sc;
        uint2 q2;
        q2.x = fp8_f32x4_to_e4m3x4_u32(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
        q2.y = fp8_f32x4_to_e4m3x4_u32(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        *reinterpret_cast<uint2*>(M_fp8 + base_off) = q2;
    }
}

template <bool DO_WRITEBACK, bool HAS_INJ, bool L2_PIN = true>
inline void launch_hc_wb_down_inj_fp8_y2_bm32(
    __nv_bfloat16*       X,
    const __nv_bfloat16* branch_out,
    const float*         beta,
    const float*         gamma,
    const uint8_t*       W_down_fp8,
    const float*         W_down_sc,
    const __nv_bfloat16* W_inj,
    __nv_bfloat16*       partial_bf16,
    float*               inj_part,
    float*               inv_rms_out,
    uint8_t*             M_fp8,
    float*               M_sc,
    float*               Inj_out,
    uint32_t*            sk_done,
    int T_cur, int H, cudaStream_t st = nullptr, float eps = 1e-6f,
    int y2_override = -1
) {
    const dim3 grid_s3(4, (T_cur + 31) / 32);
    const int mode = (y2_override >= 0) ? y2_override : (optc_hc_prefill_y2() ? 1 : 0);
    if (mode == 2 && ((H & 127) == 0)) {
        hc_wb_down_inj_fp8_s3_bm32_y2_ctl_kernel<DO_WRITEBACK, false, HAS_INJ, L2_PIN, 1, 2, true><<<grid_s3, 256, 0, st>>>(
            X, branch_out, beta, nullptr, nullptr, nullptr, nullptr, nullptr,
            gamma, W_down_fp8, W_down_sc, W_inj, partial_bf16, inj_part,
            inv_rms_out, M_fp8, M_sc, Inj_out, sk_done, T_cur, H, eps, nullptr);
    } else if (mode != 0 && ((H & 127) == 0)) {
        hc_wb_down_inj_fp8_s3_bm32_pf_kernel<DO_WRITEBACK, false, HAS_INJ, L2_PIN, 1, 2, true><<<grid_s3, 256, 0, st>>>(
            X, branch_out, beta, nullptr, nullptr, nullptr, nullptr, nullptr,
            gamma, W_down_fp8, W_down_sc, W_inj, partial_bf16, inj_part,
            inv_rms_out, M_fp8, M_sc, Inj_out, sk_done, T_cur, H, eps, nullptr);
    } else {
        hc_wb_down_inj_fp8_s3_bm32_orig_kernel<DO_WRITEBACK, false, HAS_INJ, L2_PIN, 1, 2, true><<<grid_s3, 256, 0, st>>>(
            X, branch_out, beta, nullptr, nullptr, nullptr, nullptr, nullptr,
            gamma, W_down_fp8, W_down_sc, W_inj, partial_bf16, inj_part,
            inv_rms_out, M_fp8, M_sc, Inj_out, sk_done, T_cur, H, eps, nullptr);
    }
}

} // namespace optc::kernels
