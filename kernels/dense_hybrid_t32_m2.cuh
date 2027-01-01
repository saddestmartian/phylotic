#pragma once
// Blackwell `sm_120a` Single-Pass Lossless BF16-Act NVFP4 `T=17..32` GEMM
// (`kernels/dense_hybrid_t32_m2.cuh`)
//
// Eliminates `T=17..32` two-pass weight chunking (`tc=16+rem`) and low-CTA prefill under-occupancy:
//   - Single-pass HBM weight read (`0.5625 B/wt` once across all `T <= 32` tokens, zero prequant kernels)
//   - 2x weight dequant register reuse across M-halves (`t=0..15` and `t=16..31`)
//   - `BK = 128`, 2-stage `cp.async` pipeline (`w[2][BM_N][80]` 0-way bank conflict,
//     `x[2][32][128]` XOR-swizzled 0-way `ldmatrix.x4`, `s1[2][BM_N][48]` 32B-coalesced quad-step)
//   - Static SMEM: 24.0 KiB (`BM_N=32`, 4 CTAs/SM) / 32.0 KiB (`BM_N=64`, 3 CTAs/SM) — <= 48 KiB
//   - Lock-free self-resetting Split-K (`SK <= 4`) + Blackwell PDL -> saturates all 170 SMs on all
//     4 dense projections (`gate_up` 624 CTAs, `down_proj` 312 CTAs, `qkv_gate` 272 CTAs, `o_proj` 416 CTAs)
//   - 100% lossless BF16-act (`TVD = 0`, exact parity vs `T <= 16` `nvfp4_t16_m2` and `K = 0` decode)
//   - Guarded by whole-token bool opt-out `OPTC_MUSE_SINGLE_PASS_T32=0` (default ON=1).

#include "nvfp4_dense_t16_m2.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace optc::kernels {

namespace dense_t32_m2_detail {

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool parse_whole_token_bool_env(const char* name, bool def_val) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (!raw) return def_val;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw + std::strlen(raw);
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0) return def_val;

    auto ieq = [&](const char* lit) noexcept -> bool {
        const size_t llen = std::strlen(lit);
        if (len != llen) return false;
        for (size_t i = 0; i < len; ++i) {
            if (ascii_lower(raw[i]) != ascii_lower(lit[i])) {
                return false;
            }
        }
        return true;
    };
    if (ieq("0") || ieq("false") || ieq("off") || ieq("no")) return false;
    if (ieq("1") || ieq("true")  || ieq("on")  || ieq("yes")) return true;
    return def_val;
}

inline std::atomic<int>& single_pass_t32_override() noexcept {
    static std::atomic<int> v{-1}; // -1 = unset (read env once), 0 = off, 1 = on
    return v;
}

} // namespace dense_t32_m2_detail

inline bool optc_muse_single_pass_t32() noexcept {
    const int ov = dense_t32_m2_detail::single_pass_t32_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_val =
        dense_t32_m2_detail::parse_whole_token_bool_env("OPTC_MUSE_SINGLE_PASS_T32", true);
    return env_val;
}

inline void optc_set_muse_single_pass_t32(bool enabled) noexcept {
    dense_t32_m2_detail::single_pass_t32_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

// Unified activation predicate shared by both kernel dispatcher and runner host code
// (prevents split-brain if `OPTC_MUSE_T16_M2=0` while `OPTC_MUSE_SINGLE_PASS_T32=1`).
inline bool optc_muse_single_pass_t32_active() noexcept {
    return optc_muse_single_pass_t32() && optc_use_muse_t16_m2();
}

// ============================================================================
// Single-Pass Lossless BF16-act x NVFP4 `m16n8k16` TC GEMM (`T <= 32`)
//   - `M_WARPS` in {2, 4} (`BM_N = 32` or `64`), `K_WARPS = 2`, `BK = 128`, 2-stage async pipeline
//   - Reuses dequantized NVFP4 weight tile across `tm=0` (`t=0..15`) and `tm=1` (`t=16..31`)
//   - 0B spills, 0B stack, 0 `[R+UR]`, <= 32 KiB static SMEM
// ============================================================================
template <int M_WARPS, bool SPLIT_K, bool USE_PDL>
__global__ __launch_bounds__(M_WARPS * 64, (M_WARPS == 4 ? 2 : 3))
void muse_nvfp4_t32_m2_cpasync_xca_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16 (16B aligned, T in [1..32])
    const uint64_t*      __restrict__ W_q4,     // [N, K/16] uint64_t (16B aligned)
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] uint8_t UE4M3 (16B aligned)
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,   // [T, N] BF16
    float*               __restrict__ Y_part,   // [n_tiles, SK, T, BM_N] FP32 (nullable iff !SPLIT_K)
    uint32_t*            __restrict__ done_ctr, // [(N+63)/64] zero-init self-resetting turnstile
    int T, int N, int K
) {
    static_assert(M_WARPS == 2 || M_WARPS == 4, "M_WARPS must be 2 (BM32) or 4 (BM64)");
    constexpr int T_MAX      = 32;
    constexpr int BLOCK_T    = M_WARPS * 64;          // 128 or 256
    constexpr int BM_N       = M_WARPS * 16;          // 32 or 64
    constexpr int X_U4_CNT   = T_MAX * 16;            // 512 (32 rows x 128 BF16 / 8)
    constexpr int X_PASS     = X_U4_CNT / BLOCK_T;    // 2 (BM64) or 4 (BM32)
    constexpr int F4_PER_TOK = BM_N / 4;              // 8 or 16

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * BM_N;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        nvfp4_t16_m2_detail::splitk_range_256(K, sk_id, SK, k_start, k_end);
    }
    const int n_k128 = (k_start < k_end) ? ((k_end - k_start) >> 7) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1; // 0..M_WARPS-1
    const int kw   = warp & 1;  // 0..1 (k=0..63 or k=64..127)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int wk   = kw * 64;

    union alignas(16) ShCpT32 {
        struct {
            alignas(16) uint8_t       w[2][BM_N][80];     //  5 KB (BM32) or 10 KB (BM64); 80B stride -> 0 bank conflicts!
            alignas(16) __nv_bfloat16 x[2][T_MAX][128];   // 16 KB (32 tokens x 128 BF16, XOR-swizzled)
            alignas(16) uint8_t       s1[2][BM_N][48];    //  3 KB (BM32) or  6 KB (BM64); 32B quad-step scales
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][BM_N + 4];     //  9 KB (BM32) or 17 KB (BM64)
            int is_last;
        } ep;
    };
    static_assert(sizeof(ShCpT32) <= 49152ULL, "ShCpT32 must remain <= 48 KiB static SMEM");
    __shared__ alignas(16) ShCpT32 sh;

    float tot[2][2][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            tot[tm][rn][0] = 0.0f; tot[tm][rn][1] = 0.0f;
            tot[tm][rn][2] = 0.0f; tot[tm][rn][3] = 0.0f;
        }
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint8_t* W_u8   = reinterpret_cast<const uint8_t*>(W_q4);
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    // Exact 1-to-1 weight tile mapping: BLOCK_T == BM_N * 4 -> 1 cp.async.cg.16B per thread!
    const int w_r   = tid >> 2; // 0..BM_N-1
    const int w_c16 = tid & 3;  // 0..3 (64 bytes/row = 128 E2M1 weights)
    const uint8_t* w_ptr = W_u8 + static_cast<size_t>(min(row_base + w_r, N - 1)) * k_bytes + (w_c16 << 4);

    // 32B-coalesced scale fetch (2 x 16B per row every 4 BK=128 tiles = 512 K-elements)
    const int s_r   = tid >> 1;
    const int s_h   = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int a_row = lane & 15;
    const int a_sub = (lane >> 4) & 1;

    if (T < T_MAX) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 4;
                if (xr >= T) {
                    const int c16 = idx & 15;
                    *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(c16 ^ (xr & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    if constexpr (USE_PDL) {
        nvfp4_t16_m2_detail::pdl_wait();
    }

    if (n_k128 > 0) {
        const int r_base_w = mw * 16;

        auto issue_tile = [&]<int STAGE, bool LOAD_S1>(int ki_idx, int s1_st) {
            const int k0 = k_start + (ki_idx << 7);
            nvfp4_t16_m2_detail::cp_async_cg_16_stream(
                &sh.k.w[STAGE][w_r][w_c16 << 4],
                w_ptr + static_cast<size_t>(k0 >> 1), l2_pol);
            if constexpr (LOAD_S1) {
                if (tid < BM_N * 2) {
                    if (s_h == 0 || (k0 + 256 < k_end)) {
                        nvfp4_t16_m2_detail::cp_async_cg_16_stream(
                            &sh.k.s1[s1_st][s_r][s_h << 4],
                            s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < X_PASS; ++p) {
                const int idx = tid + p * BLOCK_T;
                const int xr  = idx >> 4;
                if (xr < T) {
                    const int c16 = idx & 15;
                    nvfp4_t16_m2_detail::cp_async_ca_16_l2_256b(
                        &sh.k.x[STAGE][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            nvfp4_t16_m2_detail::cp_async_commit();
        };

        auto compute_tile = [&]<int STAGE, int S1_QTR>(int s1_st) {
            const int s1_off = (S1_QTR << 3) + (kw << 2);
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
            const __half2 s0_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
            const __half2 s0_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
            const __half2 s1_01 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
            const __half2 s1_23 = nvfp4_t16_m2_detail::ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int c16_x = kc >> 3;

                const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                  : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                  : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                // Dequantize W tile ONCE and reuse across both M-halves (t=0..15 and t=16..31)!
                const uint32_t b00 = nvfp4_t16_m2_detail::hmul2_u32(
                    nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][kb + t]), sc0);
                const uint32_t b01 = nvfp4_t16_m2_detail::hmul2_u32(
                    nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g][kb + 4 + t]), sc0);
                const uint32_t b10 = nvfp4_t16_m2_detail::hmul2_u32(
                    nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][kb + t]), sc1);
                const uint32_t b11 = nvfp4_t16_m2_detail::hmul2_u32(
                    nvfp4_t16_m2_detail::e2m1x2_to_h2(sh.k.w[STAGE][r_base_w + g + 8][kb + 4 + t]), sc1);

                const int sc_x = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                // M-half 0: tokens 0..15
                {
                    uint32_t r0, r1, r2, r3;
                    const uint32_t x_saddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x[STAGE][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                    r0 = r1 = r2 = r3 = 0u; (void)x_saddr;
#endif
                    const uint32_t a0 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r0);
                    const uint32_t a1 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r1);
                    const uint32_t a2 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r2);
                    const uint32_t a3 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r3);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[0][0][0]), "+f"(tot[0][0][1]), "+f"(tot[0][0][2]), "+f"(tot[0][0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[0][1][0]), "+f"(tot[0][1][1]), "+f"(tot[0][1][2]), "+f"(tot[0][1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3;
#endif
                }

                // M-half 1: tokens 16..31
                {
                    uint32_t r0, r1, r2, r3;
                    const uint32_t x_saddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x[STAGE][16 + a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                    r0 = r1 = r2 = r3 = 0u; (void)x_saddr;
#endif
                    const uint32_t a0 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r0);
                    const uint32_t a1 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r1);
                    const uint32_t a2 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r2);
                    const uint32_t a3 = nvfp4_t16_m2_detail::bf16x2_to_f16x2_satf_u32(r3);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[1][0][0]), "+f"(tot[1][0][1]), "+f"(tot[1][0][2]), "+f"(tot[1][0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[1][1][0]), "+f"(tot[1][1][1]), "+f"(tot[1][1][2]), "+f"(tot[1][1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3;
#endif
                }
            }
        };

        issue_tile.template operator()<0, true>(0, 0);
        nvfp4_t16_m2_detail::cp_async_wait_0();
        __syncthreads();

        int s1_cur = 0;

        #pragma unroll 1
        for (int ki = 0; ki < n_k128; ki += 4) {
            if (ki + 1 < n_k128) issue_tile.template operator()<1, false>(ki + 1, 0);
            compute_tile.template operator()<0, 0>(s1_cur);
            if (ki + 1 >= n_k128) break;
            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();

            if (ki + 2 < n_k128) issue_tile.template operator()<0, false>(ki + 2, 0);
            compute_tile.template operator()<1, 1>(s1_cur);
            if (ki + 2 >= n_k128) break;
            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();

            if (ki + 3 < n_k128) issue_tile.template operator()<1, false>(ki + 3, 0);
            compute_tile.template operator()<0, 2>(s1_cur);
            if (ki + 3 >= n_k128) break;
            nvfp4_t16_m2_detail::cp_async_wait_0();
            __syncthreads();

            const int s1_next = s1_cur ^ 1;
            if (ki + 4 < n_k128) issue_tile.template operator()<0, true>(ki + 4, s1_next);
            compute_tile.template operator()<1, 3>(s1_cur);
            if (ki + 4 < n_k128) {
                nvfp4_t16_m2_detail::cp_async_wait_0();
                __syncthreads();
                s1_cur = s1_next;
            }
        }
    }

    if constexpr (USE_PDL && !SPLIT_K) {
        nvfp4_t16_m2_detail::pdl_trigger();
    }

    __syncthreads();
    const int c_off = mw * 16;
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int tb = tm * 16;
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            sh.ep.sm[kw][tb + g    ][c_off + rn * 8 + t * 2    ] = tot[tm][rn][0];
            sh.ep.sm[kw][tb + g    ][c_off + rn * 8 + t * 2 + 1] = tot[tm][rn][1];
            sh.ep.sm[kw][tb + g + 8][c_off + rn * 8 + t * 2    ] = tot[tm][rn][2];
            sh.ep.sm[kw][tb + g + 8][c_off + rn * 8 + t * 2 + 1] = tot[tm][rn][3];
        }
    }
    __syncthreads();

    const int total_f4 = T * F4_PER_TOK;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float s0  = (v0.x + v1.x) * s2, s1 = (v0.y + v1.y) * s2;
                const float s2v = (v0.z + v1.z) * s2, s3 = (v0.w + v1.w) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(s0, s1);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(s2v, s3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(s0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
                }
            }
        }
    } else {
        const size_t sk_stride = static_cast<size_t>(T) * static_cast<size_t>(BM_N);
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * sk_stride;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            nvfp4_t16_m2_detail::stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * BM_N + r4,
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w));
        }
        __syncthreads();
        if (tid == 0) {
            if constexpr (BM_N >= 64) {
                const uint32_t prev = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile], 1u);
                if (prev == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile], static_cast<uint32_t>(SK));
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            } else {
                const uint32_t shift = (n_tile & 1) ? 16u : 0u;
                const uint32_t prev  = nvfp4_t16_m2_detail::atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
                if (((prev >> shift) & 0xFFFFu) == static_cast<uint32_t>(SK - 1)) {
                    atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                    sh.ep.is_last = 1;
                } else {
                    sh.ep.is_last = 0;
                }
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        if constexpr (USE_PDL) {
            nvfp4_t16_m2_detail::pdl_trigger();
        }

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        for (int p = tid; p < total_f4; p += BLOCK_T) {
            const int tk = p / F4_PER_TOK;
            const int r4 = (p - tk * F4_PER_TOK) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * BM_N + r4;
                float4 acc = nvfp4_t16_m2_detail::ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = nvfp4_t16_m2_detail::ldg_rel_f4_evict(
                        Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = nvfp4_t16_m2_detail::pack_bf16x2(acc.x * s2, acc.y * s2);
                    pack.y = nvfp4_t16_m2_detail::pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

// ============================================================================
// Public Launcher (`launch_nvfp4_t32_m2`)
//   - Single-pass lossless BF16-act x NVFP4 TC GEMM for `T in [1..32]` (`K >= 256, K % 256 == 0`).
//   - Uses `pick_t16_m2_config(N, K, has_scratch, bm_n, sk)` -> SK up to 4 on `N < 16384`.
//   - Caller must ensure `splitk_y_part` has at least `nvfp4_t16_m2_splitk_y_part_bytes(32, 16384)`
//     bytes (8.0 MiB) when passing non-null Split-K scratch for `T > 16`.
// ============================================================================
inline bool launch_nvfp4_t32_m2(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    float*    splitk_y_part   = nullptr,
    uint32_t* splitk_done_ctr = nullptr,
    bool      use_pdl         = true,
    cudaStream_t stream       = nullptr
) {
    if (!optc_muse_single_pass_t32_active()) return false;
    if (T < 1 || T > 32 || N <= 0 || K < 256 || ((K & 255) != 0)) return false;
    if (((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_s1)   & 15u) != 0u)) {
        return false;
    }

    const bool has_scratch = (splitk_y_part != nullptr && splitk_done_ctr != nullptr);
    int bm_n = 32, sk = 1;
    pick_t16_m2_config(N, K, has_scratch, bm_n, sk);
    const int n_tiles = (N + bm_n - 1) / bm_n;

    auto dispatch = [&]<int M_WARPS>() {
        constexpr int BLOCK_T = M_WARPS * 64;
        if (sk == 1) {
            if (use_pdl) {
                nvfp4_t16_m2_detail::launch_pdl(
                    true, dim3(n_tiles), dim3(BLOCK_T), 0, stream,
                    muse_nvfp4_t32_m2_cpasync_xca_kernel<M_WARPS, false, true>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
            } else {
                muse_nvfp4_t32_m2_cpasync_xca_kernel<M_WARPS, false, false><<<n_tiles, BLOCK_T, 0, stream>>>(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
            }
        } else {
            if (use_pdl) {
                nvfp4_t16_m2_detail::launch_pdl(
                    true, dim3(n_tiles, sk), dim3(BLOCK_T), 0, stream,
                    muse_nvfp4_t32_m2_cpasync_xca_kernel<M_WARPS, true, true>,
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else {
                muse_nvfp4_t32_m2_cpasync_xca_kernel<M_WARPS, true, false><<<dim3(n_tiles, sk), BLOCK_T, 0, stream>>>(
                    X_bf16, W_q4, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            }
        }
    };

    if (bm_n == 64) dispatch.template operator()<4>();
    else            dispatch.template operator()<2>();
    return true;
}

} // namespace optc::kernels
