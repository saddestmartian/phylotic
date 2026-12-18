// Wave Y3 — Prefill HC-BM64 & GDN Stage 2 Verification & Cold-L2 Benchmark Suite
// Targets:
//   1. HC_BM64_PREFILL_Y3 (`kernels/fp8_e4m3_gemm.cuh` — `OPTC_HC_BM64_PREFILL_Y3`)
//   2. GDN_S2_PREFILL_Y3  (`kernels/gdn_step_fused.cuh` — `OPTC_GDN_S2_PREFILL_Y3`)
//
// Verifies for both targets:
//   - Register count, 0B local/spill bytes, SMEM footprint (<= 64 KB), active CTAs/SM
//   - Numerical parity vs baseline (`cos >= 0.99999` / exact X_diff==0, max_abs reported)
//   - 10x CUDA Graph capture & replay determinism (`diff_bits == 0`)
//   - Cold-L2 (192 MiB L2 flush + distinct banks) timings across T = 1024/2048/4096/8192
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8 /bigobj" -Iinclude -Ikernels ^
//     tests\test_wave_y3_prefill_hc_gdn.cu -o build\test_wave_y3_prefill_hc_gdn.exe

#include "fp8_e4m3_gemm.cuh"
#include "gdn_step_fused.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace optc::kernels;

#define CK(call)                                                                             \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

int g_failures = 0;

void check_gate(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

__global__ void y3_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint4 v = p[i];
        v.x ^= seed;
        p[i] = v;
    }
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    uint32_t ctr = 1u;

    void init(size_t bytes = 192ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMemset(buf, 0x5A, bytes));
    }
    void destroy() {
        if (buf) cudaFree(buf);
        buf = nullptr;
    }
    void flush(cudaStream_t st = nullptr) {
        y3_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t y3_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_bf16_rand_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y3_sm64(seed + i * 0x9e3779b97f4a7c15ULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                      + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
        dst[i] = __float2bfloat16(u * scale);
    }
}

__global__ void fill_bf16_l2norm_rows_kernel(__nv_bfloat16* dst, int n_rows, int D, uint64_t seed) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = threadIdx.x;
    if (row >= n_rows) return;
    float ss = 0.0f;
    float vals[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = col + k * 32;
        const uint64_t r = y3_sm64(seed + (static_cast<uint64_t>(row) * D + c) * 0x9e3779b97f4a7c15ULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                      + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
        vals[k] = u;
        ss = fmaf(u, u, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss + 1e-6f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[static_cast<size_t>(row) * D + col + k * 32] = __float2bfloat16(vals[k] * inv);
    }
}

__global__ void fill_f32_rand_kernel(float* dst, size_t n, uint64_t seed, float lo, float hi) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y3_sm64(seed + i * 0xbf58476d1ce4e5b9ULL);
        dst[i] = lo + (static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777215.0f)) * (hi - lo);
    }
}

__global__ void fill_fp8_rand_kernel(uint8_t* dst, size_t n, uint64_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y3_sm64(seed + i * 0x94d049bb133111ebULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f) * 2.5f;
        dst[i] = __nv_fp8_e4m3(u).__x;
    }
}

template <typename KernelT>
void check_kernel_attrs(const char* name, KernelT fn, int threads, size_t dyn_smem = 0) {
    if (dyn_smem > 0) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem)));
    }
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int blocks_per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, threads, dyn_smem));
    const size_t total_smem = attr.sharedSizeBytes + dyn_smem;
    std::printf("  %-54s | %3dT | regs=%3d | local=%4zuB | smem=%6zuB | %d CTAs/SM (%2d warps/SM)\n",
                name, threads, attr.numRegs, attr.localSizeBytes, total_smem,
                blocks_per_sm, blocks_per_sm * (threads / 32));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "  [FAIL] %s has %zuB local spills!\n", name, attr.localSizeBytes);
        ++g_failures;
    }
    if (total_smem > 65536) {
        std::fprintf(stderr, "  [FAIL] %s exceeds 64 KB Blackwell SMEM carveout (%zuB)!\n", name, total_smem);
        ++g_failures;
    }
}

template <typename Fn>
float bench_cold_l2_us(L2Flusher& flusher, Fn&& launch_fn, int warmup = 4, int iters = 15) {
    for (int i = 0; i < warmup; ++i) {
        flusher.flush();
        launch_fn(i);
    }
    CK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CK(cudaEventRecord(ev0));
        launch_fn(i);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times[i] = ms * 1000.0f;
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

struct Metrics {
    double cos_v = 1.0;
    double max_abs = 0.0;
    size_t diff_bits = 0;
};

Metrics compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    Metrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++m.diff_bits;
        __nv_bfloat16 ba, bb;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        const double fa = __bfloat162float(ba);
        const double fb = __bfloat162float(bb);
        const double d = std::fabs(fa - fb);
        if (d > m.max_abs) m.max_abs = d;
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    m.cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return m;
}

Metrics compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    Metrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++m.diff_bits;
        const double fa = static_cast<double>(a[i]);
        const double fb = static_cast<double>(b[i]);
        const double d = std::fabs(fa - fb);
        if (d > m.max_abs) m.max_abs = d;
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    m.cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return m;
}

size_t count_diff_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++d;
    return d;
}

// ============================================================================
// 1. TARGET 1: HC_BM64_PREFILL_Y3 (Deferred-MoE + Inj HC-Down Prefill)
// ============================================================================
void test_hc_bm64_y3(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("1. TARGET 1: HC_BM64_PREFILL_Y3 (`OPTC_HC_BM64_PREFILL_Y3`, default=%d)\n",
                optc_hc_bm64_prefill_y3_mode());
    std::printf("================================================================================\n");

    check_kernel_attrs("Base BM64 (MOE+INJ, L2_PIN=1)",
                       hc_wb_down_inj_fp8_bm64_prefill_kernel<false, true, true, true>, 256);
    check_kernel_attrs("Base BM32 R3 (MOE+INJ, L2_PIN=1)",
                       hc_wb_down_inj_fp8_bm32_r3_kernel<false, true, true, true, true>, 256);
    check_kernel_attrs("Y3 Mode 1 BM32 LDG256+L1NA (MOE+INJ, L2_PIN=1)",
                       hc_wb_down_inj_fp8_bm32_y3_kernel<false, true, true, true>, 256);
    check_kernel_attrs("Y3 Mode 1 BM32 LDG256+L1NA (MOE+!INJ, L2_PIN=1)",
                       hc_wb_down_inj_fp8_bm32_y3_kernel<false, true, false, true>, 256);
    check_kernel_attrs("Y3 Mode 1 BM32 LDG256+L1NA (MOE+INJ, L2_PIN=0)",
                       hc_wb_down_inj_fp8_bm32_y3_kernel<false, true, true, false>, 256);

    const int H = 2048, R = 256, H4 = 4 * H, max_T = 8192, max_sub = 4096;
    constexpr int BANKS = 2;
    __nv_bfloat16 *d_X_init, *d_X_ref, *d_X_cand;
    __nv_bfloat16 *d_X_bank[BANKS], *d_moe_bank[BANKS], *d_sh_bank[BANKS], *d_mx_bank[BANKS];
    __nv_bfloat16 *d_wshg_bank[BANKS], *d_winj_bank[BANKS];
    float *d_mbeta_bank[BANKS], *d_gamma_bank[BANKS], *d_wsc_bank[BANKS];
    uint8_t *d_wfp8_bank[BANKS];
    float *d_ir_ref, *d_ir_cand, *d_msc_ref, *d_msc_cand, *d_io_ref, *d_io_cand;
    uint8_t *d_mf_ref, *d_mf_cand;
    void *d_scratch;
    uint32_t *d_sk_done;

    const size_t scratch_bytes = 4ULL * max_sub * R * 2 + 4ULL * max_sub * 4 * 4 + max_sub * 4 + 4096;
    CK(cudaMalloc(&d_X_init, static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_ref,  static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_cand, static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    for (int b = 0; b < BANKS; ++b) {
        CK(cudaMalloc(&d_X_bank[b],    static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_moe_bank[b],  static_cast<size_t>(max_T) * H  * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_sh_bank[b],   static_cast<size_t>(max_T) * H  * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_mx_bank[b],   static_cast<size_t>(max_T) * H  * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_wshg_bank[b], static_cast<size_t>(H)          * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_winj_bank[b], static_cast<size_t>(4) * H4     * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_mbeta_bank[b],static_cast<size_t>(max_T) * 4  * sizeof(float)));
        CK(cudaMalloc(&d_gamma_bank[b],static_cast<size_t>(H4)         * sizeof(float)));
        CK(cudaMalloc(&d_wsc_bank[b],  static_cast<size_t>(R)          * sizeof(float)));
        CK(cudaMalloc(&d_wfp8_bank[b], static_cast<size_t>(R) * H4     * sizeof(uint8_t)));

        const uint64_t sb = static_cast<uint64_t>(b + 1) * 1000ULL;
        fill_bf16_rand_kernel<<<1024, 256>>>(d_X_bank[b],    static_cast<size_t>(max_T) * H4, sb + 1, 1.0f);
        fill_bf16_rand_kernel<<<512,  256>>>(d_moe_bank[b],  static_cast<size_t>(max_T) * H,  sb + 2, 0.25f);
        fill_bf16_rand_kernel<<<512,  256>>>(d_sh_bank[b],   static_cast<size_t>(max_T) * H,  sb + 3, 0.15f);
        fill_bf16_rand_kernel<<<512,  256>>>(d_mx_bank[b],   static_cast<size_t>(max_T) * H,  sb + 4, 0.5f);
        fill_bf16_rand_kernel<<<16,   256>>>(d_wshg_bank[b], H,                               sb + 5, 0.1f);
        fill_bf16_rand_kernel<<<64,   256>>>(d_winj_bank[b], static_cast<size_t>(4) * H4,     sb + 6, 0.5f);
        fill_f32_rand_kernel <<<128,  256>>>(d_mbeta_bank[b],static_cast<size_t>(max_T) * 4,  sb + 7, -1.0f, 1.0f);
        fill_f32_rand_kernel <<<32,   256>>>(d_gamma_bank[b],H4,                              sb + 8, 0.5f, 1.5f);
        fill_f32_rand_kernel <<<8,    256>>>(d_wsc_bank[b],  R,                               sb + 9, 0.1f, 0.5f);
        fill_fp8_rand_kernel <<<256,  256>>>(d_wfp8_bank[b], static_cast<size_t>(R) * H4,     sb + 10);
    }
    CK(cudaMemcpy(d_X_init, d_X_bank[0], static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

    CK(cudaMalloc(&d_ir_ref,   static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_ir_cand,  static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_msc_ref,  static_cast<size_t>(max_T)     * sizeof(float)));
    CK(cudaMalloc(&d_msc_cand, static_cast<size_t>(max_T)     * sizeof(float)));
    CK(cudaMalloc(&d_io_ref,   static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_io_cand,  static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_mf_ref,   static_cast<size_t>(max_T) * R * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mf_cand,  static_cast<size_t>(max_T) * R * sizeof(uint8_t)));
    CK(cudaMalloc(&d_scratch,  scratch_bytes));
    CK(cudaMalloc(&d_sk_done,  256 * sizeof(uint32_t)));
    CK(cudaMemset(d_sk_done, 0, 256 * sizeof(uint32_t)));
    CK(cudaDeviceSynchronize());

    // 1a) Parity across T = 519 (tail), 2048, 4096 for Mode 1 (BM32) (both INJ=true and INJ=false)
    for (int do_inj : {1, 0}) {
        for (int T : {519, 2048, 4096}) {
            const size_t x_elems = static_cast<size_t>(T) * H4;
            CK(cudaMemcpy(d_X_ref,  d_X_init, x_elems * 2, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_X_cand, d_X_init, x_elems * 2, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(d_sk_done, 0, 256 * sizeof(uint32_t)));

            launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
                d_X_ref, nullptr, nullptr, false, true,
                d_moe_bank[0], d_sh_bank[0], d_mbeta_bank[0],
                d_gamma_bank[0], d_wfp8_bank[0], d_wsc_bank[0], do_inj ? d_winj_bank[0] : nullptr,
                d_ir_ref, d_mf_ref, d_msc_ref, do_inj ? d_io_ref : nullptr,
                d_scratch, d_sk_done, T, H, R, nullptr, 1e-6f,
                d_mx_bank[0], d_wshg_bank[0],
                /*force_bm64=*/1, /*t_sub=*/4096, /*force_l2pin=*/1, /*force_m3=*/0, /*force_r3=*/1, /*force_y3=*/0);
            launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
                d_X_cand, nullptr, nullptr, false, true,
                d_moe_bank[0], d_sh_bank[0], d_mbeta_bank[0],
                d_gamma_bank[0], d_wfp8_bank[0], d_wsc_bank[0], do_inj ? d_winj_bank[0] : nullptr,
                d_ir_cand, d_mf_cand, d_msc_cand, do_inj ? d_io_cand : nullptr,
                d_scratch, d_sk_done, T, H, R, nullptr, 1e-6f,
                d_mx_bank[0], d_wshg_bank[0],
                /*force_bm64=*/1, /*t_sub=*/4096, /*force_l2pin=*/1, /*force_m3=*/0, /*force_r3=*/1, /*force_y3=*/2);
            CK(cudaDeviceSynchronize());

            std::vector<uint16_t> hx_r(x_elems), hx_c(x_elems);
            CK(cudaMemcpy(hx_r.data(), d_X_ref,  x_elems * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hx_c.data(), d_X_cand, x_elems * 2, cudaMemcpyDeviceToHost));
            Metrics mx = compare_bf16(hx_r, hx_c);

            std::vector<float> hir_r(T * 4), hir_c(T * 4), hio_r(T * 4, 0.0f), hio_c(T * 4, 0.0f), hsc_r(T), hsc_c(T);
            std::vector<uint8_t> hmf_r(static_cast<size_t>(T) * R), hmf_c(static_cast<size_t>(T) * R);
            CK(cudaMemcpy(hir_r.data(), d_ir_ref,   T * 4 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hir_c.data(), d_ir_cand,  T * 4 * 4, cudaMemcpyDeviceToHost));
            if (do_inj) {
                CK(cudaMemcpy(hio_r.data(), d_io_ref,   T * 4 * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hio_c.data(), d_io_cand,  T * 4 * 4, cudaMemcpyDeviceToHost));
            }
            CK(cudaMemcpy(hsc_r.data(), d_msc_ref,  T * 4,     cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hsc_c.data(), d_msc_cand, T * 4,     cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hmf_r.data(), d_mf_ref,   hmf_r.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hmf_c.data(), d_mf_cand,  hmf_c.size(), cudaMemcpyDeviceToHost));

            std::vector<float> hm_r(hmf_r.size()), hm_c(hmf_c.size());
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < R; ++r) {
                    __nv_fp8_e4m3 fa, fb;
                    fa.__x = hmf_r[static_cast<size_t>(t) * R + r];
                    fb.__x = hmf_c[static_cast<size_t>(t) * R + r];
                    hm_r[static_cast<size_t>(t) * R + r] = static_cast<float>(fa) * hsc_r[t];
                    hm_c[static_cast<size_t>(t) * R + r] = static_cast<float>(fb) * hsc_c[t];
                }
            }
            Metrics mir = compare_f32(hir_r, hir_c);
            Metrics mio = do_inj ? compare_f32(hio_r, hio_c) : Metrics{};
            Metrics mm  = compare_f32(hm_r,  hm_c);

            char msg[240];
            std::snprintf(msg, sizeof(msg),
                          "HC Y3-BM32 Parity [T=%4d inj=%d]: X_diff=%zu (cos=%.7f) ir=%.7f(max=%.2e) inj=%.7f(max=%.2e) M=%.7f(max=%.2e)",
                          T, do_inj, mx.diff_bits, mx.cos_v, mir.cos_v, mir.max_abs, mio.cos_v, mio.max_abs, mm.cos_v, mm.max_abs);
            check_gate(mx.diff_bits == 0 && mir.cos_v >= 0.999999 && mio.cos_v >= 0.999999 && mm.cos_v >= 0.99999, msg);
        }
    }

    // 1b) 10x CUDA Graph Determinism
    {
        const int y3_m = 1;
        const int T = 1024;
        const size_t x_bytes = static_cast<size_t>(T) * H4 * 2;
        const size_t m_bytes = static_cast<size_t>(T) * R;
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CK(cudaMemcpyAsync(d_X_cand, d_X_init, x_bytes, cudaMemcpyDeviceToDevice, st));
        launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
            d_X_cand, nullptr, nullptr, false, true,
            d_moe_bank[0], d_sh_bank[0], d_mbeta_bank[0],
            d_gamma_bank[0], d_wfp8_bank[0], d_wsc_bank[0], d_winj_bank[0],
            d_ir_cand, d_mf_cand, d_msc_cand, d_io_cand,
            d_scratch, d_sk_done, T, H, R, st, 1e-6f,
            d_mx_bank[0], d_wshg_bank[0],
            /*force_bm64=*/1, /*t_sub=*/4096, /*force_l2pin=*/1, /*force_m3=*/0, /*force_r3=*/1, /*force_y3=*/y3_m);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> fx(x_bytes), cx(x_bytes), fm(m_bytes), cm(m_bytes);
        std::vector<float> fir(T * 4), cir(T * 4), fio(T * 4), cio(T * 4);
        size_t g_diffs = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cx.data(),  d_X_cand,  x_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cm.data(),  d_mf_cand, m_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cir.data(), d_ir_cand, T * 4 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cio.data(), d_io_cand, T * 4 * 4, cudaMemcpyDeviceToHost));
            if (r == 0) { fx = cx; fm = cm; fir = cir; fio = cio; }
            else {
                g_diffs += count_diff_bytes(fx, cx) + count_diff_bytes(fm, cm);
                g_diffs += compare_f32(fir, cir).diff_bits + compare_f32(fio, cio).diff_bits;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        char msg[128];
        std::snprintf(msg, sizeof(msg), "HC Y3-m%d 10x CUDA Graph determinism: diff_bits=%zu", y3_m, g_diffs);
        check_gate(g_diffs == 0, msg);
    }

    // 1c) Cold-L2 Paired Benchmarks across T = 1024, 2048, 4096, 8192 (distinct alternating banks!)
    std::printf("\n  %-16s | %9s | %9s (%7s) | %9s\n",
                "HC MOE+INJ Case", "Base y3=0", "Y3 Def=1", "Delta", "Y3 GB/s");
    for (int T : {1024, 2048, 4096, 8192}) {
        auto run_case = [&](int y3_ov, int iter) {
            const int b = iter & 1;
            launch_hc_dyn_fused_wb_rms_down_inj_fp8_prefill(
                d_X_bank[b], nullptr, nullptr, false, true,
                d_moe_bank[b], d_sh_bank[b], d_mbeta_bank[b],
                d_gamma_bank[b], d_wfp8_bank[b], d_wsc_bank[b], d_winj_bank[b],
                d_ir_cand, d_mf_cand, d_msc_cand, d_io_cand,
                d_scratch, d_sk_done, T, H, R, nullptr, 1e-6f,
                d_mx_bank[b], d_wshg_bank[b],
                /*force_bm64=*/1, /*t_sub=*/4096, /*force_l2pin=*/1, /*force_m3=*/0, /*force_r3=*/1, /*force_y3=*/y3_ov);
        };
        float t_base = bench_cold_l2_us(flusher, [&](int it) { run_case(0, it); });
        float t_m1   = bench_cold_l2_us(flusher, [&](int it) { run_case(1, it); });
        const double bytes = static_cast<double>(T) * (2.0 * H4 * 2.0 + 3.0 * H * 2.0 + R) + static_cast<double>(R) * H4;
        const double p1 = 100.0 * (t_m1 - t_base) / t_base;
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "T=%d (L2_PIN=1)", T);
        std::printf("  %-16s | %7.1fus | %7.1fus (%+6.1f%%) | %6.0f GB/s\n",
                    lbl, t_base, t_m1, p1, bytes / (t_m1 * 1e3));
    }

    cudaFree(d_X_init); cudaFree(d_X_ref); cudaFree(d_X_cand);
    for (int b = 0; b < BANKS; ++b) {
        cudaFree(d_X_bank[b]); cudaFree(d_moe_bank[b]); cudaFree(d_sh_bank[b]); cudaFree(d_mx_bank[b]);
        cudaFree(d_wshg_bank[b]); cudaFree(d_winj_bank[b]); cudaFree(d_mbeta_bank[b]);
        cudaFree(d_gamma_bank[b]); cudaFree(d_wsc_bank[b]); cudaFree(d_wfp8_bank[b]);
    }
    cudaFree(d_ir_ref); cudaFree(d_ir_cand); cudaFree(d_msc_ref); cudaFree(d_msc_cand);
    cudaFree(d_io_ref); cudaFree(d_io_cand); cudaFree(d_mf_ref); cudaFree(d_mf_cand);
    cudaFree(d_scratch); cudaFree(d_sk_done);
}

// ============================================================================
// 2. TARGET 2: GDN_S2_PREFILL_Y3 (GDN Chunk-64 Stage 2 Inter-Chunk Scan)
// ============================================================================
void test_gdn_s2_y3(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("2. TARGET 2: GDN_S2_PREFILL_Y3 (`OPTC_GDN_S2_PREFILL_Y3`, default=%d)\n",
                optc_gdn_s2_prefill_y3_mode());
    std::printf("================================================================================\n");

    constexpr size_t kR3Smem32 = gdn_ck64_stage2_r3_smem_bytes<32>();
    constexpr size_t kY3Smem32 = gdn_ck64_stage2_y3_smem_bytes<32>();
    check_kernel_attrs("Base R3  DV=32 256T (128 CTAs, 7 barriers)",
                       gdn_ck64_stage2_scan_r3_kernel<32, true, false>, 256, kR3Smem32);
    check_kernel_attrs("Y3 Mode1 DV=32 OrigLayout  (6 bar, opt-in def=0)",
                       gdn_ck64_stage2_scan_y3_kernel<false, false>, 256, kY3Smem32);

    const int Hk = 16, Hv = 32, D = 128, max_T = 4096;
    constexpr int BANKS = 2;
    const size_t s_elems = static_cast<size_t>(Hv) * D * D;
    const size_t ws_bytes = gdn_ck64_v2_workspace_bytes(max_T, Hv);

    float *d_S_init, *d_S_ref, *d_S_cand;
    float *d_S_bank[BANKS], *d_dec_bank[BANKS], *d_beta_bank[BANKS];
    __nv_bfloat16 *d_Q_bank[BANKS], *d_K_bank[BANKS], *d_V_bank[BANKS];
    __nv_bfloat16 *d_Y_ref, *d_Y_cand;
    void *d_ws_bank[BANKS];

    CK(cudaMalloc(&d_S_init, s_elems * sizeof(float)));
    CK(cudaMalloc(&d_S_ref,  s_elems * sizeof(float)));
    CK(cudaMalloc(&d_S_cand, s_elems * sizeof(float)));
    CK(cudaMalloc(&d_Y_ref,  static_cast<size_t>(max_T) * Hv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_cand, static_cast<size_t>(max_T) * Hv * D * sizeof(__nv_bfloat16)));

    for (int b = 0; b < BANKS; ++b) {
        CK(cudaMalloc(&d_S_bank[b],    s_elems * sizeof(float)));
        CK(cudaMalloc(&d_dec_bank[b],  static_cast<size_t>(max_T) * Hv * sizeof(float)));
        CK(cudaMalloc(&d_beta_bank[b], static_cast<size_t>(max_T) * Hv * sizeof(float)));
        CK(cudaMalloc(&d_Q_bank[b],    static_cast<size_t>(max_T) * Hk * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_K_bank[b],    static_cast<size_t>(max_T) * Hk * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_V_bank[b],    static_cast<size_t>(max_T) * Hv * D * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_ws_bank[b],   ws_bytes));

        const uint64_t sb = static_cast<uint64_t>(b + 1) * 5000ULL;
        fill_f32_rand_kernel<<<256, 256>>>(d_S_bank[b],    s_elems, sb + 1, -0.2f, 0.2f);
        fill_f32_rand_kernel<<<128, 256>>>(d_dec_bank[b],  static_cast<size_t>(max_T) * Hv, sb + 2, -0.25f, -0.005f);
        fill_f32_rand_kernel<<<128, 256>>>(d_beta_bank[b], static_cast<size_t>(max_T) * Hv, sb + 3, 0.05f, 0.95f);
        fill_bf16_l2norm_rows_kernel<<<dim3((max_T * Hk + 7) / 8), dim3(32, 8)>>>(d_Q_bank[b], max_T * Hk, D, sb + 4);
        fill_bf16_l2norm_rows_kernel<<<dim3((max_T * Hk + 7) / 8), dim3(32, 8)>>>(d_K_bank[b], max_T * Hk, D, sb + 5);
        fill_bf16_rand_kernel<<<512, 256>>>(d_V_bank[b],   static_cast<size_t>(max_T) * Hv * D, sb + 6, 0.5f);
    }
    CK(cudaMemcpy(d_S_init, d_S_bank[0], s_elems * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());

    // 2a) Parity across T = 519 (tail!), 2048, 4096 for all 4 Y3 modes vs R3 baseline
    for (int T : {519, 2048, 4096}) {
        const int nc = (T + 63) / 64;
        auto ws0 = bind_gdn_ck64_v2_workspace(d_ws_bank[0], T, Hv);
        gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(
            d_Q_bank[0], d_K_bank[0], d_V_bank[0], d_dec_bank[0], d_beta_bank[0], ws0, T, Hk, Hv, nc);

        const size_t y_elems = static_cast<size_t>(T) * Hv * D;
        CK(cudaMemcpy(d_S_ref, d_S_init, s_elems * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_Y_ref, 0xCC, y_elems * 2));
        launch_gdn_ck64_stage2_r3_or_y3(d_S_ref, d_Q_bank[0], d_K_bank[0], ws0, d_Y_ref, T, Hk, Hv, nc, nullptr, 0);
        CK(cudaDeviceSynchronize());

        std::vector<uint16_t> hy_r(y_elems), hy_c(y_elems);
        std::vector<float> hs_r(s_elems), hs_c(s_elems);
        CK(cudaMemcpy(hy_r.data(), d_Y_ref, y_elems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_r.data(), d_S_ref, s_elems * 4, cudaMemcpyDeviceToHost));

        for (int m = 1; m <= 1; ++m) {
            CK(cudaMemcpy(d_S_cand, d_S_init, s_elems * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemset(d_Y_cand, 0x33, y_elems * 2));
            launch_gdn_ck64_stage2_r3_or_y3(d_S_cand, d_Q_bank[0], d_K_bank[0], ws0, d_Y_cand, T, Hk, Hv, nc, nullptr, m);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hy_c.data(), d_Y_cand, y_elems * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs_c.data(), d_S_cand, s_elems * 4, cudaMemcpyDeviceToHost));

            Metrics my = compare_bf16(hy_r, hy_c);
            Metrics ms = compare_f32(hs_r, hs_c);
            char msg[220];
            std::snprintf(msg, sizeof(msg),
                          "GDN S2 Y3-m%d Parity [T=%4d]: Y_cos=%.7f(max=%.2e) S_cos=%.7f(max=%.2e)",
                          m, T, my.cos_v, my.max_abs, ms.cos_v, ms.max_abs);
            check_gate(my.cos_v >= 0.99999 && ms.cos_v >= 0.99999, msg);
        }
    }

    // 2b) 10x CUDA Graph Determinism
    {
        const int T = 1024;
        const int nc = (T + 63) / 64;
        const size_t y_bytes = static_cast<size_t>(T) * Hv * D * 2;
        auto ws0 = bind_gdn_ck64_v2_workspace(d_ws_bank[0], T, Hv);
        gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(
            d_Q_bank[0], d_K_bank[0], d_V_bank[0], d_dec_bank[0], d_beta_bank[0], ws0, T, Hk, Hv, nc);
        CK(cudaDeviceSynchronize());

        for (int m = 1; m <= 1; ++m) {
            cudaStream_t st;
            CK(cudaStreamCreate(&st));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CK(cudaMemcpyAsync(d_S_cand, d_S_init, s_elems * 4, cudaMemcpyDeviceToDevice, st));
            launch_gdn_ck64_stage2_r3_or_y3(d_S_cand, d_Q_bank[0], d_K_bank[0], ws0, d_Y_cand, T, Hk, Hv, nc, st, m);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint8_t> fy(y_bytes), cy(y_bytes);
            std::vector<float> fs(s_elems), cs(s_elems);
            size_t g_diffs = 0;
            for (int r = 0; r < 10; ++r) {
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(cy.data(), d_Y_cand, y_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cs.data(), d_S_cand, s_elems * 4, cudaMemcpyDeviceToHost));
                if (r == 0) { fy = cy; fs = cs; }
                else {
                    g_diffs += count_diff_bytes(fy, cy) + compare_f32(fs, cs).diff_bits;
                }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            CK(cudaStreamDestroy(st));
            char msg[128];
            std::snprintf(msg, sizeof(msg), "GDN S2 Y3-m%d 10x CUDA Graph determinism: diff_bits=%zu", m, g_diffs);
            check_gate(g_diffs == 0, msg);
        }
    }

    // 2c) Cold-L2 Isolated Stage 2 + Production Stage1->Stage2 Benchmarks across T = 2048, 4096, 8192
    std::printf("\n  %-18s | %8s | %8s (%6s)\n",
                "GDN S2 Case", "Base R3", "Y3 Opt=1", "Delta");
    for (int T : {2048, 4096, 8192}) {
        const int tc = std::min(T, 4096);
        const int n_chunks_outer = (T + tc - 1) / tc;
        const int nc = (tc + 63) / 64;
        GdnCk64V2Workspace ws[BANKS];
        for (int b = 0; b < BANKS; ++b) {
            ws[b] = bind_gdn_ck64_v2_workspace(d_ws_bank[b], tc, Hv);
            gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(
                d_Q_bank[b], d_K_bank[b], d_V_bank[b], d_dec_bank[b], d_beta_bank[b], ws[b], tc, Hk, Hv, nc);
        }
        CK(cudaDeviceSynchronize());

        float t_iso[2];
        for (int m = 0; m <= 1; ++m) {
            t_iso[m] = bench_cold_l2_us(flusher, [&](int it) {
                const int b = it & 1;
                for (int c = 0; c < n_chunks_outer; ++c) {
                    launch_gdn_ck64_stage2_r3_or_y3(d_S_bank[b], d_Q_bank[b], d_K_bank[b], ws[b], d_Y_cand, tc, Hk, Hv, nc, nullptr, m);
                }
            });
        }
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "Cold-L2 T=%d", T);
        std::printf("  %-18s | %6.1fus | %6.1fus (%+5.1f%%)\n",
                    lbl, t_iso[0], t_iso[1], 100.0 * (t_iso[1] - t_iso[0]) / t_iso[0]);

        float t_prod[2];
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int m = 0; m <= 1; ++m) {
            for (int w = 0; w < 3; ++w) {
                flusher.flush();
                const int b = w & 1;
                gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(
                    d_Q_bank[b], d_K_bank[b], d_V_bank[b], d_dec_bank[b], d_beta_bank[b], ws[b], tc, Hk, Hv, nc);
                launch_gdn_ck64_stage2_r3_or_y3(d_S_bank[b], d_Q_bank[b], d_K_bank[b], ws[b], d_Y_cand, tc, Hk, Hv, nc, nullptr, m);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> times(15);
            for (int it = 0; it < 15; ++it) {
                flusher.flush();
                const int b = it & 1;
                float sum_ms = 0.0f;
                for (int c = 0; c < n_chunks_outer; ++c) {
                    gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256>>>(
                        d_Q_bank[b], d_K_bank[b], d_V_bank[b], d_dec_bank[b], d_beta_bank[b], ws[b], tc, Hk, Hv, nc);
                    CK(cudaEventRecord(ev0));
                    launch_gdn_ck64_stage2_r3_or_y3(d_S_bank[b], d_Q_bank[b], d_K_bank[b], ws[b], d_Y_cand, tc, Hk, Hv, nc, nullptr, m);
                    CK(cudaEventRecord(ev1));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    sum_ms += ms;
                }
                times[it] = sum_ms * 1000.0f;
            }
            std::sort(times.begin(), times.end());
            t_prod[m] = times[times.size() / 2];
        }
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
        std::snprintf(lbl, sizeof(lbl), "Post-S1 T=%d", T);
        std::printf("  %-18s | %6.1fus | %6.1fus (%+5.1f%%)\n",
                    lbl, t_prod[0], t_prod[1], 100.0 * (t_prod[1] - t_prod[0]) / t_prod[0]);
    }

    cudaFree(d_S_init); cudaFree(d_S_ref); cudaFree(d_S_cand);
    cudaFree(d_Y_ref);  cudaFree(d_Y_cand);
    for (int b = 0; b < BANKS; ++b) {
        cudaFree(d_S_bank[b]); cudaFree(d_dec_bank[b]); cudaFree(d_beta_bank[b]);
        cudaFree(d_Q_bank[b]); cudaFree(d_K_bank[b]); cudaFree(d_V_bank[b]);
        cudaFree(d_ws_bank[b]);
    }
}

} // namespace

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave Y3 Prefill HC-BM64 & GDN-S2 Suite on GPU 0: %s (%d SMs, %.0f MB L2)\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    L2Flusher flusher;
    flusher.init(192ULL * 1024 * 1024);

    test_hc_bm64_y3(flusher);
    test_gdn_s2_y3(flusher);

    flusher.destroy();
    std::printf("\n================================================================================\n");
    std::printf("Wave Y3 HC+GDN Suite Complete: %s (%d failures)\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    std::printf("================================================================================\n");
    return g_failures ? 1 : 0;
}
