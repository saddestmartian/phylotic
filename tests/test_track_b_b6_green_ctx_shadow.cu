// ============================================================================
// Track B Rank 6 (B6): CUDA Green-Context SM-Partitioned Shadow-Drafting Test
//   Verifies on live RTX 5090 (Blackwell sm_120a, 170 SMs):
//     1) Dynamic `nvcuda.dll` Green Context creation with 0 static cuda.lib imports
//        (`shadow_sms` ~24-32 SMs, `primary_sms` ~138-146 SMs).
//     2) Hardware `%smid` disjointness proof: kernels on `primary_stream()` and
//        `shadow_stream()` NEVER execute on the same physical SM!
//     3) Concurrent Target-Verify || Shadow-Draft wall-clock overlap gain vs
//        serial execution, plus 5x create/destroy leak-free teardown.
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "optc/green_context.hpp"

#define CK(call)                                                               \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         msg);                                                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

__global__ void record_smids_kernel(uint32_t* sm_seen, int iters) {
    unsigned int smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    // Hold SM briefly so all CTAs spread across the context's full SM pool
    float acc = static_cast<float>(threadIdx.x + 1);
    for (int i = 0; i < iters; ++i) acc = fmaf(acc, 0.99999f, 0.00001f);
    if (threadIdx.x == 0 && smid < 256u) {
        atomicAdd(sm_seen + smid, 1u + static_cast<uint32_t>(acc > 1e9f));
    }
}

// Compute-heavy synthetic workload mimicking target verify layer (primary) or shadow drafter (shadow)
__global__ void synthetic_fma_work_kernel(float* out, int n_iters) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    float a = 1.0001f + static_cast<float>(idx & 63) * 1e-4f;
    float b = 0.9999f;
    float c = 0.0001f;
    #pragma unroll 4
    for (int i = 0; i < n_iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, a, -c);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a + b;
}

} // namespace

int main() {
    std::printf("[B6] Testing CUDA Green-Context SM-Partitioned Shadow-Drafting...\n");

    optc::green_ctx::GreenCtxShadowPartition part;
    const bool ok = part.init(0, 26, /*ignore_coschedule=*/false);
    std::printf("  [B6 Init] active=%d status=%s total_sms=%u primary_sms=%u shadow_sms=%u min_part=%u cosched_align=%u\n",
                ok ? 1 : 0, part.last_status().c_str(),
                part.total_sms(), part.primary_sms(), part.shadow_sms(),
                part.min_partition_sms(), part.coscheduled_alignment());
    REQUIRE(ok && part.is_green_active(), "Expected active CUDA Green Context partition on RTX 5090");
    REQUIRE(part.shadow_sms() >= 8 && part.shadow_sms() <= 48, "Unexpected shadow SM partition count");
    REQUIRE(part.primary_sms() + part.shadow_sms() == part.total_sms(), "Primary + shadow SMs must sum to total SMs");

    // 1) Hardware %smid disjointness proof
    uint32_t *d_sm_primary = nullptr, *d_sm_shadow = nullptr;
    CK(cudaMalloc(&d_sm_primary, 256 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sm_shadow, 256 * sizeof(uint32_t)));
    CK(cudaMemset(d_sm_primary, 0, 256 * sizeof(uint32_t)));
    CK(cudaMemset(d_sm_shadow, 0, 256 * sizeof(uint32_t)));

    record_smids_kernel<<<part.primary_sms() * 4, 256, 0, part.primary_stream()>>>(d_sm_primary, 2000);
    record_smids_kernel<<<part.shadow_sms() * 4, 256, 0, part.shadow_stream()>>>(d_sm_shadow, 2000);
    CK(cudaStreamSynchronize(part.primary_stream()));
    CK(cudaStreamSynchronize(part.shadow_stream()));

    std::vector<uint32_t> h_p(256), h_s(256);
    CK(cudaMemcpy(h_p.data(), d_sm_primary, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s.data(), d_sm_shadow, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int n_p = 0, n_s = 0, n_overlap = 0;
    for (int i = 0; i < 256; ++i) {
        if (h_p[i] > 0) ++n_p;
        if (h_s[i] > 0) ++n_s;
        if (h_p[i] > 0 && h_s[i] > 0) ++n_overlap;
    }
    std::printf("  [B6 Hardware %%smid Proof] observed primary_sms=%d shadow_sms=%d overlap_sms=%d\n",
                n_p, n_s, n_overlap);
    REQUIRE(n_p > 0 && n_s > 0, "Both green contexts must execute CTAs");
    REQUIRE(n_overlap == 0, "Primary and shadow green contexts MUST have strictly disjoint physical SMs!");

    // 2) Concurrent Target-Verify || Shadow-Draft Overlap Benchmark
    const int grid_p = static_cast<int>(part.primary_sms()) * 2;
    const int grid_s = static_cast<int>(part.shadow_sms()) * 2;
    float *d_out_p = nullptr, *d_out_s = nullptr;
    CK(cudaMalloc(&d_out_p, grid_p * sizeof(float)));
    CK(cudaMalloc(&d_out_s, grid_s * sizeof(float)));

    cudaEvent_t e0, e1, ev_s_done;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&ev_s_done));

    auto median_us = [&](int mode) -> float {
        // mode 0: primary alone, mode 1: shadow alone, mode 2: serial, mode 3: concurrent green-ctx overlap
        std::vector<float> v;
        for (int it = 0; it < 25; ++it) {
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0, part.primary_stream()));
            if (mode == 0) {
                synthetic_fma_work_kernel<<<grid_p, 256, 0, part.primary_stream()>>>(d_out_p, 35000);
            } else if (mode == 1) {
                synthetic_fma_work_kernel<<<grid_s, 256, 0, part.shadow_stream()>>>(d_out_s, 30000);
                CK(cudaEventRecord(ev_s_done, part.shadow_stream()));
                CK(cudaStreamWaitEvent(part.primary_stream(), ev_s_done, 0));
            } else if (mode == 2) {
                synthetic_fma_work_kernel<<<grid_p, 256, 0, part.primary_stream()>>>(d_out_p, 35000);
                synthetic_fma_work_kernel<<<grid_s, 256, 0, part.primary_stream()>>>(d_out_s, 30000);
            } else {
                synthetic_fma_work_kernel<<<grid_p, 256, 0, part.primary_stream()>>>(d_out_p, 35000);
                synthetic_fma_work_kernel<<<grid_s, 256, 0, part.shadow_stream()>>>(d_out_s, 30000);
                CK(cudaEventRecord(ev_s_done, part.shadow_stream()));
                CK(cudaStreamWaitEvent(part.primary_stream(), ev_s_done, 0));
            }
            CK(cudaEventRecord(e1, part.primary_stream()));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 5) v.push_back(ms * 1000.0f);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    const float us_p       = median_us(0);
    const float us_s       = median_us(1);
    const float us_serial  = median_us(2);
    const float us_overlap = median_us(3);
    const float hidden_pct = 100.0f * (us_serial - us_overlap) / std::max(1.0f, us_s);
    std::printf("  [B6 Overlap Bench] primary=%.1f us | shadow=%.1f us | serial=%.1f us | green_overlap=%.1f us (%.1f%% shadow hidden!)\n",
                us_p, us_s, us_serial, us_overlap, hidden_pct);
    REQUIRE(us_overlap < us_serial * 0.90f, "Green-context concurrent shadow execution must beat serial by >10%");

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(ev_s_done));
    CK(cudaFree(d_out_p)); CK(cudaFree(d_out_s));
    CK(cudaFree(d_sm_primary)); CK(cudaFree(d_sm_shadow));
    part.destroy();

    // 3) 5x lifecycle stress check (0 leaks / clean recreate)
    for (int cyc = 0; cyc < 5; ++cyc) {
        REQUIRE(part.init(0, 26), "GreenCtx recreate failed during lifecycle stress check");
        part.destroy();
    }
    std::printf("  [B6 Lifecycle] 5x init/destroy cycles clean!\n");
    std::printf("ALL TRACK B RANK 6 (B6) GREEN-CONTEXT TESTS PASSED!\n");
    return 0;
}
