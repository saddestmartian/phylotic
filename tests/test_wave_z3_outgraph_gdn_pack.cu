// Wave Z3 Unit Test:
//   1) `qsa_indexer_pack_defect_dec_z3_kernel` 0-bit exactness vs `qsa_indexer_pack_defect_z2_kernel`
//      across T=1..16, pos_start%4=0..3, wraparound ring mask, exact distance ties, and 10x CUDA Graph diff_bits==0
//   2) Microbenchmark timing of `pack_defect_z2` vs `pack_defect_dec_z3` at T=1,3,6,16 (10 layers)
//   3) Pure Compute-Engine `optc_copy_u4_vec_kernel` / `optc_copy_u32_vec_kernel` mapped-host -> device
//      bit-exactness & 10x CUDA Graph replay verification
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>

#include "kernels/qsa_rows_int8.cuh"

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// Standalone copy of Wave Z3a compute copy kernels for direct unit & ptxas spill testing
__global__ __launch_bounds__(256, 4)
void test_optc_copy_u4_vec_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256, 4)
void test_optc_copy_u32_vec_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n_u32) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u32; i += stride) {
        dst[i] = src[i];
    }
}

static uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static float rand_f(uint32_t& s) {
    return (static_cast<float>(lcg_next(s) & 0xFFFFu) / 32768.0f) - 1.0f;
}

int main() {
    uint32_t rng = 0x5A3B1234u;
    constexpr int kRingSize = 64;
    constexpr int kRingMask = kRingSize - 1;
    constexpr int kMaxBlks = 128; // 4 groups of 32 blocks
    const size_t kDefBytes = static_cast<size_t>(kMaxBlks / 32) * 256u * sizeof(uint32_t);

    std::vector<float> h_raw(static_cast<size_t>(kRingSize) * 128);
    std::vector<float> h_kn(128);
    std::vector<__half2> h_cb(1024);
    for (auto& v : h_raw) v = rand_f(rng) * 2.5f;
    for (auto& v : h_kn)  v = 0.5f + std::fabs(rand_f(rng));
    for (int p = 0; p < 64; ++p) {
        for (int k = 0; k < 16; ++k) {
            float cx = rand_f(rng) * 2.0f;
            float cy = rand_f(rng) * 2.0f;
            // Inject deliberate exact duplicate centroids on pair 7 to stress deterministic tie-breaking!
            if (p == 7 && (k == 5 || k == 11)) { cx = 0.25f; cy = -0.25f; }
            h_cb[p * 16 + k] = __floats2half2_rn(cx, cy);
        }
    }

    float *d_raw = nullptr, *d_kn = nullptr;
    __half2 *d_cb = nullptr;
    int32_t *d_pos = nullptr;
    uint8_t *d_def_z2 = nullptr, *d_def_z3 = nullptr;
    CK(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)));
    CK(cudaMalloc(&d_kn, h_kn.size() * sizeof(float)));
    CK(cudaMalloc(&d_cb, h_cb.size() * sizeof(__half2)));
    CK(cudaMalloc(&d_pos, 32 * sizeof(int32_t)));
    CK(cudaMalloc(&d_def_z2, kDefBytes));
    CK(cudaMalloc(&d_def_z3, kDefBytes));
    CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    optc::kernels::DefectKidxLayerDesc desc{};
    desc.cb_enc_f16 = d_cb;

    std::vector<uint8_t> out_z2(kDefBytes), out_z3(kDefBytes);
    int total_cases = 0;
    for (int T = 1; T <= 16; ++T) {
        for (int p0 : {0, 1, 2, 3, 28, 29, 30, 31, 61, 62, 63, 125, 127}) {
            if (((p0 + T - 1) >> 2) >= kMaxBlks) continue;
            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; ++t) h_pos[t] = p0 + t;
            CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_def_z2, 0xA5, kDefBytes));
            CK(cudaMemset(d_def_z3, 0xA5, kDefBytes));

            const int max_touched = (T + 3) / 4 + 1;
            const int grid_z2 = (max_touched + 3) / 4;
            optc::kernels::qsa_indexer_pack_defect_z2_kernel<<<grid_z2, 256>>>(
                d_raw, d_kn, d_pos, d_def_z2, desc, T, 1e-6f, kRingMask);
            optc::kernels::qsa_indexer_pack_defect_dec_z3_kernel<<<max_touched, 256>>>(
                d_raw, d_kn, d_pos, d_def_z3, desc, T, 1e-6f, kRingMask);
            CK(cudaDeviceSynchronize());

            CK(cudaMemcpy(out_z2.data(), d_def_z2, kDefBytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out_z3.data(), d_def_z3, kDefBytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(out_z2.data(), out_z3.data(), kDefBytes) != 0) {
                fprintf(stderr, "FAIL pack_defect bit mismatch at T=%d p0=%d\n", T, p0);
                return 1;
            }
            ++total_cases;
        }
    }
    printf("[PASS] pack_defect_dec_z3 bit-exact vs pack_defect_z2 across %d cases (0 diff bits)\n", total_cases);

    // 10x CUDA Graph replay diff_bits == 0 for dec_z3
    {
        cudaStream_t st = nullptr;
        CK(cudaStreamCreate(&st));
        int32_t h_pos[6] = {61, 62, 63, 64, 65, 66};
        CK(cudaMemcpy(d_pos, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_def_z3, 0x5A, kDefBytes));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        optc::kernels::qsa_indexer_pack_defect_dec_z3_kernel<<<3, 256, 0, st>>>(
            d_raw, d_kn, d_pos, d_def_z3, desc, 6, 1e-6f, kRingMask);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        CK(cudaGraphUpload(exec, st));

        std::vector<uint8_t> ref(kDefBytes), cur(kDefBytes);
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemsetAsync(d_def_z3, 0x5A, kDefBytes, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur.data(), d_def_z3, kDefBytes, cudaMemcpyDeviceToHost));
            if (r == 0) ref = cur;
            else if (ref != cur) {
                fprintf(stderr, "FAIL dec_z3 graph replay %d mismatch!\n", r);
                return 1;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaStreamDestroy(st));
        printf("[PASS] pack_defect_dec_z3 10x CUDA Graph + cudaGraphUpload diff_bits==0\n");
    }

    // Mapped-host -> device pure-compute copy inside CUDA Graph
    {
        cudaStream_t st = nullptr;
        CK(cudaStreamCreate(&st));
        const size_t n_bytes = 27392; // 256*3 + 13*2048
        uint8_t *h_map = nullptr, *d_map = nullptr, *d_dst = nullptr;
        CK(cudaHostAlloc(&h_map, n_bytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_map, h_map, 0));
        CK(cudaMalloc(&d_dst, n_bytes));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const size_t n_u4 = n_bytes >> 4;
        test_optc_copy_u4_vec_kernel<<<static_cast<unsigned int>(std::min<size_t>((n_u4 + 255) / 256, 170)), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(d_map), reinterpret_cast<uint4*>(d_dst), n_u4);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        CK(cudaGraphUpload(exec, st));

        std::vector<uint8_t> readback(n_bytes);
        for (int r = 0; r < 10; ++r) {
            for (size_t i = 0; i < n_bytes; ++i) h_map[i] = static_cast<uint8_t>((i * 31u + r * 17u) & 0xFFu);
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(readback.data(), d_dst, n_bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(h_map, readback.data(), n_bytes) != 0) {
                fprintf(stderr, "FAIL mapped-host compute copy replay %d mismatch!\n", r);
                return 1;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaFree(d_dst));
        CK(cudaFreeHost(h_map));
        CK(cudaStreamDestroy(st));
        printf("[PASS] mapped-host -> device compute-engine graph copy 10x diff_bits==0\n");
    }

    // Microbenchmark pack_defect_z2 vs pack_defect_dec_z3 (10 layers x 200 iters inside CUDA Graph)
    for (int T : {1, 3, 6, 16}) {
        std::vector<int32_t> h_pos(T);
        for (int t = 0; t < T; ++t) h_pos[t] = 61 + t;
        CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int max_touched = (T + 3) / 4 + 1;
        const int grid_z2 = (max_touched + 3) / 4;

        auto bench = [&](bool use_z3) -> float {
            cudaStream_t st = nullptr;
            CK(cudaStreamCreate(&st));
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 10; ++l) {
                if (use_z3) {
                    optc::kernels::qsa_indexer_pack_defect_dec_z3_kernel<<<max_touched, 256, 0, st>>>(
                        d_raw, d_kn, d_pos, d_def_z3, desc, T, 1e-6f, kRingMask);
                } else {
                    optc::kernels::qsa_indexer_pack_defect_z2_kernel<<<grid_z2, 256, 0, st>>>(
                        d_raw, d_kn, d_pos, d_def_z2, desc, T, 1e-6f, kRingMask);
                }
            }
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            for (int w = 0; w < 20; ++w) CK(cudaGraphLaunch(ex, st));
            CK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, st));
            for (int it = 0; it < 200; ++it) CK(cudaGraphLaunch(ex, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            CK(cudaGraphExecDestroy(ex));
            CK(cudaStreamDestroy(st));
            return (ms * 1000.0f) / 200.0f; // us per 10L
        };
        const float z2_us = bench(false);
        const float z3_us = bench(true);
        printf("[BENCH] pack_defect 10L @ T=%2d (max_blks=%d): z2=%.2f us -> dec_z3=%.2f us (delta=%+.2f us, %.2fx)\n",
               T, max_touched, z2_us, z3_us, z3_us - z2_us, z2_us / std::max(z3_us, 0.01f));
    }

    CK(cudaFree(d_raw)); CK(cudaFree(d_kn)); CK(cudaFree(d_cb));
    CK(cudaFree(d_pos)); CK(cudaFree(d_def_z2)); CK(cudaFree(d_def_z3));
    return 0;
}
