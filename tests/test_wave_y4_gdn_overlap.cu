// Wave Y4a — GDN Stage 1(s+1) || Stage 2(s) Double-Buffered Stream Overlap
// Verification & Cold-L2 Benchmark Suite
//
// Validates:
//   - 0B local spills & <= 64 KB SMEM per kernel on sm_120a
//   - Bit-exact parity (diff_bits == 0) of S, Y_fp8, Y_fp8_sc, conv_state vs serial baseline
//     across T = {8192/2048, 4096/2048, 2816/2048, 8192/4096, 2307/1024}
//   - 10x CUDA Graph capture + replay determinism (diff_bits == 0) with multi-stream events
//   - Cold-L2 (192 MiB flush) interleaved A/B timings: Serial vs Overlap (default / 100% SMEM carveout / high-pri main)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../kernels/gdn_step_fused.cuh"

using namespace optc::kernels;

namespace {

#define CK(call) do {                                                        \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                       \
                     __FILE__, __LINE__, cudaGetErrorString(_e));            \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

int g_failures = 0;

void check_gate(bool ok, const char* msg) {
    if (ok) {
        std::printf("  [PASS] %s\n", msg);
    } else {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

__global__ void y4_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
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
        y4_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t y4_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_bf16_rand_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y4_sm64(seed + i * 0x9e3779b97f4a7c15ULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                      + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
        dst[i] = __float2bfloat16(u * scale);
    }
}

__global__ void fill_f32_rand_kernel(float* dst, size_t n, uint64_t seed, float lo, float hi) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y4_sm64(seed + i * 0xbf58476d1ce4e5b9ULL);
        dst[i] = lo + (static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777215.0f)) * (hi - lo);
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
    std::printf("  %-52s | %3dT | regs=%3d | local=%4zuB | smem=%6zuB | %d CTAs/SM (%2d warps/SM)\n",
                name, threads, attr.numRegs, attr.localSizeBytes, total_smem,
                blocks_per_sm, blocks_per_sm * (threads / 32));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "  [FAIL] %s has %zuB local spills!\n", name, attr.localSizeBytes);
        ++g_failures;
    }
    if (total_smem > 65536) {
        std::fprintf(stderr, "  [FAIL] %s exceeds 64 KB SMEM (%zuB)!\n", name, total_smem);
        ++g_failures;
    }
}

size_t count_diff_bytes(const void* a, const void* b, size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t diffs = 0;
    for (size_t i = 0; i < nbytes; ++i) diffs += (pa[i] != pb[i]);
    return diffs;
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

struct GdnBenchBuffers {
    int Hk = 16, Hv = 32, D = 128;
    int max_T = 8192, max_tsub = 4096;
    size_t C_k = 0, C_v = 0, C_qkv = 0, C_tot = 0;
    size_t s_elems = 0, conv_st_elems = 0, qkv_slot_elems = 0, ws_slot_bytes = 0;

    __nv_bfloat16 *d_qkvz = nullptr, *d_conv_w = nullptr, *d_conv_init = nullptr, *d_conv_st = nullptr;
    __nv_bfloat16 *d_qkv_db = nullptr, *d_y_raw = nullptr;
    float *d_S_init = nullptr, *d_S = nullptr, *d_dec = nullptr, *d_beta = nullptr, *d_gamma = nullptr;
    uint8_t *d_ws_db = nullptr;
    uint8_t *d_y_fp8 = nullptr;
    float   *d_y_fp8_sc = nullptr;

    void alloc(uint64_t seed) {
        C_k = static_cast<size_t>(Hk) * D;
        C_v = static_cast<size_t>(Hv) * D;
        C_qkv = 2 * C_k + C_v;
        C_tot = C_qkv + C_v;
        s_elems = static_cast<size_t>(Hv) * D * D;
        conv_st_elems = C_qkv * 3;
        qkv_slot_elems = static_cast<size_t>(max_tsub) * C_qkv;
        ws_slot_bytes = (gdn_ck64_v2_workspace_bytes(max_tsub, Hv) + 255ULL) & ~255ULL;

        CK(cudaMalloc(&d_qkvz,      static_cast<size_t>(max_T) * C_tot * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_conv_w,    C_qkv * 4 * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_conv_init, conv_st_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_conv_st,   conv_st_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_qkv_db,    2 * qkv_slot_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y_raw,     static_cast<size_t>(max_tsub) * C_v * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_S_init,    s_elems * sizeof(float)));
        CK(cudaMalloc(&d_S,         s_elems * sizeof(float)));
        CK(cudaMalloc(&d_dec,       static_cast<size_t>(max_T) * Hv * sizeof(float)));
        CK(cudaMalloc(&d_beta,      static_cast<size_t>(max_T) * Hv * sizeof(float)));
        CK(cudaMalloc(&d_gamma,     D * sizeof(float)));
        CK(cudaMalloc(&d_ws_db,     2 * ws_slot_bytes));
        CK(cudaMalloc(&d_y_fp8,     static_cast<size_t>(max_T) * C_v * sizeof(uint8_t)));
        CK(cudaMalloc(&d_y_fp8_sc,  static_cast<size_t>(max_T) * sizeof(float)));

        fill_bf16_rand_kernel<<<512, 256>>>(d_qkvz,      static_cast<size_t>(max_T) * C_tot, seed + 1, 0.5f);
        fill_bf16_rand_kernel<<<128, 256>>>(d_conv_w,    C_qkv * 4,                          seed + 2, 0.4f);
        fill_bf16_rand_kernel<<<128, 256>>>(d_conv_init, conv_st_elems,                      seed + 3, 0.5f);
        fill_f32_rand_kernel<<<256, 256>>>(d_S_init,     s_elems,                            seed + 4, -0.2f, 0.2f);
        fill_f32_rand_kernel<<<128, 256>>>(d_dec,        static_cast<size_t>(max_T) * Hv,    seed + 5, -0.25f, -0.005f);
        fill_f32_rand_kernel<<<128, 256>>>(d_beta,       static_cast<size_t>(max_T) * Hv,    seed + 6, 0.05f, 0.95f);
        fill_f32_rand_kernel<<<1,   128>>>(d_gamma,      D,                                  seed + 7, 0.8f, 1.2f);
        CK(cudaDeviceSynchronize());
    }

    void free_all() {
        cudaFree(d_qkvz); cudaFree(d_conv_w); cudaFree(d_conv_init); cudaFree(d_conv_st);
        cudaFree(d_qkv_db); cudaFree(d_y_raw); cudaFree(d_S_init); cudaFree(d_S);
        cudaFree(d_dec); cudaFree(d_beta); cudaFree(d_gamma); cudaFree(d_ws_db);
        cudaFree(d_y_fp8); cudaFree(d_y_fp8_sc);
    }
};

// Exact mirror of engine.hpp GDN prefill v2 loop (serial vs Wave Y4a double-buffered overlap)
void run_gdn_pipeline(
    GdnBenchBuffers& b, int T, int t_sub, bool overlap,
    cudaStream_t st_main, cudaStream_t st_aux,
    cudaEvent_t ev_s1_done[2], cudaEvent_t ev_slot_free[2]
) {
    const int n_sub = (T + t_sub - 1) / t_sub;
    const bool use_ovl = overlap && (n_sub >= 2);
    const float fp8_inv_max = 1.0f / 448.0f;

    auto launch_conv = [&](int t_off, int len_c, int slot, cudaStream_t st) {
        auto* q = b.d_qkv_db + static_cast<size_t>(slot) * b.qkv_slot_elems;
        auto* k = q + static_cast<size_t>(len_c) * b.C_k;
        auto* v = k + static_cast<size_t>(len_c) * b.C_k;
        launch_gdn_conv1d_silu_qkv_l2norm_v3(
            b.d_qkvz, b.d_conv_st, b.d_conv_w, q, k, v,
            t_off, len_c, b.Hk, b.Hv, st);
    };

    auto launch_wy = [&](int t_off, int len_c, int slot, int phase, cudaStream_t st) {
        auto* q = b.d_qkv_db + static_cast<size_t>(slot) * b.qkv_slot_elems;
        auto* k = q + static_cast<size_t>(len_c) * b.C_k;
        auto* v = k + static_cast<size_t>(len_c) * b.C_k;
        void* ws = b.d_ws_db + static_cast<size_t>(slot) * b.ws_slot_bytes;
        __nv_bfloat16* st_upd = (t_off + len_c == T) ? b.d_conv_st : nullptr;
        launch_gdn_wy_ck64_v2_norm_gate_h64<32>(
            b.d_S, ws, b.d_qkvz, st_upd, q, k, v,
            b.d_dec + static_cast<size_t>(t_off) * b.Hv,
            b.d_beta + static_cast<size_t>(t_off) * b.Hv,
            b.d_gamma, b.d_y_raw, nullptr,
            len_c, b.Hk, b.Hv, /*use_sigmoid=*/false, st,
            nullptr, nullptr, nullptr, nullptr,
            b.d_y_fp8 + static_cast<size_t>(t_off) * b.C_v,
            b.d_y_fp8_sc + static_cast<size_t>(t_off),
            fp8_inv_max, t_off, T, -1, -1, 0, 1, 0, phase);
    };

    if (use_ovl) {
        const int len0 = std::min(t_sub, T);
        launch_conv(0, len0, 0, st_main);
        launch_wy(0, len0, 0, 1, st_main);
        CK(cudaEventRecord(ev_slot_free[1], st_main));

        for (int sc = 0; sc < n_sub; ++sc) {
            const int slot = sc & 1;
            const int t_off = sc * t_sub;
            const int len_sub = std::min(t_sub, T - t_off);

            if (sc > 0) {
                CK(cudaStreamWaitEvent(st_main, ev_s1_done[slot], 0));
            }
            launch_wy(t_off, len_sub, slot, 2, st_main);
            if (sc + 2 < n_sub) {
                CK(cudaEventRecord(ev_slot_free[slot], st_main));
            }

            if (sc + 1 < n_sub) {
                const int next_slot = (sc + 1) & 1;
                const int next_off  = (sc + 1) * t_sub;
                const int next_len  = std::min(t_sub, T - next_off);
                CK(cudaStreamWaitEvent(st_aux, ev_slot_free[next_slot], 0));
                launch_conv(next_off, next_len, next_slot, st_aux);
                launch_wy(next_off, next_len, next_slot, 1, st_aux);
                CK(cudaEventRecord(ev_s1_done[next_slot], st_aux));
            }

            launch_wy(t_off, len_sub, slot, 3, st_main);
        }
    } else {
        for (int sc = 0; sc < n_sub; ++sc) {
            const int t_off = sc * t_sub;
            const int len_sub = std::min(t_sub, T - t_off);
            launch_conv(t_off, len_sub, 0, st_main);
            launch_wy(t_off, len_sub, 0, 0, st_main);
        }
    }
}

} // namespace

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave Y4a GDN Stage 1(s+1) || Stage 2(s) Overlap Suite on GPU 0: %s (%d SMs, %.0f MB L2)\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));
    std::printf("  Defaults: OPTC_GDN_PREFILL_TSUB=%d, OPTC_GDN_S1S2_OVERLAP_Y4=%d, OPTC_GDN_S1S2_CARVEOUT_Y4=%d\n\n",
                optc_gdn_prefill_tsub(),
                optc_gdn_s1s2_overlap_y4() ? 1 : 0,
                optc_gdn_s1s2_carveout_y4() ? 1 : 0);

    // 1) Kernel attributes & spill checks
    std::printf("1. Kernel Attributes (0B spill & <=64 KB SMEM gate)\n");
    constexpr size_t kSt2R3Smem = gdn_ck64_stage2_r3_smem_bytes<32>();
    check_kernel_attrs("gdn_conv1d_silu_qkv_l2norm_v3_kernel",          gdn_conv1d_silu_qkv_l2norm_v3_kernel,          128, 0);
    check_kernel_attrs("gdn_ck64_stage1_wy_r3_kernel<true, false>",    gdn_ck64_stage1_wy_r3_kernel<true, false>,    256, 0);
    check_kernel_attrs("gdn_ck64_stage2_scan_r3_kernel<32, true, f>",  gdn_ck64_stage2_scan_r3_kernel<32, true, false>, 256, kSt2R3Smem);
    check_kernel_attrs("gdn_wy_norm_gate_fp8_pertok_v2_kernel<false>", gdn_wy_norm_gate_fp8_pertok_v2_kernel<false>, 256, 32 * 128 * 2);

    int prio_lo = 0, prio_hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    cudaStream_t st_main = nullptr, st_aux = nullptr, st_main_hi = nullptr;
    CK(cudaStreamCreate(&st_main));
    CK(cudaStreamCreate(&st_aux));
    CK(cudaStreamCreateWithPriority(&st_main_hi, cudaStreamNonBlocking, prio_hi));
    cudaEvent_t ev_s1_done[2], ev_slot_free[2];
    for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&ev_s1_done[i],   cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_slot_free[i], cudaEventDisableTiming));
    }

    L2Flusher flusher;
    flusher.init(192ULL * 1024 * 1024);

    GdnBenchBuffers bank[2];
    bank[0].alloc(1000ULL);
    bank[1].alloc(9000ULL);

    // 2) Bit-exact parity across production + ragged tail shapes
    std::printf("\n2. Bit-Exact Parity (Overlap vs Serial Baseline)\n");
    struct Shape { int T; int t_sub; };
    const Shape parity_shapes[] = {
        {8192, 2048},
        {4096, 2048},
        {2816, 2048},
        {8192, 4096},
        {2307, 1024},
    };
    for (const auto& sh : parity_shapes) {
        auto& b = bank[0];
        const size_t y_bytes = static_cast<size_t>(sh.T) * b.C_v;
        const size_t sc_bytes = static_cast<size_t>(sh.T) * sizeof(float);
        const size_t s_bytes = b.s_elems * sizeof(float);
        const size_t cs_bytes = b.conv_st_elems * sizeof(__nv_bfloat16);

        // Serial reference
        CK(cudaMemcpyAsync(b.d_S, b.d_S_init, s_bytes, cudaMemcpyDeviceToDevice, st_main));
        CK(cudaMemcpyAsync(b.d_conv_st, b.d_conv_init, cs_bytes, cudaMemcpyDeviceToDevice, st_main));
        CK(cudaMemsetAsync(b.d_y_fp8, 0xCC, y_bytes, st_main));
        run_gdn_pipeline(b, sh.T, sh.t_sub, false, st_main, st_aux, ev_s1_done, ev_slot_free);
        CK(cudaStreamSynchronize(st_main));

        std::vector<float> s_ref(b.s_elems), sc_ref(sh.T);
        std::vector<uint8_t> y_ref(y_bytes), cs_ref(cs_bytes);
        CK(cudaMemcpy(s_ref.data(),  b.d_S,       s_bytes,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_ref.data(),  b.d_y_fp8,   y_bytes,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc_ref.data(), b.d_y_fp8_sc, sc_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cs_ref.data(), b.d_conv_st, cs_bytes, cudaMemcpyDeviceToHost));

        // Overlapped candidate
        CK(cudaMemcpyAsync(b.d_S, b.d_S_init, s_bytes, cudaMemcpyDeviceToDevice, st_main));
        CK(cudaMemcpyAsync(b.d_conv_st, b.d_conv_init, cs_bytes, cudaMemcpyDeviceToDevice, st_main));
        CK(cudaMemsetAsync(b.d_y_fp8, 0x33, y_bytes, st_main));
        run_gdn_pipeline(b, sh.T, sh.t_sub, true, st_main, st_aux, ev_s1_done, ev_slot_free);
        CK(cudaStreamSynchronize(st_main));

        std::vector<float> s_cand(b.s_elems), sc_cand(sh.T);
        std::vector<uint8_t> y_cand(y_bytes), cs_cand(cs_bytes);
        CK(cudaMemcpy(s_cand.data(),  b.d_S,       s_bytes,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_cand.data(),  b.d_y_fp8,   y_bytes,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc_cand.data(), b.d_y_fp8_sc, sc_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cs_cand.data(), b.d_conv_st, cs_bytes, cudaMemcpyDeviceToHost));

        const size_t d_s  = count_diff_bytes(s_ref.data(),  s_cand.data(),  s_bytes);
        const size_t d_y  = count_diff_bytes(y_ref.data(),  y_cand.data(),  y_bytes);
        const size_t d_sc = count_diff_bytes(sc_ref.data(), sc_cand.data(), sc_bytes);
        const size_t d_cs = count_diff_bytes(cs_ref.data(), cs_cand.data(), cs_bytes);
        const double s_cos = cosine_f32(s_ref, s_cand);

        char msg[220];
        std::snprintf(msg, sizeof(msg),
                      "Parity [T=%4d, Tsub=%4d]: S_diff=%zu(cos=%.7f) Y_fp8_diff=%zu sc_diff=%zu conv_diff=%zu",
                      sh.T, sh.t_sub, d_s, s_cos, d_y, d_sc, d_cs);
        check_gate(d_s == 0 && d_y == 0 && d_sc == 0 && d_cs == 0, msg);
    }

    // 3) 10x CUDA Graph capture & replay determinism (T=8192, T_sub=2048)
    std::printf("\n3. 10x CUDA Graph Determinism (Multi-Stream Fork/Join Capture)\n");
    {
        auto& b = bank[0];
        const int T = 8192, t_sub = 2048;
        const size_t y_bytes = static_cast<size_t>(T) * b.C_v;
        const size_t s_bytes = b.s_elems * sizeof(float);
        const size_t cs_bytes = b.conv_st_elems * sizeof(__nv_bfloat16);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
        CK(cudaMemcpyAsync(b.d_S, b.d_S_init, s_bytes, cudaMemcpyDeviceToDevice, st_main));
        CK(cudaMemcpyAsync(b.d_conv_st, b.d_conv_init, cs_bytes, cudaMemcpyDeviceToDevice, st_main));
        run_gdn_pipeline(b, T, t_sub, true, st_main, st_aux, ev_s1_done, ev_slot_free);
        CK(cudaStreamEndCapture(st_main, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> fy(y_bytes), cy(y_bytes), fs(s_bytes), cs(s_bytes);
        size_t total_diffs = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st_main));
            CK(cudaStreamSynchronize(st_main));
            CK(cudaMemcpy(cy.data(), b.d_y_fp8, y_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cs.data(), b.d_S,     s_bytes, cudaMemcpyDeviceToHost));
            if (r == 0) { fy = cy; fs = cs; }
            else {
                total_diffs += count_diff_bytes(fy.data(), cy.data(), y_bytes)
                             + count_diff_bytes(fs.data(), cs.data(), s_bytes);
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "10x CUDA Graph replay [T=%d, Tsub=%d]: diff_bytes=%zu", T, t_sub, total_diffs);
        check_gate(total_diffs == 0, msg);
    }

    // 4) Interleaved Cold-L2 Multi-Subchunk Benchmark
    //    Measures full GDN prefill pipeline: conv1d_v3 + Stage 1 + Stage 2 + norm_gate_fp8
    std::printf("\n4. Interleaved Cold-L2 Benchmark (conv1d_v3 + S1 + S2 + norm_gate_fp8)\n");
    std::printf("  %-26s | %9s | %9s (%7s) | %10s\n",
                "Case", "Serial", "Overlap", "Delta", "88.8K Proj");

    auto bench_pair = [&](const char* label, int T, int t_sub, int carveout_pct, bool hi_pri_main, int live_calls) {
        CK(cudaFuncSetAttribute(gdn_ck64_stage2_scan_r3_kernel<32, true, false>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct));
        CK(cudaFuncSetAttribute(gdn_ck64_stage1_wy_r3_kernel<true, false>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct));
        cudaStream_t m_st = hi_pri_main ? st_main_hi : st_main;

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));

        // Warmup
        for (int w = 0; w < 3; ++w) {
            flusher.flush(m_st);
            run_gdn_pipeline(bank[w & 1], T, t_sub, false, m_st, st_aux, ev_s1_done, ev_slot_free);
            flusher.flush(m_st);
            run_gdn_pipeline(bank[w & 1], T, t_sub, true,  m_st, st_aux, ev_s1_done, ev_slot_free);
        }
        CK(cudaDeviceSynchronize());

        constexpr int ITERS = 15;
        std::vector<float> t_ser(ITERS), t_ovl(ITERS);
        for (int it = 0; it < ITERS; ++it) {
            const bool ovl_first = (it & 1) != 0;
            for (int p = 0; p < 2; ++p) {
                const bool do_ovl = ovl_first ? (p == 0) : (p == 1);
                auto& bk = bank[(it + p) & 1];
                flusher.flush(m_st);
                CK(cudaEventRecord(ev0, m_st));
                run_gdn_pipeline(bk, T, t_sub, do_ovl, m_st, st_aux, ev_s1_done, ev_slot_free);
                CK(cudaEventRecord(ev1, m_st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (do_ovl) t_ovl[it] = ms * 1000.0f;
                else        t_ser[it] = ms * 1000.0f;
            }
        }
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));

        std::sort(t_ser.begin(), t_ser.end());
        std::sort(t_ovl.begin(), t_ovl.end());
        const float med_s = t_ser[ITERS / 2];
        const float med_o = t_ovl[ITERS / 2];
        const float pct   = 100.0f * (med_o - med_s) / med_s;
        const float proj_ms = (med_o - med_s) * live_calls / 1000.0f;
        std::printf("  %-26s | %7.1fus | %7.1fus (%+6.2f%%) | %+7.2f ms\n",
                    label, med_s, med_o, pct, proj_ms);
    };

    bench_pair("T=8192 Tsub=4096 carv=def", 8192, 4096, cudaSharedmemCarveoutDefault,   false, 330);
    bench_pair("T=8192 Tsub=4096 carv=100", 8192, 4096, cudaSharedmemCarveoutMaxShared, false, 330);
    bench_pair("T=8192 Tsub=2048 carv=def", 8192, 2048, cudaSharedmemCarveoutDefault,   false, 330);
    bench_pair("T=8192 Tsub=2048 carv=100", 8192, 2048, cudaSharedmemCarveoutMaxShared, false, 330);
    bench_pair("T=8192 Tsub=2048 hipri+100",8192, 2048, cudaSharedmemCarveoutMaxShared, true,  330);
    bench_pair("T=4096 Tsub=2048 carv=100", 4096, 2048, cudaSharedmemCarveoutMaxShared, false, 660);
    bench_pair("T=2816 Tsub=2048 carv=100", 2816, 2048, cudaSharedmemCarveoutMaxShared, false,  30);

    bank[0].free_all();
    bank[1].free_all();
    flusher.destroy();
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ev_s1_done[i]);
        cudaEventDestroy(ev_slot_free[i]);
    }
    cudaStreamDestroy(st_main);
    cudaStreamDestroy(st_aux);
    cudaStreamDestroy(st_main_hi);

    std::printf("\n================================================================================\n");
    std::printf("Wave Y4a GDN Overlap Suite Complete: %s (%d failures)\n",
                (g_failures == 0) ? "ALL PASSED" : "FAILED", g_failures);
    std::printf("================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
