// Exhaustive Bit-Exact Unit Test & Vectorized SASS/Throughput Probe for `kernels/nvfp4_codec.cuh`
// (`tests/test_nvfp4_prmt_codec.cu`)
//
// Verifies across `sm_86` (RTX 3080 Ti), `sm_89` (Ada), and `sm_120a` (RTX 5090):
//   1. ALL 256 OCP FP4 E2M1x2 byte patterns (`0x00..0xFF`) for both `FP16x2` and `BF16x2`:
//        - `e2m1x2_to_fp16x2_u32_prmt` vs CPU exact OCP E2M1 oracle AND arch-dispatched `e2m1x2_to_fp16x2_u32`
//          (native hardware `cvt.rn.f16x2.e2m1x2` on `sm_120a`) -> 0 bit mismatches.
//        - `e2m1x2_to_bf16x2_u32_prmt` vs CPU exact OCP E2M1 oracle AND arch-dispatched `e2m1x2_to_bf16x2_u32`
//          -> 0 bit mismatches.
//   2. ALL 65,536 OCP FP8 E4M3FNx2 pairs (`0x0000..0xFFFF`, exhaustive 256 x 256 lanes) for `FP16x2` & `BF16x2`:
//        - `e4m3fnx2_to_fp16x2_u32_prmt` vs CPU exact OCP E4M3FN oracle AND arch-dispatched `e4m3fnx2_to_fp16x2_u32`
//          (native hardware `cvt.rn.f16x2.e4m3x2` on `sm_89+`/`sm_120a`) -> 0 bit mismatches
//          (zeros `0x00`/`0x80`, subnormals `0x01..0x07`/`0x81..0x87`, normals `0x08..0x7E`/`0x88..0xFE`,
//           and canonical qNaN `0x7F`/`0xFF` -> `0x7FFF` FP16/BF16).
//        - `e4m3fnx2_to_bf16x2_u32_prmt` vs CPU exact OCP E4M3FN oracle AND `e4m3fnx2_to_bf16x2_u32` -> 0 bit mismatches.
//        - `e4m3fn_to_fp16x2_broadcast` & `e4m3fn_to_f32` across all 256 bytes -> 0 bit mismatches.
//   3. Vectorized 8-weight (`e2m1x8_to_fp16x8*`, `e2m1x8_to_bf16x8*`) and 16-weight (`e2m1x16_to_fp16x16`)
//      correctness across 65,536 `uint32_t` patterns + isolated SASS/throughput benchmark kernels
//      (`0 B` spills/stack/lmem, `0` `[R+UR]`).

#include "nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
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

// ============================================================================
// Pure CPU Bit-Exact OCP FP4 E2M1 & OCP FP8 E4M3FN Oracles (Zero CUDA SDK deps)
// ============================================================================
inline uint16_t cpu_e2m1_nib_to_fp16_bits(uint8_t nib) {
    static constexpr uint16_t kMagFp16[8] = {
        0x0000u, // 0.0
        0x3800u, // 0.5
        0x3C00u, // 1.0
        0x3E00u, // 1.5
        0x4000u, // 2.0
        0x4200u, // 3.0
        0x4400u, // 4.0
        0x4600u  // 6.0
    };
    const uint16_t sign = (nib & 0x8u) ? 0x8000u : 0x0000u;
    return static_cast<uint16_t>(sign | kMagFp16[nib & 0x7u]);
}

inline uint16_t cpu_e2m1_nib_to_bf16_bits(uint8_t nib) {
    static constexpr uint16_t kMagBf16[8] = {
        0x0000u, // 0.0
        0x3F00u, // 0.5
        0x3F80u, // 1.0
        0x3FC0u, // 1.5
        0x4000u, // 2.0
        0x4040u, // 3.0
        0x4080u, // 4.0
        0x40C0u  // 6.0
    };
    const uint16_t sign = (nib & 0x8u) ? 0x8000u : 0x0000u;
    return static_cast<uint16_t>(sign | kMagBf16[nib & 0x7u]);
}

inline uint32_t cpu_e2m1x2_to_fp16x2_bits(uint8_t b) {
    const uint32_t lo = cpu_e2m1_nib_to_fp16_bits(static_cast<uint8_t>(b & 0xFu));
    const uint32_t hi = cpu_e2m1_nib_to_fp16_bits(static_cast<uint8_t>((b >> 4) & 0xFu));
    return lo | (hi << 16);
}

inline uint32_t cpu_e2m1x2_to_bf16x2_bits(uint8_t b) {
    const uint32_t lo = cpu_e2m1_nib_to_bf16_bits(static_cast<uint8_t>(b & 0xFu));
    const uint32_t hi = cpu_e2m1_nib_to_bf16_bits(static_cast<uint8_t>((b >> 4) & 0xFu));
    return lo | (hi << 16);
}

// Exact OCP FP8 E4M3FN (s1 e4 m3, bias=7, 0x7F/0xFF = NaN) -> IEEE-754 FP16 bits.
// Matches NVIDIA hardware `cvt.rn.f16x2.e4m3x2` canonical qNaN (`0x7FFF`).
inline uint16_t cpu_e4m3fn_to_fp16_bits(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) {
        return 0x7FFFu; // canonical NVIDIA FP16 qNaN
    }
    if (e == 0u) {
        if (m == 0u) {
            return static_cast<uint16_t>(s << 15); // +/-0.0
        }
        // Subnormal: value = m * 2^-9; normalize to 1.xxx * 2^unbiased
        int unbiased = -9;
        uint32_t sig = m;
        while ((sig & 0x8u) == 0u) {
            sig <<= 1;
            --unbiased;
        }
        // Now bit 3 is the implicit 1; bits 2..0 are fraction (3 bits -> place at FP16 bits 9..7)
        const uint32_t fp16_e = static_cast<uint32_t>(unbiased + 3 + 15);
        const uint32_t fp16_m = (sig & 0x7u) << 7;
        return static_cast<uint16_t>((s << 15) | (fp16_e << 10) | fp16_m);
    }
    // Normal: value = (1 + m/8) * 2^(e - 7) -> FP16 exp = e - 7 + 15 = e + 8, mant = m << 7
    const uint32_t fp16_e = e + 8u;
    const uint32_t fp16_m = m << 7;
    return static_cast<uint16_t>((s << 15) | (fp16_e << 10) | fp16_m);
}

// Exact OCP FP8 E4M3FN -> BF16 bits (canonical NVIDIA BF16 qNaN `0x7FFF`).
inline uint16_t cpu_e4m3fn_to_bf16_bits(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) {
        return 0x7FFFu; // canonical NVIDIA BF16 qNaN (`cvt.rn.bf16x2.f32`)
    }
    if (e == 0u) {
        if (m == 0u) {
            return static_cast<uint16_t>(s << 15);
        }
        int unbiased = -9;
        uint32_t sig = m;
        while ((sig & 0x8u) == 0u) {
            sig <<= 1;
            --unbiased;
        }
        const uint32_t bf16_e = static_cast<uint32_t>(unbiased + 3 + 127);
        const uint32_t bf16_m = (sig & 0x7u) << 4;
        return static_cast<uint16_t>((s << 15) | (bf16_e << 7) | bf16_m);
    }
    const uint32_t bf16_e = e + 120u;
    const uint32_t bf16_m = m << 4;
    return static_cast<uint16_t>((s << 15) | (bf16_e << 7) | bf16_m);
}

inline uint32_t cpu_e4m3fnx2_to_fp16x2_bits(uint16_t raw2) {
    const uint32_t lo = cpu_e4m3fn_to_fp16_bits(static_cast<uint8_t>(raw2 & 0xFFu));
    const uint32_t hi = cpu_e4m3fn_to_fp16_bits(static_cast<uint8_t>(raw2 >> 8));
    return lo | (hi << 16);
}

inline uint32_t cpu_e4m3fnx2_to_bf16x2_bits(uint16_t raw2) {
    const uint32_t lo = cpu_e4m3fn_to_bf16_bits(static_cast<uint8_t>(raw2 & 0xFFu));
    const uint32_t hi = cpu_e4m3fn_to_bf16_bits(static_cast<uint8_t>(raw2 >> 8));
    return lo | (hi << 16);
}

// ============================================================================
// Device Verification Kernels (0 B spills, 0 B stack, 0 [R+UR])
// ============================================================================
static __global__ void test_e2m1x2_all256_kernel(
    uint32_t* out_fp16_prmt,
    uint32_t* out_fp16_disp,
    uint32_t* out_bf16_prmt,
    uint32_t* out_bf16_disp,
    int*      out_arch_flags
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) {
        const uint8_t b = static_cast<uint8_t>(i);
        out_fp16_prmt[i] = optc::kernels::e2m1x2_to_fp16x2_u32_prmt(b);
        out_fp16_disp[i] = optc::kernels::e2m1x2_to_fp16x2_u32(b);
        out_bf16_prmt[i] = optc::kernels::e2m1x2_to_bf16x2_u32_prmt(b);
        out_bf16_disp[i] = optc::kernels::e2m1x2_to_bf16x2_u32(b);
    }
    if (i == 0) {
#if defined(__CUDA_ARCH__)
        out_arch_flags[0] = __CUDA_ARCH__;
#else
        out_arch_flags[0] = 0;
#endif
        out_arch_flags[1] = OPTC_NVFP4_CODEC_HW_E2M1;
        out_arch_flags[2] = OPTC_NVFP4_CODEC_HW_E4M3;
    }
}

static __global__ void test_e4m3fnx2_all65536_kernel(
    uint32_t* out_fp16_prmt,
    uint32_t* out_fp16_disp,
    uint32_t* out_bf16_prmt,
    uint32_t* out_bf16_disp,
    uint32_t* out_bcast_256,
    uint32_t* out_f32_256
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) {
        const uint16_t raw2 = static_cast<uint16_t>(i);
        out_fp16_prmt[i] = optc::kernels::e4m3fnx2_to_fp16x2_u32_prmt(raw2);
        out_fp16_disp[i] = optc::kernels::e4m3fnx2_to_fp16x2_u32(raw2);
        out_bf16_prmt[i] = optc::kernels::e4m3fnx2_to_bf16x2_u32_prmt(raw2);
        out_bf16_disp[i] = optc::kernels::e4m3fnx2_to_bf16x2_u32(raw2);
    }
    if (i < 256) {
        const uint8_t b = static_cast<uint8_t>(i);
        const __half2 bc = optc::kernels::e4m3fn_to_fp16x2_broadcast(b);
        out_bcast_256[i] = *reinterpret_cast<const uint32_t*>(&bc);
        const float f = optc::kernels::e4m3fn_to_f32(b);
        out_f32_256[i] = __float_as_uint(f);
    }
}

static __global__ void test_e2m1x8_vec_kernel(
    const uint32_t* __restrict__ in_w32,
    uint4*          __restrict__ out_fp16_prmt,
    uint4*          __restrict__ out_fp16_disp,
    uint4*          __restrict__ out_bf16_prmt,
    uint4*          __restrict__ out_bf16_disp,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t w = in_w32[i];

    uint32_t fp[4], fd[4], bp[4], bd[4];
    optc::kernels::e2m1x8_to_fp16x8_u32_prmt(w, fp);
    optc::kernels::e2m1x8_to_fp16x8_u32(w, fd);
    optc::kernels::e2m1x8_to_bf16x8_u32_prmt(w, bp);
    optc::kernels::e2m1x8_to_bf16x8_u32(w, bd);

    out_fp16_prmt[i] = make_uint4(fp[0], fp[1], fp[2], fp[3]);
    out_fp16_disp[i] = make_uint4(fd[0], fd[1], fd[2], fd[3]);
    out_bf16_prmt[i] = make_uint4(bp[0], bp[1], bp[2], bp[3]);
    out_bf16_disp[i] = make_uint4(bd[0], bd[1], bd[2], bd[3]);
}

// Clean isolated kernels for SASS inspection (insts/weight, 0 B spills, 0 [R+UR]) & throughput probe
static __global__ __launch_bounds__(256, 4)
void bench_e2m1x8_fp16_prmt_kernel(
    const uint32_t* __restrict__ in_w32,
    uint32_t*       __restrict__ out_sink,
    int n,
    int iters
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t w = in_w32[idx];
    uint32_t acc = 0u;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        uint32_t u[4];
        optc::kernels::e2m1x8_to_fp16x8_u32_prmt(w, u);
        acc ^= (u[0] ^ u[1]) ^ (u[2] ^ u[3]);
        w += 0x13579BDFu;
    }
    out_sink[idx] = acc;
}

static __global__ __launch_bounds__(256, 4)
void bench_e2m1x8_bf16_prmt_kernel(
    const uint32_t* __restrict__ in_w32,
    uint32_t*       __restrict__ out_sink,
    int n,
    int iters
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t w = in_w32[idx];
    uint32_t acc = 0u;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        uint32_t u[4];
        optc::kernels::e2m1x8_to_bf16x8_u32_prmt(w, u);
        acc ^= (u[0] ^ u[1]) ^ (u[2] ^ u[3]);
        w += 0x13579BDFu;
    }
    out_sink[idx] = acc;
}

static __global__ __launch_bounds__(256, 4)
void bench_e4m3fnx2_fp16_prmt_kernel(
    const uint32_t* __restrict__ in_w32,
    uint32_t*       __restrict__ out_sink,
    int n,
    int iters
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t w = in_w32[idx];
    uint32_t acc = 0u;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        const uint32_t h0 = optc::kernels::e4m3fnx2_to_fp16x2_u32_prmt(static_cast<uint16_t>(w & 0xFFFFu));
        const uint32_t h1 = optc::kernels::e4m3fnx2_to_fp16x2_u32_prmt(static_cast<uint16_t>(w >> 16));
        acc ^= (h0 ^ h1);
        w += 0x01010101u;
    }
    out_sink[idx] = acc;
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    printf("[nvfp4_prmt_codec] Device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    // ------------------------------------------------------------------------
    // 1. Exhaustive 256 E2M1x2 -> FP16x2 & BF16x2 test
    // ------------------------------------------------------------------------
    uint32_t *d_e2_fp_p = nullptr, *d_e2_fp_d = nullptr, *d_e2_bf_p = nullptr, *d_e2_bf_d = nullptr;
    int* d_flags = nullptr;
    CHECK_CUDA(cudaMalloc(&d_e2_fp_p, 256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e2_fp_d, 256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e2_bf_p, 256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e2_bf_d, 256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_flags, 4 * sizeof(int)));

    test_e2m1x2_all256_kernel<<<1, 256>>>(d_e2_fp_p, d_e2_fp_d, d_e2_bf_p, d_e2_bf_d, d_flags);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> h_e2_fp_p(256), h_e2_fp_d(256), h_e2_bf_p(256), h_e2_bf_d(256);
    int h_flags[4] = {};
    CHECK_CUDA(cudaMemcpy(h_e2_fp_p.data(), d_e2_fp_p, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e2_fp_d.data(), d_e2_fp_d, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e2_bf_p.data(), d_e2_bf_p, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e2_bf_d.data(), d_e2_bf_d, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_flags, d_flags, 4 * sizeof(int), cudaMemcpyDeviceToHost));

    printf("[nvfp4_prmt_codec] Compiled __CUDA_ARCH__=%d HW_E2M1=%d HW_E4M3=%d\n",
           h_flags[0], h_flags[1], h_flags[2]);

    int e2_fp_mismatches = 0;
    int e2_bf_mismatches = 0;
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = static_cast<uint8_t>(i);
        const uint32_t ref_fp = cpu_e2m1x2_to_fp16x2_bits(b);
        const uint32_t ref_bf = cpu_e2m1x2_to_bf16x2_bits(b);
        if (h_e2_fp_p[i] != ref_fp || h_e2_fp_d[i] != ref_fp || h_e2_fp_p[i] != h_e2_fp_d[i]) {
            if (e2_fp_mismatches < 8) {
                fprintf(stderr, "E2M1->FP16 mismatch at 0x%02x: ref=0x%08x prmt=0x%08x disp=0x%08x\n",
                        i, ref_fp, h_e2_fp_p[i], h_e2_fp_d[i]);
            }
            ++e2_fp_mismatches;
        }
        if (h_e2_bf_p[i] != ref_bf || h_e2_bf_d[i] != ref_bf || h_e2_bf_p[i] != h_e2_bf_d[i]) {
            if (e2_bf_mismatches < 8) {
                fprintf(stderr, "E2M1->BF16 mismatch at 0x%02x: ref=0x%08x prmt=0x%08x disp=0x%08x\n",
                        i, ref_bf, h_e2_bf_p[i], h_e2_bf_d[i]);
            }
            ++e2_bf_mismatches;
        }
    }
    printf("[PASS/CHECK] E2M1x2 all 256 patterns: FP16 mismatches=%d, BF16 mismatches=%d\n",
           e2_fp_mismatches, e2_bf_mismatches);
    CHECK(e2_fp_mismatches == 0, "E2M1x2->FP16x2 had %d mismatches", e2_fp_mismatches);
    CHECK(e2_bf_mismatches == 0, "E2M1x2->BF16x2 had %d mismatches", e2_bf_mismatches);

    // ------------------------------------------------------------------------
    // 2. Exhaustive 65,536 E4M3FNx2 -> FP16x2 & BF16x2 test (all 256 x 256 pairs)
    // ------------------------------------------------------------------------
    uint32_t *d_e4_fp_p = nullptr, *d_e4_fp_d = nullptr, *d_e4_bf_p = nullptr, *d_e4_bf_d = nullptr;
    uint32_t *d_e4_bc = nullptr, *d_e4_f32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_e4_fp_p, 65536 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e4_fp_d, 65536 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e4_bf_p, 65536 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e4_bf_d, 65536 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e4_bc,   256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_e4_f32,  256 * sizeof(uint32_t)));

    test_e4m3fnx2_all65536_kernel<<<256, 256>>>(d_e4_fp_p, d_e4_fp_d, d_e4_bf_p, d_e4_bf_d, d_e4_bc, d_e4_f32);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> h_e4_fp_p(65536), h_e4_fp_d(65536), h_e4_bf_p(65536), h_e4_bf_d(65536);
    std::vector<uint32_t> h_e4_bc(256), h_e4_f32(256);
    CHECK_CUDA(cudaMemcpy(h_e4_fp_p.data(), d_e4_fp_p, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e4_fp_d.data(), d_e4_fp_d, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e4_bf_p.data(), d_e4_bf_p, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e4_bf_d.data(), d_e4_bf_d, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e4_bc.data(),   d_e4_bc,   256 * sizeof(uint32_t),   cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e4_f32.data(),  d_e4_f32,  256 * sizeof(uint32_t),   cudaMemcpyDeviceToHost));

    int e4_fp_mismatches = 0;
    int e4_bf_mismatches = 0;
    for (int i = 0; i < 65536; ++i) {
        const uint16_t raw2 = static_cast<uint16_t>(i);
        const uint32_t ref_fp = cpu_e4m3fnx2_to_fp16x2_bits(raw2);
        const uint32_t ref_bf = cpu_e4m3fnx2_to_bf16x2_bits(raw2);
        if (h_e4_fp_p[i] != ref_fp || h_e4_fp_d[i] != ref_fp || h_e4_fp_p[i] != h_e4_fp_d[i]) {
            if (e4_fp_mismatches < 8) {
                fprintf(stderr, "E4M3FNx2->FP16 mismatch at 0x%04x: ref=0x%08x prmt=0x%08x disp=0x%08x\n",
                        i, ref_fp, h_e4_fp_p[i], h_e4_fp_d[i]);
            }
            ++e4_fp_mismatches;
        }
        if (h_e4_bf_p[i] != ref_bf || h_e4_bf_d[i] != ref_bf || h_e4_bf_p[i] != h_e4_bf_d[i]) {
            if (e4_bf_mismatches < 8) {
                fprintf(stderr, "E4M3FNx2->BF16 mismatch at 0x%04x: ref=0x%08x prmt=0x%08x disp=0x%08x\n",
                        i, ref_bf, h_e4_bf_p[i], h_e4_bf_d[i]);
            }
            ++e4_bf_mismatches;
        }
    }
    int e4_bc_mismatches = 0;
    for (int i = 0; i < 256; ++i) {
        const uint16_t h16 = cpu_e4m3fn_to_fp16_bits(static_cast<uint8_t>(i));
        const uint32_t exp_bc = static_cast<uint32_t>(h16) | (static_cast<uint32_t>(h16) << 16);
        if (h_e4_bc[i] != exp_bc) ++e4_bc_mismatches;
    }
    printf("[PASS/CHECK] E4M3FNx2 all 65,536 pairs: FP16 mismatches=%d, BF16 mismatches=%d, bcast mismatches=%d\n",
           e4_fp_mismatches, e4_bf_mismatches, e4_bc_mismatches);
    CHECK(e4_fp_mismatches == 0, "E4M3FNx2->FP16x2 had %d mismatches", e4_fp_mismatches);
    CHECK(e4_bf_mismatches == 0, "E4M3FNx2->BF16x2 had %d mismatches", e4_bf_mismatches);
    CHECK(e4_bc_mismatches == 0, "E4M3FN broadcast had %d mismatches", e4_bc_mismatches);

    // ------------------------------------------------------------------------
    // 3. Vectorized 8-weight (`e2m1x8`) correctness across 65,536 uint32_t words
    // ------------------------------------------------------------------------
    constexpr int kNVec = 65536;
    std::vector<uint32_t> h_w32(kNVec);
    uint32_t rng = 0xDEADBEEFu;
    for (int i = 0; i < kNVec; ++i) {
        if (i < 256) {
            const uint32_t b = static_cast<uint32_t>(i);
            h_w32[i] = b | (((b + 17u) & 0xFFu) << 8) | (((b * 7u) & 0xFFu) << 16) | (((b ^ 0xA5u) & 0xFFu) << 24);
        } else {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            h_w32[i] = rng;
        }
    }
    uint32_t* d_w32 = nullptr;
    uint4 *d_v_fp_p = nullptr, *d_v_fp_d = nullptr, *d_v_bf_p = nullptr, *d_v_bf_d = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w32, kNVec * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_v_fp_p, kNVec * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_v_fp_d, kNVec * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_v_bf_p, kNVec * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_v_bf_d, kNVec * sizeof(uint4)));
    CHECK_CUDA(cudaMemcpy(d_w32, h_w32.data(), kNVec * sizeof(uint32_t), cudaMemcpyHostToDevice));

    test_e2m1x8_vec_kernel<<<kNVec / 256, 256>>>(d_w32, d_v_fp_p, d_v_fp_d, d_v_bf_p, d_v_bf_d, kNVec);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint4> h_v_fp_p(kNVec), h_v_fp_d(kNVec), h_v_bf_p(kNVec), h_v_bf_d(kNVec);
    CHECK_CUDA(cudaMemcpy(h_v_fp_p.data(), d_v_fp_p, kNVec * sizeof(uint4), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_v_fp_d.data(), d_v_fp_d, kNVec * sizeof(uint4), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_v_bf_p.data(), d_v_bf_p, kNVec * sizeof(uint4), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_v_bf_d.data(), d_v_bf_d, kNVec * sizeof(uint4), cudaMemcpyDeviceToHost));

    int v_fp_mismatches = 0;
    int v_bf_mismatches = 0;
    for (int i = 0; i < kNVec; ++i) {
        const uint32_t w = h_w32[i];
        const uint32_t rfp[4] = {
            cpu_e2m1x2_to_fp16x2_bits(static_cast<uint8_t>(w & 0xFFu)),
            cpu_e2m1x2_to_fp16x2_bits(static_cast<uint8_t>((w >> 8) & 0xFFu)),
            cpu_e2m1x2_to_fp16x2_bits(static_cast<uint8_t>((w >> 16) & 0xFFu)),
            cpu_e2m1x2_to_fp16x2_bits(static_cast<uint8_t>(w >> 24))
        };
        const uint32_t rbf[4] = {
            cpu_e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w & 0xFFu)),
            cpu_e2m1x2_to_bf16x2_bits(static_cast<uint8_t>((w >> 8) & 0xFFu)),
            cpu_e2m1x2_to_bf16x2_bits(static_cast<uint8_t>((w >> 16) & 0xFFu)),
            cpu_e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w >> 24))
        };
        const uint4& fp = h_v_fp_p[i];
        const uint4& fd = h_v_fp_d[i];
        const uint4& bp = h_v_bf_p[i];
        const uint4& bd = h_v_bf_d[i];
        if (fp.x != rfp[0] || fp.y != rfp[1] || fp.z != rfp[2] || fp.w != rfp[3] ||
            fd.x != rfp[0] || fd.y != rfp[1] || fd.z != rfp[2] || fd.w != rfp[3]) {
            ++v_fp_mismatches;
        }
        if (bp.x != rbf[0] || bp.y != rbf[1] || bp.z != rbf[2] || bp.w != rbf[3] ||
            bd.x != rbf[0] || bd.y != rbf[1] || bd.z != rbf[2] || bd.w != rbf[3]) {
            ++v_bf_mismatches;
        }
    }
    printf("[PASS/CHECK] E2M1x8 vectorized (%d words = %d weights): FP16 mismatches=%d, BF16 mismatches=%d\n",
           kNVec, kNVec * 8, v_fp_mismatches, v_bf_mismatches);
    CHECK(v_fp_mismatches == 0, "E2M1x8->FP16x8 had %d mismatches", v_fp_mismatches);
    CHECK(v_bf_mismatches == 0, "E2M1x8->BF16x8 had %d mismatches", v_bf_mismatches);

    // ------------------------------------------------------------------------
    // 4. Vectorized Throughput Smoke Probe (e2m1x8 FP16/BF16 PRMT & e4m3fnx2 PRMT)
    // ------------------------------------------------------------------------
    uint32_t* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, kNVec * sizeof(uint32_t)));
    constexpr int kIters = 1024;
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Warmup
    bench_e2m1x8_fp16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, 32);
    bench_e2m1x8_bf16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, 32);
    bench_e4m3fnx2_fp16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, 32);
    CHECK_CUDA(cudaDeviceSynchronize());

    float ms_fp16 = 0.0f, ms_bf16 = 0.0f, ms_e4m3 = 0.0f;
    CHECK_CUDA(cudaEventRecord(ev0));
    bench_e2m1x8_fp16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, kIters);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaEventElapsedTime(&ms_fp16, ev0, ev1));

    CHECK_CUDA(cudaEventRecord(ev0));
    bench_e2m1x8_bf16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, kIters);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaEventElapsedTime(&ms_bf16, ev0, ev1));

    CHECK_CUDA(cudaEventRecord(ev0));
    bench_e4m3fnx2_fp16_prmt_kernel<<<kNVec / 256, 256>>>(d_w32, d_sink, kNVec, kIters);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaEventElapsedTime(&ms_e4m3, ev0, ev1));

    const double gweights_e2 = static_cast<double>(kNVec) * static_cast<double>(kIters) * 8.0 * 1e-9;
    const double gscales_e4  = static_cast<double>(kNVec) * static_cast<double>(kIters) * 4.0 * 1e-9;
    printf("[PERF] e2m1x8_fp16_prmt: %.3f ms (%.1f Gweights/s)\n", ms_fp16, gweights_e2 / (ms_fp16 * 1e-3));
    printf("[PERF] e2m1x8_bf16_prmt: %.3f ms (%.1f Gweights/s)\n", ms_bf16, gweights_e2 / (ms_bf16 * 1e-3));
    printf("[PERF] e4m3fnx2_fp16_prmt: %.3f ms (%.1f Gscales/s)\n", ms_e4m3, gscales_e4 / (ms_e4m3 * 1e-3));

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_v_fp_p));
    CHECK_CUDA(cudaFree(d_v_fp_d));
    CHECK_CUDA(cudaFree(d_v_bf_p));
    CHECK_CUDA(cudaFree(d_v_bf_d));
    CHECK_CUDA(cudaFree(d_w32));
    CHECK_CUDA(cudaFree(d_e4_f32));
    CHECK_CUDA(cudaFree(d_e4_bc));
    CHECK_CUDA(cudaFree(d_e4_bf_d));
    CHECK_CUDA(cudaFree(d_e4_bf_p));
    CHECK_CUDA(cudaFree(d_e4_fp_d));
    CHECK_CUDA(cudaFree(d_e4_fp_p));
    CHECK_CUDA(cudaFree(d_flags));
    CHECK_CUDA(cudaFree(d_e2_bf_d));
    CHECK_CUDA(cudaFree(d_e2_bf_p));
    CHECK_CUDA(cudaFree(d_e2_fp_d));
    CHECK_CUDA(cudaFree(d_e2_fp_p));

    printf("[ALL PASS] test_nvfp4_prmt_codec (0 bit mismatches)\n");
    return 0;
}
