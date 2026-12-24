#pragma once
// Track A Rank 7 (`A5` / `P4`): Self-Contained Blackwell `sm_120a` 2D TMA `BKV=64` Dense K8V8 QSA Prefill
// (`kernels/qsa_tma_prefill_a5.cuh`)
//
// 100% self-contained header (zero `qsa_prefill_k8v8.cuh` include -> zero LNK2005 across isolated TUs!).
// Upgrades `qsa_flash_dense_k8v8_bm_kernel` (`73,728 B` / `1 CTA/SM`, `BKV=32`, sync `uint4` loads) to:
//   - `BM_Q=8, HQ_TILE=8` (`64` rows, `128T` = 4 warps) + **`BKV=64` (`16` K8V8 blocks/tile)**!
//   - **2D TMA `cp.async.bulk.tensor.2d`** (`cuTensorMapEncodeTiled` dynamically resolved via
//     `cudaGetDriverEntryPointByVersion` -> ZERO static `nvcuda.dll`, ZERO `.L2::cache_hint` / `[R+UR]`!):
//       * `globalDim = {256 u32, total_blocks * 2}`, `boxDim = {256 u32, 1}` = 1,024 B/block per TMA issue!
//       * Clean automatic fallback if TMA unsupported/unaligned!
//   - Dynamic SMEM = `49,152 B` + `~1 KB` static = `~50.1 KB <= 50.6 KB` -> **2 CTAs/SM** on RTX 5090!

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cmath>

namespace optc::kernels::qsa_tma_a5 {

using PfnCuTensorMapEncodeTiled = CUresult (CUDAAPI *)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline PfnCuTensorMapEncodeTiled resolve_tma_encode() noexcept {
    static const PfnCuTensorMapEncodeTiled fn = []() -> PfnCuTensorMapEncodeTiled {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        void* raw = nullptr;
        cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &raw, 12000u, cudaEnableDefault, &st) == cudaSuccess &&
            st == cudaDriverEntryPointSuccess && raw != nullptr) {
            return reinterpret_cast<PfnCuTensorMapEncodeTiled>(raw);
        }
#endif
        return nullptr;
    }();
    return fn;
}

inline bool device_supports_tma_sm120() noexcept {
    static std::atomic<uint64_t> s_checked_mask{0ULL};
    static std::atomic<uint64_t> s_ok_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (dev < 64) {
        const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
        if ((s_checked_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return (s_ok_mask.load(std::memory_order_acquire) & bit) != 0ULL;
        }
        int maj = 0;
        const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 12);
        if (ok) s_ok_mask.fetch_or(bit, std::memory_order_relaxed);
        s_checked_mask.fetch_or(bit, std::memory_order_release);
        return ok;
    }
    int maj = 0;
    return (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 12);
}

inline bool build_k8v8_block_tma_map(
    CUtensorMap& out_map,
    const uint32_t* kv_pages_k8v8,
    uint64_t total_kv_rows
) noexcept {
    if (!device_supports_tma_sm120() || kv_pages_k8v8 == nullptr ||
        total_kv_rows == 0ULL || total_kv_rows > 0x7FFFFFFFULL) return false;
    if ((reinterpret_cast<uintptr_t>(kv_pages_k8v8) & 15u) != 0u) return false;
    const auto encode_fn = resolve_tma_encode();
    if (encode_fn == nullptr) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = -1;
    struct TmaMapCacheEntry {
        int dev = -1;
        const uint32_t* ptr = nullptr;
        uint64_t rows = 0ULL;
        CUtensorMap map{};
    };
    static thread_local TmaMapCacheEntry tl_cache[8]{};
    static thread_local uint32_t tl_cursor = 0u;
    for (int i = 0; i < 8; ++i) {
        if (tl_cache[i].ptr == kv_pages_k8v8 && tl_cache[i].rows == total_kv_rows && tl_cache[i].dev == dev) {
            out_map = tl_cache[i].map;
            return true;
        }
    }

    const cuuint64_t global_dim[2]     = {256ULL, static_cast<cuuint64_t>(total_kv_rows)};
    const cuuint64_t global_strides[1] = {1024ULL};
    const cuuint32_t box_dim[2]        = {256u, 1u};
    const cuuint32_t elem_strides[2]   = {1u, 1u};
    if (encode_fn(
            &out_map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2u, const_cast<uint32_t*>(kv_pages_k8v8),
            global_dim, global_strides, box_dim, elem_strides,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    const uint32_t slot = (tl_cursor++) & 7u;
    tl_cache[slot] = {dev, kv_pages_k8v8, total_kv_rows, out_map};
    return true;
}

// Self-contained device helpers matching `qsa_detail` bit-for-bit
__device__ __forceinline__ uint2 unpack_s8x4_to_bf16x4(uint32_t u) {
    const int32_t s0 = static_cast<int8_t>(u & 0xFFu);
    const int32_t s1 = static_cast<int8_t>((u >> 8) & 0xFFu);
    const int32_t s2 = static_cast<int8_t>((u >> 16) & 0xFFu);
    const int32_t s3 = static_cast<int8_t>((u >> 24) & 0xFFu);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(static_cast<float>(s0), static_cast<float>(s1));
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(static_cast<float>(s2), static_cast<float>(s3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b01);
    out.y = *reinterpret_cast<const uint32_t*>(&b23);
    return out;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t quant_e2m1x2_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16 = 0u;
    asm volatile(
        "{ .reg .b8 __qsa_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __qsa_e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__qsa_e2m1_b, 0};                   }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float ax = fabsf(x);
        uint32_t m = (ax < 0.25f) ? 0u : ((ax < 0.75f) ? 1u : ((ax < 1.25f) ? 2u : ((ax < 1.75f) ? 3u :
                     ((ax < 2.5f) ? 4u : ((ax < 3.5f) ? 5u : ((ax < 5.0f) ? 6u : 7u))))));
        return s | m;
    };
    return q1(v0) | (q1(v1) << 4);
#endif
}

__device__ __forceinline__ void emit_mxf4_g16_lane8(
    float a, float b, int lane8, size_t gid,
    uint32_t* __restrict__ X_mxf4_q4, uint8_t* __restrict__ X_mxf4_s1
) {
    float ax = fmaxf(fabsf(a), fabsf(b));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t b_hi = quant_e2m1x2_nodeq(a * inv_sc, b * inv_sc);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
    if (lane8 == 0) {
        *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(pack_hi, pack_hi_other);
        X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

template <int D, bool FUSE_H64_ROT, bool EMIT_MXF4_1T, bool ROUND_BF16>
__device__ __forceinline__ void epilogue_row_chunk64(
    const float* sh_row, const __nv_bfloat16* gate, int gate_row_stride,
    __nv_bfloat16* Y, int t_idx, int Hq, int hq, int lane,
    uint32_t* X_mxf4_q4, uint8_t* X_mxf4_s1
) {
    const size_t y_base = (static_cast<size_t>(t_idx) * Hq + hq) * D;
    const size_t g_base = static_cast<size_t>(t_idx) * gate_row_stride + hq * D;
    const size_t g16_head_base = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4);
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int d_off = ch * 64;
        if constexpr (EMIT_MXF4_1T) {
            const int i0 = lane * 2;
            float a = sh_row[d_off + i0];
            float b = sh_row[d_off + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_base + d_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if constexpr (ROUND_BF16) {
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y + y_base + d_off + i0) = y2;
                const float2 yf = __bfloat1622float2(y2);
                a = yf.x; b = yf.y;
            } else if (Y != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(Y + y_base + d_off + i0) = __floats2bfloat162_rn(a, b);
            }
            const size_t gid = g16_head_base + static_cast<size_t>(ch) * 4 + static_cast<size_t>(lane >> 3);
            emit_mxf4_g16_lane8(a, b, lane & 7, gid, X_mxf4_q4, X_mxf4_s1);
        } else if constexpr (!FUSE_H64_ROT) {
            float v0 = sh_row[d_off + lane];
            float v1 = sh_row[d_off + lane + 32];
            if (gate != nullptr) {
                v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + d_off + lane])));
                v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + d_off + lane + 32])));
            }
            Y[y_base + d_off + lane]      = __float2bfloat16(v0);
            Y[y_base + d_off + lane + 32] = __float2bfloat16(v1);
        } else {
            const int i0 = lane * 2;
            float a = sh_row[d_off + i0];
            float b = sh_row[d_off + i0 + 1];
            if (gate != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_base + d_off + i0);
                const float2 gf = __bfloat1622float2(gv);
                a *= 1.0f / (1.0f + __expf(-gf.x));
                b *= 1.0f / (1.0f + __expf(-gf.y));
            }
            float t0 = a + b, t1 = a - b;
            a = t0; b = t1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                bool hi = (lane & mask) != 0;
                a = hi ? (oa - a) : (a + oa);
                b = hi ? (ob - b) : (b + ob);
            }
            __half* Yh = reinterpret_cast<__half*>(Y) + y_base + d_off + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
        }
    }
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t arrive_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sa), "r"(arrive_cnt) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(sa), "r"(tx_bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "QSA_TMA_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra QSA_TMA_DONE_%=;\n"
        "bra QSA_TMA_WAIT_%=;\n"
        "QSA_TMA_DONE_%=:\n"
        "}\n" :: "r"(sa), "r"(phase) : "memory");
#endif
}

__device__ __forceinline__ void tma_load_2d_row(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t col_u32, int32_t row_idx
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    const uint64_t tmap_u64  = reinterpret_cast<uint64_t>(tmap);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_addr), "l"(tmap_u64), "r"(col_u32), "r"(row_idx), "r"(mbar_addr) : "memory");
#endif
}

template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true, bool USE_TMA = true>
static __global__ __launch_bounds__(128, 2)
void qsa_flash_dense_k8v8_a5_bkv64_kernel(
    const __grid_constant__ CUtensorMap tma_kv,
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_k8v8,
    const float*         __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t*       __restrict__ blk_phys_slots,
    uint32_t*            __restrict__ X_mxf4_q4,
    uint8_t*             __restrict__ X_mxf4_s1
) {
    static_assert(D == 256, "requires D == 256");
    constexpr int BM_Q      = 8;
    constexpr int HQ_TILE   = 8;
    constexpr int BM_ROWS   = BM_Q * HQ_TILE;
    constexpr int N_THREADS = 128;

    const int t0      = static_cast<int>(blockIdx.x) * BM_Q;
    const int hkv     = static_cast<int>(blockIdx.y);
    const int hq_grp  = static_cast<int>(blockIdx.z);
    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * HQ_TILE;
    const int hq_cnt  = min(HQ_TILE, gqa - hq_sub0);
    if (t0 >= T || hkv >= Hkv || hq_sub0 >= gqa) return;

    const int hq_base = hkv * gqa + hq_sub0;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int tl      = lane & 3;

    // Zero static __shared__ so `smem_raw` starts at exact SMEM offset 0x0000 (128B aligned for TMA!).
    // Total dynamic SMEM = 50,176 B (<= 50,688 B -> 2 CTAs/SM on RTX 5090 sm_120a!).
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint4*    sh_Q        = reinterpret_cast<uint4*>(smem_raw + 0);         // 32,768 B (128B aligned)
    uint32_t* sh_raw      = reinterpret_cast<uint32_t*>(smem_raw + 32768);  //  8,192 B (128B aligned for TMA!)
    uint4*    sh_KV       = reinterpret_cast<uint4*>(smem_raw + 40960);     //  8,192 B (128B aligned)
    uint32_t* sh_blk_flat = reinterpret_cast<uint32_t*>(smem_raw + 49152);  //     64 B
    float*    sh_ksc      = reinterpret_cast<float*>(smem_raw + 49216);     //    256 B
    float*    sh_vsc      = reinterpret_cast<float*>(smem_raw + 49472);     //    256 B
    int32_t*  sh_kpos     = reinterpret_cast<int32_t*>(smem_raw + 49728);   //    256 B
    int32_t*  sh_qpos     = reinterpret_cast<int32_t*>(smem_raw + 49984);   //     32 B
    uint64_t* sh_mbar     = reinterpret_cast<uint64_t*>(smem_raw + 50016);  //      8 B

    if constexpr (USE_TMA) {
        if (tid == 0) mbar_init(sh_mbar, 1u);
    }

    for (int idx = tid; idx < BM_ROWS * 32; idx += N_THREADS) {
        const int r  = idx >> 5, c8 = idx & 31;
        const int ql = r / HQ_TILE, hl = r - ql * HQ_TILE;
        const int t_idx = t0 + ql;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (t_idx < T && hl < hq_cnt) {
            val = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + c8 * 8);
        }
        sh_Q[r * 32 + (c8 ^ (r & 7))] = val;
    }
    if (tid < BM_Q) {
        sh_qpos[tid] = (t0 + tid < T) ? pos_ids[t0 + tid] : -1;
    }
    __syncthreads();

    int max_qpos = -1;
    #pragma unroll
    for (int q = 0; q < BM_Q; ++q) max_qpos = max(max_qpos, sh_qpos[q]);
    const int max_causal_len = max_qpos + 1;
    const int total_blks     = (max_causal_len > 0) ? ((max_causal_len + 3) >> 2) : 0;
    const int n_tiles        = (total_blks + 15) >> 4;

    const int row_lo  = warp * 16 + g, row_hi = row_lo + 8;
    const int qpos_lo = sh_qpos[row_lo / HQ_TILE], qpos_hi = sh_qpos[row_hi / HQ_TILE];

    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int a_row     = warp * 16 + (lane & 15);
    const int a_c8_off  = (lane >> 4);
    const int b_row_off = (lane & 7);
    const int b_c8_off  = (lane >> 3) & 1;
    uint32_t mbar_phase = 0u;

    auto load_8blks_raw = [&](int half_b, int is_v, const CUtensorMap* tmap_ptr) {
        if constexpr (USE_TMA) {
            if (tid == 0) {
                uint32_t tx_bytes = 0u;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (sh_blk_flat[half_b * 8 + b] != 0xFFFFFFFFu) tx_bytes += 1024u;
                }
                mbar_arrive_expect_tx(sh_mbar, tx_bytes);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t bf = sh_blk_flat[half_b * 8 + b];
                    if (bf != 0xFFFFFFFFu) {
                        tma_load_2d_row(
                            sh_raw + b * 256, tmap_ptr, sh_mbar, 0,
                            static_cast<int32_t>(bf * 2u + static_cast<uint32_t>(is_v)));
                    }
                }
            }
            mbar_wait_parity(sh_mbar, mbar_phase);
            mbar_phase ^= 1u;
            __syncthreads();
        } else {
            for (int idx = tid; idx < 512; idx += N_THREADS) {
                const int b = idx >> 6, q4 = idx & 63;
                const uint32_t bf = sh_blk_flat[half_b * 8 + b];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (bf != 0xFFFFFFFFu) {
                    v = *reinterpret_cast<const uint4*>(
                        KV_pages_k8v8 + static_cast<size_t>(bf) * 512 + is_v * 256 + q4 * 4);
                }
                reinterpret_cast<uint4*>(sh_raw + b * 256)[q4] = v;
            }
            __syncthreads();
        }
    };

    for (int ti = 0; ti < n_tiles; ++ti) {
        if (tid < 64) {
            const int b_local    = tid >> 2;
            const int tok_in_blk = tid & 3;
            const int blk_id     = ti * 16 + b_local;
            const bool valid_blk = (blk_id < total_blks);
            const int safe_blk   = valid_blk ? blk_id : 0;
            const int phys_blk   = (blk_phys_slots != nullptr && valid_blk)
                ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                : safe_blk;
            const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
            const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            if (tok_in_blk == 0) sh_blk_flat[b_local] = valid_blk ? blk_flat : 0xFFFFFFFFu;
            const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
            sh_kpos[tid] = (kp < max_causal_len) ? kp : -1;
            sh_ksc[tid]  = valid_blk ? (__ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + tok_in_blk) * scale) : 0.0f;
            sh_vsc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tok_in_blk) : 0.0f;
        }
        __syncthreads();

        float s_acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int half_b = 0; half_b < 2; ++half_b) {
            load_8blks_raw(half_b, /*is_v=*/0, &tma_kv);
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                for (int idx = tid; idx < 256; idx += N_THREADS) {
                    const int r = idx >> 3, c16 = idx & 7;
                    const int b_local = r >> 2, tok = r & 3;
                    const uint32_t bf = sh_blk_flat[half_b * 8 + b_local];
                    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                    if (bf != 0xFFFFFFFFu) {
                        raw = *reinterpret_cast<const uint4*>(sh_raw + b_local * 256 + tok * 64 + dh * 32 + c16 * 4);
                    }
                    const uint2 p0 = unpack_s8x4_to_bf16x4(raw.x);
                    const uint2 p1 = unpack_s8x4_to_bf16x4(raw.y);
                    const uint2 p2 = unpack_s8x4_to_bf16x4(raw.z);
                    const uint2 p3 = unpack_s8x4_to_bf16x4(raw.w);
                    sh_KV[r * 16 + ((c16 * 2)     ^ (r & 7))] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                    sh_KV[r * 16 + ((c16 * 2 + 1) ^ (r & 7))] = make_uint4(p2.x, p2.y, p3.x, p3.y);
                }
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 16; ks += 2) {
                    uint32_t a[4];
                    ldmatrix_x4(a, &sh_Q[a_row * 32 + ((dh * 16 + ks + a_c8_off) ^ (a_row & 7))]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int b_row = ni * 8 + b_row_off;
                        uint32_t b[2];
                        ldmatrix_x2(b, &sh_KV[b_row * 16 + ((ks + b_c8_off) ^ (b_row & 7))]);
                        mma_bf16_m16n8k16(s_acc[half_b * 4 + ni], a, b);
                    }
                }
                __syncthreads();
            }
        }

        float t_m0 = -1e30f, t_m1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int k0 = ni * 8 + tl * 2, k1 = k0 + 1;
            const int kp0 = sh_kpos[k0], kp1 = sh_kpos[k1];
            const float ks0 = sh_ksc[k0], ks1 = sh_ksc[k1];
            s_acc[ni][0] = (kp0 >= 0 && kp0 <= qpos_lo) ? (s_acc[ni][0] * ks0) : -1e30f;
            s_acc[ni][1] = (kp1 >= 0 && kp1 <= qpos_lo) ? (s_acc[ni][1] * ks1) : -1e30f;
            s_acc[ni][2] = (kp0 >= 0 && kp0 <= qpos_hi) ? (s_acc[ni][2] * ks0) : -1e30f;
            s_acc[ni][3] = (kp1 >= 0 && kp1 <= qpos_hi) ? (s_acc[ni][3] * ks1) : -1e30f;
            t_m0 = fmaxf(t_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            t_m1 = fmaxf(t_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        t_m0 = fmaxf(t_m0, __shfl_xor_sync(0xffffffffu, t_m0, 1));
        t_m0 = fmaxf(t_m0, __shfl_xor_sync(0xffffffffu, t_m0, 2));
        t_m1 = fmaxf(t_m1, __shfl_xor_sync(0xffffffffu, t_m1, 1));
        t_m1 = fmaxf(t_m1, __shfl_xor_sync(0xffffffffu, t_m1, 2));

        const float new_m0 = fmaxf(row_m0, t_m0);
        const float new_m1 = fmaxf(row_m1, t_m1);
        const float alpha0 = (row_m0 > -1e29f) ? __expf(row_m0 - new_m0) : 0.0f;
        const float alpha1 = (row_m1 > -1e29f) ? __expf(row_m1 - new_m1) : 0.0f;
        row_m0 = new_m0;
        row_m1 = new_m1;

        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;

        float t_l0 = 0.0f, t_l1 = 0.0f;
        uint32_t a_p[4][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int k0 = ni * 8 + tl * 2, k1 = k0 + 1;
            const float vs0 = sh_vsc[k0], vs1 = sh_vsc[k1];
            const float p00 = (s_acc[ni][0] > -1e29f) ? __expf(s_acc[ni][0] - row_m0) : 0.0f;
            const float p01 = (s_acc[ni][1] > -1e29f) ? __expf(s_acc[ni][1] - row_m0) : 0.0f;
            const float p10 = (s_acc[ni][2] > -1e29f) ? __expf(s_acc[ni][2] - row_m1) : 0.0f;
            const float p11 = (s_acc[ni][3] > -1e29f) ? __expf(s_acc[ni][3] - row_m1) : 0.0f;
            t_l0 += p00 + p01;
            t_l1 += p10 + p11;

            const int kc = ni >> 1, rp = ni & 1;
            const __nv_bfloat162 pv0 = __floats2bfloat162_rn(p00 * vs0, p01 * vs1);
            const __nv_bfloat162 pv1 = __floats2bfloat162_rn(p10 * vs0, p11 * vs1);
            a_p[kc][rp * 2 + 0] = *reinterpret_cast<const uint32_t*>(&pv0);
            a_p[kc][rp * 2 + 1] = *reinterpret_cast<const uint32_t*>(&pv1);
        }
        t_l0 += __shfl_xor_sync(0xffffffffu, t_l0, 1);
        t_l0 += __shfl_xor_sync(0xffffffffu, t_l0, 2);
        t_l1 += __shfl_xor_sync(0xffffffffu, t_l1, 1);
        t_l1 += __shfl_xor_sync(0xffffffffu, t_l1, 2);
        row_l0 += t_l0;
        row_l1 += t_l1;

        #pragma unroll
        for (int half_b = 0; half_b < 2; ++half_b) {
            load_8blks_raw(half_b, /*is_v=*/1, &tma_kv);
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                for (int idx = tid; idx < 256; idx += N_THREADS) {
                    const int b_local = idx >> 5, d4 = idx & 31;
                    const uint32_t bf = sh_blk_flat[half_b * 8 + b_local];
                    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                    if (bf != 0xFFFFFFFFu) {
                        raw = *reinterpret_cast<const uint4*>(sh_raw + b_local * 256 + dh * 128 + d4 * 4);
                    }
                    const int c8 = b_local >> 1, half = b_local & 1, d0 = d4 * 4;
                    const uint2 v0 = unpack_s8x4_to_bf16x4(raw.x);
                    const uint2 v1 = unpack_s8x4_to_bf16x4(raw.y);
                    const uint2 v2 = unpack_s8x4_to_bf16x4(raw.z);
                    const uint2 v3 = unpack_s8x4_to_bf16x4(raw.w);
                    reinterpret_cast<uint2*>(&sh_KV[(d0 + 0) * 4 + (c8 ^ (((d0 + 0) >> 1) & 3))])[half] = v0;
                    reinterpret_cast<uint2*>(&sh_KV[(d0 + 1) * 4 + (c8 ^ (((d0 + 1) >> 1) & 3))])[half] = v1;
                    reinterpret_cast<uint2*>(&sh_KV[(d0 + 2) * 4 + (c8 ^ (((d0 + 2) >> 1) & 3))])[half] = v2;
                    reinterpret_cast<uint2*>(&sh_KV[(d0 + 3) * 4 + (c8 ^ (((d0 + 3) >> 1) & 3))])[half] = v3;
                }
                __syncthreads();

                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    const int d_row = ni * 8 + b_row_off;
                    const int sw    = (d_row >> 1) & 3;
                    #pragma unroll
                    for (int kc = 0; kc < 2; ++kc) {
                        uint32_t b[2];
                        ldmatrix_x2(b, &sh_KV[d_row * 4 + ((kc * 2 + b_c8_off) ^ sw)]);
                        mma_bf16_m16n8k16(o_acc[dh * 16 + ni], a_p[half_b * 2 + kc], b);
                    }
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
    const float inv_l0 = 1.0f / fmaxf(row_l0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(row_l1, 1e-12f);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv_l = (half == 0) ? inv_l0 : inv_l1;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            sh_out_w[g * D + dt * 8 + tl * 2 + 0] = o_acc[dt][half * 2 + 0] * inv_l;
            sh_out_w[g * D + dt * 8 + tl * 2 + 1] = o_acc[dt][half * 2 + 1] * inv_l;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int row = warp * 16 + half * 8 + r;
            const int ql  = row / HQ_TILE, hl = row - ql * HQ_TILE;
            const int t_idx = t0 + ql;
            if (t_idx < T && hl < hq_cnt) {
                epilogue_row_chunk64<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>(
                    sh_out_w + r * D, gate, gate_row_stride, Y, t_idx, Hq, hq_base + hl, lane, X_mxf4_q4, X_mxf4_s1);
            }
        }
        __syncwarp();
    }
}

template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
static inline bool launch_qsa_dense_k8v8_a5_bkv64_impl(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k8v8, const float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, int gate_row_stride, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale, cudaStream_t stream,
    const int32_t* blk_phys_slots, uint32_t* X_mxf4_q4, uint8_t* X_mxf4_s1,
    uint64_t kv_total_blocks
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return true;
    if ((Hq % Hkv) != 0) return false;
    const int gqa = Hq / Hkv;
    if (gqa < 8) return false;
    constexpr int kSmemBytes = 50176;
    CUtensorMap tmap{};
    const bool use_tma = (kv_total_blocks > 0ULL) && (kv_total_blocks <= 0x3FFFFFFFULL) &&
        build_k8v8_block_tma_map(tmap, KV_pages_k8v8, kv_total_blocks * 2ULL);

    int dev = 0;
    const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    const uint64_t bit = dev_ok ? (1ULL << static_cast<unsigned>(dev)) : 0ULL;
    dim3 grid((T + 7) / 8, Hkv, (gqa + 7) / 8);
    if (use_tma) {
        static std::atomic<uint64_t> s_attr_tma{0ULL};
        if (!dev_ok || (s_attr_tma.load(std::memory_order_acquire) & bit) == 0ULL) {
            if (cudaFuncSetAttribute(
                    qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                return false;
            }
            (void)cudaFuncSetAttribute(
                qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            if (dev_ok) s_attr_tma.fetch_or(bit, std::memory_order_release);
        }
        qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, true>
            <<<grid, 128, kSmemBytes, stream>>>(
                tmap, Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
    } else {
        static std::atomic<uint64_t> s_attr_fb{0ULL};
        if (!dev_ok || (s_attr_fb.load(std::memory_order_acquire) & bit) == 0ULL) {
            if (cudaFuncSetAttribute(
                    qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                return false;
            }
            (void)cudaFuncSetAttribute(
                qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            if (dev_ok) s_attr_fb.fetch_or(bit, std::memory_order_release);
        }
        qsa_flash_dense_k8v8_a5_bkv64_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false>
            <<<grid, 128, kSmemBytes, stream>>>(
                tmap, Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
    }
    return true;
}

} // namespace optc::kernels::qsa_tma_a5
