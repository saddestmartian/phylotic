// Wave M5 Stream B — Global NoPE Tree Attention (`IS_TREE`), 1-Launch 13L PDL Compaction,
// 1M Context (`P = 2048`) & `T = 64` SAM/Warm Split-KV Unit Parity, 10x Graph Determinism,
// and Paired Cold-L2 Microbenchmark (`tests/test_muse_wave_m5_global_tree.cu`).

#include "dense_global_attn_m3.cuh"
#include "dense_hybrid_attn.cuh"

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
// Deterministic GPU Data Generators & Exact FP32 Tree/Linear Reference
// ============================================================================
__device__ __forceinline__ float hash_sym(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

static __global__ void fill_q_gate_kernel(
    __nv_bfloat16* Q, __nv_bfloat16* Gate,
    int T, int Hq, int gate_stride, uint32_t seed
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= T || h >= Hq) return;

    const uint32_t key = seed ^ (static_cast<uint32_t>(t) * 2654435761u)
                              ^ (static_cast<uint32_t>(h) * 2246822519u)
                              ^ (static_cast<uint32_t>(d) * 3266489917u);
    float qv = hash_sym(key) * 1.35f;
    qv += 0.35f * sinf(static_cast<float>((t + h * 3 + d) & 63) * 0.2f);

    __shared__ float sh_ss[4];
    float ss = qv * qv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_ss[d >> 5] = ss;
    __syncthreads();
    const float tot_ss = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
    qv *= rsqrtf(tot_ss * (1.0f / 128.0f) + 1e-5f);

    Q[(static_cast<size_t>(t) * Hq + h) * 128 + d] = __float2bfloat16(qv);
    if (Gate != nullptr) {
        const float gv = hash_sym(key ^ 0x9E3779B9u) * 2.0f;
        Gate[static_cast<size_t>(t) * gate_stride + static_cast<size_t>(h) * 128 + d] = __float2bfloat16(gv);
    }
}

// Populate physical page `phys_page` directly (512 tokens x Hkv heads) for all active KV modes.
static __global__ void fill_physical_pages_kernel(
    __nv_bfloat16* K_bf16, __nv_bfloat16* V_bf16,
    uint32_t* KV_k8v8, float* KV_k8v8_sc,
    uint32_t* KV_k4v4, float* KV_k4v4_sc,
    const int32_t* phys_page_list,
    int n_phys_pages, int Hkv, uint32_t seed
) {
    const int idx  = static_cast<int>(blockIdx.x);
    const int p_i  = idx >> 9;
    const int slot = idx & 511;
    const int hkv  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (p_i >= n_phys_pages || hkv >= Hkv) return;

    const int page_id = phys_page_list[p_i];
    const int pos_tag = page_id * 512 + slot;
    const int d0 = lane * 4;
    float kf[4], vf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        const uint32_t kk = seed ^ (static_cast<uint32_t>(pos_tag) * 73856093u)
                                 ^ (static_cast<uint32_t>(hkv) * 19349663u)
                                 ^ (static_cast<uint32_t>(d) * 83492791u);
        kf[i] = hash_sym(kk) + 0.35f * sinf(static_cast<float>((pos_tag + hkv * 5 + d) & 63) * 0.2f);
        if ((pos_tag & 1023) == 17) kf[i] += 0.8f * cosf(static_cast<float>(d) * 0.15f);
        vf[i] = hash_sym(kk ^ 0x517CC1B7u) * (0.5f + 1.5f * fabsf(hash_sym(static_cast<uint32_t>(pos_tag) * 1664525u + hkv)));
    }
    float ss = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) kf[i] *= inv_rms;

    if (K_bf16 && V_bf16) {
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

    const int blk_in_page = slot >> 2;
    const int tok_in_blk  = slot & 3;
    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;

    if (KV_k8v8 && KV_k8v8_sc) {
        float kamax = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        uint32_t* blk_u32 = KV_k8v8 + blk_idx * 256ULL;
        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            dense_attn_detail::pack4_s8_i32(kf[0], kf[1], kf[2], kf[3], 1.0f / ksc));
        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[i] * (1.0f / vsc)))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            KV_k8v8_sc[blk_idx * 8ULL + tok_in_blk]        = ksc;
            KV_k8v8_sc[blk_idx * 8ULL + 4ULL + tok_in_blk] = vsc;
        }
    }

    if (KV_k4v4 && KV_k4v4_sc) {
        float kr[4] = {kf[0], kf[1], kf[2], kf[3]};
        float vr[4] = {vf[0], vf[1], vf[2], vf[3]};
        dense_attn_detail::wht128_warp_4(kr, lane);
        dense_attn_detail::wht128_warp_4(vr, lane);
        const float ksc = dense_attn_detail::compute_k4v4_scale_128_warp_4(kr);
        const float vsc = dense_attn_detail::compute_k4v4_scale_128_warp_4(vr);
        uint16_t* blk_u16 = reinterpret_cast<uint16_t*>(KV_k4v4 + blk_idx * 128ULL);
        blk_u16[tok_in_blk * 32 + lane]       = dense_attn_detail::pack4_s4_u16(kr, 1.0f / ksc);
        blk_u16[128 + tok_in_blk * 32 + lane] = dense_attn_detail::pack4_s4_u16(vr, 1.0f / vsc);
        if (lane == 0) {
            KV_k4v4_sc[blk_idx * 8ULL + tok_in_blk]        = ksc;
            KV_k4v4_sc[blk_idx * 8ULL + 4ULL + tok_in_blk] = vsc;
        }
    }
}

// Exact FP32 GPU Reference Kernel supporting BOTH linear causal and Tree (`IS_TREE=true`)
template <int KV_MODE, bool IS_TREE>
static __global__ void exact_fp32_global_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ K_bf16,
    const __nv_bfloat16* __restrict__ V_bf16,
    const uint32_t*      __restrict__ KV_q,
    const float*         __restrict__ KV_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,         // used when !IS_TREE
    const int32_t*       __restrict__ d_anchor_pos,    // used when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask, // used when IS_TREE
    float*               __restrict__ Out_f32,         // [T, Hq, 128]
    int T, int Hq, int Hkv, int gate_stride, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int d0  = lane * 4;
    const int anchor_pos = IS_TREE ? d_anchor_pos[0] : 0;
    const uint32_t anc_mask = IS_TREE ? d_ancestor_mask[t] : 0u;
    const int key_end = IS_TREE ? (anchor_pos + T) : (pos_ids[t] + 1);

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    float qf[4] = {q0.x, q0.y, q1.x, q1.y};
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        dense_attn_detail::wht128_warp_4(qf, lane);
    }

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
        float kf[4], vf[4];
        if constexpr (KV_MODE == DENSE_KV_BF16) {
            const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512ULL) + slot) * 128ULL + d0;
            const uint2 kr = *reinterpret_cast<const uint2*>(K_bf16 + off);
            const uint2 vr = *reinterpret_cast<const uint2*>(V_bf16 + off);
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vr);
            const float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
            const float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);
            kf[0] = k0.x; kf[1] = k0.y; kf[2] = k1.x; kf[3] = k1.y;
            vf[0] = v0.x; vf[1] = v0.y; vf[2] = v1.x; vf[3] = v1.y;
        } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
            const int blk_in_page = slot >> 2;
            const int tok_in_blk  = slot & 3;
            const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
            const uint32_t* blk_u32 = KV_q + blk_idx * 256ULL;
            const float ksc = KV_sc[blk_idx * 8ULL + tok_in_blk];
            const float vsc = KV_sc[blk_idx * 8ULL + 4ULL + tok_in_blk];
            const uint32_t kp = blk_u32[tok_in_blk * 32 + lane];
            kf[0] = static_cast<float>(static_cast<int8_t>(kp & 0xFFu)) * ksc;
            kf[1] = static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFFu)) * ksc;
            kf[2] = static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFFu)) * ksc;
            kf[3] = static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFFu)) * ksc;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(blk_u32 + 128);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                vf[i] = static_cast<float>(static_cast<int8_t>(vb[(d0 + i) * 4 + tok_in_blk])) * vsc;
            }
        } else {
            const int blk_in_page = slot >> 2;
            const int tok_in_blk  = slot & 3;
            const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
            const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_q + blk_idx * 128ULL);
            const float ksc = KV_sc[blk_idx * 8ULL + tok_in_blk];
            const float vsc = KV_sc[blk_idx * 8ULL + 4ULL + tok_in_blk];
            dense_attn_detail::unpack4_u4_to_f32(blk_u16[tok_in_blk * 32 + lane], kf);
            dense_attn_detail::unpack4_u4_to_f32(blk_u16[128 + tok_in_blk * 32 + lane], vf);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { kf[i] *= ksc; vf[i] *= vsc; }
        }
        float dot = fmaf(qf[0], kf[0], fmaf(qf[1], kf[1], fmaf(qf[2], kf[2], qf[3] * kf[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
        const float m_new = fmaxf(m_i, dot);
        const float al    = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w     = expf(dot - m_new);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fmaf(w, vf[i], o[i] * al);
        l_i = l_i * al + w;
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        dense_attn_detail::wht128_warp_4(o, lane);
    }
    if (Gate != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate + static_cast<size_t>(t) * gate_stride + static_cast<size_t>(hq) * 128 + d0);
        const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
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

static __global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t tag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(tag, tag + 1u, tag + 2u, tag + 3u);
    }
}

struct ErrorMetrics {
    double rel_l2 = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
    int    n_nan = 0;
};

ErrorMetrics compare_bf16_vs_f32(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref) {
    ErrorMetrics m;
    double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++m.n_nan;
            continue;
        }
        const double diff = static_cast<double>(g) - static_cast<double>(r);
        num += diff * diff;
        den += static_cast<double>(r) * static_cast<double>(r);
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
        m.max_abs = std::max(m.max_abs, std::abs(diff));
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    return m;
}

// Build valid topological tree ancestor masks from parent_idx[0..B-1]
std::vector<uint32_t> build_ancestor_masks(const std::vector<int>& parents) {
    const int B = static_cast<int>(parents.size());
    std::vector<uint32_t> masks(B, 0u);
    for (int i = 0; i < B; ++i) {
        uint32_t m = (1u << i);
        if (parents[i] >= 0) {
            CHECK(parents[i] < i, "Tree must be topological: parent[%d]=%d", i, parents[i]);
            m |= masks[parents[i]];
        }
        masks[i] = m;
    }
    return masks;
}

const char* mode_name(int mode) {
    if (mode == 0) return "BF16";
    if (mode == 1) return "K8V8";
    return "K4V4";
}

// ============================================================================
// TEST 1: Tree Decode Parity (BF16 / K8V8 / K4V4, B=1/8/16, multi-branch trees,
//         4-tok block & 512-tok page boundary crossings, gated & ungated,
//         Muse-30B 32Q/2KV & muse_mini 4Q/2KV)
// ============================================================================
void test_tree_decode_parity() {
    printf("\n=== [TEST 1] Global NoPE Tree Decode Parity (BF16/K8V8/K4V4, B=1/8/16) ===\n");

    constexpr int P_phys = 16; // 8192 tokens
    constexpr int Hkv = 2;
    const float scale = 3.87f / std::sqrt(128.0f);

    // Permuted logical -> physical page table to verify page_table indirection!
    std::vector<int32_t> h_pt(P_phys);
    std::vector<int32_t> h_phys_list(P_phys);
    for (int p = 0; p < P_phys; ++p) {
        h_pt[p] = (p * 5 + 3) % P_phys;
        h_phys_list[p] = p;
    }

    int32_t *d_pt = nullptr, *d_phys_list = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt, P_phys * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phys_list, P_phys * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), P_phys * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_phys_list, h_phys_list.data(), P_phys * sizeof(int32_t), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_K_bf16 = nullptr, *d_V_bf16 = nullptr;
    uint32_t *d_KV_k8 = nullptr, *d_KV_k4 = nullptr;
    float *d_sc_k8 = nullptr, *d_sc_k4 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_K_bf16, static_cast<size_t>(P_phys) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_bf16, static_cast<size_t>(P_phys) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV_k8,  static_cast<size_t>(P_phys) * Hkv * 128ULL * 256ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k8,  static_cast<size_t>(P_phys) * Hkv * 128ULL * 8ULL   * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_KV_k4,  static_cast<size_t>(P_phys) * Hkv * 128ULL * 128ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k4,  static_cast<size_t>(P_phys) * Hkv * 128ULL * 8ULL   * sizeof(float)));

    fill_physical_pages_kernel<<<dim3(P_phys * 512, Hkv), 32>>>(
        d_K_bf16, d_V_bf16, d_KV_k8, d_sc_k8, d_KV_k4, d_sc_k4, d_phys_list, P_phys, Hkv, 0x12345678u);
    CHECK_CUDA(cudaDeviceSynchronize());

    const int max_T = 16;
    const int max_Hq = 32;
    const int gate_stride = max_Hq * 128 + 512; // non-trivial strided Gate!
    __nv_bfloat16 *d_Q = nullptr, *d_Gate = nullptr, *d_Out = nullptr;
    float *d_Ref = nullptr;
    int32_t *d_anchor = nullptr, *d_pos_lin = nullptr;
    uint32_t *d_anc_mask = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = dense_global_m3_scratch_bytes(64, max_Hq, 170);
    CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(max_T) * max_Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Gate, static_cast<size_t>(max_T) * gate_stride * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out, static_cast<size_t>(max_T) * max_Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ref, static_cast<size_t>(max_T) * max_Hq * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_lin, max_T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc_mask, max_T * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));

    // Tree topologies:
    //  1) T=1 single root
    //  2) B=8 bushy multi-branch tree (root -> 3 children, forks at depth 1 & 2)
    //  3) B=16 deep+wide multi-branch tree (multiple siblings at every depth)
    //  4) B=16 pure linear chain (also verifies exact match with linear decode!)
    struct TreeCase {
        const char* name;
        std::vector<int> parents;
        bool is_linear;
    };
    const std::vector<TreeCase> trees = {
        {"T1_root",    {-1}, false},
        {"B8_branch",  {-1, 0, 0, 1, 1, 2, 3, 5}, false},
        {"B16_branch", {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 9, 11, 13}, false},
        {"B16_linear", {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, true},
    };
    // Critical anchor_pos values: 0, mid-4-tok block (2), BKV=32/64 boundary (61),
    // 512-tok page boundary aligned (508) & unaligned (510), multi-split history (4093)
    const int anchor_list[] = {0, 2, 61, 508, 510, 4093};
    const int hq_list[] = {32, 4}; // Muse-30B (gqa=16, NW=8) and muse_mini (gqa=2, NW=4)

    int total_cases = 0;
    double worst_rel_l2[3] = {0.0, 0.0, 0.0};
    double worst_cos[3]    = {1.0, 1.0, 1.0};

    for (int Hq : hq_list) {
        fill_q_gate_kernel<<<dim3(max_T, Hq), 128>>>(d_Q, d_Gate, max_T, Hq, gate_stride, 0xABCDEF01u + Hq);
        CHECK_CUDA(cudaDeviceSynchronize());

        for (const auto& tc : trees) {
            const int B = static_cast<int>(tc.parents.size());
            const auto h_masks = build_ancestor_masks(tc.parents);
            CHECK_CUDA(cudaMemcpy(d_anc_mask, h_masks.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice));

            for (int anchor_pos : anchor_list) {
                CHECK_CUDA(cudaMemcpy(d_anchor, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
                const bool use_gate = ((anchor_pos & 1) == 0);
                const __nv_bfloat16* gate_ptr = use_gate ? d_Gate : nullptr;
                const int g_stride = use_gate ? gate_stride : 0;

                for (int mode = 0; mode < 3; ++mode) {
                    const size_t n_out = static_cast<size_t>(B) * Hq * 128;
                    CHECK_CUDA(cudaMemset(d_Out, 0, n_out * sizeof(__nv_bfloat16)));

                    bool ok = false;
                    if (mode == 0) {
                        ok = launch_dense_global_decode_tree_m3_bf16(
                            d_Q, gate_ptr, d_K_bf16, d_V_bf16, d_pt, d_anchor, d_anc_mask, d_Out,
                            B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        exact_fp32_global_ref_kernel<DENSE_KV_BF16, true><<<dim3(B, (Hq + 3) / 4), 128>>>(
                            d_Q, gate_ptr, d_K_bf16, d_V_bf16, nullptr, nullptr, d_pt, nullptr, d_anchor, d_anc_mask,
                            d_Ref, B, Hq, Hkv, g_stride, scale);
                    } else if (mode == 1) {
                        ok = launch_dense_global_decode_tree_m3_k8v8(
                            d_Q, gate_ptr, d_KV_k8, d_sc_k8, d_pt, d_anchor, d_anc_mask, d_Out,
                            B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        exact_fp32_global_ref_kernel<DENSE_KV_K8V8, true><<<dim3(B, (Hq + 3) / 4), 128>>>(
                            d_Q, gate_ptr, nullptr, nullptr, d_KV_k8, d_sc_k8, d_pt, nullptr, d_anchor, d_anc_mask,
                            d_Ref, B, Hq, Hkv, g_stride, scale);
                    } else {
                        ok = launch_dense_global_decode_tree_m3_k4v4(
                            d_Q, gate_ptr, d_KV_k4, d_sc_k4, d_pt, d_anchor, d_anc_mask, d_Out,
                            B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        exact_fp32_global_ref_kernel<DENSE_KV_K4V4, true><<<dim3(B, (Hq + 3) / 4), 128>>>(
                            d_Q, gate_ptr, nullptr, nullptr, d_KV_k4, d_sc_k4, d_pt, nullptr, d_anchor, d_anc_mask,
                            d_Ref, B, Hq, Hkv, g_stride, scale);
                    }
                    CHECK(ok, "launch_dense_global_decode_tree_m3 returned false (mode=%s B=%d Hq=%d)", mode_name(mode), B, Hq);
                    CHECK_CUDA(cudaDeviceSynchronize());

                    std::vector<__nv_bfloat16> h_out(n_out);
                    std::vector<float> h_ref(n_out);
                    CHECK_CUDA(cudaMemcpy(h_out.data(), d_Out, n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref, n_out * sizeof(float), cudaMemcpyDeviceToHost));

                    const ErrorMetrics em = compare_bf16_vs_f32(h_out, h_ref);
                    worst_rel_l2[mode] = std::max(worst_rel_l2[mode], em.rel_l2);
                    worst_cos[mode]    = std::min(worst_cos[mode], em.cos_sim);
                    CHECK(em.n_nan == 0 && em.rel_l2 < 0.005 && em.cos_sim > 0.99998,
                          "Tree parity FAIL mode=%s Hq=%d tree=%s anchor=%d gate=%d: rel_L2=%.6f cos=%.7f nan=%d",
                          mode_name(mode), Hq, tc.name, anchor_pos, int(use_gate), em.rel_l2, em.cos_sim, em.n_nan);

                    // For pure linear tree, also verify exact equivalence against linear decode!
                    if (tc.is_linear) {
                        std::vector<int32_t> h_pos(B);
                        for (int i = 0; i < B; ++i) h_pos[i] = anchor_pos + i;
                        CHECK_CUDA(cudaMemcpy(d_pos_lin, h_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
                        CHECK_CUDA(cudaMemset(d_Out, 0, n_out * sizeof(__nv_bfloat16)));
                        bool ok_lin = false;
                        if (mode == 0) {
                            ok_lin = launch_dense_global_decode_m3_bf16(
                                d_Q, gate_ptr, d_K_bf16, d_V_bf16, d_pt, d_pos_lin, d_Out,
                                B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        } else if (mode == 1) {
                            ok_lin = launch_dense_global_decode_m3_k8v8(
                                d_Q, gate_ptr, d_KV_k8, d_sc_k8, d_pt, d_pos_lin, d_Out,
                                B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        } else {
                            ok_lin = launch_dense_global_decode_m3_k4v4(
                                d_Q, gate_ptr, d_KV_k4, d_sc_k4, d_pt, d_pos_lin, d_Out,
                                B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, nullptr, g_stride);
                        }
                        CHECK(ok_lin, "linear decode failed");
                        CHECK_CUDA(cudaDeviceSynchronize());
                        std::vector<__nv_bfloat16> h_lin(n_out);
                        CHECK_CUDA(cudaMemcpy(h_lin.data(), d_Out, n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                        const int cmp = std::memcmp(h_out.data(), h_lin.data(), n_out * sizeof(__nv_bfloat16));
                        CHECK(cmp == 0,
                              "Linear-tree vs Linear-decode NOT bit-exact! mode=%s Hq=%d anchor=%d",
                              mode_name(mode), Hq, anchor_pos);
                    }
                    ++total_cases;
                }
            }
        }
    }

    printf("[PASS] TEST 1: %d tree decode cases PASS (incl. bit-exact linear-tree == linear-decode!)\n", total_cases);
    for (int m = 0; m < 3; ++m) {
        printf("       %s worst rel_L2=%.6f (<0.005), min cos=%.7f (>0.99998)\n",
               mode_name(m), worst_rel_l2[m], worst_cos[m]);
    }

    CHECK_CUDA(cudaFree(d_scratch));
    CHECK_CUDA(cudaFree(d_anc_mask));
    CHECK_CUDA(cudaFree(d_pos_lin));
    CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_Ref));
    CHECK_CUDA(cudaFree(d_Out));
    CHECK_CUDA(cudaFree(d_Gate));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_sc_k4));
    CHECK_CUDA(cudaFree(d_KV_k4));
    CHECK_CUDA(cudaFree(d_sc_k8));
    CHECK_CUDA(cudaFree(d_KV_k8));
    CHECK_CUDA(cudaFree(d_V_bf16));
    CHECK_CUDA(cudaFree(d_K_bf16));
    CHECK_CUDA(cudaFree(d_phys_list));
    CHECK_CUDA(cudaFree(d_pt));
}

// ============================================================================
// TEST 2: 1-Launch 13-Layer PDL Ascending Compaction Bit-Exactness
//   - All 3 KV modes (`BF16`, `K8V8`, `K4V4`)
//   - All `anchor_pos` alignments across 4-tok block & 512-tok page boundary (`0, 508..515`)
//   - All tricky `win_path` patterns (same 4-tok block chain, no-op, cross-page, `n_commit=1..16`)
//   - 100% bit-exact (`memcmp == 0`) across ALL 13 layers x ALL Hkv x ALL pages vs CPU ref!
//   - Also end-to-end: Tree Decode -> Compact -> Subsequent Linear Decode parity!
// ============================================================================
void cpu_compact_bf16(
    std::vector<uint16_t>& K, std::vector<uint16_t>& V,
    const std::vector<int32_t>& pt, int Hkv, int P, const std::vector<int32_t>& win_path
) {
    const int nc = static_cast<int>(win_path.size());
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int k = 0; k < nc; ++k) {
            const int wk = win_path[k];
            if (wk <= k) continue;
            const int sp = P + wk, dp = P + k;
            const size_t soff = (((static_cast<size_t>(pt[sp >> 9]) * Hkv + hkv) * 512ULL) + (sp & 511)) * 128ULL;
            const size_t doff = (((static_cast<size_t>(pt[dp >> 9]) * Hkv + hkv) * 512ULL) + (dp & 511)) * 128ULL;
            std::memcpy(&K[doff], &K[soff], 128 * sizeof(uint16_t));
            std::memcpy(&V[doff], &V[soff], 128 * sizeof(uint16_t));
        }
    }
}

void cpu_compact_k8v8(
    std::vector<uint32_t>& KV_q, std::vector<float>& KV_sc,
    const std::vector<int32_t>& pt, int Hkv, int P, const std::vector<int32_t>& win_path
) {
    const int nc = static_cast<int>(win_path.size());
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int k = 0; k < nc; ++k) {
            const int wk = win_path[k];
            if (wk <= k) continue;
            const int sp = P + wk, dp = P + k;
            const int ss = sp & 511, ds = dp & 511;
            const size_t sbi = (static_cast<size_t>(pt[sp >> 9]) * Hkv + hkv) * 128ULL + (ss >> 2);
            const size_t dbi = (static_cast<size_t>(pt[dp >> 9]) * Hkv + hkv) * 128ULL + (ds >> 2);
            const int sl = ss & 3, dl = ds & 3;
            const uint32_t* su = &KV_q[sbi * 256ULL];
            uint32_t*       du = &KV_q[dbi * 256ULL];
            std::memcpy(&du[dl * 32], &su[sl * 32], 32 * sizeof(uint32_t));
            const uint8_t* sv = reinterpret_cast<const uint8_t*>(su + 128);
            uint8_t*       dv = reinterpret_cast<uint8_t*>(du + 128);
            uint8_t tmp[128];
            for (int d = 0; d < 128; ++d) tmp[d] = sv[d * 4 + sl];
            for (int d = 0; d < 128; ++d) dv[d * 4 + dl] = tmp[d];
            KV_sc[dbi * 8ULL + dl]        = KV_sc[sbi * 8ULL + sl];
            KV_sc[dbi * 8ULL + 4ULL + dl] = KV_sc[sbi * 8ULL + 4ULL + sl];
        }
    }
}

void cpu_compact_k4v4(
    std::vector<uint32_t>& KV_q, std::vector<float>& KV_sc,
    const std::vector<int32_t>& pt, int Hkv, int P, const std::vector<int32_t>& win_path
) {
    const int nc = static_cast<int>(win_path.size());
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int k = 0; k < nc; ++k) {
            const int wk = win_path[k];
            if (wk <= k) continue;
            const int sp = P + wk, dp = P + k;
            const int ss = sp & 511, ds = dp & 511;
            const size_t sbi = (static_cast<size_t>(pt[sp >> 9]) * Hkv + hkv) * 128ULL + (ss >> 2);
            const size_t dbi = (static_cast<size_t>(pt[dp >> 9]) * Hkv + hkv) * 128ULL + (ds >> 2);
            const int sl = ss & 3, dl = ds & 3;
            const uint16_t* su = reinterpret_cast<const uint16_t*>(&KV_q[sbi * 128ULL]);
            uint16_t*       du = reinterpret_cast<uint16_t*>(&KV_q[dbi * 128ULL]);
            std::memcpy(&du[dl * 32],       &su[sl * 32],       32 * sizeof(uint16_t));
            std::memcpy(&du[128 + dl * 32], &su[128 + sl * 32], 32 * sizeof(uint16_t));
            KV_sc[dbi * 8ULL + dl]        = KV_sc[sbi * 8ULL + sl];
            KV_sc[dbi * 8ULL + 4ULL + dl] = KV_sc[sbi * 8ULL + 4ULL + sl];
        }
    }
}

void test_compaction_13l_bit_exact() {
    printf("\n=== [TEST 2] 1-Launch 13-Layer PDL Ascending Compaction (Bit-Exactness) ===\n");

    constexpr int n_layers = 13;
    constexpr int Hkv = 2;
    constexpr int P_phys = 4; // 2048 tokens (covers 508..531 across non-contiguous physical pages!)

    // Non-identity physical page map: logical 0 -> phys 2, logical 1 -> phys 0, logical 2 -> phys 3, logical 3 -> phys 1
    const std::vector<int32_t> h_pt = {2, 0, 3, 1};
    const std::vector<int32_t> h_phys_list = {0, 1, 2, 3};
    int32_t *d_pt = nullptr, *d_phys_list = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt, P_phys * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phys_list, P_phys * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), P_phys * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_phys_list, h_phys_list.data(), P_phys * sizeof(int32_t), cudaMemcpyHostToDevice));

    const size_t bf16_elems = static_cast<size_t>(P_phys) * Hkv * 512ULL * 128ULL;
    const size_t k8_elems   = static_cast<size_t>(P_phys) * Hkv * 128ULL * 256ULL;
    const size_t k4_elems   = static_cast<size_t>(P_phys) * Hkv * 128ULL * 128ULL;
    const size_t sc_elems   = static_cast<size_t>(P_phys) * Hkv * 128ULL * 8ULL;

    std::vector<__nv_bfloat16*> h_K_bf16(n_layers), h_V_bf16(n_layers);
    std::vector<uint32_t*>      h_KV_k8(n_layers), h_KV_k4(n_layers);
    std::vector<float*>         h_sc_k8(n_layers), h_sc_k4(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        CHECK_CUDA(cudaMalloc(&h_K_bf16[l], bf16_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&h_V_bf16[l], bf16_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&h_KV_k8[l],  k8_elems * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&h_sc_k8[l],  sc_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&h_KV_k4[l],  k4_elems * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&h_sc_k4[l],  sc_elems * sizeof(float)));
    }

    __nv_bfloat16 **d_K_bf16_ptrs = nullptr, **d_V_bf16_ptrs = nullptr;
    uint32_t **d_KV_k8_ptrs = nullptr, **d_KV_k4_ptrs = nullptr;
    float **d_sc_k8_ptrs = nullptr, **d_sc_k4_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_K_bf16_ptrs, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_V_bf16_ptrs, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_KV_k8_ptrs,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_sc_k8_ptrs,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_KV_k4_ptrs,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_sc_k4_ptrs,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_K_bf16_ptrs, h_K_bf16.data(), n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_bf16_ptrs, h_V_bf16.data(), n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_KV_k8_ptrs,  h_KV_k8.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc_k8_ptrs,  h_sc_k8.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_KV_k4_ptrs,  h_KV_k4.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc_k4_ptrs,  h_sc_k4.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));

    int32_t *d_anchor = nullptr, *d_nc = nullptr, *d_win = nullptr;
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_win, 32 * sizeof(int32_t)));

    // Stress cases covering:
    // - n_commit = 1 (no-op)
    // - pure identity win_path[k] == k (n_commit = 16)
    // - intra-4-tok-block chain (win_path = {0, 2, 3}: 2->1 then 3->2 inside the EXACT SAME 4-tok block!)
    // - dense overlapping shifts (win_path = {0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})
    // - sparse multi-branch jump across page boundary (win_path = {0, 1, 4, 7, 11, 15})
    // - single jump from leaf (win_path = {0, 15})
    struct CompactCase {
        const char* name;
        std::vector<int32_t> win_path;
    };
    const std::vector<CompactCase> cases = {
        {"nc1_noop",       {0}},
        {"nc16_identity",  {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
        {"nc3_same_blk4",  {0, 2, 3}},
        {"nc4_same_blk4b", {0, 1, 3, 4}},
        {"nc2_far_jump",   {0, 15}},
        {"nc6_branch",     {0, 1, 4, 7, 11, 15}},
        {"nc15_shift1",    {0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
        {"nc8_zigzag",     {0, 3, 5, 6, 9, 10, 12, 15}},
    };
    // Every alignment across 4-tok block AND 512-tok page boundary!
    const int anchors[] = {0, 1, 2, 3, 508, 509, 510, 511, 512, 513, 514, 515};

    // Host snapshots of initial deterministic pool (13 layers)
    std::vector<std::vector<uint16_t>> init_K_bf16(n_layers), init_V_bf16(n_layers);
    std::vector<std::vector<uint32_t>> init_KV_k8(n_layers), init_KV_k4(n_layers);
    std::vector<std::vector<float>>    init_sc_k8(n_layers), init_sc_k4(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        fill_physical_pages_kernel<<<dim3(P_phys * 512, Hkv), 32>>>(
            h_K_bf16[l], h_V_bf16[l], h_KV_k8[l], h_sc_k8[l], h_KV_k4[l], h_sc_k4[l],
            d_phys_list, P_phys, Hkv, 0x77700000u + l * 9973u);
        init_K_bf16[l].resize(bf16_elems);
        init_V_bf16[l].resize(bf16_elems);
        init_KV_k8[l].resize(k8_elems);
        init_sc_k8[l].resize(sc_elems);
        init_KV_k4[l].resize(k4_elems);
        init_sc_k4[l].resize(sc_elems);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int l = 0; l < n_layers; ++l) {
        CHECK_CUDA(cudaMemcpy(init_K_bf16[l].data(), h_K_bf16[l], bf16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(init_V_bf16[l].data(), h_V_bf16[l], bf16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(init_KV_k8[l].data(),  h_KV_k8[l],  k8_elems * sizeof(uint32_t),   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(init_sc_k8[l].data(),  h_sc_k8[l],  sc_elems * sizeof(float),      cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(init_KV_k4[l].data(),  h_KV_k4[l],  k4_elems * sizeof(uint32_t),   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(init_sc_k4[l].data(),  h_sc_k4[l],  sc_elems * sizeof(float),      cudaMemcpyDeviceToHost));
    }

    std::vector<uint16_t> got_bf16(bf16_elems);
    std::vector<uint32_t> got_k8(k8_elems), got_k4(k4_elems);
    std::vector<float>    got_sc(sc_elems);

    int total_checks = 0;
    for (int anchor_pos : anchors) {
        CHECK_CUDA(cudaMemcpy(d_anchor, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (const auto& cc : cases) {
            const int nc = static_cast<int>(cc.win_path.size());
            CHECK_CUDA(cudaMemcpy(d_nc, &nc, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_win, cc.win_path.data(), nc * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Restore clean initial state across all 13 layers
            for (int l = 0; l < n_layers; ++l) {
                CHECK_CUDA(cudaMemcpy(h_K_bf16[l], init_K_bf16[l].data(), bf16_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(h_V_bf16[l], init_V_bf16[l].data(), bf16_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(h_KV_k8[l],  init_KV_k8[l].data(),  k8_elems * sizeof(uint32_t),   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(h_sc_k8[l],  init_sc_k8[l].data(),  sc_elems * sizeof(float),      cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(h_KV_k4[l],  init_KV_k4[l].data(),  k4_elems * sizeof(uint32_t),   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(h_sc_k4[l],  init_sc_k4[l].data(),  sc_elems * sizeof(float),      cudaMemcpyHostToDevice));
            }

            // Launch 1-launch 13-layer compaction for all 3 KV modes!
            launch_dense_global_compact_tree_all_layers(
                d_K_bf16_ptrs, d_V_bf16_ptrs, nullptr, nullptr,
                d_pt, d_anchor, d_nc, d_win, n_layers, Hkv, 0, nullptr);
            launch_dense_global_compact_tree_all_layers(
                nullptr, nullptr, d_KV_k8_ptrs, d_sc_k8_ptrs,
                d_pt, d_anchor, d_nc, d_win, n_layers, Hkv, 1, nullptr);
            launch_dense_global_compact_tree_all_layers(
                nullptr, nullptr, d_KV_k4_ptrs, d_sc_k4_ptrs,
                d_pt, d_anchor, d_nc, d_win, n_layers, Hkv, 2, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());

            // Verify 100% bit-exact match across ALL 13 layers x ALL pages x ALL bytes!
            for (int l = 0; l < n_layers; ++l) {
                // BF16
                auto ref_K = init_K_bf16[l];
                auto ref_V = init_V_bf16[l];
                cpu_compact_bf16(ref_K, ref_V, h_pt, Hkv, anchor_pos, cc.win_path);
                CHECK_CUDA(cudaMemcpy(got_bf16.data(), h_K_bf16[l], bf16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(got_bf16.data(), ref_K.data(), bf16_elems * sizeof(uint16_t)) == 0,
                      "BF16 K compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);
                CHECK_CUDA(cudaMemcpy(got_bf16.data(), h_V_bf16[l], bf16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(got_bf16.data(), ref_V.data(), bf16_elems * sizeof(uint16_t)) == 0,
                      "BF16 V compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);

                // K8V8
                auto ref_k8  = init_KV_k8[l];
                auto ref_sk8 = init_sc_k8[l];
                cpu_compact_k8v8(ref_k8, ref_sk8, h_pt, Hkv, anchor_pos, cc.win_path);
                CHECK_CUDA(cudaMemcpy(got_k8.data(), h_KV_k8[l], k8_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_sc.data(), h_sc_k8[l], sc_elems * sizeof(float),    cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(got_k8.data(), ref_k8.data(), k8_elems * sizeof(uint32_t)) == 0,
                      "K8V8 Q compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);
                CHECK(std::memcmp(got_sc.data(), ref_sk8.data(), sc_elems * sizeof(float)) == 0,
                      "K8V8 SC compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);

                // K4V4
                auto ref_k4  = init_KV_k4[l];
                auto ref_sk4 = init_sc_k4[l];
                cpu_compact_k4v4(ref_k4, ref_sk4, h_pt, Hkv, anchor_pos, cc.win_path);
                CHECK_CUDA(cudaMemcpy(got_k4.data(), h_KV_k4[l], k4_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_sc.data(), h_sc_k4[l], sc_elems * sizeof(float),    cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(got_k4.data(), ref_k4.data(), k4_elems * sizeof(uint32_t)) == 0,
                      "K4V4 Q compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);
                CHECK(std::memcmp(got_sc.data(), ref_sk4.data(), sc_elems * sizeof(float)) == 0,
                      "K4V4 SC compaction mismatch! anchor=%d case=%s layer=%d", anchor_pos, cc.name, l);
            }
            ++total_checks;
        }
    }

    printf("[PASS] TEST 2: %d x 13L x 3 modes = %d layer-compactions 100%% BIT-EXACT (0 differing bytes)!\n",
           total_checks, total_checks * n_layers * 3);

    CHECK_CUDA(cudaFree(d_win));
    CHECK_CUDA(cudaFree(d_nc));
    CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_sc_k4_ptrs));
    CHECK_CUDA(cudaFree(d_KV_k4_ptrs));
    CHECK_CUDA(cudaFree(d_sc_k8_ptrs));
    CHECK_CUDA(cudaFree(d_KV_k8_ptrs));
    CHECK_CUDA(cudaFree(d_V_bf16_ptrs));
    CHECK_CUDA(cudaFree(d_K_bf16_ptrs));
    for (int l = 0; l < n_layers; ++l) {
        CHECK_CUDA(cudaFree(h_sc_k4[l]));
        CHECK_CUDA(cudaFree(h_KV_k4[l]));
        CHECK_CUDA(cudaFree(h_sc_k8[l]));
        CHECK_CUDA(cudaFree(h_KV_k8[l]));
        CHECK_CUDA(cudaFree(h_V_bf16[l]));
        CHECK_CUDA(cudaFree(h_K_bf16[l]));
    }
    CHECK_CUDA(cudaFree(d_phys_list));
    CHECK_CUDA(cudaFree(d_pt));
}

// ============================================================================
// TEST 3: 1M Context (`L = 1,048,576`, `page_id = 2047` REAL physical offset!)
//         + `T = 64` SAM/Warm Split-KV (`S <= 32`) Parity across ALL 3 KV Modes!
// ============================================================================
void test_1m_and_t64_splitkv() {
    printf("\n=== [TEST 3] 1M Context (L=1,048,576, page_id=2047) & T=64 Split-KV Audit ===\n");

    constexpr int P_1M = 2048; // 2048 * 512 = 1,048,576 tokens!
    constexpr int Hq = 32;
    constexpr int Hkv = 2;
    constexpr int T_sam = 64;
    constexpr int B_tree = 16;
    const float scale = 3.87f / std::sqrt(128.0f);

    // Sparse-populated 2048-page table:
    //   - Logical pages 0..2045 map to physical pages 0..7 (minimal population work!)
    //   - Logical page 2046 -> REAL physical page 2046
    //   - Logical page 2047 -> REAL physical page 2047 (tests REAL 64-bit byte offsets > 512 MiB!)
    std::vector<int32_t> h_pt(P_1M);
    for (int lp = 0; lp < P_1M - 2; ++lp) h_pt[lp] = (lp * 3 + 1) & 7;
    h_pt[2046] = 2046;
    h_pt[2047] = 2047;
    const std::vector<int32_t> h_phys_list = {0, 1, 2, 3, 4, 5, 6, 7, 2046, 2047};

    int32_t *d_pt = nullptr, *d_phys_list = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt, P_1M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phys_list, h_phys_list.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), P_1M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_phys_list, h_phys_list.data(), h_phys_list.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_Q = nullptr, *d_Gate = nullptr, *d_Out = nullptr;
    float *d_Ref = nullptr;
    int32_t *d_pos64 = nullptr, *d_anchor = nullptr, *d_nc = nullptr, *d_win = nullptr;
    uint32_t *d_anc_mask = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = dense_global_m3_scratch_bytes(64, Hq, 170);
    // Verify 32.5 MiB fits T=64 x S=32!
    CHECK(dense_global_m3_detail::max_splits_fitting_scratch(64, Hq, scratch_bytes) >= 32,
          "scratch_bytes=%zu does not fit T=64 S=32!", scratch_bytes);

    CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(T_sam) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Gate, static_cast<size_t>(T_sam) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out, static_cast<size_t>(T_sam) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ref, static_cast<size_t>(T_sam) * Hq * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pos64, T_sam * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_win, 32 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc_mask, B_tree * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));

    fill_q_gate_kernel<<<dim3(T_sam, Hq), 128>>>(d_Q, d_Gate, T_sam, Hq, Hq * 128, 0x55AA1234u);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Multi-branch B=16 tree crossing page 2046 -> page 2047 at anchor_pos = 2047*512 - 4 = 1,048,060!
    const int anchor_cross_1m = 2047 * 512 - 4; // 1,048,060..1,048,075 (crosses page 2046->2047!)
    const int anchor_tail_1m  = 1048576 - 16;   // 1,048,560..1,048,575 (exact 1M end of page 2047!)
    const auto h_masks = build_ancestor_masks({-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 9, 11, 13});
    CHECK_CUDA(cudaMemcpy(d_anc_mask, h_masks.data(), B_tree * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // T=64 positions at 1M tail (1,048,512..1,048,575, all in page 2047) & cross-page (1,048,032..1,048,095)
    std::vector<int32_t> h_pos64_1m(T_sam);
    for (int i = 0; i < T_sam; ++i) h_pos64_1m[i] = 1048576 - T_sam + i;

    for (int mode = 0; mode < 3; ++mode) {
        __nv_bfloat16 *d_K_bf16 = nullptr, *d_V_bf16 = nullptr;
        uint32_t *d_KV_q = nullptr;
        float *d_KV_sc = nullptr;

        if (mode == 0) {
            CHECK_CUDA(cudaMalloc(&d_K_bf16, static_cast<size_t>(P_1M) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_V_bf16, static_cast<size_t>(P_1M) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
            fill_physical_pages_kernel<<<dim3(static_cast<int>(h_phys_list.size()) * 512, Hkv), 32>>>(
                d_K_bf16, d_V_bf16, nullptr, nullptr, nullptr, nullptr,
                d_phys_list, static_cast<int>(h_phys_list.size()), Hkv, 0x10101010u);
        } else if (mode == 1) {
            CHECK_CUDA(cudaMalloc(&d_KV_q,  static_cast<size_t>(P_1M) * Hkv * 128ULL * 256ULL * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_KV_sc, static_cast<size_t>(P_1M) * Hkv * 128ULL * 8ULL   * sizeof(float)));
            fill_physical_pages_kernel<<<dim3(static_cast<int>(h_phys_list.size()) * 512, Hkv), 32>>>(
                nullptr, nullptr, d_KV_q, d_KV_sc, nullptr, nullptr,
                d_phys_list, static_cast<int>(h_phys_list.size()), Hkv, 0x20202020u);
        } else {
            CHECK_CUDA(cudaMalloc(&d_KV_q,  static_cast<size_t>(P_1M) * Hkv * 128ULL * 128ULL * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_KV_sc, static_cast<size_t>(P_1M) * Hkv * 128ULL * 8ULL   * sizeof(float)));
            fill_physical_pages_kernel<<<dim3(static_cast<int>(h_phys_list.size()) * 512, Hkv), 32>>>(
                nullptr, nullptr, nullptr, nullptr, d_KV_q, d_KV_sc,
                d_phys_list, static_cast<int>(h_phys_list.size()), Hkv, 0x30303030u);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // (A) 1M-Context B=16 Tree Decode at anchor_tail_1m = 1,048,560 (L = 1,048,576, page_id = 2047!)
        CHECK_CUDA(cudaMemcpy(d_anchor, &anchor_tail_1m, sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t n_tree = static_cast<size_t>(B_tree) * Hq * 128;
        CHECK_CUDA(cudaMemset(d_Out, 0, n_tree * sizeof(__nv_bfloat16)));
        bool ok = false;
        if (mode == 0) {
            ok = launch_dense_global_decode_tree_m3_bf16(
                d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_anchor, d_anc_mask, d_Out,
                B_tree, Hq, Hkv, scale, 170, d_scratch, scratch_bytes);
            exact_fp32_global_ref_kernel<DENSE_KV_BF16, true><<<dim3(B_tree, Hq / 4), 128>>>(
                d_Q, d_Gate, d_K_bf16, d_V_bf16, nullptr, nullptr, d_pt, nullptr, d_anchor, d_anc_mask,
                d_Ref, B_tree, Hq, Hkv, Hq * 128, scale);
        } else if (mode == 1) {
            ok = launch_dense_global_decode_tree_m3_k8v8(
                d_Q, d_Gate, d_KV_q, d_KV_sc, d_pt, d_anchor, d_anc_mask, d_Out,
                B_tree, Hq, Hkv, scale, 170, d_scratch, scratch_bytes);
            exact_fp32_global_ref_kernel<DENSE_KV_K8V8, true><<<dim3(B_tree, Hq / 4), 128>>>(
                d_Q, d_Gate, nullptr, nullptr, d_KV_q, d_KV_sc, d_pt, nullptr, d_anchor, d_anc_mask,
                d_Ref, B_tree, Hq, Hkv, Hq * 128, scale);
        } else {
            ok = launch_dense_global_decode_tree_m3_k4v4(
                d_Q, d_Gate, d_KV_q, d_KV_sc, d_pt, d_anchor, d_anc_mask, d_Out,
                B_tree, Hq, Hkv, scale, 170, d_scratch, scratch_bytes);
            exact_fp32_global_ref_kernel<DENSE_KV_K4V4, true><<<dim3(B_tree, Hq / 4), 128>>>(
                d_Q, d_Gate, nullptr, nullptr, d_KV_q, d_KV_sc, d_pt, nullptr, d_anchor, d_anc_mask,
                d_Ref, B_tree, Hq, Hkv, Hq * 128, scale);
        }
        CHECK(ok, "1M tree decode failed mode=%s", mode_name(mode));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_out(n_tree);
        std::vector<float> h_ref(n_tree);
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_Out, n_tree * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref, n_tree * sizeof(float), cudaMemcpyDeviceToHost));
        ErrorMetrics em_tree = compare_bf16_vs_f32(h_out, h_ref);
        CHECK(em_tree.n_nan == 0 && em_tree.rel_l2 < 0.005 && em_tree.cos_sim > 0.99998,
              "1M Tree B=16 parity FAIL mode=%s: rel_L2=%.6f cos=%.7f nan=%d",
              mode_name(mode), em_tree.rel_l2, em_tree.cos_sim, em_tree.n_nan);

        // (B) 1M-Context T=64 SAM/Warm Split-KV (`S <= 32`) with BOTH M4=1 and M4=0!
        CHECK_CUDA(cudaMemcpy(d_pos64, h_pos64_1m.data(), T_sam * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t n_sam = static_cast<size_t>(T_sam) * Hq * 128;
        if (mode == 0) {
            exact_fp32_global_ref_kernel<DENSE_KV_BF16, false><<<dim3(T_sam, Hq / 4), 128>>>(
                d_Q, d_Gate, d_K_bf16, d_V_bf16, nullptr, nullptr, d_pt, d_pos64, nullptr, nullptr,
                d_Ref, T_sam, Hq, Hkv, Hq * 128, scale);
        } else if (mode == 1) {
            exact_fp32_global_ref_kernel<DENSE_KV_K8V8, false><<<dim3(T_sam, Hq / 4), 128>>>(
                d_Q, d_Gate, nullptr, nullptr, d_KV_q, d_KV_sc, d_pt, d_pos64, nullptr, nullptr,
                d_Ref, T_sam, Hq, Hkv, Hq * 128, scale);
        } else {
            exact_fp32_global_ref_kernel<DENSE_KV_K4V4, false><<<dim3(T_sam, Hq / 4), 128>>>(
                d_Q, d_Gate, nullptr, nullptr, d_KV_q, d_KV_sc, d_pt, d_pos64, nullptr, nullptr,
                d_Ref, T_sam, Hq, Hkv, Hq * 128, scale);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_ref64(n_sam);
        CHECK_CUDA(cudaMemcpy(h_ref64.data(), d_Ref, n_sam * sizeof(float), cudaMemcpyDeviceToHost));

        for (int use_m4 = 1; use_m4 >= 0; --use_m4) {
            optc_set_muse_global_prefill_m4(use_m4 != 0);
            CHECK_CUDA(cudaMemset(d_Out, 0, n_sam * sizeof(__nv_bfloat16)));
            bool ok64 = false;
            if (mode == 0) {
                ok64 = launch_dense_global_prefill_m3_bf16(
                    d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_pos64, d_Out,
                    T_sam, Hq, Hkv, scale, 32, d_scratch, scratch_bytes);
            } else if (mode == 1) {
                ok64 = launch_dense_global_prefill_m3_k8v8(
                    d_Q, d_Gate, d_KV_q, d_KV_sc, d_pt, d_pos64, d_Out,
                    T_sam, Hq, Hkv, scale, 32, d_scratch, scratch_bytes);
            } else {
                ok64 = launch_dense_global_prefill_m3_k4v4(
                    d_Q, d_Gate, d_KV_q, d_KV_sc, d_pt, d_pos64, d_Out,
                    T_sam, Hq, Hkv, scale, 32, d_scratch, scratch_bytes);
            }
            CHECK(ok64, "1M T=64 Split-KV failed mode=%s m4=%d", mode_name(mode), use_m4);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> h_out64(n_sam);
            CHECK_CUDA(cudaMemcpy(h_out64.data(), d_Out, n_sam * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            ErrorMetrics em64 = compare_bf16_vs_f32(h_out64, h_ref64);
            CHECK(em64.n_nan == 0 && em64.rel_l2 < 0.005 && em64.cos_sim > 0.99998,
                  "1M T=64 Split-KV FAIL mode=%s m4=%d: rel_L2=%.6f cos=%.7f nan=%d",
                  mode_name(mode), use_m4, em64.rel_l2, em64.cos_sim, em64.n_nan);
            if (use_m4 == 1) {
                printf("       %s @ 1M (page_id=2047): Tree B=16 rel_L2=%.6f | T=64 Split-KV (M4) rel_L2=%.6f\n",
                       mode_name(mode), em_tree.rel_l2, em64.rel_l2);
            }
        }
        optc_set_muse_global_prefill_m4(true);

        // (C) 1M-offset Compaction crossing REAL physical page 2046 -> 2047!
        const std::vector<int32_t> h_win_1m = {0, 2, 5, 9, 13, 15};
        const int nc = static_cast<int>(h_win_1m.size());
        CHECK_CUDA(cudaMemcpy(d_anchor, &anchor_cross_1m, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_win, h_win_1m.data(), nc * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Copy only pages 2046 & 2047 to host for bit-exact check
        if (mode == 0) {
            const size_t pg_elems = static_cast<size_t>(Hkv) * 512ULL * 128ULL;
            std::vector<uint16_t> hK(2 * pg_elems), hV(2 * pg_elems);
            CHECK_CUDA(cudaMemcpy(hK.data(), d_K_bf16 + 2046ULL * pg_elems, 2 * pg_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hV.data(), d_V_bf16 + 2046ULL * pg_elems, 2 * pg_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            __nv_bfloat16 **d_kp = nullptr, **d_vp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_kp, sizeof(void*)));
            CHECK_CUDA(cudaMalloc(&d_vp, sizeof(void*)));
            CHECK_CUDA(cudaMemcpy(d_kp, &d_K_bf16, sizeof(void*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vp, &d_V_bf16, sizeof(void*), cudaMemcpyHostToDevice));
            launch_dense_global_compact_tree_all_layers(
                d_kp, d_vp, nullptr, nullptr, d_pt, d_anchor, d_nc, d_win, 1, Hkv, 0, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint16_t> gK(2 * pg_elems), gV(2 * pg_elems);
            CHECK_CUDA(cudaMemcpy(gK.data(), d_K_bf16 + 2046ULL * pg_elems, 2 * pg_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gV.data(), d_V_bf16 + 2046ULL * pg_elems, 2 * pg_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            const std::vector<int32_t> pt2 = {0, 1};
            cpu_compact_bf16(hK, hV, pt2, Hkv, 508, h_win_1m);
            CHECK(std::memcmp(gK.data(), hK.data(), 2 * pg_elems * sizeof(uint16_t)) == 0 &&
                  std::memcmp(gV.data(), hV.data(), 2 * pg_elems * sizeof(uint16_t)) == 0,
                  "1M page 2046->2047 BF16 compaction mismatch!");
            CHECK_CUDA(cudaFree(d_vp));
            CHECK_CUDA(cudaFree(d_kp));
        } else {
            const size_t q_pg  = static_cast<size_t>(Hkv) * 128ULL * ((mode == 1) ? 256ULL : 128ULL);
            const size_t sc_pg = static_cast<size_t>(Hkv) * 128ULL * 8ULL;
            std::vector<uint32_t> hQ(2 * q_pg), gQ(2 * q_pg);
            std::vector<float>    hS(2 * sc_pg), gS(2 * sc_pg);
            CHECK_CUDA(cudaMemcpy(hQ.data(), d_KV_q + 2046ULL * q_pg, 2 * q_pg * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hS.data(), d_KV_sc + 2046ULL * sc_pg, 2 * sc_pg * sizeof(float), cudaMemcpyDeviceToHost));
            uint32_t** d_qp = nullptr;
            float**    d_sp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_qp, sizeof(void*)));
            CHECK_CUDA(cudaMalloc(&d_sp, sizeof(void*)));
            CHECK_CUDA(cudaMemcpy(d_qp, &d_KV_q,  sizeof(void*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sp, &d_KV_sc, sizeof(void*), cudaMemcpyHostToDevice));
            launch_dense_global_compact_tree_all_layers(
                nullptr, nullptr, d_qp, d_sp, d_pt, d_anchor, d_nc, d_win, 1, Hkv, mode, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(gQ.data(), d_KV_q + 2046ULL * q_pg, 2 * q_pg * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gS.data(), d_KV_sc + 2046ULL * sc_pg, 2 * sc_pg * sizeof(float), cudaMemcpyDeviceToHost));
            const std::vector<int32_t> pt2 = {0, 1};
            if (mode == 1) cpu_compact_k8v8(hQ, hS, pt2, Hkv, 508, h_win_1m);
            else           cpu_compact_k4v4(hQ, hS, pt2, Hkv, 508, h_win_1m);
            CHECK(std::memcmp(gQ.data(), hQ.data(), 2 * q_pg * sizeof(uint32_t)) == 0 &&
                  std::memcmp(gS.data(), hS.data(), 2 * sc_pg * sizeof(float)) == 0,
                  "1M page 2046->2047 %s compaction mismatch!", mode_name(mode));
            CHECK_CUDA(cudaFree(d_sp));
            CHECK_CUDA(cudaFree(d_qp));
        }

        if (d_K_bf16) CHECK_CUDA(cudaFree(d_K_bf16));
        if (d_V_bf16) CHECK_CUDA(cudaFree(d_V_bf16));
        if (d_KV_q)   CHECK_CUDA(cudaFree(d_KV_q));
        if (d_KV_sc)  CHECK_CUDA(cudaFree(d_KV_sc));
    }

    printf("[PASS] TEST 3: 1M Context (page_id=2047) Tree Decode + T=64 Split-KV (M4=1/0) + Compaction ALL PASS!\n");

    CHECK_CUDA(cudaFree(d_scratch));
    CHECK_CUDA(cudaFree(d_anc_mask));
    CHECK_CUDA(cudaFree(d_win));
    CHECK_CUDA(cudaFree(d_nc));
    CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_pos64));
    CHECK_CUDA(cudaFree(d_Ref));
    CHECK_CUDA(cudaFree(d_Out));
    CHECK_CUDA(cudaFree(d_Gate));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_phys_list));
    CHECK_CUDA(cudaFree(d_pt));
}

// ============================================================================
// TEST 4: 10x CUDA Graph Replay Determinism (`diff_bits == 0`) +
//         Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbench (`64K` Tree vs Linear
//         & 1-Launch 13L PDL Compaction `< 3 us`)
// ============================================================================
void test_graph_determinism_and_bench() {
    printf("\n=== [TEST 4] 10x CUDA Graph Determinism & Paired Cold-L2 64K Microbench ===\n");

    constexpr int P_64K = 128; // 65,536 tokens
    constexpr int Hq = 32;
    constexpr int Hkv = 2;
    constexpr int n_layers = 13;
    const float scale = 3.87f / std::sqrt(128.0f);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    std::vector<int32_t> h_pt(P_64K);
    for (int p = 0; p < P_64K; ++p) h_pt[p] = p;
    int32_t* d_pt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt, P_64K * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), P_64K * sizeof(int32_t), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_K_bf16 = nullptr, *d_V_bf16 = nullptr;
    uint32_t *d_KV_k8 = nullptr, *d_KV_k4 = nullptr;
    float *d_sc_k8 = nullptr, *d_sc_k4 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_K_bf16, static_cast<size_t>(P_64K) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_bf16, static_cast<size_t>(P_64K) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV_k8,  static_cast<size_t>(P_64K) * Hkv * 128ULL * 256ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k8,  static_cast<size_t>(P_64K) * Hkv * 128ULL * 8ULL   * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_KV_k4,  static_cast<size_t>(P_64K) * Hkv * 128ULL * 128ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k4,  static_cast<size_t>(P_64K) * Hkv * 128ULL * 8ULL   * sizeof(float)));

    fill_physical_pages_kernel<<<dim3(P_64K * 512, Hkv), 32, 0, stream>>>(
        d_K_bf16, d_V_bf16, d_KV_k8, d_sc_k8, d_KV_k4, d_sc_k4, d_pt, P_64K, Hkv, 0xCAFEBABEu);

    const int max_T = 64;
    __nv_bfloat16 *d_Q = nullptr, *d_Gate = nullptr, *d_Out = nullptr;
    int32_t *d_pos = nullptr, *d_anchor = nullptr;
    uint32_t *d_anc = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = dense_global_m3_scratch_bytes(64, Hq, 170);
    CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(max_T) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Gate, static_cast<size_t>(max_T) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out, static_cast<size_t>(max_T) * Hq * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pos, max_T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc, 16 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_bytes));

    fill_q_gate_kernel<<<dim3(max_T, Hq), 128, 0, stream>>>(d_Q, d_Gate, max_T, Hq, Hq * 128, 0x99887766u);

    const int anchor_64k = 65536 - 16;
    std::vector<int32_t> h_pos(max_T);
    for (int i = 0; i < max_T; ++i) h_pos[i] = (65536 - max_T) + i;
    const auto h_anc16 = build_ancestor_masks({-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 9, 11, 13});
    CHECK_CUDA(cudaMemcpyAsync(d_anchor, &anchor_64k, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_anc, h_anc16.data(), 16 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos.data(), max_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // (A) 10x CUDA Graph Determinism (`diff_bits == 0`) on Tree B=8, B=16, and T=64 Split-KV
    for (int mode = 0; mode < 3; ++mode) {
        const int batch_list[] = {8, 16, 64};
        for (int B : batch_list) {
            const size_t n_bytes = static_cast<size_t>(B) * Hq * 128 * sizeof(__nv_bfloat16);
            std::vector<uint8_t> ref_bytes(n_bytes), cur_bytes(n_bytes);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            bool ok = false;
            if (B <= 16) {
                if (mode == 0) ok = launch_dense_global_decode_tree_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else if (mode == 1) ok = launch_dense_global_decode_tree_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else ok = launch_dense_global_decode_tree_m3_k4v4(d_Q, d_Gate, d_KV_k4, d_sc_k4, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
            } else {
                if (mode == 0) ok = launch_dense_global_prefill_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 32, d_scratch, scratch_bytes, stream);
                else if (mode == 1) ok = launch_dense_global_prefill_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 32, d_scratch, scratch_bytes, stream);
                else ok = launch_dense_global_prefill_m3_k4v4(d_Q, d_Gate, d_KV_k4, d_sc_k4, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 32, d_scratch, scratch_bytes, stream);
            }
            CHECK(ok, "Graph capture launch returned false");
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int r = 0; r < 10; ++r) {
                CHECK_CUDA(cudaMemsetAsync(d_Out, 0, n_bytes, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(cur_bytes.data(), d_Out, n_bytes, cudaMemcpyDeviceToHost));
                if (r == 0) ref_bytes = cur_bytes;
                else CHECK(std::memcmp(cur_bytes.data(), ref_bytes.data(), n_bytes) == 0,
                           "10x Graph replay determinism FAIL mode=%s B=%d iter=%d", mode_name(mode), B, r);
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }
    }
    printf("[PASS] 10x CUDA Graph replay `diff_bits == 0` across BF16/K8V8/K4V4 (Tree B=8/16 + T=64 Split-KV)!\n");

    // (B) Paired Cold-L2 `CTL1 -> CAND -> CTL2` Microbench @ 64K (Linear vs Tree, B=8 & B=16)
    constexpr size_t flush_bytes = 192ULL * 1024ULL * 1024ULL; // 192 MiB > 2x 96 MiB L2
    constexpr size_t flush_u4 = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto bench_cold_us = [&](auto launch_fn, int iters) -> double {
        std::vector<double> times;
        times.reserve(iters);
        for (int i = 0; i < 4; ++i) launch_fn();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < iters; ++i) {
            flush_l2_kernel<<<static_cast<unsigned int>((flush_u4 + 255) / 256), 256, 0, stream>>>(
                d_flush, flush_u4, static_cast<uint32_t>(i + 1));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            launch_fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    printf("\n--- Paired Cold-L2 64K Decode Bench (CTL=Linear vs CAND=Tree, median us) ---\n");
    for (int mode = 0; mode < 3; ++mode) {
        for (int B : {8, 16}) {
            std::vector<int32_t> h_pos_b(B);
            for (int i = 0; i < B; ++i) h_pos_b[i] = anchor_64k + i;
            CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos_b.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            auto run_lin = [&]() {
                if (mode == 0) launch_dense_global_decode_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else if (mode == 1) launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else launch_dense_global_decode_m3_k4v4(d_Q, d_Gate, d_KV_k4, d_sc_k4, d_pt, d_pos, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
            };
            auto run_tree = [&]() {
                if (mode == 0) launch_dense_global_decode_tree_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else if (mode == 1) launch_dense_global_decode_tree_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
                else launch_dense_global_decode_tree_m3_k4v4(d_Q, d_Gate, d_KV_k4, d_sc_k4, d_pt, d_anchor, d_anc, d_Out, B, Hq, Hkv, scale, 170, d_scratch, scratch_bytes, stream);
            };

            const double ctl1 = bench_cold_us(run_lin, 15);
            const double cand = bench_cold_us(run_tree, 15);
            const double ctl2 = bench_cold_us(run_lin, 15);
            const double ctl_mean = 0.5 * (ctl1 + ctl2);
            const double delta_pct = ((cand - ctl_mean) / ctl_mean) * 100.0;
            printf("  %s B=%2d @ 64K: CTL1=%6.2f us | CAND(Tree)=%6.2f us | CTL2=%6.2f us | delta=%+.2f%%\n",
                   mode_name(mode), B, ctl1, cand, ctl2, delta_pct);
        }
    }

    // (C) 1-Launch 13-Layer PDL Compaction Latency (captured in 100-iter CUDA Graph for sub-us accuracy!)
    printf("\n--- 1-Launch 13-Layer PDL Compaction Latency (n_layers=13, Hkv=2, n_commit=8) ---\n");
    constexpr int P_c = 4;
    std::vector<__nv_bfloat16*> c_K_bf16(n_layers), c_V_bf16(n_layers);
    std::vector<uint32_t*>      c_KV_k8(n_layers), c_KV_k4(n_layers);
    std::vector<float*>         c_sc_k8(n_layers), c_sc_k4(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        CHECK_CUDA(cudaMalloc(&c_K_bf16[l], static_cast<size_t>(P_c) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&c_V_bf16[l], static_cast<size_t>(P_c) * Hkv * 512ULL * 128ULL * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&c_KV_k8[l],  static_cast<size_t>(P_c) * Hkv * 128ULL * 256ULL * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&c_sc_k8[l],  static_cast<size_t>(P_c) * Hkv * 128ULL * 8ULL   * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&c_KV_k4[l],  static_cast<size_t>(P_c) * Hkv * 128ULL * 128ULL * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&c_sc_k4[l],  static_cast<size_t>(P_c) * Hkv * 128ULL * 8ULL   * sizeof(float)));
    }
    __nv_bfloat16 **d_ck = nullptr, **d_cv = nullptr;
    uint32_t **d_ck8 = nullptr, **d_ck4 = nullptr;
    float **d_cs8 = nullptr, **d_cs4 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ck,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_cv,  n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_ck8, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_cs8, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_ck4, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_cs4, n_layers * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_ck,  c_K_bf16.data(), n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cv,  c_V_bf16.data(), n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ck8, c_KV_k8.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cs8, c_sc_k8.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ck4, c_KV_k4.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cs4, c_sc_k4.data(),  n_layers * sizeof(void*), cudaMemcpyHostToDevice));

    int32_t *d_ca = nullptr, *d_cnc = nullptr, *d_cwin = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ca, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cnc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cwin, 32 * sizeof(int32_t)));
    const int c_anchor = 509;
    const int c_nc = 8;
    const int32_t c_win[8] = {0, 2, 4, 6, 8, 10, 12, 15};
    CHECK_CUDA(cudaMemcpy(d_ca, &c_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cnc, &c_nc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cwin, c_win, sizeof(c_win), cudaMemcpyHostToDevice));

    for (int mode = 0; mode < 3; ++mode) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        constexpr int kBatch = 100;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < kBatch; ++i) {
            if (mode == 0) {
                launch_dense_global_compact_tree_all_layers(
                    d_ck, d_cv, nullptr, nullptr, d_pt, d_ca, d_cnc, d_cwin, n_layers, Hkv, 0, stream);
            } else if (mode == 1) {
                launch_dense_global_compact_tree_all_layers(
                    nullptr, nullptr, d_ck8, d_cs8, d_pt, d_ca, d_cnc, d_cwin, n_layers, Hkv, 1, stream);
            } else {
                launch_dense_global_compact_tree_all_layers(
                    nullptr, nullptr, d_ck4, d_cs4, d_pt, d_ca, d_cnc, d_cwin, n_layers, Hkv, 2, stream);
            }
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Warmup
        for (int w = 0; w < 10; ++w) CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<double> us_list;
        for (int r = 0; r < 15; ++r) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            us_list.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(kBatch));
        }
        std::sort(us_list.begin(), us_list.end());
        const double med_us = us_list[us_list.size() / 2];
        printf("  %s 13L Compact (n_commit=8, L2-hot graphed): median = %.3f us (target < 3.0 us)\n",
               mode_name(mode), med_us);

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    CHECK_CUDA(cudaFree(d_cwin));
    CHECK_CUDA(cudaFree(d_cnc));
    CHECK_CUDA(cudaFree(d_ca));
    CHECK_CUDA(cudaFree(d_cs4));
    CHECK_CUDA(cudaFree(d_ck4));
    CHECK_CUDA(cudaFree(d_cs8));
    CHECK_CUDA(cudaFree(d_ck8));
    CHECK_CUDA(cudaFree(d_cv));
    CHECK_CUDA(cudaFree(d_ck));
    for (int l = 0; l < n_layers; ++l) {
        CHECK_CUDA(cudaFree(c_sc_k4[l]));
        CHECK_CUDA(cudaFree(c_KV_k4[l]));
        CHECK_CUDA(cudaFree(c_sc_k8[l]));
        CHECK_CUDA(cudaFree(c_KV_k8[l]));
        CHECK_CUDA(cudaFree(c_V_bf16[l]));
        CHECK_CUDA(cudaFree(c_K_bf16[l]));
    }
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_scratch));
    CHECK_CUDA(cudaFree(d_anc));
    CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_Out));
    CHECK_CUDA(cudaFree(d_Gate));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_sc_k4));
    CHECK_CUDA(cudaFree(d_KV_k4));
    CHECK_CUDA(cudaFree(d_sc_k8));
    CHECK_CUDA(cudaFree(d_KV_k8));
    CHECK_CUDA(cudaFree(d_V_bf16));
    CHECK_CUDA(cudaFree(d_K_bf16));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Wave M5 Stream B Global Tree Test on %s (SM %d.%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_tree_decode_parity();
    test_compaction_13l_bit_exact();
    test_1m_and_t64_splitkv();
    test_graph_determinism_and_bench();

    printf("\n[ALL PASS] Wave M5 Stream B Global Tree Attention + 13L Compaction + 1M/T64 Audit GREEN!\n");
    return 0;
}
