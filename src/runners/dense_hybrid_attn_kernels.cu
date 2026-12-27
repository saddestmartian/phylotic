// Dense-Hybrid Attention Kernel TU (`src/runners/dense_hybrid_attn_kernels.cu`, sm_120a, -rdc=false)
// Owns ONLY `dense_hybrid_attn.cuh` (+ transitive SWA/Global NoPE M3 headers) and the
// runner-local `dense_global_kv_only_scatter_kernel` (disjoint from GEMM/DFlash-2 TU!).

#include "dense_hybrid_launchers.hpp"
#include "optc/container.hpp"
#include "dense_hybrid_attn.cuh"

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
