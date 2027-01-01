// Dedicated sm_120a CUDA TU for Cross-Layer KV Sharing (LastKV) Kernels
// (`src/runners/qwen4_lastkv_kernels.cu`)
//
// Compiles all 4 flagship LastKV template geometries (<256,64>, <128,0>, <128,128>, <256,0>),
// Nano per-token split MQA kernels, AND Qwen4 batched paged-KV LastKV kernels under `-rdc=false`
// (0 B spills, 0 B stack, 0 [R+UR]).

#include "optc/lastkv_adapter.hpp"
#include "qsa_lastkv.cuh"

#include <stdexcept>
#include <string>

namespace optc::q4_lastkv {

namespace {

inline kernels::qsa_lastkv::LastKvAdapterDesc to_k_adapter(const LastKvAdapterDesc& a) noexcept {
    kernels::qsa_lastkv::LastKvAdapterDesc d{};
    d.mk_rope_a  = a.mk_rope_a;
    d.mk_rope_b  = a.mk_rope_b;
    d.mk_nope    = a.mk_nope;
    d.mv         = a.mv;
    d.dynq_w1    = a.dynq_w1;
    d.dynq_w3    = a.dynq_w3;
    d.dynq_w2    = a.dynq_w2;
    d.dyno_w1    = a.dyno_w1;
    d.dyno_wq    = a.dyno_wq;
    d.dyno_w2    = a.dyno_w2;
    d.alpha_k    = a.alpha_k;
    d.alpha_v    = a.alpha_v;
    d.cross_head = a.cross_head;
    d.has_dyn    = a.has_dyn;
    d.dyn_rank   = a.dyn_rank;
    d.rope_dim   = a.rope_dim;
    d.nope_dim   = a.nope_dim;
    return d;
}

inline kernels::qsa_lastkv::LastKvZoneConfig to_k_zone(const LastKvZoneConfig& z) noexcept {
    kernels::qsa_lastkv::LastKvZoneConfig k{};
    k.chunk_size           = z.chunk_size;
    k.sink_tokens          = z.sink_tokens;
    k.prev_chunk_mode      = z.prev_chunk_mode;
    k.donor_after_consumer = z.donor_after_consumer;
    k.own_cap_pages        = z.own_cap_pages;
    return k;
}

inline kernels::qsa_lastkv::LastKvCacheView to_k_cache(const LastKvCacheView& c) noexcept {
    kernels::qsa_lastkv::LastKvCacheView k{};
    k.kind          = static_cast<kernels::qsa_lastkv::LastKvStorageKind>(c.kind);
    k.bf16_k        = c.bf16_k;
    k.bf16_v        = c.bf16_v;
    k.quant_kv      = c.quant_kv;
    k.quant_sc      = c.quant_sc;
    k.page_tbl      = c.page_tbl;
    k.tail          = kernels::qsa_k4v4::RollingTailConstView<__half>(
        c.tail_k, c.tail_v, c.tail_page_ids, c.tail_pages);
    return k;
}

inline kernels::qsa_lastkv::LastKvNanoCacheDesc to_k_nano(const LastKvNanoCacheView& c) noexcept {
    kernels::qsa_lastkv::LastKvNanoCacheDesc k{};
    k.kind      = static_cast<kernels::qsa_lastkv::LastKvStorageKind>(c.kind);
    k.k_pages   = c.k_pages;
    k.v_pages   = c.v_pages;
    k.k_scales  = c.k_scales;
    k.v_scales  = c.v_scales;
    k.page_tbl  = c.page_tbl;
    k.max_pages = c.max_pages;
    return k;
}

inline kernels::qsa_lastkv::LastKvScratchView to_k_scratch(const LastKvScratchView& w) noexcept {
    kernels::qsa_lastkv::LastKvScratchView k{};
    k.q_hi0      = w.q_hi0;
    k.q_hi1      = w.q_hi1;
    k.qn_u       = w.qn_u;
    k.qn_flat    = w.qn_flat;
    k.out_own    = w.out_own;
    k.out_h0     = w.out_h0;
    k.out_h1     = w.out_h1;
    k.part_own   = w.part_own;
    k.part_h0    = w.part_h0;
    k.part_h1    = w.part_h1;
    k.part_lse   = w.part_lse;
    k.max_T      = w.max_T;
    k.dec_T_cap  = w.dec_T_cap;
    k.splits_cap = w.splits_cap;
    return k;
}

inline kernels::qsa_lastkv::LastKvBatchPagedPoolDesc to_k_pool(const LastKvBatchPagedPoolView& p) noexcept {
    kernels::qsa_lastkv::LastKvBatchPagedPoolDesc k{};
    k.kind               = static_cast<kernels::qsa_lastkv::LastKvStorageKind>(p.kind);
    k.pool_base          = p.pool_base;
    k.d_block_tables     = p.d_block_tables;
    k.bt_stride          = p.bt_stride;
    k.max_slots          = p.max_slots;
    k.num_layers         = p.num_layers;
    k.donor_pool_layer   = p.donor_pool_layer;
    k.page_tokens        = p.page_tokens;
    k.page_stride_bytes  = p.page_stride_bytes;
    k.layer_stride_bytes = p.layer_stride_bytes;
    k.sub0_offset        = p.sub0_offset;
    k.sub1_offset        = p.sub1_offset;
    return k;
}

inline kernels::qsa_lastkv::LastKvBatchOwnRingDesc to_k_ring(const LastKvBatchOwnRingView& r) noexcept {
    kernels::qsa_lastkv::LastKvBatchOwnRingDesc k{};
    k.kind            = static_cast<kernels::qsa_lastkv::LastKvStorageKind>(r.kind);
    k.sub0_base       = r.sub0_base;
    k.sub1_base       = r.sub1_base;
    k.max_slots       = r.max_slots;
    k.own_cap_pages   = r.own_cap_pages;
    k.sink_pages      = r.sink_pages;
    k.window_pages    = r.window_pages;
    k.sub0_page_bytes = r.sub0_page_bytes;
    k.sub1_page_bytes = r.sub1_page_bytes;
    return k;
}

} // namespace

// ============================================================================
// Existing Qwen4 <256, 64> Launchers (100% ABI & behavior preserved)
// ============================================================================
void launch_qwen4_lastkv_q_only_norm_rope(
    const __nv_bfloat16* QG_in,
    __nv_bfloat16*       Q_out,
    const float*         q_gamma,
    const int32_t*       pos_ids,
    int T, int Hq, float rope_theta, float eps,
    cudaStream_t stream
) {
    if (T <= 0 || Hq <= 0) return;
    kernels::qsa_lastkv::qsa_q_only_norm_rope_kernel<256, 64><<<dim3(T, Hq), 256, 0, stream>>>(
        QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps, 0);
}

void launch_qwen4_lastkv_consumer_attention(
    const __nv_bfloat16*     Q_raw,
    const LastKvCacheView&   own_kv,
    const LastKvCacheView&   donor_kv,
    const LastKvAdapterDesc& adapter,
    const LastKvZoneConfig&  zone,
    const LastKvScratchView& ws,
    const int32_t*           pos_ids,
    const int32_t*           sparse_blocks,
    int                      B_budget,
    const __nv_bfloat16*     gate,
    int                      gate_row_stride,
    __nv_bfloat16*           Y_out,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    const auto k_own = to_k_cache(own_kv);
    const auto k_don = to_k_cache(donor_kv);
    const auto k_ad  = to_k_adapter(adapter);
    const auto k_zn  = to_k_zone(zone);
    const auto k_ws  = to_k_scratch(ws);
    if (fuse_h64_rot) {
        kernels::qsa_lastkv::launch_lastkv_consumer_attention<true, 256, 64>(
            Q_raw, k_own, k_don, k_ad, k_zn, k_ws, pos_ids, sparse_blocks, B_budget,
            gate, gate_row_stride, Y_out, T, Hq, Hkv, stream);
    } else {
        kernels::qsa_lastkv::launch_lastkv_consumer_attention<false, 256, 64>(
            Q_raw, k_own, k_don, k_ad, k_zn, k_ws, pos_ids, sparse_blocks, B_budget,
            gate, gate_row_stride, Y_out, T, Hq, Hkv, stream);
    }
}

// ============================================================================
// 4-Model Fleet Launchers (<256,64>, <128,0>, <128,128>, <256,0>)
// ============================================================================
void launch_fleet_lastkv_q_only_norm_rope(
    const __nv_bfloat16* QG_in,
    __nv_bfloat16*       Q_out,
    const float*         q_gamma,
    const int32_t*       pos_ids,
    int T, int Hq, int head_dim, int rope_rot_dim,
    int q_row_stride,
    float rope_theta, float eps,
    cudaStream_t stream
) {
    if (T <= 0 || Hq <= 0) return;
    if (head_dim == 256 && rope_rot_dim == 64) {
        kernels::qsa_lastkv::qsa_q_only_norm_rope_kernel<256, 64><<<dim3(T, Hq), 256, 0, stream>>>(
            QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps, q_row_stride);
    } else if (head_dim == 128 && rope_rot_dim == 0) {
        kernels::qsa_lastkv::qsa_q_only_norm_rope_kernel<128, 0><<<dim3(T, Hq), 128, 0, stream>>>(
            QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps, q_row_stride);
    } else if (head_dim == 128 && rope_rot_dim == 128) {
        kernels::qsa_lastkv::qsa_q_only_norm_rope_kernel<128, 128><<<dim3(T, Hq), 128, 0, stream>>>(
            QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps, q_row_stride);
    } else if (head_dim == 256 && rope_rot_dim == 0) {
        kernels::qsa_lastkv::qsa_q_only_norm_rope_kernel<256, 0><<<dim3(T, Hq), 256, 0, stream>>>(
            QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps, q_row_stride);
    } else {
        throw std::invalid_argument(
            "launch_fleet_lastkv_q_only_norm_rope: unsupported (head_dim, rope_rot_dim)=(" +
            std::to_string(head_dim) + "," + std::to_string(rope_rot_dim) + ")");
    }
}

void launch_fleet_lastkv_consumer_attention(
    const __nv_bfloat16*     Q_raw,
    const LastKvCacheView&   own_kv,
    const LastKvCacheView&   donor_kv,
    const LastKvAdapterDesc& adapter,
    const LastKvZoneConfig&  zone,
    const LastKvScratchView& ws,
    const int32_t*           pos_ids,
    const int32_t*           sparse_blocks,
    int                      B_budget,
    const __nv_bfloat16*     gate,
    int                      gate_row_stride,
    __nv_bfloat16*           Y_out,
    int T, int Hq, int Hkv, int head_dim, int rope_rot_dim,
    bool fuse_h64_rot,
    float attn_scale_override,
    cudaStream_t stream
) {
    const auto k_own = to_k_cache(own_kv);
    const auto k_don = to_k_cache(donor_kv);
    const auto k_ad  = to_k_adapter(adapter);
    const auto k_zn  = to_k_zone(zone);
    const auto k_ws  = to_k_scratch(ws);

    auto dispatch = [&]<int D, int ROPE_D>() {
        if (fuse_h64_rot) {
            kernels::qsa_lastkv::launch_lastkv_consumer_attention<true, D, ROPE_D>(
                Q_raw, k_own, k_don, k_ad, k_zn, k_ws, pos_ids, sparse_blocks, B_budget,
                gate, gate_row_stride, Y_out, T, Hq, Hkv, stream, attn_scale_override);
        } else {
            kernels::qsa_lastkv::launch_lastkv_consumer_attention<false, D, ROPE_D>(
                Q_raw, k_own, k_don, k_ad, k_zn, k_ws, pos_ids, sparse_blocks, B_budget,
                gate, gate_row_stride, Y_out, T, Hq, Hkv, stream, attn_scale_override);
        }
    };

    if (head_dim == 256 && rope_rot_dim == 64) {
        dispatch.template operator()<256, 64>();
    } else if (head_dim == 128 && rope_rot_dim == 0) {
        dispatch.template operator()<128, 0>();
    } else if (head_dim == 128 && rope_rot_dim == 128) {
        dispatch.template operator()<128, 128>();
    } else if (head_dim == 256 && rope_rot_dim == 0) {
        dispatch.template operator()<256, 0>();
    } else {
        throw std::invalid_argument(
            "launch_fleet_lastkv_consumer_attention: unsupported (head_dim, rope_rot_dim)=(" +
            std::to_string(head_dim) + "," + std::to_string(rope_rot_dim) + ")");
    }
}

void launch_nano_lastkv_consumer_attention(
    const __nv_bfloat16*       Q_raw,
    const LastKvNanoCacheView& own_kv,
    const LastKvNanoCacheView& donor_kv,
    const LastKvAdapterDesc&   adapter,
    const LastKvZoneConfig&    zone,
    const LastKvScratchView&   ws,
    const int32_t*             pos_ids,
    const int32_t*             sparse_tok_ids,
    int                        topk,
    __nv_bfloat16*             Y_out,
    int T, int Hq,
    cudaStream_t stream
) {
    kernels::qsa_lastkv::launch_lastkv_nano_consumer_attention(
        Q_raw, to_k_nano(own_kv), to_k_nano(donor_kv),
        to_k_adapter(adapter), to_k_zone(zone), to_k_scratch(ws),
        pos_ids, sparse_tok_ids, topk, Y_out, T, Hq, stream);
}

// ============================================================================
// Qwen4 Batched Paged-KV LastKV Launchers (c=1..64, VmmPagedBlockPool + Own Ring)
// ============================================================================
void launch_qwen4_batch_lastkv_own_ring_scatter(
    const __nv_bfloat16*          QG_in,
    const __nv_bfloat16*          KV_in,
    __nv_bfloat16*                Q_out,
    const float*                  q_gamma,
    const float*                  k_gamma,
    const LastKvBatchOwnRingView& own_ring,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_pos_ids,
    int B_tok, int Hq, int Hkv,
    float rope_theta, float eps,
    cudaStream_t stream
) {
    kernels::qsa_lastkv::launch_lastkv_batch_own_ring_scatter<256, 64>(
        QG_in, KV_in, Q_out, q_gamma, k_gamma, to_k_ring(own_ring),
        d_row_to_slot, d_pos_ids, B_tok, Hq, Hkv, rope_theta, eps, stream);
}

void launch_qwen4_batch_lastkv_consumer_attention(
    const __nv_bfloat16*            Q_raw,
    const LastKvBatchOwnRingView&   own_ring,
    const LastKvBatchPagedPoolView& donor_pool,
    const LastKvAdapterDesc&        adapter,
    const LastKvZoneConfig&         zone,
    const LastKvScratchView&        ws,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_pos_ids,
    const int32_t*                  d_batch_start_pos,
    const int32_t*                  sparse_blocks,
    int                             B_budget,
    const __nv_bfloat16*            gate,
    int                             gate_row_stride,
    __nv_bfloat16*                  Y_out,
    int B_tok, int Hq, int Hkv,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    const auto k_ring = to_k_ring(own_ring);
    const auto k_pool = to_k_pool(donor_pool);
    const auto k_ad   = to_k_adapter(adapter);
    const auto k_zn   = to_k_zone(zone);
    const auto k_ws   = to_k_scratch(ws);
    if (fuse_h64_rot) {
        kernels::qsa_lastkv::launch_lastkv_batch_consumer_attention<true, 256, 64>(
            Q_raw, k_ring, k_pool, k_ad, k_zn, k_ws,
            d_row_to_slot, d_pos_ids, d_batch_start_pos, sparse_blocks, B_budget,
            gate, gate_row_stride, Y_out, B_tok, Hq, Hkv, stream);
    } else {
        kernels::qsa_lastkv::launch_lastkv_batch_consumer_attention<false, 256, 64>(
            Q_raw, k_ring, k_pool, k_ad, k_zn, k_ws,
            d_row_to_slot, d_pos_ids, d_batch_start_pos, sparse_blocks, B_budget,
            gate, gate_row_stride, Y_out, B_tok, Hq, Hkv, stream);
    }
}

} // namespace optc::q4_lastkv
