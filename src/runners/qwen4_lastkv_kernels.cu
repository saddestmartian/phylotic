// Dedicated sm_120a CUDA TU for Cross-Layer KV Sharing (LastKV) Kernels
// (`src/runners/qwen4_lastkv_kernels.cu`)

#include "qwen4_lastkv_launchers.hpp"
#include "qsa_lastkv.cuh"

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
    k.batch_start_pos      = z.batch_start_pos;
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

} // namespace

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
        QG_in, Q_out, q_gamma, pos_ids, T, Hq, rope_theta, eps);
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

} // namespace optc::q4_lastkv
