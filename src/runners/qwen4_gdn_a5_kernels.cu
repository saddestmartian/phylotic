// Isolated sm_120a CUDA TU for Track A Rank 7 (A5):
//   - Warp-Specialized GDN Stage 2 Prefill (`gdn_ck64_stage2_ws_a5_kernel`)
//   - 2D TMA `BKV=64` Dense K8V8 QSA Prefill (`qsa_flash_dense_k8v8_a5_bkv64_kernel`)
// Zero includes of `gdn_step_fused.cuh` or `qsa_prefill_k8v8.cuh` -> 0 LNK2005, 0 golden PTXAS delta!

#include "gdn_stage2_ws_a5.cuh"
#include "qsa_tma_prefill_a5.cuh"

namespace optc::kernels {

void qwen4_a5_launch_gdn_stage2_ws(
    float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K,
    __nv_bfloat16* W_all, __nv_bfloat16* P_all, __nv_bfloat16* U_all, float* G_all,
    __nv_bfloat16* Y_raw_bf16,
    int T, int Hk, int Hv, int nc, cudaStream_t stream
) {
    const gdn_a5::GdnCk64V2WsPod ws{W_all, P_all, U_all, G_all};
    gdn_a5::launch_stage2_ws_a5(S, Q, K, ws, Y_raw_bf16, T, Hk, Hv, nc, stream);
}

bool qwen4_a5_launch_qsa_dense_k8v8_bkv64(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k8v8, const float* KV_pages_sc,
    const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, int gate_row_stride, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale, cudaStream_t stream,
    const int32_t* blk_phys_slots, uint32_t* X_mxf4_q4, uint8_t* X_mxf4_s1,
    bool fuse_h64_rot, bool emit_mxf4_1t, uint64_t kv_total_blocks
) {
    if (fuse_h64_rot && emit_mxf4_1t) return false;
    if (fuse_h64_rot) {
        return qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, true, false, true>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, gate, gate_row_stride, Y,
            T, Hq, Hkv, scale, stream, blk_phys_slots, X_mxf4_q4, X_mxf4_s1, kv_total_blocks);
    } else if (emit_mxf4_1t) {
        return qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, false, true, true>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, gate, gate_row_stride, Y,
            T, Hq, Hkv, scale, stream, blk_phys_slots, X_mxf4_q4, X_mxf4_s1, kv_total_blocks);
    } else {
        return qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, false, false, true>(
            Q, KV_pages_k8v8, KV_pages_sc, page_table, pos_ids, gate, gate_row_stride, Y,
            T, Hq, Hkv, scale, stream, blk_phys_slots, X_mxf4_q4, X_mxf4_s1, kv_total_blocks);
    }
}

} // namespace optc::kernels
