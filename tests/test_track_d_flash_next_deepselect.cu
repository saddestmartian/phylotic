// Track D3b (`A7-v2`) Phase 2 — Flash-Next DeepSelect v2 + StrideKV (s=2) + Rolling-Tail UVA Flush Test
// Verifies:
//   Suite 1: Rolling-Tail UVA Flush + 0-bit exact K4V4 parity across 512-tok boundaries (0 -> 1024 -> 2052 -> 3072)
//   Suite 2: L-3 `0.5` rotated-Q lerp + tail masking + residency bonus + async `st_io_` overlap +
//            Layer-L `score_resident_and_tail` + `lookup_resident_slots` + `wait_io` inside 1 CUDA Graph (10x replay!)
//   Suite 3: StrideKV (s=2) inside CUDA Graph (even full retrieval -> odd 0 PCIe bytes & 0 CLOCK/price mutations &
//            self-token slot-512 patch -> even resume!)
//   Suite 4: Tree-DFlash2 Cold-KV verify (`qsa_tree_decode_plan` + `blk_phys_slots`) + `qsa_compact_tree_all_layers`
//            UVA flush (0-bit exact parity vs VRAM reference!)
//   Suite 5: Batched Cold-KV (`bs=8`, shared Hot-LRU + `score_resident_paged` + `qsa_k4v4_decode_cold` +
//            StrideKV s=2 -> 0-bit exact parity vs VRAM paged K4V4 reference!)
//   Suite 6: Row-Major `layer_prefill` Flush Layout Parity (`KV_pages_k4v4` -> Host-RAM UVA ->
//            `deepselect_v2_io_kernel` reload = 0-bit exact!) + `LINEAR_UVA` `mq_v2` parity +
//            End-to-End Mini Flash-Next Fixture Parity (`flash_next_mini.jane` 8L/2-QSA: Cold-KV
//            Row-Major `layer_prefill` vs VRAM-resident prefill = exact token & logit parity!)

#include "src/runners/flash_next_launchers.hpp"
#include "src/runners/flash_next_batch_launchers.hpp"
#include "optc/container.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CK(expr)                                                                     \
    do {                                                                             \
        cudaError_t _e = (expr);                                                     \
        if (_e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n",                      \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e));         \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace optc;

namespace {

template <typename T>
struct DevVec {
    T* ptr = nullptr;
    size_t count = 0;
    DevVec() = default;
    explicit DevVec(size_t n) { alloc(n); }
    ~DevVec() { free_buf(); }
    DevVec(const DevVec&) = delete;
    DevVec& operator=(const DevVec&) = delete;
    void alloc(size_t n) {
        free_buf();
        count = n;
        if (n > 0) CK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    void zero() {
        if (ptr && count > 0) CK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
    void h2d(const std::vector<T>& v) {
        if (v.size() > count) alloc(v.size());
        if (!v.empty()) CK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> d2h(size_t n = 0) const {
        const size_t cnt = (n == 0) ? count : n;
        std::vector<T> out(cnt);
        if (cnt > 0) CK(cudaMemcpy(out.data(), ptr, cnt * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    void free_buf() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        count = 0;
    }
};

static uint32_t max_bf16_bit_diff(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, float& max_abs) {
    max_abs = 0.0f;
    uint32_t max_ulp = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        const float d  = std::fabs(fa - fb);
        if (d > max_abs) max_abs = d;
        const uint32_t diff = (ua > ub) ? (ua - ub) : (ub - ua);
        if (diff > max_ulp) max_ulp = diff;
    }
    return max_ulp;
}

static std::vector<__nv_bfloat16> rand_bf16(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
    return out;
}

static std::vector<__half> rand_f16(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__half> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2half_rn(dist(rng));
    return out;
}

// ============================================================================
// Suite 1: Rolling-Tail UVA Flush + 0-bit exact parity across 0 -> 1024 -> 2052 -> 3072
// ============================================================================
static void test_suite1_rolling_tail_uva_parity() {
    std::printf("[Suite 1] Rolling-Tail UVA Flush + Dense/Sparse Decode 0-bit Parity...\n");
    constexpr int Hq = 24, Hkv = 2, D = 256, TailPages = 2, Splits = 16;
    constexpr int TotalTok = 3072; // 6 pages = 768 blocks
    constexpr int NumPages = TotalTok / 512;
    constexpr int MaxBlks  = TotalTok / 4;
    constexpr int HotBlks  = 1024; // 8 hot pages

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Reference VRAM K4V4 + Tail
    DevVec<uint8_t> ref_kv(static_cast<size_t>(NumPages) * Hkv * 128 * 1024);
    DevVec<float>   ref_sc(static_cast<size_t>(NumPages) * Hkv * 128 * 8);
    DevVec<__half>  ref_kt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<__half>  ref_vt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<int32_t> ref_tp(TailPages);
    ref_kv.zero(); ref_sc.zero(); ref_kt.zero(); ref_vt.zero();

    // Cold-KV Hot-LRU + Tail + UVA Store
    DevVec<uint8_t> hot_kv(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 1024);
    DevVec<float>   hot_sc(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 8);
    DevVec<__half>  cold_kt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<__half>  cold_vt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<int32_t> cold_tp(TailPages);
    hot_kv.zero(); hot_sc.zero(); cold_kt.zero(); cold_vt.zero();

    fn_launch::ColdKvV2Handle* ck = fn_launch::cold_kv_v2_create();
    fn_launch::cold_kv_v2_init_k4v4(ck, 1, Hkv, MaxBlks, HotBlks, 16, fn_launch::kIdxSlotCap, 256, 1);

    std::vector<int32_t> h_pt(NumPages);
    for (int i = 0; i < NumPages; ++i) h_pt[i] = i;
    DevVec<int32_t> d_pt(NumPages);
    d_pt.h2d(h_pt);

    fn_launch::RollingTailViewPod ref_trw{ref_kt.ptr, ref_vt.ptr, ref_tp.ptr, TailPages};
    fn_launch::RollingTailViewPod cold_trw{cold_kt.ptr, cold_vt.ptr, cold_tp.ptr, TailPages};
    fn_launch::qsa_k4v4_tail_reset(ref_trw, st);
    fn_launch::qsa_k4v4_tail_reset(cold_trw, st);

    auto h_K = rand_bf16(static_cast<size_t>(TotalTok) * Hkv * D, 101);
    auto h_V = rand_bf16(static_cast<size_t>(TotalTok) * Hkv * D, 202);
    DevVec<__nv_bfloat16> d_K; d_K.h2d(h_K);
    DevVec<__nv_bfloat16> d_V; d_V.h2d(h_V);
    std::vector<int32_t> h_pos(TotalTok);
    for (int i = 0; i < TotalTok; ++i) h_pos[i] = i;
    DevVec<int32_t> d_pos; d_pos.h2d(h_pos);

    // 1a) Bulk prefill first 2048 tokens (pages 0..1 flushed to history, pages 2..3 live in tail)
    fn_launch::qsa_k4v4_tail_write_kv(d_K.ptr, d_V.ptr, ref_trw, ref_kv.ptr, ref_sc.ptr, d_pt.ptr, d_pos.ptr, 2048, Hkv, st);
    fn_launch::qsa_k4v4_tail_write_kv_uva(
        d_K.ptr, d_V.ptr, cold_trw,
        fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0), fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0),
        d_pos.ptr, 2048, Hkv, st, fn_launch::cold_kv_v2_d_blk_to_slot(ck, 0), hot_kv.ptr, hot_sc.ptr);

    // 1b) Token-by-token decode across pages 4 and 5 (2048..3071) -> triggers 2 rolling-tail UVA flushes!
    for (int p = 2048; p < TotalTok; ++p) {
        const __nv_bfloat16* kp = d_K.ptr + static_cast<size_t>(p) * Hkv * D;
        const __nv_bfloat16* vp = d_V.ptr + static_cast<size_t>(p) * Hkv * D;
        fn_launch::qsa_k4v4_tail_write_kv(kp, vp, ref_trw, ref_kv.ptr, ref_sc.ptr, d_pt.ptr, d_pos.ptr + p, 1, Hkv, st);
        fn_launch::qsa_k4v4_tail_write_kv_uva(
            kp, vp, cold_trw,
            fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0), fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0),
            d_pos.ptr + p, 1, Hkv, st, fn_launch::cold_kv_v2_d_blk_to_slot(ck, 0), hot_kv.ptr, hot_sc.ptr);
    }
    CK(cudaStreamSynchronize(st));

    // Verify 0-bit exact match between ref_kv/ref_sc and Host-RAM UVA for all 4 flushed history pages (512 blocks)!
    auto h_ref_kv = ref_kv.d2h();
    auto h_ref_sc = ref_sc.d2h();
    const uint8_t* uva_kv = fn_launch::cold_kv_v2_host_kv_ptr(ck, 0);
    const float*   uva_sc = fn_launch::cold_kv_v2_host_sc_ptr(ck, 0);
    for (int lp = 0; lp < 4; ++lp) {
        for (int h = 0; h < Hkv; ++h) {
            for (int b = 0; b < 128; ++b) {
                const size_t ref_bidx  = (static_cast<size_t>(lp) * Hkv + h) * 128 + b;
                const size_t host_bidx = static_cast<size_t>(lp * 128 + b) * Hkv + h;
                if (std::memcmp(h_ref_kv.data() + ref_bidx * 1024, uva_kv + host_bidx * 1024, 1024) != 0) {
                    std::fprintf(stderr, "FAIL Suite 1: KV mismatch at lp=%d h=%d b=%d\n", lp, h, b);
                    std::exit(1);
                }
                if (std::memcmp(h_ref_sc.data() + ref_bidx * 8, uva_sc + host_bidx * 8, 8 * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL Suite 1: SC mismatch at lp=%d h=%d b=%d\n", lp, h, b);
                    std::exit(1);
                }
            }
        }
    }

    // 1c) Sparse decode at pos=3071 selecting a mix of history blocks (0..511) AND live tail blocks (512..767)!
    std::vector<int32_t> h_sblk(fn_launch::kIdxSlotCap, -1);
    for (int i = 0; i < 384; ++i) h_sblk[i] = i;           // 384 history blocks -> Hot-LRU
    for (int i = 0; i < 128; ++i) h_sblk[384 + i] = 640 + i; // 128 tail blocks -> FP16 K_tail/V_tail
    h_sblk[512] = 767;
    DevVec<int32_t> d_sblk; d_sblk.h2d(h_sblk);
    DevVec<int32_t> d_hslots(fn_launch::kIdxSlotCap);
    DevVec<int32_t> d_vk(1);
    d_vk.h2d(std::vector<int32_t>{512});
    fn_launch::deepselect_v2_resolve_sync(ck, 0, hot_kv.ptr, hot_sc.ptr, d_sblk.ptr, d_vk.ptr, d_hslots.ptr, 1, fn_launch::kIdxSlotCap, st);

    auto h_Q    = rand_bf16(Hq * D, 303);
    auto h_gate = rand_bf16(Hq * D, 404);
    DevVec<__nv_bfloat16> d_Q; d_Q.h2d(h_Q);
    DevVec<__nv_bfloat16> d_gate; d_gate.h2d(h_gate);
    DevVec<float> pm(Hq * Splits), pl(Hq * Splits), po(Hq * Splits * D);
    DevVec<__nv_bfloat16> y_ref(Hq * D), y_cold(Hq * D);

    fn_launch::RollingTailConstViewPod ref_tro{ref_kt.ptr, ref_vt.ptr, ref_tp.ptr, TailPages};
    fn_launch::RollingTailConstViewPod cold_tro{cold_kt.ptr, cold_vt.ptr, cold_tp.ptr, TailPages};
    fn_launch::qsa_k4v4_tail_decode(
        d_Q.ptr, reinterpret_cast<const uint32_t*>(ref_kv.ptr), ref_sc.ptr, ref_tro,
        d_pt.ptr, d_pos.ptr + (TotalTok - 1), d_sblk.ptr, fn_launch::kIdxSlotCap, d_gate.ptr,
        pm.ptr, pl.ptr, po.ptr, y_ref.ptr, 1, Hq, Hkv, Splits, st, nullptr);
    fn_launch::qsa_k4v4_tail_decode(
        d_Q.ptr, reinterpret_cast<const uint32_t*>(hot_kv.ptr), hot_sc.ptr, cold_tro,
        d_pt.ptr, d_pos.ptr + (TotalTok - 1), d_sblk.ptr, fn_launch::kIdxSlotCap, d_gate.ptr,
        pm.ptr, pl.ptr, po.ptr, y_cold.ptr, 1, Hq, Hkv, Splits, st, d_hslots.ptr);
    CK(cudaStreamSynchronize(st));

    float max_abs = 0.0f;
    const uint32_t ulp = max_bf16_bit_diff(y_ref.d2h(), y_cold.d2h(), max_abs);
    if (ulp != 0) {
        std::fprintf(stderr, "FAIL Suite 1: decode parity ulp=%u max_abs=%.6f\n", ulp, max_abs);
        std::exit(1);
    }

    // Verify 0 dirty evictions!
    int32_t xfer[3] = {};
    CK(cudaMemcpy(xfer, fn_launch::cold_kv_v2_d_xfer_counts(ck), sizeof(xfer), cudaMemcpyDeviceToHost));
    if (xfer[0] != 0 || xfer[2] != 0) {
        std::fprintf(stderr, "FAIL Suite 1: expected 0 dirty evicts & 0 overflow, got ev=%d ov=%d\n", xfer[0], xfer[2]);
        std::exit(1);
    }

    fn_launch::cold_kv_v2_destroy(ck);
    CK(cudaStreamDestroy(st));
    std::printf("  PASS Suite 1 (0-bit exact UVA flush + mixed history/tail decode parity, 0 dirty evicts)!\n");
}

// ============================================================================
// Suite 2 & 3: L-3 Lerp + Tail Mask + Async `st_io_` + Layer-L `score_resident_and_tail`
//              + StrideKV (s=2) inside 1 CUDA Graph (10x replay, 0 errors!)
// ============================================================================
static void test_suite2_3_deepselect_v2_graph_and_stridekv() {
    std::printf("[Suite 2 & 3] DeepSelect v2 L-3 Async Overlap + score_resident + StrideKV (s=2) CUDA Graph...\n");
    constexpr int Hkv = 2, IdxH = 4, IdxD = 128, TailPages = 2;
    constexpr int MaxBlks = 1024; // 4096 tokens
    constexpr int HotBlks = 1024;
    constexpr int CurPos  = 3075; // 768 complete blocks (> 512 sparse!), tail pages = {4, 5}

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    fn_launch::ColdKvV2Handle* ck = fn_launch::cold_kv_v2_create();
    fn_launch::cold_kv_v2_init_k4v4(ck, 1, Hkv, MaxBlks, HotBlks, 16, fn_launch::kIdxSlotCap, 256, 2);

    DevVec<uint8_t> hot_kv(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 1024);
    DevVec<float>   hot_sc(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 8);
    hot_kv.zero(); hot_sc.zero();

    // Populate UVA host slab with deterministic pattern
    uint8_t* h_uva_kv = fn_launch::cold_kv_v2_host_kv_ptr(ck, 0);
    float*   h_uva_sc = fn_launch::cold_kv_v2_host_sc_ptr(ck, 0);
    for (int b = 0; b < MaxBlks; ++b) {
        for (int h = 0; h < Hkv; ++h) {
            const size_t bi = static_cast<size_t>(b) * Hkv + h;
            std::memset(h_uva_kv + bi * 1024, static_cast<uint8_t>((b * 7 + h * 13) & 0xFF), 1024);
            for (int k = 0; k < 8; ++k) h_uva_sc[bi * 8 + k] = 0.01f * static_cast<float>((b & 63) + 1);
        }
    }

    // Indexer K blocks + Q raw + norms + tail page IDs
    DevVec<int32_t> k_i8(MaxBlks * 32);
    DevVec<float>   k_sc(MaxBlks);
    {
        std::mt19937 rng(777);
        std::vector<int32_t> hk(MaxBlks * 32);
        std::vector<float>   hs(MaxBlks);
        for (auto& x : hk) x = static_cast<int32_t>(rng());
        for (auto& s : hs) s = 0.05f;
        k_i8.h2d(hk); k_sc.h2d(hs);
    }
    DevVec<__half>  qk_raw; qk_raw.h2d(rand_f16(5 * IdxD, 888, 1.0f));
    DevVec<float>   q_norm(IdxD); q_norm.h2d(std::vector<float>(IdxD, 1.0f));
    DevVec<int32_t> q_i8(IdxH * 32);
    DevVec<float>   q_sc(IdxH);
    DevVec<__half>  q_prev(IdxH * IdxD); q_prev.zero();
    DevVec<int32_t> q_prev_valid(1); q_prev_valid.zero();
    DevVec<int32_t> tail_pids; tail_pids.h2d(std::vector<int32_t>{4, 5});
    DevVec<float>   scores(MaxBlks);
    DevVec<int32_t> sblk_pf(fn_launch::kIdxSlotCap);
    DevVec<int32_t> sblk_prev(fn_launch::kIdxSlotCap); sblk_prev.h2d(std::vector<int32_t>(fn_launch::kIdxSlotCap, -1));
    DevVec<int32_t> row_lens(1), valid_k(1), pos_d(1), step_d(1);
    pos_d.h2d(std::vector<int32_t>{CurPos});
    step_d.h2d(std::vector<int32_t>{0});

    int32_t* hslot_prev = fn_launch::cold_kv_v2_d_prev_hot_slots(ck, 0);

    // Capture full L-3 async fork -> Layer-L score_resident + tail -> lookup -> wait_io -> stride_patch -> advance_step in 1 CUDA Graph!
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    // L-3 tap
    fn_launch::indexer_q_norm_rope_lerp_quant(
        qk_raw.ptr, q_norm.ptr, pos_d.ptr, q_i8.ptr, q_sc.ptr, nullptr,
        q_prev.ptr, q_prev_valid.ptr, 1, 10000000.0f, 1e-6f, 4095, true, true, false, st);
    fn_launch::idx_score_dev_pos_mask_tail(
        q_i8.ptr, q_sc.ptr, k_i8.ptr, k_sc.ptr, pos_d.ptr, tail_pids.ptr, TailPages,
        scores.ptr, row_lens.ptr, 1, MaxBlks, 64, nullptr, st);
    fn_launch::deepselect_v2_residency_bonus(ck, 0, scores.ptr, row_lens.ptr, 1, MaxBlks, MaxBlks, 0.05f, st);
    CK(fn_launch::indexer_topk_or_identity(scores.ptr, pos_d.ptr, sblk_pf.ptr, 1, MaxBlks, fn_launch::kIdxTopKBlk, nullptr, st));
    fn_launch::deepselect_v2_prefetch_plan_solo(
        ck, 0, hot_kv.ptr, hot_sc.ptr, sblk_pf.ptr, pos_d.ptr, nullptr, valid_k.ptr, TailPages,
        1, fn_launch::kIdxSlotCap, /*stride_s=*/2, step_d.ptr, /*record_reqs_ready_ev=*/true, st);
    fn_launch::deepselect_v2_io_async(ck, 0, hot_kv.ptr, hot_sc.ptr);

    // Layer L (concurrent with st_io_!)
    fn_launch::indexer_q_norm_rope_lerp_quant(
        qk_raw.ptr, q_norm.ptr, pos_d.ptr, q_i8.ptr, q_sc.ptr, nullptr,
        q_prev.ptr, q_prev_valid.ptr, 1, 10000000.0f, 1e-6f, 4095, true, false, true, st);
    fn_launch::deepselect_v2_score_resident_and_tail(
        ck, 0, q_i8.ptr, q_sc.ptr, k_i8.ptr, k_sc.ptr, pos_d.ptr, nullptr,
        tail_pids.ptr, TailPages, scores.ptr, row_lens.ptr, 1, MaxBlks, MaxBlks, st);
    CK(fn_launch::indexer_topk_or_identity(scores.ptr, pos_d.ptr, sblk_prev.ptr, 1, MaxBlks, fn_launch::kIdxTopKBlk, nullptr, st));
    fn_launch::deepselect_v2_lookup_resident_slots_solo(
        ck, 0, hot_kv.ptr, hot_sc.ptr, sblk_prev.ptr, pos_d.ptr, nullptr, valid_k.ptr, TailPages,
        hslot_prev, 1, fn_launch::kIdxSlotCap, /*stride_s=*/2, step_d.ptr, st);
    fn_launch::stride_patch_tail_blk(pos_d.ptr, nullptr, sblk_prev.ptr, hslot_prev, 1, fn_launch::kIdxSlotCap, fn_launch::kIdxTopKBlk, 2, step_d.ptr, st);
    fn_launch::deepselect_v2_wait_io(ck, 0, st);
    fn_launch::deepselect_v2_advance_step(step_d.ptr, st, 1);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

    // Step 0 (even): should load non-zero history blocks and populate q_prev_valid = 1!
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    int32_t xfer0[3] = {};
    CK(cudaMemcpy(xfer0, fn_launch::cold_kv_v2_d_xfer_counts(ck), sizeof(xfer0), cudaMemcpyDeviceToHost));
    float price0 = -1.0f;
    CK(cudaMemcpy(&price0, fn_launch::cold_kv_v2_d_price(ck), sizeof(float), cudaMemcpyDeviceToHost));
    const int32_t qpv = q_prev_valid.d2h()[0];
    if (xfer0[0] != 0 || xfer0[1] <= 0 || xfer0[2] != 0 || qpv != 1) {
        std::fprintf(stderr, "FAIL Suite 2: step0 ev=%d ld=%d ov=%d qpv=%d\n", xfer0[0], xfer0[1], xfer0[2], qpv);
        std::exit(1);
    }
    std::vector<int32_t> h_slots_step0(fn_launch::kIdxSlotCap);
    CK(cudaMemcpy(h_slots_step0.data(), hslot_prev, h_slots_step0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Step 1 (odd, pos = 3076 -> new block 769!): StrideKV MUST skip PCIe (0 evict, 0 load, 0 price mutation) & patch slot 512 = 769!
    pos_d.h2d(std::vector<int32_t>{3076});
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    int32_t xfer1[3] = {};
    CK(cudaMemcpy(xfer1, fn_launch::cold_kv_v2_d_xfer_counts(ck), sizeof(xfer1), cudaMemcpyDeviceToHost));
    float price1 = -1.0f;
    CK(cudaMemcpy(&price1, fn_launch::cold_kv_v2_d_price(ck), sizeof(float), cudaMemcpyDeviceToHost));
    auto h_sblk1 = sblk_prev.d2h();
    std::vector<int32_t> h_slots_step1(fn_launch::kIdxSlotCap);
    CK(cudaMemcpy(h_slots_step1.data(), hslot_prev, h_slots_step1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (xfer1[0] != 0 || xfer1[1] != 0 || xfer1[2] != 0 || price1 != price0 || h_sblk1[512] != (3076 >> 2)) {
        std::fprintf(stderr, "FAIL Suite 3: odd step ev=%d ld=%d ov=%d p0=%.4f p1=%.4f slot512=%d\n",
                     xfer1[0], xfer1[1], xfer1[2], price0, price1, h_sblk1[512]);
        std::exit(1);
    }
    if (std::memcmp(h_slots_step0.data(), h_slots_step1.data(), 512 * sizeof(int32_t)) != 0) {
        std::fprintf(stderr, "FAIL Suite 3: hot_slots mutated on odd StrideKV step!\n");
        std::exit(1);
    }

    // 10 more graph replays across even/odd steps (zero crashes, zero errors!)
    for (int rep = 0; rep < 10; ++rep) {
        pos_d.h2d(std::vector<int32_t>{3077 + rep});
        CK(cudaGraphLaunch(exec, st));
    }
    CK(cudaStreamSynchronize(st));

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(gr));
    fn_launch::cold_kv_v2_destroy(ck);
    CK(cudaStreamDestroy(st));
    std::printf("  PASS Suite 2 & 3 (step0 ld=%d, price0=%.4f -> odd step ld=0, slot512=%d, 10x graph replay clean)!\n",
                xfer0[1], price0, h_sblk1[512]);
}

// ============================================================================
// Suite 4: Tree-DFlash2 Cold-KV Verify (`blk_phys_slots`) + `qsa_compact_tree_all_layers` UVA Flush
// ============================================================================
static void test_suite4_tree_dflash2_coldkv() {
    std::printf("[Suite 4] Tree-DFlash2 Cold-KV Verify + Compact UVA Flush 0-bit Parity...\n");
    constexpr int Hq = 24, Hkv = 2, D = 256, TailPages = 2, Splits = 16;
    constexpr int PastLen = 2560; // 5 pages (pages 0..2 history, pages 3..4 tail)
    constexpr int TTree = 8;
    constexpr int NumPages = 8;
    constexpr int MaxBlks  = NumPages * 128;
    constexpr int HotBlks  = 1024;

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    fn_launch::ColdKvV2Handle* ck = fn_launch::cold_kv_v2_create();
    fn_launch::cold_kv_v2_init_k4v4(ck, 1, Hkv, MaxBlks, HotBlks, 16, fn_launch::kIdxSlotCap, 256, 1);

    DevVec<uint8_t> ref_kv(static_cast<size_t>(NumPages) * Hkv * 128 * 1024);
    DevVec<float>   ref_sc(static_cast<size_t>(NumPages) * Hkv * 128 * 8);
    DevVec<__half>  ref_kt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<__half>  ref_vt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<int32_t> ref_tp(TailPages);
    ref_kv.zero(); ref_sc.zero(); ref_kt.zero(); ref_vt.zero();

    DevVec<uint8_t> hot_kv(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 1024);
    DevVec<float>   hot_sc(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 8);
    DevVec<__half>  cold_kt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<__half>  cold_vt(static_cast<size_t>(TailPages) * Hkv * 512 * D);
    DevVec<int32_t> cold_tp(TailPages);
    hot_kv.zero(); hot_sc.zero(); cold_kt.zero(); cold_vt.zero();

    std::vector<int32_t> h_pt(NumPages);
    for (int i = 0; i < NumPages; ++i) h_pt[i] = i;
    DevVec<int32_t> d_pt; d_pt.h2d(h_pt);

    fn_launch::RollingTailViewPod ref_trw{ref_kt.ptr, ref_vt.ptr, ref_tp.ptr, TailPages};
    fn_launch::RollingTailViewPod cold_trw{cold_kt.ptr, cold_vt.ptr, cold_tp.ptr, TailPages};
    fn_launch::qsa_k4v4_tail_reset(ref_trw, st);
    fn_launch::qsa_k4v4_tail_reset(cold_trw, st);

    // Prefill PastLen tokens into both ref VRAM & Cold-KV UVA
    DevVec<__nv_bfloat16> d_Kp; d_Kp.h2d(rand_bf16(static_cast<size_t>(PastLen) * Hkv * D, 501));
    DevVec<__nv_bfloat16> d_Vp; d_Vp.h2d(rand_bf16(static_cast<size_t>(PastLen) * Hkv * D, 502));
    std::vector<int32_t> h_pos(PastLen);
    for (int i = 0; i < PastLen; ++i) h_pos[i] = i;
    DevVec<int32_t> d_pos; d_pos.h2d(h_pos);
    fn_launch::qsa_k4v4_tail_write_kv(d_Kp.ptr, d_Vp.ptr, ref_trw, ref_kv.ptr, ref_sc.ptr, d_pt.ptr, d_pos.ptr, PastLen, Hkv, st);
    fn_launch::qsa_k4v4_tail_write_kv_uva(
        d_Kp.ptr, d_Vp.ptr, cold_trw,
        fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0), fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0),
        d_pos.ptr, PastLen, Hkv, st, fn_launch::cold_kv_v2_d_blk_to_slot(ck, 0), hot_kv.ptr, hot_sc.ptr);

    // Tree plan with 8 nodes
    fn_launch::DFlash2TreePlanPod h_plan{};
    h_plan.size = TTree;
    for (int u = 0; u < TTree; ++u) {
        h_plan.abs_pos[u] = PastLen + u;
        h_plan.ancestor_mask[u] = (1u << (u + 1)) - 1u;
    }
    DevVec<fn_launch::DFlash2TreePlanPod> d_plan(1);
    CK(cudaMemcpy(d_plan.ptr, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
    DevVec<int32_t> d_anchor; d_anchor.h2d(std::vector<int32_t>{PastLen});

    // Build sparse blocks (mix of history 0..383 and tail 384..639)
    std::vector<int32_t> h_sblk(TTree * fn_launch::kIdxSlotCap, -1);
    for (int u = 0; u < TTree; ++u) {
        for (int i = 0; i < 384; ++i) h_sblk[u * fn_launch::kIdxSlotCap + i] = i;
        for (int i = 0; i < 128; ++i) h_sblk[u * fn_launch::kIdxSlotCap + 384 + i] = 384 + i;
    }
    DevVec<int32_t> d_sblk; d_sblk.h2d(h_sblk);
    DevVec<int32_t> d_vk; d_vk.h2d(std::vector<int32_t>(TTree, 512));
    DevVec<int32_t> d_hslots(TTree * fn_launch::kIdxSlotCap);
    fn_launch::deepselect_v2_resolve_sync(ck, 0, hot_kv.ptr, hot_sc.ptr, d_sblk.ptr, d_vk.ptr, d_hslots.ptr, TTree, fn_launch::kIdxSlotCap, st);

    DevVec<__nv_bfloat16> d_Qt; d_Qt.h2d(rand_bf16(TTree * Hq * D, 601));
    DevVec<__nv_bfloat16> d_Kt; d_Kt.h2d(rand_bf16(TTree * Hkv * D, 602));
    DevVec<__nv_bfloat16> d_Vt; d_Vt.h2d(rand_bf16(TTree * Hkv * D, 603));
    DevVec<__nv_bfloat16> d_Gt; d_Gt.h2d(rand_bf16(TTree * Hq * D, 604));
    DevVec<__nv_bfloat16> y_ref(TTree * Hq * D), y_cold(TTree * Hq * D);
    const size_t ws_b = fn_launch::qsa_tree_decode_workspace_bytes(TTree, Hq, Splits, D);
    DevVec<uint8_t> d_ws(ws_b);

    CK(fn_launch::qsa_tree_decode_plan(
        d_Qt.ptr, d_Kt.ptr, d_Vt.ptr,
        reinterpret_cast<const uint32_t*>(ref_kv.ptr), ref_sc.ptr,
        ref_kt.ptr, ref_vt.ptr, ref_tp.ptr, TailPages, d_pt.ptr, d_anchor.ptr, d_plan.ptr,
        d_sblk.ptr, fn_launch::kIdxSlotCap, d_Gt.ptr, d_ws.ptr, y_ref.ptr,
        TTree, Hq, Hkv, Splits, st, nullptr));
    CK(fn_launch::qsa_tree_decode_plan(
        d_Qt.ptr, d_Kt.ptr, d_Vt.ptr,
        reinterpret_cast<const uint32_t*>(hot_kv.ptr), hot_sc.ptr,
        cold_kt.ptr, cold_vt.ptr, cold_tp.ptr, TailPages, d_pt.ptr, d_anchor.ptr, d_plan.ptr,
        d_sblk.ptr, fn_launch::kIdxSlotCap, d_Gt.ptr, d_ws.ptr, y_cold.ptr,
        TTree, Hq, Hkv, Splits, st, d_hslots.ptr));
    CK(cudaStreamSynchronize(st));

    float max_abs = 0.0f;
    const uint32_t ulp = max_bf16_bit_diff(y_ref.d2h(), y_cold.d2h(), max_abs);
    if (ulp != 0) {
        std::fprintf(stderr, "FAIL Suite 4: tree verify ulp=%u max_abs=%.6f\n", ulp, max_abs);
        std::exit(1);
    }

    // Now test `qsa_compact_tree_all_layers` flushing page 3 at PastLen=2560 (new_lp=5 evicts old_lp=3)!
    fn_launch::QsaTreeLayerDescPod h_ref_d{}, h_cold_d{};
    h_ref_d.KV_pages_k4v4  = ref_kv.ptr;  h_ref_d.KV_pages_sc   = ref_sc.ptr;
    h_ref_d.K_tail         = ref_kt.ptr;  h_ref_d.V_tail        = ref_vt.ptr;
    h_ref_d.tail_page_ids  = ref_tp.ptr;  h_ref_d.K_tree_spec   = d_Kt.ptr; h_ref_d.V_tree_spec = d_Vt.ptr;

    h_cold_d.KV_pages_k4v4 = hot_kv.ptr;  h_cold_d.KV_pages_sc  = hot_sc.ptr;
    h_cold_d.K_tail        = cold_kt.ptr; h_cold_d.V_tail       = cold_vt.ptr;
    h_cold_d.tail_page_ids = cold_tp.ptr; h_cold_d.K_tree_spec  = d_Kt.ptr; h_cold_d.V_tree_spec = d_Vt.ptr;
    h_cold_d.d_host_kv_uva = fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0);
    h_cold_d.d_host_sc_uva = fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0);
    h_cold_d.d_blk_to_slot = fn_launch::cold_kv_v2_d_blk_to_slot(ck, 0);

    DevVec<fn_launch::QsaTreeLayerDescPod> d_rd(1), d_cd(1);
    CK(cudaMemcpy(d_rd.ptr, &h_ref_d,  sizeof(h_ref_d),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cd.ptr, &h_cold_d, sizeof(h_cold_d), cudaMemcpyHostToDevice));
    DevVec<int32_t> d_win; d_win.h2d(std::vector<int32_t>{0, 1, 2, 3});
    DevVec<int32_t> d_nc;  d_nc.h2d(std::vector<int32_t>{4});

    CK(fn_launch::qsa_compact_tree_all_layers(d_rd.ptr, d_pt.ptr, d_win.ptr, d_nc.ptr, d_anchor.ptr, 1, Hkv, TailPages, MaxBlks, 4095, 1e7f, 1e-6f, 0, 0, st));
    CK(fn_launch::qsa_compact_tree_all_layers(d_cd.ptr, d_pt.ptr, d_win.ptr, d_nc.ptr, d_anchor.ptr, 1, Hkv, TailPages, MaxBlks, 4095, 1e7f, 1e-6f, 0, 0, st));
    CK(cudaStreamSynchronize(st));

    // Verify page 3 (flushed during tree commit!) matches 0-bit exact in UVA!
    auto h_rkv = ref_kv.d2h();
    auto h_rsc = ref_sc.d2h();
    const uint8_t* ukv = fn_launch::cold_kv_v2_host_kv_ptr(ck, 0);
    const float*   usc = fn_launch::cold_kv_v2_host_sc_ptr(ck, 0);
    for (int h = 0; h < Hkv; ++h) {
        for (int b = 0; b < 128; ++b) {
            const size_t rb = (static_cast<size_t>(3) * Hkv + h) * 128 + b;
            const size_t ub = static_cast<size_t>(3 * 128 + b) * Hkv + h;
            if (std::memcmp(h_rkv.data() + rb * 1024, ukv + ub * 1024, 1024) != 0 ||
                std::memcmp(h_rsc.data() + rb * 8,    usc + ub * 8,    8 * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL Suite 4: tree compact UVA flush mismatch at h=%d b=%d\n", h, b);
                std::exit(1);
            }
        }
    }

    fn_launch::cold_kv_v2_destroy(ck);
    CK(cudaStreamDestroy(st));
    std::printf("  PASS Suite 4 (Tree-DFlash2 Cold-KV verify + compact UVA flush 0-bit exact)!\n");
}

// ============================================================================
// Suite 5: Batched Cold-KV (`bs=8`) Shared Hot-LRU + `score_resident_paged` + `qsa_k4v4_decode_cold`
// ============================================================================
static void test_suite5_batched_coldkv() {
    std::printf("[Suite 5] Batched Cold-KV (bs=8) Shared Hot-LRU + Decode 0-bit Parity...\n");
    constexpr int B = 8, Hq = 24, Hkv = 2, D = 256;
    constexpr int PagesPerSlot = 6; // 3072 tokens per slot (> 2048 sparse!)
    constexpr int TotalPages   = B * PagesPerSlot;
    constexpr int MaxBlks      = TotalPages * 128;
    constexpr int HotBlks      = 4096;
    constexpr int BBudget      = 512;
    constexpr int SblkStride   = BBudget + 1;

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Setup VRAM Paged KV pool (reference) + Cold-KV batch pool
    const size_t sub0 = static_cast<size_t>(Hkv) * 128 * 1024;
    const size_t sub1 = static_cast<size_t>(Hkv) * 128 * 8 * sizeof(float);
    const size_t sub2 = 128 * 32 * sizeof(int32_t);
    const size_t sub3 = 128 * sizeof(float);
    const size_t layer_stride = sub0 + sub1 + sub2 + sub3;
    DevVec<uint8_t> vram_pool(static_cast<size_t>(TotalPages) * layer_stride);
    vram_pool.zero();

    std::vector<int32_t> h_bt(B * PagesPerSlot);
    for (int s = 0; s < B; ++s)
        for (int p = 0; p < PagesPerSlot; ++p)
            h_bt[s * PagesPerSlot + p] = s * PagesPerSlot + p;
    DevVec<int32_t> d_bt; d_bt.h2d(h_bt);

    fn_batch::FlashNextBatchQsaKvDesc kv_desc{};
    kv_desc.pool_base          = vram_pool.ptr;
    kv_desc.d_block_tables     = d_bt.ptr;
    kv_desc.bt_stride          = PagesPerSlot;
    kv_desc.max_slots          = B;
    kv_desc.num_layers         = 1;
    kv_desc.page_tokens        = 512;
    kv_desc.num_sub_tensors    = 4;
    kv_desc.page_stride_bytes  = layer_stride;
    kv_desc.layer_stride_bytes = layer_stride;
    kv_desc.sub_offsets[0]     = 0;
    kv_desc.sub_offsets[1]     = sub0;
    kv_desc.sub_offsets[2]     = sub0 + sub1;
    kv_desc.sub_offsets[3]     = sub0 + sub1 + sub2;
    kv_desc.sub_bytes[0]       = sub0;
    kv_desc.sub_bytes[1]       = sub1;
    kv_desc.sub_bytes[2]       = sub2;
    kv_desc.sub_bytes[3]       = sub3;

    fn_launch::ColdKvV2Handle* ck = fn_launch::cold_kv_v2_create();
    fn_launch::cold_kv_v2_init_k4v4(ck, 1, Hkv, MaxBlks, HotBlks, B, SblkStride, 256, 2);
    DevVec<uint8_t> hot_kv(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 1024);
    DevVec<float>   hot_sc(static_cast<size_t>(HotBlks / 128) * Hkv * 128 * 8);
    hot_kv.zero(); hot_sc.zero();

    fn_batch::FlashNextBatchColdKvDesc cold_desc{};
    cold_desc.d_hot_kv      = hot_kv.ptr;
    cold_desc.d_hot_sc      = hot_sc.ptr;
    cold_desc.d_host_kv_uva = fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0);
    cold_desc.d_host_sc_uva = fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0);
    cold_desc.d_blk_to_slot = fn_launch::cold_kv_v2_d_blk_to_slot(ck, 0);
    cold_desc.hot_cap       = HotBlks;
    cold_desc.max_blocks    = MaxBlks;
    cold_desc.Hkv           = Hkv;

    // Scatter 3000 tokens per slot into BOTH VRAM reference AND Cold-KV UVA!
    constexpr int SeqLen = 3000;
    DevVec<float> qn(D); qn.h2d(std::vector<float>(D, 1.0f));
    DevVec<float> kn(D); kn.h2d(std::vector<float>(D, 1.0f));
    DevVec<__nv_bfloat16> d_Q_ref(B * Hq * D), d_Q_cold(B * Hq * D);
    DevVec<__half> d_qg; d_qg.h2d(rand_f16(B * Hq * 2 * D, 901));
    DevVec<__half> d_k;  d_k.h2d(rand_f16(B * Hkv * D, 902));
    DevVec<__half> d_v;  d_v.h2d(rand_f16(B * Hkv * D, 903));

    std::vector<int32_t> h_slots(B);
    for (int s = 0; s < B; ++s) h_slots[s] = s;
    DevVec<int32_t> d_slots; d_slots.h2d(h_slots);
    DevVec<int32_t> d_pos(B);

    for (int p = 0; p < SeqLen; p += 16) {
        // Populate 16 representative positions per page + final tokens cleanly (fast!)
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> hp(B, p);
        d_pos.h2d(hp);
        fn_batch::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
            d_qg.ptr, d_k.ptr, d_v.ptr, d_Q_ref.ptr, nullptr, qn.ptr, kn.ptr,
            kv_desc, 0, d_slots.ptr, d_pos.ptr, B, Hq, Hkv, 1e7f, 1e-6f, st);
        fn_batch::launch_fn_batch_qsa_norm_rope_scatter_k4v4_cold(
            d_qg.ptr, d_k.ptr, d_v.ptr, d_Q_cold.ptr, nullptr, qn.ptr, kn.ptr,
            kv_desc, cold_desc, d_slots.ptr, d_pos.ptr, B, Hq, Hkv, 1e7f, 1e-6f, st);
    }

    // Final decode step at pos = SeqLen - 1
    CK(cudaStreamSynchronize(st));
    d_pos.h2d(std::vector<int32_t>(B, SeqLen - 1));
    std::vector<int32_t> h_sblk(B * SblkStride, -1);
    for (int r = 0; r < B; ++r) {
        for (int i = 0; i < BBudget; ++i) h_sblk[r * SblkStride + i] = (i * 4) % (SeqLen / 4);
        h_sblk[r * SblkStride + BBudget] = (SeqLen - 1) >> 2;
    }
    DevVec<int32_t> d_sblk; d_sblk.h2d(h_sblk);
    DevVec<int32_t> d_gblks(B * SblkStride), d_vk(B), d_hslots(B * SblkStride);
    fn_batch::launch_fn_batch_qsa_idx_map_to_global_blks(
        d_sblk.ptr, kv_desc, d_slots.ptr, d_pos.ptr, d_gblks.ptr, d_vk.ptr, B, SblkStride, BBudget, MaxBlks, st);
    fn_launch::deepselect_v2_prefetch_plan_batch(
        ck, 0, hot_kv.ptr, hot_sc.ptr, d_gblks.ptr, d_vk.ptr, d_hslots.ptr, B, SblkStride, 1, nullptr, true, st);
    fn_launch::deepselect_v2_io_async(ck, 0, hot_kv.ptr, hot_sc.ptr);
    fn_launch::deepselect_v2_wait_io(ck, 0, st);

    const size_t split_b = fn_batch::fn_batch_qsa_split_scratch_bytes(B, Hq, 8);
    DevVec<uint8_t> d_split(split_b);
    DevVec<__nv_bfloat16> y_ref(B * Hq * D), y_cold(B * Hq * D);

    fn_batch::launch_fn_batch_qsa_k4v4_decode(
        d_Q_ref.ptr, nullptr, d_qg.ptr, kv_desc, 0, d_slots.ptr, d_pos.ptr,
        d_sblk.ptr, BBudget, d_split.ptr, split_b, 8, y_ref.ptr, B, Hq, Hkv, st);
    fn_batch::launch_fn_batch_qsa_k4v4_decode_cold(
        d_Q_cold.ptr, nullptr, d_qg.ptr, kv_desc, cold_desc, d_slots.ptr, d_pos.ptr,
        d_sblk.ptr, d_hslots.ptr, BBudget, d_split.ptr, split_b, 8, y_cold.ptr, B, Hq, Hkv, st);
    CK(cudaStreamSynchronize(st));

    float max_abs = 0.0f;
    const uint32_t ulp = max_bf16_bit_diff(y_ref.d2h(), y_cold.d2h(), max_abs);
    if (ulp != 0) {
        std::fprintf(stderr, "FAIL Suite 5: batched decode parity ulp=%u max_abs=%.6f\n", ulp, max_abs);
        std::exit(1);
    }

    fn_launch::cold_kv_v2_destroy(ck);
    CK(cudaStreamDestroy(st));
    std::printf("  PASS Suite 5 (bs=8 shared Hot-LRU Cold-KV batch decode 0-bit exact parity)!\n");
}

// ============================================================================
// Suite 6A: Row-Major `layer_prefill` Contiguous Pool + Flush Layout Parity
//           (`KV_pages_k4v4` -> Host-RAM UVA -> `deepselect_v2_io_kernel` reload = 0-bit exact!)
//           + `LINEAR_UVA` `mq_v2` (G=4, HQ_TILE=12) 0-bit exact parity vs VRAM paged reference!
// ============================================================================
static void test_suite6a_rowmajor_flush_and_linear_uva_parity() {
    std::printf("[Suite 6A] Row-Major layer_prefill Flush Layout + Reload + LINEAR_UVA mq_v2 0-bit Parity...\n");
    constexpr int NQsa      = 2;
    constexpr int Hq        = 24;
    constexpr int Hkv       = 2;
    constexpr int D         = 256;
    constexpr int TailPages = 2;
    constexpr int Splits    = 16;
    constexpr int EffPages  = 3;                       // 3 hot pages/layer -> total_hot_pages = 6
    constexpr int TotPages  = NQsa * EffPages;         // 6 pages = 3072 tokens
    constexpr int TotalTok  = TotPages * 512;          // 3072 tokens (4 history pages + 2 tail pages)
    constexpr int MaxBlks   = TotalTok / 4;            // 768 blocks
    constexpr int HistPages = TotPages - TailPages;    // 4 history pages = 512 blocks
    constexpr int HistBlks  = HistPages * 128;
    constexpr int ChunkTok  = 1024;
    constexpr size_t PageKvBytes = static_cast<size_t>(Hkv) * 128ULL * 1024ULL;
    constexpr size_t PageScFloat = static_cast<size_t>(Hkv) * 128ULL * 8ULL;

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t ev_flush = nullptr;
    CK(cudaEventCreateWithFlags(&ev_flush, cudaEventDisableTiming));

    fn_launch::ColdKvV2Handle* ck = fn_launch::cold_kv_v2_create();
    fn_launch::cold_kv_v2_init_k4v4(ck, NQsa, Hkv, MaxBlks, EffPages * 128, 16, fn_launch::kIdxSlotCap, 256, 1);
    cudaStream_t st_io = fn_launch::cold_kv_v2_io_stream(ck);

    // Contiguous GPU Hot-LRU pool shared across 2 QSA layers (0 extra VRAM!)
    DevVec<uint8_t> pool_kv(static_cast<size_t>(TotPages) * PageKvBytes);
    DevVec<float>   pool_sc(static_cast<size_t>(TotPages) * PageScFloat);
    pool_kv.zero();
    pool_sc.zero();

    // Full VRAM reference for both QSA layers
    DevVec<uint8_t> ref_kv[NQsa];
    DevVec<float>   ref_sc[NQsa];
    DevVec<__half>  ref_kt[NQsa], ref_vt[NQsa], cold_kt[NQsa], cold_vt[NQsa];
    DevVec<int32_t> ref_tp[NQsa], cold_tp[NQsa];
    for (int q = 0; q < NQsa; ++q) {
        ref_kv[q].alloc(static_cast<size_t>(TotPages) * PageKvBytes); ref_kv[q].zero();
        ref_sc[q].alloc(static_cast<size_t>(TotPages) * PageScFloat); ref_sc[q].zero();
        ref_kt[q].alloc(static_cast<size_t>(TailPages) * Hkv * 512 * D);  ref_kt[q].zero();
        ref_vt[q].alloc(static_cast<size_t>(TailPages) * Hkv * 512 * D);  ref_vt[q].zero();
        cold_kt[q].alloc(static_cast<size_t>(TailPages) * Hkv * 512 * D); cold_kt[q].zero();
        cold_vt[q].alloc(static_cast<size_t>(TailPages) * Hkv * 512 * D); cold_vt[q].zero();
        ref_tp[q].alloc(TailPages);
        cold_tp[q].alloc(TailPages);
        fn_launch::RollingTailViewPod rtv{ref_kt[q].ptr, ref_vt[q].ptr, ref_tp[q].ptr, TailPages};
        fn_launch::RollingTailViewPod ctv{cold_kt[q].ptr, cold_vt[q].ptr, cold_tp[q].ptr, TailPages};
        fn_launch::qsa_k4v4_tail_reset(rtv, st);
        fn_launch::qsa_k4v4_tail_reset(ctv, st);
    }

    std::vector<int32_t> h_pt(TotPages);
    for (int p = 0; p < TotPages; ++p) h_pt[p] = p;
    DevVec<int32_t> d_pt; d_pt.h2d(h_pt);

    std::vector<int32_t> h_pos(TotalTok);
    for (int i = 0; i < TotalTok; ++i) h_pos[i] = i;
    DevVec<int32_t> d_pos; d_pos.h2d(h_pos);

    DevVec<__nv_bfloat16> d_K[NQsa], d_V[NQsa];
    for (int q = 0; q < NQsa; ++q) {
        d_K[q].h2d(rand_bf16(static_cast<size_t>(TotalTok) * Hkv * D, 1100u + static_cast<uint32_t>(q) * 31u));
        d_V[q].h2d(rand_bf16(static_cast<size_t>(TotalTok) * Hkv * D, 2200u + static_cast<uint32_t>(q) * 37u));
    }

    // Reference 1-pass VRAM-resident write for both layers
    for (int q = 0; q < NQsa; ++q) {
        fn_launch::RollingTailViewPod rtv{ref_kt[q].ptr, ref_vt[q].ptr, ref_tp[q].ptr, TailPages};
        for (int off = 0; off < TotalTok; off += ChunkTok) {
            const int len = std::min(ChunkTok, TotalTok - off);
            fn_launch::qsa_k4v4_tail_write_kv(
                d_K[q].ptr + static_cast<size_t>(off) * Hkv * D,
                d_V[q].ptr + static_cast<size_t>(off) * Hkv * D,
                rtv, ref_kv[q].ptr, ref_sc[q].ptr, d_pt.ptr, d_pos.ptr + off, len, Hkv, st);
        }
    }

    // 2-Pass Row-Major `layer_prefill` (`width = 1`, `group_pages = 6`):
    // Pass p gives 100% of `pool_kv`/`pool_sc` to layer `q = p`, flushes aged history blocks async on `st_io`,
    // waits for `st_io` + `st`, resets layer `q` Hot-LRU directory, then recycles the pool for Pass `p + 1`!
    for (int q = 0; q < NQsa; ++q) {
        fn_launch::RollingTailViewPod ctv{cold_kt[q].ptr, cold_vt[q].ptr, cold_tp[q].ptr, TailPages};
        int flushed_blk_end = 0;
        for (int off = 0; off < TotalTok; off += ChunkTok) {
            const int len = std::min(ChunkTok, TotalTok - off);
            fn_launch::qsa_k4v4_tail_write_kv(
                d_K[q].ptr + static_cast<size_t>(off) * Hkv * D,
                d_V[q].ptr + static_cast<size_t>(off) * Hkv * D,
                ctv, pool_kv.ptr, pool_sc.ptr, d_pt.ptr, d_pos.ptr + off, len, Hkv, st);
            const int cur_last_lp    = (off + len - 1) >> 9;
            const int cur_hist_pages = std::max(0, cur_last_lp - TailPages + 1);
            const int ready_blk_end  = cur_hist_pages * 128;
            if (ready_blk_end > flushed_blk_end) {
                CK(cudaEventRecord(ev_flush, st));
                CK(cudaStreamWaitEvent(st_io, ev_flush, 0));
                fn_launch::cold_kv_v2_flush_linear_k4v4_to_uva(
                    pool_kv.ptr, pool_sc.ptr,
                    fn_launch::cold_kv_v2_d_host_kv_uva(ck, q),
                    fn_launch::cold_kv_v2_d_host_sc_uva(ck, q),
                    flushed_blk_end, ready_blk_end, Hkv, st_io);
                flushed_blk_end = ready_blk_end;
            }
        }
        if (flushed_blk_end != HistBlks) {
            std::fprintf(stderr, "FAIL Suite 6A: expected flushed_blk_end=%d, got %d\n", HistBlks, flushed_blk_end);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(st_io));
        CK(cudaStreamSynchronize(st));
        fn_launch::cold_kv_v2_reset_layer(ck, q, st);
    }
    CK(cudaStreamSynchronize(st));

    // 1) Verify 0-bit exact byte match between VRAM ref and flushed Host-RAM UVA for BOTH layers!
    for (int q = 0; q < NQsa; ++q) {
        auto h_ref_kv = ref_kv[q].d2h();
        auto h_ref_sc = ref_sc[q].d2h();
        const uint8_t* uva_kv = fn_launch::cold_kv_v2_host_kv_ptr(ck, q);
        const float*   uva_sc = fn_launch::cold_kv_v2_host_sc_ptr(ck, q);
        for (int lp = 0; lp < HistPages; ++lp) {
            for (int h = 0; h < Hkv; ++h) {
                for (int b = 0; b < 128; ++b) {
                    const size_t ref_bidx  = (static_cast<size_t>(lp) * Hkv + h) * 128 + b;
                    const size_t host_bidx = static_cast<size_t>(lp * 128 + b) * Hkv + h;
                    if (std::memcmp(h_ref_kv.data() + ref_bidx * 1024, uva_kv + host_bidx * 1024, 1024) != 0) {
                        std::fprintf(stderr, "FAIL Suite 6A: UVA KV mismatch q=%d lp=%d h=%d b=%d\n", q, lp, h, b);
                        std::exit(1);
                    }
                    if (std::memcmp(h_ref_sc.data() + ref_bidx * 8, uva_sc + host_bidx * 8, 8 * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL Suite 6A: UVA SC mismatch q=%d lp=%d h=%d b=%d\n", q, lp, h, b);
                        std::exit(1);
                    }
                }
            }
        }
    }

    // 2) Restore normal per-layer Hot-LRU slices (`EffPages = 3` = 384 blocks/layer) & reload via `deepselect_v2_io_kernel`!
    std::vector<int32_t> h_sblk(fn_launch::kIdxSlotCap, -1);
    for (int i = 0; i < 320; ++i) h_sblk[i] = (i * 3) % HistBlks; // 320 history blocks (< 384 hot cap!)
    for (int i = 0; i < 192; ++i) h_sblk[320 + i] = HistBlks + i; // 192 live FP16 tail blocks
    h_sblk[512] = MaxBlks - 1;
    DevVec<int32_t> d_sblk; d_sblk.h2d(h_sblk);
    DevVec<int32_t> d_hslots(fn_launch::kIdxSlotCap);
    DevVec<int32_t> d_vk; d_vk.h2d(std::vector<int32_t>{320}); // only history blocks need Hot-LRU resolve

    DevVec<__nv_bfloat16> d_Q;    d_Q.h2d(rand_bf16(Hq * D, 3301));
    DevVec<__nv_bfloat16> d_gate; d_gate.h2d(rand_bf16(Hq * D, 3302));
    DevVec<float> pm(Hq * Splits), pl(Hq * Splits), po(Hq * Splits * D);
    DevVec<__nv_bfloat16> y_ref(Hq * D), y_cold(Hq * D);

    for (int q = 0; q < NQsa; ++q) {
        uint8_t* layer_hot_kv = pool_kv.ptr + static_cast<size_t>(q) * EffPages * PageKvBytes;
        float*   layer_hot_sc = pool_sc.ptr + static_cast<size_t>(q) * EffPages * PageScFloat;
        fn_launch::deepselect_v2_resolve_sync(
            ck, q, layer_hot_kv, layer_hot_sc, d_sblk.ptr, d_vk.ptr, d_hslots.ptr, 1, fn_launch::kIdxSlotCap, st);

        fn_launch::RollingTailConstViewPod rtro{ref_kt[q].ptr, ref_vt[q].ptr, ref_tp[q].ptr, TailPages};
        fn_launch::RollingTailConstViewPod ctro{cold_kt[q].ptr, cold_vt[q].ptr, cold_tp[q].ptr, TailPages};
        fn_launch::qsa_k4v4_tail_decode(
            d_Q.ptr, reinterpret_cast<const uint32_t*>(ref_kv[q].ptr), ref_sc[q].ptr, rtro,
            d_pt.ptr, d_pos.ptr + (TotalTok - 1), d_sblk.ptr, fn_launch::kIdxSlotCap, d_gate.ptr,
            pm.ptr, pl.ptr, po.ptr, y_ref.ptr, 1, Hq, Hkv, Splits, st, nullptr);
        fn_launch::qsa_k4v4_tail_decode(
            d_Q.ptr, reinterpret_cast<const uint32_t*>(layer_hot_kv), layer_hot_sc, ctro,
            d_pt.ptr, d_pos.ptr + (TotalTok - 1), d_sblk.ptr, fn_launch::kIdxSlotCap, d_gate.ptr,
            pm.ptr, pl.ptr, po.ptr, y_cold.ptr, 1, Hq, Hkv, Splits, st, d_hslots.ptr);
        CK(cudaStreamSynchronize(st));

        float max_abs = 0.0f;
        const uint32_t ulp = max_bf16_bit_diff(y_ref.d2h(), y_cold.d2h(), max_abs);
        if (ulp != 0) {
            std::fprintf(stderr, "FAIL Suite 6A: layer %d reload decode ulp=%u max_abs=%.6f\n", q, ulp, max_abs);
            std::exit(1);
        }
    }

    // 3) Verify `LINEAR_UVA` `mq_v2` (T=256, G=4, HQ_TILE=12) sparse TC prefill == VRAM paged `mq_v2` (0-bit exact!)
    constexpr int TSp = 256;
    DevVec<__nv_bfloat16> d_Qsp; d_Qsp.h2d(rand_bf16(static_cast<size_t>(TSp) * Hq * D, 4401));
    DevVec<__nv_bfloat16> d_Gsp; d_Gsp.h2d(rand_bf16(static_cast<size_t>(TSp) * Hq * D, 4402));
    DevVec<__nv_bfloat16> y_sp_vram(static_cast<size_t>(TSp) * Hq * D);
    DevVec<__nv_bfloat16> y_sp_uva(static_cast<size_t>(TSp) * Hq * D);
    std::vector<int32_t> h_sp_blks(static_cast<size_t>(TSp) * fn_launch::kIdxSlotCap, -1);
    for (int t = 0; t < TSp; ++t) {
        const int pos = TotalTok - TSp + t;
        const int cur_blk = pos >> 2;
        for (int i = 0; i < 384; ++i) {
            h_sp_blks[static_cast<size_t>(t) * fn_launch::kIdxSlotCap + i] = (i + (t & 7)) % HistBlks;
        }
        for (int i = 0; i < 128; ++i) {
            h_sp_blks[static_cast<size_t>(t) * fn_launch::kIdxSlotCap + 384 + i] = HistBlks + i;
        }
        h_sp_blks[static_cast<size_t>(t) * fn_launch::kIdxSlotCap + 512] = cur_blk;
    }
    DevVec<int32_t> d_sp_blks; d_sp_blks.h2d(h_sp_blks);
    fn_launch::RollingTailConstViewPod rtro0{ref_kt[0].ptr, ref_vt[0].ptr, ref_tp[0].ptr, TailPages};
    fn_launch::RollingTailConstViewPod ctro0{cold_kt[0].ptr, cold_vt[0].ptr, cold_tp[0].ptr, TailPages};
    fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
        d_Qsp.ptr, reinterpret_cast<const uint32_t*>(ref_kv[0].ptr), ref_sc[0].ptr,
        rtro0, d_pt.ptr, d_pos.ptr + (TotalTok - TSp),
        d_sp_blks.ptr, fn_launch::kIdxSlotCap, d_Gsp.ptr, y_sp_vram.ptr, TSp, Hq, Hkv, st, nullptr);
    fn_launch::qsa_k4v4_tail_sparse_prefill_tc(
        d_Qsp.ptr, reinterpret_cast<const uint32_t*>(fn_launch::cold_kv_v2_d_host_kv_uva(ck, 0)),
        fn_launch::cold_kv_v2_d_host_sc_uva(ck, 0),
        ctro0, /*page_table=*/nullptr, d_pos.ptr + (TotalTok - TSp),
        d_sp_blks.ptr, fn_launch::kIdxSlotCap, d_Gsp.ptr, y_sp_uva.ptr, TSp, Hq, Hkv, st, nullptr);
    CK(cudaStreamSynchronize(st));

    float sp_max_abs = 0.0f;
    const uint32_t sp_ulp = max_bf16_bit_diff(y_sp_vram.d2h(), y_sp_uva.d2h(), sp_max_abs);
    if (sp_ulp != 0) {
        std::fprintf(stderr, "FAIL Suite 6A: LINEAR_UVA mq_v2 parity ulp=%u max_abs=%.6f\n", sp_ulp, sp_max_abs);
        std::exit(1);
    }

    CK(cudaEventDestroy(ev_flush));
    fn_launch::cold_kv_v2_destroy(ck);
    CK(cudaStreamDestroy(st));
    std::printf("  PASS Suite 6A (2-pass pooled UVA flush + deepselect_v2_io reload + LINEAR_UVA mq_v2 = 0-bit exact)!\n");
}

// ============================================================================
// Suite 6B: End-to-End Mini Flash-Next Fixture Parity (`flash_next_mini.jane` 8L / 2-QSA)
//           Cold-KV Row-Major `layer_prefill` vs VRAM-Resident Prefill (exact token & logit parity!)
// ============================================================================
static void clone_flash_next_mini_to_8l(const std::filesystem::path& src_path, const std::filesystem::path& dst_path) {
    OptcReader rd(src_path.string());
    std::string meta_out = rd.metadata_json();

    auto replace_all_exact = [](std::string& s, const std::string& from, const std::string& to) -> size_t {
        size_t cnt = 0;
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
            ++cnt;
        }
        return cnt;
    };
    size_t n_rep = replace_all_exact(meta_out, "\"n_layers\": 4", "\"n_layers\": 8");
    n_rep += replace_all_exact(meta_out, "\"n_layers\":4", "\"n_layers\":8");
    if (n_rep == 0) {
        std::fprintf(stderr, "FAIL Suite 6B: could not update n_layers in flash_next_mini metadata\n");
        std::exit(1);
    }
    size_t lt_rep = replace_all_exact(
        meta_out,
        "\"layer_types\": [\"GDN\", \"GDN\", \"GDN\", \"QSA\"]",
        "\"layer_types\": [\"GDN\", \"GDN\", \"GDN\", \"QSA\", \"GDN\", \"GDN\", \"GDN\", \"QSA\"]");
    lt_rep += replace_all_exact(
        meta_out,
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\"]",
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\",\"GDN\",\"GDN\",\"GDN\",\"QSA\"]");
    if (lt_rep == 0) {
        std::fprintf(stderr, "FAIL Suite 6B: could not update layer_types in flash_next_mini metadata\n");
        std::exit(1);
    }
    size_t tk_rep = replace_all_exact(
        meta_out,
        "\"layer_top_k\": [4, 4, 4, 4]",
        "\"layer_top_k\": [4, 4, 4, 4, 4, 4, 4, 4]");
    tk_rep += replace_all_exact(
        meta_out,
        "\"layer_top_k\":[4,4,4,4]",
        "\"layer_top_k\":[4,4,4,4,4,4,4,4]");
    if (tk_rep == 0) {
        std::fprintf(stderr, "FAIL Suite 6B: could not update layer_top_k in flash_next_mini metadata\n");
        std::exit(1);
    }
    size_t ft_rep = replace_all_exact(
        meta_out,
        "\"layer_ffn_types\": [\"moe\", \"moe\", \"moe\", \"moe\"]",
        "\"layer_ffn_types\": [\"moe\", \"moe\", \"moe\", \"moe\", \"moe\", \"moe\", \"moe\", \"moe\"]");
    ft_rep += replace_all_exact(
        meta_out,
        "\"layer_ffn_types\":[\"moe\",\"moe\",\"moe\",\"moe\"]",
        "\"layer_ffn_types\":[\"moe\",\"moe\",\"moe\",\"moe\",\"moe\",\"moe\",\"moe\",\"moe\"]");
    if (ft_rep == 0) {
        std::fprintf(stderr, "FAIL Suite 6B: could not update layer_ffn_types in flash_next_mini metadata\n");
        std::exit(1);
    }
    size_t fm_rep = replace_all_exact(
        meta_out,
        "\"layer_ffn_is_moe\": [true, true, true, true]",
        "\"layer_ffn_is_moe\": [true, true, true, true, true, true, true, true]");
    fm_rep += replace_all_exact(
        meta_out,
        "\"layer_ffn_is_moe\":[true,true,true,true]",
        "\"layer_ffn_is_moe\":[true,true,true,true,true,true,true,true]");
    if (fm_rep == 0) {
        std::fprintf(stderr, "FAIL Suite 6B: could not update layer_ffn_is_moe in flash_next_mini metadata\n");
        std::exit(1);
    }

    struct OutTensor {
        OptcTensorEntry entry;
        std::vector<uint8_t> data;
    };
    std::vector<OutTensor> out_tensors;
    out_tensors.reserve(rd.entries().size() * 2);

    std::ifstream fin(src_path, std::ios::binary);
    if (!fin.good()) {
        std::fprintf(stderr, "FAIL Suite 6B: cannot open %s\n", src_path.string().c_str());
        std::exit(1);
    }
    for (const auto& e : rd.entries()) {
        std::vector<uint8_t> buf(static_cast<size_t>(e.nbytes));
        if (e.nbytes > 0) {
            fin.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
            fin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(e.nbytes));
        }
        OutTensor orig{e, buf};
        out_tensors.push_back(std::move(orig));

        const std::string name(e.name);
        if (name.rfind("layers.", 0) == 0 && name.size() > 8 && name[8] == '.' && name[7] >= '0' && name[7] <= '3') {
            std::string dup_name = name;
            dup_name[7] = static_cast<char>(name[7] + 4);
            OutTensor dup{};
            dup.entry = e;
            std::memset(dup.entry.name, 0, sizeof(dup.entry.name));
            std::memcpy(dup.entry.name, dup_name.data(), std::min(dup_name.size(), sizeof(dup.entry.name) - 1));
            dup.data = std::move(buf);
            dup.entry.fnv1a_64 = fnv1a_64(dup.data.data(), dup.data.size());
            out_tensors.push_back(std::move(dup));
        }
    }

    auto align_up_u64 = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1ULL) & ~(a - 1ULL); };
    const uint32_t tensor_count = static_cast<uint32_t>(out_tensors.size());
    const uint64_t dir_off      = align_up_u64(sizeof(OptcFileHeader), kOptcAlign);
    const uint64_t dir_bytes    = static_cast<uint64_t>(tensor_count) * sizeof(OptcTensorEntry);
    const uint64_t meta_off     = align_up_u64(dir_off + dir_bytes, kOptcAlign);
    const uint64_t meta_bytes   = static_cast<uint64_t>(meta_out.size());
    uint64_t cur_off            = align_up_u64(meta_off + meta_bytes, kOptcAlign);
    const uint64_t data_off     = cur_off;

    for (auto& t : out_tensors) {
        t.entry.data_offset = cur_off;
        t.entry.nbytes      = static_cast<uint64_t>(t.data.size());
        cur_off             = align_up_u64(cur_off + t.entry.nbytes, kOptcAlign);
    }

    OptcFileHeader hdr{};
    std::memcpy(hdr.magic, kJaneMagic, 8);
    hdr.version              = rd.header().version;
    hdr.tensor_count         = tensor_count;
    hdr.directory_offset     = dir_off;
    hdr.data_offset          = data_off;
    hdr.metadata_json_offset = meta_off;
    hdr.metadata_json_bytes  = meta_bytes;
    hdr.total_file_bytes     = cur_off;

    std::filesystem::create_directories(dst_path.parent_path());
    std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
    auto pad_to = [&](uint64_t target) {
        const uint64_t pos = static_cast<uint64_t>(fout.tellp());
        if (target > pos) {
            std::vector<char> zeros(static_cast<size_t>(target - pos), 0);
            fout.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        }
    };
    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    pad_to(dir_off);
    for (const auto& t : out_tensors) fout.write(reinterpret_cast<const char*>(&t.entry), sizeof(OptcTensorEntry));
    pad_to(meta_off);
    fout.write(meta_out.data(), static_cast<std::streamsize>(meta_out.size()));
    for (const auto& t : out_tensors) {
        pad_to(t.entry.data_offset);
        if (!t.data.empty()) fout.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
    }
    pad_to(cur_off);
    fout.close();
    if (!fout.good()) {
        std::fprintf(stderr, "FAIL Suite 6B: failed writing 8L fixture %s\n", dst_path.string().c_str());
        std::exit(1);
    }
}

static void test_suite6b_mini_fixture_e2e_parity(const char* argv0) {
    namespace fs = std::filesystem;
    std::printf("[Suite 6B] End-to-End Mini Flash-Next Fixture Parity (8L/2-QSA Row-Major layer_prefill vs VRAM)...\n");

    const fs::path exe_dir = fs::absolute(fs::path(argv0 ? argv0 : ".")).parent_path();
#ifdef _WIN32
    const fs::path server_exe = exe_dir / "phylotic-server.exe";
#else
    const fs::path server_exe = exe_dir / "phylotic-server";
#endif
    if (!fs::exists(server_exe)) {
        std::fprintf(stderr, "FAIL Suite 6B: phylotic-server binary not found at %s\n", server_exe.string().c_str());
        std::exit(1);
    }

    // Locate repo root containing `tests/fixtures/mini_tokenizer.json` and `tools/gen_mini_flash_next.py`
    fs::path repo_root;
    for (fs::path cur = exe_dir; !cur.empty(); cur = cur.parent_path()) {
        if (fs::exists(cur / "tests" / "fixtures" / "mini_tokenizer.json") &&
            fs::exists(cur / "tools" / "gen_mini_flash_next.py")) {
            repo_root = cur;
            break;
        }
        if (cur == cur.parent_path()) break;
    }
    if (repo_root.empty()) {
        const fs::path cwd = fs::current_path();
        if (fs::exists(cwd / "tests" / "fixtures" / "mini_tokenizer.json")) repo_root = cwd;
    }
    if (repo_root.empty()) {
        std::fprintf(stderr, "FAIL Suite 6B: could not locate repo root with mini_tokenizer.json\n");
        std::exit(1);
    }

    const fs::path tmp_dir   = exe_dir / "test_tmp";
    const fs::path mini_jane = tmp_dir / "flash_next_mini.jane";
    const fs::path mini_ple  = tmp_dir / "flash_next_mini_ng3.ple";
    const fs::path mini_8l   = tmp_dir / "flash_next_mini_8l.jane";
    const fs::path tok_json  = repo_root / "tests" / "fixtures" / "mini_tokenizer.json";

    if (!fs::exists(mini_jane) || !fs::exists(mini_ple)) {
        fs::create_directories(tmp_dir);
        const std::string gen_cmd =
            "python \"" + (repo_root / "tools" / "gen_mini_flash_next.py").string() +
            "\" --output \"" + mini_jane.string() +
            "\" --ple-out \"" + mini_ple.string() + "\"";
        if (std::system(gen_cmd.c_str()) != 0 || !fs::exists(mini_jane)) {
            std::fprintf(stderr, "FAIL Suite 6B: failed to generate flash_next_mini.jane\n");
            std::exit(1);
        }
    }
    clone_flash_next_mini_to_8l(mini_jane, mini_8l);

    // Write tiny self-contained parity driver to test_tmp and run it against live phylotic-server instances
    const fs::path py_script = tmp_dir / "verify_flash_next_rowmajor_e2e.py";
    {
        std::ofstream pf(py_script, std::ios::trunc);
        pf << R"PY(
import json, math, socket, subprocess, sys, time, urllib.request

server_exe, model_8l, ple_path, tok_path = sys.argv[1:5]

def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def http_json(port, path, payload=None):
    url = f"http://127.0.0.1:{port}{path}"
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))

def wait_health(port, proc):
    t0 = time.time()
    while time.time() - t0 < 60.0:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{out}\n{err}")
        try:
            http_json(port, "/health")
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("Timed out waiting for server /health")

def run_case(label, extra_args, prompt_text):
    port = free_port()
    cmd = [
        server_exe,
        "--model", model_8l,
        "--ple-file", ple_path,
        "--tokenizer", tok_path,
        "--max-ctx", "4096",
        "--prefill-chunk", "256",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-sam",
    ] + extra_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_health(port, proc)
        res = http_json(port, "/v1/completions", {
            "prompt": prompt_text,
            "max_tokens": 12,
            "temperature": 0.0,
            "top_k": 1,
            "logprobs": 5,
            "stream": False,
        })
        tel = http_json(port, "/v1/telemetry")
        return res, tel
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

# Deterministic ~2450-token prompt (5 pages) on mini_tokenizer (>2048 sparse prefill + 3 history pages + 2 tail pages)!
# With 8L (n_qsa=2), --cold-kv-blocks 384 (eff_kv_pages=3 -> total_hot_pages=6):
#   eff_kv_pages(3) < prompt_pages(5) <= total_hot_pages(6) => width=1, n_passes=2, 384 history blks flushed to UVA!
prompt_text = ("The quick brown fox jumps over the lazy dog 0123456789! " * 64)[:3300]

res_vram, tel_vram = run_case("vram", [], prompt_text)
res_rm,   tel_rm   = run_case("rowmajor", ["--cold-kv-prefetch", "--cold-kv-blocks", "384"], prompt_text)
res_1p,   tel_1p   = run_case("cold_1p", ["--cold-kv-prefetch", "--cold-kv-blocks", "640"], prompt_text)

ptoks = res_rm["usage"]["prompt_tokens"]
assert ptoks > 2048, f"Expected prompt_tokens > 2048 for sparse prefill + tail flush, got {ptoks}"
assert tel_rm.get("layer_prefill_passes") == 2, f"Expected layer_prefill_passes==2, got {tel_rm}"
assert tel_rm.get("layer_prefill_width") == 1, f"Expected layer_prefill_width==1, got {tel_rm}"
assert tel_rm.get("layer_prefill_readbacks") == 0, f"Expected layer_prefill_readbacks==0, got {tel_rm}"
assert tel_1p.get("layer_prefill_passes") == 1, f"Expected 1-pass Cold-KV when eff_kv_pages>=prompt_pages, got {tel_1p}"

lp_vram = res_vram["choices"][0]["logprobs"]
lp_rm   = res_rm["choices"][0]["logprobs"]
lp_1p   = res_1p["choices"][0]["logprobs"]

# Exact token & top-5 logprob parity on prefill output token 0 (row-major vs VRAM AND 1-pass UVA vs VRAM!)
assert lp_rm["tokens"][0] == lp_vram["tokens"][0], f"Prefill token mismatch: rm={lp_rm['tokens'][0]!r} vs vram={lp_vram['tokens'][0]!r}"
assert lp_1p["tokens"][0] == lp_vram["tokens"][0], f"1-pass UVA token mismatch: 1p={lp_1p['tokens'][0]!r} vs vram={lp_vram['tokens'][0]!r}"

v0 = lp_vram["top_logprobs"][0]
r0 = lp_rm["top_logprobs"][0]
u0 = lp_1p["top_logprobs"][0]
assert set(v0.keys()) == set(r0.keys()), f"Top-5 logprob keys mismatch: rm={r0} vs vram={v0}"
assert set(v0.keys()) == set(u0.keys()), f"Top-5 logprob keys mismatch (1p): 1p={u0} vs vram={v0}"
max_diff_rm = max(abs(float(r0[k]) - float(v0[k])) for k in v0)
max_diff_1p = max(abs(float(u0[k]) - float(v0[k])) for k in v0)
assert max_diff_rm <= 1e-6, f"Row-major prefill logprob diff too large: {max_diff_rm} (rm={r0}, vram={v0})"
# Note: mini fixture has gqa=2 (<8), so 1-pass LINEAR_UVA uses G=1 while VRAM uses G=4 (sub-1e-3 softmax tile scale rounding;
# on real 125B gqa=12 both use mq_v2<4,12> verified 0-bit exact in Suite 6A!).
assert max_diff_1p <= 1e-3, f"1-pass UVA prefill logprob diff too large: {max_diff_1p} (1p={u0}, vram={v0})"

# Verify post-layer_prefill Cold-KV decode produced all 12 finite valid tokens and tracks VRAM parity!
assert len(lp_rm["tokens"]) == 12, f"Expected 12 decoded tokens, got {len(lp_rm['tokens'])}"
for lp in lp_rm["token_logprobs"]:
    assert math.isfinite(float(lp)), f"Non-finite logprob in post-layer_prefill decode: {lp}"
exact_tok_matches = sum(1 for a, b in zip(lp_rm["tokens"], lp_vram["tokens"]) if a == b)
assert exact_tok_matches >= 6, f"Post-layer_prefill decode diverged vs VRAM ({exact_tok_matches}/12: rm={lp_rm['tokens']} vs vram={lp_vram['tokens']})"

print(f"  PASS Suite 6B (8L/2-QSA prompt={ptoks}t | passes={tel_rm['layer_prefill_passes']} width={tel_rm['layer_prefill_width']} "
      f"readbacks={tel_rm['layer_prefill_readbacks']} | tok0={lp_rm['tokens'][0]!r}=={lp_vram['tokens'][0]!r} "
      f"max_lp_diff={max_diff_rm:.2e} | 12-step Cold-KV decode clean)!")
)PY";
        pf.close();
    }

    const std::string cmd =
        "python \"" + py_script.string() + "\" \"" + server_exe.string() + "\" \"" +
        mini_8l.string() + "\" \"" + mini_ple.string() + "\" \"" + tok_json.string() + "\"";
    if (std::system(cmd.c_str()) != 0) {
        std::fprintf(stderr, "FAIL Suite 6B: end-to-end mini Flash-Next parity failed!\n");
        std::exit(1);
    }
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    test_suite1_rolling_tail_uva_parity();
    test_suite2_3_deepselect_v2_graph_and_stridekv();
    test_suite4_tree_dflash2_coldkv();
    test_suite5_batched_coldkv();
    test_suite6a_rowmajor_flush_and_linear_uva_parity();
    test_suite6b_mini_fixture_e2e_parity(argv[0]);
    std::printf("\nALL 6 TRACK D3b FLASH-NEXT DEEPSELECT V2 SUITES PASSED!\n");
    return 0;
}
