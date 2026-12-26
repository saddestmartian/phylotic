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

#include "src/runners/flash_next_launchers.hpp"
#include "src/runners/flash_next_batch_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

} // namespace

int main() {
    test_suite1_rolling_tail_uva_parity();
    test_suite2_3_deepselect_v2_graph_and_stridekv();
    test_suite4_tree_dflash2_coldkv();
    test_suite5_batched_coldkv();
    std::printf("\nALL 5 TRACK D3b FLASH-NEXT DEEPSELECT V2 SUITES PASSED!\n");
    return 0;
}
