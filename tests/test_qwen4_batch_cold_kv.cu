// Track D3b Follow-Up A2 — Qwen4 Batched `c>1` DeepSelect-v2 Cold-KV Verification (`tests/test_qwen4_batch_cold_kv.cu`)
//
// Suites:
//   Suite 1: Kernel-Level Parity (`K8V8` & `K4V4`, `c=4` + dummy row, `fuse_h64_rot` false & true):
//            - `scatter_cold` write-through (UVA + Hot-LRU mirror)
//            - `decode_cold` & `varlen_prefill_cold` under 100% UVA miss, mixed Hot-LRU hit/miss
//              (via `ColdKvStore::init_v2` + `prefetch_plan_v2_gpu` + `launch_io_async_v2_gpu` +
//              `wait_io_v2_gpu` + `lookup_resident_slots(..., miss_sentinel=-1)`), and write-through
//              update to an already-resident partial block -> 0-bit exact parity vs resident paged!
//            - `score_resident_paged` exact bit-for-bit parity on resident + `self_blk`, `-inf` on cold!
//            - Dummy-row (`slot = -1`) invariance across all Cold-KV kernels.
//   Suite 2: Full End-to-End `OptcEngine` `c=4` Batched Cold-KV (`K8V8` & `K4V4`) on 8-layer `qwen4_mini_8l_d3b.jane`:
//            - Index-only `VmmPagedBlockPool` (`sub_bytes[0..1] == 256`) + lazy `batch_cold_kv_` (`0 B` extra hot VRAM!)
//            - Exact 0-bit parity vs resident paged `c=4` in dense causal regime (`pos < idx_budget`)
//            - Sparse regime (`pos >= idx_budget`, L-3 async prefetch `l=0->3` & `l=4->7`, rotated-Q lerp,
//              resident-only reselection, Hot-LRU + UVA fallback) + 10x CUDA Graph `diff_bits == 0`!
//            - StrideKV (`s=2`) Batched Cold-KV `c=4` + 10x CUDA Graph `diff_bits == 0`!

#include "optc/engine.hpp"
#include "optc/paged_kv_pool.hpp"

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
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace optc;

namespace {

#define CHECK_TRUE(cond, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

#define CK(expr)                                                                  \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "[FAIL] CUDA %s:%d (%s): %s\n",                  \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e));      \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

static q4_batch::Qwen4BatchQsaKvDesc to_q4_kv_desc(const PagedKvDeviceView& v) noexcept {
    q4_batch::Qwen4BatchQsaKvDesc out{};
    out.pool_base          = v.pool_base;
    out.d_block_tables     = v.d_block_tables;
    out.bt_stride          = v.bt_stride;
    out.max_slots          = v.max_slots;
    out.num_layers         = v.num_layers;
    out.page_tokens        = v.page_tokens;
    out.num_sub_tensors    = v.num_sub_tensors;
    out.page_stride_bytes  = v.page_stride_bytes;
    out.layer_stride_bytes = v.layer_stride_bytes;
    for (int i = 0; i < kPagedKvMaxSubTensors; ++i) {
        out.sub_offsets[i] = v.sub_offsets[i];
        out.sub_bytes[i]   = v.sub_bytes[i];
    }
    return out;
}

static size_t count_diff_bits_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    CHECK_TRUE(a.size() == b.size(), "size mismatch: %zu vs %zu", a.size(), b.size());
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diff;
    }
    return diff;
}

static size_t count_diff_bits_f32(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size(), "size mismatch: %zu vs %zu", a.size(), b.size());
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) ++diff;
    }
    return diff;
}

// ============================================================================
// Suite 1: Kernel-Level Cold-KV Parity (`K8V8` & `K4V4`, `c=4` + dummy row)
// ============================================================================
static void run_suite1_kernel_mode(q4_batch::Qwen4BatchKvMode kv_mode, bool fuse_h64_rot) {
    const char* mode_name = (kv_mode == q4_batch::QWEN4_KV_K4V4) ? "K4V4" : "K8V8";
    const int Hq         = 8;
    const int Hkv        = 2;
    const int D          = 256;
    const int H_idx      = 4;
    const int D_idx      = 128;
    const int idx_budget = 16;  // 4 sparse blocks
    const int B_budget   = idx_budget / 4;
    const int max_slots  = 4;
    const int max_pages_per_slot = 2;
    const int total_pages = 8;  // 8 * 128 = 1024 global logical blocks
    const int hot_blocks  = 128; // 1 hot page = 128 slots in VRAM Hot-LRU (forces mix!)

    const size_t blk_kv_bytes = (kv_mode == q4_batch::QWEN4_KV_K4V4) ? 1024ULL : 2048ULL;
    const size_t blk_sc_bytes = 8ULL * sizeof(float);

    // 1) Resident reference PagedKvPool (`sub[0..1]` = full KV, `sub[2..3]` = indexer K)
    VmmPagedBlockPool res_pool;
    {
        PagedKvPoolConfig cfg{};
        cfg.max_slots = max_slots;
        cfg.max_pages_per_slot = max_pages_per_slot;
        cfg.total_pages = total_pages;
        cfg.page_tokens = 512;
        cfg.num_layers = 1;
        cfg.num_sub_tensors = 4;
        cfg.sub_tensor_bytes = {
            static_cast<size_t>(Hkv) * 128ULL * blk_kv_bytes,
            static_cast<size_t>(Hkv) * 128ULL * blk_sc_bytes,
            128ULL * (D_idx / 4) * sizeof(int32_t),
            128ULL * sizeof(float)
        };
        cfg.vram_budget_bytes = 64ULL << 20;
        cfg.force_cuda_malloc_fallback = true;
        cfg.enable_cow_prefix_cache = false;
        CHECK_TRUE(res_pool.init(cfg), "res_pool.init failed: %s", res_pool.last_error().c_str());
    }

    // 2) Index-only PagedKvPool (`sub[0..1]` = 256 B placeholders, `sub[2..3]` = indexer K)
    VmmPagedBlockPool cold_idx_pool;
    {
        PagedKvPoolConfig cfg{};
        cfg.max_slots = max_slots;
        cfg.max_pages_per_slot = max_pages_per_slot;
        cfg.total_pages = total_pages;
        cfg.page_tokens = 512;
        cfg.num_layers = 1;
        cfg.num_sub_tensors = 4;
        cfg.sub_tensor_bytes = {
            256ULL,
            256ULL,
            128ULL * (D_idx / 4) * sizeof(int32_t),
            128ULL * sizeof(float)
        };
        cfg.vram_budget_bytes = 16ULL << 20;
        cfg.force_cuda_malloc_fallback = true;
        cfg.enable_cow_prefix_cache = false;
        CHECK_TRUE(cold_idx_pool.init(cfg), "cold_idx_pool.init failed: %s", cold_idx_pool.last_error().c_str());
    }

    // Allocate identical physical page mappings on both pools for all 4 slots (2 pages each)
    for (int s = 0; s < max_slots; ++s) {
        std::vector<int32_t> p1, p2;
        CHECK_TRUE(res_pool.alloc_pages_for_slot(s, 2, p1), "res alloc failed");
        CHECK_TRUE(cold_idx_pool.alloc_pages_for_slot(s, 2, p2), "cold alloc failed");
        CHECK_TRUE(p1 == p2, "physical page IDs must match for direct comparison");
        CHECK_TRUE(res_pool.sync_slot_block_table_to_device(s, nullptr), "res sync bt failed");
        CHECK_TRUE(cold_idx_pool.sync_slot_block_table_to_device(s, nullptr), "cold sync bt failed");
    }

    // 3) ColdKvStore v2 + VRAM Hot-LRU buffer
    ColdKvStore cold_store;
    auto codec_spec = kernels::deepselect::get_cold_kv_codec_spec(
        (kv_mode == q4_batch::QWEN4_KV_K4V4)
            ? kernels::deepselect::ColdKvCodec::K4V4_4TOK_H2
            : kernels::deepselect::ColdKvCodec::K8V8_4TOK_H2);
    codec_spec.Hkv = Hkv;
    cold_store.init_v2(/*n_sparse_layers=*/1, codec_spec, total_pages * 128, hot_blocks,
                       /*max_bs=*/16, /*max_topk=*/B_budget, /*io_depth=*/64, /*stride_s=*/1);

    uint8_t* d_hot_kv = nullptr;
    float*   d_hot_sc = nullptr;
    const size_t hot_kv_bytes = static_cast<size_t>(hot_blocks / 128) * Hkv * 128ULL * blk_kv_bytes;
    const size_t hot_sc_bytes = static_cast<size_t>(hot_blocks / 128) * Hkv * 128ULL * blk_sc_bytes;
    CK(cudaMalloc(&d_hot_kv, hot_kv_bytes));
    CK(cudaMalloc(&d_hot_sc, hot_sc_bytes));
    CK(cudaMemset(d_hot_kv, 0, hot_kv_bytes));
    CK(cudaMemset(d_hot_sc, 0, hot_sc_bytes));

    q4_batch::Qwen4BatchColdKvDesc cold_desc{};
    cold_desc.d_hot_kv      = d_hot_kv;
    cold_desc.d_hot_sc      = d_hot_sc;
    cold_desc.d_host_kv_uva = cold_store.layers[0].d_host_kv_uva;
    cold_desc.d_host_sc_uva = cold_store.layers[0].d_host_sc_uva;
    cold_desc.d_blk_to_slot = cold_store.layers[0].d_blk_to_slot;
    cold_desc.hot_cap       = cold_store.hot_cap;
    cold_desc.max_blocks    = cold_store.max_blocks;
    cold_desc.Hkv           = Hkv;
    cold_desc.kv_mode       = kv_mode;

    const auto res_kv_desc  = to_q4_kv_desc(res_pool.device_view());
    const auto cold_kv_desc = to_q4_kv_desc(cold_idx_pool.device_view());

    // 4) Build synthetic prompt rows for 4 slots:
    //    slot 0: 10 tok (dense <= 16, partial tail 2)
    //    slot 1: 27 tok (sparse > 16, partial tail 3)
    //    slot 2: 33 tok (sparse > 16, partial tail 1)
    //    slot 3: 520 tok (crosses page boundary 512!, sparse > 16)
    const int slot_lens[4] = {10, 27, 33, 520};
    int total_pf_rows = 0;
    for (int s = 0; s < 4; ++s) total_pf_rows += slot_lens[s];

    std::mt19937 rng(42 + static_cast<int>(kv_mode) * 100 + (fuse_h64_rot ? 1 : 0));
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

    std::vector<__nv_bfloat16> h_qg(static_cast<size_t>(total_pf_rows) * 2 * Hq * D);
    std::vector<__nv_bfloat16> h_kv(static_cast<size_t>(total_pf_rows) * 2 * Hkv * D);
    std::vector<float> h_qgam(D), h_kgam(D);
    for (auto& v : h_qg) v = __float2bfloat16(dist(rng));
    for (auto& v : h_kv) v = __float2bfloat16(dist(rng));
    for (int i = 0; i < D; ++i) { h_qgam[i] = 0.8f + 0.002f * i; h_kgam[i] = 1.1f - 0.001f * i; }

    std::vector<int32_t> h_row_slot(total_pf_rows), h_row_pos(total_pf_rows);
    int cur = 0;
    for (int s = 0; s < 4; ++s) {
        for (int p = 0; p < slot_lens[s]; ++p) {
            h_row_slot[cur] = s;
            h_row_pos[cur]  = p;
            ++cur;
        }
    }

    __nv_bfloat16 *d_qg = nullptr, *d_kv = nullptr, *d_q_res = nullptr, *d_q_cold = nullptr;
    __nv_bfloat16 *d_y_res = nullptr, *d_y_cold = nullptr;
    float *d_qgam = nullptr, *d_kgam = nullptr;
    int32_t *d_r2s = nullptr, *d_rpos = nullptr;
    void* d_split_ws = nullptr;
    const size_t split_ws_b = q4_batch::qwen4_batch_qsa_split_scratch_bytes(8, Hq, 4);

    CK(cudaMalloc(&d_qg, h_qg.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kv, h_kv.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_q_res, static_cast<size_t>(total_pf_rows) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_q_cold, static_cast<size_t>(total_pf_rows) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_y_res, static_cast<size_t>(total_pf_rows) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_y_cold, static_cast<size_t>(total_pf_rows) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qgam, D * sizeof(float)));
    CK(cudaMalloc(&d_kgam, D * sizeof(float)));
    CK(cudaMalloc(&d_r2s, static_cast<size_t>(total_pf_rows) * sizeof(int32_t)));
    CK(cudaMalloc(&d_rpos, static_cast<size_t>(total_pf_rows) * sizeof(int32_t)));
    CK(cudaMalloc(&d_split_ws, split_ws_b));

    CK(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qgam, h_qgam.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kgam, h_kgam.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_r2s, h_row_slot.data(), h_row_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rpos, h_row_pos.data(), h_row_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Scatter all prefill rows into BOTH resident pool and Cold-KV UVA
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter(
        d_qg, d_kv, d_q_res, d_qgam, d_kgam, res_kv_desc, 0,
        d_r2s, d_rpos, total_pf_rows, Hq, Hkv, kv_mode);
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter_cold(
        d_qg, d_kv, d_q_cold, d_qgam, d_kgam, cold_kv_desc, cold_desc,
        d_r2s, d_rpos, total_pf_rows, Hq, Hkv, kv_mode);
    CK(cudaDeviceSynchronize());

    // Verify Q_out 0-bit exact parity
    std::vector<uint16_t> h_qr(static_cast<size_t>(total_pf_rows) * Hq * D);
    std::vector<uint16_t> h_qc(static_cast<size_t>(total_pf_rows) * Hq * D);
    CK(cudaMemcpy(h_qr.data(), d_q_res, h_qr.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_qc.data(), d_q_cold, h_qc.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(count_diff_bits_u16(h_qr, h_qc) == 0, "[%s rot=%d] scatter_cold Q_out mismatch!", mode_name, int(fuse_h64_rot));

    // Varlen prefill dense attention parity (100% UVA fallback since Hot-LRU is empty!)
    q4_batch::launch_qwen4_batch_qsa_varlen_prefill(
        d_q_res, d_qg + Hq * D, 2 * Hq * D, res_kv_desc, 0,
        d_r2s, d_rpos, nullptr, B_budget, d_split_ws, split_ws_b, 4,
        d_y_res, total_pf_rows, Hq, Hkv, kv_mode, fuse_h64_rot);
    q4_batch::launch_qwen4_batch_qsa_varlen_prefill_cold(
        d_q_cold, d_qg + Hq * D, 2 * Hq * D, cold_kv_desc, cold_desc,
        d_r2s, d_rpos, nullptr, nullptr, B_budget, d_split_ws, split_ws_b, 4,
        d_y_cold, total_pf_rows, Hq, Hkv, kv_mode, fuse_h64_rot);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_yr(static_cast<size_t>(total_pf_rows) * Hq * D);
    std::vector<uint16_t> h_yc(static_cast<size_t>(total_pf_rows) * Hq * D);
    CK(cudaMemcpy(h_yr.data(), d_y_res, h_yr.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_yc.data(), d_y_cold, h_yc.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(count_diff_bits_u16(h_yr, h_yc) == 0, "[%s rot=%d] varlen_prefill_cold UVA parity mismatch!", mode_name, int(fuse_h64_rot));

    // 5) Decode step with B=5 rows: slots {0, 1, 2, 3, -1 (dummy!)}
    const int B = 5;
    std::vector<int32_t> h_dec_slot = {0, 1, 2, 3, -1};
    std::vector<int32_t> h_dec_pos  = {slot_lens[0], slot_lens[1], slot_lens[2], slot_lens[3], 999};
    // Sparse blocks [B, B_budget=4]:
    //   row 0 (pos=10, dense bypass <= 16)
    //   row 1 (pos=27, sparse): blocks {0, 2, 5, 6} (6 is partial self-block!)
    //   row 2 (pos=33, sparse): blocks {1, 3, 7, 8} (8 is partial self-block!)
    //   row 3 (pos=520, sparse across page 0 & page 1!): blocks {0, 64, 127, 130}
    //   row 4 (dummy slot=-1): garbage block IDs that MUST never be dereferenced!
    std::vector<int32_t> h_sblks = {
        0, 1, 2, 0,
        0, 2, 5, 6,
        1, 3, 7, 8,
        0, 64, 127, 130,
        999999, -5, 12345, 77777
    };

    int32_t *d_dec_r2s = nullptr, *d_dec_rpos = nullptr, *d_sblks = nullptr;
    int32_t *d_gblks = nullptr, *d_valid_k = nullptr, *d_hot_slots = nullptr;
    CK(cudaMalloc(&d_dec_r2s, B * sizeof(int32_t)));
    CK(cudaMalloc(&d_dec_rpos, B * sizeof(int32_t)));
    CK(cudaMalloc(&d_sblks, h_sblks.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_gblks, B * B_budget * sizeof(int32_t)));
    CK(cudaMalloc(&d_valid_k, B * sizeof(int32_t)));
    CK(cudaMalloc(&d_hot_slots, B * B_budget * sizeof(int32_t)));
    CK(cudaMemcpy(d_dec_r2s, h_dec_slot.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dec_rpos, h_dec_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sblks, h_sblks.data(), h_sblks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Scatter new decode token (using first B rows of d_qg/d_kv as inputs)
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter(
        d_qg, d_kv, d_q_res, d_qgam, d_kgam, res_kv_desc, 0,
        d_dec_r2s, d_dec_rpos, B, Hq, Hkv, kv_mode);
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter_cold(
        d_qg, d_kv, d_q_cold, d_qgam, d_kgam, cold_kv_desc, cold_desc,
        d_dec_r2s, d_dec_rpos, B, Hq, Hkv, kv_mode);

    // Map sparse blocks -> global blocks & load ONLY the first 2 rows (slots 0 & 1) into Hot-LRU via DeepSelect v2!
    // Rows 2 & 3 stay COLD in UVA -> exercises simultaneous Hot-LRU hit AND transparent UVA miss in ONE kernel launch!
    q4_batch::launch_qwen4_batch_qsa_idx_map_to_global_blks(
        d_sblks, cold_kv_desc, d_dec_r2s, d_dec_rpos, d_gblks, d_valid_k,
        B, B_budget, cold_desc.max_blocks, idx_budget);
    cold_store.prefetch_plan_v2_gpu(
        0, d_gblks, d_valid_k, nullptr, nullptr, /*bs=*/2, B_budget, d_hot_kv, d_hot_sc, nullptr);
    cold_store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
    cold_store.wait_io_v2_gpu(0, nullptr);

    // Lookup resident slots for ALL B=5 rows with `miss_sentinel = -1`
    kernels::deepselect::launch_deepselect_v2_lookup_resident_slots(
        cold_store.make_ds_v2_desc(0, d_hot_kv, d_hot_sc),
        d_gblks, d_valid_k, nullptr, d_hot_slots, B, B_budget, nullptr,
        /*stride_s_override=*/1, nullptr, 0, nullptr, /*touch_ref=*/true, /*miss_sentinel=*/-1);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_hslots(B * B_budget);
    CK(cudaMemcpy(h_hslots.data(), d_hot_slots, h_hslots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int n_hits = 0, n_misses = 0;
    for (int r = 0; r < 2; ++r) {
        const int lim = (r == 0) ? 3 : 4;
        for (int k = 0; k < lim; ++k) {
            CHECK_TRUE(h_hslots[r * B_budget + k] >= 0, "[%s] expected Hot-LRU hit at row %d k %d", mode_name, r, k);
            ++n_hits;
        }
    }
    for (int r = 2; r < 4; ++r) {
        for (int k = 0; k < B_budget; ++k) {
            CHECK_TRUE(h_hslots[r * B_budget + k] == -1, "[%s] expected UVA miss (-1) at row %d k %d, got %d",
                       mode_name, r, k, h_hslots[r * B_budget + k]);
            ++n_misses;
        }
    }
    CHECK_TRUE(n_hits > 0 && n_misses > 0, "must exercise both hits and misses");

    // Pre-fill Y buffers with sentinel 0x5A5A to verify dummy row 4 is explicitly zeroed!
    CK(cudaMemset(d_y_res, 0x5A, static_cast<size_t>(B) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_y_cold, 0x5A, static_cast<size_t>(B) * Hq * D * sizeof(__nv_bfloat16)));

    q4_batch::launch_qwen4_batch_qsa_decode(
        d_q_res, d_qg + Hq * D, 2 * Hq * D, res_kv_desc, 0,
        d_dec_r2s, d_dec_rpos, d_sblks, B_budget, d_split_ws, split_ws_b, 4,
        d_y_res, B, Hq, Hkv, kv_mode, fuse_h64_rot);
    q4_batch::launch_qwen4_batch_qsa_decode_cold(
        d_q_cold, d_qg + Hq * D, 2 * Hq * D, cold_kv_desc, cold_desc,
        d_dec_r2s, d_dec_rpos, d_sblks, d_hot_slots, B_budget, d_split_ws, split_ws_b, 4,
        d_y_cold, B, Hq, Hkv, kv_mode, fuse_h64_rot);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_dyr(static_cast<size_t>(B) * Hq * D);
    std::vector<uint16_t> h_dyc(static_cast<size_t>(B) * Hq * D);
    CK(cudaMemcpy(h_dyr.data(), d_y_res, h_dyr.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dyc.data(), d_y_cold, h_dyc.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(count_diff_bits_u16(h_dyr, h_dyc) == 0,
               "[%s rot=%d] decode_cold mixed hit(%d)+miss(%d) parity mismatch!",
               mode_name, int(fuse_h64_rot), n_hits, n_misses);
    // Verify dummy row 4 is all zeros
    for (int i = 0; i < Hq * D; ++i) {
        CHECK_TRUE(h_dyc[static_cast<size_t>(4) * Hq * D + i] == 0u,
                   "[%s rot=%d] dummy row 4 not zeroed!", mode_name, int(fuse_h64_rot));
    }

    // 6) Write-through mirror coherence test: scatter token `pos = 11` (tok_in_blk=3 of ALREADY-RESIDENT block 2 on slot 0!)
    //    and verify decode reading Hot-LRU matches resident paged bit-for-bit!
    std::vector<int32_t> h_wt_slot = {0};
    std::vector<int32_t> h_wt_pos  = {11};
    CK(cudaMemcpy(d_dec_r2s, h_wt_slot.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dec_rpos, h_wt_pos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter(
        d_qg + static_cast<size_t>(5) * 2 * Hq * D,
        d_kv + static_cast<size_t>(5) * 2 * Hkv * D,
        d_q_res, d_qgam, d_kgam, res_kv_desc, 0,
        d_dec_r2s, d_dec_rpos, 1, Hq, Hkv, kv_mode);
    q4_batch::launch_qwen4_batch_qsa_norm_rope_scatter_cold(
        d_qg + static_cast<size_t>(5) * 2 * Hq * D,
        d_kv + static_cast<size_t>(5) * 2 * Hkv * D,
        d_q_cold, d_qgam, d_kgam, cold_kv_desc, cold_desc,
        d_dec_r2s, d_dec_rpos, 1, Hq, Hkv, kv_mode);
    q4_batch::launch_qwen4_batch_qsa_decode(
        d_q_res, d_qg + static_cast<size_t>(5) * 2 * Hq * D + Hq * D, 2 * Hq * D,
        res_kv_desc, 0, d_dec_r2s, d_dec_rpos, nullptr, B_budget, d_split_ws, split_ws_b, 4,
        d_y_res, 1, Hq, Hkv, kv_mode, fuse_h64_rot);
    q4_batch::launch_qwen4_batch_qsa_decode_cold(
        d_q_cold, d_qg + static_cast<size_t>(5) * 2 * Hq * D + Hq * D, 2 * Hq * D,
        cold_kv_desc, cold_desc, d_dec_r2s, d_dec_rpos, nullptr, d_hot_slots, B_budget,
        d_split_ws, split_ws_b, 4, d_y_cold, 1, Hq, Hkv, kv_mode, fuse_h64_rot);
    CK(cudaDeviceSynchronize());
    h_dyr.resize(static_cast<size_t>(Hq) * D);
    h_dyc.resize(static_cast<size_t>(Hq) * D);
    CK(cudaMemcpy(h_dyr.data(), d_y_res, h_dyr.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dyc.data(), d_y_cold, h_dyc.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(count_diff_bits_u16(h_dyr, h_dyc) == 0,
               "[%s rot=%d] write-through mirror into resident Hot-LRU block mismatch!", mode_name, int(fuse_h64_rot));

    // 7) Resident-only paged indexer scoring parity test:
    //    Populate random INT8 indexer K in `cold_idx_pool` sub[2..3] for slot 1 (blocks 0..6, pos=27),
    //    where blocks {0, 2, 5, 6} are resident in Hot-LRU and {1, 3, 4} are cold!
    const int scores_stride = 16;
    const int32_t s1_pp = cold_idx_pool.slot_block_table_copy(1)[0];
    std::vector<int32_t> h_ki8(128 * 32);
    std::vector<float>   h_ksc(128);
    for (auto& w : h_ki8) w = static_cast<int32_t>(rng());
    for (auto& f : h_ksc) f = 0.01f + 0.05f * std::fabs(dist(rng));
    uint8_t* k_i8_dev = cold_kv_desc.pool_base + static_cast<size_t>(s1_pp) * cold_kv_desc.page_stride_bytes + cold_kv_desc.sub_offsets[2];
    uint8_t* k_sc_dev = cold_kv_desc.pool_base + static_cast<size_t>(s1_pp) * cold_kv_desc.page_stride_bytes + cold_kv_desc.sub_offsets[3];
    CK(cudaMemcpy(k_i8_dev, h_ki8.data(), h_ki8.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(k_sc_dev, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_qi8(H_idx * 32);
    std::vector<float>   h_qsc(H_idx);
    for (auto& w : h_qi8) w = static_cast<int32_t>(rng());
    for (auto& f : h_qsc) f = 0.02f + 0.04f * std::fabs(dist(rng));
    int32_t* d_qi8 = nullptr; float* d_qsc = nullptr;
    __half *d_sc_full = nullptr, *d_sc_res = nullptr;
    CK(cudaMalloc(&d_qi8, h_qi8.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_qsc, h_qsc.size() * sizeof(float)));
    CK(cudaMalloc(&d_sc_full, scores_stride * sizeof(__half)));
    CK(cudaMalloc(&d_sc_res, scores_stride * sizeof(__half)));
    CK(cudaMemcpy(d_qi8, h_qi8.data(), h_qi8.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int32_t s1_id = 1, s1_pos = 27;
    CK(cudaMemcpy(d_dec_r2s, &s1_id, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dec_rpos, &s1_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    q4_batch::launch_qwen4_batch_qsa_idx_score_paged(
        d_qi8, d_qsc, cold_kv_desc, 0, d_dec_r2s, d_dec_rpos,
        d_sc_full, 1, scores_stride, idx_budget, H_idx, D_idx);
    q4_batch::launch_qwen4_batch_qsa_idx_score_resident_paged(
        d_qi8, d_qsc, cold_kv_desc, cold_desc.d_blk_to_slot, 0, d_dec_r2s, d_dec_rpos,
        d_sc_res, 1, scores_stride, cold_desc.max_blocks, idx_budget, H_idx, D_idx);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_sf(scores_stride), h_sr(scores_stride);
    CK(cudaMemcpy(h_sf.data(), d_sc_full, scores_stride * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sr.data(), d_sc_res, scores_stride * 2, cudaMemcpyDeviceToHost));
    const bool expect_res[7] = {true, false, true, false, false, true, true}; // {0, 2, 5, 6} resident
    for (int b = 0; b < 7; ++b) {
        if (expect_res[b]) {
            CHECK_TRUE(h_sr[b] == h_sf[b], "[%s] resident block %d score mismatch: 0x%04x vs 0x%04x",
                       mode_name, b, h_sr[b], h_sf[b]);
        } else {
            CHECK_TRUE(h_sr[b] == 0xFC00u, "[%s] cold block %d expected -inf (0xFC00), got 0x%04x",
                       mode_name, b, h_sr[b]);
        }
    }

    cudaFree(d_qi8); cudaFree(d_qsc); cudaFree(d_sc_full); cudaFree(d_sc_res);
    cudaFree(d_dec_r2s); cudaFree(d_dec_rpos); cudaFree(d_sblks);
    cudaFree(d_gblks); cudaFree(d_valid_k); cudaFree(d_hot_slots);
    cudaFree(d_qg); cudaFree(d_kv); cudaFree(d_q_res); cudaFree(d_q_cold);
    cudaFree(d_y_res); cudaFree(d_y_cold); cudaFree(d_qgam); cudaFree(d_kgam);
    cudaFree(d_r2s); cudaFree(d_rpos); cudaFree(d_split_ws);
    cudaFree(d_hot_kv); cudaFree(d_hot_sc);

    std::printf("[PASS] Suite 1 (%s, fuse_h64_rot=%d): scatter_cold + varlen_prefill_cold + decode_cold "
                "(%d Hot-LRU hits + %d UVA misses + write-through mirror + score_resident_paged) = 0-bit exact!\n",
                mode_name, int(fuse_h64_rot), n_hits, n_misses);
}

// ============================================================================
// Suite 2: Full End-to-End `OptcEngine` `c=4` Batched Cold-KV (`K8V8` & `K4V4`)
// ============================================================================
static std::string clone_mini_jane_to_8l(const std::string& src_path, const std::string& dst_path) {
    OptcReader rd(src_path);
    const std::string meta_in = rd.metadata_json();
    auto replace_any = [](std::string& s, const std::string& from1, const std::string& from2, const std::string& to) {
        size_t pos = s.find(from1);
        size_t len = from1.size();
        if (pos == std::string::npos) { pos = s.find(from2); len = from2.size(); }
        CHECK_TRUE(pos != std::string::npos, "metadata JSON missing field %s", from1.c_str());
        s.replace(pos, len, to);
    };
    std::string meta_out = meta_in;
    replace_any(meta_out, "\"n_layers\":4", "\"n_layers\": 4", "\"n_layers\":8");
    replace_any(
        meta_out,
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\"]",
        "\"layer_types\": [\"GDN\", \"GDN\", \"GDN\", \"QSA\"]",
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\",\"GDN\",\"GDN\",\"GDN\",\"QSA\"]");
    replace_any(
        meta_out,
        "\"layer_top_k\":[6,6,4,4]",
        "\"layer_top_k\": [6, 6, 4, 4]",
        "\"layer_top_k\":[6,6,4,4,6,6,4,4]");

    struct OutTensor { OptcTensorEntry entry; std::vector<uint8_t> data; };
    std::vector<OutTensor> out_tensors;
    out_tensors.reserve(rd.entries().size() * 2);
    std::ifstream fin(src_path, std::ios::binary);
    CHECK_TRUE(fin.good(), "failed to open %s", src_path.c_str());
    for (const auto& e : rd.entries()) {
        std::vector<uint8_t> buf(static_cast<size_t>(e.nbytes));
        if (e.nbytes > 0) {
            fin.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
            fin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(e.nbytes));
            CHECK_TRUE(fin.good(), "failed reading tensor %s", e.name);
        }
        OutTensor orig{e, buf};
        out_tensors.push_back(std::move(orig));
        const std::string name(e.name);
        if (name.rfind("layers.", 0) == 0 && name.size() > 8 && name[8] == '.' && name[7] >= '0' && name[7] <= '3') {
            std::string dup_name = name;
            dup_name[7] = static_cast<char>(name[7] + 4);
            OutTensor dup{e, std::move(buf)};
            std::memset(dup.entry.name, 0, sizeof(dup.entry.name));
            std::memcpy(dup.entry.name, dup_name.data(), std::min(dup_name.size(), sizeof(dup.entry.name) - 1));
            dup.entry.fnv1a_64 = fnv1a_64(dup.data.data(), dup.data.size());
            out_tensors.push_back(std::move(dup));
        }
    }

    const uint32_t tensor_count = static_cast<uint32_t>(out_tensors.size());
    const uint64_t dir_off      = align_up(sizeof(OptcFileHeader), kOptcAlign);
    const uint64_t dir_bytes    = static_cast<uint64_t>(tensor_count) * sizeof(OptcTensorEntry);
    const uint64_t meta_off     = align_up(dir_off + dir_bytes, kOptcAlign);
    const uint64_t meta_bytes   = static_cast<uint64_t>(meta_out.size());
    uint64_t cur_off            = align_up(meta_off + meta_bytes, kOptcAlign);
    const uint64_t data_off     = cur_off;
    for (auto& t : out_tensors) {
        t.entry.data_offset = cur_off;
        t.entry.nbytes      = static_cast<uint64_t>(t.data.size());
        cur_off             = align_up(cur_off + t.entry.nbytes, kOptcAlign);
    }

    OptcFileHeader hdr{};
    std::memcpy(hdr.magic, kJaneMagic, 8);
    hdr.version              = 1;
    hdr.tensor_count         = tensor_count;
    hdr.directory_offset     = dir_off;
    hdr.data_offset          = data_off;
    hdr.metadata_json_offset = meta_off;
    hdr.metadata_json_bytes  = meta_bytes;
    hdr.total_file_bytes     = cur_off;

    std::filesystem::create_directories(std::filesystem::path(dst_path).parent_path());
    std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
    CHECK_TRUE(fout.good(), "failed creating %s", dst_path.c_str());
    auto pad_to = [&](uint64_t target) {
        const uint64_t pos = static_cast<uint64_t>(fout.tellp());
        if (target > pos) {
            std::vector<char> z(static_cast<size_t>(target - pos), 0);
            fout.write(z.data(), static_cast<std::streamsize>(z.size()));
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
    return dst_path;
}

static ModelShape make_8l_shape() {
    ModelShape s{};
    s.name = "qwen4_mini_m8_8l_batch_cold";
    s.arch_family = ArchFamily::QWEN4_EXP;
    s.tokenizer_type = "qwen4_bpe";
    s.chat_template = "qwen4";
    s.norm_type = NormType::ONE_PLUS_W;
    s.act_type = ActType::SWIGLU;
    s.n_layers = 8;
    s.hidden_size = 256;
    s.vocab_size = 512;
    s.hc_count = 4;
    s.hc_lowrank = 64;
    s.n_experts = 16;
    s.moe_intermediate = 64;
    s.shared_intermediate = 64;
    s.gdn_k_heads = 2;
    s.gdn_v_heads = 4;
    s.gdn_head_dim = 128;
    s.qsa_q_heads = 4;
    s.qsa_kv_heads = 2;
    s.qsa_head_dim = 256;
    s.idx_n_heads = 4;
    s.idx_head_dim = 128;
    s.idx_compress_ratio = 4;
    s.idx_budget = 16; // 4 blocks -> easy to exceed for sparse testing!
    s.rope_theta = 1000000.0f;
    s.output_gate = OutputGateType::SILU;
    s.ple_embed_dim = 128;
    s.ple_conv_dilation = 4;
    s.ple_layer_idx = 1;
    s.eos_token_ids = {507, 508};
    const LayerType lts[8] = {
        LayerType::GDN, LayerType::GDN, LayerType::GDN, LayerType::QSA,
        LayerType::GDN, LayerType::GDN, LayerType::GDN, LayerType::QSA
    };
    const uint8_t tks[8] = {6, 6, 4, 4, 6, 6, 4, 4};
    for (int i = 0; i < 8; ++i) {
        s.layer_types[static_cast<size_t>(i)] = lts[i];
        s.layer_top_k[static_cast<size_t>(i)] = tks[i];
    }
    s.validate();
    return s;
}

struct BatchTestHarness {
    std::unique_ptr<OptcEngine> eng;
    LazySlotStateSlab slab;
    VmmPagedBlockPool kv_pool;
    q4_batch::Qwen4BatchStateSlabDesc slab_desc{};
    q4_batch::Qwen4BatchQsaKvDesc kv_desc{};
    q4_batch::Qwen4BatchKvMode kv_mode = q4_batch::QWEN4_KV_K8V8;

    void init(const std::string& path_8l, bool use_k4v4, bool use_cold, int stride_s = 1) {
        ModelShape shape = make_8l_shape();
        eng = std::make_unique<OptcEngine>(shape, 512ULL << 20);
        eng->cold_kv_enabled     = use_cold;
        eng->cold_kv_prefetch    = use_cold;
        eng->cold_kv_hot_blocks  = 128; // 1 hot page per QSA layer
        eng->kv_retrieve_stride  = stride_s;
        eng->load_optc(path_8l, /*max_seq=*/1024, /*max_batch_T=*/64, /*verify=*/true,
                       /*max_tc_prefill_T=*/128, /*force_k8v8=*/!use_k4v4,
                       /*k8v8_only=*/!use_k4v4, /*k4v4_only=*/use_k4v4, /*defect_only=*/false);

        const auto si = eng->solo_recurrent_slab_info();
        kv_mode = eng->kv_mode_for_batch();
        CHECK_TRUE(kv_mode == (use_k4v4 ? q4_batch::QWEN4_KV_K4V4 : q4_batch::QWEN4_KV_K8V8),
                   "unexpected kv_mode %d", static_cast<int>(kv_mode));

        if (use_cold) {
            CHECK_TRUE(eng->cold_kv_v2_active(), "expected cold_kv_v2_active()");
            CHECK_TRUE(!eng->has_batch_cold_kv(), "batch_cold_kv_ must be lazily initialized (nullptr before c>1!)");
        }

        SlotStateSlabConfig scfg{};
        scfg.max_slots = 4;
        scfg.slot_bytes = si.total_bytes;
        scfg.solo_slot0_alias = si.base_ptr;
        scfg.vram_budget_bytes = 64ULL << 20;
        scfg.force_cuda_malloc_fallback = true;
        CHECK_TRUE(slab.init(scfg), "slab.init failed: %s", slab.last_error().c_str());

        slab_desc.d_slot_ptrs = slab.d_slot_ptrs();
        slab_desc.off_gdn_S = si.off_gdn_S;
        slab_desc.gdn_s_layer_bytes = si.gdn_s_layer_bytes;
        slab_desc.off_gdn_conv = si.off_gdn_conv;
        slab_desc.gdn_conv_layer_bytes = si.gdn_conv_layer_bytes;
        slab_desc.off_ple_conv = si.off_ple_conv;
        slab_desc.off_idx_k_raw = si.off_idx_k_raw;
        slab_desc.idx_k_raw_layer_bytes = si.idx_k_raw_layer_bytes;
        slab_desc.n_gdn_layers = si.n_gdn_layers;
        slab_desc.n_qsa_layers = si.n_qsa_layers;
        slab_desc.max_slots = 4;

        const size_t blk_kv_b = use_k4v4 ? 1024ULL : 2048ULL;
        PagedKvPoolConfig pcfg{};
        pcfg.max_slots = 4;
        pcfg.max_pages_per_slot = 2;
        pcfg.total_pages = 8;
        pcfg.page_tokens = 512;
        pcfg.num_layers = si.n_qsa_layers;
        pcfg.num_sub_tensors = 4;
        pcfg.sub_tensor_bytes = {
            use_cold ? 256ULL : (static_cast<size_t>(shape.qsa_kv_heads) * 128ULL * blk_kv_b),
            use_cold ? 256ULL : (static_cast<size_t>(shape.qsa_kv_heads) * 128ULL * 8ULL * sizeof(float)),
            128ULL * (shape.idx_head_dim / 4) * sizeof(int32_t),
            128ULL * sizeof(float)
        };
        pcfg.vram_budget_bytes = 64ULL << 20;
        pcfg.force_cuda_malloc_fallback = true;
        pcfg.enable_cow_prefix_cache = !use_cold;
        CHECK_TRUE(kv_pool.init(pcfg), "kv_pool.init failed: %s", kv_pool.last_error().c_str());
        eng->set_batch_cold_kv_pool_pages(kv_pool.stats().total_pages);

        for (int s = 0; s < 4; ++s) {
            void* sp = nullptr;
            CHECK_TRUE(slab.acquire_slot(s, sp, true), "acquire_slot failed");
            std::vector<int32_t> pages;
            CHECK_TRUE(kv_pool.alloc_pages_for_slot(s, 2, pages), "alloc_pages failed");
            CHECK_TRUE(kv_pool.sync_slot_block_table_to_device(s, eng->st_main), "sync bt failed");
        }
        CHECK_TRUE(slab.sync_slot_ptrs_to_device(eng->st_main), "sync slab ptrs failed");
        kv_desc = to_q4_kv_desc(kv_pool.device_view());
        if (use_cold) {
            CHECK_TRUE(kv_desc.sub_bytes[0] == 256ULL && kv_desc.sub_bytes[1] == 256ULL,
                       "index-only VmmPagedBlockPool must shrink sub[0..1] to 256 B!");
        }
    }

    void reset_all_slots() {
        eng->reset_state();
        for (int s = 0; s < 4; ++s) {
            void* sp = slab.slot_ptr(s);
            if (sp != nullptr) {
                CK(cudaMemsetAsync(sp, 0, slab.stats().slot_stride_bytes, eng->st_main));
            }
            eng->reset_batch_cold_kv_slot(s);
        }
        CK(cudaStreamSynchronize(eng->st_main));
    }

    std::vector<int32_t> run_prefill_and_decode(
        const std::vector<std::vector<int32_t>>& prompts,
        int n_decode_steps,
        std::vector<float>* out_last_logits = nullptr
    ) {
        const int c = 4;
        std::vector<int32_t> flat_toks;
        q4_batch::Qwen4BatchStepMetaDevice meta{};
        for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) meta.row_to_slot[r] = -1;
        for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
            meta.seq_slot_id[s] = -1;
            meta.emit_slot_id[s] = -1;
        }
        int max_pos = 0;
        for (int s = 0; s < c; ++s) {
            meta.seq_slot_id[s]   = s;
            meta.seq_row_start[s] = static_cast<int32_t>(flat_toks.size());
            for (int p = 0; p < static_cast<int>(prompts[s].size()); ++p) {
                const int r = static_cast<int>(flat_toks.size());
                meta.row_to_slot[r] = s;
                meta.row_pos[r]     = p;
                flat_toks.push_back(prompts[s][p]);
                max_pos = std::max(max_pos, p);
            }
            meta.emit_row_idx[s] = static_cast<int32_t>(flat_toks.size()) - 1;
            meta.emit_slot_id[s] = s;
            meta.emit_pos[s]     = static_cast<int32_t>(prompts[s].size()) - 1;
        }
        meta.seq_row_start[c] = static_cast<int32_t>(flat_toks.size());
        meta.n_rows = static_cast<int32_t>(flat_toks.size());
        meta.n_seqs = c;
        meta.n_emit = c;

        std::vector<q4_batch::Qwen4BatchSampleParamsDevice> sp(c);
        for (int s = 0; s < c; ++s) { sp[s].temperature = 0.0f; sp[s].top_k = 1; }
        std::vector<int32_t> out_toks(c, -1);
        std::vector<int32_t> all_toks;

        eng->run_batched_varlen_step(
            meta.n_rows, c, c, max_pos, flat_toks.data(), meta, sp.data(),
            nullptr, 0, nullptr, nullptr, kv_desc, slab_desc, kv_mode, nullptr, out_toks.data());
        for (int s = 0; s < c; ++s) all_toks.push_back(out_toks[s]);

        int cur_pos[4] = {
            static_cast<int>(prompts[0].size()),
            static_cast<int>(prompts[1].size()),
            static_cast<int>(prompts[2].size()),
            static_cast<int>(prompts[3].size())
        };
        std::vector<int32_t> step_toks = out_toks;

        for (int step = 0; step < n_decode_steps; ++step) {
            q4_batch::Qwen4BatchStepMetaDevice dmeta{};
            for (int r = 0; r < q4_batch::kQwen4BatchMaxTokBudget; ++r) dmeta.row_to_slot[r] = -1;
            for (int s = 0; s < q4_batch::kQwen4BatchMaxSlots; ++s) {
                dmeta.seq_slot_id[s] = -1;
                dmeta.emit_slot_id[s] = -1;
            }
            for (int s = 0; s < c; ++s) {
                dmeta.row_to_slot[s]  = s;
                dmeta.row_pos[s]      = cur_pos[s];
                dmeta.emit_row_idx[s] = s;
                dmeta.emit_slot_id[s] = s;
                dmeta.emit_pos[s]     = cur_pos[s];
            }
            dmeta.n_rows = c;
            dmeta.n_seqs = 0;
            dmeta.n_emit = c;

            eng->run_batched_decode_step(
                c, step_toks.data(), dmeta, sp.data(),
                nullptr, 0, nullptr, nullptr, kv_desc, slab_desc, kv_mode, nullptr, out_toks.data());
            for (int s = 0; s < c; ++s) {
                all_toks.push_back(out_toks[s]);
                ++cur_pos[s];
            }
            step_toks = out_toks;
        }

        if (out_last_logits != nullptr) {
            const int V = eng->rt.shape.vocab_size;
            out_last_logits->resize(static_cast<size_t>(c) * V);
            CK(cudaMemcpy(out_last_logits->data(), eng->rt.scratch.logits,
                          out_last_logits->size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        return all_toks;
    }
};

static void run_suite2_e2e_mode(const std::string& path_8l, bool use_k4v4, int stride_s) {
    const char* mode_name = use_k4v4 ? "K4V4" : "K8V8";

    // (A) Dense-regime exact 0-bit parity: Batched Cold-KV vs Resident Paged (`c=4`, pos < idx_budget=16)
    if (stride_s == 1) {
        BatchTestHarness res_h, cold_h;
        res_h.init(path_8l, use_k4v4, /*use_cold=*/false, 1);
        cold_h.init(path_8l, use_k4v4, /*use_cold=*/true, 1);

        const std::vector<std::vector<int32_t>> dense_prompts = {
            {11, 22, 33, 44, 55},
            {66, 77, 88, 99, 101, 102},
            {5, 15, 25, 35, 45, 55, 65},
            {201, 202, 203, 204}
        };
        std::vector<float> res_logits, cold_logits;
        const auto res_toks  = res_h.run_prefill_and_decode(dense_prompts, /*n_decode=*/5, &res_logits);
        const auto cold_toks = cold_h.run_prefill_and_decode(dense_prompts, /*n_decode=*/5, &cold_logits);

        CHECK_TRUE(cold_h.eng->has_batch_cold_kv(), "[%s] batch_cold_kv_ should be initialized after c=4 step!", mode_name);
        CHECK_TRUE(res_toks == cold_toks, "[%s] dense c=4 Cold-KV tokens diverged from resident paged!", mode_name);
        const size_t db = count_diff_bits_f32(res_logits, cold_logits);
        CHECK_TRUE(db == 0, "[%s] dense c=4 Cold-KV logits diff_bits=%zu (expected 0)!", mode_name, db);
        std::printf("[PASS] Suite 2A (%s dense c=4): 0-bit exact parity vs resident paged (%zu tokens, diff_bits=0)\n",
                    mode_name, cold_toks.size());
    }

    // (B) Sparse-regime (`pos >= idx_budget=16`, L-3 async prefetch `l=0->3` & `l=4->7`, CUDA-Graphed c=4 decode)
    //     Verify 10x CUDA Graph replay determinism (`diff_bits == 0` across all 10 runs)!
    BatchTestHarness sp_h;
    sp_h.init(path_8l, use_k4v4, /*use_cold=*/true, stride_s);

    std::vector<std::vector<int32_t>> sparse_prompts(4);
    const int lens[4] = {20, 24, 28, 32};
    for (int s = 0; s < 4; ++s) {
        sparse_prompts[s].resize(lens[s]);
        for (int p = 0; p < lens[s]; ++p) {
            sparse_prompts[s][p] = 10 + ((s * 53 + p * 17) % 480);
        }
    }

    std::vector<int32_t> ref_toks;
    std::vector<float>   ref_logits;
    for (int run = 0; run < 10; ++run) {
        sp_h.reset_all_slots();
        std::vector<float> run_logits;
        const auto run_toks = sp_h.run_prefill_and_decode(sparse_prompts, /*n_decode=*/6, &run_logits);
        CHECK_TRUE(sp_h.eng->has_batch_cold_kv(), "[%s s=%d] batch_cold_kv_ must be active", mode_name, stride_s);
        // Verify logits are all finite (no NaN/Inf from partial blocks or UVA fallback!)
        for (size_t i = 0; i < run_logits.size(); ++i) {
            CHECK_TRUE(std::isfinite(run_logits[i]),
                       "[%s s=%d] non-finite logit at idx %zu (run %d)!", mode_name, stride_s, i, run);
        }
        if (run == 0) {
            ref_toks   = run_toks;
            ref_logits = std::move(run_logits);
        } else {
            CHECK_TRUE(run_toks == ref_toks,
                       "[%s s=%d] 10x CUDA Graph token mismatch on run %d!", mode_name, stride_s, run);
            const size_t db = count_diff_bits_f32(ref_logits, run_logits);
            CHECK_TRUE(db == 0,
                       "[%s s=%d] 10x CUDA Graph logit diff_bits=%zu on run %d (expected 0)!",
                       mode_name, stride_s, db, run);
        }
    }
    std::printf("[PASS] Suite 2B (%s sparse c=4, stride_s=%d): 10x CUDA Graph replay diff_bits=0 across all %zu tokens!\n",
                mode_name, stride_s, ref_toks.size());
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
    std::printf("=== Qwen4 Batched Cold-KV DeepSelect-v2 (Track D3b A2) Verification ===\n");

    // Suite 1: Kernel-level exact parity (K8V8 & K4V4, fuse_h64_rot false & true)
    run_suite1_kernel_mode(q4_batch::QWEN4_KV_K8V8, false);
    run_suite1_kernel_mode(q4_batch::QWEN4_KV_K8V8, true);
    run_suite1_kernel_mode(q4_batch::QWEN4_KV_K4V4, false);
    run_suite1_kernel_mode(q4_batch::QWEN4_KV_K4V4, true);

    // Suite 2: Full End-to-End 8-layer `OptcEngine` `c=4` Batched Cold-KV
    std::string src_mini;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0) {
            src_mini = argv[++i];
        }
    }
    if (src_mini.empty()) {
        const char* candidates[] = {
            "test_tmp/qwen4_mini_m8.jane",
            "build_qwen4/test_tmp/qwen4_mini_m8.jane",
            "build/test_tmp/qwen4_mini_m8.jane",
            "../test_tmp/qwen4_mini_m8.jane",
            "tests/fixtures/qwen4_mini_m8.jane"
        };
        for (const char* c : candidates) {
            if (std::filesystem::exists(c)) {
                src_mini = c;
                break;
            }
        }
    }
    CHECK_TRUE(!src_mini.empty() && std::filesystem::exists(src_mini),
               "missing mini fixture (pass --model <path/to/qwen4_mini_m8.jane> or run `python tools/gen_mini_jane.py`)");
    const std::string path_8l = (std::filesystem::path(src_mini).parent_path() / "qwen4_mini_8l_batch_cold.jane").string();
    clone_mini_jane_to_8l(src_mini, path_8l);

    run_suite2_e2e_mode(path_8l, /*use_k4v4=*/false, /*stride_s=*/1);
    run_suite2_e2e_mode(path_8l, /*use_k4v4=*/true,  /*stride_s=*/1);
    run_suite2_e2e_mode(path_8l, /*use_k4v4=*/false, /*stride_s=*/2);
    run_suite2_e2e_mode(path_8l, /*use_k4v4=*/true,  /*stride_s=*/2);

    std::error_code ec;
    std::filesystem::remove(path_8l, ec);
    std::printf("=== ALL QWEN4 BATCHED COLD-KV SUITES PASSED (0-BIT EXACT!) ===\n");
    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FATAL EXCEPTION] %s\n", ex.what());
        return 1;
    }
}
