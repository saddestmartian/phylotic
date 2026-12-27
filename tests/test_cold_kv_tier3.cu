// Track D3a-3 L1 CUDA Unit & Parity Suite:
//   Tier-3 Safe File-Backed NVMe Spill for `DeepSelect v2` Cold-KV (>48 GiB pools)
//   (`include/optc/cold_kv_cache.hpp`, `kernels/cold_kv_deepselect.cuh`)
//
// Tests:
//   1. Tier-3 Disabled (`enabled == false`):
//        - `d_blk_to_ram_slot == nullptr`, `0` spill files created, identical DeepSelect v2 behavior.
//   2. Tier-3 Enabled (`ram_blocks = 32` over `max_blocks = 256`, 8x RAM / 16x VRAM oversubscription):
//        - Full Tier-1 (VRAM) <-> Tier-2 (Pinned UVA RAM) <-> Tier-3 (NVMe IOCP Spill) round-trip
//        - Both `K8V8_4TOK_H2` (4096 B) and `K4V4_4TOK_H2` (2048 B) + partial-block NVMe reload & dirty re-spill
//        - Verifies 0-bit exact KV bytes and FP32 scales on EVERY single one of all 256 logical blocks!
//        - Also verifies multi-layer native paged (`page_shift = 7`) and `DEFECT544_4TOK_H2` (1088 B, 0 scales).
//   3. Fail-Closed Budget Rejection & Clean Unlink on Destruction:
//        - Rejects `nvme_budget_bytes < required`, `ram_blocks < hot_cap + 16`, empty `spill_dir` with 0 leaked files.
//        - Verifies spill file exists while `ColdKvStore` is alive and `!std::filesystem::exists(spill_file)` on destroy.

#include "cold_kv_deepselect.cuh"
#include "optc/cold_kv_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "ASSERT FAILED (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels::deepselect;

__global__ void write_layer_tokens_kernel(
    uint8_t* hot_kv, float* hot_sc,
    const int32_t* scatter_phys_blk, const int32_t* pos_ids,
    int T, int layer_id, int Hkv, int kv_blk_bytes, int sc_floats, int tok_shift, int page_shift
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const int pos = pos_ids[t];
    const int blk = pos >> tok_shift;
    const int toks_per_blk = 1 << tok_shift;
    const int tk = pos & (toks_per_blk - 1);
    const int bytes_per_tok = kv_blk_bytes / toks_per_blk;
    const int sc_per_tok = sc_floats / toks_per_blk;

    const int phys = scatter_phys_blk[t];
    const int blks_per_p = 1 << page_shift;
    const int page_id = phys >> page_shift;
    const int b_in_p = phys & (blks_per_p - 1);

    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + b_in_p;
        uint8_t* dst = hot_kv + bidx * static_cast<size_t>(kv_blk_bytes) + static_cast<size_t>(tk) * bytes_per_tok;
        for (int i = tid; i < bytes_per_tok; i += 128) {
            dst[i] = static_cast<uint8_t>((layer_id * 53 + blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
        }
        if (sc_floats > 0 && hot_sc != nullptr) {
            for (int s = tid; s < sc_per_tok; s += 128) {
                hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tok + s] =
                    static_cast<float>(layer_id * 101 + blk * 17 + h * 5 + tk * 2 + s + 1) * 0.25f;
            }
        }
    }
}

__global__ void verify_layer_blocks_kernel(
    const uint8_t* hot_kv, const float* hot_sc,
    const int32_t* selected_blks, const int32_t* hot_slots,
    int count, int layer_id, int Hkv, int kv_blk_bytes, int sc_floats, int tok_shift, int page_shift,
    int* d_err_cnt
) {
    const int idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (idx >= count) return;

    const int blk = selected_blks[idx];
    if (blk < 0) return;

    const int phys = hot_slots[idx];
    const int blks_per_p = 1 << page_shift;
    const int page_id = phys >> page_shift;
    const int b_in_p = phys & (blks_per_p - 1);
    const int toks_per_blk = 1 << tok_shift;
    const int bytes_per_tok = kv_blk_bytes / toks_per_blk;
    const int sc_per_tok = sc_floats / toks_per_blk;

    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + b_in_p;
        for (int tk = 0; tk < toks_per_blk; ++tk) {
            const uint8_t* src = hot_kv + bidx * static_cast<size_t>(kv_blk_bytes) + static_cast<size_t>(tk) * bytes_per_tok;
            for (int i = tid; i < bytes_per_tok; i += 128) {
                const uint8_t exp = static_cast<uint8_t>((layer_id * 53 + blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
                if (src[i] != exp) atomicAdd(d_err_cnt, 1);
            }
            if (sc_floats > 0 && hot_sc != nullptr) {
                for (int s = tid; s < sc_per_tok; s += 128) {
                    const float exp = static_cast<float>(layer_id * 101 + blk * 17 + h * 5 + tk * 2 + s + 1) * 0.25f;
                    if (hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tok + s] != exp) {
                        atomicAdd(d_err_cnt, 1);
                    }
                }
            }
        }
    }
}

size_t count_files_in_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return 0;
    size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        (void)entry;
        ++n;
    }
    return n;
}

// ============================================================================
// Test 1: Tier-3 Disabled (`enabled == false`) -> Zero Overhead & Identical Behavior
// ============================================================================
void run_test1_disabled(const std::filesystem::path& tmp_dir) {
    printf("=== Test 1: Tier-3 Disabled (enabled == false) ===\n");
    const std::filesystem::path sub_dir = tmp_dir / "t1_disabled";
    std::filesystem::create_directories(sub_dir);

    ColdKvCodecSpec spec = get_cold_kv_codec_spec(ColdKvCodec::K8V8_4TOK_H2);
    spec.page_shift = 0; // flat hot pool for fast test
    constexpr int hot_cap = 16;
    constexpr int max_blocks = 64;
    constexpr int topk = 8;

    optc::ColdKvTier3Config cfg{};
    cfg.enabled = false;
    cfg.spill_dir = sub_dir.string(); // Must be ignored when enabled == false!
    cfg.ram_budget_bytes = 128;       // Intentionally tiny; must be ignored when disabled!
    cfg.nvme_budget_bytes = 128;

    optc::ColdKvStore store;
    const bool ok = store.init_v2(1, spec, max_blocks, hot_cap, 1, topk, hot_cap, 1, cfg);
    CHECK_TRUE(ok, "init_v2 with tier3.enabled=false must succeed");
    CHECK_TRUE(!store.tier3_enabled(), "tier3_enabled() must be false");
    CHECK_TRUE(store.layers[0].d_blk_to_ram_slot == nullptr, "d_blk_to_ram_slot must be nullptr when disabled");
    CHECK_TRUE(store.layers[0].blk_to_ram_slot.empty(), "host blk_to_ram_slot must be empty (0 B) when disabled");
    CHECK_TRUE(store.tier3_spill_file_path().empty(), "spill file path must be empty when disabled");
    CHECK_TRUE(count_files_in_dir(sub_dir) == 0, "0 spill files must be created when disabled");

    const auto desc = store.make_ds_v2_desc(0, nullptr, nullptr);
    CHECK_TRUE(desc.d_blk_to_ram_slot == nullptr, "DeepSelectV2LayerDesc.d_blk_to_ram_slot must be nullptr");

    // Verify identical scatter + prefetch round-trip with stage_tier3_blocks as a no-op
    uint8_t* d_hot_kv = nullptr;
    float* d_hot_sc = nullptr;
    int32_t *d_pos = nullptr, *d_sel = nullptr;
    int* d_err = nullptr;
    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
    CK(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
    CK(cudaMalloc(&d_pos, 32 * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel, topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_err, sizeof(int)));
    CK(cudaMemset(d_err, 0, sizeof(int)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const int toks_per_blk = 1 << spec.tok_shift;
    std::vector<int32_t> h_pos(32);
    for (int blk = 0; blk < max_blocks; blk += 8) {
        std::vector<int32_t> blks(8);
        for (int i = 0; i < 8; ++i) blks[i] = blk + i;
        CHECK_TRUE(store.stage_tier3_blocks(0, blks.data(), 8, st), "no-op stage_tier3_blocks failed");
        for (int i = 0; i < 8 * toks_per_blk; ++i) h_pos[i] = blk * toks_per_blk + i;
        CK(cudaMemcpyAsync(d_pos, h_pos.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, 32, d_hot_kv, d_hot_sc, st);
        write_layer_tokens_kernel<<<32, 128, 0, st>>>(
            d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos, 32, 0,
            spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
    }

    for (int blk = 0; blk < max_blocks; blk += topk) {
        std::vector<int32_t> sel(topk);
        for (int i = 0; i < topk; ++i) sel[i] = blk + i;
        CK(cudaMemcpyAsync(d_sel, sel.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, topk, d_hot_kv, d_hot_sc, st);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, st);
        verify_layer_blocks_kernel<<<topk, 128, 0, st>>>(
            d_hot_kv, d_hot_sc, d_sel, store.d_sparse_hot_slots, topk, 0,
            spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift, d_err);
    }
    CK(cudaStreamSynchronize(st));

    int h_err = -1;
    CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_err == 0, "Disabled Tier-3 round-trip had bit mismatch");
    CHECK_TRUE(count_files_in_dir(sub_dir) == 0, "0 spill files must exist after disabled test");

    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_err)); CK(cudaFree(d_sel)); CK(cudaFree(d_pos));
    CK(cudaFree(d_hot_sc)); CK(cudaFree(d_hot_kv));
    printf("  [T1] Disabled Tier-3: d_blk_to_ram_slot==nullptr, 0 spill files, 0-bit parity [PASS]\n");
}

// ============================================================================
// Test 2: Tier-3 Enabled Full Round-Trip (Tier-1 <-> Tier-2 <-> Tier-3 NVMe)
// ============================================================================
void run_test2_codec_roundtrip(
    const char* label,
    const std::filesystem::path& tmp_dir,
    ColdKvCodec codec,
    int n_layers,
    int page_shift_override,
    int hot_cap,
    int ram_blocks,
    int max_blocks,
    int batch_blks
) {
    ColdKvCodecSpec spec = get_cold_kv_codec_spec(codec);
    if (page_shift_override >= 0) spec.page_shift = page_shift_override;

    const size_t blk_kv_bytes = static_cast<size_t>(spec.Hkv) * static_cast<size_t>(spec.kv_blk_bytes);
    const size_t nvme_stride = ((blk_kv_bytes + 4095ULL) / 4096ULL) * 4096ULL;
    const size_t ram_budget = static_cast<size_t>(n_layers) * static_cast<size_t>(ram_blocks) * blk_kv_bytes;
    const size_t nvme_budget = static_cast<size_t>(n_layers) * static_cast<size_t>(max_blocks) * nvme_stride;

    optc::ColdKvTier3Config cfg{};
    cfg.enabled = true;
    cfg.spill_dir = (tmp_dir / "t2_spill").string();
    cfg.ram_budget_bytes = ram_budget;
    cfg.nvme_budget_bytes = nvme_budget;
    cfg.staging_mb = 4;

    std::string spill_path;
    {
        optc::ColdKvStore store;
        const bool ok = store.init_v2(
            n_layers, spec, max_blocks, hot_cap,
            /*max_bs=*/1, /*max_topk=*/batch_blks, /*io_depth=*/hot_cap, /*stride_s=*/1, cfg);
        CHECK_TRUE(ok, "init_v2 with valid Tier-3 config must return true");
        CHECK_TRUE(store.tier3_enabled(), "tier3_enabled() must be true");
        CHECK_TRUE(store.tier3_ram_blocks() == ram_blocks, "tier3_ram_blocks() mismatch");
        CHECK_TRUE(store.tier3_nvme_blk_stride() == nvme_stride, "tier3_nvme_blk_stride() mismatch");
        spill_path = store.tier3_spill_file_path();
        CHECK_TRUE(!spill_path.empty() && std::filesystem::exists(spill_path), "backing file must exist while store is alive");

        const int page_blks = 1 << spec.page_shift;
        const int hot_alloc_blks = std::max(page_blks, ((store.hot_cap + page_blks - 1) / page_blks) * page_blks);
        std::vector<uint8_t*> d_hot_kv(n_layers, nullptr);
        std::vector<float*>   d_hot_sc(n_layers, nullptr);
        for (int qi = 0; qi < n_layers; ++qi) {
            CHECK_TRUE(store.layers[qi].d_blk_to_ram_slot != nullptr, "d_blk_to_ram_slot must be non-null when Tier-3 enabled");
            CK(cudaMalloc(&d_hot_kv[qi], static_cast<size_t>(hot_alloc_blks) * spec.Hkv * spec.kv_blk_bytes));
            if (spec.sc_floats > 0) {
                CK(cudaMalloc(&d_hot_sc[qi], static_cast<size_t>(hot_alloc_blks) * spec.Hkv * spec.sc_floats * sizeof(float)));
            }
        }

        const int toks_per_blk = 1 << spec.tok_shift;
        int32_t *d_pos = nullptr, *d_sel = nullptr;
        int* d_err = nullptr;
        CK(cudaMalloc(&d_pos, static_cast<size_t>(batch_blks * toks_per_blk) * sizeof(int32_t)));
        CK(cudaMalloc(&d_sel, static_cast<size_t>(batch_blks) * sizeof(int32_t)));
        CK(cudaMalloc(&d_err, sizeof(int)));
        CK(cudaMemset(d_err, 0, sizeof(int)));

        cudaStream_t st = nullptr;
        CK(cudaStreamCreate(&st));

        // Phase A: Partial-block write on block 0 (token 0 only), then scatter ALL remaining blocks 1..max_blocks-1
        // pushing block 0 all the way through Tier-1 VRAM -> Tier-2 RAM -> Tier-3 NVMe!
        for (int qi = 0; qi < n_layers; ++qi) {
            int32_t b0 = 0;
            int32_t p0 = 0;
            CHECK_TRUE(store.stage_tier3_blocks(qi, &b0, 1, st), "stage block 0 failed");
            CK(cudaMemcpyAsync(d_pos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            store.prepare_scatter_slots_v2_gpu(qi, d_pos, nullptr, nullptr, 1, d_hot_kv[qi], d_hot_sc[qi], st);
            write_layer_tokens_kernel<<<1, 128, 0, st>>>(
                d_hot_kv[qi], d_hot_sc[qi], store.d_scatter_phys_blk, d_pos, 1, qi,
                spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);

            // Scatter blocks [1 .. max_blocks-1] in chunks of `batch_blks` (<= ram_blocks - hot_cap)
            std::vector<int32_t> h_blks;
            std::vector<int32_t> h_pos;
            for (int base_blk = 1; base_blk < max_blocks; base_blk += batch_blks) {
                const int cnt_blks = std::min(batch_blks, max_blocks - base_blk);
                h_blks.resize(cnt_blks);
                h_pos.resize(static_cast<size_t>(cnt_blks) * toks_per_blk);
                for (int i = 0; i < cnt_blks; ++i) {
                    h_blks[i] = base_blk + i;
                    for (int tk = 0; tk < toks_per_blk; ++tk) {
                        h_pos[static_cast<size_t>(i) * toks_per_blk + tk] = (base_blk + i) * toks_per_blk + tk;
                    }
                }
                CHECK_TRUE(store.stage_tier3_blocks(qi, h_blks.data(), cnt_blks, st), "stage scatter batch failed");
                const int T = cnt_blks * toks_per_blk;
                CK(cudaMemcpyAsync(d_pos, h_pos.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                store.prepare_scatter_slots_v2_gpu(qi, d_pos, nullptr, nullptr, T, d_hot_kv[qi], d_hot_sc[qi], st);
                write_layer_tokens_kernel<<<T, 128, 0, st>>>(
                    d_hot_kv[qi], d_hot_sc[qi], store.d_scatter_phys_blk, d_pos, T, qi,
                    spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
            }

            // Now reload block 0 from Tier-3 NVMe and append remaining tokens 1..(toks_per_blk-1)!
            // This tests partial-block reload from NVMe + dirty rewrite detection + re-spill!
            CHECK_TRUE(store.stage_tier3_blocks(qi, &b0, 1, st), "re-stage block 0 for partial write failed");
            std::vector<int32_t> rest_pos(toks_per_blk - 1);
            for (int tk = 1; tk < toks_per_blk; ++tk) rest_pos[tk - 1] = tk;
            CK(cudaMemcpyAsync(d_pos, rest_pos.data(), rest_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            store.prepare_scatter_slots_v2_gpu(
                qi, d_pos, nullptr, nullptr, static_cast<int>(rest_pos.size()), d_hot_kv[qi], d_hot_sc[qi], st);
            write_layer_tokens_kernel<<<static_cast<int>(rest_pos.size()), 128, 0, st>>>(
                d_hot_kv[qi], d_hot_sc[qi], store.d_scatter_phys_blk, d_pos, static_cast<int>(rest_pos.size()), qi,
                spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
        }

        // Phase B: Verify EVERY SINGLE ONE of all `max_blocks` logical blocks across two passes
        // (Pass 1: forward 0..max_blocks-1; Pass 2: reverse strided order forcing full Tier-3 re-spills & reloads!)
        for (int pass = 0; pass < 2; ++pass) {
            for (int qi = 0; qi < n_layers; ++qi) {
                std::vector<int32_t> order(max_blocks);
                for (int i = 0; i < max_blocks; ++i) {
                    order[i] = (pass == 0) ? i : ((max_blocks - 1 - i) * 7) % max_blocks;
                }
                // Pass 1 uses bijective permutation (7 is coprime to 256 and 384? 384=3*128, gcd(7,384)=1!)
                for (int base = 0; base < max_blocks; base += batch_blks) {
                    const int cnt = std::min(batch_blks, max_blocks - base);
                    CHECK_TRUE(store.stage_tier3_blocks(qi, order.data() + base, cnt, st), "stage verify batch failed");
                    CK(cudaMemcpyAsync(d_sel, order.data() + base, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    store.prefetch_plan_v2_gpu(
                        qi, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, cnt, d_hot_kv[qi], d_hot_sc[qi], st);
                    store.launch_io_async_v2_gpu(qi, d_hot_kv[qi], d_hot_sc[qi]);
                    store.wait_io_v2_gpu(qi, st);
                    verify_layer_blocks_kernel<<<cnt, 128, 0, st>>>(
                        d_hot_kv[qi], d_hot_sc[qi], d_sel, store.d_sparse_hot_slots, cnt, qi,
                        spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift, d_err);
                }
            }
        }
        CK(cudaStreamSynchronize(st));

        int h_err = -1;
        int32_t xcnt[3]{};
        CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xcnt, store.d_ds_xfer_counts, sizeof(xcnt), cudaMemcpyDeviceToHost));
        const auto t3s = store.tier3_stats();
        CHECK_TRUE(h_err == 0, "Tier-3 round-trip had bit mismatch!");
        CHECK_TRUE(xcnt[2] == 0, "DeepSelect v2 overflow flag set!");
        CHECK_TRUE(t3s.nvme_writes > 0 && t3s.nvme_reads > 0, "Expected real NVMe spills and reloads!");

        printf("  [T2] %-24s (L=%d hot=%d ram=%d max=%d blk=%zuB stride=%zuB iocp=%d): "
               "writes=%llu reads=%llu hits=%llu -> 0-bit EXACT [PASS]\n",
               label, n_layers, store.hot_cap, ram_blocks, max_blocks, blk_kv_bytes, nvme_stride,
               store.tier3_using_direct_iocp() ? 1 : 0,
               static_cast<unsigned long long>(t3s.nvme_writes),
               static_cast<unsigned long long>(t3s.nvme_reads),
               static_cast<unsigned long long>(t3s.ram_hits));

        CK(cudaStreamDestroy(st));
        CK(cudaFree(d_err)); CK(cudaFree(d_sel)); CK(cudaFree(d_pos));
        for (int qi = 0; qi < n_layers; ++qi) {
            if (d_hot_sc[qi]) CK(cudaFree(d_hot_sc[qi]));
            CK(cudaFree(d_hot_kv[qi]));
        }
    }
    // Verify clean auto-unlink immediately upon ColdKvStore destruction!
    CHECK_TRUE(!std::filesystem::exists(spill_path), "Backing file must be deleted upon ColdKvStore destruction");
}

// ============================================================================
// Test 3: Fail-Closed Budget Cap Rejection & Clean Unlink on Destruction
// ============================================================================
void run_test3_budgets_and_cleanup(const std::filesystem::path& tmp_dir) {
    printf("=== Test 3: Fail-Closed Budget Rejection & Clean File Deletion ===\n");
    const std::filesystem::path sub_dir = tmp_dir / "t3_budget";
    std::filesystem::create_directories(sub_dir);

    ColdKvCodecSpec spec = get_cold_kv_codec_spec(ColdKvCodec::K8V8_4TOK_H2);
    spec.page_shift = 0;
    constexpr int hot_cap = 16;
    constexpr int max_blocks = 256;
    const size_t blk_bytes = static_cast<size_t>(spec.Hkv) * static_cast<size_t>(spec.kv_blk_bytes); // 4096 B
    const size_t need_nvme = static_cast<size_t>(max_blocks) * 4096ULL;                              // 1 MiB
    const size_t valid_ram = static_cast<size_t>(hot_cap + 16) * blk_bytes;                          // 32 * 4096 B

    // 3a: NVMe budget too small (1 byte shy of required) -> fail-closed, 0 files created!
    {
        optc::ColdKvStore store;
        optc::ColdKvTier3Config cfg{};
        cfg.enabled = true;
        cfg.spill_dir = sub_dir.string();
        cfg.ram_budget_bytes = valid_ram;
        cfg.nvme_budget_bytes = need_nvme - 1;
        const bool ok = store.init_v2(1, spec, max_blocks, hot_cap, 1, 8, hot_cap, 1, cfg);
        CHECK_TRUE(!ok, "nvme_budget_bytes < required must return false");
        CHECK_TRUE(!store.tier3_enabled(), "tier3_enabled() must remain false on rejected init");
        CHECK_TRUE(count_files_in_dir(sub_dir) == 0, "0 spill files must exist after NVMe budget rejection");
    }

    // 3b: RAM budget yielding ram_blocks = hot_cap + 15 (< hot_cap + 16) -> fail-closed!
    {
        optc::ColdKvStore store;
        optc::ColdKvTier3Config cfg{};
        cfg.enabled = true;
        cfg.spill_dir = sub_dir.string();
        cfg.ram_budget_bytes = static_cast<size_t>(hot_cap + 15) * blk_bytes;
        cfg.nvme_budget_bytes = need_nvme;
        const bool ok = store.init_v2(1, spec, max_blocks, hot_cap, 1, 8, hot_cap, 1, cfg);
        CHECK_TRUE(!ok, "ram_blocks < hot_cap + 16 must return false");
        CHECK_TRUE(count_files_in_dir(sub_dir) == 0, "0 spill files must exist after RAM budget rejection");
    }

    // 3c: Empty spill_dir -> fail-closed!
    {
        optc::ColdKvStore store;
        optc::ColdKvTier3Config cfg{};
        cfg.enabled = true;
        cfg.spill_dir = "";
        cfg.ram_budget_bytes = valid_ram;
        cfg.nvme_budget_bytes = need_nvme;
        const bool ok = store.init_v2(1, spec, max_blocks, hot_cap, 1, 8, hot_cap, 1, cfg);
        CHECK_TRUE(!ok, "empty spill_dir must return false");
    }

    // 3d: Valid init -> spill file exists while alive, strictly removed upon destruction!
    std::string live_spill_file;
    {
        optc::ColdKvStore store;
        optc::ColdKvTier3Config cfg{};
        cfg.enabled = true;
        cfg.spill_dir = sub_dir.string();
        cfg.ram_budget_bytes = valid_ram;
        cfg.nvme_budget_bytes = need_nvme;
        const bool ok = store.init_v2(1, spec, max_blocks, hot_cap, 1, 8, hot_cap, 1, cfg);
        CHECK_TRUE(ok, "valid Tier-3 init must succeed");
        live_spill_file = store.tier3_spill_file_path();
        CHECK_TRUE(!live_spill_file.empty(), "spill file path must be populated");
        CHECK_TRUE(std::filesystem::exists(live_spill_file), "spill file must exist while store is alive");
    }
    CHECK_TRUE(!std::filesystem::exists(live_spill_file), "spill file must NOT exist after store destruction");
    CHECK_TRUE(count_files_in_dir(sub_dir) == 0, "0 spill files must remain in spill_dir after destruction");
    printf("  [T3] Budget cap rejection (NVMe/RAM/empty dir) + clean unlink on destroy [PASS]\n");
}

} // namespace

int main() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "phylotic_test_cold_kv_tier3";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    run_test1_disabled(tmp_dir);

    printf("=== Test 2: Tier-3 Enabled NVMe Spill/Reload 0-Bit Exact Round-Trip ===\n");
    // Core spec: ram_blocks=32 over max_blocks=256 across BOTH K8V8_4TOK_H2 (4096 B) & K4V4_4TOK_H2 (2048 B)
    run_test2_codec_roundtrip(
        "K8V8_4TOK_H2 (4096B)", tmp_dir, ColdKvCodec::K8V8_4TOK_H2,
        /*n_layers=*/1, /*page_shift=*/0, /*hot_cap=*/16, /*ram_blocks=*/32, /*max_blocks=*/256, /*batch=*/16);
    run_test2_codec_roundtrip(
        "K4V4_4TOK_H2 (2048B)", tmp_dir, ColdKvCodec::K4V4_4TOK_H2,
        /*n_layers=*/1, /*page_shift=*/0, /*hot_cap=*/16, /*ram_blocks=*/32, /*max_blocks=*/256, /*batch=*/16);
    // Bonus coverage: DEFECT544 (1088B, 0 scales, 4096B aligned stride) + multi-layer native page_shift=7!
    run_test2_codec_roundtrip(
        "DEFECT544_4TOK_H2", tmp_dir, ColdKvCodec::DEFECT544_4TOK_H2,
        /*n_layers=*/1, /*page_shift=*/0, /*hot_cap=*/16, /*ram_blocks=*/32, /*max_blocks=*/256, /*batch=*/16);
    run_test2_codec_roundtrip(
        "K8V8_2L_PAGED (ps=7)", tmp_dir, ColdKvCodec::K8V8_4TOK_H2,
        /*n_layers=*/2, /*page_shift=*/7, /*hot_cap=*/128, /*ram_blocks=*/144, /*max_blocks=*/384, /*batch=*/16);

    run_test3_budgets_and_cleanup(tmp_dir);

    std::filesystem::remove_all(tmp_dir, ec);
    printf("\nALL Track D3a-3 Tier-3 Cold-KV NVMe Spill tests PASSED!\n");
    return 0;
}
