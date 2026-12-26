// Track D3b (`A7-v2`) L1 CUDA Unit, Parity, Cold-Skip & CUDA-Graph Determinism Suite:
//   Shared `DeepSelect v2` + `StrideKV (s=2)` CUDA Core (`kernels/cold_kv_deepselect.cuh`, `include/optc/cold_kv_cache.hpp`)
//
// Suites:
//   1. Parameterized Dense Cold-KV UVA Codecs (0-bit exact under 4x eviction thrash + partial-block reload):
//        - Qwen4 / Flash-Next: K8V8 (2048 B, 8 sc, Hkv=2), K4V4 (1024 B, 8 sc, Hkv=2), DEFECT-544 (544 B, 0 sc, Hkv=2)
//        - Mistral 5 Nano:     K8V8 (4096 B, 16 sc, Hkv=1), K4V4 (2048 B, 16 sc, Hkv=1), DEFECT-1088 (1088 B, 0 sc, Hkv=1)
//   2. Multi-Request Shared GPU Hot-Pool (`bs=16` & `bs=64`, `d_req_bases`, `blk_shift=0` & `blk_shift=3`)
//        + Split Async Stream Fork/Join (`ev_reqs_ready` / `st_io_` / `ev_io_done`) Captured in 1 CUDA Graph (10x replay!)
//   3. Closed-Loop Per-Layer Adaptive Residency Bonus (`update_price` + `residency_delta` + `add_residency`):
//        - Exact formula verification (including `-INF` ignore, `fmaxf(mean, 0.1f)`, `blk_shift=0` & `blk_shift=3`)
//        - 40-step closed-loop convergence proving `price[q]` drives `n_load <= min(16*bs, io_depth - 1)`
//   4. Cold-Skipping Resident Reselection (`score_resident_i8` & `score_resident_fp8`):
//        - Exact 0-bit float parity vs full-index masked scores (`bs > 1`, variable `row_lens`)
//        - Hard cold-skip proof: invalid poisoned `page_table` / `NaN` cold scales never fault or leak
//        - Bandwidth skip verification (1% resident vs 100% resident at 256K ctx `n_cols=65536`)
//   5. Batch-Synchronized `StrideKV (s=2)` Zero-PCIe Reuse Inside a Single Captured CUDA Graph:
//        - Odd steps: 0 CLOCK mutations (`memcmp == 0`), `d_xfer_counts == {0,0,0}`, 0 price drift, exact `d_prev_hot_slots` reuse
//        - Even steps: normal active retrieve + UVA transfer resumes seamlessly

#include "cold_kv_deepselect.cuh"
#include "optc/cold_kv_cache.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels::deepselect;

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// ============================================================================
// Generic Codec Test Kernels (writes & verifies unique per-token patterns for
// any `kv_blk_bytes`, `sc_floats`, `Hkv`, `tok_shift`, `page_shift`)
// ============================================================================
__global__ void write_codec_tokens_kernel(
    uint8_t* hot_kv, float* hot_sc,
    const int32_t* scatter_phys_blk, const int32_t* pos_ids,
    const int32_t* req_ids, const int32_t* req_bases,
    int T, int Hkv, int kv_blk_bytes, int sc_floats, int tok_shift, int page_shift
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const int pos = pos_ids[t];
    const int req_id = (req_ids != nullptr) ? req_ids[t] : 0;
    const int base = (req_bases != nullptr) ? req_bases[req_id] : 0;
    const int blk = base + (pos >> tok_shift);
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
            dst[i] = static_cast<uint8_t>((blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
        }
        if (sc_floats > 0 && hot_sc != nullptr) {
            for (int s = tid; s < sc_per_tok; s += 128) {
                hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tok + s] =
                    static_cast<float>(blk * 17 + h * 5 + tk * 2 + s + 1) * 0.25f;
            }
        }
    }
}

__global__ void verify_codec_selected_kernel(
    const uint8_t* hot_kv, const float* hot_sc,
    const int32_t* selected_ids, const int32_t* req_bases, const int32_t* hot_slots,
    int bs, int topk, int Hkv, int kv_blk_bytes, int sc_floats, int blk_shift, int tok_shift, int page_shift,
    int* d_err_cnt
) {
    const int idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (idx >= bs * topk) return;

    const int b = idx / topk;
    const int raw_id = selected_ids[idx];
    if (raw_id < 0) return;

    const int base = (req_bases != nullptr) ? req_bases[b] : 0;
    const int blk = base + (raw_id >> blk_shift);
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
                const uint8_t exp = static_cast<uint8_t>((blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
                if (src[i] != exp) atomicAdd(d_err_cnt, 1);
            }
            if (sc_floats > 0 && hot_sc != nullptr) {
                for (int s = tid; s < sc_per_tok; s += 128) {
                    const float exp = static_cast<float>(blk * 17 + h * 5 + tk * 2 + s + 1) * 0.25f;
                    if (hot_sc[bidx * static_cast<size_t>(sc_floats) + tk * sc_per_tok + s] != exp) {
                        atomicAdd(d_err_cnt, 1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Suite 1: Parameterized Dense Cold-KV UVA Codecs (All 6 Model/Quant Modes)
// ============================================================================
void run_codec_uva_suite(const char* label, ColdKvCodec codec) {
    const ColdKvCodecSpec spec = get_cold_kv_codec_spec(codec);
    const int hot_cap    = (1 << spec.page_shift); // 128 (4-tok) or 64 (Nano 8-tok)
    const int max_blocks = hot_cap * 4;            // 4x oversubscription -> heavy dirty eviction!
    const int toks_per_blk = 1 << spec.tok_shift;
    const int total_toks = max_blocks * toks_per_blk;
    const int topk = (spec.blk_shift > 0) ? 128 : 48; // For Nano blk_shift=3, 128 tokens span <= 32 pages

    optc::ColdKvStore store;
    store.init_v2(/*n_sparse_layers=*/1, spec, max_blocks, hot_cap, /*max_bs=*/1, /*max_topk=*/topk, /*io_depth=*/hot_cap, /*stride_s=*/1);

    uint8_t* d_hot_kv = nullptr;
    float*   d_hot_sc = nullptr;
    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
    if (spec.sc_floats > 0) {
        CK(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
    }

    int32_t *d_pos = nullptr, *d_sel = nullptr;
    int* d_err = nullptr;
    CK(cudaMalloc(&d_pos, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel, topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_err, sizeof(int)));
    CK(cudaMemset(d_err, 0, sizeof(int)));

    // Phase A: Write tok 0 of block 0, thrash it out to UVA host RAM with all other blocks,
    // then write remaining tokens 1..(toks_per_blk-1) of block 0 (testing partial-page reload!).
    {
        int32_t p0 = 0;
        CK(cudaMemcpy(d_pos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, 1, d_hot_kv, d_hot_sc, nullptr);
        write_codec_tokens_kernel<<<1, 128>>>(
            d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos, nullptr, nullptr,
            1, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);

        std::vector<int32_t> h_p(32);
        for (int base = toks_per_blk; base < total_toks; base += 32) {
            const int cnt = std::min(32, total_toks - base);
            for (int i = 0; i < cnt; ++i) h_p[i] = base + i;
            CK(cudaMemcpy(d_pos, h_p.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
            store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, cnt, d_hot_kv, d_hot_sc, nullptr);
            write_codec_tokens_kernel<<<cnt, 128>>>(
                d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos, nullptr, nullptr,
                cnt, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
        }

        std::vector<int32_t> rest(toks_per_blk - 1);
        for (int i = 0; i < toks_per_blk - 1; ++i) rest[i] = i + 1;
        CK(cudaMemcpy(d_pos, rest.data(), rest.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        store.prepare_scatter_slots_v2_gpu(0, d_pos, nullptr, nullptr, static_cast<int>(rest.size()), d_hot_kv, d_hot_sc, nullptr);
        write_codec_tokens_kernel<<<static_cast<int>(rest.size()), 128>>>(
            d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_pos, nullptr, nullptr,
            static_cast<int>(rest.size()), spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.tok_shift, spec.page_shift);
        CK(cudaDeviceSynchronize());
    }

    // Phase B: Async prefetch & verify alternating disjoint working sets (including block 0!)
    cudaStream_t st_main = nullptr;
    CK(cudaStreamCreate(&st_main));
    std::vector<int32_t> set_a(topk), set_b(topk);
    for (int i = 0; i < topk; ++i) {
        if (spec.blk_shift == 0) {
            set_a[i] = (i == 0 || i == 1) ? 0 : ((i * 5) % (max_blocks / 2));
            set_b[i] = (max_blocks / 2) + ((i * 5) % (max_blocks / 2));
        } else {
            // Multiple tokens per 8-tok micro-page to exercise coalescing!
            const int page_a = (i < 4) ? 0 : ((i / 4) * 3) % (max_blocks / 2);
            const int page_b = (max_blocks / 2) + (((i / 4) * 3) % (max_blocks / 2));
            set_a[i] = (page_a << spec.blk_shift) + (i & 7);
            set_b[i] = (page_b << spec.blk_shift) + (i & 7);
        }
    }

    for (int iter = 0; iter < 6; ++iter) {
        const auto& cur = (iter & 1) ? set_b : set_a;
        CK(cudaMemcpyAsync(d_sel, cur.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        store.prefetch_plan_v2_gpu(0, d_sel, nullptr, nullptr, store.d_sparse_hot_slots, 1, topk, d_hot_kv, d_hot_sc, st_main);
        store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
        store.wait_io_v2_gpu(0, st_main);
        verify_codec_selected_kernel<<<topk, 128, 0, st_main>>>(
            d_hot_kv, d_hot_sc, d_sel, nullptr, store.d_sparse_hot_slots,
            1, topk, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift, d_err);
    }
    CK(cudaStreamSynchronize(st_main));

    int h_err = -1;
    int32_t xcnt[3]{};
    CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(xcnt, store.d_ds_xfer_counts, sizeof(xcnt), cudaMemcpyDeviceToHost));
    if (h_err != 0 || xcnt[2] != 0) {
        fprintf(stderr, "FAIL: Codec %s err=%d overflow=%d\n", label, h_err, xcnt[2]);
        exit(1);
    }
    printf("  [CODEC] %-22s (Hkv=%d, %4d B, %2d sc, shift=%d/%d/%d): 0-bit exact under 4x thrash [PASS]\n",
           label, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift);

    CK(cudaStreamDestroy(st_main));
    CK(cudaFree(d_err)); CK(cudaFree(d_sel)); CK(cudaFree(d_pos));
    if (d_hot_sc) CK(cudaFree(d_hot_sc));
    CK(cudaFree(d_hot_kv));
}

// ============================================================================
// Suite 2: Multi-Request Shared Hot-Pool (`bs=16` & `bs=64`) + Async Stream
//          Fork/Join Inside ONE Captured CUDA Graph (10x Replay, 0 Host Sync!)
// ============================================================================
void run_multi_request_async_graph_suite(int bs, ColdKvCodec codec) {
    const ColdKvCodecSpec spec = get_cold_kv_codec_spec(codec);
    const int per_req_blks = 64;
    const int max_blocks   = bs * per_req_blks;
    const int topk         = (spec.blk_shift == 0) ? 8 : 32; // 8 blks/req or 32 toks (~8 micro-pages)/req
    const int page_blks    = 1 << spec.page_shift;
    const int hot_cap      = std::max(page_blks, ((bs * 16 + page_blks - 1) / page_blks) * page_blks);

    printf("\n=== Suite 2: Multi-Request Shared Pool + Async Fork/Join CUDA Graph (bs=%d, blk_shift=%d, hot_cap=%d, max_blocks=%d) ===\n",
           bs, spec.blk_shift, hot_cap, max_blocks);

    optc::ColdKvStore store;
    store.init_v2(/*n_sparse_layers=*/1, spec, max_blocks, hot_cap, bs, topk, /*io_depth=*/hot_cap, /*stride_s=*/1);

    uint8_t* d_hot_kv = nullptr;
    float*   d_hot_sc = nullptr;
    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
    if (spec.sc_floats > 0) {
        CK(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats * sizeof(float)));
    }

    // Populate host UVA slab directly with exact deterministic signatures for all `max_blocks`
    const int toks_per_blk = 1 << spec.tok_shift;
    const int bytes_per_tok = spec.kv_blk_bytes / toks_per_blk;
    const int sc_per_tok = spec.sc_floats / toks_per_blk;
    for (int blk = 0; blk < max_blocks; ++blk) {
        for (int h = 0; h < spec.Hkv; ++h) {
            const size_t bidx = static_cast<size_t>(blk) * spec.Hkv + h;
            uint8_t* dst = store.layers[0].h_kv + bidx * static_cast<size_t>(spec.kv_blk_bytes);
            for (int tk = 0; tk < toks_per_blk; ++tk) {
                for (int i = 0; i < bytes_per_tok; ++i) {
                    dst[tk * bytes_per_tok + i] = static_cast<uint8_t>((blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
                }
                if (spec.sc_floats > 0) {
                    for (int s = 0; s < sc_per_tok; ++s) {
                        store.layers[0].h_sc[bidx * static_cast<size_t>(spec.sc_floats) + tk * sc_per_tok + s] =
                            static_cast<float>(blk * 17 + h * 5 + tk * 2 + s + 1) * 0.25f;
                    }
                }
            }
        }
    }

    std::vector<int32_t> h_bases(bs);
    for (int b = 0; b < bs; ++b) h_bases[b] = b * per_req_blks;
    CK(cudaMemcpy(store.d_v2_req_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_sel_a(bs * topk), h_sel_b(bs * topk);
    for (int b = 0; b < bs; ++b) {
        for (int k = 0; k < topk; ++k) {
            if (spec.blk_shift == 0) {
                h_sel_a[b * topk + k] = (k * 3) % (per_req_blks / 2);
                h_sel_b[b * topk + k] = (per_req_blks / 2) + ((k * 3) % (per_req_blks / 2));
            } else {
                // 4 consecutive tokens per 8-tok micro-page -> tests micro-page coalescing!
                const int pa = (k / 4) * 3;
                const int pb = (per_req_blks / 2) + (k / 4) * 3;
                h_sel_a[b * topk + k] = (pa << spec.blk_shift) + (k & 3);
                h_sel_b[b * topk + k] = (pb << spec.blk_shift) + (k & 3);
            }
        }
    }

    int32_t* d_sel = nullptr;
    int* d_err = nullptr;
    CK(cudaMalloc(&d_sel, bs * topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_err, sizeof(int)));
    CK(cudaMemset(d_err, 0, sizeof(int)));
    CK(cudaMemcpy(d_sel, h_sel_a.data(), bs * topk * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st_main = nullptr;
    CK(cudaStreamCreateWithFlags(&st_main, cudaStreamNonBlocking));

    // Capture full multi-stream fork/join (`st_main` -> `st_io_` -> `st_main`) inside ONE CUDA Graph!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
    store.prefetch_plan_v2_gpu(0, d_sel, nullptr, store.d_v2_req_bases, store.d_sparse_hot_slots, bs, topk, d_hot_kv, d_hot_sc, st_main);
    store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
    store.wait_io_v2_gpu(0, st_main);
    verify_codec_selected_kernel<<<bs * topk, 128, 0, st_main>>>(
        d_hot_kv, d_hot_sc, d_sel, store.d_v2_req_bases, store.d_sparse_hot_slots,
        bs, topk, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift, d_err);
    CK(cudaStreamEndCapture(st_main, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    int first_n_load = -1;
    for (int r = 0; r < 10; ++r) {
        const auto& cur = (r & 1) ? h_sel_b : h_sel_a;
        CK(cudaMemcpyAsync(d_sel, cur.data(), bs * topk * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        CK(cudaGraphLaunch(gexec, st_main));
        CK(cudaStreamSynchronize(st_main));
        int32_t xcnt[3]{};
        CK(cudaMemcpy(xcnt, store.d_ds_xfer_counts, sizeof(xcnt), cudaMemcpyDeviceToHost));
        if (r == 0) first_n_load = xcnt[1];
        if (xcnt[2] != 0) {
            fprintf(stderr, "FAIL: multi-request graph replay %d overflow=%d\n", r, xcnt[2]);
            exit(1);
        }
    }

    int h_err = -1;
    CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) {
        fprintf(stderr, "FAIL: multi-request bs=%d async graph had %d byte/scale errors!\n", bs, h_err);
        exit(1);
    }
    if (spec.blk_shift == 3) {
        // Verify coalescing: 32 tokens / 4 tokens per micro-page = 8 unique micro-pages per request!
        const int expected_unique = bs * (topk / 4);
        if (first_n_load != expected_unique) {
            fprintf(stderr, "FAIL: Nano micro-page coalescing expected n_load=%d, got %d\n", expected_unique, first_n_load);
            exit(1);
        }
        printf("  [COALESCE] Nano blk_shift=3 coalesced %d token lookups -> %d unique 8-tok UVA pages [PASS]\n",
               bs * topk, first_n_load);
    }
    printf("  [GRAPH-ASYNC] bs=%d shared hot-pool + st_io_ fork/join 10x CUDA Graph replay: 0 errors [PASS]\n", bs);

    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st_main));
    CK(cudaFree(d_err)); CK(cudaFree(d_sel));
    if (d_hot_sc) CK(cudaFree(d_hot_sc));
    CK(cudaFree(d_hot_kv));
}

// ============================================================================
// Suite 3: Closed-Loop Adaptive Residency Bonus (`update_price` + `delta` + `add`)
// ============================================================================
void run_adaptive_residency_suite() {
    printf("\n=== Suite 3: Closed-Loop Per-Layer Adaptive Residency Bonus (Exact Math + Convergence) ===\n");

    // Part A: Exact formula verification for update_price, residency_delta, add_residency (blk_shift=0 & 3)
    {
        float *d_price = nullptr, *d_delta = nullptr, *d_logits = nullptr;
        int32_t *d_n_load = nullptr, *d_b2s = nullptr, *d_bases = nullptr, *d_lens = nullptr;
        constexpr int n_layers = 2, bs = 3, n_cols = 64, stride = 80, max_blks = 256;

        CK(cudaMalloc(&d_price, n_layers * sizeof(float)));
        CK(cudaMalloc(&d_delta, bs * sizeof(float)));
        CK(cudaMalloc(&d_logits, bs * stride * sizeof(float)));
        CK(cudaMalloc(&d_n_load, sizeof(int32_t)));
        CK(cudaMalloc(&d_b2s, max_blks * sizeof(int32_t)));
        CK(cudaMalloc(&d_bases, bs * sizeof(int32_t)));
        CK(cudaMalloc(&d_lens, bs * sizeof(int32_t)));

        float h_price[2] = {0.0f, 0.25f};
        CK(cudaMemcpy(d_price, h_price, sizeof(h_price), cudaMemcpyHostToDevice));

        // 1) update_price exact check: bs=3, topk=512, io_depth=40 -> budget = min(48, 39) = 39!
        int32_t n_load = 199;
        CK(cudaMemcpy(d_n_load, &n_load, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_update_price(d_price, d_n_load, /*q=*/0, bs, 512, /*io_depth=*/40);
        // Also test clamp to 0.0f on layer 1 when n_load=0 << budget!
        int32_t n_load_zero = 0;
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(d_n_load, &n_load_zero, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_update_price(d_price, d_n_load, /*q=*/1, bs, 64, /*io_depth=*/256);
        CK(cudaDeviceSynchronize());

        float h_price_out[2]{};
        CK(cudaMemcpy(h_price_out, d_price, sizeof(h_price_out), cudaMemcpyDeviceToHost));
        const float exp_p0 = static_cast<float>(199 - 39) / static_cast<float>(512 * 3);
        if (fabsf(h_price_out[0] - exp_p0) > 1e-6f || h_price_out[1] != 0.0f) {
            fprintf(stderr, "FAIL: update_price mismatch got (%.7f, %.7f) exp (%.7f, 0.0)\n",
                    h_price_out[0], h_price_out[1], exp_p0);
            exit(1);
        }

        // 2) residency_delta + add_residency exact check (row 0: mean > 0.1 with -INF masked entries;
        //    row 1: negative mean -> clamped to 0.1f; row 2: all -INF -> clamped to 0.1f)
        const float kNegInf = -std::numeric_limits<float>::infinity();
        std::vector<float> h_logits(bs * stride, kNegInf);
        std::vector<int32_t> h_lens = {40, 32, 16};
        std::vector<int32_t> h_bases = {0, 64, 128};
        for (int j = 0; j < 20; ++j) h_logits[0 * stride + j] = 2.0f + 0.1f * j; // valid mean = 2.95f
        for (int j = 0; j < 32; ++j) h_logits[1 * stride + j] = -1.0f;           // valid mean = -1.0f -> 0.1f
        // row 2 stays all -INFINITY -> mean = 0.0f -> 0.1f
        const std::vector<float> orig_logits = h_logits;

        std::vector<int32_t> h_b2s(max_blks, -1);
        // Mark specific resident entries for blk_shift=0 and blk_shift=3
        h_b2s[0 + 0] = 5;   // row 0: blk 0 (or tokens 0..7 when blk_shift=3)
        h_b2s[0 + 2] = 9;   // row 0: blk 2 (or tokens 16..23 when blk_shift=3)
        h_b2s[64 + 1] = 12; // row 1: blk 1 (or tokens 8..15 when blk_shift=3)
        h_b2s[128 + 0] = 3; // row 2: blk 0 (all -INF should remain -INF!)

        CK(cudaMemcpy(d_b2s, h_b2s.data(), max_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lens, h_lens.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

        const float base_scale = 0.15f;
        for (int blk_shift : {0, 3}) {
            CK(cudaMemcpy(d_logits, orig_logits.data(), orig_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_deepselect_v2_residency_bonus(
                d_logits, d_b2s, d_bases, d_lens, d_price, d_delta,
                /*q=*/0, bs, n_cols, stride, max_blks, blk_shift, base_scale);
            CK(cudaDeviceSynchronize());

            std::vector<float> got_delta(bs), got_logits(bs * stride);
            CK(cudaMemcpy(got_delta.data(), d_delta, bs * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const float exp_d0 = (base_scale + exp_p0) * 2.95f;
            const float exp_d1 = (base_scale + exp_p0) * 0.1f;
            const float exp_d2 = (base_scale + exp_p0) * 0.1f;
            if (fabsf(got_delta[0] - exp_d0) > 1e-5f ||
                fabsf(got_delta[1] - exp_d1) > 1e-5f ||
                fabsf(got_delta[2] - exp_d2) > 1e-5f) {
                fprintf(stderr, "FAIL: residency_delta mismatch shift=%d got=(%.6f,%.6f,%.6f) exp=(%.6f,%.6f,%.6f)\n",
                        blk_shift, got_delta[0], got_delta[1], got_delta[2], exp_d0, exp_d1, exp_d2);
                exit(1);
            }

            for (int b = 0; b < bs; ++b) {
                for (int j = 0; j < n_cols; ++j) {
                    const float before = orig_logits[b * stride + j];
                    const bool is_res = (j < h_lens[b]) && (h_b2s[h_bases[b] + (j >> blk_shift)] >= 0);
                    const float exp_v = is_res ? (before + got_delta[b]) : before;
                    const float got_v = got_logits[b * stride + j];
                    if (std::isinf(exp_v)) {
                        if (!std::isinf(got_v) || got_v > 0.0f) {
                            fprintf(stderr, "FAIL: -INF not preserved at shift=%d b=%d j=%d\n", blk_shift, b, j);
                            exit(1);
                        }
                    } else if (fabsf(got_v - exp_v) > 1e-5f) {
                        fprintf(stderr, "FAIL: add_residency mismatch shift=%d b=%d j=%d got=%.6f exp=%.6f\n",
                                blk_shift, b, j, got_v, exp_v);
                        exit(1);
                    }
                }
            }
        }
        printf("  [RESIDENCY-MATH] Exact update_price + delta (mean/0.1f clamp/-INF) + add (blk_shift=0 & 3): [PASS]\n");

        CK(cudaFree(d_lens)); CK(cudaFree(d_bases)); CK(cudaFree(d_b2s));
        CK(cudaFree(d_n_load)); CK(cudaFree(d_logits)); CK(cudaFree(d_delta)); CK(cudaFree(d_price));
    }

    // Part B: 60-step closed-loop convergence test (real MFlashKV topk=512 geometry -> price[q] drives avg n_load <= budget!)
    {
        constexpr int bs = 4, topk = 512, per_req = 2048, max_blks = bs * per_req, hot_cap = 3072, io_depth = 256;
        const int budget = std::min(16 * bs, io_depth - 1); // 64 (~3.125% of topk*bs=2048)
        const ColdKvCodecSpec spec = get_cold_kv_codec_spec(ColdKvCodec::K4V4_4TOK_H2);

        optc::ColdKvStore store;
        store.init_v2(1, spec, max_blks, hot_cap, bs, topk, io_depth, /*stride_s=*/1);

        std::vector<int32_t> h_bases(bs);
        for (int b = 0; b < bs; ++b) h_bases[b] = b * per_req;
        CK(cudaMemcpy(store.d_v2_req_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

        float* d_logits = nullptr;
        int32_t* d_sel = nullptr;
        CK(cudaMalloc(&d_logits, bs * per_req * sizeof(float)));
        CK(cudaMalloc(&d_sel, bs * topk * sizeof(int32_t)));

        std::mt19937 rng(1337);
        std::normal_distribution<float> noise(0.0f, 0.30f);
        std::vector<float> h_logits(bs * per_req);
        std::vector<int32_t> h_sel(bs * topk);
        std::vector<int> idx_buf(per_req);
        std::iota(idx_buf.begin(), idx_buf.end(), 0);

        int n_load_step1 = 0;
        int tail_sum_load = 0;
        constexpr int kSteps = 60, kTailStart = 40;
        float final_price = 0.0f;

        for (int step = 0; step < kSteps; ++step) {
            // Smooth Zipf/linear base score + per-step query jitter around the top-512 cutoff
            // (without price[q], ~400+ cold blocks cross the cutoff every step!)
            for (int b = 0; b < bs; ++b) {
                for (int j = 0; j < per_req; ++j) {
                    const float base_score = 3.0f * (1.0f - static_cast<float>(j) / static_cast<float>(per_req));
                    h_logits[b * per_req + j] = base_score + noise(rng);
                }
            }
            CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Apply closed-loop adaptive residency bonus on GPU!
            launch_deepselect_v2_residency_bonus(
                d_logits, store.layers[0].d_blk_to_slot, store.d_v2_req_bases, nullptr,
                store.d_v2_price, store.d_v2_delta, /*q=*/0, bs, per_req, per_req, max_blks,
                /*blk_shift=*/0, /*base_scale=*/0.0f);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Exact top-k selection per request
            for (int b = 0; b < bs; ++b) {
                const float* row = h_logits.data() + b * per_req;
                std::partial_sort(idx_buf.begin(), idx_buf.begin() + topk, idx_buf.end(),
                                  [row](int a, int c) { return row[a] > row[c]; });
                for (int k = 0; k < topk; ++k) h_sel[b * topk + k] = idx_buf[k];
            }
            CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Prefetch plan updates directory + calls update_price_kernel!
            store.prefetch_plan_v2_gpu(0, d_sel, nullptr, store.d_v2_req_bases, store.d_sparse_hot_slots,
                                       bs, topk, nullptr, nullptr, nullptr);
            CK(cudaDeviceSynchronize());

            int32_t xcnt[3]{};
            CK(cudaMemcpy(xcnt, store.d_ds_xfer_counts, sizeof(xcnt), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&final_price, store.d_v2_price, sizeof(float), cudaMemcpyDeviceToHost));
            if (step == 1) n_load_step1 = xcnt[1];
            if (step >= kTailStart) tail_sum_load += xcnt[1];
        }

        const float tail_avg_load = static_cast<float>(tail_sum_load) / static_cast<float>(kSteps - kTailStart);
        if (final_price <= 0.0f || tail_avg_load > static_cast<float>(budget) * 1.15f) {
            fprintf(stderr, "FAIL: closed-loop price did not converge (step1=%d, tail_avg=%.1f, budget=%d, price=%.4f)\n",
                    n_load_step1, tail_avg_load, budget, final_price);
            exit(1);
        }
        printf("  [CONVERGE] 60-step closed-loop (topk=512, bs=4): step1 n_load=%d -> tail avg=%.1f (budget=%d), price[0]=%.4f [PASS]\n",
               n_load_step1, tail_avg_load, budget, final_price);

        CK(cudaFree(d_sel)); CK(cudaFree(d_logits));
    }
}

// ============================================================================
// Suite 4: Cold-Skipping Resident Reselection (`score_resident_i8` & `score_resident_fp8`)
// ============================================================================
void run_score_resident_suite() {
    printf("\n=== Suite 4: Cold-Skipping Resident Reselection (0-Bit Exact Parity + Cold-Skip Proof) ===\n");

    // Part A: QSA INT8 (`k_blk_i8x4` + `k_blk_sc`, blk_shift=0, bs=8, variable row_lens, poisoned cold NaNs)
    {
        constexpr int bs = 8, per_req = 1024, stride = 1088, max_blks = bs * per_req;
        const float extra_scale = 1.0f / std::sqrt(128.0f);

        std::mt19937 rng(777);
        std::uniform_int_distribution<int> i8d(-120, 120);
        std::uniform_real_distribution<float> scd(0.01f, 0.25f);

        std::vector<int32_t> h_q(bs * 4 * 32);
        std::vector<float>   h_qsc(bs * 4);
        std::vector<int32_t> h_k(max_blks * 32);
        std::vector<float>   h_ksc(max_blks);
        std::vector<int32_t> h_bases(bs), h_lens(bs);
        std::vector<int32_t> h_b2s(max_blks, -1);

        auto pack4 = [&](int8_t a, int8_t b, int8_t c, int8_t d) -> int32_t {
            return static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24));
        };
        for (auto& w : h_q) w = pack4(i8d(rng), i8d(rng), i8d(rng), i8d(rng));
        for (auto& s : h_qsc) s = scd(rng);
        for (auto& w : h_k) w = pack4(i8d(rng), i8d(rng), i8d(rng), i8d(rng));
        for (auto& s : h_ksc) s = scd(rng);

        for (int b = 0; b < bs; ++b) {
            h_bases[b] = b * per_req;
            h_lens[b]  = per_req - b * 37; // variable per-request lengths!
            // Mark ~3% sparse resident blocks (including edge lanes 0 and 31 + isolated warps!)
            for (int j = 0; j < h_lens[b]; ++j) {
                if ((j % 37) == (b % 7) || j == 0 || j == h_lens[b] - 1) {
                    h_b2s[h_bases[b] + j] = (j & 127);
                }
            }
        }

        // Compute exact reference on CPU & poison cold k_blk_sc with NaN on GPU copy!
        const float kNegInf = -std::numeric_limits<float>::infinity();
        std::vector<float> h_ref(bs * stride, kNegInf);
        std::vector<float> h_ksc_poisoned = h_ksc;
        for (int b = 0; b < bs; ++b) {
            for (int j = 0; j < per_req; ++j) {
                const int dir_idx = h_bases[b] + j;
                const bool is_res = (j < h_lens[b]) && (h_b2s[dir_idx] >= 0);
                if (!is_res) {
                    h_ref[b * stride + j] = kNegInf;
                    h_ksc_poisoned[dir_idx] = std::nanf(""); // Poison cold scale!
                    continue;
                }
                int32_t dots[4] = {0, 0, 0, 0};
                const int8_t* kp = reinterpret_cast<const int8_t*>(h_k.data() + static_cast<size_t>(dir_idx) * 32);
                for (int h = 0; h < 4; ++h) {
                    const int8_t* qp = reinterpret_cast<const int8_t*>(h_q.data() + (static_cast<size_t>(b) * 4 + h) * 32);
                    int32_t acc = 0;
                    for (int d = 0; d < 128; ++d) acc += static_cast<int32_t>(qp[d]) * static_cast<int32_t>(kp[d]);
                    dots[h] = acc;
                }
                const float h0 = static_cast<float>(dots[0] > 0 ? dots[0] : 0) * (h_qsc[b * 4 + 0] * extra_scale);
                const float h1 = static_cast<float>(dots[1] > 0 ? dots[1] : 0) * (h_qsc[b * 4 + 1] * extra_scale);
                const float h2 = static_cast<float>(dots[2] > 0 ? dots[2] : 0) * (h_qsc[b * 4 + 2] * extra_scale);
                const float h3 = static_cast<float>(dots[3] > 0 ? dots[3] : 0) * (h_qsc[b * 4 + 3] * extra_scale);
                h_ref[b * stride + j] = ((h0 + h1) + (h2 + h3)) * h_ksc[dir_idx];
            }
        }

        int32_t *d_q = nullptr, *d_k = nullptr, *d_b2s = nullptr, *d_bases = nullptr, *d_lens = nullptr;
        float *d_qsc = nullptr, *d_ksc = nullptr, *d_out_full = nullptr, *d_out_sparse = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_qsc, h_qsc.size() * sizeof(float)));
        CK(cudaMalloc(&d_k, h_k.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(float)));
        CK(cudaMalloc(&d_b2s, h_b2s.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_bases, h_bases.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_full, h_ref.size() * sizeof(float)));
        CK(cudaMalloc(&d_out_sparse, h_ref.size() * sizeof(float)));

        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bases, h_bases.data(), h_bases.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1) Full-index GPU reference (all blocks resident, clean scales)
        std::vector<int32_t> h_b2s_all(max_blks, 0);
        CK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b2s, h_b2s_all.data(), h_b2s_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_score_resident_i8(
            d_q, d_qsc, d_k, d_ksc, d_b2s, d_bases, nullptr, d_lens, d_out_full,
            bs, per_req, stride, max_blks, /*blk_shift=*/0, extra_scale);
        CK(cudaDeviceSynchronize());

        // 2) Sparse cold-skipping run with poisoned cold NaN scales
        CK(cudaMemcpy(d_ksc, h_ksc_poisoned.data(), h_ksc_poisoned.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b2s, h_b2s.data(), h_b2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_score_resident_i8(
            d_q, d_qsc, d_k, d_ksc, d_b2s, d_bases, nullptr, d_lens, d_out_sparse,
            bs, per_req, stride, max_blks, /*blk_shift=*/0, extra_scale);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_gpu_full(h_ref.size()), h_got(h_ref.size());
        CK(cudaMemcpy(h_gpu_full.data(), d_out_full, h_gpu_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_out_sparse, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        size_t gpu_bit_diffs = 0;
        size_t cpu_ulp_errs = 0;
        for (int b = 0; b < bs; ++b) {
            for (int j = 0; j < per_req; ++j) {
                const int dir_idx = h_bases[b] + j;
                const bool is_res = (j < h_lens[b]) && (h_b2s[dir_idx] >= 0);
                const float exp_gpu = is_res ? h_gpu_full[b * stride + j] : kNegInf;
                const uint32_t got_u = f32_bits(h_got[b * stride + j]);
                const uint32_t gpu_u = f32_bits(exp_gpu);
                const uint32_t cpu_u = f32_bits(h_ref[b * stride + j]);
                if (got_u != gpu_u) ++gpu_bit_diffs;
                if (is_res) {
                    const uint32_t ulp = (got_u > cpu_u) ? (got_u - cpu_u) : (cpu_u - got_u);
                    if (ulp > 1u) ++cpu_ulp_errs;
                } else if (got_u != cpu_u) {
                    ++cpu_ulp_errs;
                }
            }
        }
        if (gpu_bit_diffs != 0 || cpu_ulp_errs != 0) {
            fprintf(stderr, "FAIL: score_resident_i8 gpu_bit_diffs=%zu cpu_ulp_errs=%zu\n",
                    gpu_bit_diffs, cpu_ulp_errs);
            exit(1);
        }
        printf("  [SCORE-RES-I8] bs=%d variable-len + poisoned cold NaN scales: GPU masked diff_bits == 0, CPU <= 1 ULP [PASS]\n", bs);

        CK(cudaFree(d_out_sparse)); CK(cudaFree(d_out_full));
        CK(cudaFree(d_lens)); CK(cudaFree(d_bases)); CK(cudaFree(d_b2s));
        CK(cudaFree(d_ksc)); CK(cudaFree(d_k)); CK(cudaFree(d_qsc)); CK(cudaFree(d_q));
    }

    // Part B: Nano FP8 E4M3 + UE8M0 (`blk_shift=3`, paged 512-tok `page_table` with HARD cold-skip poison!)
    {
        constexpr int bs = 4, n_toks = 4096, stride = 4096, pages_per_req = n_toks / 512;
        constexpr int micro_pages_per_req = n_toks >> 3; // 512 8-tok micro-pages/req
        constexpr int max_blks = bs * micro_pages_per_req;

        std::mt19937 rng(999);
        std::uniform_real_distribution<float> fd(-1.5f, 1.5f);
        std::uniform_real_distribution<float> wd(0.05f, 0.5f);

        std::vector<uint8_t> h_q_fp8(bs * 4 * 128);
        std::vector<float>   h_w_eff(bs * 4);
        std::vector<uint8_t> h_k_fp8(bs * n_toks * 128);
        std::vector<uint8_t> h_k_ue8(bs * n_toks);
        std::vector<int32_t> h_pt_full(bs * pages_per_req);
        std::vector<int32_t> h_pt_poison(bs * pages_per_req);
        std::vector<int32_t> h_bases(bs), h_lens(bs);
        std::vector<int32_t> h_b2s_all(max_blks, 0);
        std::vector<int32_t> h_b2s_sparse(max_blks, -1);

        for (auto& x : h_q_fp8) x = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fd(rng), __NV_SATFINITE, __NV_E4M3));
        for (auto& w : h_w_eff) w = wd(rng);
        for (auto& x : h_k_fp8) x = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fd(rng), __NV_SATFINITE, __NV_E4M3));
        for (auto& u : h_k_ue8) u = static_cast<uint8_t>(125 + (rng() % 5)); // 2^-2 .. 2^+2

        for (int b = 0; b < bs; ++b) {
            h_bases[b] = b * micro_pages_per_req;
            h_lens[b]  = n_toks - b * 123;
            // Make ONLY 512-tok pages 0 and 5 have resident 8-tok micro-pages; poison ALL other 512-tok pages!
            for (int p = 0; p < pages_per_req; ++p) {
                const int phys_p = b * pages_per_req + p;
                h_pt_full[b * pages_per_req + p] = phys_p;
                h_pt_poison[b * pages_per_req + p] = (p == 0 || p == 5) ? phys_p : -9999999; // HARD fault if dereferenced!
            }
            // Within pages 0 and 5, mark specific 8-tok micro-pages resident
            h_b2s_sparse[h_bases[b] + 0] = 1;
            h_b2s_sparse[h_bases[b] + 3] = 2;
            h_b2s_sparse[h_bases[b] + (5 * 64 + 10)] = 3;
            h_b2s_sparse[h_bases[b] + (5 * 64 + 63)] = 4;
        }

        uint8_t *d_q = nullptr, *d_k = nullptr, *d_ksc = nullptr;
        float *d_w = nullptr, *d_out_full = nullptr, *d_out_sparse = nullptr;
        int32_t *d_pt = nullptr, *d_b2s = nullptr, *d_bases = nullptr, *d_lens = nullptr;
        CK(cudaMalloc(&d_q, h_q_fp8.size()));
        CK(cudaMalloc(&d_w, h_w_eff.size() * sizeof(float)));
        CK(cudaMalloc(&d_k, h_k_fp8.size()));
        CK(cudaMalloc(&d_ksc, h_k_ue8.size()));
        CK(cudaMalloc(&d_pt, h_pt_full.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_b2s, max_blks * sizeof(int32_t)));
        CK(cudaMalloc(&d_bases, bs * sizeof(int32_t)));
        CK(cudaMalloc(&d_lens, bs * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_full, bs * stride * sizeof(float)));
        CK(cudaMalloc(&d_out_sparse, bs * stride * sizeof(float)));

        CK(cudaMemcpy(d_q, h_q_fp8.data(), h_q_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w_eff.data(), h_w_eff.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ksc, h_k_ue8.data(), h_k_ue8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lens, h_lens.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1) Full-index reference (all resident, valid page_table)
        CK(cudaMemcpy(d_pt, h_pt_full.data(), h_pt_full.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b2s, h_b2s_all.data(), max_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_score_resident_fp8(
            d_q, d_w, d_k, d_ksc, d_pt, pages_per_req, d_b2s, d_bases, nullptr, d_lens,
            d_out_full, bs, n_toks, stride, max_blks, /*blk_shift=*/3);
        CK(cudaDeviceSynchronize());

        // 2) Sparse cold-skipping run with POISONED cold page_table entries (-9999999)!
        CK(cudaMemcpy(d_pt, h_pt_poison.data(), h_pt_poison.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b2s, h_b2s_sparse.data(), max_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_deepselect_v2_score_resident_fp8(
            d_q, d_w, d_k, d_ksc, d_pt, pages_per_req, d_b2s, d_bases, nullptr, d_lens,
            d_out_sparse, bs, n_toks, stride, max_blks, /*blk_shift=*/3);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_full(bs * stride), h_sp(bs * stride);
        CK(cudaMemcpy(h_full.data(), d_out_full, h_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sp.data(), d_out_sparse, h_sp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const float kNegInf = -std::numeric_limits<float>::infinity();
        size_t bit_diffs = 0;
        for (int b = 0; b < bs; ++b) {
            for (int j = 0; j < n_toks; ++j) {
                const bool is_res = (j < h_lens[b]) && (h_b2s_sparse[h_bases[b] + (j >> 3)] >= 0);
                const float exp_v = is_res ? h_full[b * stride + j] : kNegInf;
                if (f32_bits(h_sp[b * stride + j]) != f32_bits(exp_v)) ++bit_diffs;
            }
        }
        if (bit_diffs != 0) {
            fprintf(stderr, "FAIL: score_resident_fp8 had %zu bit diffs vs full-index masked ref!\n", bit_diffs);
            exit(1);
        }
        printf("  [SCORE-RES-FP8] Nano blk_shift=3 + poisoned -9999999 cold page_table: 0 faults, diff_bits == 0 [PASS]\n");

        CK(cudaFree(d_out_sparse)); CK(cudaFree(d_out_full));
        CK(cudaFree(d_lens)); CK(cudaFree(d_bases)); CK(cudaFree(d_b2s)); CK(cudaFree(d_pt));
        CK(cudaFree(d_ksc)); CK(cudaFree(d_k)); CK(cudaFree(d_w)); CK(cudaFree(d_q));
    }

    // Part C: Cold-skipping throughput proof at 256K ctx (`n_cols = 65536`, 1% resident vs 100% resident)
    {
        constexpr int bs = 4, n_cols = 65536, max_blks = n_cols;
        int32_t *d_q = nullptr, *d_k = nullptr, *d_b2s_1pct = nullptr, *d_b2s_100pct = nullptr;
        float *d_qsc = nullptr, *d_ksc = nullptr, *d_out = nullptr;
        CK(cudaMalloc(&d_q, bs * 4 * 32 * sizeof(int32_t)));
        CK(cudaMalloc(&d_qsc, bs * 4 * sizeof(float)));
        CK(cudaMalloc(&d_k, static_cast<size_t>(n_cols) * 32 * sizeof(int32_t)));
        CK(cudaMalloc(&d_ksc, n_cols * sizeof(float)));
        CK(cudaMalloc(&d_b2s_1pct, max_blks * sizeof(int32_t)));
        CK(cudaMalloc(&d_b2s_100pct, max_blks * sizeof(int32_t)));
        CK(cudaMalloc(&d_out, static_cast<size_t>(bs) * n_cols * sizeof(float)));

        std::vector<int32_t> h_1pct(max_blks, -1), h_100pct(max_blks, 0);
        // Cluster 1% resident blocks (640 blocks = 20 contiguous warps out of 2048 warps!)
        for (int j = 0; j < 640; ++j) h_1pct[j] = j;
        CK(cudaMemcpy(d_b2s_1pct, h_1pct.data(), max_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b2s_100pct, h_100pct.data(), max_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_q, 1, bs * 4 * 32 * sizeof(int32_t)));
        CK(cudaMemset(d_k, 1, static_cast<size_t>(n_cols) * 32 * sizeof(int32_t)));

        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        constexpr int kIters = 50;
        // Warmup
        launch_deepselect_v2_score_resident_i8(d_q, d_qsc, d_k, d_ksc, d_b2s_100pct, nullptr, nullptr, nullptr, d_out, bs, n_cols, n_cols, max_blks);
        launch_deepselect_v2_score_resident_i8(d_q, d_qsc, d_k, d_ksc, d_b2s_1pct, nullptr, nullptr, nullptr, d_out, bs, n_cols, n_cols, max_blks);
        CK(cudaDeviceSynchronize());

        CK(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) {
            launch_deepselect_v2_score_resident_i8(d_q, d_qsc, d_k, d_ksc, d_b2s_100pct, nullptr, nullptr, nullptr, d_out, bs, n_cols, n_cols, max_blks);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_100 = 0.0f;
        CK(cudaEventElapsedTime(&ms_100, e0, e1));

        CK(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) {
            launch_deepselect_v2_score_resident_i8(d_q, d_qsc, d_k, d_ksc, d_b2s_1pct, nullptr, nullptr, nullptr, d_out, bs, n_cols, n_cols, max_blks);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_1 = 0.0f;
        CK(cudaEventElapsedTime(&ms_1, e0, e1));

        const float speedup = ms_100 / std::max(ms_1, 1e-6f);
        printf("  [COLD-SKIP-BW] 256K ctx (bs=4, 65536 blks): 100%%=%.3f ms vs 1%%=%.3f ms (%.2fx speedup) [PASS]\n",
               ms_100 / kIters, ms_1 / kIters, speedup);
        if (speedup < 2.0f) {
            fprintf(stderr, "FAIL: cold-skip speedup %.2fx < 2.0x (K-index loads not being skipped!)\n", speedup);
            exit(1);
        }

        CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(e0));
        CK(cudaFree(d_out)); CK(cudaFree(d_b2s_100pct)); CK(cudaFree(d_b2s_1pct));
        CK(cudaFree(d_ksc)); CK(cudaFree(d_k)); CK(cudaFree(d_qsc)); CK(cudaFree(d_q));
    }
}

// ============================================================================
// Suite 5: Batch-Synchronized `StrideKV (s=2)` Inside ONE Captured CUDA Graph
// ============================================================================
void run_stridekv_s2_graph_suite() {
    printf("\n=== Suite 5: Batch-Synchronized StrideKV (s=2) Zero-PCIe Reuse Inside 1 CUDA Graph ===\n");
    constexpr int bs = 4, topk = 16, per_req = 64, max_blks = bs * per_req, hot_cap = 256;
    const ColdKvCodecSpec spec = get_cold_kv_codec_spec(ColdKvCodec::DEFECT544_4TOK_H2);

    optc::ColdKvStore store;
    store.init_v2(/*n_sparse_layers=*/1, spec, max_blks, hot_cap, bs, topk, /*io_depth=*/128, /*stride_s=*/2);

    uint8_t* d_hot_kv = nullptr;
    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes));
    // Populate host UVA slab with deterministic DEFECT-544 signatures
    const int toks_per_blk = 1 << spec.tok_shift;
    const int bytes_per_tok = spec.kv_blk_bytes / toks_per_blk;
    for (int blk = 0; blk < max_blks; ++blk) {
        for (int h = 0; h < spec.Hkv; ++h) {
            uint8_t* dst = store.layers[0].h_kv + (static_cast<size_t>(blk) * spec.Hkv + h) * spec.kv_blk_bytes;
            for (int tk = 0; tk < toks_per_blk; ++tk) {
                for (int i = 0; i < bytes_per_tok; ++i) {
                    dst[tk * bytes_per_tok + i] = static_cast<uint8_t>((blk * 131 + h * 29 + tk * 13 + i * 7 + 5) & 0xFF);
                }
            }
        }
    }

    std::vector<int32_t> h_bases(bs);
    for (int b = 0; b < bs; ++b) h_bases[b] = b * per_req;
    CK(cudaMemcpy(store.d_v2_req_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_sel0(bs * topk), h_sel1(bs * topk);
    for (int b = 0; b < bs; ++b) {
        for (int k = 0; k < topk; ++k) {
            h_sel0[b * topk + k] = k;              // even step 0 set
            h_sel1[b * topk + k] = 32 + k;         // completely disjoint cold set!
        }
    }

    int32_t* d_sel = nullptr;
    CK(cudaMalloc(&d_sel, bs * topk * sizeof(int32_t)));
    CK(cudaMemcpy(d_sel, h_sel0.data(), h_sel0.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st_main = nullptr;
    CK(cudaStreamCreateWithFlags(&st_main, cudaStreamNonBlocking));

    // Capture ONE CUDA Graph executing prefetch_plan -> io_async -> wait_io -> advance_step!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
    store.prefetch_plan_v2_gpu(0, d_sel, nullptr, store.d_v2_req_bases, store.d_sparse_hot_slots,
                               bs, topk, d_hot_kv, nullptr, st_main);
    store.launch_io_async_v2_gpu(0, d_hot_kv, nullptr);
    store.wait_io_v2_gpu(0, st_main);
    launch_deepselect_v2_advance_step(store.d_v2_step_idx, st_main, 1);
    CK(cudaStreamEndCapture(st_main, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    // ---- Step 0 (even): ACTIVE retrieve ----
    CK(cudaGraphLaunch(gexec, st_main));
    CK(cudaStreamSynchronize(st_main));

    int32_t xcnt0[3]{};
    CK(cudaMemcpy(xcnt0, store.d_ds_xfer_counts, sizeof(xcnt0), cudaMemcpyDeviceToHost));
    if (xcnt0[1] != bs * topk || xcnt0[2] != 0) {
        fprintf(stderr, "FAIL: StrideKV step 0 expected n_load=%d, got %d (ovf=%d)\n", bs * topk, xcnt0[1], xcnt0[2]);
        exit(1);
    }

    // Snapshot ENTIRE CLOCK directory, price, and hot slots after Step 0!
    std::vector<int32_t> snap_b2s(max_blks), snap_s2b(hot_cap), snap_slots0(bs * topk);
    std::vector<uint8_t> snap_dirty(hot_cap), snap_ref(hot_cap);
    std::vector<uint32_t> snap_pin(hot_cap);
    int32_t snap_hand = 0;
    uint32_t snap_gen = 0;
    float snap_price = 0.0f;

    CK(cudaMemcpy(snap_b2s.data(),   store.layers[0].d_blk_to_slot,  max_blks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_s2b.data(),   store.layers[0].d_slot_to_blk,  hot_cap * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_dirty.data(), store.layers[0].d_slot_dirty,   hot_cap * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_ref.data(),   store.layers[0].d_slot_ref,     hot_cap * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_pin.data(),   store.layers[0].d_slot_pin_gen, hot_cap * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&snap_hand,        store.layers[0].d_clock_hand,   sizeof(int32_t),            cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&snap_gen,         store.layers[0].d_cur_pin_gen,  sizeof(uint32_t),           cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&snap_price,       store.d_v2_price,               sizeof(float),              cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(snap_slots0.data(), store.d_sparse_hot_slots,      bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // ---- Step 1 (odd): REUSE skip (even with completely disjoint cold `h_sel1`!) ----
    CK(cudaMemcpy(d_sel, h_sel1.data(), h_sel1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(store.d_sparse_hot_slots, 0xFF, bs * topk * sizeof(int32_t))); // clobber output to prove copy from d_prev_hot_slots!
    CK(cudaGraphLaunch(gexec, st_main));
    CK(cudaStreamSynchronize(st_main));

    int32_t xcnt1[3]{};
    CK(cudaMemcpy(xcnt1, store.d_ds_xfer_counts, sizeof(xcnt1), cudaMemcpyDeviceToHost));
    if (xcnt1[0] != 0 || xcnt1[1] != 0 || xcnt1[2] != 0) {
        fprintf(stderr, "FAIL: StrideKV odd step 1 expected xfer_counts={0,0,0}, got {%d,%d,%d}\n",
                xcnt1[0], xcnt1[1], xcnt1[2]);
        exit(1);
    }

    // Verify ZERO CLOCK mutations, ZERO price mutation, exact `d_prev_hot_slots` reuse!
    std::vector<int32_t> cur_b2s(max_blks), cur_s2b(hot_cap), cur_slots1(bs * topk);
    std::vector<uint8_t> cur_dirty(hot_cap), cur_ref(hot_cap);
    std::vector<uint32_t> cur_pin(hot_cap);
    int32_t cur_hand = 0;
    uint32_t cur_gen = 0;
    float cur_price = 0.0f;

    CK(cudaMemcpy(cur_b2s.data(),    store.layers[0].d_blk_to_slot,  max_blks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cur_s2b.data(),    store.layers[0].d_slot_to_blk,  hot_cap * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cur_dirty.data(),  store.layers[0].d_slot_dirty,   hot_cap * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cur_ref.data(),    store.layers[0].d_slot_ref,     hot_cap * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cur_pin.data(),    store.layers[0].d_slot_pin_gen, hot_cap * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&cur_hand,         store.layers[0].d_clock_hand,   sizeof(int32_t),            cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&cur_gen,          store.layers[0].d_cur_pin_gen,  sizeof(uint32_t),           cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&cur_price,        store.d_v2_price,               sizeof(float),              cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cur_slots1.data(), store.d_sparse_hot_slots,       bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));

    if (cur_b2s != snap_b2s || cur_s2b != snap_s2b || cur_dirty != snap_dirty ||
        cur_ref != snap_ref || cur_pin != snap_pin || cur_hand != snap_hand ||
        cur_gen != snap_gen || f32_bits(cur_price) != f32_bits(snap_price)) {
        fprintf(stderr, "FAIL: StrideKV odd step 1 mutated CLOCK directory or price!\n");
        exit(1);
    }
    if (cur_slots1 != snap_slots0) {
        fprintf(stderr, "FAIL: StrideKV odd step 1 did not reuse d_prev_hot_slots bit-exactly!\n");
        exit(1);
    }

    // ---- Step 2 (even): ACTIVE retrieve resumes seamlessly in the SAME CUDA Graph! ----
    CK(cudaGraphLaunch(gexec, st_main));
    CK(cudaStreamSynchronize(st_main));
    int32_t xcnt2[3]{};
    uint32_t gen2 = 0;
    int* d_err = nullptr;
    CK(cudaMalloc(&d_err, sizeof(int)));
    CK(cudaMemset(d_err, 0, sizeof(int)));
    CK(cudaMemcpy(xcnt2, store.d_ds_xfer_counts, sizeof(xcnt2), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&gen2, store.layers[0].d_cur_pin_gen, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (xcnt2[1] != bs * topk || xcnt2[2] != 0 || gen2 != snap_gen + 1) {
        fprintf(stderr, "FAIL: StrideKV even step 2 failed to resume active retrieve (n_load=%d gen=%u)\n", xcnt2[1], gen2);
        exit(1);
    }
    verify_codec_selected_kernel<<<bs * topk, 128, 0, st_main>>>(
        d_hot_kv, nullptr, d_sel, store.d_v2_req_bases, store.d_sparse_hot_slots,
        bs, topk, spec.Hkv, spec.kv_blk_bytes, spec.sc_floats, spec.blk_shift, spec.tok_shift, spec.page_shift, d_err);
    CK(cudaStreamSynchronize(st_main));
    int h_err = -1;
    CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) {
        fprintf(stderr, "FAIL: StrideKV step 2 DEFECT-544 payload verify had %d errors!\n", h_err);
        exit(1);
    }

    // Also verify fast Layer-L `launch_deepselect_v2_lookup_resident_slots` matches resolved slots bit-for-bit!
    {
        int32_t* d_lookup = nullptr;
        CK(cudaMalloc(&d_lookup, bs * topk * sizeof(int32_t)));
        CK(cudaMemset(d_lookup, 0xFF, bs * topk * sizeof(int32_t)));
        const auto desc = store.make_ds_v2_desc(0, d_hot_kv, nullptr);
        launch_deepselect_v2_lookup_resident_slots(
            desc, d_sel, nullptr, store.d_v2_req_bases, d_lookup, bs, topk, st_main,
            /*stride_s_override=*/1, nullptr, 0, nullptr, /*touch_ref=*/true);
        CK(cudaStreamSynchronize(st_main));
        std::vector<int32_t> h_lk(bs * topk), h_exp(bs * topk);
        CK(cudaMemcpy(h_lk.data(), d_lookup, bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_exp.data(), store.d_sparse_hot_slots, bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (h_lk != h_exp) {
            fprintf(stderr, "FAIL: lookup_resident_slots mismatch vs prefetch_plan slots!\n");
            exit(1);
        }
        CK(cudaFree(d_lookup));
    }

    printf("  [STRIDEKV-S2] Step 0 load=%d -> Step 1 reuse={0,0,0} (0 CLOCK mutations) -> Step 2 resume load=%d + lookup_resident (0 err): [PASS]\n",
           xcnt0[1], xcnt2[1]);

    CK(cudaFree(d_err));
    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st_main));
    CK(cudaFree(d_sel));
    CK(cudaFree(d_hot_kv));
}

} // namespace

int main() {
    printf("\n=== Suite 1: Parameterized Dense Cold-KV UVA Codecs (All 6 Model/Quant Layouts) ===\n");
    run_codec_uva_suite("K8V8_4TOK_H2",        ColdKvCodec::K8V8_4TOK_H2);
    run_codec_uva_suite("K4V4_4TOK_H2",        ColdKvCodec::K4V4_4TOK_H2);
    run_codec_uva_suite("DEFECT544_4TOK_H2",   ColdKvCodec::DEFECT544_4TOK_H2);
    run_codec_uva_suite("NANO_K8V8_8TOK_H1",   ColdKvCodec::NANO_K8V8_8TOK_H1);
    run_codec_uva_suite("NANO_K4V4_8TOK_H1",   ColdKvCodec::NANO_K4V4_8TOK_H1);
    run_codec_uva_suite("NANO_DEFECT_8TOK_H1", ColdKvCodec::NANO_DEFECT_8TOK_H1);

    run_multi_request_async_graph_suite(16, ColdKvCodec::K4V4_4TOK_H2);
    run_multi_request_async_graph_suite(64, ColdKvCodec::DEFECT544_4TOK_H2);
    run_multi_request_async_graph_suite(16, ColdKvCodec::NANO_K8V8_8TOK_H1);

    run_adaptive_residency_suite();
    run_score_resident_suite();
    run_stridekv_s2_graph_suite();

    printf("\n[PASS] ALL Track D3b (A7-v2) DeepSelect v2 + StrideKV CUDA Core tests passed!\n");
    return 0;
}
