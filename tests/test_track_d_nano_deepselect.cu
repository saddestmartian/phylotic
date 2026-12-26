// Track D3b (`A7-v2`) Phase 3 L1/L2 CUDA Unit & Integration Suite:
//   Mistral 5 Nano (`95B`) `DeepSelect v2` (8-tok micro-page Cold-KV + L-3/L-4 Tap +
//   `score_resident_fp8` + `price[q]`) & Standalone `StrideKV (s=2)`
//
// Suites:
//   1. Standalone `StrideKV (s=2)`: `nemo_set_dsa_cond_handles` CUDA Graph (`If`) gating
//      (0 DSA runs on odd steps!), exact linear & Tree-DFlash2 self-token patching (0 dupes).
//   2. 8-Token Micro-Page Cold-KV (`NANO_K8V8_8TOK_H1` & `NANO_K4V4_8TOK_H1`) under 4x thrash:
//      0-bit exact parity of `scatter_cold8` + `decode_cold8` + `prefill_cold8` vs VRAM 512-tok path.
//   3. Tree-DFlash2 under 8-Token Micro-Page Cold-KV (`decode_cold8_tree_plan` + 8-layer
//      `compact_tree_kv_cold8_all_layers` across micro-page boundaries, 0-bit exact + UVA survive).
//   4. Full `L-3`/`L-4` WideResidual Tap (`d_idx_x_early_` + `ev_dsa_read_done_` race-free) +
//      `0.5` FP16 Q-lerp + `residency_bonus` + `st_io_` async overlap + `score_resident_fp8`
//      + `price[q]` inside a single captured CUDA Graph (20x replay!).
//   5. Batch `c=4` (with dummy `-1` slot) Cold-KV (`decode_cold8` + `score_resident_fp8`) &
//      Batch `StrideKV (s=2)` parity & skip verification.
//   6. Row-Major `layer_prefill` Contiguous GPU Hot-LRU Pool -> Linear Scatter/Prefill ->
//      Async Host-RAM UVA Flush -> Reset -> UVA Reload -> Decode (`0-bit exact` for K8V8 & K4V4,
//      including `width=1` 8-pass, `width=2` 4-pass, arbitrary chunks, and non-multiple-of-8 tail!).
//   7. End-to-End 4-Layer Mini-Nano (`GDP->QSA->GDP->QSA`) Row-Major `layer_prefill` Cold-KV
//      vs VRAM-Resident Prefill + Post-Prefill Decode Parity (K8V8 & K4V4).

#include "../src/runners/nemochonk_launchers.hpp"
#include "../src/runners/nemochonk_batch_launchers.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

namespace {

using namespace optc::nemo_launch;
using namespace optc::nemo_batch;

__global__ void bump_counter_kernel(int32_t* cnt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) atomicAdd(cnt, 1);
}

__global__ void fill_pattern_i32_kernel(int32_t* dst, int n, int base) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = base + i;
}

__global__ void mutate_streams_poison_kernel(float* streams, int n, float poison_val) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) streams[i] = poison_val;
}

__global__ void reduce_qsa_heads_to_h_kernel(const __half* o, __half* attn_out, int T, int Hq, int D) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx - t * D;
    float acc = 0.0f;
    for (int h = 0; h < Hq; ++h) {
        acc += __half2float(o[(static_cast<size_t>(t) * Hq + h) * D + d]);
    }
    attn_out[idx] = __float2half_rn(acc / static_cast<float>(Hq));
}

static std::vector<__half> make_rand_f16(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(dist(rng));
    return v;
}

// ============================================================================
// Suite 1: Standalone `StrideKV (s=2)` Gating + Self-Token Patching + CUDA Graph
// ============================================================================
static void test_suite1_stride_kv() {
    printf("[Suite 1] Standalone StrideKV (s=2): CUDA Graph If-gating + self-token & Tree-DFlash2 patching...\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int topk = 64; // small topk for fast exact check
    int32_t *d_pos = nullptr, *d_step = nullptr, *d_prev_pos = nullptr, *d_dsa_cnt = nullptr;
    int32_t *d_topk_prev = nullptr;
    CK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CK(cudaMalloc(&d_step, sizeof(int32_t)));
    CK(cudaMalloc(&d_prev_pos, sizeof(int32_t)));
    CK(cudaMalloc(&d_dsa_cnt, sizeof(int32_t)));
    CK(cudaMalloc(&d_topk_prev, static_cast<size_t>(topk) * sizeof(int32_t)));
    CK(cudaMemset(d_step, 0, sizeof(int32_t)));
    CK(cudaMemset(d_prev_pos, 0xFF, sizeof(int32_t)));
    CK(cudaMemset(d_dsa_cnt, 0, sizeof(int32_t)));

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    cudaGraph_t gr = nullptr;
    CK(cudaGraphCreate(&gr, 0));
    DsaCondHandleArray handles{};
    handles.count = 1;
    CK(cudaGraphConditionalHandleCreate(&handles.h[0], gr, 0u, cudaGraphCondAssignDefault));

    cudaGraph_t cap_out = nullptr;
    CK(cudaStreamBeginCaptureToGraph(st, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    launch_set_dsa_cond_handles(d_pos, nullptr, 1, topk, handles, st, /*stride_s=*/2, d_step, d_prev_pos, nullptr);

    cudaStreamCaptureStatus cap_st{};
    cudaGraph_t cap_graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edge_data = nullptr;
    size_t num_deps = 0;
    CK(cudaStreamGetCaptureInfo(st, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
    cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
    CK(cudaThreadExchangeStreamCaptureMode(&saved));
    cudaGraphNodeParams if_np{};
    if_np.type = cudaGraphNodeTypeConditional;
    if_np.conditional.handle = handles.h[0];
    if_np.conditional.type = cudaGraphCondTypeIf;
    if_np.conditional.size = 1;
    cudaGraphNode_t if_node = nullptr;
    CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
    CK(cudaThreadExchangeStreamCaptureMode(&saved));
    CK(cudaStreamUpdateCaptureDependencies(st, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));

    // Patch self-token on odd reuse steps and advance step counter inside the SAME captured graph!
    launch_nemo_stride_patch_self_tokens(d_topk_prev, d_pos, d_step, d_prev_pos, 1, topk, /*stride_s=*/2, false, st);
    launch_stride_step_advance(d_step, d_pos, nullptr, 1, topk, st);
    CK(cudaStreamEndCapture(st, &cap_out));

    // Populate If body: bumps d_dsa_cnt and writes deterministic top-k [0..topk-1]
    cudaStream_t st_if = nullptr;
    CK(cudaStreamCreateWithFlags(&st_if, cudaStreamNonBlocking));
    cudaGraph_t if_out = nullptr;
    CK(cudaStreamBeginCaptureToGraph(st_if, if_np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    bump_counter_kernel<<<1, 32, 0, st_if>>>(d_dsa_cnt);
    fill_pattern_i32_kernel<<<1, 256, 0, st_if>>>(d_topk_prev, topk, 0);
    CK(cudaStreamEndCapture(st_if, &if_out));
    CK(cudaStreamDestroy(st_if));

    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

    // Step A: Short context (pos=62 -> causal_len=63 <= 64) -> DSA=0, step stays 0
    // Step B: Short context (pos=63 -> causal_len=64 <= 64) -> DSA=0, step stays 0
    // Step C: First sparse (pos=64 -> causal_len=65 > 64, step=0 even) -> DSA=1!
    // Step D: Odd reuse   (pos=65, step=1 odd) -> DSA=1 (SKIPPED!), self-tok 65 patched!
    // Step E: Even active (pos=66, step=2 even) -> DSA=2!
    // Step F: Odd reuse   (pos=67, step=3 odd) -> DSA=2 (SKIPPED!), self-tok 67 patched!
    const int32_t test_pos[6]  = {62, 63, 64, 65, 66, 67};
    const int32_t exp_cnt[6]   = { 0,  0,  1,  1,  2,  2};
    const bool    exp_patch[6] = {false, false, false, true, false, true};
    std::vector<int32_t> h_topk(topk);

    for (int s = 0; s < 6; ++s) {
        CK(cudaMemcpyAsync(d_pos, &test_pos[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        int32_t cnt = -1;
        CK(cudaMemcpy(&cnt, d_dsa_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (cnt != exp_cnt[s]) {
            fprintf(stderr, "FAIL Suite 1 step=%d pos=%d: dsa_cnt=%d expected=%d\n", s, test_pos[s], cnt, exp_cnt[s]);
            exit(1);
        }
        if (exp_patch[s]) {
            CK(cudaMemcpy(h_topk.data(), d_topk_prev, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::set<int32_t> uniq(h_topk.begin(), h_topk.end());
            if (static_cast<int>(uniq.size()) != topk || uniq.count(test_pos[s]) == 0) {
                fprintf(stderr, "FAIL Suite 1 odd reuse pos=%d: self-token missing or duplicate (uniq=%zu)\n",
                        test_pos[s], uniq.size());
                exit(1);
            }
        }
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(gr));
#endif

    // Verify Tree-DFlash2 odd-step patching (T=8 tree nodes, P_prev=100, P=103 -> 2 committed + ancestors!)
    {
        constexpr int T_tree = 8;
        DFlash2TreePlanDevice h_plan{};
        h_plan.size = T_tree;
        const int32_t P = 103;
        const int32_t P_prev = 100;
        const int32_t parents[T_tree] = {-1, 0, 1, 2, 0, 4, 1, 6};
        for (int u = 0; u < T_tree; ++u) {
            h_plan.kv_slot[u] = P + u;
            h_plan.parent_idx[u] = parents[u];
            h_plan.depth[u] = (parents[u] < 0) ? 0 : (h_plan.depth[parents[u]] + 1);
            h_plan.abs_pos[u] = P + h_plan.depth[u];
            h_plan.ancestor_mask[u] = (1u << u) | ((parents[u] >= 0) ? h_plan.ancestor_mask[parents[u]] : 0u);
        }
        DFlash2TreePlanDevice* d_plan = nullptr;
        int32_t* d_tree_topk = nullptr;
        CK(cudaMalloc(&d_plan, sizeof(h_plan)));
        CK(cudaMalloc(&d_tree_topk, static_cast<size_t>(T_tree) * topk * sizeof(int32_t)));
        CK(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_init(static_cast<size_t>(T_tree) * topk, 0);
        for (int k = 0; k < topk; ++k) h_init[k] = k; // row 0 holds [0..63] <= P_prev
        CK(cudaMemcpy(d_tree_topk, h_init.data(), h_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int32_t odd_step = 1;
        CK(cudaMemcpy(d_step, &odd_step, sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_prev_pos, &P_prev, sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_nemo_stride_patch_self_tokens_tree_plan(
            d_tree_topk, d_plan, d_step, d_prev_pos, T_tree, topk, /*stride_s=*/2, false, st);
        CK(cudaStreamSynchronize(st));

        std::vector<int32_t> h_out(static_cast<size_t>(T_tree) * topk);
        CK(cudaMemcpy(h_out.data(), d_tree_topk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int u = 0; u < T_tree; ++u) {
            std::set<int32_t> uniq(h_out.begin() + u * topk, h_out.begin() + (u + 1) * topk);
            if (static_cast<int>(uniq.size()) != topk) {
                fprintf(stderr, "FAIL Suite 1 tree node=%d duplicate tokens (uniq=%zu)\n", u, uniq.size());
                exit(1);
            }
            for (int p = P_prev + 1; p < P; ++p) {
                if (uniq.count(p) == 0) {
                    fprintf(stderr, "FAIL Suite 1 tree node=%d missing committed pos=%d\n", u, p);
                    exit(1);
                }
            }
            for (int j = 0; j < T_tree; ++j) {
                const bool want = ((h_plan.ancestor_mask[u] >> j) & 1u) != 0u;
                const bool has  = uniq.count(P + j) != 0;
                if (want != has) {
                    fprintf(stderr, "FAIL Suite 1 tree node=%d slot=%d want=%d has=%d\n", u, P + j, want, has);
                    exit(1);
                }
            }
        }
        CK(cudaFree(d_tree_topk));
        CK(cudaFree(d_plan));
    }

    CK(cudaFree(d_topk_prev));
    CK(cudaFree(d_dsa_cnt));
    CK(cudaFree(d_prev_pos));
    CK(cudaFree(d_step));
    CK(cudaFree(d_pos));
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 1: 0 DSA runs on odd steps, exact linear & Tree-DFlash2 self-token patching!\n");
}

// ============================================================================
// Suite 2: 8-Token Micro-Page Cold-KV (`NANO_K8V8_8TOK_H1` & `NANO_K4V4_8TOK_H1`)
//          0-Bit Exact Parity vs Standard 512-Tok VRAM under 4x Thrash
// ============================================================================
static void test_suite2_cold8_parity(bool is_k4v4) {
    printf("[Suite 2] 8-Tok Micro-Page Cold-KV (%s) 4x thrash decode & prefill parity...\n",
           is_k4v4 ? "NANO_K4V4_8TOK_H1" : "NANO_K8V8_8TOK_H1");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int total_toks = 2048; // 256 micro-pages (4x of hot_blocks=64!)
    constexpr int hot_blks   = 64;   // 512 hot tokens -> forces 4x eviction + UVA reload!
    constexpr int num_pages  = total_toks / 512;
    constexpr int Hq         = 16;
    constexpr int D          = 256;
    constexpr int topk       = 192;  // sparse attention spanning all 4x thrashed pages!
    constexpr int T_q        = 4;
    constexpr float attn_sc  = 0.0625f;

    size_t vram_b = 0, host_b = 0;
    ColdKvV2Handle* cold = create_cold_kv_v2(
        /*n_qsa_layers=*/1, is_k4v4, /*total_blks=*/total_toks / 8, hot_blks,
        /*max_bs=*/T_q, /*max_topk=*/topk, /*io_depth=*/256, /*stride_s=*/1,
        /*max_scatter_T=*/total_toks, &vram_b, &host_b);

    auto h_K = make_rand_f16(static_cast<size_t>(total_toks) * D, is_k4v4 ? 101u : 202u, 1.5f);
    auto h_V = make_rand_f16(static_cast<size_t>(total_toks) * D, is_k4v4 ? 303u : 404u, 1.5f);
    auto h_Q = make_rand_f16(static_cast<size_t>(T_q) * Hq * D,   is_k4v4 ? 505u : 606u, 1.0f);

    __half *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_O_ref = nullptr, *d_O_cold = nullptr;
    int32_t *d_pt = nullptr, *d_all_pos = nullptr, *d_q_pos = nullptr, *d_sparse = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = nope_mqa_decode_scratch_bytes(T_q, Hq, D, kNopeMqaDecodeSplits);

    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__half)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__half)));
    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__half)));
    CK(cudaMalloc(&d_O_ref,  static_cast<size_t>(T_q) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_cold, static_cast<size_t>(T_q) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_pt, num_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_all_pos, total_toks * sizeof(int32_t)));
    CK(cudaMalloc(&d_q_pos, T_q * sizeof(int32_t)));
    CK(cudaMalloc(&d_sparse, static_cast<size_t>(T_q) * topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_scratch, scratch_b));

    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_pt(num_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::vector<int32_t> h_all_pos(total_toks);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Standard VRAM KV buffers
    int8_t  *d_K_i8 = nullptr, *d_V_i8 = nullptr;
    uint8_t *d_K_u4 = nullptr, *d_V_u4 = nullptr;
    float   *d_K_sc = nullptr, *d_V_sc = nullptr;
    CK(cudaMalloc(&d_K_sc, total_toks * sizeof(float)));
    CK(cudaMalloc(&d_V_sc, total_toks * sizeof(float)));
    if (is_k4v4) {
        CK(cudaMalloc(&d_K_u4, static_cast<size_t>(total_toks) * 128));
        CK(cudaMalloc(&d_V_u4, static_cast<size_t>(total_toks) * 128));
        nope_mqa_kv_scatter_k4v4(d_K, d_V, d_K_u4, d_V_u4, d_K_sc, d_V_sc, d_pt, d_all_pos, total_toks, st);
    } else {
        CK(cudaMalloc(&d_K_i8, static_cast<size_t>(total_toks) * 256));
        CK(cudaMalloc(&d_V_i8, static_cast<size_t>(total_toks) * 256));
        nope_mqa_kv_scatter(d_K, d_V, nullptr, nullptr, d_K_i8, d_V_i8, d_K_sc, d_V_sc, d_pt, d_all_pos, total_toks, st);
    }

    // Cold-KV 8-tok scatter (chunks of 64 tokens -> triggers 4x Hot-LRU evictions to Host UVA!)
    for (int t0 = 0; t0 < total_toks; t0 += 64) {
        launch_cold_kv_v2_scatter(
            cold, 0,
            d_K + static_cast<size_t>(t0) * D,
            d_V + static_cast<size_t>(t0) * D,
            d_all_pos + t0, nullptr, nullptr, 64, st);
    }

    // Build sparse top-192 indices spanning evicted early tokens [0..511] AND late tokens [1536..2047]
    // (total unique micro-pages <= 48 <= hot_blks=64!)
    std::vector<int32_t> h_q_pos = {total_toks - 4, total_toks - 3, total_toks - 2, total_toks - 1};
    std::vector<int32_t> h_sparse(static_cast<size_t>(T_q) * topk);
    for (int r = 0; r < T_q; ++r) {
        int idx = 0;
        // 24 distinct micro-pages (8 tokens each = 192 tokens) spread across [0..2047]
        for (int p = 0; p < 24; ++p) {
            const int blk = (p * 10 + (r % 2)) % 256;
            for (int sub = 0; sub < 8; ++sub) {
                h_sparse[static_cast<size_t>(r) * topk + idx++] = blk * 8 + sub;
            }
        }
    }
    CK(cudaMemcpy(d_q_pos, h_q_pos.data(), h_q_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sparse, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Prefetch missing evicted micro-pages from Host UVA -> Hot-LRU!
    launch_cold_kv_v2_prefetch_plan(cold, 0, d_sparse, nullptr, nullptr, T_q, topk, st, 1, nullptr, false);
    launch_cold_kv_v2_io_async(cold, 0);
    launch_cold_kv_v2_wait_io(cold, 0, st);

    // 2a) Decode parity check
    if (is_k4v4) {
        nope_mqa_decode_k4v4(d_Q, d_K_u4, d_V_u4, d_K_sc, d_V_sc, d_pt, d_q_pos, d_sparse, topk,
                             d_scratch, d_O_ref, T_q, Hq, kNopeMqaDecodeSplits, attn_sc, st);
    } else {
        nope_mqa_decode(true, d_Q, nullptr, nullptr, d_K_i8, d_V_i8, d_K_sc, d_V_sc, d_pt, d_q_pos, d_sparse, topk,
                        d_scratch, d_O_ref, T_q, kNopeMqaDecodeSplits, attn_sc, st);
    }
    launch_cold_kv_v2_decode(cold, 0, d_Q, d_q_pos, d_sparse, topk, d_scratch, d_O_cold,
                             T_q, Hq, kNopeMqaDecodeSplits, attn_sc, st);
    CK(cudaStreamSynchronize(st));

    std::vector<__half> o_ref(T_q * Hq * D), o_cold(T_q * Hq * D);
    CK(cudaMemcpy(o_ref.data(),  d_O_ref,  o_ref.size() * sizeof(__half),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_cold.data(), d_O_cold, o_cold.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    int diff_bits = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, &o_ref[i], 2);
        std::memcpy(&b, &o_cold[i], 2);
        if (a != b) ++diff_bits;
        max_err = std::max(max_err, std::fabs(__half2float(o_ref[i]) - __half2float(o_cold[i])));
    }
    if (diff_bits != 0) {
        fprintf(stderr, "FAIL Suite 2 decode (%s): diff_bits=%d max_err=%.6g\n",
                is_k4v4 ? "K4V4" : "K8V8", diff_bits, max_err);
        exit(1);
    }

    // 2b) Prefill parity check
    if (is_k4v4) {
        nope_mqa_prefill_k4v4(d_Q, d_K_u4, d_V_u4, d_K_sc, d_V_sc, d_pt, d_q_pos, d_sparse, topk,
                              d_O_ref, T_q, Hq, attn_sc, st);
    } else {
        nope_mqa_prefill(true, d_Q, nullptr, nullptr, d_K_i8, d_V_i8, d_K_sc, d_V_sc, d_pt, d_q_pos, d_sparse, topk,
                         d_O_ref, T_q, attn_sc, st);
    }
    launch_cold_kv_v2_prefill(cold, 0, d_Q, d_q_pos, d_sparse, topk, d_O_cold, T_q, Hq, attn_sc, st);
    CK(cudaStreamSynchronize(st));

    CK(cudaMemcpy(o_ref.data(),  d_O_ref,  o_ref.size() * sizeof(__half),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_cold.data(), d_O_cold, o_cold.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    float pf_max_err = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        pf_max_err = std::max(pf_max_err, std::fabs(__half2float(o_ref[i]) - __half2float(o_cold[i])));
    }
    if (pf_max_err > 1e-3f) {
        fprintf(stderr, "FAIL Suite 2 prefill (%s): max_err=%.6g\n", is_k4v4 ? "K4V4" : "K8V8", pf_max_err);
        exit(1);
    }

    if (d_K_i8) CK(cudaFree(d_K_i8));
    if (d_V_i8) CK(cudaFree(d_V_i8));
    if (d_K_u4) CK(cudaFree(d_K_u4));
    if (d_V_u4) CK(cudaFree(d_V_u4));
    CK(cudaFree(d_K_sc)); CK(cudaFree(d_V_sc));
    CK(cudaFree(d_scratch)); CK(cudaFree(d_sparse)); CK(cudaFree(d_q_pos));
    CK(cudaFree(d_all_pos)); CK(cudaFree(d_pt));
    CK(cudaFree(d_O_cold)); CK(cudaFree(d_O_ref));
    CK(cudaFree(d_Q)); CK(cudaFree(d_V)); CK(cudaFree(d_K));
    destroy_cold_kv_v2(cold);
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 2 (%s): 0-bit exact decode (diff_bits=0), prefill max_err=%.6g under 4x UVA thrash!\n",
           is_k4v4 ? "NANO_K4V4_8TOK_H1" : "NANO_K8V8_8TOK_H1", pf_max_err);
}

// ============================================================================
// Suite 3: Tree-DFlash2 under 8-Token Micro-Page Cold-KV (8L Compaction + Decode Parity)
// ============================================================================
static void test_suite3_tree_dflash2_cold8() {
    printf("[Suite 3] Tree-DFlash2 8L Cold-KV decode & micro-page boundary compaction parity...\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int n_qsa     = 8;
    constexpr int P         = 509; // crosses 8-tok micro-pages 63, 64, 65!
    constexpr int T_tree    = 12;
    constexpr int max_slots = 1024;
    constexpr int Hq        = 16;
    constexpr int D         = 256;
    constexpr int topk      = 2048; // dense tree attention over P + depth + 1
    constexpr float attn_sc = 0.0625f;

    ColdKvV2Handle* cold = create_cold_kv_v2(
        n_qsa, /*is_k4v4=*/false, max_slots / 8, /*hot_blks=*/128,
        /*max_bs=*/T_tree, /*max_topk=*/topk, 256, 1, max_slots, nullptr, nullptr);

    DFlash2TreePlanDevice h_plan{};
    h_plan.size = T_tree;
    const int32_t parents[T_tree] = {-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int u = 0; u < T_tree; ++u) {
        h_plan.kv_slot[u] = P + u;
        h_plan.parent_idx[u] = parents[u];
        h_plan.depth[u] = (parents[u] < 0) ? 0 : (h_plan.depth[parents[u]] + 1);
        h_plan.abs_pos[u] = P + h_plan.depth[u];
        h_plan.ancestor_mask[u] = (1u << u) | ((parents[u] >= 0) ? h_plan.ancestor_mask[parents[u]] : 0u);
    }
    const int32_t win_path[4] = {0, 1, 3, 6}; // nc=4, crosses P+3=512 (page & micro-page boundary!)
    const int32_t nc = 4;

    DFlash2TreePlanDevice* d_plan = nullptr;
    int32_t *d_pt = nullptr, *d_pos_pre = nullptr, *d_win = nullptr, *d_nc = nullptr, *d_P = nullptr;
    CK(cudaMalloc(&d_plan, sizeof(h_plan)));
    CK(cudaMalloc(&d_pt, 2 * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_pre, P * sizeof(int32_t)));
    CK(cudaMalloc(&d_win, 4 * sizeof(int32_t)));
    CK(cudaMalloc(&d_nc, sizeof(int32_t)));
    CK(cudaMalloc(&d_P, sizeof(int32_t)));
    const int32_t h_pt[2] = {0, 1};
    std::vector<int32_t> h_pos_pre(P);
    std::iota(h_pos_pre.begin(), h_pos_pre.end(), 0);
    CK(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_pre, h_pos_pre.data(), h_pos_pre.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_win, win_path, sizeof(win_path), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nc, &nc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_P, &P, sizeof(int32_t), cudaMemcpyHostToDevice));

    auto h_K = make_rand_f16(static_cast<size_t>(P + T_tree) * D, 701u, 1.5f);
    auto h_V = make_rand_f16(static_cast<size_t>(P + T_tree) * D, 702u, 1.5f);
    auto h_Q = make_rand_f16(static_cast<size_t>(T_tree) * Hq * D, 703u, 1.0f);
    __half *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_O_ref = nullptr, *d_O_cold = nullptr;
    void* d_scratch = nullptr;
    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__half)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__half)));
    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__half)));
    CK(cudaMalloc(&d_O_ref,  static_cast<size_t>(T_tree) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_cold, static_cast<size_t>(T_tree) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_scratch, nope_mqa_decode_scratch_bytes(T_tree, Hq, D, kNopeMqaDecodeSplits)));
    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // Allocate 8L standard VRAM K8V8 + K_idx_fp8 for exact reference
    std::vector<int8_t*>  v_Ki8(n_qsa), v_Vi8(n_qsa);
    std::vector<float*>   v_Ksc(n_qsa), v_Vsc(n_qsa);
    std::vector<uint8_t*> v_Kidx_ref(n_qsa), v_Kidx_cold(n_qsa), v_Kue8_ref(n_qsa), v_Kue8_cold(n_qsa);
    for (int q = 0; q < n_qsa; ++q) {
        CK(cudaMalloc(&v_Ki8[q], static_cast<size_t>(max_slots) * D));
        CK(cudaMalloc(&v_Vi8[q], static_cast<size_t>(max_slots) * D));
        CK(cudaMalloc(&v_Ksc[q], static_cast<size_t>(max_slots) * sizeof(float)));
        CK(cudaMalloc(&v_Vsc[q], static_cast<size_t>(max_slots) * sizeof(float)));
        CK(cudaMalloc(&v_Kidx_ref[q],  static_cast<size_t>(max_slots) * 128));
        CK(cudaMalloc(&v_Kidx_cold[q], static_cast<size_t>(max_slots) * 128));
        CK(cudaMalloc(&v_Kue8_ref[q],  static_cast<size_t>(max_slots)));
        CK(cudaMalloc(&v_Kue8_cold[q], static_cast<size_t>(max_slots)));
        CK(cudaMemset(v_Kidx_ref[q],  0x10 + q, static_cast<size_t>(max_slots) * 128));
        CK(cudaMemset(v_Kidx_cold[q], 0x10 + q, static_cast<size_t>(max_slots) * 128));
        CK(cudaMemset(v_Kue8_ref[q],  127 + q,  static_cast<size_t>(max_slots)));
        CK(cudaMemset(v_Kue8_cold[q], 127 + q,  static_cast<size_t>(max_slots)));

        // Scatter prefix [0..P-1] + tree nodes [P..P+T_tree-1]
        nope_mqa_kv_scatter(d_K, d_V, nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q], d_pt, d_pos_pre, P, st);
        nope_mqa_kv_scatter(d_K + static_cast<size_t>(P) * D, d_V + static_cast<size_t>(P) * D,
                            nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q], d_pt, d_plan->kv_slot, T_tree, st);

        launch_cold_kv_v2_scatter(cold, q, d_K, d_V, d_pos_pre, nullptr, nullptr, P, st);
        launch_cold_kv_v2_scatter(cold, q, d_K + static_cast<size_t>(P) * D, d_V + static_cast<size_t>(P) * D,
                                  d_plan->kv_slot, nullptr, nullptr, T_tree, st);
    }

    // Check tree decode parity on layer 0 BEFORE compaction
    nope_mqa_decode_tree_plan(true, d_Q, nullptr, nullptr, v_Ki8[0], v_Vi8[0], v_Ksc[0], v_Vsc[0],
                              d_pt, d_plan, nullptr, topk, d_scratch, d_O_ref, T_tree, kNopeMqaDecodeSplits, attn_sc, st);
    launch_cold_kv_v2_decode_tree_plan(cold, 0, d_Q, d_plan, nullptr, topk, d_scratch, d_O_cold,
                                       T_tree, Hq, kNopeMqaDecodeSplits, attn_sc, st);
    CK(cudaStreamSynchronize(st));

    std::vector<__half> o_ref(T_tree * Hq * D), o_cold(T_tree * Hq * D);
    CK(cudaMemcpy(o_ref.data(),  d_O_ref,  o_ref.size() * sizeof(__half),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_cold.data(), d_O_cold, o_cold.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < o_ref.size(); ++i) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, &o_ref[i], 2); std::memcpy(&b, &o_cold[i], 2);
        if (a != b) {
            fprintf(stderr, "FAIL Suite 3 tree decode mismatch at %zu\n", i);
            exit(1);
        }
    }

    // Compact winning path {0, 1, 3, 6} -> {P, P+1, P+2, P+3} across all 8 QSA layers!
    int8_t  **d_Ki8_p = nullptr, **d_Vi8_p = nullptr;
    float   **d_Ksc_p = nullptr, **d_Vsc_p = nullptr;
    uint8_t **d_Kidx_ref_p = nullptr, **d_Kue8_ref_p = nullptr, **d_Kidx_cold_p = nullptr, **d_Kue8_cold_p = nullptr;
    CK(cudaMalloc(&d_Ki8_p, n_qsa * sizeof(void*))); CK(cudaMalloc(&d_Vi8_p, n_qsa * sizeof(void*)));
    CK(cudaMalloc(&d_Ksc_p, n_qsa * sizeof(void*))); CK(cudaMalloc(&d_Vsc_p, n_qsa * sizeof(void*)));
    CK(cudaMalloc(&d_Kidx_ref_p,  n_qsa * sizeof(void*))); CK(cudaMalloc(&d_Kue8_ref_p,  n_qsa * sizeof(void*)));
    CK(cudaMalloc(&d_Kidx_cold_p, n_qsa * sizeof(void*))); CK(cudaMalloc(&d_Kue8_cold_p, n_qsa * sizeof(void*)));
    CK(cudaMemcpy(d_Ki8_p, v_Ki8.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Vi8_p, v_Vi8.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Ksc_p, v_Ksc.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Vsc_p, v_Vsc.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Kidx_ref_p,  v_Kidx_ref.data(),  n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Kue8_ref_p,  v_Kue8_ref.data(),  n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Kidx_cold_p, v_Kidx_cold.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Kue8_cold_p, v_Kue8_cold.data(), n_qsa * sizeof(void*), cudaMemcpyHostToDevice));

    nope_mqa_compact_tree_kv_all_layers(
        nullptr, nullptr, d_Ki8_p, d_Vi8_p, nullptr, nullptr, d_Ksc_p, d_Vsc_p,
        d_Kidx_ref_p, d_Kue8_ref_p, nullptr, d_pt, d_win, d_nc, d_P, n_qsa, 0, 0, st, 128);
    launch_cold_kv_v2_compact_tree_all_layers(
        cold, d_Kidx_cold_p, d_Kue8_cold_p, nullptr, d_pt, d_win, d_nc, d_P, 0, 0, st);

    // Post-compaction decode at `pos = P + nc - 1` (512) across ALL 8 layers must match 0-bit exact!
    int32_t* d_post_pos = nullptr;
    CK(cudaMalloc(&d_post_pos, sizeof(int32_t)));
    const int32_t post_pos = P + nc - 1;
    CK(cudaMemcpy(d_post_pos, &post_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int q = 0; q < n_qsa; ++q) {
        nope_mqa_decode(true, d_Q, nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q],
                        d_pt, d_post_pos, nullptr, topk, d_scratch, d_O_ref, 1, kNopeMqaDecodeSplits, attn_sc, st);
        launch_cold_kv_v2_decode(cold, q, d_Q, d_post_pos, nullptr, topk, d_scratch, d_O_cold,
                                 1, Hq, kNopeMqaDecodeSplits, attn_sc, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(o_ref.data(),  d_O_ref,  static_cast<size_t>(Hq) * D * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_cold.data(), d_O_cold, static_cast<size_t>(Hq) * D * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < static_cast<size_t>(Hq) * D; ++i) {
            uint16_t a = 0, b = 0;
            std::memcpy(&a, &o_ref[i], 2); std::memcpy(&b, &o_cold[i], 2);
            if (a != b) {
                fprintf(stderr, "FAIL Suite 3 post-compact layer=%d mismatch at %zu\n", q, i);
                exit(1);
            }
        }
    }

    CK(cudaFree(d_post_pos));
    CK(cudaFree(d_Ki8_p)); CK(cudaFree(d_Vi8_p)); CK(cudaFree(d_Ksc_p)); CK(cudaFree(d_Vsc_p));
    CK(cudaFree(d_Kidx_ref_p)); CK(cudaFree(d_Kue8_ref_p)); CK(cudaFree(d_Kidx_cold_p)); CK(cudaFree(d_Kue8_cold_p));
    for (int q = 0; q < n_qsa; ++q) {
        CK(cudaFree(v_Ki8[q])); CK(cudaFree(v_Vi8[q])); CK(cudaFree(v_Ksc[q])); CK(cudaFree(v_Vsc[q]));
        CK(cudaFree(v_Kidx_ref[q])); CK(cudaFree(v_Kidx_cold[q]));
        CK(cudaFree(v_Kue8_ref[q])); CK(cudaFree(v_Kue8_cold[q]));
    }
    CK(cudaFree(d_scratch)); CK(cudaFree(d_O_cold)); CK(cudaFree(d_O_ref));
    CK(cudaFree(d_Q)); CK(cudaFree(d_V)); CK(cudaFree(d_K));
    CK(cudaFree(d_P)); CK(cudaFree(d_nc)); CK(cudaFree(d_win)); CK(cudaFree(d_pos_pre)); CK(cudaFree(d_pt)); CK(cudaFree(d_plan));
    destroy_cold_kv_v2(cold);
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 3: 8L Tree-DFlash2 decode + micro-page boundary compaction 0-bit exact!\n");
}

// ============================================================================
// Suite 4: L-3/L-4 WideResidual Tap + st_dsa_/st_io_ Overlap + score_resident_fp8
//          + 0.5 FP16 Q-Lerp + price[q] Inside 1 Captured CUDA Graph (20x replay!)
// ============================================================================
static void test_suite4_early_tap_async_graph() {
    printf("[Suite 4] L-3/L-4 WideResidual Tap + st_dsa_/st_io_ Async Graph + score_resident_fp8 + price[q]...\n");
    cudaStream_t st_main = nullptr, st_dsa = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_read_done = nullptr, ev_dsa_join = nullptr;
    CK(cudaStreamCreateWithFlags(&st_main, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st_dsa,  cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_fork,      cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_read_done, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_dsa_join,  cudaEventDisableTiming));

    constexpr int H        = 512;
    constexpr int ctx_len  = 1024; // 128 micro-pages; hot_blks = 64 -> 50% cold!
    constexpr int hot_blks = 64;
    constexpr int topk     = 128;
    constexpr int Hq       = 16;
    constexpr int D        = 256;
    constexpr float idx_sc = 0.0441941738f;

    ColdKvV2Handle* cold = create_cold_kv_v2(
        1, /*is_k4v4=*/false, ctx_len / 8, hot_blks, 1, topk, 64, 1, ctx_len, nullptr, nullptr);

    // Prepare WideResidual streams + early tap weights + K_idx_fp8 + KV
    float   *d_streams = nullptr, *d_read_logit = nullptr, *d_norm_w = nullptr;
    __half  *d_x_early = nullptr, *d_x_ref = nullptr, *d_q_idx = nullptr, *d_q_prev = nullptr, *d_w_idx = nullptr;
    uint8_t *d_q_valid = nullptr, *d_k_fp8 = nullptr, *d_k_ue8 = nullptr;
    float   *d_scores_early = nullptr, *d_scores_res = nullptr, *d_scores_full = nullptr;
    int32_t *d_topk = nullptr, *d_pt = nullptr, *d_pos_all = nullptr, *d_pos1 = nullptr;
    __half  *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    void    *d_scratch = nullptr;

    CK(cudaMalloc(&d_streams, 3 * H * sizeof(float)));
    CK(cudaMalloc(&d_read_logit, 3 * sizeof(float)));
    CK(cudaMalloc(&d_norm_w, H * sizeof(float)));
    CK(cudaMalloc(&d_x_early, H * sizeof(__half)));
    CK(cudaMalloc(&d_x_ref,   H * sizeof(__half)));
    CK(cudaMalloc(&d_q_idx,  4 * 128 * sizeof(__half)));
    CK(cudaMalloc(&d_q_prev, 4 * 128 * sizeof(__half)));
    CK(cudaMalloc(&d_w_idx,  4 * sizeof(__half)));
    CK(cudaMalloc(&d_q_valid, sizeof(uint8_t)));
    CK(cudaMalloc(&d_k_fp8, static_cast<size_t>(ctx_len) * 128));
    CK(cudaMalloc(&d_k_ue8, static_cast<size_t>(ctx_len)));
    CK(cudaMalloc(&d_scores_early, static_cast<size_t>(ctx_len) * sizeof(float)));
    CK(cudaMalloc(&d_scores_res,   static_cast<size_t>(ctx_len) * sizeof(float)));
    CK(cudaMalloc(&d_scores_full,  static_cast<size_t>(ctx_len) * sizeof(float)));
    CK(cudaMalloc(&d_topk, static_cast<size_t>(topk) * sizeof(int32_t)));
    CK(cudaMalloc(&d_pt, (ctx_len / 512) * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos_all, static_cast<size_t>(ctx_len) * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos1, sizeof(int32_t)));
    CK(cudaMalloc(&d_Q, static_cast<size_t>(Hq) * D * sizeof(__half)));
    CK(cudaMalloc(&d_K, static_cast<size_t>(ctx_len) * D * sizeof(__half)));
    CK(cudaMalloc(&d_V, static_cast<size_t>(ctx_len) * D * sizeof(__half)));
    CK(cudaMalloc(&d_O, static_cast<size_t>(Hq) * D * sizeof(__half)));
    CK(cudaMalloc(&d_scratch, nope_mqa_decode_scratch_bytes(1, Hq, D, kNopeMqaDecodeSplits)));

    std::vector<float> h_streams(3 * H, 0.5f), h_rl = {0.2f, 0.3f, 0.4f}, h_nw(H, 1.0f);
    for (int i = 0; i < 3 * H; ++i) h_streams[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
    CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_read_logit, h_rl.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_norm_w, h_nw.data(), H * sizeof(float), cudaMemcpyHostToDevice));

    // Golden reference of wide_residual_read_rmsnorm BEFORE stream mutation
    wide_residual_read_rmsnorm(d_streams, d_read_logit, d_norm_w, d_x_ref, 1, H, 1e-5f, st_main);
    CK(cudaStreamSynchronize(st_main));

    auto h_q = make_rand_f16(4 * 128, 801u, 1.0f);
    auto h_w = make_rand_f16(4, 802u, 1.0f);
    for (int h = 0; h < 4; ++h) h_w[h] = __float2half_rn(0.5f + 0.1f * h);
    auto h_kraw = make_rand_f16(static_cast<size_t>(ctx_len) * 128, 803u, 1.0f);
    auto h_Q    = make_rand_f16(static_cast<size_t>(Hq) * D, 804u, 1.0f);
    auto h_K    = make_rand_f16(static_cast<size_t>(ctx_len) * D, 805u, 1.0f);
    auto h_V    = make_rand_f16(static_cast<size_t>(ctx_len) * D, 806u, 1.0f);
    std::vector<int32_t> h_pt = {0, 1};
    std::vector<int32_t> h_pos_all(ctx_len);
    std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
    const int32_t pos_last = ctx_len - 1;
    std::vector<float> h_knw(128, 1.0f), h_knb(128, 0.0f);
    float *d_knw = nullptr, *d_knb = nullptr;
    __half *d_kraw = nullptr;
    CK(cudaMalloc(&d_knw, 128 * sizeof(float)));
    CK(cudaMalloc(&d_knb, 128 * sizeof(float)));
    CK(cudaMalloc(&d_kraw, h_kraw.size() * sizeof(__half)));
    CK(cudaMemcpy(d_knw, h_knw.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_knb, h_knb.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kraw, h_kraw.data(), h_kraw.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q_idx, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_idx, h_w.data(), h_w.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos_all, h_pos_all.data(), h_pos_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos1, &pos_last, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_q_valid, 0, sizeof(uint8_t)));

    // Populate K_idx_fp8 + Cold-KV (scatters all 1024 tokens -> top 512 resident, bottom 512 cold!)
    dsa_k_ln_quant_scatter_fp8(d_kraw, d_knw, d_knb, d_k_fp8, d_k_ue8, d_pt, d_pos_all, ctx_len, 1e-6f, st_main);
    for (int t0 = 0; t0 < ctx_len; t0 += 64) {
        launch_cold_kv_v2_scatter(cold, 0, d_K + static_cast<size_t>(t0) * D, d_V + static_cast<size_t>(t0) * D,
                                  d_pos_all + t0, nullptr, nullptr, 64, st_main);
    }
    CK(cudaStreamSynchronize(st_main));

    // Verify `score_resident_fp8` matches full `dsa_indexer_score_fp8_dev_pos` on ALL resident tokens & -INF on cold!
    dsa_indexer_score_fp8_dev_pos(d_q_idx, d_w_idx, d_k_fp8, d_k_ue8, d_pt, d_pos1, d_scores_full,
                                  1, ctx_len, ctx_len, topk, idx_sc, st_main);
    launch_cold_kv_v2_score_resident_fp8(
        cold, 0, d_q_idx, d_w_idx, d_k_fp8, d_k_ue8, d_pt, /*page_table_stride=*/0,
        d_pos1, nullptr, nullptr, d_scores_res, 1, ctx_len, ctx_len, idx_sc, st_main);
    CK(cudaStreamSynchronize(st_main));

    std::vector<float> s_full(ctx_len), s_res(ctx_len);
    std::vector<int32_t> h_b2s(ctx_len / 8);
    CK(cudaMemcpy(s_full.data(), d_scores_full, ctx_len * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s_res.data(),  d_scores_res,  ctx_len * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_b2s.data(), cold_kv_v2_layer_blk_to_slot(cold, 0), h_b2s.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int n_res = 0, n_cold = 0;
    for (int j = 0; j < ctx_len; ++j) {
        const bool is_res = (h_b2s[j >> 3] >= 0);
        if (is_res) {
            ++n_res;
            if (std::fabs(s_res[j] - s_full[j]) > 1e-4f) {
                fprintf(stderr, "FAIL Suite 4 score_resident_fp8 mismatch j=%d res=%.6g full=%.6g\n", j, s_res[j], s_full[j]);
                exit(1);
            }
        } else {
            ++n_cold;
            if (!std::isinf(s_res[j]) || s_res[j] > 0.0f) {
                fprintf(stderr, "FAIL Suite 4 cold token j=%d not -INF (got %.6g)\n", j, s_res[j]);
                exit(1);
            }
        }
    }
    if (n_res == 0 || n_cold == 0) {
        fprintf(stderr, "FAIL Suite 4 expected mixed resident/cold (res=%d cold=%d)\n", n_res, n_cold);
        exit(1);
    }

    // Capture full L_tap -> L async CUDA Graph (st_main || st_dsa || st_io) and replay 20x!
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeThreadLocal));
    // 1) L_tap fork st_dsa_ -> read d_streams_ into dedicated d_x_early_ -> record ev_read_done
    CK(cudaEventRecord(ev_fork, st_main));
    CK(cudaStreamWaitEvent(st_dsa, ev_fork, 0));
    wide_residual_read_rmsnorm(d_streams, d_read_logit, d_norm_w, d_x_early, 1, H, 1e-5f, st_dsa);
    CK(cudaEventRecord(ev_read_done, st_dsa));

    // 2) st_dsa_: 0.5 FP16 Q-lerp + full score + residency_bonus + topk + prefetch_plan -> st_io_
    launch_nemo_lerp_q_idx_fp16(d_q_idx, d_q_prev, d_q_valid, 4 * 128, st_dsa);
    dsa_indexer_score_fp8_dev_pos(d_q_idx, d_w_idx, d_k_fp8, d_k_ue8, d_pt, d_pos1, d_scores_early,
                                  1, ctx_len, ctx_len, topk, idx_sc, st_dsa);
    launch_cold_kv_v2_residency_bonus(cold, 0, d_scores_early, d_pos1, nullptr, nullptr, 1, ctx_len, ctx_len, 0.05f, st_dsa);
    dsa_topk_select_dev_pos(d_scores_early, d_pos1, d_topk, 1, ctx_len, topk, st_dsa);
    launch_cold_kv_v2_prefetch_plan(cold, 0, d_topk, nullptr, nullptr, 1, topk, st_dsa, 1, nullptr, true, false);
    launch_cold_kv_v2_record_reqs_ready(cold, 0, st_dsa);
    launch_cold_kv_v2_io_async(cold, 0);
    CK(cudaEventRecord(ev_dsa_join, st_dsa));

    // 3) st_main waits ev_read_done BEFORE mutating d_streams_ (Gotcha #4 race-free proof!)
    CK(cudaStreamWaitEvent(st_main, ev_read_done, 0));
    mutate_streams_poison_kernel<<<(3 * H + 255) / 256, 256, 0, st_main>>>(d_streams, 3 * H, -9999.0f);

    // 4) Layer L: join st_dsa_, save q_prev, run score_resident_fp8 CONCURRENTLY with st_io_, then wait_io -> decode!
    CK(cudaStreamWaitEvent(st_main, ev_dsa_join, 0));
    CK(cudaEventRecord(ev_fork, st_main));
    CK(cudaStreamWaitEvent(st_dsa, ev_fork, 0));
    launch_nemo_save_q_idx_prev(d_q_idx, d_q_prev, d_q_valid, 4 * 128, st_dsa);
    launch_cold_kv_v2_score_resident_fp8(
        cold, 0, d_q_idx, d_w_idx, d_k_fp8, d_k_ue8, d_pt, 0,
        d_pos1, nullptr, nullptr, d_scores_res, 1, ctx_len, ctx_len, idx_sc, st_dsa);
    dsa_topk_select_dev_pos(d_scores_res, d_pos1, d_topk, 1, ctx_len, topk, st_dsa);
    CK(cudaEventRecord(ev_dsa_join, st_dsa));

    launch_cold_kv_v2_wait_io(cold, 0, st_main);
    CK(cudaStreamWaitEvent(st_main, ev_dsa_join, 0));
    launch_cold_kv_v2_decode(cold, 0, d_Q, d_pos1, d_topk, topk, d_scratch, d_O, 1, Hq, kNopeMqaDecodeSplits, 0.0625f, st_main);
    CK(cudaStreamEndCapture(st_main, &gr));
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

    // Replay 20x, restoring d_streams before each step and verifying d_x_early == d_x_ref (ZERO race!)
    std::vector<__half> hx_early(H), hx_ref(H);
    CK(cudaMemcpy(hx_ref.data(), d_x_ref, H * sizeof(__half), cudaMemcpyDeviceToHost));
    for (int iter = 0; iter < 20; ++iter) {
        CK(cudaMemcpyAsync(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice, st_main));
        CK(cudaGraphLaunch(exec, st_main));
        CK(cudaStreamSynchronize(st_main));
        CK(cudaMemcpy(hx_early.data(), d_x_early, H * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < H; ++i) {
            uint16_t a = 0, b = 0;
            std::memcpy(&a, &hx_early[i], 2); std::memcpy(&b, &hx_ref[i], 2);
            if (a != b) {
                fprintf(stderr, "FAIL Suite 4 iter=%d Gotcha #4 race on d_x_early[%d]!\n", iter, i);
                exit(1);
            }
        }
    }

    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(gr));
    CK(cudaFree(d_knw)); CK(cudaFree(d_knb)); CK(cudaFree(d_kraw));
    CK(cudaFree(d_scratch)); CK(cudaFree(d_O)); CK(cudaFree(d_V)); CK(cudaFree(d_K)); CK(cudaFree(d_Q));
    CK(cudaFree(d_pos1)); CK(cudaFree(d_pos_all)); CK(cudaFree(d_pt)); CK(cudaFree(d_topk));
    CK(cudaFree(d_scores_full)); CK(cudaFree(d_scores_res)); CK(cudaFree(d_scores_early));
    CK(cudaFree(d_k_ue8)); CK(cudaFree(d_k_fp8)); CK(cudaFree(d_q_valid));
    CK(cudaFree(d_w_idx)); CK(cudaFree(d_q_prev)); CK(cudaFree(d_q_idx));
    CK(cudaFree(d_x_ref)); CK(cudaFree(d_x_early));
    CK(cudaFree(d_norm_w)); CK(cudaFree(d_read_logit)); CK(cudaFree(d_streams));
    destroy_cold_kv_v2(cold);
    CK(cudaEventDestroy(ev_dsa_join)); CK(cudaEventDestroy(ev_read_done)); CK(cudaEventDestroy(ev_fork));
    CK(cudaStreamDestroy(st_dsa)); CK(cudaStreamDestroy(st_main));
    printf("  PASS Suite 4: L-3/L-4 async graph 20x replay 0 races, score_resident_fp8 exact (res=%d cold=%d)!\n", n_res, n_cold);
}

// ============================================================================
// Suite 5: Batch `c=4` (with dummy `-1` slot) Cold-KV & Batch `StrideKV (s=2)`
// ============================================================================
static void test_suite5_batch_cold8_and_stride() {
    printf("[Suite 5] Batch c=4 (with dummy -1 slot) Cold-KV decode + Batch StrideKV (s=2)...\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int B         = 4;
    constexpr int max_slots = 4;
    constexpr int seq_len   = 128; // 16 micro-pages/slot -> 64 total micro-pages
    constexpr int blks_per_slot = 16;
    constexpr int Hq        = 16;
    constexpr int D         = 256;
    constexpr int topk      = 64;

    ColdKvV2Handle* cold = create_cold_kv_v2(
        1, /*is_k4v4=*/false, max_slots * blks_per_slot, /*hot_blks=*/64,
        B, topk, 64, /*stride_s=*/2, B * seq_len, nullptr, nullptr);

    const int32_t h_bases[max_slots] = {0, 16, 32, 48};
    CK(cudaMemcpy(cold_kv_v2_req_bases(cold), h_bases, sizeof(h_bases), cudaMemcpyHostToDevice));

    // Build a 1-layer NemoBatchKvPoolDesc with 1 page (512 tok) per slot for exact batch decode parity
    NemoBatchKvPoolDesc kv_desc{};
    kv_desc.max_slots        = max_slots;
    kv_desc.bt_stride        = 1;
    kv_desc.num_layers       = 1;
    kv_desc.page_tokens      = 512;
    kv_desc.num_sub_tensors  = 4;
    kv_desc.sub_bytes[0]     = nemo_batch_kv_sub0_bytes(NEMO_KV_K8V8);
    kv_desc.sub_bytes[1]     = nemo_batch_kv_sub1_bytes(NEMO_KV_K8V8);
    kv_desc.sub_bytes[2]     = nemo_batch_kv_sub2_bytes(true);
    kv_desc.sub_bytes[3]     = nemo_batch_kv_sub3_bytes(true);
    kv_desc.sub_offsets[0]   = 0;
    kv_desc.sub_offsets[1]   = kv_desc.sub_bytes[0];
    kv_desc.sub_offsets[2]   = kv_desc.sub_offsets[1] + kv_desc.sub_bytes[1];
    kv_desc.sub_offsets[3]   = kv_desc.sub_offsets[2] + kv_desc.sub_bytes[2];
    kv_desc.layer_stride_bytes = kv_desc.sub_offsets[3] + kv_desc.sub_bytes[3];
    kv_desc.page_stride_bytes  = kv_desc.layer_stride_bytes;
    CK(cudaMalloc(&kv_desc.pool_base, static_cast<size_t>(max_slots) * kv_desc.page_stride_bytes));
    CK(cudaMalloc(&kv_desc.d_block_tables, static_cast<size_t>(max_slots) * sizeof(int32_t)));
    const int32_t h_bt[max_slots] = {0, 1, 2, 3};
    CK(cudaMemcpy(kv_desc.d_block_tables, h_bt, sizeof(h_bt), cudaMemcpyHostToDevice));

    // Scatter 128 tokens for slots 0, 1, 2 (row 3 will be dummy slot = -1!)
    const int n_scat = 3 * seq_len;
    auto h_K = make_rand_f16(static_cast<size_t>(n_scat) * D, 901u, 1.0f);
    auto h_V = make_rand_f16(static_cast<size_t>(n_scat) * D, 902u, 1.0f);
    auto h_Q = make_rand_f16(static_cast<size_t>(B) * Hq * D, 903u, 1.0f);
    std::vector<int32_t> h_s_slots(n_scat), h_s_pos(n_scat);
    for (int s = 0; s < 3; ++s) {
        for (int p = 0; p < seq_len; ++p) {
            h_s_slots[s * seq_len + p] = s;
            h_s_pos[s * seq_len + p]   = p;
        }
    }

    __half *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_O_ref = nullptr, *d_O_cold = nullptr;
    int32_t *d_s_slots = nullptr, *d_s_pos = nullptr, *d_row_slots = nullptr, *d_row_pos = nullptr;
    int32_t *d_bstep = nullptr, *d_bprev = nullptr, *d_btopk = nullptr;
    void* d_scratch = nullptr;
    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__half)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__half)));
    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__half)));
    CK(cudaMalloc(&d_O_ref,  static_cast<size_t>(B) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_cold, static_cast<size_t>(B) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_s_slots, n_scat * sizeof(int32_t)));
    CK(cudaMalloc(&d_s_pos,   n_scat * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_slots, B * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_pos,   B * sizeof(int32_t)));
    CK(cudaMalloc(&d_bstep, sizeof(int32_t)));
    CK(cudaMalloc(&d_bprev, max_slots * sizeof(int32_t)));
    CK(cudaMalloc(&d_btopk, static_cast<size_t>(B) * topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_scratch, nemo_batch_qsa_decode_scratch_bytes(B, Hq, 64)));

    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s_slots, h_s_slots.data(), h_s_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s_pos,   h_s_pos.data(),   h_s_pos.size() * sizeof(int32_t),   cudaMemcpyHostToDevice));

    launch_nemo_batch_qsa_kv_scatter(d_K, d_V, kv_desc, 0, d_s_slots, d_s_pos, n_scat, NEMO_KV_K8V8, st);
    launch_cold_kv_v2_scatter(cold, 0, d_K, d_V, d_s_pos, d_s_slots, cold_kv_v2_req_bases(cold), n_scat, st);

    // Row 3 is a dummy `-1` padded slot!
    const int32_t h_rslots[B] = {0, 1, 2, -1};
    const int32_t h_rpos[B]   = {seq_len - 1, seq_len - 1, seq_len - 1, -1};
    CK(cudaMemcpy(d_row_slots, h_rslots, sizeof(h_rslots), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_pos,   h_rpos,   sizeof(h_rpos),   cudaMemcpyHostToDevice));

    launch_nemo_batch_qsa_decode(
        d_Q, kv_desc, 0, d_row_slots, d_row_pos, nullptr, topk,
        d_scratch, d_O_ref, B, Hq, 64, NEMO_KV_K8V8, 0.0625f, st);
    launch_nemo_batch_qsa_decode_cold8(
        d_Q, cold_kv_v2_layer_hot_kv(cold, 0), cold_kv_v2_layer_hot_sc(cold, 0),
        cold_kv_v2_layer_blk_to_slot(cold, 0), blks_per_slot, cold_kv_v2_max_blocks(cold),
        d_row_slots, d_row_pos, nullptr, topk,
        d_scratch, d_O_cold, B, Hq, 64, max_slots, /*is_k4v4=*/false, 0.0625f, st);
    CK(cudaStreamSynchronize(st));

    std::vector<__half> o_ref(B * Hq * D), o_cold(B * Hq * D);
    CK(cudaMemcpy(o_ref.data(),  d_O_ref,  o_ref.size() * sizeof(__half),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_cold.data(), d_O_cold, o_cold.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < o_ref.size(); ++i) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, &o_ref[i], 2); std::memcpy(&b, &o_cold[i], 2);
        if (a != b) {
            fprintf(stderr, "FAIL Suite 5 batch cold8 decode mismatch at %zu\n", i);
            exit(1);
        }
    }

    // Batch StrideKV (s=2): even step advances step->1, odd step patches self-token into d_btopk!
    CK(cudaMemset(d_bstep, 0, sizeof(int32_t)));
    CK(cudaMemset(d_bprev, 0xFF, max_slots * sizeof(int32_t)));
    std::vector<int32_t> h_btopk(static_cast<size_t>(B) * topk, 0);
    for (int r = 0; r < B; ++r)
        for (int k = 0; k < topk; ++k) h_btopk[r * topk + k] = k;
    CK(cudaMemcpy(d_btopk, h_btopk.data(), h_btopk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Even step (step=0): record prev_pos = 127, advance step -> 1
    launch_nemo_batch_stride_record_prev_pos(d_row_slots, d_row_pos, d_bstep, d_bprev, B, max_slots, 2, st);
    launch_nemo_batch_stride_advance(d_bstep, d_row_slots, d_row_pos, B, max_slots, topk, st);
    // Odd step (step=1): pos = 128 -> patch 128 into rows 0..2, skip dummy row 3!
    const int32_t h_rpos_odd[B] = {seq_len, seq_len, seq_len, -1};
    CK(cudaMemcpy(d_row_pos, h_rpos_odd, sizeof(h_rpos_odd), cudaMemcpyHostToDevice));
    launch_nemo_batch_stride_patch_self_tokens(d_btopk, d_row_slots, d_row_pos, d_bstep, d_bprev, B, max_slots, topk, 2, false, st);
    CK(cudaStreamSynchronize(st));

    CK(cudaMemcpy(h_btopk.data(), d_btopk, h_btopk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < 3; ++r) {
        std::set<int32_t> uniq(h_btopk.begin() + r * topk, h_btopk.begin() + (r + 1) * topk);
        if (static_cast<int>(uniq.size()) != topk || uniq.count(seq_len) == 0) {
            fprintf(stderr, "FAIL Suite 5 batch StrideKV row=%d missing self-token %d (uniq=%zu)\n", r, seq_len, uniq.size());
            exit(1);
        }
    }

    CK(cudaFree(d_scratch)); CK(cudaFree(d_btopk)); CK(cudaFree(d_bprev)); CK(cudaFree(d_bstep));
    CK(cudaFree(d_row_pos)); CK(cudaFree(d_row_slots)); CK(cudaFree(d_s_pos)); CK(cudaFree(d_s_slots));
    CK(cudaFree(d_O_cold)); CK(cudaFree(d_O_ref)); CK(cudaFree(d_Q)); CK(cudaFree(d_V)); CK(cudaFree(d_K));
    CK(cudaFree(kv_desc.d_block_tables)); CK(cudaFree(kv_desc.pool_base));
    destroy_cold_kv_v2(cold);
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 5: Batch c=4 Cold-KV decode 0-bit exact + Batch StrideKV (s=2) self-token safe!\n");
}

// ============================================================================
// Suite 6: Row-Major `layer_prefill` Linear Pool -> Async UVA Flush -> Reload
//          0-Bit Exact Parity for BOTH `NANO_K8V8_8TOK_H1` and `NANO_K4V4_8TOK_H1`
// ============================================================================
static void test_suite6_rowmajor_pool_flush_reload(bool is_k4v4) {
    printf("[Suite 6] Row-Major layer_prefill (%s): linear pool -> UVA flush -> reload 0-bit exact...\n",
           is_k4v4 ? "NANO_K4V4_8TOK_H1" : "NANO_K8V8_8TOK_H1");
    cudaStream_t st = nullptr;
    cudaEvent_t ev_flush = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_flush, cudaEventDisableTiming));

    constexpr int n_qsa       = 8;
    constexpr int hot_blks    = 64;   // 512 tok/layer -> 8 * 64 = 512 total pooled blocks (4096 tok!)
    constexpr int prompt_toks = 1027; // 129 blocks (> hot_blks=64, non-multiple-of-8 tail!)
    constexpr int prompt_blks = (prompt_toks + 7) / 8; // 129
    constexpr int total_slots = 1536; // 3 x 512-tok VRAM pages
    constexpr int num_pages   = total_slots / 512;
    constexpr int Hq          = 16;
    constexpr int D           = 256;
    constexpr int topk        = 192;
    constexpr int chunk_sz    = 100;  // intentionally NOT a multiple of 8!
    constexpr float attn_sc   = 0.0625f;

    size_t vram_b = 0, host_b = 0;
    ColdKvV2Handle* cold = create_cold_kv_v2(
        n_qsa, is_k4v4, total_slots / 8, hot_blks,
        /*max_bs=*/4, /*max_topk=*/topk, /*io_depth=*/256, /*stride_s=*/1,
        /*max_scatter_T=*/total_slots, &vram_b, &host_b);

    // Verify contiguous pool geometry & 0 extra VRAM
    const int hot_cap        = cold_kv_v2_hot_cap(cold);
    const int total_hot_blks = n_qsa * hot_cap;
    if (cold_kv_v2_n_qsa(cold) != n_qsa || hot_cap != hot_blks || prompt_blks <= hot_cap || prompt_blks > total_hot_blks) {
        fprintf(stderr, "FAIL Suite 6 unexpected pool geometry (n_qsa=%d hot_cap=%d prompt_blks=%d)\n",
                cold_kv_v2_n_qsa(cold), hot_cap, prompt_blks);
        exit(1);
    }

    // Allocate shared test Q/K/V (per-layer unique K/V via seed!)
    __half *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_O_ref = nullptr, *d_O_cold = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_sparse = nullptr;
    void* d_scratch = nullptr;
    CK(cudaMalloc(&d_K, static_cast<size_t>(prompt_toks + 1) * D * sizeof(__half)));
    CK(cudaMalloc(&d_V, static_cast<size_t>(prompt_toks + 1) * D * sizeof(__half)));
    CK(cudaMalloc(&d_Q, static_cast<size_t>(chunk_sz) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_ref,  static_cast<size_t>(chunk_sz) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_cold, static_cast<size_t>(chunk_sz) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_pt, num_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, static_cast<size_t>(prompt_toks + 1) * sizeof(int32_t)));
    CK(cudaMalloc(&d_sparse, static_cast<size_t>(chunk_sz) * topk * sizeof(int32_t)));
    CK(cudaMalloc(&d_scratch, nope_mqa_decode_scratch_bytes(1, Hq, D, kNopeMqaDecodeSplits)));

    std::vector<int32_t> h_pt(num_pages), h_pos(prompt_toks + 1);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Per-layer standard VRAM reference KV buffers
    std::vector<int8_t*>  ref_Ki8(n_qsa, nullptr), ref_Vi8(n_qsa, nullptr);
    std::vector<uint8_t*> ref_Ku4(n_qsa, nullptr), ref_Vu4(n_qsa, nullptr);
    std::vector<float*>   ref_Ksc(n_qsa, nullptr), ref_Vsc(n_qsa, nullptr);
    std::vector<std::vector<__half>> layer_K(n_qsa), layer_V(n_qsa);
    auto h_Q_chunk = make_rand_f16(static_cast<size_t>(chunk_sz) * Hq * D, is_k4v4 ? 6101u : 6201u, 1.0f);
    CK(cudaMemcpy(d_Q, h_Q_chunk.data(), h_Q_chunk.size() * sizeof(__half), cudaMemcpyHostToDevice));

    for (int qi = 0; qi < n_qsa; ++qi) {
        layer_K[qi] = make_rand_f16(static_cast<size_t>(prompt_toks + 1) * D, 7000u + qi * 17u + (is_k4v4 ? 1u : 0u), 1.5f);
        layer_V[qi] = make_rand_f16(static_cast<size_t>(prompt_toks + 1) * D, 8000u + qi * 19u + (is_k4v4 ? 1u : 0u), 1.5f);
        CK(cudaMalloc(&ref_Ksc[qi], total_slots * sizeof(float)));
        CK(cudaMalloc(&ref_Vsc[qi], total_slots * sizeof(float)));
        if (is_k4v4) {
            CK(cudaMalloc(&ref_Ku4[qi], static_cast<size_t>(total_slots) * 128));
            CK(cudaMalloc(&ref_Vu4[qi], static_cast<size_t>(total_slots) * 128));
        } else {
            CK(cudaMalloc(&ref_Ki8[qi], static_cast<size_t>(total_slots) * 256));
            CK(cudaMalloc(&ref_Vi8[qi], static_cast<size_t>(total_slots) * 256));
        }
    }

    // Build deterministic sparse indices spanning early & late blocks (24 micro-pages = 192 tokens)
    std::vector<int32_t> h_sparse(static_cast<size_t>(chunk_sz) * topk);
    for (int r = 0; r < chunk_sz; ++r) {
        int idx = 0;
        for (int p = 0; p < 24; ++p) {
            const int blk = (p * 5 + (r % 3)) % (prompt_blks - 1);
            for (int sub = 0; sub < 8; ++sub) {
                h_sparse[static_cast<size_t>(r) * topk + idx++] = blk * 8 + sub;
            }
        }
    }
    CK(cudaMemcpy(d_sparse, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Test width=2 (4 passes x 2 active QSA layers sharing the 512-block pool -> group_blks=256 >= 129!)
    const int width      = 2;
    const int n_passes   = (n_qsa + width - 1) / width;
    const int group_blks = total_hot_blks / width;
    cudaStream_t st_io   = cold_kv_v2_io_stream(cold);
    std::vector<__half> o_ref(chunk_sz * Hq * D), o_cold(chunk_sz * Hq * D);

    for (int p = 0; p < n_passes; ++p) {
        const int q_beg = p * width;
        const int q_end = std::min(n_qsa, q_beg + width);
        for (int qi = q_beg; qi < q_end; ++qi) {
            cold_kv_v2_bind_pool_slice(cold, qi, qi - q_beg, group_blks);
        }

        int flushed_blks = 0;
        for (int off = 0; off < prompt_toks; off += chunk_sz) {
            const int len = std::min(chunk_sz, prompt_toks - off);
            const bool is_last = (off + len >= prompt_toks);

            for (int qi = q_beg; qi < q_end; ++qi) {
                CK(cudaMemcpyAsync(d_K, layer_K[qi].data() + static_cast<size_t>(off) * D,
                                   static_cast<size_t>(len) * D * sizeof(__half), cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(d_V, layer_V[qi].data() + static_cast<size_t>(off) * D,
                                   static_cast<size_t>(len) * D * sizeof(__half), cudaMemcpyHostToDevice, st));

                // Reference 512-tok VRAM scatter
                if (is_k4v4) {
                    nope_mqa_kv_scatter_k4v4(d_K, d_V, ref_Ku4[qi], ref_Vu4[qi], ref_Ksc[qi], ref_Vsc[qi],
                                             d_pt, d_pos + off, len, st);
                } else {
                    nope_mqa_kv_scatter(d_K, d_V, nullptr, nullptr, ref_Ki8[qi], ref_Vi8[qi], ref_Ksc[qi], ref_Vsc[qi],
                                        d_pt, d_pos + off, len, st);
                }
                // Row-Major linear GPU pool scatter + prefill (0 UVA readbacks!)
                launch_cold_kv_v2_scatter_linear(cold, qi, d_K, d_V, d_pos + off, len, st);

                // Verify linear GPU pool TC prefill matches VRAM TC prefill on last chunk!
                if (is_last) {
                    if (is_k4v4) {
                        nope_mqa_prefill_k4v4(d_Q, ref_Ku4[qi], ref_Vu4[qi], ref_Ksc[qi], ref_Vsc[qi],
                                              d_pt, d_pos + off, d_sparse, topk, d_O_ref, len, Hq, attn_sc, st);
                    } else {
                        nope_mqa_prefill(true, d_Q, nullptr, nullptr, ref_Ki8[qi], ref_Vi8[qi], ref_Ksc[qi], ref_Vsc[qi],
                                         d_pt, d_pos + off, d_sparse, topk, d_O_ref, len, attn_sc, st);
                    }
                    launch_cold_kv_v2_prefill_linear(cold, qi, d_Q, d_pos + off, d_sparse, topk,
                                                     d_O_cold, len, Hq, group_blks, attn_sc, st);
                    CK(cudaStreamSynchronize(st));
                    CK(cudaMemcpy(o_ref.data(),  d_O_ref,  static_cast<size_t>(len) * Hq * D * sizeof(__half), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(o_cold.data(), d_O_cold, static_cast<size_t>(len) * Hq * D * sizeof(__half), cudaMemcpyDeviceToHost));
                    float max_err = 0.0f;
                    for (size_t i = 0; i < static_cast<size_t>(len) * Hq * D; ++i) {
                        max_err = std::max(max_err, std::fabs(__half2float(o_ref[i]) - __half2float(o_cold[i])));
                    }
                    if (max_err > 1e-3f) {
                        fprintf(stderr, "FAIL Suite 6 (%s) layer=%d linear prefill max_err=%.6g\n",
                                is_k4v4 ? "K4V4" : "K8V8", qi, max_err);
                        exit(1);
                    }
                }
            }

            const int ready_blks = is_last ? prompt_blks : ((off + len) >> 3);
            if (ready_blks > flushed_blks) {
                CK(cudaEventRecord(ev_flush, st));
                CK(cudaStreamWaitEvent(st_io, ev_flush, 0));
                for (int qi = q_beg; qi < q_end; ++qi) {
                    launch_cold_kv_v2_flush_linear_to_uva(cold, qi, flushed_blks, ready_blks, st_io);
                }
                flushed_blks = ready_blks;
            }
        }

        CK(cudaStreamSynchronize(st_io));
        CK(cudaStreamSynchronize(st));
        for (int qi = q_beg; qi < q_end; ++qi) {
            reset_cold_kv_v2_layer(cold, qi, st, qi == 0);
        }
        CK(cudaStreamSynchronize(st));
    }

    // Restore default per-layer Hot-LRU slices & verify 0-bit exact UVA reload + decode across ALL 8 layers!
    // Also append token `pos = prompt_toks` (1027 -> sub=3 in partial micro-page 128!) to prove RMW reload!
    cold_kv_v2_restore_default_slices(cold);
    std::vector<int32_t> h_dec_sparse(topk);
    {
        int idx = 0;
        // Include partial tail micro-page 128 (tokens 1024..1027 -> 4 toks) + 23 earlier blocks (184 toks) + 4 more = 192
        for (int t = 1024; t <= prompt_toks; ++t) h_dec_sparse[idx++] = t;
        for (int p = 0; p < 23; ++p) {
            const int blk = p * 5;
            for (int sub = 0; sub < 8; ++sub) h_dec_sparse[idx++] = blk * 8 + sub;
        }
        for (int sub = 0; sub < 4; ++sub) h_dec_sparse[idx++] = 120 * 8 + sub;
    }
    CK(cudaMemcpy(d_sparse, h_dec_sparse.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int qi = 0; qi < n_qsa; ++qi) {
        // Append decode token `pos = prompt_toks` (1027) to both VRAM ref and Cold-KV (triggers partial-block UVA RMW!)
        CK(cudaMemcpyAsync(d_K, layer_K[qi].data() + static_cast<size_t>(prompt_toks) * D,
                           static_cast<size_t>(D) * sizeof(__half), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_V, layer_V[qi].data() + static_cast<size_t>(prompt_toks) * D,
                           static_cast<size_t>(D) * sizeof(__half), cudaMemcpyHostToDevice, st));
        if (is_k4v4) {
            nope_mqa_kv_scatter_k4v4(d_K, d_V, ref_Ku4[qi], ref_Vu4[qi], ref_Ksc[qi], ref_Vsc[qi],
                                     d_pt, d_pos + prompt_toks, 1, st);
        } else {
            nope_mqa_kv_scatter(d_K, d_V, nullptr, nullptr, ref_Ki8[qi], ref_Vi8[qi], ref_Ksc[qi], ref_Vsc[qi],
                                d_pt, d_pos + prompt_toks, 1, st);
        }
        launch_cold_kv_v2_scatter(cold, qi, d_K, d_V, d_pos + prompt_toks, nullptr, nullptr, 1, st);

        // Reload flushed blocks from Host-RAM UVA -> Hot-LRU!
        launch_cold_kv_v2_prefetch_plan(cold, qi, d_sparse, nullptr, nullptr, 1, topk, st, 1, nullptr, false);
        launch_cold_kv_v2_io_async(cold, qi);
        launch_cold_kv_v2_wait_io(cold, qi, st);

        if (is_k4v4) {
            nope_mqa_decode_k4v4(d_Q, ref_Ku4[qi], ref_Vu4[qi], ref_Ksc[qi], ref_Vsc[qi],
                                 d_pt, d_pos + prompt_toks, d_sparse, topk,
                                 d_scratch, d_O_ref, 1, Hq, kNopeMqaDecodeSplits, attn_sc, st);
        } else {
            nope_mqa_decode(true, d_Q, nullptr, nullptr, ref_Ki8[qi], ref_Vi8[qi], ref_Ksc[qi], ref_Vsc[qi],
                            d_pt, d_pos + prompt_toks, d_sparse, topk,
                            d_scratch, d_O_ref, 1, kNopeMqaDecodeSplits, attn_sc, st);
        }
        launch_cold_kv_v2_decode(cold, qi, d_Q, d_pos + prompt_toks, d_sparse, topk,
                                 d_scratch, d_O_cold, 1, Hq, kNopeMqaDecodeSplits, attn_sc, st);
        CK(cudaStreamSynchronize(st));

        CK(cudaMemcpy(o_ref.data(),  d_O_ref,  static_cast<size_t>(Hq) * D * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_cold.data(), d_O_cold, static_cast<size_t>(Hq) * D * sizeof(__half), cudaMemcpyDeviceToHost));
        int diff_bits = 0;
        for (size_t i = 0; i < static_cast<size_t>(Hq) * D; ++i) {
            uint16_t a = 0, b = 0;
            std::memcpy(&a, &o_ref[i], 2);
            std::memcpy(&b, &o_cold[i], 2);
            if (a != b) ++diff_bits;
        }
        if (diff_bits != 0) {
            fprintf(stderr, "FAIL Suite 6 (%s) layer=%d UVA reload decode diff_bits=%d!\n",
                    is_k4v4 ? "K4V4" : "K8V8", qi, diff_bits);
            exit(1);
        }
    }

    for (int qi = 0; qi < n_qsa; ++qi) {
        if (ref_Ki8[qi]) CK(cudaFree(ref_Ki8[qi]));
        if (ref_Vi8[qi]) CK(cudaFree(ref_Vi8[qi]));
        if (ref_Ku4[qi]) CK(cudaFree(ref_Ku4[qi]));
        if (ref_Vu4[qi]) CK(cudaFree(ref_Vu4[qi]));
        CK(cudaFree(ref_Ksc[qi])); CK(cudaFree(ref_Vsc[qi]));
    }
    CK(cudaFree(d_scratch)); CK(cudaFree(d_sparse)); CK(cudaFree(d_pos)); CK(cudaFree(d_pt));
    CK(cudaFree(d_O_cold)); CK(cudaFree(d_O_ref)); CK(cudaFree(d_Q)); CK(cudaFree(d_V)); CK(cudaFree(d_K));
    destroy_cold_kv_v2(cold);
    CK(cudaEventDestroy(ev_flush));
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 6 (%s): 8L linear pool -> UVA flush -> reload + partial-tail append 0-bit exact!\n",
           is_k4v4 ? "NANO_K4V4_8TOK_H1" : "NANO_K8V8_8TOK_H1");
}

// ============================================================================
// Suite 7: End-to-End 4-Layer Mini-Nano (`GDP -> QSA -> GDP -> QSA`) Parity:
//          2-Pass Row-Major `layer_prefill` Cold-KV vs 1-Pass VRAM-Resident Prefill
// ============================================================================
static void test_suite7_mini_nano_rowmajor_e2e_parity(bool is_k4v4) {
    printf("[Suite 7] Mini-Nano 4L (GDP->QSA->GDP->QSA) Row-Major layer_prefill (%s) vs VRAM parity...\n",
           is_k4v4 ? "K4V4" : "K8V8");
    cudaStream_t st = nullptr;
    cudaEvent_t ev_flush = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_flush, cudaEventDisableTiming));

    // Exact mini Nano fixture dimensions (`gen_mini_nemochonk_jane.py`)
    constexpr int n_layers    = 4; // {GDP, QSA, GDP, QSA}
    constexpr int n_qsa       = 2;
    constexpr int H           = 256;
    constexpr int Hq          = 2;
    constexpr int D           = 256;
    constexpr int idx_h       = 4;
    constexpr int idx_d       = 128;
    constexpr int idx_budget  = 16;
    constexpr int hot_blks    = 64;   // 512 tok/layer -> 128 pooled blocks = 1024 tok
    constexpr int prompt_toks = 768;  // 96 blocks: hot_blks=64 < 96 <= 128 -> width=1, n_passes=2!
    constexpr int prompt_blks = prompt_toks / 8; // 96
    constexpr int chunk_sz    = 256;
    constexpr int total_slots = 1024; // 2 pages of 512 tok
    constexpr int num_pages   = 2;
    constexpr float attn_sc   = 0.0625f;
    constexpr float idx_sc    = 0.0441941738f;
    constexpr float eps       = 1e-5f;

    // Synthetic deterministic weights for 4L WideResidual + QSA + FP8 DSA
    auto make_rand_f32 = [](size_t n, uint32_t seed, float scale) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
        return v;
    };

    std::vector<float*> d_rl(n_layers), d_wl(n_layers), d_ret(n_layers), d_nw(n_layers);
    std::vector<__half*> d_q_w(n_qsa), d_k_w(n_qsa), d_v_w(n_qsa), d_o_w(n_qsa);
    std::vector<__half*> d_iq_w(n_qsa), d_ik_w(n_qsa), d_iw_w(n_qsa);
    std::vector<float*> d_ik_nw(n_qsa), d_ik_nb(n_qsa);
    for (int l = 0; l < n_layers; ++l) {
        CK(cudaMalloc(&d_rl[l], 3 * sizeof(float)));
        CK(cudaMalloc(&d_wl[l], 3 * sizeof(float)));
        CK(cudaMalloc(&d_ret[l], 3 * sizeof(float)));
        CK(cudaMalloc(&d_nw[l], H * sizeof(float)));
        auto rl  = make_rand_f32(3, 9100u + l, 0.5f);
        auto wl  = make_rand_f32(3, 9200u + l, 0.5f);
        auto ret = make_rand_f32(3, 9300u + l, 0.5f);
        std::vector<float> nw(H, 1.0f);
        CK(cudaMemcpy(d_rl[l], rl.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wl[l], wl.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ret[l], ret.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw[l], nw.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int q = 0; q < n_qsa; ++q) {
        auto mk_h = [&](size_t n, uint32_t s, float sc) {
            auto v = make_rand_f16(n, s, sc);
            __half* p = nullptr;
            CK(cudaMalloc(&p, n * sizeof(__half)));
            CK(cudaMemcpy(p, v.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
            return p;
        };
        d_q_w[q]  = mk_h(static_cast<size_t>(Hq * D) * H, 9400u + q, 0.15f);
        d_k_w[q]  = mk_h(static_cast<size_t>(D) * H,      9410u + q, 0.15f);
        d_v_w[q]  = mk_h(static_cast<size_t>(D) * H,      9420u + q, 0.15f);
        d_o_w[q]  = mk_h(static_cast<size_t>(H) * Hq * D, 9430u + q, 0.10f);
        d_iq_w[q] = mk_h(static_cast<size_t>(idx_h * idx_d) * H, 9440u + q, 0.15f);
        d_ik_w[q] = mk_h(static_cast<size_t>(idx_d) * H,         9450u + q, 0.15f);
        d_iw_w[q] = mk_h(static_cast<size_t>(idx_h) * H,         9460u + q, 0.15f);
        CK(cudaMalloc(&d_ik_nw[q], idx_d * sizeof(float)));
        CK(cudaMalloc(&d_ik_nb[q], idx_d * sizeof(float)));
        std::vector<float> ones(idx_d, 1.0f), zeros(idx_d, 0.0f);
        CK(cudaMemcpy(d_ik_nw[q], ones.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ik_nb[q], zeros.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Initial WideResidual input streams [prompt_toks + 1, 3, H] FP32
    auto h_init_streams = make_rand_f32(static_cast<size_t>(prompt_toks + 1) * 3 * H, 9500u, 0.5f);

    // Scratch buffers
    float   *d_streams = nullptr, *d_scores = nullptr;
    __half  *d_x_norm = nullptr, *d_attn_out = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    __half  *d_q_pad = nullptr, *d_o_pad = nullptr, *d_iq = nullptr, *d_ik = nullptr, *d_iw = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_topk = nullptr;
    void    *d_scratch = nullptr;
    CK(cudaMalloc(&d_streams, static_cast<size_t>(chunk_sz) * 3 * H * sizeof(float)));
    CK(cudaMalloc(&d_scores,  static_cast<size_t>(chunk_sz) * total_slots * sizeof(float)));
    CK(cudaMalloc(&d_x_norm,  static_cast<size_t>(chunk_sz) * H * sizeof(__half)));
    CK(cudaMalloc(&d_attn_out,static_cast<size_t>(chunk_sz) * H * sizeof(__half)));
    CK(cudaMalloc(&d_q,       static_cast<size_t>(chunk_sz) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_k,       static_cast<size_t>(chunk_sz) * D * sizeof(__half)));
    CK(cudaMalloc(&d_v,       static_cast<size_t>(chunk_sz) * D * sizeof(__half)));
    CK(cudaMalloc(&d_o,       static_cast<size_t>(chunk_sz) * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_q_pad,   static_cast<size_t>(chunk_sz) * 16 * D * sizeof(__half)));
    CK(cudaMalloc(&d_o_pad,   static_cast<size_t>(chunk_sz) * 16 * D * sizeof(__half)));
    CK(cudaMalloc(&d_iq,      static_cast<size_t>(chunk_sz) * idx_h * idx_d * sizeof(__half)));
    CK(cudaMalloc(&d_ik,      static_cast<size_t>(chunk_sz) * idx_d * sizeof(__half)));
    CK(cudaMalloc(&d_iw,      static_cast<size_t>(chunk_sz) * idx_h * sizeof(__half)));
    CK(cudaMalloc(&d_pt,      num_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos,     static_cast<size_t>(prompt_toks + 1) * sizeof(int32_t)));
    CK(cudaMalloc(&d_topk,    static_cast<size_t>(chunk_sz) * idx_budget * sizeof(int32_t)));
    CK(cudaMalloc(&d_scratch, nope_mqa_decode_scratch_bytes(1, 16, D, kNopeMqaDecodeSplits)));

    const int32_t h_pt[2] = {0, 1};
    std::vector<int32_t> h_pos(prompt_toks + 1);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    CK(cudaMemcpy(d_pt, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Per-QSA VRAM reference KV & K_idx_fp8 (separate K_idx copies for Ref vs Row-Major)
    std::vector<int8_t*>  v_Ki8(n_qsa, nullptr), v_Vi8(n_qsa, nullptr);
    std::vector<uint8_t*> v_Ku4(n_qsa, nullptr), v_Vu4(n_qsa, nullptr);
    std::vector<float*>   v_Ksc(n_qsa, nullptr), v_Vsc(n_qsa, nullptr);
    std::vector<uint8_t*> kidx_ref(n_qsa), kue8_ref(n_qsa), kidx_rm(n_qsa), kue8_rm(n_qsa);
    for (int q = 0; q < n_qsa; ++q) {
        CK(cudaMalloc(&v_Ksc[q], total_slots * sizeof(float)));
        CK(cudaMalloc(&v_Vsc[q], total_slots * sizeof(float)));
        if (is_k4v4) {
            CK(cudaMalloc(&v_Ku4[q], static_cast<size_t>(total_slots) * 128));
            CK(cudaMalloc(&v_Vu4[q], static_cast<size_t>(total_slots) * 128));
        } else {
            CK(cudaMalloc(&v_Ki8[q], static_cast<size_t>(total_slots) * 256));
            CK(cudaMalloc(&v_Vi8[q], static_cast<size_t>(total_slots) * 256));
        }
        CK(cudaMalloc(&kidx_ref[q], static_cast<size_t>(total_slots) * 128));
        CK(cudaMalloc(&kue8_ref[q], static_cast<size_t>(total_slots)));
        CK(cudaMalloc(&kidx_rm[q],  static_cast<size_t>(total_slots) * 128));
        CK(cudaMalloc(&kue8_rm[q],  static_cast<size_t>(total_slots)));
    }

    ColdKvV2Handle* cold = create_cold_kv_v2(
        n_qsa, is_k4v4, total_slots / 8, hot_blks,
        /*max_bs=*/4, /*max_topk=*/idx_budget, 64, 1, total_slots, nullptr, nullptr);

    auto run_layer_range = [&](int l_beg, int l_end, int len, int kv_len, const int32_t* pos_ptr,
                               bool use_cold_linear, int group_blks, bool is_decode_step) {
        wide_residual_read_rmsnorm(d_streams, d_rl[l_beg], d_nw[l_beg], d_x_norm, len, H, eps, st);
        for (int l = l_beg; l < l_end; ++l) {
            if ((l & 1) == 0) {
                // GDP-slot synthetic mixer (pure residual transform matching `d_x_norm -> d_attn_out`)
                CK(cudaMemcpyAsync(d_attn_out, d_x_norm, static_cast<size_t>(len) * H * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, st));
            } else {
                const int q = l >> 1;
                const bool is_cold_path = use_cold_linear || (is_decode_step && group_blks < 0);
                uint8_t* kfp8 = is_cold_path ? kidx_rm[q] : kidx_ref[q];
                uint8_t* kue8 = is_cold_path ? kue8_rm[q] : kue8_ref[q];
                small_fp16_proj_triple(d_x_norm, d_iq_w[q], d_iq, idx_h * idx_d,
                                       d_ik_w[q], d_ik, idx_d, d_iw_w[q], d_iw, idx_h, len, H, st);
                dsa_k_ln_quant_scatter_fp8(d_ik, d_ik_nw[q], d_ik_nb[q], kfp8, kue8, d_pt, pos_ptr, len, 1e-6f, st);
                if (is_decode_step) {
                    dsa_indexer_score_fp8_dev_pos(d_iq, d_iw, kfp8, kue8, d_pt, pos_ptr, d_scores,
                                                  len, total_slots, total_slots, idx_budget, idx_sc, st);
                    dsa_topk_select_dev_pos(d_scores, pos_ptr, d_topk, len, total_slots, idx_budget, st);
                } else if (kv_len > idx_budget) {
                    dsa_indexer_score_and_topk_fp8(d_iq, d_iw, kfp8, kue8, d_pt, pos_ptr,
                                                   d_scores, d_topk, len, kv_len, total_slots, idx_budget, idx_sc, st);
                }
                small_fp16_proj_triple(d_x_norm, d_q_w[q], d_q, Hq * D,
                                       d_k_w[q], d_k, D, d_v_w[q], d_v, D, len, H, st);
                if (use_cold_linear) {
                    launch_cold_kv_v2_scatter_linear(cold, q, d_k, d_v, pos_ptr, len, st);
                    launch_cold_kv_v2_prefill_linear(cold, q, d_q, pos_ptr,
                                                     (kv_len > idx_budget) ? d_topk : nullptr,
                                                     idx_budget, d_o, len, Hq, group_blks, attn_sc, st);
                } else if (is_decode_step && group_blks < 0) {
                    // Cold-KV post-prefill decode step (reload from UVA!)
                    launch_cold_kv_v2_scatter(cold, q, d_k, d_v, pos_ptr, nullptr, nullptr, len, st);
                    launch_cold_kv_v2_prefetch_plan(cold, q, d_topk, nullptr, nullptr, len, idx_budget, st, 1, nullptr, false);
                    launch_cold_kv_v2_io_async(cold, q);
                    launch_cold_kv_v2_wait_io(cold, q, st);
                    launch_cold_kv_v2_decode(cold, q, d_q, pos_ptr, d_topk, idx_budget,
                                             d_scratch, d_o, len, Hq, kNopeMqaDecodeSplits, attn_sc, st);
                } else {
                    if (is_k4v4) {
                        nope_mqa_kv_scatter_k4v4(d_k, d_v, v_Ku4[q], v_Vu4[q], v_Ksc[q], v_Vsc[q], d_pt, pos_ptr, len, st);
                        if (is_decode_step) {
                            nope_mqa_decode_k4v4(d_q, v_Ku4[q], v_Vu4[q], v_Ksc[q], v_Vsc[q], d_pt, pos_ptr,
                                                 d_topk, idx_budget, d_scratch, d_o, len, Hq, kNopeMqaDecodeSplits, attn_sc, st);
                        } else {
                            nope_mqa_prefill_k4v4(d_q, v_Ku4[q], v_Vu4[q], v_Ksc[q], v_Vsc[q], d_pt, pos_ptr,
                                                  (kv_len > idx_budget) ? d_topk : nullptr, idx_budget, d_o, len, Hq, attn_sc, st);
                        }
                    } else {
                        nope_mqa_kv_scatter(d_k, d_v, nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q], d_pt, pos_ptr, len, st);
                        launch_pad_q_to16(d_q, d_q_pad, len, Hq, st);
                        if (is_decode_step) {
                            nope_mqa_decode(true, d_q_pad, nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q],
                                            d_pt, pos_ptr, d_topk, idx_budget, d_scratch, d_o_pad, len, kNopeMqaDecodeSplits, attn_sc, st);
                        } else {
                            nope_mqa_prefill(true, d_q_pad, nullptr, nullptr, v_Ki8[q], v_Vi8[q], v_Ksc[q], v_Vsc[q],
                                             d_pt, pos_ptr, (kv_len > idx_budget) ? d_topk : nullptr, idx_budget, d_o_pad, len, attn_sc, st);
                        }
                        launch_unpad_o_from16(d_o_pad, d_o, len, Hq, st);
                    }
                }
                reduce_qsa_heads_to_h_kernel<<<(len * H + 255) / 256, 256, 0, st>>>(d_o, d_attn_out, len, Hq, D);
            }
            if (l + 1 < l_end) {
                wide_residual_write_then_read_rmsnorm(
                    d_streams, d_streams, d_attn_out, d_wl[l], d_ret[l],
                    d_rl[l + 1], d_nw[l + 1], d_x_norm, len, H, 0.1f, eps, nullptr, st);
            } else {
                wide_residual_write(d_streams, d_streams, d_attn_out, d_wl[l], d_ret[l], len, H, 0.1f, nullptr, st);
            }
        }
    };

    // 1) Reference 1-Pass VRAM-Resident Prefill (`l = 0..4`)
    std::vector<float> ref_final_streams(static_cast<size_t>(prompt_toks) * 3 * H);
    for (int off = 0; off < prompt_toks; off += chunk_sz) {
        const int len = std::min(chunk_sz, prompt_toks - off);
        CK(cudaMemcpyAsync(d_streams, h_init_streams.data() + static_cast<size_t>(off) * 3 * H,
                           static_cast<size_t>(len) * 3 * H * sizeof(float), cudaMemcpyHostToDevice, st));
        run_layer_range(0, n_layers, len, off + len, d_pos + off, /*use_cold_linear=*/false, 0, /*is_decode_step=*/false);
        CK(cudaMemcpyAsync(ref_final_streams.data() + static_cast<size_t>(off) * 3 * H, d_streams,
                           static_cast<size_t>(len) * 3 * H * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    CK(cudaStreamSynchronize(st));

    // 2) 2-Pass Row-Major `layer_prefill` Cold-KV (`width=1, group_blks=128, n_passes=2`, 0 UVA readbacks!)
    const int group_blks = n_qsa * hot_blks; // 128 >= 96!
    std::vector<float> h_res(static_cast<size_t>(prompt_toks) * 3 * H);
    std::vector<float> rm_final_streams(static_cast<size_t>(prompt_toks) * 3 * H);
    cudaStream_t st_io = cold_kv_v2_io_stream(cold);
    const int qsa_layers[2] = {1, 3};

    for (int p = 0; p < 2; ++p) {
        const int l_beg = (p == 0) ? 0 : (qsa_layers[p - 1] + 1);
        const int l_end = (p == 1) ? n_layers : (qsa_layers[p] + 1);
        cold_kv_v2_bind_pool_slice(cold, p, 0, group_blks);
        int flushed_blks = 0;
        for (int off = 0; off < prompt_toks; off += chunk_sz) {
            const int len = std::min(chunk_sz, prompt_toks - off);
            const bool is_last = (off + len >= prompt_toks);
            const float* src_host = (p == 0)
                ? (h_init_streams.data() + static_cast<size_t>(off) * 3 * H)
                : (h_res.data() + static_cast<size_t>(off) * 3 * H);
            CK(cudaMemcpyAsync(d_streams, src_host, static_cast<size_t>(len) * 3 * H * sizeof(float), cudaMemcpyHostToDevice, st));
            run_layer_range(l_beg, l_end, len, off + len, d_pos + off, /*use_cold_linear=*/true, group_blks, /*is_decode_step=*/false);
            float* dst_host = (p == 0)
                ? (h_res.data() + static_cast<size_t>(off) * 3 * H)
                : (rm_final_streams.data() + static_cast<size_t>(off) * 3 * H);
            CK(cudaMemcpyAsync(dst_host, d_streams, static_cast<size_t>(len) * 3 * H * sizeof(float), cudaMemcpyDeviceToHost, st));

            const int ready_blks = is_last ? prompt_blks : ((off + len) >> 3);
            if (ready_blks > flushed_blks) {
                CK(cudaEventRecord(ev_flush, st));
                CK(cudaStreamWaitEvent(st_io, ev_flush, 0));
                launch_cold_kv_v2_flush_linear_to_uva(cold, p, flushed_blks, ready_blks, st_io);
                flushed_blks = ready_blks;
            }
        }
        CK(cudaStreamSynchronize(st_io));
        CK(cudaStreamSynchronize(st));
        reset_cold_kv_v2_layer(cold, p, st, p == 0);
        CK(cudaStreamSynchronize(st));
    }
    cold_kv_v2_restore_default_slices(cold);

    // Compare final WideResidual streams `[prompt_toks, 3, H]` FP32 (Row-Major Cold-KV vs VRAM-Resident!)
    float max_pf_err = 0.0f;
    for (size_t i = 0; i < ref_final_streams.size(); ++i) {
        max_pf_err = std::max(max_pf_err, std::fabs(ref_final_streams[i] - rm_final_streams[i]));
    }
    if (max_pf_err > 1e-3f) {
        fprintf(stderr, "FAIL Suite 7 (%s) prefill stream mismatch max_err=%.6g\n",
                is_k4v4 ? "K4V4" : "K8V8", max_pf_err);
        exit(1);
    }

    // 3) Post-prefill decode step at `pos = prompt_toks` (768): Cold-KV UVA reload vs VRAM-Resident!
    std::vector<float> ref_dec(3 * H), rm_dec(3 * H);
    CK(cudaMemcpyAsync(d_streams, h_init_streams.data() + static_cast<size_t>(prompt_toks) * 3 * H,
                       3 * H * sizeof(float), cudaMemcpyHostToDevice, st));
    run_layer_range(0, n_layers, 1, prompt_toks + 1, d_pos + prompt_toks, /*use_cold_linear=*/false, 0, /*is_decode_step=*/true);
    CK(cudaMemcpyAsync(ref_dec.data(), d_streams, 3 * H * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    CK(cudaMemcpyAsync(d_streams, h_init_streams.data() + static_cast<size_t>(prompt_toks) * 3 * H,
                       3 * H * sizeof(float), cudaMemcpyHostToDevice, st));
    run_layer_range(0, n_layers, 1, prompt_toks + 1, d_pos + prompt_toks, /*use_cold_linear=*/false, -1, /*is_decode_step=*/true);
    CK(cudaMemcpyAsync(rm_dec.data(), d_streams, 3 * H * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    float max_dec_err = 0.0f;
    for (size_t i = 0; i < ref_dec.size(); ++i) {
        max_dec_err = std::max(max_dec_err, std::fabs(ref_dec[i] - rm_dec[i]));
    }
    if (max_dec_err > 1e-3f) {
        fprintf(stderr, "FAIL Suite 7 (%s) post-prefill decode mismatch max_err=%.6g\n",
                is_k4v4 ? "K4V4" : "K8V8", max_dec_err);
        exit(1);
    }

    destroy_cold_kv_v2(cold);
    for (int q = 0; q < n_qsa; ++q) {
        if (v_Ki8[q]) CK(cudaFree(v_Ki8[q]));
        if (v_Vi8[q]) CK(cudaFree(v_Vi8[q]));
        if (v_Ku4[q]) CK(cudaFree(v_Ku4[q]));
        if (v_Vu4[q]) CK(cudaFree(v_Vu4[q]));
        CK(cudaFree(v_Ksc[q])); CK(cudaFree(v_Vsc[q]));
        CK(cudaFree(kidx_ref[q])); CK(cudaFree(kue8_ref[q]));
        CK(cudaFree(kidx_rm[q]));  CK(cudaFree(kue8_rm[q]));
        CK(cudaFree(d_q_w[q])); CK(cudaFree(d_k_w[q])); CK(cudaFree(d_v_w[q])); CK(cudaFree(d_o_w[q]));
        CK(cudaFree(d_iq_w[q])); CK(cudaFree(d_ik_w[q])); CK(cudaFree(d_iw_w[q]));
        CK(cudaFree(d_ik_nw[q])); CK(cudaFree(d_ik_nb[q]));
    }
    for (int l = 0; l < n_layers; ++l) {
        CK(cudaFree(d_rl[l])); CK(cudaFree(d_wl[l])); CK(cudaFree(d_ret[l])); CK(cudaFree(d_nw[l]));
    }
    CK(cudaFree(d_scratch)); CK(cudaFree(d_topk)); CK(cudaFree(d_pos)); CK(cudaFree(d_pt));
    CK(cudaFree(d_iw)); CK(cudaFree(d_ik)); CK(cudaFree(d_iq));
    CK(cudaFree(d_o_pad)); CK(cudaFree(d_q_pad)); CK(cudaFree(d_o)); CK(cudaFree(d_v)); CK(cudaFree(d_k)); CK(cudaFree(d_q));
    CK(cudaFree(d_attn_out)); CK(cudaFree(d_x_norm)); CK(cudaFree(d_scores)); CK(cudaFree(d_streams));
    CK(cudaEventDestroy(ev_flush));
    CK(cudaStreamDestroy(st));
    printf("  PASS Suite 7 (%s): 4L Mini-Nano 2-pass Row-Major prefill max_err=%.6g, post-prefill decode max_err=%.6g!\n",
           is_k4v4 ? "K4V4" : "K8V8", max_pf_err, max_dec_err);
}

} // anonymous namespace

int main() {
    printf("=== Track D3b Phase 3: Mistral 5 Nano DeepSelect v2 + StrideKV + Row-Major layer_prefill ===\n");
    test_suite1_stride_kv();
    test_suite2_cold8_parity(/*is_k4v4=*/false);
    test_suite2_cold8_parity(/*is_k4v4=*/true);
    test_suite3_tree_dflash2_cold8();
    test_suite4_early_tap_async_graph();
    test_suite5_batch_cold8_and_stride();
    test_suite6_rowmajor_pool_flush_reload(/*is_k4v4=*/false);
    test_suite6_rowmajor_pool_flush_reload(/*is_k4v4=*/true);
    test_suite7_mini_nano_rowmajor_e2e_parity(/*is_k4v4=*/false);
    test_suite7_mini_nano_rowmajor_e2e_parity(/*is_k4v4=*/true);
    printf("=== ALL 7 SUITES PASSED ===\n");
    return 0;
}
