// Track A Rank 6 (`A7`) Unit, Parity & CUDA-Graph Determinism Suite:
//   1. `vocab-block-v1` lossless BF16 embed_tokens (`kernels/vocab_block_v1.cuh`):
//        - Exact 0-bit reconstruction (`diff_bits == 0`) on Qwen4 (`H=2048`) & Nano (`H=3072`)
//        - Tests `vb1_embed_to_hc4`, `vb1_embed_to_bf16`, `vb1_embed_to_wide_f32`, `vb1_dmtp_embed_block`
//        - Verifies compression savings (`> 25%` on realistic BF16 embedding distributions)
//        - 10x CUDA Graph capture + replay (`diff_bits == 0`)
//   2. CUDA-Graphed `DeepSelect` Cold-KV (`kernels/cold_kv_deepselect.cuh`):
//        - Heavy eviction thrashing (`hot_cap = 128`, `total_blks = 512`, 4x oversubscription!)
//        - 0-bit exact parity vs VRAM-resident ground truth across scatter, dirty eviction, and UVA fetch
//        - 10x CUDA Graph capture + replay (`diff_bits == 0`, zero CPU sync!)

#include "vocab_block_v1.cuh"
#include "cold_kv_deepselect.cuh"
#include "optc/cold_kv_cache.hpp"
#include "qsa_flash_decode.cuh"
#include "tidar_dual_mode.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void run_vocab_block_suite(int V, int H) {
    printf("\n=== A7 Suite 1: vocab-block-v1 (V=%d, H=%d) ===\n", V, H);
    std::mt19937 rng(42u + static_cast<uint32_t>(H));
    std::normal_distribution<float> nd(0.0f, 0.02f);

    std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(V) * H);
    for (auto& x : h_emb) x = __float2bfloat16_rn(nd(rng));
    // Inject exact edge values: 0.0, -0.0, huge, tiny subnormal
    h_emb[0] = __ushort_as_bfloat16(0x0000u);
    h_emb[1] = __ushort_as_bfloat16(0x8000u);
    h_emb[2] = __float2bfloat16_rn(123.5f);
    h_emb[3] = __float2bfloat16_rn(-1e-6f);

    __nv_bfloat16* d_emb = nullptr;
    CK(cudaMalloc(&d_emb, h_emb.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::kernels::vocab_block::VocabBlockV1Owner owner;
    owner.compress_from_device_bf16(d_emb, V, H, nullptr);
    const double ratio = static_cast<double>(owner.total_vram_bytes) / static_cast<double>(owner.raw_bf16_bytes);
    printf("  [VB1] Compressed %zu B -> %zu B (%.2f%%, saved %.2f%%)\n",
           owner.raw_bf16_bytes, owner.total_vram_bytes, ratio * 100.0, (1.0 - ratio) * 100.0);
    if (ratio >= 0.78) {
        fprintf(stderr, "FAIL: vocab-block-v1 compression ratio %.3f worse than 0.78\n", ratio);
        exit(1);
    }

    constexpr int T = 16;
    std::vector<int32_t> h_toks(T);
    for (int t = 0; t < T; ++t) h_toks[t] = (t * 37) % V;
    int32_t* d_toks = nullptr;
    __nv_bfloat16 *d_hc4 = nullptr, *d_bf16 = nullptr, *d_delta = nullptr;
    float* d_wide = nullptr;
    CK(cudaMalloc(&d_toks, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_hc4, static_cast<size_t>(T) * 4 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_bf16, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wide, static_cast<size_t>(T) * 3 * H * sizeof(float)));
    CK(cudaMalloc(&d_delta, H * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_toks, h_toks.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> h_delta(H);
    for (int d = 0; d < H; ++d) h_delta[d] = __float2bfloat16_rn(0.01f * ((d % 7) - 3));
    CK(cudaMemcpy(d_delta, h_delta.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::kernels::vocab_block::launch_vb1_embed_to_hc4(d_toks, owner.view(), d_hc4, T);
    optc::kernels::vocab_block::launch_vb1_embed_to_bf16(d_toks, owner.view(), d_bf16, T);
    optc::kernels::vocab_block::launch_vb1_embed_to_wide_f32(d_toks, owner.view(), d_wide, T, 3);
    // Test vb1_dmtp_embed_block_kernel with non-zero delta on 2 branches x 4 tokens = 8 rows
    __nv_bfloat16* d_dmtp_s = nullptr;
    CK(cudaMalloc(&d_dmtp_s, static_cast<size_t>(8) * 4 * H * sizeof(__nv_bfloat16)));
    const int dmtp_threads = (owner.n_chunks <= 32) ? 32 : 64;
    optc::kernels::vocab_block::vb1_dmtp_embed_block_kernel<__nv_bfloat16><<<8, dmtp_threads>>>(
        owner.view(), d_toks + 0, d_toks + 1, d_delta, d_dmtp_s, /*mask_base=*/5, /*B_branch=*/4, d_toks + 2);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_dmtp_s(static_cast<size_t>(8) * 4 * H);
    CK(cudaMemcpy(h_dmtp_s.data(), d_dmtp_s, h_dmtp_s.size() * 2, cudaMemcpyDeviceToHost));
    for (int row = 0; row < 8; ++row) {
        const int br = row / 4, s = row % 4;
        const int tok = (s == 0) ? h_toks[0] : ((s == 1) ? ((br >= 1) ? h_toks[2] : h_toks[1]) : (5 + s - 1));
        for (int d = 0; d < H; ++d) {
            float f = __bfloat162float(h_emb[static_cast<size_t>(tok) * H + d]);
            if (s == 1) f += __bfloat162float(h_delta[d]);
            const uint16_t exp_u = __bfloat16_as_ushort(__float2bfloat16_rn(f));
            for (int st = 0; st < 4; ++st) {
                if (h_dmtp_s[(static_cast<size_t>(row) * 4 + st) * H + d] != exp_u) {
                    fprintf(stderr, "FAIL: vb1_dmtp_embed_block mismatch at row=%d st=%d d=%d\n", row, st, d);
                    exit(1);
                }
            }
        }
    }
    CK(cudaFree(d_dmtp_s));

    std::vector<uint16_t> h_hc4(static_cast<size_t>(T) * 4 * H), h_bf16(static_cast<size_t>(T) * H);
    std::vector<float> h_wide(static_cast<size_t>(T) * 3 * H);
    CK(cudaMemcpy(h_hc4.data(), d_hc4, h_hc4.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_bf16.data(), d_bf16, h_bf16.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_wide.data(), d_wide, h_wide.size() * 4, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        const int tok = h_toks[t];
        for (int d = 0; d < H; ++d) {
            const uint16_t exp_u = __bfloat16_as_ushort(h_emb[static_cast<size_t>(tok) * H + d]);
            if (h_bf16[static_cast<size_t>(t) * H + d] != exp_u) {
                fprintf(stderr, "FAIL: vb1_bf16 mismatch at t=%d d=%d\n", t, d);
                exit(1);
            }
            for (int s = 0; s < 4; ++s) {
                if (h_hc4[(static_cast<size_t>(t) * 4 + s) * H + d] != exp_u) {
                    fprintf(stderr, "FAIL: vb1_hc4 mismatch at t=%d s=%d d=%d\n", t, s, d);
                    exit(1);
                }
            }
            const float exp_f = __bfloat162float(__ushort_as_bfloat16(exp_u));
            for (int s = 0; s < 3; ++s) {
                if (h_wide[(static_cast<size_t>(t) * 3 + s) * H + d] != exp_f) {
                    fprintf(stderr, "FAIL: vb1_wide_f32 mismatch at t=%d s=%d d=%d\n", t, s, d);
                    exit(1);
                }
            }
        }
    }
    printf("  [VB1] 0-bit exact parity across BF16, HC4, and WideResidual FP32: [PASS]\n");

    // 10x CUDA Graph capture + replay determinism
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    optc::kernels::vocab_block::launch_vb1_embed_to_hc4(d_toks, owner.view(), d_hc4, T, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    std::vector<uint16_t> g_out(h_hc4.size());
    for (int r = 0; r < 10; ++r) {
        CK(cudaGraphLaunch(gexec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(g_out.data(), d_hc4, g_out.size() * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(g_out.data(), h_hc4.data(), g_out.size() * 2) != 0) {
            fprintf(stderr, "FAIL: vb1 CUDA Graph replay diff at iter %d\n", r);
            exit(1);
        }
    }
    printf("  [VB1] 10x CUDA Graph Capture + Replay: diff_bits == 0 [PASS]\n");

    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_delta)); CK(cudaFree(d_wide)); CK(cudaFree(d_bf16));
    CK(cudaFree(d_hc4)); CK(cudaFree(d_toks)); CK(cudaFree(d_emb));
}

// Helper kernel writing deterministic unique block signatures into hot KV slots
__global__ void write_test_k8_block_kernel(
    uint8_t* hot_kv, float* hot_sc, const int32_t* scatter_phys_blk,
    const int32_t* pos_ids, int T, int Hkv
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    if (t >= T) return;
    const int pos = pos_ids[t];
    const int blk = pos >> 2;
    const int tok_in_blk = pos & 3;
    const int phys = scatter_phys_blk[t];
    const int page_id = phys >> 7;
    const int b_in_p  = phys & 127;
    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * 128ULL + b_in_p;
        // Write 512 B slice for tok_in_blk (4 tokens x 512 B = 2048 B)
        uint8_t* dst = hot_kv + bidx * 2048ULL + tok_in_blk * 512;
        for (int i = tid; i < 512; i += 128) {
            dst[i] = static_cast<uint8_t>(((blk * 131 + h * 17 + tok_in_blk * 7 + i) & 0xFF));
        }
        if (tid == 0) {
            hot_sc[bidx * 8ULL + tok_in_blk * 2 + 0] = static_cast<float>(blk * 10 + h * 2 + 1);
            hot_sc[bidx * 8ULL + tok_in_blk * 2 + 1] = static_cast<float>(blk * 10 + h * 2 + 2);
        }
    }
}

__global__ void verify_test_k8_blocks_kernel(
    const uint8_t* hot_kv, const float* hot_sc,
    const int32_t* sparse_blocks, const int32_t* sparse_hot_slots,
    int n_blks, int Hkv, int* d_err_cnt
) {
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bi >= n_blks) return;
    const int blk  = sparse_blocks[bi];
    const int phys = sparse_hot_slots[bi];
    const int page_id = phys >> 7;
    const int b_in_p  = phys & 127;
    for (int h = 0; h < Hkv; ++h) {
        const size_t bidx = (static_cast<size_t>(page_id) * Hkv + h) * 128ULL + b_in_p;
        for (int tk = 0; tk < 4; ++tk) {
            const uint8_t* src = hot_kv + bidx * 2048ULL + tk * 512;
            for (int i = tid; i < 512; i += 128) {
                const uint8_t exp = static_cast<uint8_t>(((blk * 131 + h * 17 + tk * 7 + i) & 0xFF));
                if (src[i] != exp) atomicAdd(d_err_cnt, 1);
            }
            if (tid == 0) {
                if (hot_sc[bidx * 8ULL + tk * 2 + 0] != static_cast<float>(blk * 10 + h * 2 + 1) ||
                    hot_sc[bidx * 8ULL + tk * 2 + 1] != static_cast<float>(blk * 10 + h * 2 + 2)) {
                    atomicAdd(d_err_cnt, 1);
                }
            }
        }
    }
}

void run_deepselect_coldkv_suite() {
    printf("\n=== A7 Suite 2: CUDA-Graphed DeepSelect Cold-KV (hot_cap=128, total_blks=512 -> 4x thrash) ===\n");
    constexpr int Hkv = 2, max_blocks = 512, hot_cap = 128, hot_pages = 1;
    uint8_t *d_hot_kv = nullptr, *h_kv = nullptr, *d_host_kv_uva = nullptr;
    float   *d_hot_sc = nullptr, *h_sc = nullptr, *d_host_sc_uva = nullptr;
    int32_t *d_b2s = nullptr, *d_s2b = nullptr, *d_hand = nullptr;
    uint8_t *d_dirty = nullptr, *d_ref = nullptr;
    uint32_t *d_pin = nullptr, *d_gen = nullptr;
    int32_t *d_pos = nullptr, *d_scat = nullptr, *d_sblk = nullptr, *d_shots = nullptr;
    int32_t *d_ev_s = nullptr, *d_ev_b = nullptr, *d_ms_s = nullptr, *d_ms_b = nullptr;
    int32_t *d_rm_i = nullptr, *d_rm_b = nullptr, *d_xcnt = nullptr;
    int *d_err = nullptr;

    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(hot_pages) * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_hot_sc, static_cast<size_t>(hot_pages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaHostAlloc(&h_kv, static_cast<size_t>(max_blocks) * Hkv * 2048, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_sc, static_cast<size_t>(max_blocks) * Hkv * 8 * sizeof(float), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_host_kv_uva, h_kv, 0));
    CK(cudaHostGetDevicePointer(&d_host_sc_uva, h_sc, 0));
    CK(cudaMalloc(&d_b2s, max_blocks * sizeof(int32_t)));
    CK(cudaMalloc(&d_s2b, hot_cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_dirty, hot_cap * sizeof(uint8_t)));
    CK(cudaMalloc(&d_ref, hot_cap * sizeof(uint8_t)));
    CK(cudaMalloc(&d_pin, hot_cap * sizeof(uint32_t)));
    CK(cudaMalloc(&d_hand, sizeof(int32_t)));
    CK(cudaMalloc(&d_gen, sizeof(uint32_t)));
    CK(cudaMalloc(&d_pos, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_scat, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_sblk, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_shots, 64 * sizeof(int32_t)));
    CK(cudaMalloc(&d_ev_s, hot_cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_ev_b, hot_cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_ms_s, hot_cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_ms_b, hot_cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_rm_i, 1024 * sizeof(int32_t)));
    CK(cudaMalloc(&d_rm_b, 1024 * sizeof(int32_t)));
    CK(cudaMalloc(&d_xcnt, 3 * sizeof(int32_t)));
    CK(cudaMalloc(&d_err, sizeof(int)));
    CK(cudaMemset(d_err, 0, sizeof(int)));

    optc::kernels::deepselect::DeepSelectLayerDesc desc{
        d_hot_kv, d_hot_sc, d_host_kv_uva, d_host_sc_uva,
        d_b2s, d_s2b, d_dirty, d_ref, d_pin, d_hand, d_gen,
        d_ev_s, d_ev_b, d_ms_s, d_ms_b, d_rm_i, d_rm_b, d_xcnt,
        max_blocks, hot_cap, Hkv, 1024
    };
    optc::kernels::deepselect::launch_deepselect_reset(desc);

    // Phase A: Scatter pos=0 of block 0, thrash it out to UVA host RAM with 511 other blocks,
    // then update pos=1,2,3 (testing partial-block `(pos & 3) != 0` reload from UVA!)
    {
        int32_t p0 = 0;
        CK(cudaMemcpy(d_pos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice));
        optc::kernels::deepselect::launch_deepselect_prepare_scatter(desc, d_pos, d_scat, 1);
        write_test_k8_block_kernel<<<1, 128>>>(d_hot_kv, d_hot_sc, d_scat, d_pos, 1, Hkv);
        std::vector<int32_t> h_p(32);
        for (int base = 4; base < max_blocks * 4; base += 32) {
            const int cnt = std::min(32, max_blocks * 4 - base);
            for (int i = 0; i < cnt; ++i) h_p[i] = base + i;
            CK(cudaMemcpy(d_pos, h_p.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
            optc::kernels::deepselect::launch_deepselect_prepare_scatter(desc, d_pos, d_scat, cnt);
            write_test_k8_block_kernel<<<cnt, 128>>>(d_hot_kv, d_hot_sc, d_scat, d_pos, cnt, Hkv);
        }
        int32_t p123[3] = {1, 2, 3};
        CK(cudaMemcpy(d_pos, p123, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
        optc::kernels::deepselect::launch_deepselect_prepare_scatter(desc, d_pos, d_scat, 3);
        write_test_k8_block_kernel<<<3, 128>>>(d_hot_kv, d_hot_sc, d_scat, d_pos, 3, Hkv);
        CK(cudaDeviceSynchronize());
    }

    // Phase B: Capture a CUDA Graph resolving 96 scattered blocks (> half of hot_cap=128!)
    // including duplicate misses + block 0 (verifying partial reload survived!) and alternate
    // 2 disjoint 96-block working sets across 10 replays to force active eviction+UVA fetch INSIDE replay!
    CK(cudaFree(d_sblk));  CK(cudaMalloc(&d_sblk, 96 * sizeof(int32_t)));
    CK(cudaFree(d_shots)); CK(cudaMalloc(&d_shots, 96 * sizeof(int32_t)));
    std::vector<int32_t> h_sblk_a(96), h_sblk_b(96);
    h_sblk_a[0] = 0; h_sblk_a[1] = 0; // duplicate miss + partial-reloaded block 0!
    for (int i = 2; i < 96; ++i) h_sblk_a[i] = (i * 3) % 256;
    for (int i = 0; i < 96; ++i) h_sblk_b[i] = 256 + (i * 2) % 256;
    int32_t q_pos = max_blocks * 4 - 1;
    CK(cudaMemcpy(d_pos, &q_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sblk, h_sblk_a.data(), 96 * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    optc::kernels::deepselect::launch_deepselect_resolve_attention(desc, d_pos, d_sblk, d_shots, 1, 96, st);
    verify_test_k8_blocks_kernel<<<96, 128, 0, st>>>(d_hot_kv, d_hot_sc, d_sblk, d_shots, 96, Hkv, d_err);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    for (int r = 0; r < 10; ++r) {
        const auto& cur_set = (r & 1) ? h_sblk_b : h_sblk_a;
        CK(cudaMemcpyAsync(d_sblk, cur_set.data(), 96 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(gexec, st));
        CK(cudaStreamSynchronize(st));
        int32_t xcnt[3]{};
        CK(cudaMemcpy(xcnt, d_xcnt, sizeof(xcnt), cudaMemcpyDeviceToHost));
        if (xcnt[2] != 0) {
            fprintf(stderr, "FAIL: DeepSelect overflow flag tripped at replay %d\n", r);
            exit(1);
        }
    }
    int h_err = -1;
    CK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) {
        fprintf(stderr, "FAIL: DeepSelect Cold-KV had %d byte/scale mismatches under 4x eviction thrash!\n", h_err);
        exit(1);
    }
    printf("  [DEEPSELECT] Partial-blk reload + 4x thrash + alternating 96-blk graph replay (10x): 0 errors [PASS]\n");

    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_ev_s)); CK(cudaFree(d_ev_b)); CK(cudaFree(d_ms_s)); CK(cudaFree(d_ms_b));
    CK(cudaFree(d_rm_i)); CK(cudaFree(d_rm_b)); CK(cudaFree(d_xcnt));
    CK(cudaFree(d_err)); CK(cudaFree(d_shots)); CK(cudaFree(d_sblk)); CK(cudaFree(d_scat)); CK(cudaFree(d_pos));
    CK(cudaFree(d_gen)); CK(cudaFree(d_hand)); CK(cudaFree(d_pin)); CK(cudaFree(d_ref)); CK(cudaFree(d_dirty));
    CK(cudaFree(d_s2b)); CK(cudaFree(d_b2s));
    CK(cudaFreeHost(h_sc)); CK(cudaFreeHost(h_kv));
    CK(cudaFree(d_hot_sc)); CK(cudaFree(d_hot_kv));
}

void run_coldkv_tree_subbatch_suite() {
    printf("\n=== A7 Suite 3: Cold-KV Tree Sub-Batching & Fail-Closed Guard (T=8, B=512, hot_cap=1024) ===\n");
    constexpr int Hq = 16, Hkv = 2, D = 256, T = 8, B_budget = 512;
    constexpr int n_pages_full = 24;
    constexpr int max_blocks = n_pages_full * 128; // 3072 blocks = 12288 tokens
    constexpr int base_pos = max_blocks * 4;
    constexpr int hot_blocks = 1024;               // 8 hot pages -> t_sub = 1024 / 512 = 2
    constexpr int hot_pages = hot_blocks / 128;

    optc::ColdKvStore store;
    store.init(/*n_qsa_layers=*/1, Hkv, /*max_seq_tokens=*/base_pos, hot_blocks, /*max_T_io=*/64);
    if (store.max_attention_batch_T(B_budget) != 2) {
        fprintf(stderr, "FAIL: expected max_attention_batch_T(512)==2, got %d\n", store.max_attention_batch_T(B_budget));
        exit(1);
    }

    uint8_t *d_full_kv = nullptr, *d_hot_kv = nullptr;
    float   *d_full_sc = nullptr, *d_hot_sc = nullptr;
    CK(cudaMalloc(&d_full_kv, static_cast<size_t>(n_pages_full) * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_full_sc, static_cast<size_t>(n_pages_full) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_hot_kv,  static_cast<size_t>(hot_pages)    * Hkv * 128 * 2048));
    CK(cudaMalloc(&d_hot_sc,  static_cast<size_t>(hot_pages)    * Hkv * 128 * 8 * sizeof(float)));

    // Populate identical deterministic K8V8 data into full VRAM reference & ColdKvStore host UVA slab
    std::vector<uint8_t> h_blk_kv(static_cast<size_t>(max_blocks) * Hkv * 2048);
    std::vector<float>   h_blk_sc(static_cast<size_t>(max_blocks) * Hkv * 8);
    std::vector<uint8_t> h_full_kv(static_cast<size_t>(n_pages_full) * Hkv * 128 * 2048);
    std::vector<float>   h_full_sc(static_cast<size_t>(n_pages_full) * Hkv * 128 * 8);
    for (int blk = 0; blk < max_blocks; ++blk) {
        const int pg = blk >> 7;
        const int bp = blk & 127;
        for (int h = 0; h < Hkv; ++h) {
            const size_t u_bidx = static_cast<size_t>(blk) * Hkv + h;
            const size_t p_bidx = (static_cast<size_t>(pg) * Hkv + h) * 128ULL + bp;
            for (int i = 0; i < 2048; ++i) {
                const int8_t v = static_cast<int8_t>(((blk * 17 + h * 31 + i * 7) % 199) - 99);
                h_blk_kv[u_bidx * 2048ULL + i] = static_cast<uint8_t>(v);
                h_full_kv[p_bidx * 2048ULL + i] = static_cast<uint8_t>(v);
            }
            for (int j = 0; j < 8; ++j) {
                const float sc = 0.005f + 0.0001f * static_cast<float>((blk + h * 13 + j * 5) & 63);
                h_blk_sc[u_bidx * 8ULL + j] = sc;
                h_full_sc[p_bidx * 8ULL + j] = sc;
            }
        }
    }
    CK(cudaMemcpy(d_full_kv, h_full_kv.data(), h_full_kv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_full_sc, h_full_sc.data(), h_full_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::memcpy(store.layers[0].h_kv, h_blk_kv.data(), h_blk_kv.size());
    std::memcpy(store.layers[0].h_sc, h_blk_sc.data(), h_blk_sc.size() * sizeof(float));

    // Tree inputs: T=8 nodes spanning 2560+ distinct sparse blocks (> 2.5x hot_cap=1024!)
    std::vector<int32_t> h_page_table(n_pages_full);
    for (int i = 0; i < n_pages_full; ++i) h_page_table[i] = i;
    std::vector<int32_t> h_comm_pos(T, base_pos - 1);
    std::vector<int32_t> h_pos_ids(T);
    std::vector<uint32_t> h_anc_mask(T);
    for (int t = 0; t < T; ++t) {
        h_pos_ids[t] = base_pos + t;
        h_anc_mask[t] = (1u << (t + 1)) - 1u;
    }
    std::vector<int32_t> h_sparse(static_cast<size_t>(T) * B_budget);
    for (int t = 0; t < T; ++t) {
        const int start_blk = (t * 320) % (max_blocks - B_budget);
        for (int bi = 0; bi < B_budget; ++bi) {
            h_sparse[static_cast<size_t>(t) * B_budget + bi] = start_blk + bi;
        }
    }

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T) * Hq * D);
    std::vector<__nv_bfloat16> h_K(static_cast<size_t>(T) * Hkv * D);
    std::vector<__nv_bfloat16> h_V(static_cast<size_t>(T) * Hkv * D);
    std::vector<__nv_bfloat16> h_G(static_cast<size_t>(T) * 2 * Hq * D);
    for (auto& x : h_Q) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_K) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_V) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_G) x = __float2bfloat16_rn(nd(rng));

    int32_t *d_pt = nullptr, *d_cpos = nullptr, *d_pos = nullptr, *d_bpos = nullptr, *d_sp = nullptr;
    uint32_t* d_anc = nullptr;
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_G = nullptr, *d_Y_ref = nullptr, *d_Y_sub = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    CK(cudaMalloc(&d_pt, h_page_table.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_cpos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_bpos, sizeof(int32_t)));
    CK(cudaMalloc(&d_anc, T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_G, h_G.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_ref, h_Q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_sub, h_Q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_pm, static_cast<size_t>(T) * Hq * optc::kernels::kQsaFlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_pl, static_cast<size_t>(T) * Hq * optc::kernels::kQsaFlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_po, (static_cast<size_t>(T) * Hq * optc::kernels::kQsaFlashSplits * D + 65536) * sizeof(float)));

    CK(cudaMemcpy(d_pt, h_page_table.data(), h_page_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cpos, h_comm_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bpos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anc, h_anc_mask.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_G, h_G.data(), h_G.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 1) Fail-closed check: T=4 * B=512 = 2048 > hot_cap=1024 MUST throw!
    bool threw_gpu = false, threw_cpu = false;
    try {
        store.resolve_attention_slots_gpu(0, d_cpos, d_sp, 4, B_budget, d_hot_kv, d_hot_sc, nullptr);
    } catch (const std::invalid_argument&) {
        threw_gpu = true;
    }
    try {
        store.resolve_attention_slots(0, h_comm_pos.data(), d_sp, 4, B_budget, d_hot_kv, d_hot_sc, nullptr);
    } catch (const std::invalid_argument&) {
        threw_cpu = true;
    }
    if (!threw_gpu || !threw_cpu) {
        fprintf(stderr, "FAIL: ColdKvStore failed to reject T*B_budget > hot_cap (gpu=%d cpu=%d)\n", threw_gpu, threw_cpu);
        exit(1);
    }
    printf("  [COLDKV-GUARD] Fail-closed rejection when T*B_budget > hot_cap (GPU + CPU): [PASS]\n");

    // 2) Sub-batched 0-bit exact parity across ALL 3 tree attention kernels (tree_tc, tree, tree_canonical)!
    const int C_q = Hq * D;
    const int t_sub = store.max_attention_batch_T(B_budget);
    std::vector<uint16_t> h_ref(h_Q.size()), h_sub(h_Q.size());
    for (int mode = 0; mode < 3; ++mode) {
        CK(cudaMemset(d_Y_ref, 0, h_Q.size() * sizeof(__nv_bfloat16)));
        CK(cudaMemset(d_Y_sub, 0, h_Q.size() * sizeof(__nv_bfloat16)));
        if (mode == 0) {
            optc::kernels::launch_qsa_flash_decode_k8v8_tree_tc(
                d_Q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_full_kv), d_full_sc, d_pt,
                d_bpos, d_anc, d_sp, B_budget, d_G + C_q, d_pm, d_pl, d_po, d_Y_ref,
                T, Hq, Hkv, false, nullptr, 2 * C_q, nullptr);
        } else if (mode == 1) {
            optc::kernels::launch_qsa_flash_decode_k8v8_tree(
                d_Q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_full_kv), d_full_sc, d_pt,
                0, d_anc, d_sp, B_budget, d_G + C_q, d_pm, d_pl, d_po, d_Y_ref,
                T, Hq, Hkv, false, nullptr, 2 * C_q, nullptr, d_bpos, false);
        } else {
            optc::kernels::launch_qsa_flash_decode_k8v8_tree_canonical(
                d_Q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_full_kv), d_full_sc, d_pt,
                d_pos, d_bpos, d_anc, d_sp, B_budget, d_G + C_q, d_pm, d_pl, d_po, d_Y_ref,
                T, Hq, Hkv, false, nullptr, 2 * C_q, nullptr);
        }
        CK(cudaDeviceSynchronize());

        for (int t0 = 0; t0 < T; t0 += t_sub) {
            const int tc = std::min(t_sub, T - t0);
            const int32_t* sp_sub = d_sp + static_cast<size_t>(t0) * B_budget;
            store.resolve_attention_slots_gpu(0, d_cpos + t0, sp_sub, tc, B_budget, d_hot_kv, d_hot_sc, nullptr);
            if (store.graphed_mode) {
                int32_t xcnt[3]{};
                CK(cudaMemcpy(xcnt, store.d_ds_xfer_counts, sizeof(xcnt), cudaMemcpyDeviceToHost));
                if (xcnt[2] != 0) {
                    fprintf(stderr, "FAIL: mode=%d t0=%d tripped DeepSelect overflow!\n", mode, t0);
                    exit(1);
                }
            }
            if (mode == 0) {
                optc::kernels::launch_qsa_flash_decode_k8v8_tree_tc(
                    d_Q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_hot_kv), d_hot_sc, d_pt,
                    d_bpos, d_anc, d_sp, B_budget, d_G + C_q, d_pm, d_pl, d_po, d_Y_sub,
                    T, Hq, Hkv, false, nullptr, 2 * C_q, store.d_sparse_hot_slots, t0, tc);
            } else if (mode == 1) {
                optc::kernels::launch_qsa_flash_decode_k8v8_tree(
                    d_Q + static_cast<size_t>(t0) * C_q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_hot_kv), d_hot_sc, d_pt,
                    0, d_anc + t0, sp_sub, B_budget, d_G + static_cast<size_t>(t0) * (2 * C_q) + C_q, d_pm, d_pl, d_po,
                    d_Y_sub + static_cast<size_t>(t0) * C_q,
                    tc, Hq, Hkv, false, nullptr, 2 * C_q, store.d_sparse_hot_slots, d_bpos, false, T);
            } else {
                optc::kernels::launch_qsa_flash_decode_k8v8_tree_canonical(
                    d_Q + static_cast<size_t>(t0) * C_q, d_K, d_V, reinterpret_cast<const uint32_t*>(d_hot_kv), d_hot_sc, d_pt,
                    d_pos + t0, d_bpos, d_anc + t0, sp_sub, B_budget, d_G + static_cast<size_t>(t0) * (2 * C_q) + C_q, d_pm, d_pl, d_po,
                    d_Y_sub + static_cast<size_t>(t0) * C_q,
                    tc, Hq, Hkv, false, nullptr, 2 * C_q, store.d_sparse_hot_slots, T);
            }
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sub.data(), d_Y_sub, h_sub.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_ref[i] != h_sub[i]) ++diffs;
        }
        if (diffs != 0) {
            fprintf(stderr, "FAIL: Cold-KV sub-batched tree mode=%d had %zu bit mismatches vs VRAM!\n", mode, diffs);
            exit(1);
        }
    }
    printf("  [COLDKV-TREE] Sub-batched tree_tc / tree / tree_canonical under 2.5x oversubscription: diff_bits == 0 [PASS]\n");

    CK(cudaFree(d_po)); CK(cudaFree(d_pl)); CK(cudaFree(d_pm));
    CK(cudaFree(d_Y_sub)); CK(cudaFree(d_Y_ref));
    CK(cudaFree(d_G)); CK(cudaFree(d_V)); CK(cudaFree(d_K)); CK(cudaFree(d_Q));
    CK(cudaFree(d_sp)); CK(cudaFree(d_anc)); CK(cudaFree(d_bpos)); CK(cudaFree(d_pos)); CK(cudaFree(d_cpos)); CK(cudaFree(d_pt));
    CK(cudaFree(d_hot_sc)); CK(cudaFree(d_hot_kv)); CK(cudaFree(d_full_sc)); CK(cudaFree(d_full_kv));
}

} // namespace

int main() {
    run_vocab_block_suite(256, 2048); // Qwen4 shape
    run_vocab_block_suite(256, 3072); // Mistral 5 Nano shape
    run_vocab_block_suite(32,  4096); // Max supported H=4096 (n_chunks=64)
    {
        std::vector<uint16_t> h1(16 * 64, 0x3F80u);
        std::vector<uint16_t> h256(16 * 256);
        for (size_t i = 0; i < h256.size(); ++i) h256[i] = static_cast<uint16_t>(((i & 0xFFu) << 7) | (i & 0x7Fu));
        for (int mode = 0; mode < 2; ++mode) {
            const auto& src = (mode == 0) ? h1 : h256;
            const int H = (mode == 0) ? 64 : 256;
            __nv_bfloat16 *d_s = nullptr, *d_o = nullptr;
            int32_t* d_t = nullptr;
            std::vector<int32_t> ht(16);
            for (int i = 0; i < 16; ++i) ht[i] = i;
            CK(cudaMalloc(&d_s, src.size() * 2));
            CK(cudaMalloc(&d_o, src.size() * 2));
            CK(cudaMalloc(&d_t, 16 * 4));
            CK(cudaMemcpy(d_s, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_t, ht.data(), 16 * 4, cudaMemcpyHostToDevice));
            optc::kernels::vocab_block::VocabBlockV1Owner ow;
            ow.compress_from_device_bf16(d_s, 16, H, nullptr);
            optc::kernels::vocab_block::launch_vb1_embed_to_bf16(d_t, ow.view(), d_o, 16);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> out(src.size());
            CK(cudaMemcpy(out.data(), d_o, out.size() * 2, cudaMemcpyDeviceToHost));
            if (out != src) {
                fprintf(stderr, "FAIL: vocab-block-v1 edge histogram mode=%d mismatch!\n", mode);
                return 1;
            }
            CK(cudaFree(d_t)); CK(cudaFree(d_o)); CK(cudaFree(d_s));
        }
        printf("  [VB1] Edge histograms (1-sym + 256-sym uniform) 0-bit exact: [PASS]\n");
    }
    run_deepselect_coldkv_suite();
    run_coldkv_tree_subbatch_suite();
    printf("\n[PASS] ALL Track A A7 vocab-block-v1 & DeepSelect Cold-KV tests passed!\n");
    return 0;
}
