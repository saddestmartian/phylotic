// Wave W2: Real 5L DMTP B=8 & B=16 Draft-Graph Cold-L2 VSM, Parity, 10x CUDA-Graph Determinism,
//          & Paired CTL1 -> CAND -> CTL2 Benchmark on `drafter.jane`!
//
// Build (Windows RTX 5090 sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v -Xcompiler "/EHsc /utf-8" \
//        -Itools/optc-engine/include -Itools/optc-engine/kernels \
//        tools/optc-engine/tests/test_wave_w2_dmtp_draft_fast.cu -o test_wave_w2_dmtp_draft_fast.exe

#include "optc/drafter_dmtp.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace optc;
using namespace optc::dmtp;

namespace {

__device__ __forceinline__ uint64_t w2_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void w2_init_bf16_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += stride) {
        const uint64_t r = w2_sm64(seed + idx);
        const float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
        dst[idx] = __float2bfloat16_rn(u);
    }
}

__global__ void w2_init_lmhead_int6_kernel(
    uint32_t* qlo, uint16_t* qhi, __half* sc, size_t n_u32, size_t n_sc, uint64_t seed
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n_u32; idx += stride) {
        const uint64_t r = w2_sm64(seed + idx);
        qlo[idx] = static_cast<uint32_t>(r);
        qhi[idx] = static_cast<uint16_t>(r >> 32);
    }
    for (size_t idx = i; idx < n_sc; idx += stride) {
        const uint64_t r = w2_sm64(seed + 0x100000000ULL + idx);
        const float s = 0.002f + 0.015f * (static_cast<float>(r & 0xFFFFu) / 65535.0f);
        sc[idx] = __float2half_rn(s);
    }
}

__global__ void w2_l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 1u, salt ^ 0x85ebca6bu);
    for (size_t idx = i; idx < n_u4; idx += stride) buf[idx] = v;
}

struct L2Flusher {
    uint4*   d_buf = nullptr;
    size_t   n_u4  = 0;
    uint32_t ctr   = 1;

    void init(size_t bytes = 128ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        OPTC_CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st) {
        w2_l2_flush_kernel<<<1024, 256, 0, st>>>(d_buf, n_u4, ctr++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void print_vsm(const char* label, const DmtpStageVsm& m, double graph_us, double d2h_us) {
    const double tot = std::max(0.01, m.total_seq_us);
    const double taps_sum = m.taps_repack_fc_norm_us + m.taps_5l_kv_write_us;
    const double mtp_sum  = m.mtp_frontend_us + m.mtp_qsa_proj_idx_us + m.mtp_qsa_attn_o_us +
                            m.mtp_mlp_hc_us + m.mtp_moe_shared_us + m.mtp_final_hc_us +
                            m.mtp_t1_head_rot_us + m.mtp_t1_head_logits_us + m.mtp_t1_head_supp_us +
                            m.mtp_t1_head_topk_us + m.mtp_t1_sel_cond_emb_us;
    const double dmtp5_sum = m.dmtp_attn_hc_us + m.dmtp_attn_conv_prep_us + m.dmtp_qkvg_us +
                             m.dmtp_qk_norm_rope_us + m.dmtp_attn_swa_us + m.dmtp_attn_full_us +
                             m.dmtp_o_proj_us + m.dmtp_attn_conv_fin_us + m.dmtp_mlp_hc_us +
                             m.dmtp_mlp_conv_prep_us + m.dmtp_mlp_gu_sw_dn_us + m.dmtp_mlp_conv_fin_us +
                             m.dmtp_final_hc_mixer_us;
    const double head_sum = m.dmtp_head_rot_us + m.dmtp_head_logits_us + m.dmtp_head_supp_us +
                            m.dmtp_head_topk_us + m.dmtp_sel_gproj_us + m.dmtp_select_cand_us;

    auto row = [&](const char* name, double us) {
        std::printf("  %-34s %8.2f us  (%5.1f%%)\n", name, us, 100.0 * us / tot);
    };

    std::printf("\n==================== COLD-L2 VSM: %s ====================\n", label);
    std::printf("  [SUMMARY] Full CUDA-Graph (overlapped): %7.2f us | Seq Sum: %7.2f us | Overlap Hide: %+6.2f us | D2H publish: %.2f us\n",
                graph_us, m.total_seq_us, m.total_seq_us - graph_us, d2h_us);
    std::printf("  --- 0) Verify Taps -> DMTP KV (%.2f us, %.1f%%) ---\n", taps_sum, 100.0 * taps_sum / tot);
    row("0a. taps repack+fc[2048,10240]+norm", m.taps_repack_fc_norm_us);
    row("0b. taps 5x (kv_slice + ctx_kv_wr)",  m.taps_5l_kv_write_us);

    std::printf("  --- 1) MTP-T1 (%.2f us, %.1f%%) ---\n", mtp_sum, 100.0 * mtp_sum / tot);
    row("1a. mtp frontend + attn_hc",         m.mtp_frontend_us);
    row("1b. mtp qsa q_gate/kv/scatter+idx",  m.mtp_qsa_proj_idx_us);
    row("1c. mtp idx_topk+flash_dec+o_proj",  m.mtp_qsa_attn_o_us);
    row("1d. mtp attn_wb + mlp_hc",           m.mtp_mlp_hc_us);
    row("1e. mtp shared + router + 8E MoE",   m.mtp_moe_shared_us);
    row("1f. mtp final_hc",                   m.mtp_final_hc_us);
    row("1g. mtp T1 head h64_rotate",         m.mtp_t1_head_rot_us);
    row("1h. mtp T1 head 32K H64-INT6",       m.mtp_t1_head_logits_us);
    row("1i. mtp T1 head 512 OOV supp",       m.mtp_t1_head_supp_us);
    row("1j. mtp T1 head topk16",             m.mtp_t1_head_topk_us);
    row("1k. mtp t1_sel + cond + embed_blk",  m.mtp_t1_sel_cond_emb_us);

    std::printf("  --- 2) 5L DMTP Block Diffusion (%.2f us, %.1f%%) ---\n", dmtp5_sum, 100.0 * dmtp5_sum / tot);
    row("2a. 5x attn_hc",                     m.dmtp_attn_hc_us);
    row("2b. 5x attn conv_proj + prepare",    m.dmtp_attn_conv_prep_us);
    row("2c. 5x qkvg [9216, 2048]",           m.dmtp_qkvg_us);
    row("2d. 5x qk_norm_rope",                m.dmtp_qk_norm_rope_us);
    row("2e. 4x L0..3 SWA-2048 BF16 attn",    m.dmtp_attn_swa_us);
    row("2f. 1x L4 Full FP8 attn",            m.dmtp_attn_full_us);
    row("2g. 5x o_proj [2048, 4096]",         m.dmtp_o_proj_us);
    row("2h. 5x attn conv_finish_combine",    m.dmtp_attn_conv_fin_us);
    row("2i. 5x mlp_hc",                      m.dmtp_mlp_hc_us);
    row("2j. 5x mlp conv_proj + prepare",     m.dmtp_mlp_conv_prep_us);
    row("2k. 5x mlp gate_up + swiglu + down", m.dmtp_mlp_gu_sw_dn_us);
    row("2l. 5x mlp conv_finish_combine",     m.dmtp_mlp_conv_fin_us);
    row("2m. 1x final hc_mixer",              m.dmtp_final_hc_mixer_us);

    std::printf("  --- 3) DMTP LM-Head + Selector (%.2f us, %.1f%%) ---\n", head_sum, 100.0 * head_sum / tot);
    row("3a. dmtp head h64_rotate",           m.dmtp_head_rot_us);
    row("3b. dmtp head 32K H64-INT6",         m.dmtp_head_logits_us);
    row("3c. dmtp head 512 OOV supp",         m.dmtp_head_supp_us);
    row("3d. dmtp head topk16",               m.dmtp_head_topk_us);
    row("3e. dmtp sel g_proj (bf16 gemv)",    m.dmtp_sel_gproj_us);
    row("3f. dflash_select_candidates",       m.dmtp_select_cand_us);
}

template <typename Fn>
static double bench_cold_graph_us(L2Flusher& flusher, cudaStream_t st, Fn&& launch_fn, int warmup = 4, int iters = 17) {
    // Prime once outside capture
    launch_fn(st);
    OPTC_CK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_fn(st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OPTC_CK(cudaGraphDestroy(graph));

    cudaEvent_t ev0, ev1;
    OPTC_CK(cudaEventCreate(&ev0));
    OPTC_CK(cudaEventCreate(&ev1));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(st);
        OPTC_CK(cudaGraphLaunch(exec, st));
    }
    OPTC_CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush(st);
        OPTC_CK(cudaEventRecord(ev0, st));
        OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaEventRecord(ev1, st));
        OPTC_CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        OPTC_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    OPTC_CK(cudaEventDestroy(ev0));
    OPTC_CK(cudaEventDestroy(ev1));
    OPTC_CK(cudaGraphExecDestroy(exec));
    return median_of(samples);
}

static double cosine_dists(const std::vector<DmtpDraftDist>& a, const std::vector<DmtpDraftDist>& b, double& max_abs) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_abs = 0.0;
    for (size_t s = 0; s < a.size(); ++s) {
        for (int k = 0; k < kDmtpSelectorTopK; ++k) {
            const double fa = static_cast<double>(a[s].probs[k]);
            const double fb = static_cast<double>(b[s].probs[k]);
            dot += fa * fb;
            na  += fa * fa;
            nb  += fb * fb;
            max_abs = std::max(max_abs, std::fabs(fa - fb));
        }
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    try {
    std::string optc_path = "./qwen4-35b-a3b-mdd-dmtp-b16-joint-longctx.jane";
    int ctx_len = 2048;
    if (argc > 1 && argv[1][0] != '\0') optc_path = argv[1];
    if (argc > 2) ctx_len = std::max(256, std::atoi(argv[2]));

    cudaDeviceProp prop{};
    OPTC_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[WT-W2] GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("[WT-W2] Loading real drafter: %s (ctx_len=%d)\n", optc_path.c_str(), ctx_len);

    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreate(&st));
    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);

    // Allocate synthetic realistic target embed [248320, 2048] + INT6-g32 LM-head [248320, 2048]
    constexpr int V = 248320;
    constexpr int H = kHidden;
    __nv_bfloat16* d_embed = nullptr;
    uint32_t*      d_lm_qlo = nullptr;
    uint16_t*      d_lm_qhi = nullptr;
    __half*        d_lm_sc  = nullptr;
    const size_t n_emb = static_cast<size_t>(V) * H;
    const size_t n_u32 = static_cast<size_t>(V) * (H >> 3);
    const size_t n_sc  = static_cast<size_t>(V) * (H >> 5);
    OPTC_CK(cudaMalloc(&d_embed,  n_emb * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMalloc(&d_lm_qlo, n_u32 * sizeof(uint32_t)));
    OPTC_CK(cudaMalloc(&d_lm_qhi, n_u32 * sizeof(uint16_t)));
    OPTC_CK(cudaMalloc(&d_lm_sc,  n_sc  * sizeof(__half)));
    w2_init_bf16_kernel<<<1024, 256, 0, st>>>(d_embed, n_emb, 0x11112222ULL, 0.25f);
    w2_init_lmhead_int6_kernel<<<1024, 256, 0, st>>>(d_lm_qlo, d_lm_qhi, d_lm_sc, n_u32, n_sc, 0x33334444ULL);
    OPTC_CK(cudaStreamSynchronize(st));

    LmHeadInt6View lm_view{};
    lm_view.qlo = d_lm_qlo;
    lm_view.qhi = d_lm_qhi;
    lm_view.sc  = d_lm_sc;
    lm_view.V   = V;
    lm_view.H   = H;

    OptcDmtpDrafter drafter;
    drafter.load(optc_path, std::max(ctx_len + 1024, 32768), d_embed, lm_view, st, /*use_full_layer_fp8=*/true, /*verify_checksum=*/false);
    std::printf("[WT-W2] Loaded drafter: B=%d (scored=%d, total_drafts=%d), layers=%d, draft_V=%d, VRAM=%.1f MiB\n",
                drafter.dmtp_block_size, drafter.dmtp_scored_slots, drafter.dmtp_total_drafts,
                drafter.dmtp_num_layers, drafter.draft_vocab_size,
                static_cast<double>(drafter.vram_bytes()) / (1024.0 * 1024.0));

    // Register 64 realistic OOV session tokens so the OOV supplement kernel is actively exercised!
    std::vector<int32_t> oov_seed;
    oov_seed.reserve(256);
    for (int i = 0; i < 256; ++i) oov_seed.push_back(180000 + i * 17);
    drafter.observe_session_tokens(oov_seed.data(), static_cast<int>(oov_seed.size()), st);
    std::printf("[WT-W2] Observed session OOV supplement count: %zu\n", drafter.oov_ids().size());

    // Prefill `ctx_len` tokens into DMTP 5L KV + MTP-T1 QSA K8V8 + Indexer caches
    constexpr int kPrefChunk = 256;
    __nv_bfloat16* d_pref_taps = nullptr;
    __nv_bfloat16* d_pref_x4h  = nullptr;
    int32_t*       d_pref_toks = nullptr;
    int32_t*       d_pref_pos  = nullptr;
    OPTC_CK(cudaMalloc(&d_pref_taps, static_cast<size_t>(kDmtpTaps) * kPrefChunk * H * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMalloc(&d_pref_x4h,  static_cast<size_t>(kPrefChunk) * 4 * H * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMalloc(&d_pref_toks, static_cast<size_t>(kPrefChunk) * sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_pref_pos,  static_cast<size_t>(kPrefChunk) * sizeof(int32_t)));
    w2_init_bf16_kernel<<<512, 256, 0, st>>>(d_pref_taps, static_cast<size_t>(kDmtpTaps) * kPrefChunk * H, 0x55550001ULL, 0.35f);
    w2_init_bf16_kernel<<<512, 256, 0, st>>>(d_pref_x4h,  static_cast<size_t>(kPrefChunk) * 4 * H,        0x66660002ULL, 0.35f);

    std::vector<int32_t> h_ptoks(kPrefChunk), h_ppos(kPrefChunk);
    for (int off = 0; off < ctx_len; off += kPrefChunk) {
        const int tc = std::min(kPrefChunk, ctx_len - off);
        for (int i = 0; i < tc; ++i) {
            h_ptoks[i] = (1000 + (off + i) * 31) % 32000;
            h_ppos[i]  = off + i;
        }
        OPTC_CK(cudaMemcpyAsync(d_pref_toks, h_ptoks.data(), tc * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaMemcpyAsync(d_pref_pos,  h_ppos.data(),  tc * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        drafter.ingest_prefill_chunk(d_pref_taps, d_pref_x4h, d_pref_toks, d_pref_pos, tc, off, st);
    }
    OPTC_CK(cudaStreamSynchronize(st));
    cudaFree(d_pref_taps); cudaFree(d_pref_x4h); cudaFree(d_pref_toks); cudaFree(d_pref_pos);

    // Save clean snapshot at `ctx_len` so every parity/VSM check starts from identical KV state!
    DmtpStateSnapshot snap_base{};
    drafter.save_snapshot(snap_base, st);
    OPTC_CK(cudaStreamSynchronize(st));

    // Allocate step inputs & outputs
    const int B_max = drafter.dmtp_block_size; // 16
    __nv_bfloat16* d_pending_x = nullptr;
    __nv_bfloat16* d_taps_ver  = nullptr;
    int32_t*       d_mtp_toks  = nullptr;
    int32_t*       d_mtp_pos   = nullptr;
    int32_t*       d_pos0      = nullptr;
    int32_t*       d_valid_taps = nullptr;
    int32_t*       d_valid_mtp = nullptr;
    uint32_t*      d_seq       = nullptr;
    DmtpSamplingConfig* d_cfg  = nullptr;
    int32_t*       d_drafts_a  = nullptr;
    int32_t*       d_drafts_b  = nullptr;
    DmtpDraftDist* d_dists_a   = nullptr;
    DmtpDraftDist* d_dists_b   = nullptr;
    int32_t*       h_drafts_mapped = nullptr;
    DmtpDraftDist* h_dists_mapped  = nullptr;
    int32_t*       d_drafts_mapped = nullptr;
    DmtpDraftDist* d_dists_mapped  = nullptr;

    OPTC_CK(cudaMalloc(&d_pending_x, static_cast<size_t>(B_max) * 4 * H * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMalloc(&d_taps_ver,  static_cast<size_t>(kDmtpTaps) * B_max * H * sizeof(__nv_bfloat16)));
    OPTC_CK(cudaMalloc(&d_mtp_toks,  static_cast<size_t>(B_max) * sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_mtp_pos,   static_cast<size_t>(B_max) * sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_pos0,      sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_valid_taps, sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_valid_mtp, sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_seq,       sizeof(uint32_t)));
    OPTC_CK(cudaMalloc(&d_cfg,       sizeof(DmtpSamplingConfig)));
    OPTC_CK(cudaMalloc(&d_drafts_a,  static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_drafts_b,  static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(int32_t)));
    OPTC_CK(cudaMalloc(&d_dists_a,   static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(DmtpDraftDist)));
    OPTC_CK(cudaMalloc(&d_dists_b,   static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(DmtpDraftDist)));
    OPTC_CK(cudaHostAlloc(&h_drafts_mapped, static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(int32_t), cudaHostAllocMapped));
    OPTC_CK(cudaHostAlloc(&h_dists_mapped,  static_cast<size_t>(kDmtpMaxTotalDrafts) * sizeof(DmtpDraftDist), cudaHostAllocMapped));
    OPTC_CK(cudaHostGetDevicePointer(&d_drafts_mapped, h_drafts_mapped, 0));
    OPTC_CK(cudaHostGetDevicePointer(&d_dists_mapped,  h_dists_mapped,  0));

    w2_init_bf16_kernel<<<256, 256, 0, st>>>(d_pending_x, static_cast<size_t>(B_max) * 4 * H, 0x77770003ULL, 0.35f);
    w2_init_bf16_kernel<<<256, 256, 0, st>>>(d_taps_ver,  static_cast<size_t>(kDmtpTaps) * B_max * H, 0x88880004ULL, 0.35f);

    std::vector<int32_t> h_mtoks(B_max), h_mpos(B_max);
    const int32_t h_valid_taps = 6; // Realistic accepted tokens per round!
    const int32_t h_valid_mtp  = 5;
    const int32_t h_pos0       = ctx_len;
    const uint32_t h_seq       = 19u;
    h_mtoks[0] = 4242;
    h_mpos[0]  = ctx_len + h_valid_taps - 1;
    for (int i = 1; i < B_max; ++i) {
        h_mtoks[i] = 1234 + i * 97;
        h_mpos[i]  = ctx_len + i - 1;
    }
    OPTC_CK(cudaMemcpy(d_mtp_toks,   h_mtoks.data(), B_max * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_mtp_pos,    h_mpos.data(),  B_max * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_pos0,       &h_pos0,        sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_valid_taps, &h_valid_taps,  sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_valid_mtp,  &h_valid_mtp,   sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_seq,        &h_seq,         sizeof(uint32_t), cudaMemcpyHostToDevice));

    // ========================================================================
    // 1) Parity Gate: Baseline (W2=0) vs Candidate (W2=1) across B=8 & B=16 x greedy & sampled
    // ========================================================================
    std::printf("\n=== [Gate 1] Full Real-Weight Parity (B=8 & B=16 x greedy & sampled) ===\n");
    for (int b_mode : {8, 16}) {
        const int b_ovr = (b_mode == 8) ? kDmtpBlock : 0;
        const int n_drafts = b_mode - 1;
        for (int sampled : {0, 1}) {
            DmtpSamplingConfig cfg{};
            cfg.temperature = sampled ? 1.0f : 0.0f;
            cfg.seed = 20261217ull;
            for (int i = 0; i < kDmtpMaxBlock; ++i) {
                cfg.draft_temp_scale[i] = sampled ? 0.90f : 1.0f;
                cfg.draft_cut[i]        = sampled ? 0.95f : 1.0f;
            }
            OPTC_CK(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

            // Run baseline (W2=0)
            drafter.restore_snapshot(snap_base, st);
            set_dmtp_draft_w2(false);
            drafter.draft_step(
                d_pending_x, d_mtp_toks, d_mtp_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
                d_drafts_a, d_dists_a, st,
                d_taps_ver, B_max, d_valid_taps,
                d_pending_x, d_mtp_toks, d_mtp_pos, d_valid_mtp,
                nullptr, b_ovr);
            OPTC_CK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hout_a(static_cast<size_t>(b_mode) * H);
            OPTC_CK(cudaMemcpy(hout_a.data(), drafter.dmtp_out_dev(), hout_a.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            // Run W2 (W2=1)
            drafter.restore_snapshot(snap_base, st);
            set_dmtp_draft_w2(true);
            drafter.draft_step(
                d_pending_x, d_mtp_toks, d_mtp_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
                d_drafts_b, d_dists_b, st,
                d_taps_ver, B_max, d_valid_taps,
                d_pending_x, d_mtp_toks, d_mtp_pos, d_valid_mtp,
                nullptr, b_ovr);
            OPTC_CK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hout_b(static_cast<size_t>(b_mode) * H);
            OPTC_CK(cudaMemcpy(hout_b.data(), drafter.dmtp_out_dev(), hout_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            double h_dot = 0.0, h_na = 0.0, h_nb = 0.0, h_maxd = 0.0;
            for (size_t i = 0; i < hout_a.size(); ++i) {
                const double fa = static_cast<double>(__bfloat162float(hout_a[i]));
                const double fb = static_cast<double>(__bfloat162float(hout_b[i]));
                h_dot += fa * fb; h_na += fa * fa; h_nb += fb * fb;
                h_maxd = std::max(h_maxd, std::fabs(fa - fb));
            }
            const double h_cos = (h_na > 0.0 && h_nb > 0.0) ? (h_dot / (std::sqrt(h_na) * std::sqrt(h_nb))) : 1.0;

            std::vector<int32_t> tok_a(n_drafts), tok_b(n_drafts);
            std::vector<DmtpDraftDist> dist_a(n_drafts), dist_b(n_drafts);
            OPTC_CK(cudaMemcpy(tok_a.data(),  d_drafts_a, n_drafts * sizeof(int32_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(tok_b.data(),  d_drafts_b, n_drafts * sizeof(int32_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(dist_a.data(), d_dists_a,  n_drafts * sizeof(DmtpDraftDist), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(dist_b.data(), d_dists_b,  n_drafts * sizeof(DmtpDraftDist), cudaMemcpyDeviceToHost));

            int tok_match = 0;
            for (int i = 0; i < n_drafts; ++i) {
                if (tok_a[i] == tok_b[i]) ++tok_match;
            }
            double max_p_diff = 0.0;
            const double cos_p = cosine_dists(dist_a, dist_b, max_p_diff);
            std::printf("  [PARITY] B=%2d sampled=%d: exact_tok_match=%d/%d (%.1f%%) | dist_cos_f32=%.8f | max_p_diff=%.3e | hout_cos=%.8f max_h=%.3e\n",
                        b_mode, sampled, tok_match, n_drafts, 100.0 * tok_match / n_drafts, cos_p, max_p_diff, h_cos, h_maxd);
            if (tok_match != n_drafts || cos_p < 0.999999) {
                std::fprintf(stderr, "  [FAIL] Parity gate failed for B=%d sampled=%d!\n", b_mode, sampled);
                for (int i = 0; i < n_drafts; ++i) {
                    if (tok_a[i] != tok_b[i]) {
                        std::fprintf(stderr, "    slot %d: base=%d vs w2=%d\n", i, tok_a[i], tok_b[i]);
                    }
                }
                return 1;
            }
        }
    }

    // ========================================================================
    // 2) 10x CUDA Graph Determinism Gate (diff_bits == 0) for BOTH B=8 and B=16
    // ========================================================================
    std::printf("\n=== [Gate 2] 10x CUDA Graph Replay Determinism (W2=1) ===\n");
    set_dmtp_draft_w2(true);
    for (int b_mode : {8, 16}) {
        const int b_ovr = (b_mode == 8) ? kDmtpBlock : 0;
        const int n_drafts = b_mode - 1;
        drafter.restore_snapshot(snap_base, st);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        drafter.draft_step(
            d_pending_x, d_mtp_toks, d_mtp_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
            d_drafts_b, d_dists_b, st,
            d_taps_ver, B_max, d_valid_taps,
            d_pending_x, d_mtp_toks, d_mtp_pos, d_valid_mtp,
            nullptr, b_ovr);
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));

        std::vector<int32_t> first_tok(n_drafts), cur_tok(n_drafts);
        std::vector<DmtpDraftDist> first_dist(n_drafts), cur_dist(n_drafts);
        int diff_bits = 0;
        for (int rep = 0; rep < 10; ++rep) {
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_tok.data(),  d_drafts_b, n_drafts * sizeof(int32_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(cur_dist.data(), d_dists_b,  n_drafts * sizeof(DmtpDraftDist), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                first_tok  = cur_tok;
                first_dist = cur_dist;
            } else {
                if (cur_tok != first_tok) ++diff_bits;
                if (std::memcmp(cur_dist.data(), first_dist.data(), n_drafts * sizeof(DmtpDraftDist)) != 0) ++diff_bits;
            }
        }
        OPTC_CK(cudaGraphExecDestroy(exec));
        std::printf("  [GRAPH] B=%2d 10x replay diff_bits=%d\n", b_mode, diff_bits);
        if (diff_bits != 0) return 1;
    }

    // ========================================================================
    // 3) Per-Stage Cold-L2 VSM + Paired Cold-L2 Graph Benchmark (CTL1 -> CAND -> CTL2)
    // ========================================================================
    std::printf("\n=== [Gate 3] Cold-L2 Per-Stage VSM & Paired CTL1 -> CAND -> CTL2 Graph Benchmark ===\n");
    DmtpSamplingConfig cfg_bench{};
    cfg_bench.temperature = 1.0f;
    cfg_bench.seed = 20261217ull;
    OPTC_CK(cudaMemcpy(d_cfg, &cfg_bench, sizeof(cfg_bench), cudaMemcpyHostToDevice));

    for (int b_mode : {8, 16}) {
        const int b_ovr = (b_mode == 8) ? kDmtpBlock : 0;
        const int n_drafts = b_mode - 1;
        drafter.restore_snapshot(snap_base, st);
        OPTC_CK(cudaStreamSynchronize(st));

        auto run_graph = [&](bool w2_en) -> double {
            set_dmtp_draft_w2(w2_en);
            return bench_cold_graph_us(flusher, st, [&](cudaStream_t s) {
                drafter.draft_step(
                    d_pending_x, d_mtp_toks, d_mtp_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
                    d_drafts_b, d_dists_b, s,
                    d_taps_ver, B_max, d_valid_taps,
                    d_pending_x, d_mtp_toks, d_mtp_pos, d_valid_mtp,
                    nullptr, b_ovr);
            }, /*warmup=*/4, /*iters=*/17);
        };

        const double d2h_us = bench_cold_graph_us(flusher, st, [&](cudaStream_t s) {
            launch_dmtp_publish_step_out(
                d_drafts_b, d_drafts_mapped, n_drafts,
                d_dists_b, d_dists_mapped, n_drafts,
                nullptr, nullptr, s);
        }, 4, 17);

        // Paired CTL1 -> CAND -> CTL2
        const double ctl1 = run_graph(false);
        const double cand = run_graph(true);
        const double ctl2 = run_graph(false);
        const double ctl_avg = 0.5 * (ctl1 + ctl2);
        const double drift_pct = 100.0 * std::fabs(ctl1 - ctl2) / std::max(0.01, ctl_avg);
        const double delta_us = cand - ctl_avg;

        std::printf("\n[PAIRED COLD-L2 GRAPH B=%2d ctx=%d] CTL1=%.2f us | CAND(W2)=%.2f us | CTL2=%.2f us | CTL_avg=%.2f us | delta=%+.2f us (%.2fx) | drift=%.2f%%\n",
                    b_mode, ctx_len, ctl1, cand, ctl2, ctl_avg, delta_us, ctl_avg / std::max(0.01, cand), drift_pct);

        // Zero-distortion IN-GRAPH per-stage VSM (15 Cold-L2 graph replays, median) for Baseline (W2=0) and W2 (W2=1)
        for (int pass = 0; pass < 2; ++pass) {
            const bool w2_en = (pass == 1);
            set_dmtp_draft_w2(w2_en);
            DmtpStageVsm med{};
            drafter.profile_draft_step_vsm_graph(
                d_pending_x, d_mtp_toks, d_mtp_pos, d_pos0, d_valid_taps, d_seq, d_cfg,
                d_drafts_b, d_dists_b, st,
                [&](cudaStream_t s) { flusher.flush(s); },
                /*warmup=*/4, /*iters=*/15, med,
                d_taps_ver, B_max, d_valid_taps,
                d_pending_x, d_mtp_toks, d_mtp_pos, d_valid_mtp,
                nullptr, b_ovr);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "B=%d ctx=%d %s", b_mode, ctx_len, w2_en ? "W2=ON" : "BASE(W2=OFF)");
            print_vsm(lbl, med, w2_en ? cand : ctl_avg, d2h_us);
        }
    }

    flusher.destroy();
    cudaFree(d_pending_x); cudaFree(d_taps_ver); cudaFree(d_mtp_toks); cudaFree(d_mtp_pos);
    cudaFree(d_pos0); cudaFree(d_valid_taps); cudaFree(d_valid_mtp); cudaFree(d_seq); cudaFree(d_cfg);
    cudaFree(d_drafts_a); cudaFree(d_drafts_b); cudaFree(d_dists_a); cudaFree(d_dists_b);
    cudaFreeHost(h_drafts_mapped); cudaFreeHost(h_dists_mapped);
    cudaFree(d_embed); cudaFree(d_lm_qlo); cudaFree(d_lm_qhi); cudaFree(d_lm_sc);
    OPTC_CK(cudaStreamDestroy(st));
    std::printf("\n[ALL PASS] test_wave_w2_dmtp_draft_fast\n");
    return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "\n[EXCEPTION] %s\n", ex.what());
        return 1;
    }
}
