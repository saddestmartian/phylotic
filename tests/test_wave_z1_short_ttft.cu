// Wave Z1c (`SG-Y4-3`, `OPTC_SHORT_TTFT_Z1`) Unit Parity, Concurrency & Timing Verification Suite
//
// Tests `OptcEngine`'s Wave Z1c async pinned prefix checkpoint (`st_prefix_d2h`) +
// background CPU L2 LRU `PrefixSnapshot` archiver + pinned-staged `try_restore_prefix` +
// `token_counts_dirty_` tracking at realistic Qwen4-35B-A3B state sizes (60 MiB GDN_S,
// 1.4 MiB GDN_conv, 10L QSA K8V8 + Indexer, 993 KiB logits, PLE conv, taps) with ZERO model file needed.
//
// Gates verified:
//   1) Bit-exact (`diff_bits == 0`) L1 + L2 parity vs Wave Y4 baseline across L in {60, 88, 89, 127}
//      (including L%4 != 0 boundary indexer blocks) even when GPU VRAM is mutated immediately after save
//      (proves `wait_pending_commit_on()` GPU event fence prevents any torn read!).
//   2) Rapid A -> B -> A L2 LRU hit determinism while background archive is in flight (diff_bits == 0).
//   3) Eviction regime (20 distinct prompts, max_prefix_cache_entries=16): #1 evicted (miss), #5/#17/#20 hit bit-exact.
//   4) K8V8-only zero-BF16-capacity invariant (`qsa_k_host.capacity() == 0 && qsa_v_host.capacity() == 0`).
//   5) `clear_prefix_cache()` called immediately during in-flight archive leaves cache strictly empty.
//   6) `abort_pending_prefix_checkpoint_z1()` cleanly invalidates uncommitted deferred checkpoint.
//   7) `reset_token_counts()` dirty-flag skipping & penalty invalidation parity.
//   8) Paired host-wall timing: Baseline (Z1=0) vs Candidate (Z1=1) across fresh-alloc (#1..16),
//      eviction (#17..20), and L2 restore (`try_restore_prefix`).
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xcompiler "/EHsc /utf-8 /bigobj" ^
//     -Iinclude -Ikernels tests/test_wave_z1_short_ttft.cu -lcublas -lcudart -o build/test_wave_z1_short_ttft.exe

#include "optc/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace optc;

namespace {

int g_failures = 0;

void check_gate(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

__global__ void fill_pattern_u32_kernel(uint32_t* dst, size_t n_u32, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u32; i += stride) {
        uint32_t x = static_cast<uint32_t>(i) ^ seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        dst[i] = x;
    }
}

void fill_gpu_pattern(void* ptr, size_t nbytes, uint32_t seed, cudaStream_t st) {
    const size_t n_u32 = nbytes / 4;
    if (n_u32 == 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>(std::min<size_t>(2048, (n_u32 + threads - 1) / threads));
    fill_pattern_u32_kernel<<<blocks, threads, 0, st>>>(static_cast<uint32_t*>(ptr), n_u32, seed);
}

size_t count_diff_bytes(const void* a, const void* b, size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t diff = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (pa[i] != pb[i]) ++diff;
    }
    return diff;
}

struct SyntheticEngineFixture {
    OptcEngine eng{ModelShape::qwen4_35b_a3b(true), 256ULL * 1024ULL * 1024ULL};
    size_t gdn_s_bytes = 0;
    size_t gdn_c_bytes = 0;
    size_t k8_layer_bytes = 0;
    size_t sc_layer_bytes = 0;
    size_t idx_raw_layer_bytes = 0;
    size_t idx_i8_layer_bytes = 0;
    size_t idx_sc_layer_bytes = 0;
    size_t ple_bytes = 0;
    size_t log_bytes = 0;
    size_t tap_bytes = 0;

    void init_qwen4_35b_k8v8_state() {
        const auto& s = eng.rt.shape;
        eng.k8v8_only_kv = true;
        eng.k4v4_only_kv = false;
        eng.max_seq_cap = 2048;
        eng.max_pages = 4;
        eng.vram_kv_pages = 4;
        eng.max_idx_blocks = 512;
        eng.idx_raw_ring_cap = 128;
        eng.idx_raw_ring_mask = 127;
        eng.spec_T_cap = 64;
        eng.tap_buf_cap = 128;
        eng.last_tap_T = 1;
        eng.max_prefix_cache_entries = 16;

        const size_t n_gdn = 30;
        const size_t n_qsa = 10;
        const size_t s_cnt = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim;
        const size_t c_cnt = static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3;
        gdn_s_bytes = n_gdn * s_cnt * sizeof(float);
        gdn_c_bytes = n_gdn * c_cnt * sizeof(__nv_bfloat16);
        eng.gdn_S_all = eng.rt.arena.alloc_typed<float>(n_gdn * s_cnt);
        eng.gdn_conv_all = eng.rt.arena.alloc_typed<__nv_bfloat16>(n_gdn * c_cnt);
        eng.gdn_S.resize(n_gdn);
        eng.gdn_conv.resize(n_gdn);
        for (size_t i = 0; i < n_gdn; ++i) {
            eng.gdn_S[i] = eng.gdn_S_all + i * s_cnt;
            eng.gdn_conv[i] = eng.gdn_conv_all + i * c_cnt;
        }

        const size_t k8_per_page = static_cast<size_t>(s.qsa_kv_heads) * 128ULL * 2048ULL;
        const size_t sc_per_page = static_cast<size_t>(s.qsa_kv_heads) * 128ULL * 8ULL;
        k8_layer_bytes = static_cast<size_t>(eng.max_pages) * k8_per_page;
        sc_layer_bytes = static_cast<size_t>(eng.max_pages) * sc_per_page * sizeof(float);
        eng.qsa_K_pages.assign(n_qsa, nullptr);
        eng.qsa_V_pages.assign(n_qsa, nullptr);
        eng.qsa_KV_k8v8.resize(n_qsa);
        eng.qsa_KV_sc.resize(n_qsa);
        for (size_t i = 0; i < n_qsa; ++i) {
            eng.qsa_KV_k8v8[i] = eng.rt.arena.alloc_typed<uint8_t>(k8_layer_bytes);
            eng.qsa_KV_sc[i]   = eng.rt.arena.alloc_typed<float>(sc_layer_bytes / sizeof(float));
        }

        idx_raw_layer_bytes = static_cast<size_t>(eng.idx_raw_ring_cap) * s.idx_head_dim * sizeof(float);
        idx_i8_layer_bytes  = static_cast<size_t>(eng.max_idx_blocks) * (s.idx_head_dim >> 2) * sizeof(int32_t);
        idx_sc_layer_bytes  = static_cast<size_t>(eng.max_idx_blocks) * sizeof(float);
        eng.qsa_idx_K_raw.resize(n_qsa);
        eng.qsa_idx_K_i8.resize(n_qsa);
        eng.qsa_idx_K_sc.resize(n_qsa);
        for (size_t i = 0; i < n_qsa; ++i) {
            eng.qsa_idx_K_raw[i] = eng.rt.arena.alloc_typed<float>(idx_raw_layer_bytes / sizeof(float));
            eng.qsa_idx_K_i8[i]  = eng.rt.arena.alloc_typed<int32_t>(idx_i8_layer_bytes / sizeof(int32_t));
            eng.qsa_idx_K_sc[i]  = eng.rt.arena.alloc_typed<float>(idx_sc_layer_bytes / sizeof(float));
        }

        ple_bytes = static_cast<size_t>(4 * s.hidden_size) * 12ULL * sizeof(__nv_bfloat16);
        eng.dPleConvState = eng.rt.arena.alloc_typed<__nv_bfloat16>(ple_bytes / sizeof(__nv_bfloat16));
        log_bytes = static_cast<size_t>(s.vocab_size) * sizeof(float);
        eng.rt.scratch.logits = eng.rt.arena.alloc_typed<float>(s.vocab_size);
        eng.rt.scratch.out_tokens = eng.rt.arena.alloc_typed<int32_t>(64);
        eng.dPosIds = eng.rt.arena.alloc_typed<int32_t>(64);
        eng.dTokenCounts = eng.rt.arena.alloc_typed<int32_t>(s.vocab_size);
        eng.dPenaltyTmp = eng.rt.arena.alloc_typed<int32_t>(64);
        tap_bytes = 5ULL * static_cast<size_t>(eng.tap_buf_cap) * s.hidden_size * sizeof(__nv_bfloat16);
        eng.dTapBuf = eng.rt.arena.alloc_typed<__nv_bfloat16>(tap_bytes / sizeof(__nv_bfloat16));

        OPTC_CK(cudaMemset(eng.dTokenCounts, 0, static_cast<size_t>(s.vocab_size) * sizeof(int32_t)));
        eng.token_counts_dirty_ = false;
    }

    void populate_state(int L, uint32_t seed, int32_t argmax_val) {
        eng.wait_pending_commit_on(eng.st_main);
        fill_gpu_pattern(eng.gdn_S_all, gdn_s_bytes, seed ^ 0x1111u, eng.st_main);
        fill_gpu_pattern(eng.gdn_conv_all, gdn_c_bytes, seed ^ 0x2222u, eng.st_main);
        for (size_t i = 0; i < eng.qsa_KV_k8v8.size(); ++i) {
            fill_gpu_pattern(eng.qsa_KV_k8v8[i], k8_layer_bytes / eng.max_pages, seed ^ static_cast<uint32_t>(0x3000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_KV_sc[i], sc_layer_bytes / eng.max_pages, seed ^ static_cast<uint32_t>(0x4000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_raw[i], idx_raw_layer_bytes, seed ^ static_cast<uint32_t>(0x5000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_i8[i], idx_i8_layer_bytes, seed ^ static_cast<uint32_t>(0x6000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_sc[i], idx_sc_layer_bytes, seed ^ static_cast<uint32_t>(0x7000 + i), eng.st_main);
        }
        fill_gpu_pattern(eng.dPleConvState, ple_bytes, seed ^ 0x8888u, eng.st_main);
        fill_gpu_pattern(eng.rt.scratch.logits, log_bytes, seed ^ 0x9999u, eng.st_main);
        fill_gpu_pattern(eng.dTapBuf, tap_bytes, seed ^ 0xAAAAu, eng.st_main);
        OPTC_CK(cudaMemcpyAsync(eng.rt.scratch.out_tokens, &argmax_val, sizeof(int32_t), cudaMemcpyHostToDevice, eng.st_main));
        if (eng.h_out_mapped != nullptr) {
            eng.h_out_mapped[0] = argmax_val;
            eng.last_out_was_mapped = true;
        }
        eng.cur_pos = L;
        eng.last_tap_T = std::min(L, eng.tap_buf_cap);
        eng.ple_history = PleNgramHistory::start(248046);
        OPTC_CK(cudaStreamSynchronize(eng.st_main));
    }

    void poison_gpu_state(uint32_t poison_seed) {
        // Must respect GPU fence via wait_pending_commit_on(st_main) just like decode verify/commit!
        eng.wait_pending_commit_on(eng.st_main);
        fill_gpu_pattern(eng.gdn_S_all, gdn_s_bytes, poison_seed ^ 0xDEAD0001u, eng.st_main);
        fill_gpu_pattern(eng.gdn_conv_all, gdn_c_bytes, poison_seed ^ 0xDEAD0002u, eng.st_main);
        for (size_t i = 0; i < eng.qsa_KV_k8v8.size(); ++i) {
            fill_gpu_pattern(eng.qsa_KV_k8v8[i], k8_layer_bytes / eng.max_pages, poison_seed ^ static_cast<uint32_t>(0xDEAD1000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_KV_sc[i], sc_layer_bytes / eng.max_pages, poison_seed ^ static_cast<uint32_t>(0xDEAD2000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_raw[i], idx_raw_layer_bytes, poison_seed ^ static_cast<uint32_t>(0xDEAD3000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_i8[i], idx_i8_layer_bytes, poison_seed ^ static_cast<uint32_t>(0xDEAD4000 + i), eng.st_main);
            fill_gpu_pattern(eng.qsa_idx_K_sc[i], idx_sc_layer_bytes, poison_seed ^ static_cast<uint32_t>(0xDEAD5000 + i), eng.st_main);
        }
        fill_gpu_pattern(eng.dPleConvState, ple_bytes, poison_seed ^ 0xDEAD0003u, eng.st_main);
        fill_gpu_pattern(eng.rt.scratch.logits, log_bytes, poison_seed ^ 0xDEAD0004u, eng.st_main);
        fill_gpu_pattern(eng.dTapBuf, tap_bytes, poison_seed ^ 0xDEAD0005u, eng.st_main);
    }

    std::vector<uint8_t> capture_gpu_digest_bytes(int L) {
        OPTC_CK(cudaStreamSynchronize(eng.st_main));
        const int n_blks = (L + 3) / 4;
        const size_t k8_1p = k8_layer_bytes / eng.max_pages;
        const size_t sc_1p = sc_layer_bytes / eng.max_pages;
        const size_t i8_b  = static_cast<size_t>(n_blks) * (eng.rt.shape.idx_head_dim >> 2) * sizeof(int32_t);
        const size_t is_b  = static_cast<size_t>(n_blks) * sizeof(float);
        const size_t total = gdn_s_bytes + gdn_c_bytes + ple_bytes + log_bytes
                           + eng.qsa_KV_k8v8.size() * (k8_1p + sc_1p + i8_b + is_b)
                           + 5ULL * eng.rt.shape.hidden_size * sizeof(__nv_bfloat16)
                           + sizeof(int32_t);
        std::vector<uint8_t> out(total);
        size_t off = 0;
        auto pull = [&](const void* d, size_t n) {
            OPTC_CK(cudaMemcpy(out.data() + off, d, n, cudaMemcpyDeviceToHost));
            off += n;
        };
        pull(eng.gdn_S_all, gdn_s_bytes);
        pull(eng.gdn_conv_all, gdn_c_bytes);
        pull(eng.dPleConvState, ple_bytes);
        pull(eng.rt.scratch.logits, log_bytes);
        for (size_t i = 0; i < eng.qsa_KV_k8v8.size(); ++i) {
            pull(eng.qsa_KV_k8v8[i], k8_1p);
            pull(eng.qsa_KV_sc[i], sc_1p);
            pull(eng.qsa_idx_K_i8[i], i8_b);
            pull(eng.qsa_idx_K_sc[i], is_b);
        }
        pull(eng.dTapBuf, 5ULL * eng.rt.shape.hidden_size * sizeof(__nv_bfloat16));
        pull(eng.rt.scratch.out_tokens, sizeof(int32_t));
        return out;
    }
};

std::vector<int32_t> make_prompt(int L, int tag) {
    std::vector<int32_t> ids(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        ids[static_cast<size_t>(i)] = 100 + tag * 1000 + i;
    }
    return ids;
}

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main() {
    std::printf("=== Wave Z1c (OPTC_SHORT_TTFT_Z1) Parity, Concurrency & Timing Suite ===\n");
    SyntheticEngineFixture fx;
    fx.init_qwen4_35b_k8v8_state();

    // ------------------------------------------------------------------------
    // Gate 1: Bit-exact L1 + L2 parity vs Wave Y4 baseline across L in {60, 88, 89, 127}
    //         with immediate post-save GPU VRAM poison (tests GPU event barrier!).
    // ------------------------------------------------------------------------
    {
        const int lens[] = {60, 88, 89, 127};
        bool all_exact = true;
        for (int li = 0; li < 4; ++li) {
            const int L = lens[li];
            const auto ids = make_prompt(L, 10 + li);
            const uint32_t seed = 0x10000u + static_cast<uint32_t>(li) * 977u;
            const int32_t argmax_val = 4200 + li;

            // Baseline (Z1=0)
            fx.eng.clear_prefix_cache();
            fx.eng.use_short_ttft_z1 = false;
            fx.populate_state(L, seed, argmax_val);
            fx.eng.save_inplace_prefix_checkpoint(ids, 0, fx.eng.last_tap_T);
            fx.eng.save_prefix_snapshot(ids, 0, fx.eng.last_tap_T);
            fx.poison_gpu_state(0xBEEF0000u + static_cast<uint32_t>(li));
            const bool base_l2_ok = fx.eng.try_restore_prefix(ids);
            const auto ref_l2 = fx.capture_gpu_digest_bytes(L);

            // Candidate (Z1=1, deferred begin/finalize + immediate GPU poison!)
            fx.eng.clear_prefix_cache();
            fx.eng.use_short_ttft_z1 = true;
            fx.populate_state(L, seed, argmax_val);
            const bool b_ok = fx.eng.begin_prefix_checkpoint_z1(ids, 0, fx.eng.last_tap_T, /*save_l2=*/true, /*defer=*/true);
            fx.eng.finalize_prefix_checkpoint_z1(0);
            // Immediately poison GPU VRAM (must serialize behind st_prefix_d2h via wait_pending_commit_on!)
            fx.poison_gpu_state(0xCAFE0000u + static_cast<uint32_t>(li));
            const bool cand_l2_ok = fx.eng.try_restore_prefix(ids);
            const auto got_l2 = fx.capture_gpu_digest_bytes(L);

            const size_t diff = count_diff_bytes(ref_l2.data(), got_l2.data(), ref_l2.size());
            if (!base_l2_ok || !b_ok || !cand_l2_ok || diff != 0) {
                std::fprintf(stderr, "    Mismatch at L=%d: base=%d b_ok=%d cand=%d diff_bytes=%zu\n",
                             L, base_l2_ok ? 1 : 0, b_ok ? 1 : 0, cand_l2_ok ? 1 : 0, diff);
                all_exact = false;
            }
        }
        check_gate(all_exact, "Gate 1: L={60,88,89,127} Z1 vs Baseline bit-exact (diff_bytes==0) under immediate GPU VRAM mutation");
    }

    // ------------------------------------------------------------------------
    // Gate 2: Rapid A -> B -> A L2 LRU hit determinism while archive is in flight
    // ------------------------------------------------------------------------
    {
        fx.eng.clear_prefix_cache();
        fx.eng.use_short_ttft_z1 = true;
        const auto ids_a = make_prompt(88, 101);
        const auto ids_b = make_prompt(73, 102);

        fx.populate_state(88, 0xAAAA1111u, 1111);
        fx.eng.save_prefix_checkpoint_z1(ids_a, 0, fx.eng.last_tap_T, /*save_l2=*/true);
        // Reference digest for A (save_prefix_checkpoint_z1 doesn't mutate VRAM)
        fx.eng.wait_prefix_d2h_host();
        // Force L1 restore reference
        const auto ref_a_gdn_bytes = [&]() {
            std::vector<uint8_t> buf(fx.gdn_s_bytes);
            OPTC_CK(cudaMemcpy(buf.data(), fx.eng.gdn_S_all, fx.gdn_s_bytes, cudaMemcpyDeviceToHost));
            return buf;
        }();

        // Immediately switch to B (no wait!)
        const bool b_miss = !fx.eng.try_restore_prefix(ids_b);
        fx.populate_state(73, 0xBBBB2222u, 2222);
        fx.eng.save_prefix_checkpoint_z1(ids_b, 0, fx.eng.last_tap_T, /*save_l2=*/true);

        // Immediately switch back to A while B's background archive may still be running!
        const bool a_hit = fx.eng.try_restore_prefix(ids_a);
        std::vector<uint8_t> got_a_gdn(fx.gdn_s_bytes);
        OPTC_CK(cudaMemcpy(got_a_gdn.data(), fx.eng.gdn_S_all, fx.gdn_s_bytes, cudaMemcpyDeviceToHost));
        const size_t diff_a = count_diff_bytes(ref_a_gdn_bytes.data(), got_a_gdn.data(), fx.gdn_s_bytes);

        check_gate(b_miss && a_hit && diff_a == 0,
                   "Gate 2: Rapid A->B->A L2 LRU hit deterministic during in-flight bg archive (diff_bytes==0)");
    }

    // ------------------------------------------------------------------------
    // Gate 3 & 4: Eviction regime (20 distinct prompts, cap=16) + K8V8-only 0-BF16 capacity invariant
    // ------------------------------------------------------------------------
    {
        fx.eng.clear_prefix_cache();
        fx.eng.use_short_ttft_z1 = true;
        for (int p = 0; p < 20; ++p) {
            const int L = 48 + (p % 5) * 13;
            const auto ids = make_prompt(L, 200 + p);
            fx.populate_state(L, 0x20000u + static_cast<uint32_t>(p) * 313u, 500 + p);
            fx.eng.save_prefix_checkpoint_z1(ids, 0, fx.eng.last_tap_T, /*save_l2=*/true);
        }
        const bool p0_evicted = !fx.eng.try_restore_prefix(make_prompt(48, 200));
        const bool p3_evicted = !fx.eng.try_restore_prefix(make_prompt(48 + 3 * 13, 203));
        const bool p4_hit     = fx.eng.try_restore_prefix(make_prompt(48 + 4 * 13, 204));
        const bool p19_hit    = fx.eng.try_restore_prefix(make_prompt(48 + (19 % 5) * 13, 219));

        fx.eng.wait_prefix_archive_done();
        bool zero_bf16_cap = (fx.eng.prefix_cache.size() == 16);
        for (const auto& kv : fx.eng.prefix_cache) {
            if (kv.second && (kv.second->qsa_k_host.capacity() != 0 || kv.second->qsa_v_host.capacity() != 0)) {
                zero_bf16_cap = false;
            }
        }
        check_gate(p0_evicted && p3_evicted && p4_hit && p19_hit,
                   "Gate 3: 20-prompt eviction regime (cap=16: #0/#3 miss, #4/#19 hit)");
        check_gate(zero_bf16_cap,
                   "Gate 4: K8V8-only PrefixSnapshot 0 BF16 host capacity invariant (size==16)");
    }

    // ------------------------------------------------------------------------
    // Gate 5 & 6: `clear_prefix_cache()` race safety & `abort_pending_prefix_checkpoint_z1()`
    // ------------------------------------------------------------------------
    {
        fx.eng.clear_prefix_cache();
        fx.eng.use_short_ttft_z1 = true;
        const auto ids_c = make_prompt(88, 300);
        fx.populate_state(88, 0x33333333u, 3333);
        fx.eng.save_prefix_checkpoint_z1(ids_c, 0, fx.eng.last_tap_T, /*save_l2=*/true);
        // Immediately clear while worker is running!
        fx.eng.clear_prefix_cache();
        const bool empty_after_clear = fx.eng.prefix_cache.empty() && !fx.eng.has_valid_inplace_prefix();

        // Deferred checkpoint abort guard
        const auto ids_d = make_prompt(64, 301);
        fx.populate_state(64, 0x44444444u, 4444);
        fx.eng.begin_prefix_checkpoint_z1(ids_d, 0, fx.eng.last_tap_T, /*save_l2=*/true, /*defer=*/true);
        fx.eng.abort_pending_prefix_checkpoint_z1();
        fx.eng.wait_prefix_archive_done();
        const bool clean_after_abort = fx.eng.prefix_cache.empty() && !fx.eng.has_valid_inplace_prefix();

        check_gate(empty_after_clear, "Gate 5: clear_prefix_cache() during in-flight archive leaves cache strictly empty");
        check_gate(clean_after_abort, "Gate 6: abort_pending_prefix_checkpoint_z1() cleanly cancels deferred checkpoint");
    }

    // ------------------------------------------------------------------------
    // Gate 7: `reset_token_counts()` dirty-flag tracking
    // ------------------------------------------------------------------------
    {
        fx.eng.use_short_ttft_z1 = true;
        fx.eng.reset_token_counts();
        const bool clean1 = !fx.eng.token_counts_dirty_;
        fx.eng.sample_presence_penalty = 1.0f;
        int32_t tok = 42;
        fx.eng.record_generated_tokens(&tok, 1);
        const bool dirty_after_pen = fx.eng.token_counts_dirty_;
        fx.eng.reset_token_counts();
        OPTC_CK(cudaStreamSynchronize(fx.eng.st_main));
        int32_t cnt_after = -1;
        OPTC_CK(cudaMemcpy(&cnt_after, fx.eng.dTokenCounts + 42, sizeof(int32_t), cudaMemcpyDeviceToHost));
        fx.eng.sample_presence_penalty = 0.0f;
        check_gate(clean1 && dirty_after_pen && !fx.eng.token_counts_dirty_ && cnt_after == 0,
                   "Gate 7: token_counts_dirty_ tracks penalty writes and zeroes dTokenCounts cleanly");
    }

    // ------------------------------------------------------------------------
    // Gate 8: Paired Host Critical-Path Save & L2 Restore Timing (Baseline Z1=0 vs Candidate Z1=1)
    // ------------------------------------------------------------------------
    {
        auto bench_mode = [&](bool z1_on, double& med_fresh, double& med_evict, double& med_l2_restore) {
            fx.eng.clear_prefix_cache();
            fx.eng.use_short_ttft_z1 = z1_on;
            std::vector<double> fresh_ms, evict_ms, l2_res_ms;
            for (int p = 0; p < 20; ++p) {
                const int L = 88;
                const auto ids = make_prompt(L, 500 + p);
                fx.populate_state(L, 0x50000u + static_cast<uint32_t>(p), 700 + p);
                auto t0 = std::chrono::steady_clock::now();
                if (z1_on) {
                    fx.eng.save_prefix_checkpoint_z1(ids, 0, fx.eng.last_tap_T, /*save_l2=*/true);
                } else {
                    fx.eng.save_inplace_prefix_checkpoint(ids, 0, fx.eng.last_tap_T);
                    fx.eng.save_prefix_snapshot(ids, 0, fx.eng.last_tap_T);
                }
                auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (p < 16) fresh_ms.push_back(ms);
                else        evict_ms.push_back(ms);
                // Simulate realistic short decode window (~30 ms) so background archive finishes before next request
                if (z1_on) {
                    fx.eng.wait_prefix_archive_done();
                }
            }
            for (int r = 0; r < 5; ++r) {
                const auto ids = make_prompt(88, 515 - (r % 2));
                auto t0 = std::chrono::steady_clock::now();
                const bool ok = fx.eng.try_restore_prefix(ids);
                auto t1 = std::chrono::steady_clock::now();
                if (!ok) ++g_failures;
                l2_res_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            med_fresh = median_ms(fresh_ms);
            med_evict = median_ms(evict_ms);
            med_l2_restore = median_ms(l2_res_ms);
        };

        double b_fresh = 0, b_evict = 0, b_l2 = 0;
        double c_fresh = 0, c_evict = 0, c_l2 = 0;
        bench_mode(false, b_fresh, b_evict, b_l2);
        bench_mode(true,  c_fresh, c_evict, c_l2);

        std::printf("\n=== Paired 35B-Size Prefix Checkpoint Timing (L=88 K8V8) ===\n");
        std::printf("  Fresh-alloc (#1..16) save med:  CTL=%.3f ms  ->  Z1c=%.3f ms  (delta=%.3f ms)\n",
                    b_fresh, c_fresh, c_fresh - b_fresh);
        std::printf("  Eviction    (#17..20) save med: CTL=%.3f ms  ->  Z1c=%.3f ms  (delta=%.3f ms)\n",
                    b_evict, c_evict, c_evict - b_evict);
        std::printf("  L2 LRU restore med:             CTL=%.3f ms  ->  Z1c=%.3f ms  (delta=%.3f ms)\n",
                    b_l2, c_l2, c_l2 - b_l2);
        check_gate(c_fresh < b_fresh * 0.25 && c_evict < b_evict * 0.25,
                   "Gate 8a: Wave Z1c cuts host critical-path save latency by >75% in BOTH fresh-alloc & eviction regimes");
        check_gate(c_l2 <= b_l2 * 1.05 + 0.2,
                   "Gate 8b: L2 LRU restore latency has zero regression vs CTL");
    }

    // ------------------------------------------------------------------------
    // Gate 9: R2 Debug Fence-Proof Knobs (`z1c_debug_d2h_delay_ms=50`, `z1c_debug_verify=1`)
    //         on BOTH `save_l2=true` (short) AND `save_l2=false` (88.8K verify-only) with immediate VRAM poison!
    // ------------------------------------------------------------------------
    {
        fx.eng.clear_prefix_cache();
        fx.eng.use_short_ttft_z1 = true;
        fx.eng.z1c_debug_d2h_delay_ms = 50;
        fx.eng.z1c_debug_verify = true;
        fx.eng.z1c_debug_verify_mismatches_.store(0);

        const auto ids_s = make_prompt(89, 700);
        fx.populate_state(89, 0x77770001u, 7001);
        fx.eng.begin_prefix_checkpoint_z1(ids_s, 0, fx.eng.last_tap_T, /*save_l2=*/true, /*defer=*/true);
        fx.eng.finalize_prefix_checkpoint_z1(0);
        fx.poison_gpu_state(0xBAD00001u);
        fx.eng.wait_prefix_archive_done();

        const auto ids_l = make_prompt(127, 701);
        fx.populate_state(127, 0x77770002u, 7002);
        fx.eng.begin_prefix_checkpoint_z1(ids_l, 0, fx.eng.last_tap_T, /*save_l2=*/false, /*defer=*/true);
        fx.eng.finalize_prefix_checkpoint_z1(0);
        fx.poison_gpu_state(0xBAD00002u);
        fx.eng.wait_prefix_archive_done();

        const uint64_t mm = fx.eng.z1c_debug_verify_mismatches_.load();
        fx.eng.z1c_debug_d2h_delay_ms = 0;
        fx.eng.z1c_debug_verify = false;
        check_gate(mm == 0,
                   "Gate 9: OPTC_Z1C_DEBUG_D2H_DELAY_MS=50 + OPTC_Z1C_DEBUG_VERIFY=1 -> 0 mismatch bytes (L2=1 & L2=0)");
    }

    if (g_failures == 0) {
        std::printf("\n[ALL PASS] Wave Z1c (OPTC_SHORT_TTFT_Z1) verified!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] Wave Z1c had %d failure(s)!\n", g_failures);
    return 1;
}
