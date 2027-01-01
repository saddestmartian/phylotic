// Cold-KV Parallel Ballot CLOCK Planner & Adaptive Streaming UVA Verification Suite
// Default mode: fast bit-exact parity, eviction/wrap-around/exhaustion/overflow edge cases,
// all 6 v2 codecs + Tier-3 indirection + adaptive UVA sweep, CUDA-Graph 10x replay determinism
// with dirty eviction + prepare_scatter parity + reset invalidation, and env parser contract.
// Optional `--bench [--json <path>]`: L2/L3-cold 64-set CUDA-Graph latency sweep on 1.05 GiB pinned UVA.

#include "cold_kv_deepselect.cuh"
#include "optc/cold_kv_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels::deepselect;

struct V1PlanSnapshot {
    std::vector<int32_t> hot_slots;
    std::vector<int32_t> blk_to_slot;
    std::vector<int32_t> slot_to_blk;
    std::vector<uint8_t> slot_ref;
    std::vector<uint8_t> slot_dirty;
    std::vector<int32_t> ev_slot;
    std::vector<int32_t> ev_blk;
    std::vector<int32_t> ms_slot;
    std::vector<int32_t> ms_blk;
    int32_t              hand = -1;
    int32_t              cnt[3] = {0, 0, 0};

    bool operator==(const V1PlanSnapshot& o) const {
        return cnt[0] == o.cnt[0] && cnt[1] == o.cnt[1] && cnt[2] == o.cnt[2] &&
               hand == o.hand && hot_slots == o.hot_slots &&
               blk_to_slot == o.blk_to_slot && slot_to_blk == o.slot_to_blk &&
               slot_ref == o.slot_ref && slot_dirty == o.slot_dirty &&
               ev_slot == o.ev_slot && ev_blk == o.ev_blk &&
               ms_slot == o.ms_slot && ms_blk == o.ms_blk;
    }
};

V1PlanSnapshot run_v1_plan_case(
    bool fast_kernel,
    int max_blocks, int hot_cap, int pm, int T, int B,
    const std::vector<int32_t>& init_b2s,
    const std::vector<int32_t>& init_s2b,
    const std::vector<uint8_t>& init_dirty,
    const std::vector<uint8_t>& init_ref,
    const std::vector<uint32_t>& init_pin,
    int32_t init_hand, uint32_t init_pg,
    const std::vector<int32_t>& h_pos,
    const std::vector<int32_t>& h_sp,
    int raw_miss_cap_override = -1
) {
    const int alloc_hot = std::max(1, hot_cap);
    const int raw_cap   = (raw_miss_cap_override > 0) ? raw_miss_cap_override : (T * B);

    DeepSelectLayerDesc desc{};
    desc.max_blocks           = max_blocks;
    desc.hot_cap              = hot_cap;
    desc.Hkv                  = 2;
    desc.raw_miss_cap         = raw_cap;
    desc.prefix_mirror_blocks = pm;

    CK(cudaMalloc(&desc.d_blk_to_slot,  static_cast<size_t>(max_blocks) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_slot_to_blk,  static_cast<size_t>(alloc_hot) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_slot_dirty,   static_cast<size_t>(alloc_hot) * sizeof(uint8_t)));
    CK(cudaMalloc(&desc.d_slot_ref,     static_cast<size_t>(alloc_hot) * sizeof(uint8_t)));
    CK(cudaMalloc(&desc.d_slot_pin_gen, static_cast<size_t>(alloc_hot) * sizeof(uint32_t)));
    CK(cudaMalloc(&desc.d_clock_hand,   sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_cur_pin_gen,  sizeof(uint32_t)));
    CK(cudaMalloc(&desc.d_evict_slot,   static_cast<size_t>(alloc_hot) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_evict_blk,    static_cast<size_t>(alloc_hot) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_miss_slot,    static_cast<size_t>(alloc_hot) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_miss_blk,     static_cast<size_t>(alloc_hot) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_raw_miss_idx, static_cast<size_t>(raw_cap) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_raw_miss_blk, static_cast<size_t>(raw_cap) * sizeof(int32_t)));
    CK(cudaMalloc(&desc.d_xfer_counts,  3 * sizeof(int32_t)));

    CK(cudaMemcpy(desc.d_blk_to_slot, init_b2s.data(), init_b2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (hot_cap > 0) {
        CK(cudaMemcpy(desc.d_slot_to_blk,  init_s2b.data(),   static_cast<size_t>(hot_cap) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(desc.d_slot_dirty,   init_dirty.data(), static_cast<size_t>(hot_cap), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(desc.d_slot_ref,     init_ref.data(),   static_cast<size_t>(hot_cap), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(desc.d_slot_pin_gen, init_pin.data(),   static_cast<size_t>(hot_cap) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(desc.d_clock_hand,  &init_hand, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(desc.d_cur_pin_gen, &init_pg,   sizeof(uint32_t), cudaMemcpyHostToDevice));

    int32_t *d_pos = nullptr, *d_sp = nullptr, *d_hs = nullptr;
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp,  T * B * sizeof(int32_t)));
    CK(cudaMalloc(&d_hs,  T * B * sizeof(int32_t)));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sp,  h_sp.data(),  T * B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hs, 0x7F, T * B * sizeof(int32_t)));

    if (fast_kernel) {
        deepselect_resolve_attention_plan_fast_kernel<<<1, 128>>>(desc, d_pos, d_sp, d_hs, T, B);
    } else {
        deepselect_resolve_attention_plan_kernel<<<1, 128>>>(desc, d_pos, d_sp, d_hs, T, B);
    }
    CK(cudaDeviceSynchronize());

    V1PlanSnapshot out{};
    out.hot_slots.resize(T * B);
    out.blk_to_slot.resize(max_blocks);
    out.slot_to_blk.resize(hot_cap);
    out.slot_ref.resize(hot_cap);
    out.slot_dirty.resize(hot_cap);
    CK(cudaMemcpy(out.cnt, desc.d_xfer_counts, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&out.hand, desc.d_clock_hand, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out.hot_slots.data(),   d_hs,               T * B * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out.blk_to_slot.data(), desc.d_blk_to_slot, static_cast<size_t>(max_blocks) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (hot_cap > 0) {
        CK(cudaMemcpy(out.slot_to_blk.data(), desc.d_slot_to_blk, static_cast<size_t>(hot_cap) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.slot_ref.data(),    desc.d_slot_ref,    static_cast<size_t>(hot_cap), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.slot_dirty.data(),  desc.d_slot_dirty,  static_cast<size_t>(hot_cap), cudaMemcpyDeviceToHost));
    }
    out.ev_slot.resize(out.cnt[0]); out.ev_blk.resize(out.cnt[0]);
    out.ms_slot.resize(out.cnt[1]); out.ms_blk.resize(out.cnt[1]);
    if (out.cnt[0] > 0) {
        CK(cudaMemcpy(out.ev_slot.data(), desc.d_evict_slot, out.cnt[0] * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.ev_blk.data(),  desc.d_evict_blk,  out.cnt[0] * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    if (out.cnt[1] > 0) {
        CK(cudaMemcpy(out.ms_slot.data(), desc.d_miss_slot, out.cnt[1] * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.ms_blk.data(),  desc.d_miss_blk,  out.cnt[1] * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    CK(cudaFree(d_pos)); CK(cudaFree(d_sp)); CK(cudaFree(d_hs));
    CK(cudaFree(desc.d_blk_to_slot));  CK(cudaFree(desc.d_slot_to_blk));
    CK(cudaFree(desc.d_slot_dirty));   CK(cudaFree(desc.d_slot_ref));
    CK(cudaFree(desc.d_slot_pin_gen)); CK(cudaFree(desc.d_clock_hand));
    CK(cudaFree(desc.d_cur_pin_gen));  CK(cudaFree(desc.d_evict_slot));
    CK(cudaFree(desc.d_evict_blk));    CK(cudaFree(desc.d_miss_slot));
    CK(cudaFree(desc.d_miss_blk));     CK(cudaFree(desc.d_raw_miss_idx));
    CK(cudaFree(desc.d_raw_miss_blk)); CK(cudaFree(desc.d_xfer_counts));
    return out;
}

// ============================================================================
// Suite 1: v1 Parallel Ballot CLOCK Parity & Exhaustive Edge Cases
// ============================================================================
void run_suite1_v1_planner_parity() {
    std::printf("[Suite 1] v1 Parallel Ballot CLOCK Parity & Edge Cases...\n");

    // 1a) n_miss == 0 fast path
    {
        const int max_blocks = 8192, hot_cap = 512, pm = 64, T = 1, B = 256;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 0);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) { s2b[s] = s; b2s[s] = s; }
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < B; ++k) sp[k] = k * 2;
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 123, 5u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 123, 5u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[0] != 0 || f_out.cnt[1] != 0 || f_out.hand != 123) {
            std::fprintf(stderr, "FAIL: Suite 1a (n_miss==0) mismatch!\n");
            std::exit(1);
        }
        std::printf("  1a) n_miss == 0 hot-hit path (0 evicts, 0 misses, hand unchanged): PASS\n");
    }

    // 1b) Dirty evictions (n_ev > 0) + full wrap-around + 2-pass ref sweep + duplicates + prefix mirror
    {
        const int max_blocks = 65536, hot_cap = 512, pm = 64, T = 4, B = 128;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 1);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) {
            const int32_t b = (s < pm) ? s : (pm + s * 3);
            s2b[s]   = b;
            b2s[b]   = s;
            ref[s]   = static_cast<uint8_t>((s % 11) == 0 ? 0 : 1);
            dirty[s] = static_cast<uint8_t>((s % 5) == 0 ? 1 : 0);
        }
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(T * B);
        std::mt19937 rng(42);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < B; ++k) {
                if (k < 20)      sp[t * B + k] = k;
                else if (k < 40) sp[t * B + k] = pm + ((k * 7) % (hot_cap - pm)) * 3;
                else if (k < 70) sp[t * B + k] = 20000 + (k - 40) * 5;
                else             sp[t * B + k] = 25000 + static_cast<int32_t>(rng() % 35000);
            }
        }
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, hot_cap - 37, 9u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, hot_cap - 37, 9u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[0] <= 0 || f_out.cnt[1] <= 0) {
            std::fprintf(stderr, "FAIL: Suite 1b mismatch! ser=(ev=%d,ms=%d,h=%d) fast=(ev=%d,ms=%d,h=%d)\n",
                         s_out.cnt[0], s_out.cnt[1], s_out.hand, f_out.cnt[0], f_out.cnt[1], f_out.hand);
            std::exit(1);
        }
        for (int b = 0; b < pm; ++b) {
            if (f_out.blk_to_slot[b] < 0) {
                std::fprintf(stderr, "FAIL: Suite 1b evicted prefix mirror block %d!\n", b);
                std::exit(1);
            }
        }
        std::printf("  1b) Dirty evict (%d) + wrap-around + 2-pass ref + dups + mirror (ms=%d, hand=%d): BIT-EXACT PASS\n",
                    f_out.cnt[0], f_out.cnt[1], f_out.hand);
    }

    // 1c) Non-128 hot_cap=64 overflow (n_uniq > hot_cap) -> zero leaked sentinels (< -1)
    {
        const int max_blocks = 2048, hot_cap = 64, pm = 8, T = 1, B = 128;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 1);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) { s2b[s] = s; b2s[s] = s; }
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < B; ++k) sp[k] = 100 + k;
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 50, 3u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 50, 3u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[2] != 1) {
            std::fprintf(stderr, "FAIL: Suite 1c (overflow hot_cap=64) mismatch! ser=(ms=%d,ov=%d,h=%d) fast=(ms=%d,ov=%d,h=%d)\n",
                         s_out.cnt[1], s_out.cnt[2], s_out.hand, f_out.cnt[1], f_out.cnt[2], f_out.hand);
            std::exit(1);
        }
        for (int32_t v : f_out.blk_to_slot) {
            if (v < -1) {
                std::fprintf(stderr, "FAIL: Suite 1c leaked negative sentinel %d in blk_to_slot!\n", v);
                std::exit(1);
            }
        }
        std::printf("  1c) Non-128 hot_cap=64 overflow (ms=%d/%d, ov=1, hand=%d, 0 leaked sentinels): BIT-EXACT PASS\n",
                    f_out.cnt[1], B, f_out.hand);
    }

    // 1d) CLOCK exhaustion where `(last_taken + 1) % hot_cap != initial_hand` (`0 < F < n_uniq`)
    {
        const int max_blocks = 4096, hot_cap = 128, pm = 32, T = 1, B = 128;
        const int init_hand = 20;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 1);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) {
            s2b[s] = s;
            b2s[s] = s;
            ref[s] = static_cast<uint8_t>((s % 3) != 0 ? 1 : 0);
            dirty[s] = static_cast<uint8_t>((s % 4) == 0 ? 1 : 0);
        }
        // Select 70 resident hits (pinned in step!) + 58 cold misses -> only 128 - 32(pm) - 70(hits) = 26 evictable slots (< 58)!
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < 70; ++k) sp[k] = 32 + k; // pins slots [32..101]; slots [102..127] (26 slots) are evictable!
        for (int k = 70; k < B; ++k) sp[k] = 500 + (k - 70);
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, init_hand, 7u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, init_hand, 7u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[2] != 1 || f_out.cnt[1] != 26 || f_out.hand == init_hand) {
            std::fprintf(stderr, "FAIL: Suite 1d (CLOCK exhaustion hand) mismatch! ser=(ms=%d,ov=%d,h=%d) fast=(ms=%d,ov=%d,h=%d)\n",
                         s_out.cnt[1], s_out.cnt[2], s_out.hand, f_out.cnt[1], f_out.cnt[2], f_out.hand);
            std::exit(1);
        }
        for (int32_t v : f_out.blk_to_slot) {
            if (v < -1) {
                std::fprintf(stderr, "FAIL: Suite 1d leaked sentinel %d!\n", v);
                std::exit(1);
            }
        }
        std::printf("  1d) CLOCK exhaustion 0<F=%d<n_uniq (hand=%d != init=%d, ov=1): BIT-EXACT PASS\n",
                    f_out.cnt[1], f_out.hand, init_hand);
    }

    // 1e) Non-128 hot_cap=96 with `0 < n_uniq < free_slots` (wrap-around, no overflow)
    {
        const int max_blocks = 2048, hot_cap = 96, pm = 16, T = 1, B = 64;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 1);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) {
            s2b[s] = s; b2s[s] = s;
            ref[s] = static_cast<uint8_t>((s % 5) == 0 ? 0 : 1);
            dirty[s] = static_cast<uint8_t>((s % 3) == 0 ? 1 : 0);
        }
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < 24; ++k) sp[k] = k;
        for (int k = 24; k < B; ++k) sp[k] = 300 + k; // 40 misses < 72 free slots
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 77, 2u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 77, 2u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[2] != 0 || f_out.cnt[1] != 40) {
            std::fprintf(stderr, "FAIL: Suite 1e (hot_cap=96 no-overflow) mismatch!\n");
            std::exit(1);
        }
        std::printf("  1e) Non-128 hot_cap=96 wrap (ms=%d, ev=%d, ov=0, hand=%d): BIT-EXACT PASS\n",
                    f_out.cnt[1], f_out.cnt[0], f_out.hand);
    }

    // 1f) hot_cap == 0 degenerate guard
    {
        const int max_blocks = 512, hot_cap = 0, pm = 0, T = 1, B = 32;
        std::vector<int32_t> b2s(max_blocks, -1), s2b;
        std::vector<uint8_t> dirty, ref;
        std::vector<uint32_t> pin;
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < B; ++k) sp[k] = 10 + k;
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 0, 1u, pos, sp);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 0, 1u, pos, sp);
        if (!(s_out == f_out) || f_out.cnt[0] != 0 || f_out.cnt[1] != 0 || f_out.cnt[2] != 1) {
            std::fprintf(stderr, "FAIL: Suite 1f (hot_cap==0) mismatch!\n");
            std::exit(1);
        }
        for (int32_t v : f_out.blk_to_slot) {
            if (v != -1) {
                std::fprintf(stderr, "FAIL: Suite 1f hot_cap==0 corrupted blk_to_slot=%d!\n", v);
                std::exit(1);
            }
        }
        std::printf("  1f) hot_cap == 0 degenerate guard (ev=0, ms=0, ov=1, 0 leaks): BIT-EXACT PASS\n");
    }

    // 1g) raw_total > raw_miss_cap truncation parity
    {
        const int max_blocks = 4096, hot_cap = 256, pm = 16, T = 1, B = 128, raw_cap = 32;
        std::vector<int32_t> b2s(max_blocks, -1), s2b(hot_cap, -1);
        std::vector<uint8_t> dirty(hot_cap, 0), ref(hot_cap, 0);
        std::vector<uint32_t> pin(hot_cap, 1u);
        for (int s = 0; s < hot_cap; ++s) { s2b[s] = s; b2s[s] = s; }
        std::vector<int32_t> pos(T, max_blocks * 4 - 1), sp(B);
        for (int k = 0; k < 20; ++k) sp[k] = k;
        for (int k = 20; k < B; ++k) sp[k] = 500 + k; // 108 misses > raw_cap=32!
        const auto s_out = run_v1_plan_case(false, max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 40, 4u, pos, sp, raw_cap);
        const auto f_out = run_v1_plan_case(true,  max_blocks, hot_cap, pm, T, B, b2s, s2b, dirty, ref, pin, 40, 4u, pos, sp, raw_cap);
        if (!(s_out == f_out) || f_out.cnt[1] != raw_cap || f_out.cnt[2] != 1) {
            std::fprintf(stderr, "FAIL: Suite 1g (raw_total > raw_miss_cap) mismatch!\n");
            std::exit(1);
        }
        std::printf("  1g) raw_total > raw_miss_cap=%d truncation (ms=%d, ov=1): BIT-EXACT PASS\n",
                    raw_cap, f_out.cnt[1]);
    }
}

// ============================================================================
// Suite 2: v2 Parallel Ballot CLOCK + Adaptive Streaming UVA Across All 6 Codecs,
//          Batched bs=8, Non-128 hot_cap Dirty Eviction, Tier-3 Indirection & UVA Sweep
// ============================================================================
void run_suite2_v2_all_codecs_and_batch() {
    std::printf("[Suite 2] v2 Parallel Ballot CLOCK + Streaming UVA (All 6 Codecs, Tier-3, Exhaustive State)...\n");

    const struct { const char* name; ColdKvCodec codec; } codecs[6] = {
        {"K8V8_4TOK_H2",        ColdKvCodec::K8V8_4TOK_H2},
        {"K4V4_4TOK_H2",        ColdKvCodec::K4V4_4TOK_H2},
        {"DEFECT544_4TOK_H2",   ColdKvCodec::DEFECT544_4TOK_H2},
        {"NANO_K8V8_8TOK_H1",   ColdKvCodec::NANO_K8V8_8TOK_H1},
        {"NANO_K4V4_8TOK_H1",   ColdKvCodec::NANO_K4V4_8TOK_H1},
        {"NANO_DEFECT_8TOK_H1", ColdKvCodec::NANO_DEFECT_8TOK_H1},
    };

    for (const auto& c : codecs) {
        const auto spec = get_cold_kv_codec_spec(c.codec);
        const int bs = 8;
        const int topk = 32;
        const int blks_per_req = 128;
        const int max_blocks = bs * blks_per_req;
        const int hot_cap = (1 << spec.page_shift) * 2;

        struct V2Snap {
            std::vector<uint8_t> kv;
            std::vector<float>   sc;
            std::vector<int32_t> hs;
            std::vector<int32_t> prev;
            std::vector<int32_t> b2s;
            std::vector<int32_t> s2b;
            std::vector<uint8_t> sref;
            std::vector<uint8_t> sdir;
            int32_t              hand = -1;
            int32_t              xc_act[3]{};
            int32_t              xc_skp[3]{};
        };

        auto run_v2 = [&](bool fast_mode) -> V2Snap {
            set_fast_uva_enabled_override_for_test(fast_mode ? 1 : 0);
            optc::ColdKvStore store;
            store.init_v2(1, spec, max_blocks, hot_cap, bs, topk, hot_cap, /*stride_s=*/2);

            const size_t kv_tot = static_cast<size_t>(max_blocks) * spec.Hkv * spec.kv_blk_bytes;
            for (size_t i = 0; i < kv_tot; ++i) {
                store.layers[0].h_kv[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);
            }
            if (spec.sc_floats > 0) {
                const size_t sc_tot = static_cast<size_t>(max_blocks) * spec.Hkv * spec.sc_floats;
                for (size_t i = 0; i < sc_tot; ++i) {
                    store.layers[0].h_sc[i] = static_cast<float>((i % 251) + 1) * 0.0625f;
                }
            }

            uint8_t* d_hot_kv = nullptr;
            float*   d_hot_sc = nullptr;
            const size_t hot_kv_bytes  = static_cast<size_t>(hot_cap) * spec.Hkv * spec.kv_blk_bytes;
            const size_t hot_sc_floats = static_cast<size_t>(hot_cap) * spec.Hkv * spec.sc_floats;
            CK(cudaMalloc(&d_hot_kv, hot_kv_bytes));
            CK(cudaMemset(d_hot_kv, 0x5A, hot_kv_bytes));
            if (hot_sc_floats > 0) {
                CK(cudaMalloc(&d_hot_sc, hot_sc_floats * sizeof(float)));
                CK(cudaMemset(d_hot_sc, 0, hot_sc_floats * sizeof(float)));
            }

            std::vector<int32_t> h_bases(bs), h_vk(bs), h_sel(bs * topk);
            for (int b = 0; b < bs; ++b) {
                h_bases[b] = b * blks_per_req;
                h_vk[b]    = (b == 3) ? 16 : topk;
                for (int k = 0; k < topk; ++k) {
                    const int pg = (k * 3 + b * 5) % blks_per_req;
                    h_sel[b * topk + k] = (pg << spec.blk_shift) + (k & ((1 << spec.blk_shift) - 1));
                }
            }
            int32_t *d_bases = nullptr, *d_vk = nullptr, *d_sel = nullptr;
            CK(cudaMalloc(&d_bases, bs * sizeof(int32_t)));
            CK(cudaMalloc(&d_vk,    bs * sizeof(int32_t)));
            CK(cudaMalloc(&d_sel,   bs * topk * sizeof(int32_t)));
            CK(cudaMemcpy(d_bases, h_bases.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vk,    h_vk.data(),    bs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sel,   h_sel.data(),   bs * topk * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Scatter dirty blocks first, then fill & wrap hot_cap across two active steps to trigger dirty eviction!
            std::vector<int32_t> h_pos(bs), h_rid(bs);
            for (int b = 0; b < bs; ++b) { h_pos[b] = (b * 4) << spec.tok_shift; h_rid[b] = b; }
            int32_t *d_pos = nullptr, *d_rid = nullptr;
            CK(cudaMalloc(&d_pos, bs * sizeof(int32_t)));
            CK(cudaMalloc(&d_rid, bs * sizeof(int32_t)));
            CK(cudaMemcpy(d_pos, h_pos.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_rid, h_rid.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));
            store.prepare_scatter_slots_v2_gpu(0, d_pos, d_rid, d_bases, bs, d_hot_kv, d_hot_sc, nullptr);

            V2Snap out{};
            store.prefetch_plan_v2_gpu(0, d_sel, d_vk, d_bases, store.d_sparse_hot_slots, bs, topk, d_hot_kv, d_hot_sc, nullptr, 2, nullptr, 0);
            store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
            store.wait_io_v2_gpu(0, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(out.xc_act, store.d_ds_xfer_counts, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));

            // Advance GPU step counter 0 -> 1 and poison d_sparse_hot_slots so StrideKV (s=2) genuinely skips and restores prev_hot_slots!
            launch_deepselect_v2_advance_step(store.d_v2_step_idx, nullptr, 1);
            CK(cudaMemset(store.d_sparse_hot_slots, 0x7F, static_cast<size_t>(bs) * topk * sizeof(int32_t)));
            store.prefetch_plan_v2_gpu(0, d_sel, d_vk, d_bases, store.d_sparse_hot_slots, bs, topk, d_hot_kv, d_hot_sc, nullptr, 2, nullptr, 1);
            store.launch_io_async_v2_gpu(0, d_hot_kv, d_hot_sc);
            store.wait_io_v2_gpu(0, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(out.xc_skp, store.d_ds_xfer_counts, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));

            out.kv.resize(hot_kv_bytes);
            out.sc.resize(hot_sc_floats);
            out.hs.resize(bs * topk);
            out.prev.resize(bs * topk);
            out.b2s.resize(max_blocks);
            out.s2b.resize(hot_cap);
            out.sref.resize(hot_cap);
            out.sdir.resize(hot_cap);
            CK(cudaMemcpy(out.kv.data(), d_hot_kv, hot_kv_bytes, cudaMemcpyDeviceToHost));
            if (hot_sc_floats > 0) CK(cudaMemcpy(out.sc.data(), d_hot_sc, hot_sc_floats * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.hs.data(),   store.d_sparse_hot_slots,        bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.prev.data(), store.d_v2_prev_hot_slots,       bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.b2s.data(),  store.layers[0].d_blk_to_slot,   max_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.s2b.data(),  store.layers[0].d_slot_to_blk,   hot_cap * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.sref.data(), store.layers[0].d_slot_ref,      hot_cap, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.sdir.data(), store.layers[0].d_slot_dirty,    hot_cap, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&out.hand,       store.layers[0].d_clock_hand,    sizeof(int32_t), cudaMemcpyDeviceToHost));

            CK(cudaFree(d_pos)); CK(cudaFree(d_rid));
            CK(cudaFree(d_bases)); CK(cudaFree(d_vk)); CK(cudaFree(d_sel));
            if (d_hot_sc) CK(cudaFree(d_hot_sc));
            CK(cudaFree(d_hot_kv));
            return out;
        };

        const auto leg = run_v2(false);
        const auto fst = run_v2(true);
        set_fast_uva_enabled_override_for_test(-1);

        const bool state_eq =
            leg.kv == fst.kv && leg.sc == fst.sc && leg.hs == fst.hs && leg.prev == fst.prev &&
            fst.hs == fst.prev &&
            leg.b2s == fst.b2s && leg.s2b == fst.s2b && leg.sref == fst.sref && leg.sdir == fst.sdir &&
            leg.hand == fst.hand &&
            leg.xc_act[0] == fst.xc_act[0] && leg.xc_act[1] == fst.xc_act[1] && leg.xc_act[2] == fst.xc_act[2] &&
            leg.xc_skp[0] == 0 && leg.xc_skp[1] == 0 && leg.xc_skp[2] == 0 &&
            fst.xc_skp[0] == 0 && fst.xc_skp[1] == 0 && fst.xc_skp[2] == 0;
        if (!state_eq) {
            std::fprintf(stderr,
                "FAIL: Suite 2 codec %s full-state parity mismatch!\n"
                "  eq: kv=%d sc=%d hs=%d prev=%d b2s=%d s2b=%d sref=%d sdir=%d hand=%d(%d vs %d)\n"
                "  xc_act: leg=(%d,%d,%d) fst=(%d,%d,%d)  xc_skp: fst=(%d,%d,%d)\n",
                c.name,
                int(leg.kv == fst.kv), int(leg.sc == fst.sc), int(leg.hs == fst.hs), int(leg.prev == fst.prev),
                int(leg.b2s == fst.b2s), int(leg.s2b == fst.s2b), int(leg.sref == fst.sref), int(leg.sdir == fst.sdir),
                int(leg.hand == fst.hand), leg.hand, fst.hand,
                leg.xc_act[0], leg.xc_act[1], leg.xc_act[2],
                fst.xc_act[0], fst.xc_act[1], fst.xc_act[2],
                fst.xc_skp[0], fst.xc_skp[1], fst.xc_skp[2]);
            auto dump_first_i32 = [](const char* tag, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    if (a[i] != b[i]) {
                        std::fprintf(stderr, "  first %s diff @ %zu: leg=%d fst=%d\n", tag, i, a[i], b[i]);
                        return;
                    }
                }
            };
            auto dump_first_u8 = [](const char* tag, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    if (a[i] != b[i]) {
                        std::fprintf(stderr, "  first %s diff @ %zu: leg=%u fst=%u\n", tag, i, unsigned(a[i]), unsigned(b[i]));
                        return;
                    }
                }
            };
            dump_first_i32("hs",   leg.hs,   fst.hs);
            dump_first_i32("prev", leg.prev, fst.prev);
            dump_first_i32("b2s",  leg.b2s,  fst.b2s);
            dump_first_i32("s2b",  leg.s2b,  fst.s2b);
            dump_first_u8("sref",  leg.sref, fst.sref);
            dump_first_u8("sdir",  leg.sdir, fst.sdir);
            dump_first_u8("kv",    leg.kv,   fst.kv);
            std::exit(1);
        }
        for (int32_t v : fst.b2s) {
            if (v < -1) {
                std::fprintf(stderr, "FAIL: Suite 2 codec %s leaked sentinel %d!\n", c.name, v);
                std::exit(1);
            }
        }
        std::printf("  %-20s (bs=%d, ms=%d, ev=%d, ov=%d, hand=%d): 0-BIT FULL-STATE PASS\n",
                    c.name, bs, fst.xc_act[1], fst.xc_act[0], fst.xc_act[2], fst.hand);
    }

    // 2b) Non-128 hot_cap=192 v2 dirty eviction + exhaustion clock_hand parity
    {
        const int max_blocks = 1024, hot_cap = 192, bs = 2, topk = 128;
        auto run_non128_v2 = [&](bool fast_k, std::vector<int32_t>& b2s, std::vector<int32_t>& hs,
                                 std::vector<int32_t>& ev_b, int32_t& hand, int32_t xc[3]) {
            DeepSelectV2LayerDesc d{};
            d.max_blocks = max_blocks; d.hot_cap = hot_cap; d.Hkv = 2; d.raw_miss_cap = bs * topk;
            d.kv_blk_bytes = 2048; d.sc_floats = 8; d.blk_shift = 0; d.tok_shift = 2; d.page_shift = 7;
            CK(cudaMalloc(&d.d_blk_to_slot,  max_blocks * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_slot_to_blk,  hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_slot_dirty,   hot_cap));
            CK(cudaMalloc(&d.d_slot_ref,     hot_cap));
            CK(cudaMalloc(&d.d_slot_pin_gen, hot_cap * sizeof(uint32_t)));
            CK(cudaMalloc(&d.d_clock_hand,   sizeof(int32_t)));
            CK(cudaMalloc(&d.d_cur_pin_gen,  sizeof(uint32_t)));
            CK(cudaMalloc(&d.d_evict_slot,   hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_evict_blk,    hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_miss_slot,    hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_miss_blk,     hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_raw_miss_idx, bs * topk * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_raw_miss_blk, bs * topk * sizeof(int32_t)));
            CK(cudaMalloc(&d.d_xfer_counts,  3 * sizeof(int32_t)));

            std::vector<int32_t> ib2s(max_blocks, -1), is2b(hot_cap);
            std::vector<uint8_t> idir(hot_cap), iref(hot_cap);
            std::vector<uint32_t> ipin(hot_cap, 1u);
            for (int s = 0; s < hot_cap; ++s) {
                is2b[s] = s; ib2s[s] = s;
                idir[s] = static_cast<uint8_t>((s % 3) == 0 ? 1 : 0);
                iref[s] = static_cast<uint8_t>((s % 4) != 0 ? 1 : 0);
            }
            int32_t ih = 150; uint32_t ipg = 4u;
            CK(cudaMemcpy(d.d_blk_to_slot, ib2s.data(), max_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_slot_to_blk, is2b.data(), hot_cap * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_slot_dirty,  idir.data(), hot_cap, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_slot_ref,    iref.data(), hot_cap, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_slot_pin_gen, ipin.data(), hot_cap * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_clock_hand, &ih, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.d_cur_pin_gen, &ipg, sizeof(uint32_t), cudaMemcpyHostToDevice));

            // 100 hits + 156 unique misses > 92 free slots -> triggers dirty evictions + wrap + exhaustion!
            std::vector<int32_t> sel(bs * topk);
            for (int i = 0; i < 100; ++i) sel[i] = i;
            for (int i = 100; i < bs * topk; ++i) sel[i] = 300 + (i - 100);
            int32_t *d_sel = nullptr, *d_hs = nullptr;
            CK(cudaMalloc(&d_sel, bs * topk * sizeof(int32_t)));
            CK(cudaMalloc(&d_hs,  bs * topk * sizeof(int32_t)));
            CK(cudaMemcpy(d_sel, sel.data(), bs * topk * sizeof(int32_t), cudaMemcpyHostToDevice));

            if (fast_k) {
                deepselect_v2_prefetch_plan_fast_kernel<<<1, 128>>>(d, d_sel, nullptr, nullptr, d_hs, nullptr, bs, topk, 1, nullptr, 0, nullptr);
            } else {
                deepselect_v2_prefetch_plan_kernel<<<1, 128>>>(d, d_sel, nullptr, nullptr, d_hs, nullptr, bs, topk, 1, nullptr, 0, nullptr);
            }
            CK(cudaDeviceSynchronize());

            b2s.resize(max_blocks); hs.resize(bs * topk);
            CK(cudaMemcpy(xc, d.d_xfer_counts, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&hand, d.d_clock_hand, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b2s.data(), d.d_blk_to_slot, max_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs.data(), d_hs, bs * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
            ev_b.resize(xc[0]);
            if (xc[0] > 0) CK(cudaMemcpy(ev_b.data(), d.d_evict_blk, xc[0] * sizeof(int32_t), cudaMemcpyDeviceToHost));

            CK(cudaFree(d_sel)); CK(cudaFree(d_hs));
            CK(cudaFree(d.d_blk_to_slot)); CK(cudaFree(d.d_slot_to_blk));
            CK(cudaFree(d.d_slot_dirty));  CK(cudaFree(d.d_slot_ref));
            CK(cudaFree(d.d_slot_pin_gen)); CK(cudaFree(d.d_clock_hand));
            CK(cudaFree(d.d_cur_pin_gen)); CK(cudaFree(d.d_evict_slot));
            CK(cudaFree(d.d_evict_blk));   CK(cudaFree(d.d_miss_slot));
            CK(cudaFree(d.d_miss_blk));    CK(cudaFree(d.d_raw_miss_idx));
            CK(cudaFree(d.d_raw_miss_blk)); CK(cudaFree(d.d_xfer_counts));
        };
        std::vector<int32_t> lb2s, fb2s, lhs, fhs, lev, fev;
        int32_t lhand = -1, fhand = -1, lxc[3]{}, fxc[3]{};
        run_non128_v2(false, lb2s, lhs, lev, lhand, lxc);
        run_non128_v2(true,  fb2s, fhs, fev, fhand, fxc);
        if (lb2s != fb2s || lhs != fhs || lev != fev || lhand != fhand ||
            lxc[0] != fxc[0] || lxc[1] != fxc[1] || lxc[2] != fxc[2] || fxc[0] <= 0 || fxc[2] != 1) {
            std::fprintf(stderr, "FAIL: Suite 2b (v2 non-128 dirty+exhaust) mismatch! l=(%d,%d,%d,h=%d) f=(%d,%d,%d,h=%d)\n",
                         lxc[0], lxc[1], lxc[2], lhand, fxc[0], fxc[1], fxc[2], fhand);
            std::exit(1);
        }
        std::printf("  2b) v2 non-128 hot_cap=192 dirty evict (%d) + exhaustion (ms=%d, ov=1, hand=%d): BIT-EXACT PASS\n",
                    fxc[0], fxc[1], fhand);
    }

    // 2c) Tier-3 `d_blk_to_ram_slot != nullptr` + v2 adaptive UVA sweep over n_ld in {0, 1, 64, 110, 220}
    {
        const struct { const char* name; ColdKvCodec codec; } sweep_codecs[3] = {
            {"K8V8_4TOK_H2",      ColdKvCodec::K8V8_4TOK_H2},
            {"DEFECT544_4TOK_H2", ColdKvCodec::DEFECT544_4TOK_H2},
            {"NANO_K8V8_8TOK_H1", ColdKvCodec::NANO_K8V8_8TOK_H1},
        };
        const int max_blocks = 1024, ram_blocks = 512, hot_cap = 256;
        for (const auto& sc : sweep_codecs) {
            const auto spec = get_cold_kv_codec_spec(sc.codec);
            const size_t blk_kv_b = static_cast<size_t>(spec.Hkv) * spec.kv_blk_bytes;
            const size_t blk_sc_f = static_cast<size_t>(spec.Hkv) * spec.sc_floats;

            uint8_t* h_kv = nullptr; float* h_sc = nullptr;
            uint8_t* d_uva_kv = nullptr; float* d_uva_sc = nullptr;
            CK(cudaHostAlloc(&h_kv, static_cast<size_t>(ram_blocks) * blk_kv_b, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer(&d_uva_kv, h_kv, 0));
            for (size_t i = 0; i < static_cast<size_t>(ram_blocks) * blk_kv_b; ++i) h_kv[i] = static_cast<uint8_t>((i * 53 + 11) & 0xFF);
            if (blk_sc_f > 0) {
                CK(cudaHostAlloc(&h_sc, static_cast<size_t>(max_blocks) * blk_sc_f * sizeof(float), cudaHostAllocMapped));
                CK(cudaHostGetDevicePointer(&d_uva_sc, h_sc, 0));
                for (size_t i = 0; i < static_cast<size_t>(max_blocks) * blk_sc_f; ++i) h_sc[i] = static_cast<float>((i % 131) + 1) * 0.125f;
            }

            std::vector<int32_t> h_b2r(max_blocks, -1);
            for (int b = 0; b < max_blocks; ++b) h_b2r[b] = (b * 7 + 3) % ram_blocks;
            int32_t *d_b2r = nullptr, *d_ms_slot = nullptr, *d_ms_blk = nullptr, *d_xc = nullptr;
            CK(cudaMalloc(&d_b2r, max_blocks * sizeof(int32_t)));
            CK(cudaMemcpy(d_b2r, h_b2r.data(), max_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ms_slot, hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d_ms_blk,  hot_cap * sizeof(int32_t)));
            CK(cudaMalloc(&d_xc, 3 * sizeof(int32_t)));

            const size_t hot_kv_b = static_cast<size_t>(hot_cap) * blk_kv_b;
            const size_t hot_sc_f = static_cast<size_t>(hot_cap) * blk_sc_f;
            uint8_t *d_ref_kv = nullptr, *d_fst_kv = nullptr;
            float   *d_ref_sc = nullptr, *d_fst_sc = nullptr;
            CK(cudaMalloc(&d_ref_kv, hot_kv_b)); CK(cudaMalloc(&d_fst_kv, hot_kv_b));
            if (hot_sc_f > 0) { CK(cudaMalloc(&d_ref_sc, hot_sc_f * sizeof(float))); CK(cudaMalloc(&d_fst_sc, hot_sc_f * sizeof(float))); }
            std::vector<uint8_t> rkv(hot_kv_b), fkv(hot_kv_b);
            std::vector<float>   rsc(hot_sc_f), fsc(hot_sc_f);

            for (int n_ld : {0, 1, 64, 110, 220}) {
                std::vector<int32_t> h_ms(n_ld), h_mb(n_ld);
                for (int i = 0; i < n_ld; ++i) { h_ms[i] = i % hot_cap; h_mb[i] = (i * 3 + 17) % max_blocks; }
                if (n_ld > 0) {
                    CK(cudaMemcpy(d_ms_slot, h_ms.data(), n_ld * sizeof(int32_t), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_ms_blk,  h_mb.data(), n_ld * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                int32_t xc[3] = {0, n_ld, 0};
                CK(cudaMemcpy(d_xc, xc, sizeof(xc), cudaMemcpyHostToDevice));
                CK(cudaMemset(d_ref_kv, 0xA5, hot_kv_b)); CK(cudaMemset(d_fst_kv, 0xA5, hot_kv_b));
                if (hot_sc_f > 0) { CK(cudaMemset(d_ref_sc, 0, hot_sc_f * sizeof(float))); CK(cudaMemset(d_fst_sc, 0, hot_sc_f * sizeof(float))); }

                DeepSelectV2LayerDesc d{};
                d.d_host_kv_uva = d_uva_kv; d.d_host_sc_uva = d_uva_sc;
                d.d_miss_slot = d_ms_slot; d.d_miss_blk = d_ms_blk; d.d_xfer_counts = d_xc;
                d.d_blk_to_ram_slot = d_b2r; // Exercises Tier-3 KV indirection vs logical scale indexing!
                d.max_blocks = max_blocks; d.hot_cap = hot_cap;
                d.Hkv = spec.Hkv; d.kv_blk_bytes = spec.kv_blk_bytes; d.sc_floats = spec.sc_floats; d.page_shift = spec.page_shift;

                d.d_hot_kv = d_ref_kv; d.d_hot_sc = d_ref_sc;
                deepselect_v2_uva_load_kernel<<<kUvaCopyCtas, 128>>>(d);
                d.d_hot_kv = d_fst_kv; d.d_hot_sc = d_fst_sc;
                deepselect_v2_uva_load_fast_kernel<<<kUvaFastCopyCtas, 128>>>(d);
                CK(cudaDeviceSynchronize());

                CK(cudaMemcpy(rkv.data(), d_ref_kv, hot_kv_b, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(fkv.data(), d_fst_kv, hot_kv_b, cudaMemcpyDeviceToHost));
                if (hot_sc_f > 0) {
                    CK(cudaMemcpy(rsc.data(), d_ref_sc, hot_sc_f * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(fsc.data(), d_fst_sc, hot_sc_f * sizeof(float), cudaMemcpyDeviceToHost));
                }
                if (rkv != fkv || rsc != fsc) {
                    std::fprintf(stderr, "FAIL: Suite 2c Tier-3 v2 UVA %s n_ld=%d mismatch!\n", sc.name, n_ld);
                    std::exit(1);
                }
            }
            std::printf("  2c) Tier-3 v2 UVA %-18s n_ld={0,1,64,110,220}: 0-BIT EXACT PASS\n", sc.name);

            if (d_fst_sc) CK(cudaFree(d_fst_sc)); if (d_ref_sc) CK(cudaFree(d_ref_sc));
            CK(cudaFree(d_fst_kv)); CK(cudaFree(d_ref_kv));
            CK(cudaFree(d_xc)); CK(cudaFree(d_ms_blk)); CK(cudaFree(d_ms_slot)); CK(cudaFree(d_b2r));
            if (h_sc) CK(cudaFreeHost(h_sc)); CK(cudaFreeHost(h_kv));
        }
    }
}

// ============================================================================
// Suite 3: v1 Adaptive-CTA Streaming UVA Parity (`n_ld in {0, 1, 64, 110, 220}`, Hkv={1, 2})
// ============================================================================
void run_suite3_adaptive_uva_parity() {
    std::printf("[Suite 3] v1 Adaptive-CTA Streaming UVA Parity (n_ld in {0, 1, 64, 110, 220}, Hkv={1, 2})...\n");
    const int max_blocks = 4096, hot_cap = 512;
    for (int Hkv : {1, 2}) {
        const size_t blk_kv_b = static_cast<size_t>(Hkv) * 2048ULL;
        const size_t blk_sc_f = static_cast<size_t>(Hkv) * 8ULL;

        uint8_t* h_kv = nullptr; float* h_sc = nullptr;
        uint8_t* d_uva_kv = nullptr; float* d_uva_sc = nullptr;
        CK(cudaHostAlloc(&h_kv, static_cast<size_t>(max_blocks) * blk_kv_b, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_sc, static_cast<size_t>(max_blocks) * blk_sc_f * sizeof(float), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_uva_kv, h_kv, 0));
        CK(cudaHostGetDevicePointer(&d_uva_sc, h_sc, 0));
        for (size_t i = 0; i < static_cast<size_t>(max_blocks) * blk_kv_b; ++i) h_kv[i] = static_cast<uint8_t>((i * 41 + 7) & 0xFF);
        for (size_t i = 0; i < static_cast<size_t>(max_blocks) * blk_sc_f; ++i) h_sc[i] = static_cast<float>((i % 97) + 1) * 0.125f;

        uint8_t *d_ref_kv = nullptr, *d_fst_kv = nullptr;
        float   *d_ref_sc = nullptr, *d_fst_sc = nullptr;
        int32_t *d_ms_slot = nullptr, *d_ms_blk = nullptr, *d_xc = nullptr;
        CK(cudaMalloc(&d_ref_kv, static_cast<size_t>(hot_cap) * blk_kv_b));
        CK(cudaMalloc(&d_fst_kv, static_cast<size_t>(hot_cap) * blk_kv_b));
        CK(cudaMalloc(&d_ref_sc, static_cast<size_t>(hot_cap) * blk_sc_f * sizeof(float)));
        CK(cudaMalloc(&d_fst_sc, static_cast<size_t>(hot_cap) * blk_sc_f * sizeof(float)));
        CK(cudaMalloc(&d_ms_slot, hot_cap * sizeof(int32_t)));
        CK(cudaMalloc(&d_ms_blk,  hot_cap * sizeof(int32_t)));
        CK(cudaMalloc(&d_xc, 3 * sizeof(int32_t)));

        std::vector<uint8_t> rkv(static_cast<size_t>(hot_cap) * blk_kv_b), fkv(rkv.size());
        std::vector<float>   rsc(static_cast<size_t>(hot_cap) * blk_sc_f), fsc(rsc.size());

        for (int n_ld : {0, 1, 64, 110, 220}) {
            std::vector<int32_t> h_ms(n_ld), h_mb(n_ld);
            for (int i = 0; i < n_ld; ++i) {
                h_ms[i] = (i * 13) % hot_cap;
                h_mb[i] = (i * 17 + 3) % max_blocks;
            }
            if (n_ld > 0) {
                CK(cudaMemcpy(d_ms_slot, h_ms.data(), n_ld * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_ms_blk,  h_mb.data(), n_ld * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            int32_t xc[3] = {0, n_ld, 0};
            CK(cudaMemcpy(d_xc, xc, sizeof(xc), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_ref_kv, 0xCC, rkv.size()));
            CK(cudaMemset(d_fst_kv, 0xCC, fkv.size()));
            CK(cudaMemset(d_ref_sc, 0, rsc.size() * sizeof(float)));
            CK(cudaMemset(d_fst_sc, 0, fsc.size() * sizeof(float)));

            DeepSelectLayerDesc d{};
            d.d_host_kv_uva = d_uva_kv; d.d_host_sc_uva = d_uva_sc;
            d.d_miss_slot = d_ms_slot; d.d_miss_blk = d_ms_blk; d.d_xfer_counts = d_xc;
            d.max_blocks = max_blocks; d.hot_cap = hot_cap; d.Hkv = Hkv;

            d.d_hot_kv = d_ref_kv; d.d_hot_sc = d_ref_sc;
            deepselect_uva_load_kernel<<<kUvaCopyCtas, 128>>>(d);
            d.d_hot_kv = d_fst_kv; d.d_hot_sc = d_fst_sc;
            deepselect_uva_load_fast_kernel<<<kUvaFastCopyCtas, 128>>>(d);
            CK(cudaDeviceSynchronize());

            CK(cudaMemcpy(rkv.data(), d_ref_kv, rkv.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fkv.data(), d_fst_kv, fkv.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rsc.data(), d_ref_sc, rsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fsc.data(), d_fst_sc, fsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (rkv != fkv || rsc != fsc) {
                std::fprintf(stderr, "FAIL: Suite 3 Hkv=%d n_ld=%d mismatch!\n", Hkv, n_ld);
                std::exit(1);
            }
        }
        std::printf("  Hkv=%d across n_ld={0, 1, 64, 110, 220} (96-CTA & 32-CTA cap): 0-BIT EXACT PASS\n", Hkv);

        CK(cudaFree(d_xc)); CK(cudaFree(d_ms_blk)); CK(cudaFree(d_ms_slot));
        CK(cudaFree(d_fst_sc)); CK(cudaFree(d_ref_sc)); CK(cudaFree(d_fst_kv)); CK(cudaFree(d_ref_kv));
        CK(cudaFreeHost(h_sc)); CK(cudaFreeHost(h_kv));
    }
}

__global__ void stamp_dirty_hot_slots_kernel(
    uint8_t* hot_kv, float* hot_sc, const int32_t* phys_slots, const int32_t* pos_ids, int T
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    const int phys = phys_slots[t];
    const int page = phys >> 7;
    const int bip  = phys & 127;
    const uint8_t pat = static_cast<uint8_t>((pos_ids[t] * 17 + 3) & 0xFF);
    for (int h = 0; h < 2; ++h) {
        const size_t bidx = (static_cast<size_t>(page) * 2ULL + static_cast<size_t>(h)) * 128ULL + static_cast<size_t>(bip);
        for (int i = tid; i < 2048; i += 128) {
            hot_kv[bidx * 2048ULL + static_cast<size_t>(i)] = static_cast<uint8_t>(pat ^ (i & 0xFF));
        }
        if (tid < 8) {
            hot_sc[bidx * 8ULL + static_cast<size_t>(tid)] = static_cast<float>((pos_ids[t] & 255) + h * 8 + tid) * 0.5f;
        }
    }
}

// ============================================================================
// Suite 4: CUDA-Graph 10x Replay Determinism + prepare_scatter + Dirty Eviction + Reset
// ============================================================================
void run_suite4_graph_determinism_and_reset() {
    std::printf("[Suite 4] CUDA-Graph 10x Replay + prepare_scatter + Dirty Evict/Reload + Reset...\n");
    const int max_seq = 16384; // 4096 blocks
    const int hot_cap = 1024;
    const int B = 256;

    auto run_graph_10x = [&](bool fast_mode,
                             std::vector<uint8_t>& final_hot_kv,
                             std::vector<uint8_t>& final_host_kv,
                             std::vector<int32_t>& final_hs) {
        set_fast_uva_enabled_override_for_test(fast_mode ? 1 : 0);
        optc::ColdKvStore store;
        store.init(/*n_qsa=*/1, /*hkv=*/2, max_seq, hot_cap, /*max_T_io=*/64);
        const size_t kv_tot = static_cast<size_t>(store.max_blocks) * store.blk_kv_bytes;
        const size_t sc_tot = static_cast<size_t>(store.max_blocks) * store.blk_sc_floats;
        for (size_t i = 0; i < kv_tot; ++i) store.layers[0].h_kv[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);
        for (size_t i = 0; i < sc_tot; ++i) store.layers[0].h_sc[i] = static_cast<float>((i % 127) + 1) * 0.25f;

        uint8_t* d_hot_kv = nullptr; float* d_hot_sc = nullptr;
        const size_t hot_kv_b = static_cast<size_t>(hot_cap) * store.blk_kv_bytes;
        const size_t hot_sc_b = static_cast<size_t>(hot_cap) * store.blk_sc_floats * sizeof(float);
        CK(cudaMalloc(&d_hot_kv, hot_kv_b));
        CK(cudaMalloc(&d_hot_sc, hot_sc_b));
        CK(cudaMemset(d_hot_kv, 0, hot_kv_b));
        CK(cudaMemset(d_hot_sc, 0, hot_sc_b));

        int32_t *d_pos = nullptr, *d_sp = nullptr, *d_scat_pos = nullptr;
        CK(cudaMalloc(&d_pos, sizeof(int32_t)));
        CK(cudaMalloc(&d_sp, B * sizeof(int32_t)));
        CK(cudaMalloc(&d_scat_pos, 32 * sizeof(int32_t)));
        int32_t h_pos = max_seq - 1;
        CK(cudaMemcpy(d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        CK(cudaStreamCreate(&st));

        // Exercise `launch_deepselect_prepare_scatter` (partial-block reload + dirty writes) before graph replay!
        std::vector<int32_t> h_spos(32);
        for (int i = 0; i < 32; ++i) h_spos[i] = i * 4 + 1; // pos&3 != 0 triggers partial-block reload!
        CK(cudaMemcpyAsync(d_scat_pos, h_spos.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        store.prepare_scatter_slots_gpu(0, d_scat_pos, 32, d_hot_kv, d_hot_sc, st);
        stamp_dirty_hot_slots_kernel<<<32, 128, 0, st>>>(d_hot_kv, d_hot_sc, store.d_scatter_phys_blk, d_scat_pos, 32);
        CK(cudaStreamSynchronize(st));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        store.resolve_attention_slots_gpu(0, d_pos, d_sp, 1, B, d_hot_kv, d_hot_sc, st);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

        // Replay 10x across shifting working sets -> evicts dirty blocks to host UVA and reloads them!
        std::vector<int32_t> h_sp(B);
        for (int rep = 0; rep < 10; ++rep) {
            for (int k = 0; k < B; ++k) h_sp[k] = (rep == 9 && k < 32) ? k : ((rep * 193 + k * 3 + 64) % store.max_blocks);
            CK(cudaMemcpyAsync(d_sp, h_sp.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CK(cudaGraphLaunch(exec, st));
        }
        CK(cudaStreamSynchronize(st));

        final_hot_kv.resize(hot_kv_b);
        final_host_kv.assign(store.layers[0].h_kv, store.layers[0].h_kv + kv_tot);
        final_hs.resize(B);
        CK(cudaMemcpy(final_hot_kv.data(), d_hot_kv, hot_kv_b, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(final_hs.data(), store.d_sparse_hot_slots, B * sizeof(int32_t), cudaMemcpyDeviceToHost));

        store.reset();
        std::vector<int32_t> h_b2s(store.max_blocks, 0);
        CK(cudaMemcpy(h_b2s.data(), store.layers[0].d_blk_to_slot, store.max_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t v : h_b2s) {
            if (v != -1) {
                std::fprintf(stderr, "FAIL: Suite 4 reset left non-(-1) entry %d!\n", v);
                std::exit(1);
            }
        }

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        CK(cudaStreamDestroy(st));
        CK(cudaFree(d_scat_pos)); CK(cudaFree(d_pos)); CK(cudaFree(d_sp));
        CK(cudaFree(d_hot_sc)); CK(cudaFree(d_hot_kv));
    };

    std::vector<uint8_t> leg_hot, fst_hot, fst_hot2, leg_host, fst_host, fst_host2;
    std::vector<int32_t> leg_hs, fst_hs, fst_hs2;
    run_graph_10x(false, leg_hot,  leg_host,  leg_hs);
    run_graph_10x(true,  fst_hot,  fst_host,  fst_hs);
    run_graph_10x(true,  fst_hot2, fst_host2, fst_hs2);
    set_fast_uva_enabled_override_for_test(-1);

    if (leg_hot != fst_hot || leg_host != fst_host || leg_hs != fst_hs ||
        fst_hot != fst_hot2 || fst_host != fst_host2 || fst_hs != fst_hs2) {
        std::fprintf(stderr, "FAIL: Suite 4 CUDA-Graph 10x replay / dirty evict / prepare_scatter mismatch!\n");
        std::exit(1);
    }
    std::printf("  10x CUDA-Graph replay + prepare_scatter + dirty writeback/reload + reset: 0-BIT EXACT PASS\n");
}

// ============================================================================
// Suite 5: Exact Whole-Token Boolean Env-Var Parser & Override Contract
// ============================================================================
void run_suite5_env_parser() {
    std::printf("[Suite 5] OPTC_COLD_KV_FAST_UVA Whole-Token Boolean Parser Contract...\n");
    const char* off_vals[] = {"0", "false", "FALSE", "False", "off", "OFF", "no", "NO", "  0  ", "\tfalse\n"};
    const char* on_vals[]  = {
        nullptr, "", "   ", "1", "true", "TRUE", "on", "ON", "yes", "YES", "  true  ",
        // Unrecognized / prefix-lookalike tokens must cleanly fall back to default ON (true):
        "2", "maybe", "falsehood", "offset", "0x1", "no_way", "01"
    };
    for (const char* v : off_vals) {
        if (parse_fast_uva_bool_str(v)) {
            std::fprintf(stderr, "FAIL: parse_fast_uva_bool_str('%s') should return false!\n", v);
            std::exit(1);
        }
    }
    for (const char* v : on_vals) {
        if (!parse_fast_uva_bool_str(v)) {
            std::fprintf(stderr, "FAIL: parse_fast_uva_bool_str('%s') should return true!\n", v ? v : "<null>");
            std::exit(1);
        }
    }
    set_fast_uva_enabled_override_for_test(0);
    if (resolve_fast_uva_enabled_from_env()) {
        std::fprintf(stderr, "FAIL: test override 0 did not disable fast UVA!\n");
        std::exit(1);
    }
    set_fast_uva_enabled_override_for_test(1);
    if (!resolve_fast_uva_enabled_from_env()) {
        std::fprintf(stderr, "FAIL: test override 1 did not enable fast UVA!\n");
        std::exit(1);
    }
    set_fast_uva_enabled_override_for_test(-1);
    std::printf("  All 28 parser & override cases (incl. invalid/prefix-lookalike rejection): PASS\n");
}

// ============================================================================
// Optional `--bench`: L2/L3-Cold 64-Set CUDA-Graph Latency Sweep on 1.05 GiB UVA
// ============================================================================
template <typename LaunchFn>
double time_graph_median_us(LaunchFn&& launch_fn, int n_sets, int outer_trials, cudaStream_t st) {
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int r = 0; r < n_sets; ++r) launch_fn(r);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

    for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(outer_trials));
    for (int t = 0; t < outer_trials; ++t) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(n_sets));
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(gr));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run_l3_cold_microbench(const std::string& json_path) {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("\n[Bench] L2/L3-Cold 64-Set CUDA-Graph Sweep on %s (%d SMs, 1.05 GiB Pinned UVA)...\n",
                prop.name, prop.multiProcessorCount);

    constexpr int kMaxBlocks = 266240;
    constexpr int kHotCap    = 4096;
    constexpr int kNumSets   = 64;
    constexpr size_t kBlkKv  = 4096ULL;
    constexpr size_t kBlkSc  = 64ULL;
    constexpr size_t kBlkTot = kBlkKv + kBlkSc;

    uint8_t* h_kv = nullptr; float* h_sc = nullptr;
    uint8_t* d_uva_kv = nullptr; float* d_uva_sc = nullptr;
    CK(cudaHostAlloc(&h_kv, static_cast<size_t>(kMaxBlocks) * kBlkKv, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_sc, static_cast<size_t>(kMaxBlocks) * kBlkSc, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_uva_kv, h_kv, 0));
    CK(cudaHostGetDevicePointer(&d_uva_sc, h_sc, 0));
    for (int b = 0; b < kMaxBlocks; ++b) {
        h_kv[static_cast<size_t>(b) * kBlkKv] = static_cast<uint8_t>(b & 0xFF);
        h_sc[static_cast<size_t>(b) * 16ULL]  = static_cast<float>(b & 255) * 0.25f;
    }

    uint8_t* d_hot_kv = nullptr; float* d_hot_sc = nullptr; uint8_t* d_contig = nullptr;
    CK(cudaMalloc(&d_hot_kv, static_cast<size_t>(kHotCap) * kBlkKv));
    CK(cudaMalloc(&d_hot_sc, static_cast<size_t>(kHotCap) * kBlkSc));
    CK(cudaMalloc(&d_contig, static_cast<size_t>(512) * kBlkTot));

    DeepSelectLayerDesc pd{};
    pd.d_hot_kv = d_hot_kv; pd.d_hot_sc = d_hot_sc;
    pd.d_host_kv_uva = d_uva_kv; pd.d_host_sc_uva = d_uva_sc;
    pd.max_blocks = kMaxBlocks; pd.hot_cap = kHotCap; pd.Hkv = 2;
    pd.raw_miss_cap = 512; pd.prefix_mirror_blocks = 512;
    CK(cudaMalloc(&pd.d_blk_to_slot,  static_cast<size_t>(kMaxBlocks) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_slot_to_blk,  static_cast<size_t>(kHotCap) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_slot_dirty,   static_cast<size_t>(kHotCap) * sizeof(uint8_t)));
    CK(cudaMalloc(&pd.d_slot_ref,     static_cast<size_t>(kHotCap) * sizeof(uint8_t)));
    CK(cudaMalloc(&pd.d_slot_pin_gen, static_cast<size_t>(kHotCap) * sizeof(uint32_t)));
    CK(cudaMalloc(&pd.d_clock_hand,   sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_cur_pin_gen,  sizeof(uint32_t)));
    CK(cudaMalloc(&pd.d_evict_slot,   static_cast<size_t>(kHotCap) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_evict_blk,    static_cast<size_t>(kHotCap) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_miss_slot,    static_cast<size_t>(kHotCap) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_miss_blk,     static_cast<size_t>(kHotCap) * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_raw_miss_idx, 512 * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_raw_miss_blk, 512 * sizeof(int32_t)));
    CK(cudaMalloc(&pd.d_xfer_counts,  3 * sizeof(int32_t)));

    int32_t *d_pos1 = nullptr, *d_hs = nullptr;
    int32_t* d_sp_sets[kNumSets]{};
    CK(cudaMalloc(&d_pos1, sizeof(int32_t)));
    CK(cudaMalloc(&d_hs, 512 * sizeof(int32_t)));
    int32_t h_p = kMaxBlocks * 4 - 1;
    CK(cudaMemcpy(d_pos1, &h_p, sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int s = 0; s < kNumSets; ++s) CK(cudaMalloc(&d_sp_sets[s], 512 * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    struct Row { std::string name; int nm; double us; double gbs; };
    std::vector<Row> rows;
    std::mt19937 rng(2026);

    for (int nm : {64, 110, 220}) {
        std::vector<int32_t> pool(kMaxBlocks - 4096);
        std::iota(pool.begin(), pool.end(), 4096);
        std::shuffle(pool.begin(), pool.end(), rng);

        std::vector<int32_t> h_b2s(kMaxBlocks, -1), h_s2b(kHotCap, -1);
        std::vector<uint8_t> h_ref(kHotCap, 0);
        for (int s = 0; s < kHotCap; ++s) { h_s2b[s] = s; h_b2s[s] = s; h_ref[s] = static_cast<uint8_t>((s & 1) == 0); }

        int cur = 0;
        for (int s = 0; s < kNumSets; ++s) {
            std::vector<int32_t> sp(512);
            for (int k = 0; k < 512; ++k) sp[k] = (k < 512 - nm) ? k : pool[cur++];
            CK(cudaMemcpy(d_sp_sets[s], sp.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        auto reset_dir = [&]() {
            int32_t h0 = 512; uint32_t pg0 = 1u;
            CK(cudaMemcpy(pd.d_blk_to_slot, h_b2s.data(), h_b2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pd.d_slot_to_blk, h_s2b.data(), h_s2b.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemset(pd.d_slot_dirty, 0, kHotCap));
            CK(cudaMemcpy(pd.d_slot_ref, h_ref.data(), kHotCap, cudaMemcpyHostToDevice));
            CK(cudaMemset(pd.d_slot_pin_gen, 0, kHotCap * sizeof(uint32_t)));
            CK(cudaMemcpy(pd.d_clock_hand, &h0, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pd.d_cur_pin_gen, &pg0, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
        };

        const double bytes = static_cast<double>(nm) * static_cast<double>(kBlkTot);
        auto rec = [&](const char* name, double us) {
            const double gbs = (us > 0.0) ? (bytes / (us * 1e3)) : 0.0;
            rows.push_back({name, nm, us, gbs});
            std::printf("  n_miss=%3d | %-26s : %7.2f us/L  (10L=%7.1f us)  eff=%5.2f GB/s\n",
                        nm, name, us, us * 10.0, gbs);
        };

        reset_dir();
        set_fast_uva_enabled_override_for_test(0);
        rec("e2e_resolve_legacy", time_graph_median_us([&](int s) {
            launch_deepselect_resolve_attention(pd, d_pos1, d_sp_sets[s], d_hs, 1, 512, st);
        }, kNumSets, 15, st));

        reset_dir();
        set_fast_uva_enabled_override_for_test(1);
        rec("e2e_resolve_fast_prod", time_graph_median_us([&](int s) {
            launch_deepselect_resolve_attention(pd, d_pos1, d_sp_sets[s], d_hs, 1, 512, st);
        }, kNumSets, 15, st));
        set_fast_uva_enabled_override_for_test(-1);

        rec("roofline_contig_h2d_dma", time_graph_median_us([&](int s) {
            CK(cudaMemcpyAsync(d_contig, h_kv + static_cast<size_t>(s) * 4000ULL * kBlkKv, static_cast<size_t>(nm) * kBlkTot, cudaMemcpyHostToDevice, st));
        }, kNumSets, 15, st));
    }

    if (!json_path.empty()) {
        std::ofstream os(json_path, std::ios::out | std::ios::trunc);
        if (os.is_open()) {
            os << "{\n  \"device\": \"" << prop.name << "\",\n  \"results\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                os << "    {\"name\":\"" << rows[i].name << "\",\"n_miss\":" << rows[i].nm
                   << ",\"us_per_layer\":" << rows[i].us << ",\"us_10_layers\":" << (rows[i].us * 10.0)
                   << ",\"eff_gb_s\":" << rows[i].gbs << "}" << ((i + 1 < rows.size()) ? "," : "") << "\n";
            }
            os << "  ]\n}\n";
        }
    }

    CK(cudaStreamDestroy(st));
    for (int s = 0; s < kNumSets; ++s) CK(cudaFree(d_sp_sets[s]));
    CK(cudaFree(d_pos1)); CK(cudaFree(d_hs));
    CK(cudaFree(pd.d_blk_to_slot));  CK(cudaFree(pd.d_slot_to_blk));
    CK(cudaFree(pd.d_slot_dirty));   CK(cudaFree(pd.d_slot_ref));
    CK(cudaFree(pd.d_slot_pin_gen)); CK(cudaFree(pd.d_clock_hand));
    CK(cudaFree(pd.d_cur_pin_gen));  CK(cudaFree(pd.d_evict_slot));
    CK(cudaFree(pd.d_evict_blk));    CK(cudaFree(pd.d_miss_slot));
    CK(cudaFree(pd.d_miss_blk));     CK(cudaFree(pd.d_raw_miss_idx));
    CK(cudaFree(pd.d_raw_miss_blk)); CK(cudaFree(pd.d_xfer_counts));
    CK(cudaFree(d_contig)); CK(cudaFree(d_hot_sc)); CK(cudaFree(d_hot_kv));
    CK(cudaFreeHost(h_sc)); CK(cudaFreeHost(h_kv));
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (std::strcmp(argv[i], "--json") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::fprintf(stderr, "Error: --json requires a non-empty output path argument\n");
                return 1;
            }
            json_path = argv[++i];
        }
    }

    run_suite1_v1_planner_parity();
    run_suite2_v2_all_codecs_and_batch();
    run_suite3_adaptive_uva_parity();
    run_suite4_graph_determinism_and_reset();
    run_suite5_env_parser();

    if (run_bench) {
        run_l3_cold_microbench(json_path);
    }

    std::printf("\nALL COLD-KV PARALLEL CLOCK & STREAMING UVA SUITES PASSED!\n");
    return 0;
}
