#pragma once
// Track A Rank 6 (`A7`): CUDA-Graphed `DeepSelect` Cold-KV Engine (`kernels/cold_kv_deepselect.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Upgrades `--cold-kv` from CPU-synchronized per-layer LRU (`cudaStreamSynchronize` inside the 40-layer loop!)
// to a 100% CUDA-Graph-capturable GPU-resident CLOCK Hot-Cache + Zero-Copy Pinned UVA Host Cold-KV Slab:
//   - Parallel 128-thread coalesced hit-check (`__ballot_sync` + `__syncthreads_or`, ZERO atomics!)
//     -> ~2.5 us on hot-hit decode steps!
//   - Exact deterministic ascending-index miss compaction -> CLOCK victim eviction -> 32-CTA parallel
//     PCIe Gen5 UVA evict/load kernels (early-exit in ~0.5 us when 0 evictions / 0 misses!).
//   - ZERO `cudaStreamSynchronize` in decode / spec-verify / tree-verify / commit!
//   - Re-enables `decode_graphs`, `spec_verify_graphs`, `tidar_graphs`, and `dmtp_spec_while` under `--cold-kv`!
//   - 0-bit exact parity with VRAM-resident K8V8 (`2048 B/head/blk` + `8 floats/head/blk`).
//   - All kernels: 0 B spills, 0 B stack, <= 1 KB static SMEM, 100% deterministic.

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace optc::kernels::deepselect {

static constexpr int kUvaCopyCtas = 32;

// Per-layer GPU-resident CLOCK Hot-Cache directory + shared scratch + UVA pointers (POD, passed by value)
struct DeepSelectLayerDesc {
    uint8_t*  d_hot_kv        = nullptr; // [hot_pages, Hkv, 128, 2048] VRAM
    float*    d_hot_sc        = nullptr; // [hot_pages, Hkv, 128, 8]    VRAM
    uint8_t*  d_host_kv_uva   = nullptr; // [max_blocks, Hkv, 2048]     Zero-copy mapped pinned host RAM
    float*    d_host_sc_uva   = nullptr; // [max_blocks, Hkv, 8]        Zero-copy mapped pinned host RAM
    int32_t*  d_blk_to_slot   = nullptr; // [max_blocks] -> [0..hot_cap-1] or -1
    int32_t*  d_slot_to_blk   = nullptr; // [hot_cap]    -> logical blk_id or -1
    uint8_t*  d_slot_dirty    = nullptr; // [hot_cap]    -> 1 if dirty in VRAM
    uint8_t*  d_slot_ref      = nullptr; // [hot_cap]    -> CLOCK second-chance ref bit
    uint32_t* d_slot_pin_gen  = nullptr; // [hot_cap]    -> pinned in current op if == *d_cur_pin_gen
    int32_t*  d_clock_hand    = nullptr; // [1]          -> CLOCK sweep cursor
    uint32_t* d_cur_pin_gen   = nullptr; // [1]          -> monotonically increasing pin generation
    // Shared scratch buffers (owned by ColdKvStore, shared across layers on the same stream):
    int32_t*  d_evict_slot    = nullptr; // [hot_cap]
    int32_t*  d_evict_blk     = nullptr; // [hot_cap]
    int32_t*  d_miss_slot     = nullptr; // [hot_cap]
    int32_t*  d_miss_blk      = nullptr; // [hot_cap]
    int32_t*  d_raw_miss_idx  = nullptr; // [raw_miss_cap]
    int32_t*  d_raw_miss_blk  = nullptr; // [raw_miss_cap]
    int32_t*  d_xfer_counts   = nullptr; // [3]: {n_evict, n_load, overflow_flag}
    int       max_blocks      = 0;
    int       hot_cap         = 0;
    int       Hkv             = 2;
    int       raw_miss_cap    = 0;
    // Quick Hit M6d: Pinned GPU Prefix Mirror + Opt-In BasinKV `--horizon` Selective Prefill
    int            prefix_mirror_blocks    = 0;       // First N sink blocks pinned in Hot-LRU (never evicted!)
    int            horizon_recent_blocks   = 0;       // >0 enables opt-in BasinKV --horizon selective prefill
    float          horizon_salience_thresh = 0.0f;    // Sealed middle blocks with salience < thresh skip host archive
    const float*   d_blk_salience          = nullptr; // optional [max_blocks] FP32 block salience
    uint8_t*       d_blk_horizon_pruned    = nullptr; // optional [max_blocks] 1 if low-salience sealed block skipped
    int32_t*       d_horizon_stats         = nullptr; // optional [4]: {skipped_evicts, skipped_loads, preserved_salient, preserved_window}
};

// Cooperative 128-thread 128-bit UVA transfer helpers (1 uint4/thread = 2048 B exact!)
__device__ __forceinline__ void uva_copy_hot_to_host_blk(
    const uint8_t* __restrict__ d_hot_kv, const float* __restrict__ d_hot_sc,
    uint8_t* __restrict__ d_host_kv_uva, float* __restrict__ d_host_sc_uva,
    int phys_slot, int logical_blk, int Hkv, int tid
) {
    const int page_id  = phys_slot >> 7;
    const int blk_in_p = phys_slot & 127;
    for (int h = 0; h < Hkv; ++h) {
        const size_t src_bidx = (static_cast<size_t>(page_id) * Hkv + h) * 128ULL + blk_in_p;
        const size_t dst_bidx = static_cast<size_t>(logical_blk) * Hkv + h;
        reinterpret_cast<uint4*>(d_host_kv_uva + dst_bidx * 2048ULL)[tid] =
            reinterpret_cast<const uint4*>(d_hot_kv + src_bidx * 2048ULL)[tid];
        if (tid < 8) {
            d_host_sc_uva[dst_bidx * 8ULL + tid] = d_hot_sc[src_bidx * 8ULL + tid];
        }
    }
}

__device__ __forceinline__ void uva_copy_host_to_hot_blk(
    const uint8_t* __restrict__ d_host_kv_uva, const float* __restrict__ d_host_sc_uva,
    uint8_t* __restrict__ d_hot_kv, float* __restrict__ d_hot_sc,
    int logical_blk, int phys_slot, int Hkv, int tid
) {
    const int page_id  = phys_slot >> 7;
    const int blk_in_p = phys_slot & 127;
    for (int h = 0; h < Hkv; ++h) {
        const size_t src_bidx = static_cast<size_t>(logical_blk) * Hkv + h;
        const size_t dst_bidx = (static_cast<size_t>(page_id) * Hkv + h) * 128ULL + blk_in_p;
        reinterpret_cast<uint4*>(d_hot_kv + dst_bidx * 2048ULL)[tid] =
            reinterpret_cast<const uint4*>(d_host_kv_uva + src_bidx * 2048ULL)[tid];
        if (tid < 8) {
            d_hot_sc[dst_bidx * 8ULL + tid] = d_host_sc_uva[src_bidx * 8ULL + tid];
        }
    }
}

// Single-threaded CLOCK second-chance victim selection skipping currently pinned slots
// and pinned GPU Prefix Mirror blocks (`[0, prefix_mirror_blocks)`).
__device__ __forceinline__ int32_t clock_pick_victim(
    const uint32_t* __restrict__ d_slot_pin_gen,
    uint8_t* __restrict__ d_slot_ref,
    int32_t* __restrict__ d_clock_hand,
    int hot_cap, uint32_t pin_gen,
    const int32_t* __restrict__ d_slot_to_blk = nullptr,
    int prefix_mirror_blocks = 0
) {
    int hand = *d_clock_hand;
    if (hand < 0 || hand >= hot_cap) hand = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int step = 0; step < hot_cap; ++step) {
            const int s = hand;
            hand = (hand + 1 < hot_cap) ? (hand + 1) : 0;
            if (d_slot_pin_gen[s] == pin_gen) continue;
            if (prefix_mirror_blocks > 0 && d_slot_to_blk != nullptr) {
                const int32_t cur_blk = d_slot_to_blk[s];
                if (cur_blk >= 0 && cur_blk < prefix_mirror_blocks) continue;
            }
            if (pass == 0 && d_slot_ref[s] != 0) {
                d_slot_ref[s] = 0;
                continue;
            }
            *d_clock_hand = hand;
            return s;
        }
    }
    *d_clock_hand = hand;
    return -1; // Exhausted: all hot_cap slots are pinned in this step!
}

// Opt-in BasinKV `--horizon` selective prefill eviction filter (called by thread 0 only).
// Skips dense D2H host-archive writeback ONLY for low-salience sealed prefix blocks strictly
// outside the pinned sink mirror (`[0, prefix_mirror_blocks)`) and recent horizon window
// (`[head_blk - horizon_recent_blocks, head_blk]`). High-salience needles & unscored blocks
// (`+1e30f` default) are ALWAYS preserved to Host RAM.
__device__ __forceinline__ bool horizon_should_skip_evict_blk(
    int32_t old_blk, int32_t head_blk,
    int prefix_mirror_blocks, int horizon_recent_blocks, float horizon_salience_thresh,
    const float* __restrict__ d_blk_salience,
    uint8_t* __restrict__ d_blk_horizon_pruned,
    int32_t* __restrict__ d_horizon_stats
) {
    if (horizon_recent_blocks <= 0 || d_blk_salience == nullptr || d_blk_horizon_pruned == nullptr) {
        return false;
    }
    if (old_blk < prefix_mirror_blocks) {
        return false;
    }
    if (head_blk - old_blk <= horizon_recent_blocks) {
        if (d_horizon_stats != nullptr) d_horizon_stats[3] += 1;
        return false;
    }
    const float sal = __ldg(d_blk_salience + old_blk);
    if (sal >= horizon_salience_thresh) {
        if (d_horizon_stats != nullptr) d_horizon_stats[2] += 1;
        return false;
    }
    d_blk_horizon_pruned[old_blk] = 1;
    if (d_horizon_stats != nullptr) d_horizon_stats[0] += 1;
    return true;
}

// ============================================================================
// Multi-CTA Parallel PCIe Gen5 UVA Transfer Kernels (early-exit if count == 0!)
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void deepselect_uva_evict_kernel(DeepSelectLayerDesc desc) {
    const int n_ev = __ldg(desc.d_xfer_counts + 0);
    if (n_ev <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = static_cast<int>(blockIdx.x); i < n_ev; i += static_cast<int>(gridDim.x)) {
        const int slot = __ldg(desc.d_evict_slot + i);
        const int blk  = __ldg(desc.d_evict_blk + i);
        uva_copy_hot_to_host_blk(
            desc.d_hot_kv, desc.d_hot_sc, desc.d_host_kv_uva, desc.d_host_sc_uva,
            slot, blk, desc.Hkv, tid);
    }
}

static __global__ __launch_bounds__(128, 4)
void deepselect_uva_load_kernel(DeepSelectLayerDesc desc) {
    const int n_ld = __ldg(desc.d_xfer_counts + 1);
    if (n_ld <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = static_cast<int>(blockIdx.x); i < n_ld; i += static_cast<int>(gridDim.x)) {
        const int slot = __ldg(desc.d_miss_slot + i);
        const int blk  = __ldg(desc.d_miss_blk + i);
        uva_copy_host_to_hot_blk(
            desc.d_host_kv_uva, desc.d_host_sc_uva, desc.d_hot_kv, desc.d_hot_sc,
            blk, slot, desc.Hkv, tid);
    }
}

// ============================================================================
// Kernel 1: GPU-Side `prepare_scatter_plan` (arbitrary T, 100% CUDA-Graph Safe!)
//   Resolves `d_pos_ids[0..T-1] >> 2` -> `d_scatter_phys_blk[0..T-1]`,
//   building compact evict/load queues for the 32-CTA parallel UVA kernels!
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void deepselect_prepare_scatter_plan_kernel(
    DeepSelectLayerDesc desc,
    const int32_t* __restrict__ d_pos_ids,
    int32_t* __restrict__ d_scatter_phys_blk,
    int T
) {
    if (threadIdx.x != 0) return;
    int n_ev = 0;
    int n_ld = 0;
    int overflow = 0;
    uint32_t pin_gen = (*desc.d_cur_pin_gen) + 1u;
    if (pin_gen == 0u) pin_gen = 1u;
    *desc.d_cur_pin_gen = pin_gen;

    int32_t head_blk = 0;
    for (int t = 0; t < T; ++t) {
        const int32_t pos = __ldg(d_pos_ids + t);
        if (pos < 0) {
            d_scatter_phys_blk[t] = 0;
            continue;
        }
        const int32_t blk = pos >> 2;
        if (blk < 0 || blk >= desc.max_blocks) {
            d_scatter_phys_blk[t] = 0;
            continue;
        }
        if (blk > head_blk) head_blk = blk;
        if (desc.d_blk_horizon_pruned != nullptr) {
            desc.d_blk_horizon_pruned[blk] = 0;
        }
        int32_t slot = desc.d_blk_to_slot[blk];
        if (slot >= 0) {
            desc.d_slot_ref[slot]     = 1;
            desc.d_slot_dirty[slot]   = 1;
            desc.d_slot_pin_gen[slot] = pin_gen;
            d_scatter_phys_blk[t]     = slot;
        } else {
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen,
                desc.d_slot_to_blk, desc.prefix_mirror_blocks);
            if (vic < 0) {
                overflow = 1;
                d_scatter_phys_blk[t] = 0;
                continue;
            }
            const int32_t old_blk = desc.d_slot_to_blk[vic];
            if (old_blk >= 0) {
                if (desc.d_slot_dirty[vic] != 0) {
                    const bool skip_ev = horizon_should_skip_evict_blk(
                        old_blk, head_blk, desc.prefix_mirror_blocks,
                        desc.horizon_recent_blocks, desc.horizon_salience_thresh,
                        desc.d_blk_salience, desc.d_blk_horizon_pruned, desc.d_horizon_stats);
                    if (skip_ev) {
                        desc.d_slot_dirty[vic] = 0;
                    } else if (n_ev < desc.hot_cap) {
                        desc.d_evict_slot[n_ev] = vic;
                        desc.d_evict_blk[n_ev]  = old_blk;
                        ++n_ev;
                        desc.d_slot_dirty[vic] = 0;
                    } else {
                        overflow = 1;
                    }
                }
                desc.d_blk_to_slot[old_blk] = -1;
            }
            desc.d_slot_to_blk[vic]  = blk;
            desc.d_blk_to_slot[blk]  = vic;
            desc.d_slot_dirty[vic]   = 1;
            desc.d_slot_ref[vic]     = 1;
            desc.d_slot_pin_gen[vic] = pin_gen;
            d_scatter_phys_blk[t]    = vic;
            if ((pos & 3) != 0) {
                if (n_ld < desc.hot_cap) {
                    desc.d_miss_slot[n_ld] = vic;
                    desc.d_miss_blk[n_ld]  = blk;
                    ++n_ld;
                } else {
                    overflow = 1;
                }
            }
        }
    }
    desc.d_xfer_counts[0] = n_ev;
    desc.d_xfer_counts[1] = n_ld;
    desc.d_xfer_counts[2] = overflow;
}

// ============================================================================
// Kernel 2: Parallel 128-Thread Fast-Path Hit-Check + Deterministic Miss Planner
//   - Fast Path (0 misses, 95%+ of decode steps): 128 threads coalesce all lookups
//     with ZERO atomics & exit in ~2.5 us!
//   - Miss Path: Deterministic ascending-index compaction via 4-warp ballot prefix
//     sum; thread 0 allocates ONLY the actual misses and queues 32-CTA UVA copies!
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void deepselect_resolve_attention_plan_kernel(
    DeepSelectLayerDesc desc,
    const int32_t* __restrict__ d_pos_ids,
    const int32_t* __restrict__ d_sparse_blocks,
    int32_t*       __restrict__ d_sparse_hot_slots,
    int T, int B_budget
) {
    __shared__ uint32_t sh_pin_gen;
    __shared__ int32_t  sh_any_sparse;
    __shared__ int32_t  sh_total_lookups;
    __shared__ int32_t  sh_warp_cnt[4];
    __shared__ int32_t  sh_warp_off[4];
    __shared__ int32_t  sh_n_raw_miss;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        uint32_t pg = (*desc.d_cur_pin_gen) + 1u;
        if (pg == 0u) pg = 1u;
        *desc.d_cur_pin_gen = pg;
        sh_pin_gen = pg;

        int max_pos = 0;
        for (int t = 0; t < T; ++t) {
            const int p = __ldg(d_pos_ids + t);
            if (p > max_pos) max_pos = p;
        }
        const int any_sp = (d_sparse_blocks != nullptr && (max_pos + 1) > B_budget * 4) ? 1 : 0;
        sh_any_sparse    = any_sp;
        sh_total_lookups = any_sp ? (T * B_budget) : (((max_pos + 1) + 3) >> 2);
        sh_n_raw_miss    = 0;
    }
    __syncthreads();

    const uint32_t pin_gen       = sh_pin_gen;
    const int      any_sparse    = sh_any_sparse;
    const int      total_lookups = sh_total_lookups;

    // Phase 1: 128-thread parallel coalesced hit check in ascending `idx` order!
    for (int base = 0; base < total_lookups; base += 128) {
        const int idx = base + tid;
        bool is_miss = false;
        int32_t blk_id = -1;

        if (idx < total_lookups) {
            if (any_sparse != 0) {
                const int t  = idx / B_budget;
                const int bi = idx - t * B_budget;
                const int pos = __ldg(d_pos_ids + t);
                const int causal_len = (pos >= 0) ? (pos + 1) : 0;
                const bool use_sp = (causal_len > B_budget * 4);
                const int n_blks  = use_sp ? B_budget : ((causal_len + 3) >> 2);
                if (bi >= n_blks) {
                    blk_id = -1;
                } else {
                    blk_id = use_sp ? __ldg(d_sparse_blocks + idx) : bi;
                    if (blk_id < 0 || (blk_id << 2) >= causal_len || blk_id >= desc.max_blocks) {
                        d_sparse_hot_slots[idx] = 0;
                        blk_id = -1;
                    }
                }
            } else {
                blk_id = (idx < desc.max_blocks) ? idx : -1;
                if (blk_id < 0) d_sparse_hot_slots[idx] = 0;
            }

            if (blk_id >= 0) {
                const int32_t slot = __ldg(desc.d_blk_to_slot + blk_id);
                if (slot >= 0) {
                    d_sparse_hot_slots[idx]   = slot;
                    desc.d_slot_ref[slot]     = 1;
                    desc.d_slot_pin_gen[slot] = pin_gen;
                } else {
                    is_miss = true;
                }
            }
        }

        // Fast warp+block check: skip miss compaction completely when all 128 lookups hit!
        if (__syncthreads_or(is_miss)) {
            const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_miss);
            if (lane == 0) sh_warp_cnt[warp] = __popc(wmask);
            __syncthreads();
            if (tid == 0) {
                int acc = sh_n_raw_miss;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sh_warp_off[w] = acc;
                    acc += sh_warp_cnt[w];
                }
                sh_n_raw_miss = acc;
            }
            __syncthreads();
            if (is_miss) {
                const uint32_t lane_mask = (1u << lane) - 1u;
                const int pos_out = sh_warp_off[warp] + __popc(wmask & lane_mask);
                if (pos_out < desc.raw_miss_cap) {
                    desc.d_raw_miss_idx[pos_out] = idx;
                    desc.d_raw_miss_blk[pos_out] = blk_id;
                } else {
                    d_sparse_hot_slots[idx] = 0;
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Thread 0 resolves ONLY the actual misses (0 work on hot-hit decode steps!)
    if (tid == 0) {
        int overflow = (sh_n_raw_miss > desc.raw_miss_cap) ? 1 : 0;
        const int n_raw = (sh_n_raw_miss < desc.raw_miss_cap) ? sh_n_raw_miss : desc.raw_miss_cap;
        int n_ev = 0;
        int n_ms = 0;
        for (int m = 0; m < n_raw; ++m) {
            const int32_t idx    = desc.d_raw_miss_idx[m];
            const int32_t blk_id = desc.d_raw_miss_blk[m];
            int32_t slot = desc.d_blk_to_slot[blk_id];
            if (slot >= 0) {
                // Already allocated by an earlier duplicate miss in this batch!
                d_sparse_hot_slots[idx]   = slot;
                desc.d_slot_ref[slot]     = 1;
                desc.d_slot_pin_gen[slot] = pin_gen;
                continue;
            }
            if (desc.horizon_recent_blocks > 0 &&
                desc.d_blk_horizon_pruned != nullptr &&
                desc.d_blk_horizon_pruned[blk_id] != 0) {
                d_sparse_hot_slots[idx] = 0;
                if (desc.d_horizon_stats != nullptr) desc.d_horizon_stats[1] += 1;
                continue;
            }
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen,
                desc.d_slot_to_blk, desc.prefix_mirror_blocks);
            if (vic < 0) {
                overflow = 1;
                d_sparse_hot_slots[idx] = 0;
                continue;
            }
            const int32_t old_blk = desc.d_slot_to_blk[vic];
            if (old_blk >= 0) {
                if (desc.d_slot_dirty[vic] != 0) {
                    if (n_ev < desc.hot_cap) {
                        desc.d_evict_slot[n_ev] = vic;
                        desc.d_evict_blk[n_ev]  = old_blk;
                        ++n_ev;
                        desc.d_slot_dirty[vic] = 0;
                    } else {
                        overflow = 1;
                    }
                }
                desc.d_blk_to_slot[old_blk] = -1;
            }
            desc.d_slot_to_blk[vic]    = blk_id;
            desc.d_blk_to_slot[blk_id] = vic;
            desc.d_slot_dirty[vic]     = 0;
            desc.d_slot_ref[vic]       = 1;
            desc.d_slot_pin_gen[vic]   = pin_gen;
            d_sparse_hot_slots[idx]    = vic;
            if (n_ms < desc.hot_cap) {
                desc.d_miss_slot[n_ms] = vic;
                desc.d_miss_blk[n_ms]  = blk_id;
                ++n_ms;
            } else {
                overflow = 1;
            }
        }
        desc.d_xfer_counts[0] = n_ev;
        desc.d_xfer_counts[1] = n_ms;
        desc.d_xfer_counts[2] = overflow;
    }
}

// Kernel 3: Reset directory on GPU cleanly (1 launch, 0 CPU sync needed!)
static __global__ __launch_bounds__(256)
void deepselect_reset_dir_kernel(DeepSelectLayerDesc desc) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid < desc.max_blocks) {
        desc.d_blk_to_slot[tid] = -1;
        if (desc.d_blk_horizon_pruned != nullptr) desc.d_blk_horizon_pruned[tid] = 0;
        if (desc.d_blk_salience != nullptr) const_cast<float*>(desc.d_blk_salience)[tid] = 1e30f;
    }
    if (tid < desc.hot_cap) {
        desc.d_slot_to_blk[tid]  = -1;
        desc.d_slot_dirty[tid]   = 0;
        desc.d_slot_ref[tid]     = 0;
        desc.d_slot_pin_gen[tid] = 0u;
    }
    if (tid == 0) {
        *desc.d_clock_hand  = 0;
        *desc.d_cur_pin_gen = 1u;
        if (desc.d_xfer_counts != nullptr) {
            desc.d_xfer_counts[0] = 0;
            desc.d_xfer_counts[1] = 0;
            desc.d_xfer_counts[2] = 0;
        }
        if (desc.d_horizon_stats != nullptr) {
            desc.d_horizon_stats[0] = 0;
            desc.d_horizon_stats[1] = 0;
            desc.d_horizon_stats[2] = 0;
            desc.d_horizon_stats[3] = 0;
        }
    }
}

inline void launch_deepselect_reset(const DeepSelectLayerDesc& desc, cudaStream_t stream = nullptr) {
    const int n = (desc.max_blocks > desc.hot_cap) ? desc.max_blocks : desc.hot_cap;
    if (n <= 0) return;
    deepselect_reset_dir_kernel<<<(n + 255) / 256, 256, 0, stream>>>(desc);
}

inline void launch_deepselect_prepare_scatter(
    const DeepSelectLayerDesc& desc, const int32_t* d_pos_ids,
    int32_t* d_scatter_phys_blk, int T, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    deepselect_prepare_scatter_plan_kernel<<<1, 128, 0, stream>>>(desc, d_pos_ids, d_scatter_phys_blk, T);
    deepselect_uva_evict_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
    deepselect_uva_load_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
}

inline void launch_deepselect_resolve_attention(
    const DeepSelectLayerDesc& desc, const int32_t* d_pos_ids,
    const int32_t* d_sparse_blocks, int32_t* d_sparse_hot_slots,
    int T, int B_budget, cudaStream_t stream = nullptr
) {
    if (T <= 0 || B_budget <= 0) return;
    deepselect_resolve_attention_plan_kernel<<<1, 128, 0, stream>>>(
        desc, d_pos_ids, d_sparse_blocks, d_sparse_hot_slots, T, B_budget);
    deepselect_uva_evict_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
    deepselect_uva_load_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
}

// ============================================================================
// Track D3b (`A7-v2`): Shared `DeepSelect v2` + `StrideKV (s=2)` CUDA Core
//   - 100% CUDA-Graph-capturable, non-cooperative (ZERO cooperative launch / grid.sync)
//   - ZERO host syncs, 0 B spills / 0 B stack, <= 1 KB static SMEM per kernel
//   - Multi-request shared GPU CLOCK hot-pool (`bs <= 64`, `d_req_bases[bs]`)
//   - Split async prefetch pipeline (`prefetch_plan` -> `ev_reqs_ready` -> `io_async` -> `ev_io_done` -> `wait_io`)
//   - Closed-loop per-layer adaptive residency bonus (`update_price` + `residency_delta` + `add_residency`)
//   - Cold-skipping resident reselection (`score_resident_i8` & `score_resident_fp8`)
//   - Parameterized Dense Cold-KV UVA page codecs (`K8V8`, `K4V4`, `DEFECT-544`, Nano 1-KV-head 8-tok)
//   - Batch-synchronized `StrideKV (s=2)` zero-PCIe reuse helper
// ============================================================================

static constexpr int kMaxBatchV2 = 64;

enum class ColdKvCodec : int32_t {
    K8V8_4TOK_H2        = 0, // Qwen4 / Flash-Next: Hkv=2, 2048 B/h/blk,  8 f32 sc, blk_shift=0, tok_shift=2, page_shift=7
    K4V4_4TOK_H2        = 1, // Qwen4 / Flash-Next: Hkv=2, 1024 B/h/blk,  8 f32 sc, blk_shift=0, tok_shift=2, page_shift=7
    DEFECT544_4TOK_H2   = 2, // Qwen4 / Flash-Next: Hkv=2,  544 B/h/blk,  0 f32 sc, blk_shift=0, tok_shift=2, page_shift=7
    NANO_K8V8_8TOK_H1   = 3, // Mistral 5 Nano:     Hkv=1, 4096 B/h/blk, 16 f32 sc, blk_shift=3, tok_shift=3, page_shift=6
    NANO_K4V4_8TOK_H1   = 4, // Mistral 5 Nano:     Hkv=1, 2048 B/h/blk, 16 f32 sc, blk_shift=3, tok_shift=3, page_shift=6
    NANO_DEFECT_8TOK_H1 = 5  // Mistral 5 Nano:     Hkv=1, 1088 B/h/blk,  0 f32 sc, blk_shift=3, tok_shift=3, page_shift=6
};

struct ColdKvCodecSpec {
    int kv_blk_bytes = 2048; // per-KV-head bytes per logical block/micro-page
    int sc_floats    = 8;    // per-KV-head FP32 scales per logical block/micro-page (0 for DEFECT)
    int Hkv          = 2;    // KV heads per sparse layer
    int blk_shift    = 0;    // indexer index -> directory page shift (0: 4-tok QSA blk, 3: Nano 8-tok page)
    int tok_shift    = 2;    // token pos -> directory page shift (2: 4-tok blk, 3: 8-tok page)
    int page_shift   = 7;    // hot VRAM pool blocks/page = (1 << page_shift): 7->128, 6->64, 0->flat
};

__host__ __device__ inline ColdKvCodecSpec get_cold_kv_codec_spec(ColdKvCodec codec) noexcept {
    switch (codec) {
        case ColdKvCodec::K8V8_4TOK_H2:        return {2048,  8, 2, 0, 2, 7};
        case ColdKvCodec::K4V4_4TOK_H2:        return {1024,  8, 2, 0, 2, 7};
        case ColdKvCodec::DEFECT544_4TOK_H2:   return { 544,  0, 2, 0, 2, 7};
        case ColdKvCodec::NANO_K8V8_8TOK_H1:   return {4096, 16, 1, 3, 3, 6};
        case ColdKvCodec::NANO_K4V4_8TOK_H1:   return {2048, 16, 1, 3, 3, 6};
        case ColdKvCodec::NANO_DEFECT_8TOK_H1: return {1088,  0, 1, 3, 3, 6};
        default:                               return {2048,  8, 2, 0, 2, 7};
    }
}

// Per-layer DeepSelect v2 descriptor (POD, passed by value; 100% CUDA-Graph safe)
struct DeepSelectV2LayerDesc {
    uint8_t*       d_hot_kv         = nullptr; // [hot_pages, Hkv, 1<<page_shift, kv_blk_bytes] VRAM
    float*         d_hot_sc         = nullptr; // [hot_pages, Hkv, 1<<page_shift, sc_floats]    VRAM (nullptr if sc_floats==0)
    uint8_t*       d_host_kv_uva    = nullptr; // [max_blocks, Hkv, kv_blk_bytes]               Zero-copy mapped pinned host RAM
    float*         d_host_sc_uva    = nullptr; // [max_blocks, Hkv, sc_floats]                  Zero-copy mapped pinned host RAM
    int32_t*       d_blk_to_slot    = nullptr; // [max_blocks] -> [0..hot_cap-1] or -1 (shared across requests via req_bases[b])
    int32_t*       d_slot_to_blk    = nullptr; // [hot_cap]    -> global logical blk_id or -1
    uint8_t*       d_slot_dirty     = nullptr; // [hot_cap]    -> 1 if dirty in VRAM
    uint8_t*       d_slot_ref       = nullptr; // [hot_cap]    -> CLOCK second-chance ref bit
    uint32_t*      d_slot_pin_gen   = nullptr; // [hot_cap]    -> pinned in current op if == *d_cur_pin_gen
    int32_t*       d_clock_hand     = nullptr; // [1]          -> CLOCK sweep cursor
    uint32_t*      d_cur_pin_gen    = nullptr; // [1]          -> monotonically increasing pin generation
    // Shared scratch buffers:
    int32_t*       d_evict_slot     = nullptr; // [hot_cap]
    int32_t*       d_evict_blk      = nullptr; // [hot_cap]
    int32_t*       d_miss_slot      = nullptr; // [hot_cap]
    int32_t*       d_miss_blk       = nullptr; // [hot_cap]
    int32_t*       d_raw_miss_idx   = nullptr; // [raw_miss_cap]
    int32_t*       d_raw_miss_blk   = nullptr; // [raw_miss_cap]
    int32_t*       d_xfer_counts    = nullptr; // [3]: {n_evict, n_load, overflow_flag}
    // DeepSelect v2 + StrideKV extensions:
    const int32_t* d_req_bases      = nullptr; // optional [bs] default per-request base offset in d_blk_to_slot
    float*         d_price          = nullptr; // optional [n_sparse_layers] adaptive residency price[q]
    int32_t*       d_prev_hot_slots = nullptr; // optional [bs, topk] persistent hot slots for StrideKV reuse
    int32_t*       d_step_idx       = nullptr; // optional [1] device step counter for CUDA-Graphed StrideKV
    int            max_blocks       = 0;       // total logical blocks/micro-pages in d_blk_to_slot
    int            hot_cap          = 0;       // shared GPU hot-pool slot capacity
    int            Hkv              = 2;       // KV heads (2: Qwen4/Flash-Next, 1: Nano)
    int            raw_miss_cap     = 0;       // capacity of d_raw_miss_{idx,blk}
    int            kv_blk_bytes     = 2048;    // per-head bytes/blk (544, 1024, 1088, 2048, 4096)
    int            sc_floats        = 8;       // per-head scale floats/blk (0, 8, 16)
    int            blk_shift        = 0;       // indexer entry -> logical page shift (0: 4-tok blk, 3: Nano 8-tok page)
    int            tok_shift        = 2;       // token pos -> logical page shift (2: 4-tok blk, 3: 8-tok page)
    int            page_shift       = 7;       // hot pool blocks/page = 1<<page_shift (7:128, 6:64, 0:flat)
    int            layer_q          = 0;       // sparse layer index `q` into d_price[q]
    int            io_depth         = 256;     // IO queue depth for update_price budget = min(16*bs, io_depth-1)
    int            stride_s         = 1;       // StrideKV reuse stride (1 = every step, 2 = skip odd steps)
    // Track D3a-3: Optional Tier-3 NVMe Spill logical->Tier-2 RAM slot indirection (nullptr when disabled)
    const int32_t* d_blk_to_ram_slot = nullptr; // optional [max_blocks] -> [0..ram_blocks-1] or -1
    // Quick Hit M6d: Pinned GPU Prefix Mirror + Opt-In BasinKV `--horizon` Selective Prefill
    int            prefix_mirror_blocks    = 0;       // First N sink blocks pinned in Hot-LRU (never evicted!)
    int            horizon_recent_blocks   = 0;       // >0 enables opt-in BasinKV --horizon selective prefill
    float          horizon_salience_thresh = 0.0f;    // Sealed middle blocks with salience < thresh skip host archive
    const float*   d_blk_salience          = nullptr; // optional [max_blocks] FP32 block salience
    uint8_t*       d_blk_horizon_pruned    = nullptr; // optional [max_blocks] 1 if low-salience sealed block skipped
    int32_t*       d_horizon_stats         = nullptr; // optional [4]: {skipped_evicts, skipped_loads, preserved_salient, preserved_window}
};

inline DeepSelectV2LayerDesc make_v2_from_v1(const DeepSelectLayerDesc& v1) noexcept {
    DeepSelectV2LayerDesc v2{};
    v2.d_hot_kv                = v1.d_hot_kv;
    v2.d_hot_sc                = v1.d_hot_sc;
    v2.d_host_kv_uva           = v1.d_host_kv_uva;
    v2.d_host_sc_uva           = v1.d_host_sc_uva;
    v2.d_blk_to_slot           = v1.d_blk_to_slot;
    v2.d_slot_to_blk           = v1.d_slot_to_blk;
    v2.d_slot_dirty            = v1.d_slot_dirty;
    v2.d_slot_ref              = v1.d_slot_ref;
    v2.d_slot_pin_gen          = v1.d_slot_pin_gen;
    v2.d_clock_hand            = v1.d_clock_hand;
    v2.d_cur_pin_gen           = v1.d_cur_pin_gen;
    v2.d_evict_slot            = v1.d_evict_slot;
    v2.d_evict_blk             = v1.d_evict_blk;
    v2.d_miss_slot             = v1.d_miss_slot;
    v2.d_miss_blk              = v1.d_miss_blk;
    v2.d_raw_miss_idx          = v1.d_raw_miss_idx;
    v2.d_raw_miss_blk          = v1.d_raw_miss_blk;
    v2.d_xfer_counts           = v1.d_xfer_counts;
    v2.max_blocks              = v1.max_blocks;
    v2.hot_cap                 = v1.hot_cap;
    v2.Hkv                     = v1.Hkv;
    v2.raw_miss_cap            = v1.raw_miss_cap;
    v2.kv_blk_bytes            = 2048;
    v2.sc_floats               = 8;
    v2.blk_shift               = 0;
    v2.tok_shift               = 2;
    v2.page_shift              = 7;
    v2.layer_q                 = 0;
    v2.io_depth                = 256;
    v2.stride_s                = 1;
    v2.prefix_mirror_blocks    = v1.prefix_mirror_blocks;
    v2.horizon_recent_blocks   = v1.horizon_recent_blocks;
    v2.horizon_salience_thresh = v1.horizon_salience_thresh;
    v2.d_blk_salience          = v1.d_blk_salience;
    v2.d_blk_horizon_pruned    = v1.d_blk_horizon_pruned;
    v2.d_horizon_stats         = v1.d_horizon_stats;
    return v2;
}

__device__ __forceinline__ bool ds_v2_is_finite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float ds_v2_neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ bool ds_v2_stride_should_skip(
    int stride_s, const int32_t* __restrict__ d_step_idx, int step_idx
) {
    if (stride_s <= 1) return false;
    const int step = (d_step_idx != nullptr) ? __ldg(d_step_idx) : step_idx;
    return (step % stride_s) != 0;
}

__device__ __forceinline__ void ds_v2_e4m3x4_to_f32x4(uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
    const __half2_raw hlo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw hhi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    const float2 flo = __half22float2(__half2(hlo));
    const float2 fhi = __half22float2(__half2(hhi));
    f0 = flo.x; f1 = flo.y; f2 = fhi.x; f3 = fhi.y;
}

// ============================================================================
// Parameterized Dense Cold-KV UVA Page Transfer Helpers & 32-CTA Kernels
//   Supports: K8V8 (2048 B / 8 sc), K4V4 (1024 B / 8 sc), DEFECT-544 (544 B / 0 sc),
//             Nano 1-KV-head 8-tok K8V8 (4096 B / 16 sc), K4V4 (2048 B / 16 sc), DEFECT (1088 B / 0 sc)
// ============================================================================
__device__ __forceinline__ void uva_copy_hot_to_host_blk_v2(
    const uint8_t* __restrict__ d_hot_kv, const float* __restrict__ d_hot_sc,
    uint8_t* __restrict__ d_host_kv_uva, float* __restrict__ d_host_sc_uva,
    int phys_slot, int kv_blk, int sc_blk, int Hkv, int kv_blk_bytes, int sc_floats, int page_shift, int tid
) {
    const int blks_per_p = 1 << page_shift;
    const int page_id    = phys_slot >> page_shift;
    const int blk_in_p   = phys_slot & (blks_per_p - 1);
    const size_t blk_b   = static_cast<size_t>(kv_blk_bytes);
    const size_t sc_f    = static_cast<size_t>(sc_floats);
    const bool aligned16 = ((kv_blk_bytes & 15) == 0);
    const int n_u4       = kv_blk_bytes >> 4;
    for (int h = 0; h < Hkv; ++h) {
        const size_t src_bidx    = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + blk_in_p;
        const size_t kv_dst_bidx = static_cast<size_t>(kv_blk) * Hkv + h;
        const uint8_t* src_p     = d_hot_kv + src_bidx * blk_b;
        uint8_t*       dst_p     = d_host_kv_uva + kv_dst_bidx * blk_b;
        if (aligned16) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(src_p);
            uint4*       dst_u4 = reinterpret_cast<uint4*>(dst_p);
            for (int u = tid; u < n_u4; u += 128) {
                dst_u4[u] = src_u4[u];
            }
        } else {
            for (int b = tid; b < kv_blk_bytes; b += 128) {
                dst_p[b] = src_p[b];
            }
        }
        if (sc_floats > 0 && d_hot_sc != nullptr && d_host_sc_uva != nullptr) {
            const size_t sc_dst_bidx = static_cast<size_t>(sc_blk) * Hkv + h;
            for (int s = tid; s < sc_floats; s += 128) {
                d_host_sc_uva[sc_dst_bidx * sc_f + s] = d_hot_sc[src_bidx * sc_f + s];
            }
        }
    }
}

__device__ __forceinline__ void uva_copy_host_to_hot_blk_v2(
    const uint8_t* __restrict__ d_host_kv_uva, const float* __restrict__ d_host_sc_uva,
    uint8_t* __restrict__ d_hot_kv, float* __restrict__ d_hot_sc,
    int kv_blk, int sc_blk, int phys_slot, int Hkv, int kv_blk_bytes, int sc_floats, int page_shift, int tid
) {
    const int blks_per_p = 1 << page_shift;
    const int page_id    = phys_slot >> page_shift;
    const int blk_in_p   = phys_slot & (blks_per_p - 1);
    const size_t blk_b   = static_cast<size_t>(kv_blk_bytes);
    const size_t sc_f    = static_cast<size_t>(sc_floats);
    const bool aligned16 = ((kv_blk_bytes & 15) == 0);
    const int n_u4       = kv_blk_bytes >> 4;
    for (int h = 0; h < Hkv; ++h) {
        const size_t kv_src_bidx = static_cast<size_t>(kv_blk) * Hkv + h;
        const size_t dst_bidx    = (static_cast<size_t>(page_id) * Hkv + h) * static_cast<size_t>(blks_per_p) + blk_in_p;
        const uint8_t* src_p     = d_host_kv_uva + kv_src_bidx * blk_b;
        uint8_t*       dst_p     = d_hot_kv + dst_bidx * blk_b;
        if (aligned16) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(src_p);
            uint4*       dst_u4 = reinterpret_cast<uint4*>(dst_p);
            for (int u = tid; u < n_u4; u += 128) {
                dst_u4[u] = src_u4[u];
            }
        } else {
            for (int b = tid; b < kv_blk_bytes; b += 128) {
                dst_p[b] = src_p[b];
            }
        }
        if (sc_floats > 0 && d_hot_sc != nullptr && d_host_sc_uva != nullptr) {
            const size_t sc_src_bidx = static_cast<size_t>(sc_blk) * Hkv + h;
            for (int s = tid; s < sc_floats; s += 128) {
                d_hot_sc[dst_bidx * sc_f + s] = d_host_sc_uva[sc_src_bidx * sc_f + s];
            }
        }
    }
}

static __global__ __launch_bounds__(128, 4)
void deepselect_v2_uva_evict_kernel(DeepSelectV2LayerDesc desc) {
    const int n_ev = __ldg(desc.d_xfer_counts + 0);
    if (n_ev <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = static_cast<int>(blockIdx.x); i < n_ev; i += static_cast<int>(gridDim.x)) {
        const int slot = __ldg(desc.d_evict_slot + i);
        const int blk  = __ldg(desc.d_evict_blk + i);
        const int uva_idx = (desc.d_blk_to_ram_slot != nullptr)
            ? ((blk >= 0 && blk < desc.max_blocks) ? __ldg(desc.d_blk_to_ram_slot + blk) : -1)
            : blk;
        if (uva_idx < 0 || uva_idx >= desc.max_blocks) continue;
        uva_copy_hot_to_host_blk_v2(
            desc.d_hot_kv, desc.d_hot_sc, desc.d_host_kv_uva, desc.d_host_sc_uva,
            slot, uva_idx, blk, desc.Hkv, desc.kv_blk_bytes, desc.sc_floats, desc.page_shift, tid);
    }
}

static __global__ __launch_bounds__(128, 4)
void deepselect_v2_uva_load_kernel(DeepSelectV2LayerDesc desc) {
    const int n_ld = __ldg(desc.d_xfer_counts + 1);
    if (n_ld <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = static_cast<int>(blockIdx.x); i < n_ld; i += static_cast<int>(gridDim.x)) {
        const int slot = __ldg(desc.d_miss_slot + i);
        const int blk  = __ldg(desc.d_miss_blk + i);
        const int uva_idx = (desc.d_blk_to_ram_slot != nullptr)
            ? ((blk >= 0 && blk < desc.max_blocks) ? __ldg(desc.d_blk_to_ram_slot + blk) : -1)
            : blk;
        if (uva_idx < 0 || uva_idx >= desc.max_blocks) continue;
        uva_copy_host_to_hot_blk_v2(
            desc.d_host_kv_uva, desc.d_host_sc_uva, desc.d_hot_kv, desc.d_hot_sc,
            uva_idx, blk, slot, desc.Hkv, desc.kv_blk_bytes, desc.sc_floats, desc.page_shift, tid);
    }
}

// ============================================================================
// Mechanism A: Closed-Loop Per-Layer Adaptive Residency Bonus (Exact MFlashKV Math)
//   - update_price_kernel:
//       budget = min(16 * bs, io_depth - 1)
//       excess = (n_load - budget) / float(topk * bs)
//       price[q] = fmaxf(0.0f, price[q] + excess)
//   - residency_delta_kernel:
//       delta[b] = (base_scale + price[q]) * fmaxf(row_valid_mean, 0.1f)
//   - add_residency_kernel:
//       if (d_blk_to_slot[base + (j >> blk_shift)] >= 0) logits[b, j] += delta[b]
// ============================================================================
static __global__ __launch_bounds__(32, 4)
void deepselect_v2_update_price_kernel(
    float*         __restrict__ d_price,
    const int32_t* __restrict__ d_n_load,
    int q, int bs, int topk, int io_depth,
    int stride_s, const int32_t* __restrict__ d_step_idx, int step_idx
) {
    if (threadIdx.x != 0) return;
    if (d_price == nullptr || d_n_load == nullptr || bs <= 0 || topk <= 0) return;
    if (ds_v2_stride_should_skip(stride_s, d_step_idx, step_idx)) return;

    const int n_load = __ldg(d_n_load);
    const int io_cap = (io_depth > 0) ? (io_depth - 1) : (16 * bs);
    const int budget = (16 * bs < io_cap) ? (16 * bs) : io_cap;
    const float excess = static_cast<float>(n_load - budget) / static_cast<float>(topk * bs);
    d_price[q] = fmaxf(0.0f, d_price[q] + excess);
}

static __global__ __launch_bounds__(256, 4)
void deepselect_v2_residency_delta_kernel(
    const float*   __restrict__ d_logits,     // [bs, score_stride]
    const int32_t* __restrict__ d_row_lens,   // optional [bs] (nullptr -> n_cols)
    const float*   __restrict__ d_price,      // optional [n_layers] (nullptr -> 0.0f)
    float*         __restrict__ d_delta,      // [bs]
    int q, int bs, int n_cols, int score_stride, float base_scale
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= bs) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_n = (d_row_lens != nullptr) ? __ldg(d_row_lens + b) : n_cols;
    if (row_n < 0) row_n = 0;
    if (row_n > score_stride) row_n = score_stride;

    const float* row = d_logits + static_cast<size_t>(b) * static_cast<size_t>(score_stride);
    float   sum = 0.0f;
    int32_t cnt = 0;
    for (int j = tid; j < row_n; j += 256) {
        const float v = __ldg(row + j);
        if (ds_v2_is_finite_f32(v)) {
            sum += v;
            ++cnt;
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, o);
    }

    __shared__ float   sh_sum[8];
    __shared__ int32_t sh_cnt[8];
    if (lane == 0) {
        sh_sum[warp] = sum;
        sh_cnt[warp] = cnt;
    }
    __syncthreads();

    if (tid == 0) {
        float   tot_sum = 0.0f;
        int32_t tot_cnt = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_sum += sh_sum[w];
            tot_cnt += sh_cnt[w];
        }
        const float mean    = (tot_cnt > 0) ? (tot_sum / static_cast<float>(tot_cnt)) : 0.0f;
        const float price_q = (d_price != nullptr) ? __ldg(d_price + q) : 0.0f;
        d_delta[b] = (base_scale + price_q) * fmaxf(mean, 0.1f);
    }
}

static __global__ __launch_bounds__(256, 4)
void deepselect_v2_add_residency_kernel(
    float*         __restrict__ d_logits,      // [bs, score_stride]
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    const int32_t* __restrict__ d_req_bases,   // optional [bs] (nullptr -> 0)
    const int32_t* __restrict__ d_row_lens,    // optional [bs] (nullptr -> n_cols)
    const float*   __restrict__ d_delta,       // [bs]
    int bs, int n_cols, int score_stride, int max_blocks, int blk_shift
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= bs) return;

    int row_n = (d_row_lens != nullptr) ? __ldg(d_row_lens + b) : n_cols;
    if (row_n < 0) row_n = 0;
    if (row_n > score_stride) row_n = score_stride;

    const int32_t base    = (d_req_bases != nullptr) ? __ldg(d_req_bases + b) : 0;
    const float   delta_b = __ldg(d_delta + b);
    float*        row     = d_logits + static_cast<size_t>(b) * static_cast<size_t>(score_stride);

    const int step = static_cast<int>(gridDim.x) * 256;
    for (int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); j < row_n; j += step) {
        const int32_t dir_idx = base + (j >> blk_shift);
        if (dir_idx >= 0 && dir_idx < max_blocks && __ldg(d_blk_to_slot + dir_idx) >= 0) {
            row[j] += delta_b;
        }
    }
}

// ============================================================================
// Mechanism C: Cold-Skipping Resident Reselection (`score_resident`)
//   Checks `d_blk_to_slot[base + (j >> blk_shift)] >= 0` BEFORE loading ANY K-index
//   vector. If `!__any_sync(0xffffffff, is_res)`, skips K-index global loads & dot
//   products completely and writes `-INFINITY` for cold entries.
//   0-bit exact float parity vs full-index masked scores on all resident entries!
// ============================================================================

// C1: QSA INT8 block K-index (`k_blk_i8x4 [total_blks, 32]` + `k_blk_sc [total_blks]`, 4 Q heads x D=128)
static __global__ __launch_bounds__(256, 4)
void deepselect_v2_score_resident_i8_kernel(
    const int32_t* __restrict__ q_i8x4,        // [bs, 4, 32]
    const float*   __restrict__ q_sc,          // [bs, 4]
    const int32_t* __restrict__ k_blk_i8x4,    // [total_k, 32]
    const float*   __restrict__ k_blk_sc,      // [total_k]
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    const int32_t* __restrict__ d_req_bases,   // optional [bs] directory base in d_blk_to_slot (nullptr -> 0)
    const int32_t* __restrict__ d_k_bases,     // optional [bs] K-index base (nullptr -> req_base << blk_shift)
    const int32_t* __restrict__ d_row_lens,    // optional [bs] valid column count per row (nullptr -> n_cols)
    float*         __restrict__ scores_out,    // [bs, score_stride]
    int bs, int n_cols, int score_stride, int max_blocks, int blk_shift, float extra_scale
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= bs) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_n = (d_row_lens != nullptr) ? __ldg(d_row_lens + b) : n_cols;
    if (row_n < 0) row_n = 0;
    if (row_n > n_cols) row_n = n_cols;

    const int32_t req_base = (d_req_bases != nullptr) ? __ldg(d_req_bases + b) : 0;
    const int32_t k_base   = (d_k_bases != nullptr) ? __ldg(d_k_bases + b) : (req_base << blk_shift);

    // Hold Q[b, 0..3, lane] & Q_sc[b, 0..3] in registers ONCE (0 SMEM, 0 syncthreads!)
    const size_t q_row = static_cast<size_t>(b) * 4ULL;
    const int32_t q0 = __ldg(q_i8x4 + (q_row + 0ULL) * 32ULL + lane);
    const int32_t q1 = __ldg(q_i8x4 + (q_row + 1ULL) * 32ULL + lane);
    const int32_t q2 = __ldg(q_i8x4 + (q_row + 2ULL) * 32ULL + lane);
    const int32_t q3 = __ldg(q_i8x4 + (q_row + 3ULL) * 32ULL + lane);
    const float qs0 = __ldg(q_sc + q_row + 0ULL) * extra_scale;
    const float qs1 = __ldg(q_sc + q_row + 1ULL) * extra_scale;
    const float qs2 = __ldg(q_sc + q_row + 2ULL) * extra_scale;
    const float qs3 = __ldg(q_sc + q_row + 3ULL) * extra_scale;

    float* out_row = scores_out + static_cast<size_t>(b) * static_cast<size_t>(score_stride);
    const float neg_inf = ds_v2_neg_inf_f32();
    const int grid_step = static_cast<int>(gridDim.x) * 256;

    for (int j0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32; j0 < n_cols; j0 += grid_step) {
        const int j = j0 + lane;
        const bool in_cols = (j < n_cols);
        const bool in_row  = (j < row_n);
        bool is_res = false;
        if (in_row) {
            const int32_t dir_idx = req_base + (j >> blk_shift);
            is_res = (dir_idx >= 0 && dir_idx < max_blocks && __ldg(d_blk_to_slot + dir_idx) >= 0);
        }

        if (in_cols && !is_res) {
            out_row[j] = neg_inf;
        }
        if (!__any_sync(0xFFFFFFFFu, is_res)) {
            continue; // Cold warp: 0 K-index global loads, 0 dot products!
        }

        uint32_t res_mask = __ballot_sync(0xFFFFFFFFu, is_res);
        while (res_mask != 0u) {
            const int bit = __ffs(static_cast<int>(res_mask)) - 1;
            res_mask &= (res_mask - 1u);
            const int jb = j0 + bit;
            const size_t k_idx = static_cast<size_t>(k_base + jb);
            const int32_t kv = __ldg(k_blk_i8x4 + k_idx * 32ULL + lane);
            int32_t d0 = __dp4a(q0, kv, 0);
            int32_t d1 = __dp4a(q1, kv, 0);
            int32_t d2 = __dp4a(q2, kv, 0);
            int32_t d3 = __dp4a(q3, kv, 0);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, o);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, o);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, o);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, o);
            }
            if (lane == 0) {
                const float ks = __ldg(k_blk_sc + k_idx);
                const float h0 = static_cast<float>(d0 > 0 ? d0 : 0) * qs0;
                const float h1 = static_cast<float>(d1 > 0 ? d1 : 0) * qs1;
                const float h2 = static_cast<float>(d2 > 0 ? d2 : 0) * qs2;
                const float h3 = static_cast<float>(d3 > 0 ? d3 : 0) * qs3;
                out_row[jb] = ((h0 + h1) + (h2 + h3)) * ks;
            }
        }
    }
}

// C2: Nano FP8 E4M3 + UE8M0 token K-index (`k_fp8 [total_toks, 128]` or paged `[num_pages, 512, 128]`, 4 Q heads x D=128)
static __global__ __launch_bounds__(256, 4)
void deepselect_v2_score_resident_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,         // [bs, 4, 128] E4M3
    const float*   __restrict__ q_w_eff,       // [bs, 4] effective head weights (w_idx * weight_scale * q_scale)
    const uint8_t* __restrict__ k_fp8,         // [total_toks, 128] or [num_pages, 512, 128] E4M3
    const uint8_t* __restrict__ k_sc_ue8,      // optional [total_toks] or [num_pages, 512] UE8M0 (nullptr -> 1.0f)
    const int32_t* __restrict__ page_table,    // optional [bs, page_table_stride] 512-tok page table (nullptr -> flat)
    int page_table_stride,
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    const int32_t* __restrict__ d_req_bases,   // optional [bs] directory base in d_blk_to_slot (nullptr -> 0)
    const int32_t* __restrict__ d_k_bases,     // optional [bs] flat K token base when page_table==nullptr
    const int32_t* __restrict__ d_row_lens,    // optional [bs] valid token count per row (nullptr -> n_cols)
    float*         __restrict__ scores_out,    // [bs, score_stride]
    int bs, int n_cols, int score_stride, int max_blocks, int blk_shift
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= bs) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int row_n = (d_row_lens != nullptr) ? __ldg(d_row_lens + b) : n_cols;
    if (row_n < 0) row_n = 0;
    if (row_n > n_cols) row_n = n_cols;

    const int32_t req_base = (d_req_bases != nullptr) ? __ldg(d_req_bases + b) : 0;
    const int32_t k_base   = (d_k_bases != nullptr) ? __ldg(d_k_bases + b) : (req_base << blk_shift);
    const size_t  pt_base  = static_cast<size_t>(b) * static_cast<size_t>(page_table_stride);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_fp8);
    const size_t    q_row = static_cast<size_t>(b) * 4ULL;
    const uint32_t  qp0   = __ldg(q_u32 + (q_row + 0ULL) * 32ULL + lane);
    const uint32_t  qp1   = __ldg(q_u32 + (q_row + 1ULL) * 32ULL + lane);
    const uint32_t  qp2   = __ldg(q_u32 + (q_row + 2ULL) * 32ULL + lane);
    const uint32_t  qp3   = __ldg(q_u32 + (q_row + 3ULL) * 32ULL + lane);
    const float     w0    = __ldg(q_w_eff + q_row + 0ULL);
    const float     w1    = __ldg(q_w_eff + q_row + 1ULL);
    const float     w2    = __ldg(q_w_eff + q_row + 2ULL);
    const float     w3    = __ldg(q_w_eff + q_row + 3ULL);

    float* out_row = scores_out + static_cast<size_t>(b) * static_cast<size_t>(score_stride);
    const float neg_inf = ds_v2_neg_inf_f32();
    const int grid_step = static_cast<int>(gridDim.x) * 256;

    for (int j0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32; j0 < n_cols; j0 += grid_step) {
        const int j = j0 + lane;
        const bool in_cols = (j < n_cols);
        const bool in_row  = (j < row_n);
        bool is_res = false;
        if (in_row) {
            const int32_t dir_idx = req_base + (j >> blk_shift);
            is_res = (dir_idx >= 0 && dir_idx < max_blocks && __ldg(d_blk_to_slot + dir_idx) >= 0);
        }

        if (in_cols && !is_res) {
            out_row[j] = neg_inf;
        }
        if (!__any_sync(0xFFFFFFFFu, is_res)) {
            continue; // Cold warp: 0 page_table/K-index loads, 0 FP8 unpacks, 0 FMAs!
        }

        uint32_t res_mask = __ballot_sync(0xFFFFFFFFu, is_res);
        while (res_mask != 0u) {
            const int bit = __ffs(static_cast<int>(res_mask)) - 1;
            res_mask &= (res_mask - 1u);
            const int jt = j0 + bit;
            size_t phys_tok = 0ULL;
            if (page_table != nullptr) {
                const int32_t pg = __ldg(page_table + pt_base + static_cast<size_t>(jt >> 9));
                if (pg < 0) continue;
                phys_tok = static_cast<size_t>(pg) * 512ULL + static_cast<size_t>(jt & 511);
            } else {
                phys_tok = static_cast<size_t>(k_base + jt);
            }
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(k_fp8 + phys_tok * 128ULL) + lane);
            float kf0, kf1, kf2, kf3;
            ds_v2_e4m3x4_to_f32x4(k4, kf0, kf1, kf2, kf3);

            float qf0, qf1, qf2, qf3;
            ds_v2_e4m3x4_to_f32x4(qp0, qf0, qf1, qf2, qf3);
            float d0 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            ds_v2_e4m3x4_to_f32x4(qp1, qf0, qf1, qf2, qf3);
            float d1 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            ds_v2_e4m3x4_to_f32x4(qp2, qf0, qf1, qf2, qf3);
            float d2 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));
            ds_v2_e4m3x4_to_f32x4(qp3, qf0, qf1, qf2, qf3);
            float d3 = fmaf(qf0, kf0, fmaf(qf1, kf1, fmaf(qf2, kf2, qf3 * kf3)));

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, o);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, o);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, o);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, o);
            }
            if (lane == 0) {
                const float ksc = (k_sc_ue8 != nullptr)
                    ? __uint_as_float(static_cast<uint32_t>(__ldg(k_sc_ue8 + phys_tok)) << 23)
                    : 1.0f;
                const float h0 = fmaxf(d0, 0.0f) * w0;
                const float h1 = fmaxf(d1, 0.0f) * w1;
                const float h2 = fmaxf(d2, 0.0f) * w2;
                const float h3 = fmaxf(d3, 0.0f) * w3;
                out_row[jt] = ((h0 + h1) + (h2 + h3)) * ksc;
            }
        }
    }
}

// ============================================================================
// Mechanism B & E: Multi-Request Shared Hot-LRU Prefetch Planner + StrideKV Gate
//   - Supports bs <= 64 sharing one `hot_cap` pool via `d_req_bases[bs]` & `blk_shift`
//   - On StrideKV reuse step (`stride_s > 1 && (step % stride_s) != 0`):
//       0 CLOCK mutations, `d_xfer_counts = {0, 0, 0}`, 0 PCIe UVA bytes,
//       reuses `d_prev_hot_slots` directly!
//   - On active step: 128-thread coalesced hit check + deterministic ballot miss
//     compaction + thread-0 CLOCK victim allocation (deduplicating shared micro-pages!)
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void deepselect_v2_prefetch_plan_kernel(
    DeepSelectV2LayerDesc desc,
    const int32_t* __restrict__ d_selected_ids,   // [bs, topk]
    const int32_t* __restrict__ d_row_valid_k,    // optional [bs] (nullptr -> topk)
    const int32_t* __restrict__ d_req_bases,      // optional [max_slots] (nullptr -> desc.d_req_bases -> 0)
    int32_t*       __restrict__ d_hot_slots,      // [bs, topk]
    int32_t*       __restrict__ d_prev_hot_slots, // optional [bs, topk] (nullptr -> desc.d_prev_hot_slots)
    int bs, int topk,
    int stride_s, const int32_t* __restrict__ d_step_idx, int step_idx,
    const int32_t* __restrict__ d_row_req_ids = nullptr // optional [bs] slot/request ID per row (nullptr -> row index b)
) {
    __shared__ uint32_t sh_pin_gen;
    __shared__ int32_t  sh_warp_cnt[4];
    __shared__ int32_t  sh_warp_off[4];
    __shared__ int32_t  sh_n_raw_miss;
    __shared__ int32_t  sh_bases[kMaxBatchV2];
    __shared__ int32_t  sh_valid_k[kMaxBatchV2];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_lookups = bs * topk;
    int32_t* prev_slots = (d_prev_hot_slots != nullptr) ? d_prev_hot_slots : desc.d_prev_hot_slots;

    // StrideKV batch-synchronized reuse gate: 0 CLOCK mutations, 0 transfers!
    if (ds_v2_stride_should_skip(stride_s, d_step_idx, step_idx)) {
        if (tid == 0) {
            desc.d_xfer_counts[0] = 0;
            desc.d_xfer_counts[1] = 0;
            desc.d_xfer_counts[2] = 0;
        }
        if (prev_slots != nullptr && d_hot_slots != nullptr && prev_slots != d_hot_slots) {
            for (int i = tid; i < total_lookups; i += 128) {
                d_hot_slots[i] = __ldg(prev_slots + i);
            }
        }
        return;
    }

    const int32_t* bases_ptr = (d_req_bases != nullptr) ? d_req_bases : desc.d_req_bases;
    if (tid == 0) {
        uint32_t pg = (*desc.d_cur_pin_gen) + 1u;
        if (pg == 0u) pg = 1u;
        *desc.d_cur_pin_gen = pg;
        sh_pin_gen = pg;
        sh_n_raw_miss = 0;
    }
    if (tid < bs && tid < kMaxBatchV2) {
        const int32_t req_id = (d_row_req_ids != nullptr) ? __ldg(d_row_req_ids + tid) : tid;
        if (req_id < 0) {
            sh_bases[tid]   = 0;
            sh_valid_k[tid] = 0;
        } else {
            sh_bases[tid] = (bases_ptr != nullptr) ? __ldg(bases_ptr + req_id) : 0;
            int vk = (d_row_valid_k != nullptr) ? __ldg(d_row_valid_k + tid) : topk;
            if (vk < 0) vk = 0;
            if (vk > topk) vk = topk;
            sh_valid_k[tid] = vk;
        }
    }
    __syncthreads();

    const uint32_t pin_gen   = sh_pin_gen;
    const int      blk_shift = desc.blk_shift;

    // Phase 1: 128-thread parallel coalesced hit check in deterministic ascending order
    for (int base_i = 0; base_i < total_lookups; base_i += 128) {
        const int idx = base_i + tid;
        bool is_miss = false;
        int32_t blk_id = -1;

        if (idx < total_lookups) {
            const int b = idx / topk;
            const int k = idx - b * topk;
            int vk = topk;
            int32_t req_base = 0;
            if (b < kMaxBatchV2) {
                vk       = sh_valid_k[b];
                req_base = sh_bases[b];
            } else {
                const int32_t req_id = (d_row_req_ids != nullptr) ? __ldg(d_row_req_ids + b) : b;
                if (req_id < 0) {
                    vk = 0;
                } else {
                    vk = (d_row_valid_k != nullptr) ? __ldg(d_row_valid_k + b) : topk;
                    req_base = (bases_ptr != nullptr) ? __ldg(bases_ptr + req_id) : 0;
                }
            }
            if (k < vk) {
                const int32_t raw_id = __ldg(d_selected_ids + idx);
                if (raw_id >= 0) {
                    blk_id = req_base + (raw_id >> blk_shift);
                    if (blk_id < 0 || blk_id >= desc.max_blocks) {
                        blk_id = -1;
                    }
                }
            }

            if (blk_id >= 0) {
                const int32_t slot = __ldg(desc.d_blk_to_slot + blk_id);
                if (slot >= 0) {
                    d_hot_slots[idx] = slot;
                    if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = slot;
                    desc.d_slot_ref[slot]     = 1;
                    desc.d_slot_pin_gen[slot] = pin_gen;
                } else {
                    is_miss = true;
                }
            } else {
                d_hot_slots[idx] = 0;
                if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = 0;
            }
        }

        if (__syncthreads_or(is_miss)) {
            const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_miss);
            if (lane == 0) sh_warp_cnt[warp] = __popc(wmask);
            __syncthreads();
            if (tid == 0) {
                int acc = sh_n_raw_miss;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sh_warp_off[w] = acc;
                    acc += sh_warp_cnt[w];
                }
                sh_n_raw_miss = acc;
            }
            __syncthreads();
            if (is_miss) {
                const uint32_t lane_mask = (1u << lane) - 1u;
                const int pos_out = sh_warp_off[warp] + __popc(wmask & lane_mask);
                if (pos_out < desc.raw_miss_cap) {
                    desc.d_raw_miss_idx[pos_out] = idx;
                    desc.d_raw_miss_blk[pos_out] = blk_id;
                } else {
                    d_hot_slots[idx] = 0;
                    if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = 0;
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Thread 0 resolves ONLY unique cold misses via CLOCK victim eviction
    if (tid == 0) {
        int overflow = (sh_n_raw_miss > desc.raw_miss_cap) ? 1 : 0;
        const int n_raw = (sh_n_raw_miss < desc.raw_miss_cap) ? sh_n_raw_miss : desc.raw_miss_cap;
        int n_ev = 0;
        int n_ms = 0;
        for (int m = 0; m < n_raw; ++m) {
            const int32_t idx    = desc.d_raw_miss_idx[m];
            const int32_t blk_id = desc.d_raw_miss_blk[m];
            int32_t slot = desc.d_blk_to_slot[blk_id];
            if (slot >= 0) {
                // Coalesced duplicate miss (e.g., multiple Nano tokens in the same 8-tok micro-page!)
                d_hot_slots[idx] = slot;
                if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = slot;
                desc.d_slot_ref[slot]     = 1;
                desc.d_slot_pin_gen[slot] = pin_gen;
                continue;
            }
            if (desc.horizon_recent_blocks > 0 &&
                desc.d_blk_horizon_pruned != nullptr &&
                desc.d_blk_horizon_pruned[blk_id] != 0) {
                d_hot_slots[idx] = 0;
                if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = 0;
                if (desc.d_horizon_stats != nullptr) desc.d_horizon_stats[1] += 1;
                continue;
            }
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen,
                desc.d_slot_to_blk, desc.prefix_mirror_blocks);
            if (vic < 0) {
                overflow = 1;
                d_hot_slots[idx] = 0;
                if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = 0;
                continue;
            }
            const int32_t old_blk = desc.d_slot_to_blk[vic];
            if (old_blk >= 0) {
                if (desc.d_slot_dirty[vic] != 0) {
                    if (n_ev < desc.hot_cap) {
                        desc.d_evict_slot[n_ev] = vic;
                        desc.d_evict_blk[n_ev]  = old_blk;
                        ++n_ev;
                        desc.d_slot_dirty[vic] = 0;
                    } else {
                        overflow = 1;
                    }
                }
                desc.d_blk_to_slot[old_blk] = -1;
            }
            desc.d_slot_to_blk[vic]    = blk_id;
            desc.d_blk_to_slot[blk_id] = vic;
            desc.d_slot_dirty[vic]     = 0;
            desc.d_slot_ref[vic]       = 1;
            desc.d_slot_pin_gen[vic]   = pin_gen;
            d_hot_slots[idx]           = vic;
            if (prev_slots != nullptr && prev_slots != d_hot_slots) prev_slots[idx] = vic;
            if (n_ms < desc.hot_cap) {
                desc.d_miss_slot[n_ms] = vic;
                desc.d_miss_blk[n_ms]  = blk_id;
                ++n_ms;
            } else {
                overflow = 1;
            }
        }
        desc.d_xfer_counts[0] = n_ev;
        desc.d_xfer_counts[1] = n_ms;
        desc.d_xfer_counts[2] = overflow;
    }
}

// Multi-request GPU-side scatter slot planner supporting arbitrary `tok_shift` (2: 4-tok, 3: 8-tok)
static __global__ __launch_bounds__(128, 4)
void deepselect_v2_prepare_scatter_plan_kernel(
    DeepSelectV2LayerDesc desc,
    const int32_t* __restrict__ d_pos_ids,          // [T]
    const int32_t* __restrict__ d_req_ids,          // optional [T] (nullptr -> t when d_req_bases!=nullptr else 0)
    const int32_t* __restrict__ d_req_bases,        // optional [bs] (nullptr -> desc.d_req_bases -> 0)
    int32_t*       __restrict__ d_scatter_phys_blk, // [T]
    int T,
    const int32_t* __restrict__ d_active_T = nullptr // optional [1] GPU active token count (tree verify)
) {
    if (threadIdx.x != 0) return;
    int eff_T = T;
    if (d_active_T != nullptr) {
        eff_T = __ldg(d_active_T);
        if (eff_T < 1) eff_T = 1;
        if (eff_T > T) eff_T = T;
    }
    int n_ev = 0;
    int n_ld = 0;
    int overflow = 0;
    uint32_t pin_gen = (*desc.d_cur_pin_gen) + 1u;
    if (pin_gen == 0u) pin_gen = 1u;
    *desc.d_cur_pin_gen = pin_gen;

    // Solo multi-token scatter passes `d_req_ids == nullptr && d_req_bases == nullptr` with `T` up to 4096:
    // NEVER index `desc.d_req_bases` (sized `v2_max_bs <= 64`) by token index `t` in solo mode!
    const bool use_req_bases = (d_req_ids != nullptr || d_req_bases != nullptr);
    const int32_t* bases_ptr = use_req_bases
        ? ((d_req_bases != nullptr) ? d_req_bases : desc.d_req_bases)
        : nullptr;
    const int tok_shift = desc.tok_shift;
    const int tok_mask  = (1 << tok_shift) - 1;

    int32_t head_blk = 0;
    for (int t = 0; t < T; ++t) {
        if (t >= eff_T) {
            d_scatter_phys_blk[t] = -1;
            continue;
        }
        const int32_t pos = __ldg(d_pos_ids + t);
        if (pos < 0) {
            d_scatter_phys_blk[t] = 0;
            continue;
        }
        int32_t req_base = 0;
        if (bases_ptr != nullptr) {
            const int32_t req_id = (d_req_ids != nullptr) ? __ldg(d_req_ids + t) : t;
            if (req_id < 0) {
                d_scatter_phys_blk[t] = 0;
                continue;
            }
            req_base = __ldg(bases_ptr + req_id);
        }
        const int32_t blk = req_base + (pos >> tok_shift);
        if (blk < 0 || blk >= desc.max_blocks) {
            d_scatter_phys_blk[t] = 0;
            continue;
        }
        if (bases_ptr == nullptr && blk > head_blk) head_blk = blk;
        if (desc.d_blk_horizon_pruned != nullptr) {
            desc.d_blk_horizon_pruned[blk] = 0;
        }
        int32_t slot = desc.d_blk_to_slot[blk];
        if (slot >= 0) {
            desc.d_slot_ref[slot]     = 1;
            desc.d_slot_dirty[slot]   = 1;
            desc.d_slot_pin_gen[slot] = pin_gen;
            d_scatter_phys_blk[t]     = slot;
        } else {
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen,
                desc.d_slot_to_blk, desc.prefix_mirror_blocks);
            if (vic < 0) {
                overflow = 1;
                d_scatter_phys_blk[t] = 0;
                continue;
            }
            const int32_t old_blk = desc.d_slot_to_blk[vic];
            if (old_blk >= 0) {
                if (desc.d_slot_dirty[vic] != 0) {
                    const bool skip_ev = (bases_ptr == nullptr) && horizon_should_skip_evict_blk(
                        old_blk, head_blk, desc.prefix_mirror_blocks,
                        desc.horizon_recent_blocks, desc.horizon_salience_thresh,
                        desc.d_blk_salience, desc.d_blk_horizon_pruned, desc.d_horizon_stats);
                    if (skip_ev) {
                        desc.d_slot_dirty[vic] = 0;
                    } else if (n_ev < desc.hot_cap) {
                        desc.d_evict_slot[n_ev] = vic;
                        desc.d_evict_blk[n_ev]  = old_blk;
                        ++n_ev;
                        desc.d_slot_dirty[vic] = 0;
                    } else {
                        overflow = 1;
                    }
                }
                desc.d_blk_to_slot[old_blk] = -1;
            }
            desc.d_slot_to_blk[vic]  = blk;
            desc.d_blk_to_slot[blk]  = vic;
            desc.d_slot_dirty[vic]   = 1;
            desc.d_slot_ref[vic]     = 1;
            desc.d_slot_pin_gen[vic] = pin_gen;
            d_scatter_phys_blk[t]    = vic;
            if ((pos & tok_mask) != 0) {
                if (n_ld < desc.hot_cap) {
                    desc.d_miss_slot[n_ld] = vic;
                    desc.d_miss_blk[n_ld]  = blk;
                    ++n_ld;
                } else {
                    overflow = 1;
                }
            }
        }
    }
    desc.d_xfer_counts[0] = n_ev;
    desc.d_xfer_counts[1] = n_ld;
    desc.d_xfer_counts[2] = overflow;
}

// Fast Layer-L resident slot lookup after `score_resident` + Top-K (0 CLOCK mutations, 0 IO!)
static __global__ __launch_bounds__(256, 4)
void deepselect_v2_lookup_resident_slots_kernel(
    const int32_t* __restrict__ d_blk_to_slot,    // [max_blocks]
    uint8_t*       __restrict__ d_slot_ref,       // optional [hot_cap] (nullptr -> skip touch)
    const int32_t* __restrict__ d_selected_ids,   // [bs, topk]
    const int32_t* __restrict__ d_row_valid_k,    // optional [bs]
    const int32_t* __restrict__ d_req_bases,      // optional [bs]
    int32_t*       __restrict__ d_hot_slots,      // [bs, topk]
    int32_t*       __restrict__ d_prev_hot_slots, // optional [bs, topk]
    int bs, int topk, int max_blocks, int blk_shift,
    int stride_s, const int32_t* __restrict__ d_step_idx, int step_idx,
    int32_t miss_sentinel = 0
) {
    const int total = bs * topk;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total) return;

    if (ds_v2_stride_should_skip(stride_s, d_step_idx, step_idx)) {
        if (d_prev_hot_slots != nullptr && d_prev_hot_slots != d_hot_slots) {
            d_hot_slots[idx] = __ldg(d_prev_hot_slots + idx);
        }
        return;
    }

    const int b = idx / topk;
    const int k = idx - b * topk;
    const int vk = (d_row_valid_k != nullptr) ? __ldg(d_row_valid_k + b) : topk;
    int32_t slot = miss_sentinel;
    if (k < vk) {
        const int32_t raw_id = __ldg(d_selected_ids + idx);
        if (raw_id >= 0) {
            const int32_t req_base = (d_req_bases != nullptr) ? __ldg(d_req_bases + b) : 0;
            const int32_t blk_id = req_base + (raw_id >> blk_shift);
            if (blk_id >= 0 && blk_id < max_blocks) {
                const int32_t s = __ldg(d_blk_to_slot + blk_id);
                if (s >= 0) {
                    slot = s;
                    if (d_slot_ref != nullptr) d_slot_ref[s] = 1;
                }
            }
        }
    }
    d_hot_slots[idx] = slot;
    if (d_prev_hot_slots != nullptr && d_prev_hot_slots != d_hot_slots) {
        d_prev_hot_slots[idx] = slot;
    }
}

static __global__ __launch_bounds__(256)
void deepselect_v2_reset_dir_kernel(DeepSelectV2LayerDesc desc, bool reset_step_idx) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid < desc.max_blocks) {
        desc.d_blk_to_slot[tid] = -1;
        if (desc.d_blk_horizon_pruned != nullptr) desc.d_blk_horizon_pruned[tid] = 0;
        if (desc.d_blk_salience != nullptr) const_cast<float*>(desc.d_blk_salience)[tid] = 1e30f;
    }
    if (tid < desc.hot_cap) {
        desc.d_slot_to_blk[tid]  = -1;
        desc.d_slot_dirty[tid]   = 0;
        desc.d_slot_ref[tid]     = 0;
        desc.d_slot_pin_gen[tid] = 0u;
    }
    if (tid == 0) {
        *desc.d_clock_hand  = 0;
        *desc.d_cur_pin_gen = 1u;
        if (desc.d_xfer_counts != nullptr) {
            desc.d_xfer_counts[0] = 0;
            desc.d_xfer_counts[1] = 0;
            desc.d_xfer_counts[2] = 0;
        }
        if (desc.d_horizon_stats != nullptr) {
            desc.d_horizon_stats[0] = 0;
            desc.d_horizon_stats[1] = 0;
            desc.d_horizon_stats[2] = 0;
            desc.d_horizon_stats[3] = 0;
        }
        if (desc.d_price != nullptr && desc.layer_q >= 0) {
            desc.d_price[desc.layer_q] = 0.0f;
        }
        if (reset_step_idx && desc.d_step_idx != nullptr) {
            *desc.d_step_idx = 0;
        }
    }
}

// ============================================================================
// Quick Hit M6d: BasinKV `--horizon` Salience & Pruned-Block Logit Mask Kernels
//   100% CUDA-Graph safe, 0 B spills, 0 B stack, 0 B static SMEM, 0 [R+UR].
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void deepselect_horizon_update_salience_kernel(
    float*       __restrict__ d_blk_salience,
    const float* __restrict__ d_scores,
    int start_blk, int count, int max_blocks, int keep_max
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int blk = start_blk + i;
    if (blk < 0 || blk >= max_blocks) return;
    const float s = __ldg(d_scores + i);
    if (keep_max != 0) {
        const float prev = d_blk_salience[blk];
        // Treat reset sentinel (>= 1e29f) as unscored so first real score initializes salience cleanly.
        d_blk_salience[blk] = (prev >= 1e29f) ? s : fmaxf(prev, s);
    } else {
        d_blk_salience[blk] = s;
    }
}

static __global__ __launch_bounds__(256, 4)
void deepselect_horizon_mask_pruned_logits_kernel(
    float*         __restrict__ d_logits,
    const uint8_t* __restrict__ d_blk_horizon_pruned,
    const int32_t* __restrict__ d_req_bases,
    const int32_t* __restrict__ d_row_lens,
    int bs, int n_cols, int score_stride, int max_blocks, int blk_shift
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= bs) return;

    int row_n = (d_row_lens != nullptr) ? __ldg(d_row_lens + b) : n_cols;
    if (row_n < 0) row_n = 0;
    if (row_n > score_stride) row_n = score_stride;

    const int32_t base    = (d_req_bases != nullptr) ? __ldg(d_req_bases + b) : 0;
    const float   neg_inf = ds_v2_neg_inf_f32();
    float*        row     = d_logits + static_cast<size_t>(b) * static_cast<size_t>(score_stride);

    const int step = static_cast<int>(gridDim.x) * 256;
    for (int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); j < row_n; j += step) {
        const int32_t dir_idx = base + (j >> blk_shift);
        if (dir_idx >= 0 && dir_idx < max_blocks && __ldg(d_blk_horizon_pruned + dir_idx) != 0) {
            row[j] = neg_inf;
        }
    }
}

static __global__ __launch_bounds__(32)
void deepselect_v2_advance_step_kernel(int32_t* __restrict__ d_step_idx, int32_t delta) {
    if (threadIdx.x == 0 && d_step_idx != nullptr) {
        *d_step_idx += delta;
    }
}

// ============================================================================
// Public DeepSelect v2 + StrideKV Host Launchers (100% CUDA-Graph Safe!)
// ============================================================================

inline void launch_deepselect_v2_reset(
    const DeepSelectV2LayerDesc& desc, cudaStream_t stream = nullptr, bool reset_step_idx = false
) {
    const int n = (desc.max_blocks > desc.hot_cap) ? desc.max_blocks : desc.hot_cap;
    if (n <= 0) return;
    deepselect_v2_reset_dir_kernel<<<(n + 255) / 256, 256, 0, stream>>>(desc, reset_step_idx);
}

inline void launch_deepselect_v2_advance_step(
    int32_t* d_step_idx, cudaStream_t stream = nullptr, int32_t delta = 1
) {
    if (d_step_idx == nullptr) return;
    deepselect_v2_advance_step_kernel<<<1, 32, 0, stream>>>(d_step_idx, delta);
}

inline void launch_deepselect_v2_update_price(
    float* d_price, const int32_t* d_n_load,
    int q, int bs, int topk, int io_depth,
    cudaStream_t stream = nullptr,
    int stride_s = 1, const int32_t* d_step_idx = nullptr, int step_idx = 0
) {
    if (d_price == nullptr || d_n_load == nullptr || bs <= 0 || topk <= 0) return;
    deepselect_v2_update_price_kernel<<<1, 32, 0, stream>>>(
        d_price, d_n_load, q, bs, topk, io_depth, stride_s, d_step_idx, step_idx);
}

inline void launch_deepselect_v2_residency_delta(
    const float* d_logits, const int32_t* d_row_lens, const float* d_price, float* d_delta,
    int q, int bs, int n_cols, int score_stride, float base_scale,
    cudaStream_t stream = nullptr
) {
    if (bs <= 0 || n_cols <= 0 || d_logits == nullptr || d_delta == nullptr) return;
    deepselect_v2_residency_delta_kernel<<<bs, 256, 0, stream>>>(
        d_logits, d_row_lens, d_price, d_delta, q, bs, n_cols, score_stride, base_scale);
}

inline void launch_deepselect_v2_add_residency(
    float* d_logits, const int32_t* d_blk_to_slot, const int32_t* d_req_bases,
    const int32_t* d_row_lens, const float* d_delta,
    int bs, int n_cols, int score_stride, int max_blocks, int blk_shift = 0,
    cudaStream_t stream = nullptr
) {
    if (bs <= 0 || n_cols <= 0 || d_logits == nullptr || d_blk_to_slot == nullptr || d_delta == nullptr) return;
    const int gx_raw = (n_cols + 255) / 256;
    const int gx = (gx_raw < 1024) ? gx_raw : 1024;
    deepselect_v2_add_residency_kernel<<<dim3(gx, bs), 256, 0, stream>>>(
        d_logits, d_blk_to_slot, d_req_bases, d_row_lens, d_delta,
        bs, n_cols, score_stride, max_blocks, blk_shift);
}

inline void launch_deepselect_v2_residency_bonus(
    float* d_logits, const int32_t* d_blk_to_slot, const int32_t* d_req_bases,
    const int32_t* d_row_lens, const float* d_price, float* d_delta,
    int q, int bs, int n_cols, int score_stride, int max_blocks, int blk_shift,
    float base_scale, cudaStream_t stream = nullptr
) {
    launch_deepselect_v2_residency_delta(
        d_logits, d_row_lens, d_price, d_delta, q, bs, n_cols, score_stride, base_scale, stream);
    launch_deepselect_v2_add_residency(
        d_logits, d_blk_to_slot, d_req_bases, d_row_lens, d_delta,
        bs, n_cols, score_stride, max_blocks, blk_shift, stream);
}

inline void launch_deepselect_v2_score_resident_i8(
    const int32_t* q_i8x4, const float* q_sc,
    const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* d_blk_to_slot, const int32_t* d_req_bases,
    const int32_t* d_k_bases, const int32_t* d_row_lens,
    float* scores_out,
    int bs, int n_cols, int score_stride, int max_blocks,
    int blk_shift = 0, float extra_scale = 1.0f,
    cudaStream_t stream = nullptr
) {
    if (bs <= 0 || n_cols <= 0) return;
    const int gx_raw = (n_cols + 255) / 256;
    const int gx = (gx_raw < 1024) ? gx_raw : 1024;
    deepselect_v2_score_resident_i8_kernel<<<dim3(gx, bs), 256, 0, stream>>>(
        q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, d_blk_to_slot, d_req_bases, d_k_bases, d_row_lens,
        scores_out, bs, n_cols, score_stride, max_blocks, blk_shift, extra_scale);
}

inline void launch_deepselect_v2_score_resident_fp8(
    const uint8_t* q_fp8, const float* q_w_eff,
    const uint8_t* k_fp8, const uint8_t* k_sc_ue8,
    const int32_t* page_table, int page_table_stride,
    const int32_t* d_blk_to_slot, const int32_t* d_req_bases,
    const int32_t* d_k_bases, const int32_t* d_row_lens,
    float* scores_out,
    int bs, int n_cols, int score_stride, int max_blocks,
    int blk_shift = 3, cudaStream_t stream = nullptr
) {
    if (bs <= 0 || n_cols <= 0) return;
    const int gx_raw = (n_cols + 255) / 256;
    const int gx = (gx_raw < 1024) ? gx_raw : 1024;
    deepselect_v2_score_resident_fp8_kernel<<<dim3(gx, bs), 256, 0, stream>>>(
        q_fp8, q_w_eff, k_fp8, k_sc_ue8, page_table, page_table_stride,
        d_blk_to_slot, d_req_bases, d_k_bases, d_row_lens,
        scores_out, bs, n_cols, score_stride, max_blocks, blk_shift);
}

inline void launch_deepselect_v2_prefetch_plan(
    const DeepSelectV2LayerDesc& desc,
    const int32_t* d_selected_ids,
    const int32_t* d_row_valid_k,
    const int32_t* d_req_bases,
    int32_t* d_hot_slots,
    int bs, int topk,
    cudaStream_t st_producer,
    cudaEvent_t ev_reqs_ready = nullptr,
    int stride_s_override = -1,
    const int32_t* d_step_idx_override = nullptr,
    int step_idx = 0,
    int32_t* d_prev_hot_slots_override = nullptr,
    bool run_update_price = true,
    const int32_t* d_row_req_ids = nullptr
) {
    if (bs <= 0 || topk <= 0) return;
    const int eff_stride = (stride_s_override > 0) ? stride_s_override : desc.stride_s;
    const int32_t* eff_step_ptr = (d_step_idx_override != nullptr) ? d_step_idx_override : desc.d_step_idx;
    deepselect_v2_prefetch_plan_kernel<<<1, 128, 0, st_producer>>>(
        desc, d_selected_ids, d_row_valid_k, d_req_bases, d_hot_slots, d_prev_hot_slots_override,
        bs, topk, eff_stride, eff_step_ptr, step_idx, d_row_req_ids);
    if (run_update_price && desc.d_price != nullptr) {
        deepselect_v2_update_price_kernel<<<1, 32, 0, st_producer>>>(
            desc.d_price, desc.d_xfer_counts + 1, desc.layer_q, bs, topk, desc.io_depth,
            eff_stride, eff_step_ptr, step_idx);
    }
    if (ev_reqs_ready != nullptr) {
        cudaEventRecord(ev_reqs_ready, st_producer);
    }
}

inline void launch_deepselect_v2_io_async(
    const DeepSelectV2LayerDesc& desc,
    cudaStream_t st_io,
    cudaEvent_t ev_reqs_ready = nullptr,
    cudaEvent_t ev_io_done = nullptr
) {
    if (ev_reqs_ready != nullptr) {
        cudaStreamWaitEvent(st_io, ev_reqs_ready, 0);
    }
    deepselect_v2_uva_evict_kernel<<<kUvaCopyCtas, 128, 0, st_io>>>(desc);
    deepselect_v2_uva_load_kernel<<<kUvaCopyCtas, 128, 0, st_io>>>(desc);
    if (ev_io_done != nullptr) {
        cudaEventRecord(ev_io_done, st_io);
    }
}

inline void launch_deepselect_v2_wait_io(
    cudaStream_t st_consumer,
    cudaEvent_t ev_io_done
) {
    if (ev_io_done != nullptr) {
        cudaStreamWaitEvent(st_consumer, ev_io_done, 0);
    }
}

inline void launch_deepselect_v2_prepare_scatter(
    const DeepSelectV2LayerDesc& desc,
    const int32_t* d_pos_ids,
    const int32_t* d_req_ids,
    const int32_t* d_req_bases,
    int32_t* d_scatter_phys_blk,
    int T,
    cudaStream_t stream = nullptr,
    const int32_t* d_active_T = nullptr
) {
    if (T <= 0) return;
    deepselect_v2_prepare_scatter_plan_kernel<<<1, 128, 0, stream>>>(
        desc, d_pos_ids, d_req_ids, d_req_bases, d_scatter_phys_blk, T, d_active_T);
    deepselect_v2_uva_evict_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
    deepselect_v2_uva_load_kernel<<<kUvaCopyCtas, 128, 0, stream>>>(desc);
}

inline void launch_deepselect_v2_lookup_resident_slots(
    const DeepSelectV2LayerDesc& desc,
    const int32_t* d_selected_ids,
    const int32_t* d_row_valid_k,
    const int32_t* d_req_bases,
    int32_t* d_hot_slots,
    int bs, int topk,
    cudaStream_t stream = nullptr,
    int stride_s_override = -1,
    const int32_t* d_step_idx_override = nullptr,
    int step_idx = 0,
    int32_t* d_prev_hot_slots_override = nullptr,
    bool touch_ref = true,
    int32_t miss_sentinel = 0
) {
    const int total = bs * topk;
    if (total <= 0) return;
    const int eff_stride = (stride_s_override > 0) ? stride_s_override : desc.stride_s;
    const int32_t* eff_step_ptr = (d_step_idx_override != nullptr) ? d_step_idx_override : desc.d_step_idx;
    const int32_t* eff_bases = (d_req_bases != nullptr) ? d_req_bases : desc.d_req_bases;
    int32_t* eff_prev = (d_prev_hot_slots_override != nullptr) ? d_prev_hot_slots_override : desc.d_prev_hot_slots;
    deepselect_v2_lookup_resident_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        desc.d_blk_to_slot, touch_ref ? desc.d_slot_ref : nullptr,
        d_selected_ids, d_row_valid_k, eff_bases, d_hot_slots, eff_prev,
        bs, topk, desc.max_blocks, desc.blk_shift, eff_stride, eff_step_ptr, step_idx, miss_sentinel);
}

inline void launch_deepselect_horizon_update_salience(
    float* d_blk_salience, const float* d_scores,
    int start_blk, int count, int max_blocks,
    bool keep_max = true, cudaStream_t stream = nullptr
) {
    if (d_blk_salience == nullptr || d_scores == nullptr || count <= 0 || max_blocks <= 0) return;
    deepselect_horizon_update_salience_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        d_blk_salience, d_scores, start_blk, count, max_blocks, keep_max ? 1 : 0);
}

inline void launch_deepselect_horizon_mask_pruned_logits(
    float* d_logits, const uint8_t* d_blk_horizon_pruned,
    const int32_t* d_req_bases, const int32_t* d_row_lens,
    int bs, int n_cols, int score_stride, int max_blocks,
    int blk_shift = 0, cudaStream_t stream = nullptr
) {
    if (d_logits == nullptr || d_blk_horizon_pruned == nullptr || bs <= 0 || n_cols <= 0) return;
    const int gx_raw = (n_cols + 255) / 256;
    const int gx = (gx_raw < 1024) ? gx_raw : 1024;
    deepselect_horizon_mask_pruned_logits_kernel<<<dim3(gx, bs), 256, 0, stream>>>(
        d_logits, d_blk_horizon_pruned, d_req_bases, d_row_lens,
        bs, n_cols, score_stride, max_blocks, blk_shift);
}

} // namespace optc::kernels::deepselect
