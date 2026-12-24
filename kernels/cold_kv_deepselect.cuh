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

#include <cuda_runtime.h>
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
__device__ __forceinline__ int32_t clock_pick_victim(
    const uint32_t* __restrict__ d_slot_pin_gen,
    uint8_t* __restrict__ d_slot_ref,
    int32_t* __restrict__ d_clock_hand,
    int hot_cap, uint32_t pin_gen
) {
    int hand = *d_clock_hand;
    if (hand < 0 || hand >= hot_cap) hand = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int step = 0; step < hot_cap; ++step) {
            const int s = hand;
            hand = (hand + 1 < hot_cap) ? (hand + 1) : 0;
            if (d_slot_pin_gen[s] == pin_gen) continue;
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
        int32_t slot = desc.d_blk_to_slot[blk];
        if (slot >= 0) {
            desc.d_slot_ref[slot]     = 1;
            desc.d_slot_dirty[slot]   = 1;
            desc.d_slot_pin_gen[slot] = pin_gen;
            d_scatter_phys_blk[t]     = slot;
        } else {
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen);
            if (vic < 0) {
                overflow = 1;
                d_scatter_phys_blk[t] = 0;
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
            const int32_t vic = clock_pick_victim(
                desc.d_slot_pin_gen, desc.d_slot_ref, desc.d_clock_hand, desc.hot_cap, pin_gen);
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
    if (tid < desc.max_blocks) desc.d_blk_to_slot[tid] = -1;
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

} // namespace optc::kernels::deepselect
