#pragma once
// Option 3B: VRAM Hot-LRU + Host-RAM K8V8 Cold-KV Store (`cold_kv_cache.hpp`)
// Enables 256K..1M Qwen4-35B-A3B context on a single 32 GB RTX 5090 with 0-BIT-DIFF K8V8 parity!
//
// Architecture (verified on real 2.30B @ 16K ctx: 85.4% avg / 92-96% warmed hit rate at 8 MiB/layer!):
//   - Host RAM holds full `max_blocks` K8V8 KV per QSA layer (contiguous 4,096 B K8V8 + 64 B scales per block
//     across Hkv=2 -> 10.3 GiB @ 1M, 2.58 GiB @ 256K; allocated with aligned host memory, NOT pinned!).
//   - RTX 5090 VRAM holds a compact `hot_blocks` LRU pool per QSA layer in NATIVE `qsa_KV_k8v8`/`qsa_KV_sc`
//     layout (default 2,048 or 4,096 blocks/layer = 80..160 MiB TOTAL across all 10 QSA layers!).
//   - On each QSA layer:
//       1) O(1) array-backed intrusive LRU maps requested logical block IDs -> VRAM hot slots.
//       2) Evicted dirty hot slots are gathered into 1x contiguous D2H DMA back to Host RAM.
//       3) Missing cold blocks (~25-75 blocks = 100-300 KiB!) are gathered in parallel by an 8-thread
//          persistent CPU packer into a small pinned staging buffer -> 1x contiguous H2D Copy-Engine DMA
//          -> `cold_kv_scatter_packed_to_hot_kernel` places them in VRAM -> feeds REAL `qsa_flash_decode_k8v8`!

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <malloc.h>
#include <immintrin.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>
#include "cold_kv_deepselect.cuh"
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace optc::kernels {

// Scatter `n_blks` contiguous packed Cold-KV blocks [n_blks, Hkv, 2048 B] + [n_blks, Hkv, 8 f32]
// into native VRAM Hot-LRU pool [hot_pages, Hkv, 128, 2048 B] at physical slot `dst_slots[bi]`!
__global__ void cold_kv_scatter_packed_to_hot_kernel(
    const uint8_t* __restrict__ packed_kv, // [n_blks, Hkv, 2048]
    const float*   __restrict__ packed_sc, // [n_blks, Hkv, 8]
    const int32_t* __restrict__ dst_slots, // [n_blks] physical slot in [0..hot_cap-1]
    uint8_t*       __restrict__ hot_kv,    // [hot_pages, Hkv, 128, 2048]
    float*         __restrict__ hot_sc,    // [hot_pages, Hkv, 128, 8]
    int n_blks, int Hkv
) {
    const int bi  = blockIdx.x;
    const int hkv = blockIdx.y;
    if (bi >= n_blks || hkv >= Hkv) return;
    const int tid = threadIdx.x; // 128 threads -> 128 x uint4 = 2048 B = 1 load+store/thread!
    const int phys_blk = dst_slots[bi];
    const int page_id  = phys_blk >> 7;
    const int blk_in_p = phys_blk & 127;
    const size_t dst_bidx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_p;
    const size_t src_bidx = static_cast<size_t>(bi) * Hkv + hkv;

    reinterpret_cast<uint4*>(hot_kv + dst_bidx * 2048)[tid] =
        reinterpret_cast<const uint4*>(packed_kv + src_bidx * 2048)[tid];
    if (tid < 8) {
        hot_sc[dst_bidx * 8 + tid] = packed_sc[src_bidx * 8 + tid];
    }
}

// Inverse: gather `n_blks` dirty VRAM Hot-LRU slots -> contiguous packed buffer for 1x D2H DMA!
__global__ void cold_kv_gather_hot_to_packed_kernel(
    const uint8_t* __restrict__ hot_kv,    // [hot_pages, Hkv, 128, 2048]
    const float*   __restrict__ hot_sc,    // [hot_pages, Hkv, 128, 8]
    const int32_t* __restrict__ src_slots, // [n_blks] physical slot in [0..hot_cap-1]
    uint8_t*       __restrict__ packed_kv, // [n_blks, Hkv, 2048]
    float*         __restrict__ packed_sc, // [n_blks, Hkv, 8]
    int n_blks, int Hkv
) {
    const int bi  = blockIdx.x;
    const int hkv = blockIdx.y;
    if (bi >= n_blks || hkv >= Hkv) return;
    const int tid = threadIdx.x; // 128 threads
    const int phys_blk = src_slots[bi];
    const int page_id  = phys_blk >> 7;
    const int blk_in_p = phys_blk & 127;
    const size_t src_bidx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_p;
    const size_t dst_bidx = static_cast<size_t>(bi) * Hkv + hkv;

    reinterpret_cast<uint4*>(packed_kv + dst_bidx * 2048)[tid] =
        reinterpret_cast<const uint4*>(hot_kv + src_bidx * 2048)[tid];
    if (tid < 8) {
        packed_sc[dst_bidx * 8 + tid] = hot_sc[src_bidx * 8 + tid];
    }
}

} // namespace optc::kernels

namespace optc {

struct ColdKvStats {
    uint64_t lookups    = 0;
    uint64_t hits       = 0;
    uint64_t misses     = 0;
    uint64_t dirty_wb   = 0;
    uint64_t h2d_bytes  = 0;
    uint64_t d2h_bytes  = 0;
    void reset() { lookups = hits = misses = dirty_wb = h2d_bytes = d2h_bytes = 0; }
};

// Track D3a-3: Opt-in Tier-3 Safe File-Backed NVMe Spill for DeepSelect v2 Cold-KV (>48 GiB pools)
// Default `enabled == false` -> 0 B extra RAM/VRAM, `d_blk_to_ram_slot == nullptr`, zero runtime overhead.
struct ColdKvTier3Config {
    bool        enabled           = false;
    std::string spill_dir;
    size_t      ram_budget_bytes  = 0;
    size_t      nvme_budget_bytes = 0;
    size_t      staging_mb        = 16;
};

struct ColdKvTier3Stats {
    uint64_t stage_calls      = 0;
    uint64_t ram_hits         = 0;
    uint64_t nvme_reads       = 0;
    uint64_t nvme_writes      = 0;
    uint64_t nvme_read_bytes  = 0;
    uint64_t nvme_write_bytes = 0;
    void reset() {
        stage_calls = ram_hits = nvme_reads = nvme_writes = nvme_read_bytes = nvme_write_bytes = 0;
    }
};

// Quick Hit M6d: Opt-in BasinKV `--horizon` Selective Prefill Config & Telemetry
// Strictly opt-in (`enabled == false` by default -> 0 B extra RAM/VRAM, 0 hot-path overhead!).
struct ColdKvHorizonConfig {
    bool  enabled              = false; // `--cold-kv-horizon` / `OPTC_COLD_KV_HORIZON=1`
    int   recent_window_blocks = 1024;  // Recent window protected from archive skip (4,096 tok @ 4-tok/blk)
    float salience_threshold   = 0.5f;  // Sealed middle blocks with salience < threshold skip host archive
};

struct ColdKvHorizonStats {
    uint64_t skipped_evicts    = 0;
    uint64_t skipped_loads     = 0;
    uint64_t preserved_salient = 0;
    uint64_t preserved_window  = 0;
    void reset() { skipped_evicts = skipped_loads = preserved_salient = preserved_window = 0; }
};

class ColdKvStore {
public:
    static constexpr int kPackThreads               = 8;
    static constexpr int kDefaultPrefixMirrorTokens = 2048; // 512 blks @ 4 tok/blk = 20 MiB across 10 QSA layers!

    struct LayerState {
        uint8_t* h_kv = nullptr; // [max_blocks, Hkv * 2048] aligned or pinned UVA host RAM
        float*   h_sc = nullptr; // [max_blocks, Hkv * 8] aligned or pinned UVA host RAM
        bool     host_pinned_uva = false;
        // Track A A7: GPU-resident CLOCK Hot-Cache Directory + Zero-Copy UVA descriptors
        uint8_t*  d_host_kv_uva  = nullptr;
        float*    d_host_sc_uva  = nullptr;
        int32_t*  d_blk_to_slot  = nullptr;
        int32_t*  d_slot_to_blk  = nullptr;
        uint8_t*  d_slot_dirty   = nullptr;
        uint8_t*  d_slot_ref     = nullptr;
        uint32_t* d_slot_pin_gen = nullptr;
        int32_t*  d_clock_hand   = nullptr;
        uint32_t* d_cur_pin_gen  = nullptr;
        std::vector<int32_t> blk_to_slot; // [max_blocks] -> [0..hot_cap-1] or -1
        std::vector<int32_t> slot_to_blk; // [hot_cap] -> logical blk_id or -1
        std::vector<uint8_t> slot_dirty;  // [hot_cap] -> 1 if modified in VRAM since last flush
        std::vector<uint32_t> slot_pin_gen; // [hot_cap] -> pinned in current step if == cur_pin_gen
        std::vector<int32_t> lru_prev;    // intrusive O(1) doubly-linked LRU
        std::vector<int32_t> lru_next;
        int32_t lru_head = -1; // MRU
        int32_t lru_tail = -1; // LRU (evict victim!)
        uint32_t cur_pin_gen = 1;
        // Track D3a-3: Tier-3 NVMe Spill per-layer CLOCK directory (empty / nullptr when disabled -> 0 B!)
        int32_t*              d_blk_to_ram_slot = nullptr; // [max_blocks] device mirror when tier3 active
        std::vector<int32_t>  blk_to_ram_slot;             // [max_blocks] -> [0..ram_blocks-1] or -1
        std::vector<int32_t>  ram_slot_to_blk;             // [ram_blocks] -> logical blk_id or -1
        std::vector<uint8_t>  ram_dirty;                   // [ram_blocks] -> 1 if modified vs NVMe
        std::vector<uint8_t>  ram_ref;                     // [ram_blocks] -> CLOCK second-chance ref bit
        std::vector<uint32_t> ram_pin_gen;                 // [ram_blocks] -> pinned in current stage op
        std::vector<uint8_t>  blk_on_nvme;                 // [max_blocks] -> 1 once persisted to Tier-3 file
        std::vector<uint64_t> ram_clean_hash_lo;           // [ram_blocks] -> 128-bit clean fingerprint (lo)
        std::vector<uint64_t> ram_clean_hash_hi;           // [ram_blocks] -> 128-bit clean fingerprint (hi)
        int32_t               ram_clock_hand  = 0;
        uint32_t              ram_cur_pin_gen = 1;
        // Quick Hit M6d: Opt-in BasinKV `--horizon` per-layer metadata (nullptr/empty when disabled -> 0 B!)
        float*                d_blk_salience       = nullptr; // [max_blocks]
        uint8_t*              d_blk_horizon_pruned = nullptr; // [max_blocks]
        int32_t*              d_horizon_stats      = nullptr; // [4]
        std::vector<float>    h_blk_salience;                 // CPU fallback mirror
        std::vector<uint8_t>  h_blk_horizon_pruned;           // CPU fallback mirror
    };

    bool graphed_mode = true; // Track A A7: CUDA-Graphed DeepSelect Cold-KV (OPTC_COLD_KV_GRAPH=0 for legacy CPU LRU)
    int n_qsa      = 0;
    int Hkv        = 2;
    int max_blocks = 0;
    int hot_cap    = 0; // multiple of 128 (pages * 128)
    int stage_cap  = 0; // max blocks in single DMA batch (== hot_cap)
    int io_max_T   = 64;
    size_t blk_kv_bytes = 0; // Hkv * 2048 (4096 B for Hkv=2)
    size_t blk_sc_floats = 0; // Hkv * 8 (16 floats for Hkv=2)
    // Quick Hit M6d: Pinned GPU Prefix Mirror + Opt-In BasinKV `--horizon` Selective Prefill
    bool                prefix_mirror_enabled_ = false;
    int                 prefix_mirror_blocks_  = 0;
    ColdKvHorizonConfig horizon_cfg_{};
    ColdKvHorizonStats  horizon_cpu_stats_{};
    int32_t             horizon_cpu_head_blk_  = 0;

    std::vector<LayerState> layers;
    ColdKvStats stats{};

    // Pinned host staging + device staging (shared across all 10 QSA layers!)
    uint8_t* h_stage_kv = nullptr;
    float*   h_stage_sc = nullptr;
    int32_t* h_stage_slots = nullptr;
    int32_t* h_sparse_io = nullptr;     // [io_max_T, 512]
    int32_t* h_phys_slots_io = nullptr; // [io_max_T, 512]
    int32_t* h_scatter_phys_io = nullptr; // [io_max_T]
    int32_t* h_pos_io = nullptr;        // [io_max_T]

    uint8_t* d_stage_kv = nullptr;
    float*   d_stage_sc = nullptr;
    int32_t* d_stage_slots = nullptr;
    int32_t* d_sparse_hot_slots = nullptr; // [io_max_T, 512]
    int32_t* d_scatter_phys_blk = nullptr; // [io_max_T]
    // Shared DeepSelect GPU transfer queues (allocated once, shared across all QSA layers on stream!)
    int32_t* d_ds_evict_slot   = nullptr; // [hot_cap]
    int32_t* d_ds_evict_blk    = nullptr; // [hot_cap]
    int32_t* d_ds_miss_slot    = nullptr; // [hot_cap]
    int32_t* d_ds_miss_blk     = nullptr; // [hot_cap]
    int32_t* d_ds_raw_miss_idx = nullptr; // [ds_raw_miss_cap]
    int32_t* d_ds_raw_miss_blk = nullptr; // [ds_raw_miss_cap]
    int32_t* d_ds_xfer_counts  = nullptr; // [3]
    int      ds_raw_miss_cap   = 0;

    // Track D3b (A7-v2): DeepSelect v2 + StrideKV multi-request async prefetch state
    bool     v2_enabled      = false;
    int      v2_kv_blk_bytes = 2048;
    int      v2_sc_floats    = 8;
    int      v2_blk_shift    = 0;
    int      v2_tok_shift    = 2;
    int      v2_page_shift   = 7;
    int      v2_max_bs       = 1;
    int      v2_max_topk     = 512;
    int      v2_io_depth     = 256;
    int      v2_stride_s     = 1;
    float*   d_v2_price          = nullptr; // [n_qsa] per-layer adaptive residency price[q]
    float*   d_v2_delta          = nullptr; // [v2_max_bs] scratch per-request residency bonus delta
    int32_t* d_v2_req_bases      = nullptr; // [v2_max_bs] per-request base offset in d_blk_to_slot
    int32_t* d_v2_prev_hot_slots = nullptr; // [n_qsa * v2_max_bs * v2_max_topk] StrideKV persistent slots
    int32_t* d_v2_step_idx       = nullptr; // [1] device step counter for CUDA-Graphed StrideKV
    cudaStream_t st_io_          = nullptr; // dedicated non-blocking async UVA IO stream
    std::vector<cudaEvent_t> ev_reqs_ready_;
    std::vector<cudaEvent_t> ev_io_done_;

    // Track D3a-3: Tier-3 File-Backed NVMe Spill state (0 B allocated when tier3_enabled_ == false)
    struct T3IoItem {
        int32_t blk;
        int32_t ram_slot;
    };
    struct T3Extent {
        int32_t start_blk;
        int32_t count;
        size_t  item_begin;
    };
    static constexpr size_t kT3SectorBytes  = 4096ULL;
    static constexpr int    kT3MaxOpsPerBuf = 32;

    bool                  tier3_enabled_         = false;
    bool                  tier3_direct_iocp_     = false;
    int                   tier3_ram_blocks_      = 0;
    size_t                tier3_nvme_blk_stride_ = kT3SectorBytes;
    uint64_t              tier3_nvme_file_bytes_ = 0;
    std::string           tier3_spill_file_path_;
    uint8_t*              h_t3_stage_[2]         = {nullptr, nullptr};
    size_t                t3_stage_buf_bytes_    = 0;
    size_t                t3_stage_max_blks_     = 0;
    std::vector<int32_t>  t3_vram_slot_to_blk_;
    std::vector<uint8_t>  t3_vram_slot_dirty_;
    std::vector<int32_t>  t3_unique_needed_;
    std::vector<T3IoItem> t3_evict_items_;
    std::vector<T3IoItem> t3_fill_items_;
    std::vector<T3Extent> t3_extents_;
    ColdKvTier3Stats      tier3_stats_{};
#ifdef _WIN32
    HANDLE                t3_file_               = INVALID_HANDLE_VALUE;
    HANDLE                t3_iocp_               = nullptr;
#else
    int                   t3_fd_                 = -1;
#endif

    // Strict H2D host-buffer completion events (prevents CPU from clobbering pinned host staging while async H2D is in flight!)
    cudaEvent_t ev_stage_h2d = nullptr;
    cudaEvent_t ev_phys_h2d  = nullptr;
    cudaEvent_t ev_scat_h2d  = nullptr;

    // Persistent 8-thread worker pool for parallel host RAM gather/scatter!
    std::vector<std::thread> workers;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop_workers{false};
    int job_mode = 0; // 0 = pack (host->stage), 1 = unpack (stage->host)
    const LayerState* job_layer = nullptr;
    const int32_t* job_blks = nullptr;
    int job_n = 0;

    // Reusable per-step scratch vectors (zero alloc in hot path!)
    std::vector<int32_t> tmp_evict_slots;
    std::vector<int32_t> tmp_evict_blks;
    std::vector<int32_t> tmp_miss_slots;
    std::vector<int32_t> tmp_miss_blks;

    ColdKvStore() = default;
    ~ColdKvStore() { destroy(); }
    ColdKvStore(const ColdKvStore&) = delete;
    ColdKvStore& operator=(const ColdKvStore&) = delete;

    static void* alloc_aligned(size_t bytes) {
#ifdef _WIN32
        void* p = _aligned_malloc(bytes, 64);
        if (!p) throw std::bad_alloc();
        return p;
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || !p) throw std::bad_alloc();
        return p;
#endif
    }
    static void free_aligned(void* p) {
        if (!p) return;
#ifdef _WIN32
        _aligned_free(p);
#else
        free(p);
#endif
    }

    void start_workers() {
        if (!workers.empty()) return;
        stop_workers.store(false, std::memory_order_relaxed);
        for (int w = 0; w < kPackThreads; ++w) {
            workers.emplace_back([this, w]() {
                uint64_t my_gen = 0;
                while (true) {
                    while (job_gen.load(std::memory_order_acquire) == my_gen) {
                        if (stop_workers.load(std::memory_order_relaxed)) return;
#ifdef _WIN32
                        _mm_pause();
#else
                        __builtin_ia32_pause();
#endif
                    }
                    my_gen = job_gen.load(std::memory_order_acquire);
                    const int per = (job_n + kPackThreads - 1) / kPackThreads;
                    const int beg = w * per;
                    const int end = std::min(job_n, beg + per);
                    const LayerState* ls = job_layer;
                    if (job_mode == 0) {
                        for (int i = beg; i < end; ++i) {
                            const size_t b = static_cast<size_t>(job_blks[i]);
                            std::memcpy(h_stage_kv + static_cast<size_t>(i) * blk_kv_bytes,
                                        ls->h_kv + b * blk_kv_bytes, blk_kv_bytes);
                            std::memcpy(h_stage_sc + static_cast<size_t>(i) * blk_sc_floats,
                                        ls->h_sc + b * blk_sc_floats, blk_sc_floats * sizeof(float));
                        }
                    } else {
                        for (int i = beg; i < end; ++i) {
                            const size_t b = static_cast<size_t>(job_blks[i]);
                            std::memcpy(ls->h_kv + b * blk_kv_bytes,
                                        h_stage_kv + static_cast<size_t>(i) * blk_kv_bytes, blk_kv_bytes);
                            std::memcpy(ls->h_sc + b * blk_sc_floats,
                                        h_stage_sc + static_cast<size_t>(i) * blk_sc_floats, blk_sc_floats * sizeof(float));
                        }
                    }
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void run_pack_job(int mode, const LayerState& ls, const int32_t* blks, int n) {
        if (n <= 0) return;
        if (n < 16) {
            // Avoid thread wake overhead for tiny batches!
            if (mode == 0) {
                for (int i = 0; i < n; ++i) {
                    const size_t b = static_cast<size_t>(blks[i]);
                    std::memcpy(h_stage_kv + static_cast<size_t>(i) * blk_kv_bytes,
                                ls.h_kv + b * blk_kv_bytes, blk_kv_bytes);
                    std::memcpy(h_stage_sc + static_cast<size_t>(i) * blk_sc_floats,
                                ls.h_sc + b * blk_sc_floats, blk_sc_floats * sizeof(float));
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    const size_t b = static_cast<size_t>(blks[i]);
                    std::memcpy(ls.h_kv + b * blk_kv_bytes,
                                h_stage_kv + static_cast<size_t>(i) * blk_kv_bytes, blk_kv_bytes);
                    std::memcpy(ls.h_sc + b * blk_sc_floats,
                                h_stage_sc + static_cast<size_t>(i) * blk_sc_floats, blk_sc_floats * sizeof(float));
                }
            }
            return;
        }
        job_mode = mode;
        job_layer = &ls;
        job_blks = blks;
        job_n = n;
        done_cnt.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        while (done_cnt.load(std::memory_order_acquire) < kPackThreads) {
#ifdef _WIN32
            _mm_pause();
#else
            __builtin_ia32_pause();
#endif
        }
    }

    void init(int n_qsa_layers, int hkv, int max_seq_tokens, int hot_blocks_per_layer, int max_T_io) {
        destroy();
        n_qsa = n_qsa_layers;
        Hkv = hkv;
        max_blocks = (max_seq_tokens + 3) / 4;
        hot_cap = std::max(1024, ((hot_blocks_per_layer + 127) / 128) * 128);
        stage_cap = std::min(hot_cap, 16384);
        io_max_T = std::max(64, max_T_io);
        blk_kv_bytes = static_cast<size_t>(Hkv) * 2048ULL;
        blk_sc_floats = static_cast<size_t>(Hkv) * 8ULL;

        // Track A A7: Default ON CUDA-Graphed DeepSelect Cold-KV unless OPTC_COLD_KV_GRAPH=0
        graphed_mode = true;
        if (const char* env_g = std::getenv("OPTC_COLD_KV_GRAPH")) {
            if (env_g[0] == '0' || env_g[0] == 'f' || env_g[0] == 'F' || env_g[0] == 'n' || env_g[0] == 'N') {
                graphed_mode = false;
            }
        }

        auto free_layer_ds_gpu = [](LayerState& ls) {
            if (ls.d_blk_to_slot)  { cudaFree(ls.d_blk_to_slot);  ls.d_blk_to_slot  = nullptr; }
            if (ls.d_slot_to_blk)  { cudaFree(ls.d_slot_to_blk);  ls.d_slot_to_blk  = nullptr; }
            if (ls.d_slot_dirty)   { cudaFree(ls.d_slot_dirty);   ls.d_slot_dirty   = nullptr; }
            if (ls.d_slot_ref)     { cudaFree(ls.d_slot_ref);     ls.d_slot_ref     = nullptr; }
            if (ls.d_slot_pin_gen) { cudaFree(ls.d_slot_pin_gen); ls.d_slot_pin_gen = nullptr; }
            if (ls.d_clock_hand)   { cudaFree(ls.d_clock_hand);   ls.d_clock_hand   = nullptr; }
            if (ls.d_cur_pin_gen)  { cudaFree(ls.d_cur_pin_gen);  ls.d_cur_pin_gen  = nullptr; }
        };
        auto free_shared_ds_gpu = [&]() {
            if (d_ds_evict_slot)   { cudaFree(d_ds_evict_slot);   d_ds_evict_slot   = nullptr; }
            if (d_ds_evict_blk)    { cudaFree(d_ds_evict_blk);    d_ds_evict_blk    = nullptr; }
            if (d_ds_miss_slot)    { cudaFree(d_ds_miss_slot);    d_ds_miss_slot    = nullptr; }
            if (d_ds_miss_blk)     { cudaFree(d_ds_miss_blk);     d_ds_miss_blk     = nullptr; }
            if (d_ds_raw_miss_idx) { cudaFree(d_ds_raw_miss_idx); d_ds_raw_miss_idx = nullptr; }
            if (d_ds_raw_miss_blk) { cudaFree(d_ds_raw_miss_blk); d_ds_raw_miss_blk = nullptr; }
            if (d_ds_xfer_counts)  { cudaFree(d_ds_xfer_counts);  d_ds_xfer_counts  = nullptr; }
            ds_raw_miss_cap = 0;
        };

        layers.resize(n_qsa);
        for (int qi = 0; qi < n_qsa; ++qi) {
            auto& ls = layers[qi];
            if (graphed_mode) {
                cudaError_t e1 = cudaHostAlloc(&ls.h_kv, static_cast<size_t>(max_blocks) * blk_kv_bytes, cudaHostAllocMapped);
                cudaError_t e2 = (e1 == cudaSuccess)
                    ? cudaHostAlloc(&ls.h_sc, static_cast<size_t>(max_blocks) * blk_sc_floats * sizeof(float), cudaHostAllocMapped)
                    : e1;
                if (e1 == cudaSuccess && e2 == cudaSuccess &&
                    cudaHostGetDevicePointer(&ls.d_host_kv_uva, ls.h_kv, 0) == cudaSuccess &&
                    cudaHostGetDevicePointer(&ls.d_host_sc_uva, ls.h_sc, 0) == cudaSuccess &&
                    cudaMalloc(&ls.d_blk_to_slot,  static_cast<size_t>(max_blocks) * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&ls.d_slot_to_blk,  static_cast<size_t>(hot_cap) * sizeof(int32_t))    == cudaSuccess &&
                    cudaMalloc(&ls.d_slot_dirty,   static_cast<size_t>(hot_cap) * sizeof(uint8_t))    == cudaSuccess &&
                    cudaMalloc(&ls.d_slot_ref,     static_cast<size_t>(hot_cap) * sizeof(uint8_t))    == cudaSuccess &&
                    cudaMalloc(&ls.d_slot_pin_gen, static_cast<size_t>(hot_cap) * sizeof(uint32_t))   == cudaSuccess &&
                    cudaMalloc(&ls.d_clock_hand,   sizeof(int32_t))                                   == cudaSuccess &&
                    cudaMalloc(&ls.d_cur_pin_gen,  sizeof(uint32_t))                                  == cudaSuccess) {
                    ls.host_pinned_uva = true;
                } else {
                    free_layer_ds_gpu(ls);
                    if (ls.h_kv) { cudaFreeHost(ls.h_kv); ls.h_kv = nullptr; }
                    if (ls.h_sc) { cudaFreeHost(ls.h_sc); ls.h_sc = nullptr; }
                    ls.d_host_kv_uva = nullptr;
                    ls.d_host_sc_uva = nullptr;
                    graphed_mode = false;
                }
            }
            if (!ls.host_pinned_uva) {
                ls.h_kv = static_cast<uint8_t*>(alloc_aligned(static_cast<size_t>(max_blocks) * blk_kv_bytes));
                ls.h_sc = static_cast<float*>(alloc_aligned(static_cast<size_t>(max_blocks) * blk_sc_floats * sizeof(float)));
            }
            ls.blk_to_slot.assign(max_blocks, -1);
            ls.slot_to_blk.assign(hot_cap, -1);
            ls.slot_dirty.assign(hot_cap, 0);
            ls.slot_pin_gen.assign(hot_cap, 0);
            ls.lru_prev.resize(hot_cap);
            ls.lru_next.resize(hot_cap);
            reset_layer_lru(ls);
        }
        // If any layer fell back from pinned UVA, disable graphed_mode uniformly and release partial GPU state
        for (const auto& ls : layers) {
            if (!ls.host_pinned_uva) { graphed_mode = false; break; }
        }
        if (graphed_mode) {
            ds_raw_miss_cap = std::max(hot_cap, io_max_T * 1024);
            const bool shared_ok =
                cudaMalloc(&d_ds_evict_slot,   static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
                cudaMalloc(&d_ds_evict_blk,    static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
                cudaMalloc(&d_ds_miss_slot,    static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
                cudaMalloc(&d_ds_miss_blk,     static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
                cudaMalloc(&d_ds_raw_miss_idx, static_cast<size_t>(ds_raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&d_ds_raw_miss_blk, static_cast<size_t>(ds_raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&d_ds_xfer_counts,  3 * sizeof(int32_t))                                    == cudaSuccess;
            if (!shared_ok) {
                free_shared_ds_gpu();
                graphed_mode = false;
            }
        }
        if (!graphed_mode) {
            for (auto& ls : layers) free_layer_ds_gpu(ls);
        } else {
            for (int qi = 0; qi < n_qsa; ++qi) {
                kernels::deepselect::launch_deepselect_reset(make_ds_desc(qi, nullptr, nullptr), nullptr);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                free_shared_ds_gpu();
                for (auto& ls : layers) free_layer_ds_gpu(ls);
                graphed_mode = false;
            } else {
                std::printf("[ColdKvStore] DeepSelect CUDA-Graphed Cold-KV ACTIVE (%d layers x %d hot blks, 32-CTA UVA slab)\n",
                            n_qsa, hot_cap);
            }
        }

        // Pinned bounce buffers (only ~16 MiB total for 4K hot blocks!)
        cudaHostAlloc(&h_stage_kv, static_cast<size_t>(stage_cap) * blk_kv_bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_stage_sc, static_cast<size_t>(stage_cap) * blk_sc_floats * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_stage_slots, static_cast<size_t>(stage_cap) * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_sparse_io, static_cast<size_t>(io_max_T) * 512 * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_phys_slots_io, static_cast<size_t>(io_max_T) * 512 * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_scatter_phys_io, static_cast<size_t>(io_max_T) * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_pos_io, static_cast<size_t>(io_max_T) * sizeof(int32_t), cudaHostAllocDefault);

        cudaMalloc(&d_stage_kv, static_cast<size_t>(stage_cap) * blk_kv_bytes);
        cudaMalloc(&d_stage_sc, static_cast<size_t>(stage_cap) * blk_sc_floats * sizeof(float));
        cudaMalloc(&d_stage_slots, static_cast<size_t>(stage_cap) * sizeof(int32_t));
        cudaMalloc(&d_sparse_hot_slots, static_cast<size_t>(io_max_T) * 512 * sizeof(int32_t));
        cudaMalloc(&d_scatter_phys_blk, static_cast<size_t>(io_max_T) * sizeof(int32_t));
        cudaEventCreateWithFlags(&ev_stage_h2d, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_phys_h2d,  cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_scat_h2d,  cudaEventDisableTiming);

        tmp_evict_slots.reserve(stage_cap);
        tmp_evict_blks.reserve(stage_cap);
        tmp_miss_slots.reserve(stage_cap);
        tmp_miss_blks.reserve(stage_cap);
        configure_m6d_from_env_(/*tok_shift=*/2);
        start_workers();
    }

    // Track D3b (A7-v2) + Track D3a-3 (Tier-3 NVMe Spill):
    // Initialize multi-request DeepSelect v2 + StrideKV store with parameterized codec and optional Tier-3 NVMe spill.
    // Returns true on success; when `tier3.enabled == true`, fails closed (returns false with 0 leaked files/memory).
    bool init_v2(
        int n_sparse_layers,
        kernels::deepselect::ColdKvCodecSpec codec,
        int total_logical_blocks,
        int hot_blocks_per_layer,
        int max_bs = 1,
        int max_topk = 512,
        int io_depth = 256,
        int stride_s = 1,
        const ColdKvTier3Config& tier3 = {}
    ) {
        destroy();
        if (n_sparse_layers <= 0 || total_logical_blocks <= 0 || codec.Hkv <= 0 || codec.kv_blk_bytes <= 0) {
            if (tier3.enabled) return false;
            throw std::invalid_argument("ColdKvStore::init_v2: invalid geometry parameters");
        }
        const int page_blks = 1 << codec.page_shift;
        n_qsa           = n_sparse_layers;
        Hkv             = codec.Hkv;
        max_blocks      = total_logical_blocks;
        hot_cap         = std::max(page_blks, ((hot_blocks_per_layer + page_blks - 1) / page_blks) * page_blks);
        stage_cap       = std::min(hot_cap, 16384);
        io_max_T        = std::max(64, max_bs);
        blk_kv_bytes    = static_cast<size_t>(Hkv) * static_cast<size_t>(codec.kv_blk_bytes);
        blk_sc_floats   = static_cast<size_t>(Hkv) * static_cast<size_t>(codec.sc_floats);
        graphed_mode    = true;
        v2_enabled      = true;
        v2_kv_blk_bytes = codec.kv_blk_bytes;
        v2_sc_floats    = codec.sc_floats;
        v2_blk_shift    = codec.blk_shift;
        v2_tok_shift    = codec.tok_shift;
        v2_page_shift   = codec.page_shift;
        v2_max_bs       = std::max(1, std::min(max_bs, kernels::deepselect::kMaxBatchV2));
        v2_max_topk     = std::max(1, max_topk);
        v2_io_depth     = std::max(2, io_depth);
        v2_stride_s     = std::max(1, stride_s);

        int kv_ram_blocks = max_blocks;
        if (tier3.enabled) {
            // Fail-closed validation of spill directory & RAM/NVMe budgets
            if (tier3.spill_dir.empty() || blk_kv_bytes == 0) {
                destroy();
                return false;
            }
            if (static_cast<size_t>(n_qsa) > (std::numeric_limits<size_t>::max() / blk_kv_bytes)) {
                destroy();
                return false;
            }
            const size_t per_ram_blk_all_layers = static_cast<size_t>(n_qsa) * blk_kv_bytes;
            if (tier3.ram_budget_bytes < per_ram_blk_all_layers) {
                destroy();
                return false;
            }
            const size_t budget_ram_blocks = tier3.ram_budget_bytes / per_ram_blk_all_layers;
            const int capped_ram_blocks = static_cast<int>(
                std::min<size_t>(static_cast<size_t>(max_blocks), budget_ram_blocks));
            if (capped_ram_blocks < hot_cap + 16) {
                destroy();
                return false;
            }

            const size_t nvme_stride = ((blk_kv_bytes + kT3SectorBytes - 1ULL) / kT3SectorBytes) * kT3SectorBytes;
            const uint64_t total_layer_blks = static_cast<uint64_t>(n_qsa) * static_cast<uint64_t>(max_blocks);
            if (nvme_stride == 0 || total_layer_blks > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(nvme_stride))) {
                destroy();
                return false;
            }
            const uint64_t required_nvme_bytes = total_layer_blks * static_cast<uint64_t>(nvme_stride);
            if (tier3.nvme_budget_bytes < required_nvme_bytes || required_nvme_bytes == 0) {
                destroy();
                return false;
            }

            std::error_code ec;
            std::filesystem::path dir_path(tier3.spill_dir);
            if (!std::filesystem::exists(dir_path, ec)) {
                if (!std::filesystem::create_directories(dir_path, ec) || ec) {
                    destroy();
                    return false;
                }
            }
            if (!std::filesystem::is_directory(dir_path, ec) || ec) {
                destroy();
                return false;
            }

            tier3_enabled_         = true;
            tier3_ram_blocks_      = capped_ram_blocks;
            tier3_nvme_blk_stride_ = nvme_stride;
            tier3_nvme_file_bytes_ = required_nvme_bytes;
            kv_ram_blocks          = capped_ram_blocks;

            if (!open_tier3_backing_file_(dir_path, required_nvme_bytes)) {
                destroy();
                return false;
            }

            // Bounded 2x pinned 4096 B-aligned staging buffers (`staging_mb` total budget across both, capped <= 128 MiB)
            const size_t clamped_stage_mb = std::min<size_t>(tier3.staging_mb > 0 ? tier3.staging_mb : 16ULL, 128ULL);
            const size_t req_stage_total = clamped_stage_mb << 20;
            size_t per_buf = std::max<size_t>(nvme_stride, ((req_stage_total / 2ULL) / nvme_stride) * nvme_stride);
            const size_t max_single_layer_bytes = static_cast<size_t>(max_blocks) * nvme_stride;
            if (max_single_layer_bytes >= nvme_stride && per_buf > max_single_layer_bytes) {
                per_buf = max_single_layer_bytes;
            }
            per_buf = std::min<size_t>(per_buf, 64ULL << 20); // cap single DWORD IO <= 64 MiB
            per_buf = std::max<size_t>(nvme_stride, (per_buf / nvme_stride) * nvme_stride);
            t3_stage_buf_bytes_ = per_buf;
            t3_stage_max_blks_  = per_buf / nvme_stride;
            if (cudaHostAlloc(&h_t3_stage_[0], t3_stage_buf_bytes_, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&h_t3_stage_[1], t3_stage_buf_bytes_, cudaHostAllocDefault) != cudaSuccess) {
                destroy();
                return false;
            }
            t3_vram_slot_to_blk_.resize(hot_cap, -1);
            t3_vram_slot_dirty_.resize(hot_cap, 0);
            t3_unique_needed_.reserve(static_cast<size_t>(capped_ram_blocks));
            t3_evict_items_.reserve(static_cast<size_t>(capped_ram_blocks));
            t3_fill_items_.reserve(static_cast<size_t>(capped_ram_blocks));
            t3_extents_.reserve(static_cast<size_t>(capped_ram_blocks));
        }

        layers.resize(n_qsa);
        for (int qi = 0; qi < n_qsa; ++qi) {
            auto& ls = layers[qi];
            // Mark host_pinned_uva BEFORE cudaHostAlloc so any OOM error path in destroy() calls cudaFreeHost, never free_aligned!
            ls.host_pinned_uva = true;
            if (cudaHostAlloc(&ls.h_kv, static_cast<size_t>(kv_ram_blocks) * blk_kv_bytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&ls.d_host_kv_uva, ls.h_kv, 0) != cudaSuccess) {
                destroy();
                if (tier3.enabled) return false;
                throw std::runtime_error("ColdKvStore::init_v2: cudaHostAllocMapped failed for KV slab");
            }
            if (blk_sc_floats > 0) {
                // Keep scales 100% RAM-resident even in Tier-3 mode (tiny: 64 B/blk for K8V8/K4V4)
                if (cudaHostAlloc(&ls.h_sc, static_cast<size_t>(max_blocks) * blk_sc_floats * sizeof(float), cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ls.d_host_sc_uva, ls.h_sc, 0) != cudaSuccess) {
                    destroy();
                    if (tier3.enabled) return false;
                    throw std::runtime_error("ColdKvStore::init_v2: cudaHostAllocMapped failed for scale slab");
                }
            }
            if (cudaMalloc(&ls.d_blk_to_slot,  static_cast<size_t>(max_blocks) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&ls.d_slot_to_blk,  static_cast<size_t>(hot_cap) * sizeof(int32_t))    != cudaSuccess ||
                cudaMalloc(&ls.d_slot_dirty,   static_cast<size_t>(hot_cap) * sizeof(uint8_t))    != cudaSuccess ||
                cudaMalloc(&ls.d_slot_ref,     static_cast<size_t>(hot_cap) * sizeof(uint8_t))    != cudaSuccess ||
                cudaMalloc(&ls.d_slot_pin_gen, static_cast<size_t>(hot_cap) * sizeof(uint32_t))   != cudaSuccess ||
                cudaMalloc(&ls.d_clock_hand,   sizeof(int32_t))                                   != cudaSuccess ||
                cudaMalloc(&ls.d_cur_pin_gen,  sizeof(uint32_t))                                  != cudaSuccess) {
                destroy();
                if (tier3.enabled) return false;
                throw std::runtime_error("ColdKvStore::init_v2: cudaMalloc failed for layer directory");
            }
            if (tier3_enabled_) {
                if (cudaMalloc(&ls.d_blk_to_ram_slot, static_cast<size_t>(max_blocks) * sizeof(int32_t)) != cudaSuccess) {
                    destroy();
                    return false;
                }
                ls.blk_to_ram_slot.assign(max_blocks, -1);
                ls.ram_slot_to_blk.assign(tier3_ram_blocks_, -1);
                ls.ram_dirty.assign(tier3_ram_blocks_, 0);
                ls.ram_ref.assign(tier3_ram_blocks_, 0);
                ls.ram_pin_gen.assign(tier3_ram_blocks_, 0u);
                ls.blk_on_nvme.assign(max_blocks, 0);
                ls.ram_clean_hash_lo.assign(tier3_ram_blocks_, 0ULL);
                ls.ram_clean_hash_hi.assign(tier3_ram_blocks_, 0ULL);
                ls.ram_clock_hand  = 0;
                ls.ram_cur_pin_gen = 1u;
            }
        }

        ds_raw_miss_cap = std::max(hot_cap, v2_max_bs * v2_max_topk);
        const size_t prev_slots_elems = static_cast<size_t>(n_qsa) * static_cast<size_t>(v2_max_bs) * static_cast<size_t>(v2_max_topk);
        const bool ok =
            cudaMalloc(&d_ds_evict_slot,      static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
            cudaMalloc(&d_ds_evict_blk,       static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
            cudaMalloc(&d_ds_miss_slot,       static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
            cudaMalloc(&d_ds_miss_blk,        static_cast<size_t>(hot_cap) * sizeof(int32_t))         == cudaSuccess &&
            cudaMalloc(&d_ds_raw_miss_idx,    static_cast<size_t>(ds_raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_ds_raw_miss_blk,    static_cast<size_t>(ds_raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_ds_xfer_counts,     3 * sizeof(int32_t))                                    == cudaSuccess &&
            cudaMalloc(&d_sparse_hot_slots,   static_cast<size_t>(v2_max_bs) * v2_max_topk * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_scatter_phys_blk,   static_cast<size_t>(io_max_T) * sizeof(int32_t))        == cudaSuccess &&
            cudaMalloc(&d_v2_price,           static_cast<size_t>(n_qsa) * sizeof(float))             == cudaSuccess &&
            cudaMalloc(&d_v2_delta,           static_cast<size_t>(v2_max_bs) * sizeof(float))         == cudaSuccess &&
            cudaMalloc(&d_v2_req_bases,       static_cast<size_t>(v2_max_bs) * sizeof(int32_t))       == cudaSuccess &&
            cudaMalloc(&d_v2_prev_hot_slots,  prev_slots_elems * sizeof(int32_t))                     == cudaSuccess &&
            cudaMalloc(&d_v2_step_idx,        sizeof(int32_t))                                        == cudaSuccess &&
            cudaMemset(d_v2_req_bases, 0,     static_cast<size_t>(v2_max_bs) * sizeof(int32_t))       == cudaSuccess &&
            cudaMemset(d_v2_prev_hot_slots, 0, prev_slots_elems * sizeof(int32_t))                    == cudaSuccess &&
            cudaStreamCreateWithFlags(&st_io_, cudaStreamNonBlocking)                                 == cudaSuccess;
        if (!ok) {
            destroy();
            if (tier3.enabled) return false;
            throw std::runtime_error("ColdKvStore::init_v2: cudaMalloc/stream creation failed for v2 state");
        }
        ev_reqs_ready_.assign(n_qsa, nullptr);
        ev_io_done_.assign(n_qsa, nullptr);
        for (int qi = 0; qi < n_qsa; ++qi) {
            if (cudaEventCreateWithFlags(&ev_reqs_ready_[qi], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_io_done_[qi],    cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                if (tier3.enabled) return false;
                throw std::runtime_error("ColdKvStore::init_v2: cudaEventCreateWithFlags failed");
            }
        }
        configure_m6d_from_env_(v2_tok_shift);
        reset();
        return true;
    }

    // ========================================================================
    // Quick Hit M6d: 20 MiB GPU Prefix Mirror + Opt-In BasinKV `--horizon` API
    // ========================================================================
    static inline int parse_env_tribool_(const char* name) noexcept {
        const char* v = std::getenv(name);
        if (!v || *v == '\0') return -1;
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        if (*v == '\0') return -1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            (v[0] == 'o' && (v[1] == 'f' || v[1] == 'F')) ||
            (v[0] == 'O' && (v[1] == 'f' || v[1] == 'F'))) {
            return 0;
        }
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            (v[0] == 'o' && (v[1] == 'n' || v[1] == 'N')) ||
            (v[0] == 'O' && (v[1] == 'n' || v[1] == 'N'))) {
            return 1;
        }
        return -1;
    }

    void configure_m6d_from_env_(int tok_shift) {
        const int pm_env = parse_env_tribool_("OPTC_COLD_KV_PREFIX_MIRROR");
        if (pm_env == 0) {
            set_prefix_mirror_blocks(0);
        } else if (pm_env == 1) {
            set_prefix_mirror_tokens(kDefaultPrefixMirrorTokens, tok_shift);
        } else {
            // Auto-enable 2,048-token GPU Prefix Mirror (~20 MiB @ 10 QSA layers) on real long-context
            // Cold-KV pools (hot_cap >= 2048 && max_blocks >= 8192); keep 0 on tiny unit-test pools.
            if (hot_cap >= 2048 && max_blocks >= 8192) {
                set_prefix_mirror_tokens(kDefaultPrefixMirrorTokens, tok_shift);
            } else {
                set_prefix_mirror_blocks(0);
            }
        }

        // BasinKV `--horizon` selective prefill is STRICTLY OPT-IN (default OFF)!
        const int hz_env = parse_env_tribool_("OPTC_COLD_KV_HORIZON");
        if (hz_env == 1) {
            ColdKvHorizonConfig hc{};
            hc.enabled = true;
            if (const char* w = std::getenv("OPTC_COLD_KV_HORIZON_WINDOW_BLOCKS"); w && *w) {
                const int parsed = std::atoi(w);
                if (parsed > 0) hc.recent_window_blocks = parsed;
            }
            if (const char* th = std::getenv("OPTC_COLD_KV_HORIZON_THRESH"); th && *th) {
                hc.salience_threshold = static_cast<float>(std::atof(th));
            }
            (void)configure_horizon(hc);
        } else {
            free_horizon_buffers_();
            horizon_cfg_ = ColdKvHorizonConfig{};
        }
    }

    void set_prefix_mirror_blocks(int blocks) noexcept {
        if (blocks <= 0 || hot_cap <= 1 || max_blocks <= 0) {
            prefix_mirror_enabled_ = false;
            prefix_mirror_blocks_  = 0;
            return;
        }
        // Cap at <= hot_cap / 2 so at least 50% of Hot-LRU stays available for dynamic working set!
        const int cap = std::min(max_blocks, hot_cap / 2);
        prefix_mirror_blocks_  = std::max(0, std::min(blocks, cap));
        prefix_mirror_enabled_ = (prefix_mirror_blocks_ > 0);
    }

    void set_prefix_mirror_tokens(int tokens, int tok_shift_override = -1) noexcept {
        const int tshift = (tok_shift_override >= 0) ? tok_shift_override : (v2_enabled ? v2_tok_shift : 2);
        const int blks = (tokens > 0) ? ((tokens + ((1 << tshift) - 1)) >> tshift) : 0;
        set_prefix_mirror_blocks(blks);
    }

    bool   prefix_mirror_enabled() const noexcept { return prefix_mirror_enabled_; }
    int    prefix_mirror_blocks() const noexcept  { return prefix_mirror_blocks_; }
    int    prefix_mirror_tokens() const noexcept  { return prefix_mirror_blocks_ << (v2_enabled ? v2_tok_shift : 2); }
    size_t prefix_mirror_vram_bytes() const noexcept {
        if (!prefix_mirror_enabled_ || prefix_mirror_blocks_ <= 0 || n_qsa <= 0) return 0ULL;
        const size_t per_blk = blk_kv_bytes + blk_sc_floats * sizeof(float);
        return static_cast<size_t>(n_qsa) * static_cast<size_t>(prefix_mirror_blocks_) * per_blk;
    }

    void free_horizon_buffers_() noexcept {
        for (auto& ls : layers) {
            if (ls.d_blk_salience)       { cudaFree(ls.d_blk_salience);       ls.d_blk_salience       = nullptr; }
            if (ls.d_blk_horizon_pruned) { cudaFree(ls.d_blk_horizon_pruned); ls.d_blk_horizon_pruned = nullptr; }
            if (ls.d_horizon_stats)      { cudaFree(ls.d_horizon_stats);      ls.d_horizon_stats      = nullptr; }
            ls.h_blk_salience.clear();
            ls.h_blk_horizon_pruned.clear();
        }
        horizon_cpu_stats_.reset();
        horizon_cpu_head_blk_ = 0;
    }

    bool configure_horizon(const ColdKvHorizonConfig& cfg) {
        free_horizon_buffers_();
        horizon_cfg_ = cfg;
        if (!cfg.enabled || layers.empty() || max_blocks <= 0) {
            horizon_cfg_.enabled = false;
            return true;
        }
        if (horizon_cfg_.recent_window_blocks <= 0) {
            horizon_cfg_.recent_window_blocks = 1;
        }
        for (auto& ls : layers) {
            ls.h_blk_salience.assign(static_cast<size_t>(max_blocks), 1e30f);
            ls.h_blk_horizon_pruned.assign(static_cast<size_t>(max_blocks), 0);
            if (graphed_mode) {
                if (cudaMalloc(&ls.d_blk_salience, static_cast<size_t>(max_blocks) * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&ls.d_blk_horizon_pruned, static_cast<size_t>(max_blocks) * sizeof(uint8_t)) != cudaSuccess ||
                    cudaMalloc(&ls.d_horizon_stats, 4 * sizeof(int32_t)) != cudaSuccess) {
                    free_horizon_buffers_();
                    horizon_cfg_.enabled = false;
                    return false;
                }
                if (cudaMemcpy(ls.d_blk_salience, ls.h_blk_salience.data(),
                               static_cast<size_t>(max_blocks) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemset(ls.d_blk_horizon_pruned, 0, static_cast<size_t>(max_blocks) * sizeof(uint8_t)) != cudaSuccess ||
                    cudaMemset(ls.d_horizon_stats, 0, 4 * sizeof(int32_t)) != cudaSuccess) {
                    free_horizon_buffers_();
                    horizon_cfg_.enabled = false;
                    return false;
                }
            }
        }
        return true;
    }

    bool horizon_enabled() const noexcept { return horizon_cfg_.enabled; }
    const ColdKvHorizonConfig& horizon_config() const noexcept { return horizon_cfg_; }

    // Upload host block salience scores `[start_blk .. start_blk + count - 1]` for layer `qi`.
    bool set_block_salience_host(
        int qi, const float* salience, int count, int start_blk = 0, cudaStream_t st = nullptr
    ) {
        if (!horizon_cfg_.enabled || qi < 0 || qi >= static_cast<int>(layers.size()) ||
            salience == nullptr || count <= 0 || start_blk < 0 || start_blk >= max_blocks) {
            return false;
        }
        const int n = std::min(count, max_blocks - start_blk);
        auto& ls = layers[qi];
        if (ls.h_blk_salience.size() == static_cast<size_t>(max_blocks)) {
            std::memcpy(ls.h_blk_salience.data() + start_blk, salience, static_cast<size_t>(n) * sizeof(float));
        }
        if (graphed_mode && ls.d_blk_salience != nullptr) {
            const cudaError_t ce = (st == nullptr)
                ? cudaMemcpy(ls.d_blk_salience + start_blk, salience, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice)
                : cudaMemcpyAsync(ls.d_blk_salience + start_blk, salience, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, st);
            return (ce == cudaSuccess);
        }
        return true;
    }

    void update_horizon_salience_gpu(
        int qi, const float* d_scores, int count, int start_blk = 0,
        bool keep_max = true, cudaStream_t st = nullptr
    ) {
        if (!horizon_cfg_.enabled || !graphed_mode || qi < 0 || qi >= static_cast<int>(layers.size())) return;
        kernels::deepselect::launch_deepselect_horizon_update_salience(
            layers[qi].d_blk_salience, d_scores, start_blk, count, max_blocks, keep_max, st);
    }

    void mask_horizon_pruned_logits_gpu(
        int qi, float* d_logits, const int32_t* d_req_bases, const int32_t* d_row_lens,
        int bs, int n_cols, int score_stride, cudaStream_t st = nullptr
    ) const {
        if (!horizon_cfg_.enabled || !graphed_mode || qi < 0 || qi >= static_cast<int>(layers.size())) return;
        const int bshift = v2_enabled ? v2_blk_shift : 0;
        kernels::deepselect::launch_deepselect_horizon_mask_pruned_logits(
            d_logits, layers[qi].d_blk_horizon_pruned, d_req_bases, d_row_lens,
            bs, n_cols, score_stride, max_blocks, bshift, st);
    }

    ColdKvHorizonStats query_horizon_stats(int qi = -1) const {
        ColdKvHorizonStats out{};
        if (!horizon_cfg_.enabled) return out;
        if (!graphed_mode) return horizon_cpu_stats_;
        const int beg = (qi >= 0) ? qi : 0;
        const int end = (qi >= 0) ? std::min(qi + 1, static_cast<int>(layers.size())) : static_cast<int>(layers.size());
        for (int q = beg; q < end; ++q) {
            if (layers[q].d_horizon_stats == nullptr) continue;
            int32_t h[4] = {0, 0, 0, 0};
            if (cudaMemcpy(h, layers[q].d_horizon_stats, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess) {
                out.skipped_evicts    += static_cast<uint64_t>(std::max(0, h[0]));
                out.skipped_loads     += static_cast<uint64_t>(std::max(0, h[1]));
                out.preserved_salient += static_cast<uint64_t>(std::max(0, h[2]));
                out.preserved_window  += static_cast<uint64_t>(std::max(0, h[3]));
            }
        }
        return out;
    }

    static void reset_layer_lru(LayerState& ls) {
        const int cap = static_cast<int>(ls.slot_to_blk.size());
        std::fill(ls.blk_to_slot.begin(), ls.blk_to_slot.end(), -1);
        std::fill(ls.slot_to_blk.begin(), ls.slot_to_blk.end(), -1);
        std::fill(ls.slot_dirty.begin(), ls.slot_dirty.end(), 0);
        std::fill(ls.slot_pin_gen.begin(), ls.slot_pin_gen.end(), 0);
        for (int s = 0; s < cap; ++s) {
            ls.lru_prev[s] = s - 1;
            ls.lru_next[s] = (s + 1 < cap) ? (s + 1) : -1;
        }
        ls.lru_head = (cap > 0) ? 0 : -1;
        ls.lru_tail = (cap > 0) ? (cap - 1) : -1;
        ls.cur_pin_gen = 1;
    }

    kernels::deepselect::DeepSelectLayerDesc make_ds_desc(int qi, uint8_t* d_hot_kv, float* d_hot_sc) const noexcept {
        const auto& ls = layers[qi];
        return kernels::deepselect::DeepSelectLayerDesc{
            d_hot_kv, d_hot_sc, ls.d_host_kv_uva, ls.d_host_sc_uva,
            ls.d_blk_to_slot, ls.d_slot_to_blk, ls.d_slot_dirty, ls.d_slot_ref,
            ls.d_slot_pin_gen, ls.d_clock_hand, ls.d_cur_pin_gen,
            d_ds_evict_slot, d_ds_evict_blk, d_ds_miss_slot, d_ds_miss_blk,
            d_ds_raw_miss_idx, d_ds_raw_miss_blk, d_ds_xfer_counts,
            max_blocks, hot_cap, Hkv, ds_raw_miss_cap,
            prefix_mirror_enabled_ ? prefix_mirror_blocks_ : 0,
            horizon_cfg_.enabled ? horizon_cfg_.recent_window_blocks : 0,
            horizon_cfg_.salience_threshold,
            horizon_cfg_.enabled ? ls.d_blk_salience : nullptr,
            horizon_cfg_.enabled ? ls.d_blk_horizon_pruned : nullptr,
            horizon_cfg_.enabled ? ls.d_horizon_stats : nullptr
        };
    }

    kernels::deepselect::DeepSelectV2LayerDesc make_ds_v2_desc(int qi, uint8_t* d_hot_kv, float* d_hot_sc) const noexcept {
        const auto& ls = layers[qi];
        int32_t* prev_layer_slots = (d_v2_prev_hot_slots != nullptr)
            ? (d_v2_prev_hot_slots + static_cast<size_t>(qi) * static_cast<size_t>(v2_max_bs) * static_cast<size_t>(v2_max_topk))
            : nullptr;
        return kernels::deepselect::DeepSelectV2LayerDesc{
            d_hot_kv, d_hot_sc, ls.d_host_kv_uva, ls.d_host_sc_uva,
            ls.d_blk_to_slot, ls.d_slot_to_blk, ls.d_slot_dirty, ls.d_slot_ref,
            ls.d_slot_pin_gen, ls.d_clock_hand, ls.d_cur_pin_gen,
            d_ds_evict_slot, d_ds_evict_blk, d_ds_miss_slot, d_ds_miss_blk,
            d_ds_raw_miss_idx, d_ds_raw_miss_blk, d_ds_xfer_counts,
            d_v2_req_bases, d_v2_price, prev_layer_slots, d_v2_step_idx,
            max_blocks, hot_cap, Hkv, ds_raw_miss_cap,
            v2_kv_blk_bytes, v2_sc_floats, v2_blk_shift, v2_tok_shift, v2_page_shift,
            qi, v2_io_depth, v2_stride_s,
            ls.d_blk_to_ram_slot,
            prefix_mirror_enabled_ ? prefix_mirror_blocks_ : 0,
            horizon_cfg_.enabled ? horizon_cfg_.recent_window_blocks : 0,
            horizon_cfg_.salience_threshold,
            horizon_cfg_.enabled ? ls.d_blk_salience : nullptr,
            horizon_cfg_.enabled ? ls.d_blk_horizon_pruned : nullptr,
            horizon_cfg_.enabled ? ls.d_horizon_stats : nullptr
        };
    }

    bool tier3_enabled() const noexcept { return tier3_enabled_; }
    bool tier3_using_direct_iocp() const noexcept { return tier3_direct_iocp_; }
    int  tier3_ram_blocks() const noexcept { return tier3_ram_blocks_; }
    size_t tier3_nvme_blk_stride() const noexcept { return tier3_nvme_blk_stride_; }
    const std::string& tier3_spill_file_path() const noexcept { return tier3_spill_file_path_; }
    const ColdKvTier3Stats& tier3_stats() const noexcept { return tier3_stats_; }

    cudaStream_t io_stream() const noexcept { return st_io_; }
    cudaEvent_t  reqs_ready_event(int qi) const noexcept {
        return (qi >= 0 && qi < static_cast<int>(ev_reqs_ready_.size())) ? ev_reqs_ready_[qi] : nullptr;
    }
    cudaEvent_t  io_done_event(int qi) const noexcept {
        return (qi >= 0 && qi < static_cast<int>(ev_io_done_.size())) ? ev_io_done_[qi] : nullptr;
    }

    void reset() {
        for (int qi = 0; qi < static_cast<int>(layers.size()); ++qi) {
            auto& ls = layers[qi];
            if (!ls.slot_to_blk.empty()) reset_layer_lru(ls);
            if (graphed_mode && ls.d_blk_to_slot != nullptr) {
                if (v2_enabled) {
                    kernels::deepselect::launch_deepselect_v2_reset(
                        make_ds_v2_desc(qi, nullptr, nullptr), nullptr, qi == 0);
                } else {
                    kernels::deepselect::launch_deepselect_reset(make_ds_desc(qi, nullptr, nullptr), nullptr);
                }
            }
            if (tier3_enabled_) {
                std::fill(ls.blk_to_ram_slot.begin(), ls.blk_to_ram_slot.end(), -1);
                std::fill(ls.ram_slot_to_blk.begin(), ls.ram_slot_to_blk.end(), -1);
                std::fill(ls.ram_dirty.begin(), ls.ram_dirty.end(), 0);
                std::fill(ls.ram_ref.begin(), ls.ram_ref.end(), 0);
                std::fill(ls.ram_pin_gen.begin(), ls.ram_pin_gen.end(), 0u);
                std::fill(ls.blk_on_nvme.begin(), ls.blk_on_nvme.end(), 0);
                std::fill(ls.ram_clean_hash_lo.begin(), ls.ram_clean_hash_lo.end(), 0ULL);
                std::fill(ls.ram_clean_hash_hi.begin(), ls.ram_clean_hash_hi.end(), 0ULL);
                ls.ram_clock_hand  = 0;
                ls.ram_cur_pin_gen = 1u;
                if (ls.d_blk_to_ram_slot != nullptr) {
                    cudaMemset(ls.d_blk_to_ram_slot, 0xFF, static_cast<size_t>(max_blocks) * sizeof(int32_t));
                }
            }
            if (horizon_cfg_.enabled) {
                std::fill(ls.h_blk_salience.begin(), ls.h_blk_salience.end(), 1e30f);
                std::fill(ls.h_blk_horizon_pruned.begin(), ls.h_blk_horizon_pruned.end(), 0);
            }
        }
        if (graphed_mode) cudaDeviceSynchronize();
        stats.reset();
        tier3_stats_.reset();
        horizon_cpu_stats_.reset();
        horizon_cpu_head_blk_ = 0;
    }

    void destroy() {
        free_horizon_buffers_();
        prefix_mirror_enabled_ = false;
        prefix_mirror_blocks_  = 0;
        horizon_cfg_           = ColdKvHorizonConfig{};
        if (!workers.empty()) {
            stop_workers.store(true, std::memory_order_release);
            job_gen.fetch_add(1, std::memory_order_release);
            for (auto& th : workers) if (th.joinable()) th.join();
            workers.clear();
        }
        for (auto& ls : layers) {
            if (ls.host_pinned_uva) {
                if (ls.h_kv) { cudaFreeHost(ls.h_kv); ls.h_kv = nullptr; }
                if (ls.h_sc) { cudaFreeHost(ls.h_sc); ls.h_sc = nullptr; }
            } else {
                free_aligned(ls.h_kv); ls.h_kv = nullptr;
                free_aligned(ls.h_sc); ls.h_sc = nullptr;
            }
            if (ls.d_blk_to_slot)     { cudaFree(ls.d_blk_to_slot);     ls.d_blk_to_slot     = nullptr; }
            if (ls.d_slot_to_blk)     { cudaFree(ls.d_slot_to_blk);     ls.d_slot_to_blk     = nullptr; }
            if (ls.d_slot_dirty)      { cudaFree(ls.d_slot_dirty);      ls.d_slot_dirty      = nullptr; }
            if (ls.d_slot_ref)        { cudaFree(ls.d_slot_ref);        ls.d_slot_ref        = nullptr; }
            if (ls.d_slot_pin_gen)    { cudaFree(ls.d_slot_pin_gen);    ls.d_slot_pin_gen    = nullptr; }
            if (ls.d_clock_hand)      { cudaFree(ls.d_clock_hand);      ls.d_clock_hand      = nullptr; }
            if (ls.d_cur_pin_gen)     { cudaFree(ls.d_cur_pin_gen);     ls.d_cur_pin_gen     = nullptr; }
            if (ls.d_blk_to_ram_slot) { cudaFree(ls.d_blk_to_ram_slot); ls.d_blk_to_ram_slot = nullptr; }
            ls.d_host_kv_uva = nullptr;
            ls.d_host_sc_uva = nullptr;
            ls.host_pinned_uva = false;
        }
        layers.clear();
        if (h_t3_stage_[0]) { cudaFreeHost(h_t3_stage_[0]); h_t3_stage_[0] = nullptr; }
        if (h_t3_stage_[1]) { cudaFreeHost(h_t3_stage_[1]); h_t3_stage_[1] = nullptr; }
        t3_stage_buf_bytes_ = 0;
        t3_stage_max_blks_  = 0;
        t3_vram_slot_to_blk_.clear();
        t3_vram_slot_dirty_.clear();
        t3_unique_needed_.clear();
        t3_evict_items_.clear();
        t3_fill_items_.clear();
        t3_extents_.clear();
        close_tier3_backing_file_();
        tier3_enabled_         = false;
        tier3_direct_iocp_     = false;
        tier3_ram_blocks_      = 0;
        tier3_nvme_blk_stride_ = kT3SectorBytes;
        tier3_nvme_file_bytes_ = 0;
        tier3_stats_.reset();
        if (h_stage_kv)        { cudaFreeHost(h_stage_kv);        h_stage_kv = nullptr; }
        if (h_stage_sc)        { cudaFreeHost(h_stage_sc);        h_stage_sc = nullptr; }
        if (h_stage_slots)     { cudaFreeHost(h_stage_slots);     h_stage_slots = nullptr; }
        if (h_sparse_io)       { cudaFreeHost(h_sparse_io);       h_sparse_io = nullptr; }
        if (h_phys_slots_io)   { cudaFreeHost(h_phys_slots_io);   h_phys_slots_io = nullptr; }
        if (h_scatter_phys_io) { cudaFreeHost(h_scatter_phys_io); h_scatter_phys_io = nullptr; }
        if (h_pos_io)          { cudaFreeHost(h_pos_io);          h_pos_io = nullptr; }
        if (d_stage_kv)        { cudaFree(d_stage_kv);            d_stage_kv = nullptr; }
        if (d_stage_sc)        { cudaFree(d_stage_sc);            d_stage_sc = nullptr; }
        if (d_stage_slots)     { cudaFree(d_stage_slots);         d_stage_slots = nullptr; }
        if (d_sparse_hot_slots){ cudaFree(d_sparse_hot_slots);    d_sparse_hot_slots = nullptr; }
        if (d_scatter_phys_blk){ cudaFree(d_scatter_phys_blk);    d_scatter_phys_blk = nullptr; }
        if (d_ds_evict_slot)   { cudaFree(d_ds_evict_slot);       d_ds_evict_slot    = nullptr; }
        if (d_ds_evict_blk)    { cudaFree(d_ds_evict_blk);        d_ds_evict_blk     = nullptr; }
        if (d_ds_miss_slot)    { cudaFree(d_ds_miss_slot);        d_ds_miss_slot     = nullptr; }
        if (d_ds_miss_blk)     { cudaFree(d_ds_miss_blk);         d_ds_miss_blk      = nullptr; }
        if (d_ds_raw_miss_idx) { cudaFree(d_ds_raw_miss_idx);     d_ds_raw_miss_idx  = nullptr; }
        if (d_ds_raw_miss_blk) { cudaFree(d_ds_raw_miss_blk);     d_ds_raw_miss_blk  = nullptr; }
        if (d_ds_xfer_counts)  { cudaFree(d_ds_xfer_counts);      d_ds_xfer_counts   = nullptr; }
        ds_raw_miss_cap = 0;
        if (ev_stage_h2d)      { cudaEventDestroy(ev_stage_h2d);  ev_stage_h2d = nullptr; }
        if (ev_phys_h2d)       { cudaEventDestroy(ev_phys_h2d);   ev_phys_h2d = nullptr; }
        if (ev_scat_h2d)       { cudaEventDestroy(ev_scat_h2d);   ev_scat_h2d = nullptr; }
        if (d_v2_price)          { cudaFree(d_v2_price);          d_v2_price = nullptr; }
        if (d_v2_delta)          { cudaFree(d_v2_delta);          d_v2_delta = nullptr; }
        if (d_v2_req_bases)      { cudaFree(d_v2_req_bases);      d_v2_req_bases = nullptr; }
        if (d_v2_prev_hot_slots) { cudaFree(d_v2_prev_hot_slots); d_v2_prev_hot_slots = nullptr; }
        if (d_v2_step_idx)       { cudaFree(d_v2_step_idx);       d_v2_step_idx = nullptr; }
        for (auto& ev : ev_reqs_ready_) { if (ev) cudaEventDestroy(ev); }
        ev_reqs_ready_.clear();
        for (auto& ev : ev_io_done_)    { if (ev) cudaEventDestroy(ev); }
        ev_io_done_.clear();
        if (st_io_) { cudaStreamDestroy(st_io_); st_io_ = nullptr; }
        v2_enabled = false;
    }

    static inline void touch_mru(LayerState& ls, int32_t slot) {
        if (ls.lru_head == slot) return;
        const int32_t p = ls.lru_prev[slot];
        const int32_t n = ls.lru_next[slot];
        if (p >= 0) ls.lru_next[p] = n;
        if (n >= 0) ls.lru_prev[n] = p;
        else        ls.lru_tail = p;
        ls.lru_prev[slot] = -1;
        ls.lru_next[slot] = ls.lru_head;
        if (ls.lru_head >= 0) ls.lru_prev[ls.lru_head] = slot;
        ls.lru_head = slot;
        if (ls.lru_tail < 0) ls.lru_tail = slot;
    }

    // Reserve a VRAM slot for `blk_id` (if missing, allocates LRU victim, recording dirty eviction + miss!).
    inline int32_t acquire_slot(LayerState& ls, int32_t blk_id, bool for_write, bool need_load_if_miss) {
        if (for_write && horizon_cfg_.enabled) {
            if (blk_id > horizon_cpu_head_blk_) horizon_cpu_head_blk_ = blk_id;
            if (blk_id >= 0 && blk_id < static_cast<int32_t>(ls.h_blk_horizon_pruned.size())) {
                ls.h_blk_horizon_pruned[blk_id] = 0;
            }
        }
        int32_t slot = ls.blk_to_slot[blk_id];
        if (slot >= 0) {
            touch_mru(ls, slot);
            ls.slot_pin_gen[slot] = ls.cur_pin_gen;
            if (for_write) ls.slot_dirty[slot] = 1;
            if (!for_write) { ++stats.lookups; ++stats.hits; }
            return slot;
        }
        if (!for_write && horizon_cfg_.enabled &&
            blk_id >= 0 && blk_id < static_cast<int32_t>(ls.h_blk_horizon_pruned.size()) &&
            ls.h_blk_horizon_pruned[blk_id] != 0) {
            ++horizon_cpu_stats_.skipped_loads;
            return 0;
        }
        // Pick LRU unpinned victim from tail (skipping pinned GPU Prefix Mirror sink blocks!)
        const int pm_blks = prefix_mirror_enabled_ ? prefix_mirror_blocks_ : 0;
        int32_t vic = ls.lru_tail;
        while (vic >= 0) {
            const bool step_pinned = (ls.slot_pin_gen[vic] == ls.cur_pin_gen);
            const int32_t cand_blk = ls.slot_to_blk[vic];
            const bool mirror_pinned = (pm_blks > 0 && cand_blk >= 0 && cand_blk < pm_blks);
            if (!step_pinned && !mirror_pinned) break;
            vic = ls.lru_prev[vic];
        }
        if (vic < 0) {
            fprintf(stderr, "[ColdKvStore] FATAL: hot_cap=%d exhausted by pinned slots in single step!\n", hot_cap);
            std::abort();
        }
        const int32_t old_blk = ls.slot_to_blk[vic];
        if (old_blk >= 0) {
            if (ls.slot_dirty[vic]) {
                bool skip_wb = false;
                if (for_write && horizon_cfg_.enabled &&
                    old_blk >= pm_blks &&
                    old_blk < static_cast<int32_t>(ls.h_blk_salience.size())) {
                    if (horizon_cpu_head_blk_ - old_blk <= horizon_cfg_.recent_window_blocks) {
                        ++horizon_cpu_stats_.preserved_window;
                    } else if (ls.h_blk_salience[old_blk] >= horizon_cfg_.salience_threshold) {
                        ++horizon_cpu_stats_.preserved_salient;
                    } else {
                        ls.h_blk_horizon_pruned[old_blk] = 1;
                        ++horizon_cpu_stats_.skipped_evicts;
                        skip_wb = true;
                    }
                }
                if (!skip_wb) {
                    tmp_evict_slots.push_back(vic);
                    tmp_evict_blks.push_back(old_blk);
                }
                ls.slot_dirty[vic] = 0;
            }
            ls.blk_to_slot[old_blk] = -1;
        }
        ls.slot_to_blk[vic] = blk_id;
        ls.blk_to_slot[blk_id] = vic;
        ls.slot_dirty[vic] = for_write ? 1 : 0;
        ls.slot_pin_gen[vic] = ls.cur_pin_gen;
        touch_mru(ls, vic);
        if (need_load_if_miss) {
            tmp_miss_slots.push_back(vic);
            tmp_miss_blks.push_back(blk_id);
        }
        if (!for_write) { ++stats.lookups; ++stats.misses; }
        return vic;
    }

    void flush_evictions_and_load_misses(
        int qi, uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        auto& ls = layers[qi];
        // 1) Write back any evicted dirty blocks FIRST so their slots can be overwritten safely!
        if (!tmp_evict_slots.empty()) {
            cudaEventSynchronize(ev_stage_h2d);
            const int ne = static_cast<int>(tmp_evict_slots.size());
            std::memcpy(h_stage_slots, tmp_evict_slots.data(), static_cast<size_t>(ne) * sizeof(int32_t));
            cudaMemcpyAsync(d_stage_slots, h_stage_slots, static_cast<size_t>(ne) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            kernels::cold_kv_gather_hot_to_packed_kernel<<<dim3(ne, Hkv), 128, 0, st>>>(
                d_hot_kv, d_hot_sc, d_stage_slots, d_stage_kv, d_stage_sc, ne, Hkv);
            const size_t kv_b = static_cast<size_t>(ne) * blk_kv_bytes;
            const size_t sc_b = static_cast<size_t>(ne) * blk_sc_floats * sizeof(float);
            cudaMemcpyAsync(h_stage_kv, d_stage_kv, kv_b, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_stage_sc, d_stage_sc, sc_b, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            run_pack_job(1, ls, tmp_evict_blks.data(), ne);
            stats.dirty_wb += static_cast<uint64_t>(ne);
            stats.d2h_bytes += kv_b + sc_b;
        }
        // 2) Pack & DMA missing cold blocks into their freshly assigned VRAM Hot-LRU slots!
        if (!tmp_miss_slots.empty()) {
            cudaEventSynchronize(ev_stage_h2d);
            const int nm = static_cast<int>(tmp_miss_slots.size());
            run_pack_job(0, ls, tmp_miss_blks.data(), nm);
            std::memcpy(h_stage_slots, tmp_miss_slots.data(), static_cast<size_t>(nm) * sizeof(int32_t));
            const size_t kv_b = static_cast<size_t>(nm) * blk_kv_bytes;
            const size_t sc_b = static_cast<size_t>(nm) * blk_sc_floats * sizeof(float);
            cudaMemcpyAsync(d_stage_slots, h_stage_slots, static_cast<size_t>(nm) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_stage_kv, h_stage_kv, kv_b, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_stage_sc, h_stage_sc, sc_b, cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev_stage_h2d, st);
            kernels::cold_kv_scatter_packed_to_hot_kernel<<<dim3(nm, Hkv), 128, 0, st>>>(
                d_stage_kv, d_stage_sc, d_stage_slots, d_hot_kv, d_hot_sc, nm, Hkv);
            stats.h2d_bytes += kv_b + sc_b;
        }
    }

    // Track A A7: 100% CUDA-Graph-capturable DeepSelect GPU scatter & attention resolution!
    // Single-stream invariant: callers must serialize on one CUDA stream when sharing `d_ds_*` scratch.
    void prepare_scatter_slots_gpu(
        int qi, const int32_t* d_pos_ids, int T,
        uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        if (T <= 0) return;
        if (T > io_max_T || ((T + 3) / 4 + 1) > hot_cap) {
            throw std::invalid_argument("ColdKvStore::prepare_scatter_slots_gpu: T exceeds io_max_T or hot_cap");
        }
        const auto desc = make_ds_desc(qi, d_hot_kv, d_hot_sc);
        kernels::deepselect::launch_deepselect_prepare_scatter(
            desc, d_pos_ids, d_scatter_phys_blk, T, st);
    }

    // Maximum query rows T that can be resolved in one Cold-KV attention call without exhausting hot_cap/stage_cap
    int max_attention_batch_T(int B_budget) const noexcept {
        return std::max(1, std::min(hot_cap, stage_cap) / std::max(1, B_budget));
    }

    void resolve_attention_slots_gpu(
        int qi, const int32_t* d_pos_ids, const int32_t* d_sparse_blocks,
        int T, int B_budget, uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        if (T <= 0) return;
        if (B_budget < 0 || T > io_max_T || B_budget > 512) {
            throw std::invalid_argument("ColdKvStore::resolve_attention_slots_gpu: T/B_budget exceeds allocated ColdKvStore capacity");
        }
        const size_t max_lookups = static_cast<size_t>(T) * static_cast<size_t>(B_budget);
        if (d_sparse_blocks != nullptr &&
            (max_lookups > static_cast<size_t>(hot_cap) || max_lookups > static_cast<size_t>(ds_raw_miss_cap))) {
            throw std::invalid_argument("ColdKvStore::resolve_attention_slots_gpu: T * B_budget exceeds hot_cap (sub-batch queries before calling)");
        }
        const auto desc = make_ds_desc(qi, d_hot_kv, d_hot_sc);
        kernels::deepselect::launch_deepselect_resolve_attention(
            desc, d_pos_ids, d_sparse_blocks, d_sparse_hot_slots, T, B_budget, st);
    }

    // Track D3b (A7-v2): Split async prefetch plan / IO / wait helpers (100% CUDA-Graph safe!)
    void prefetch_plan_v2_gpu(
        int qi, const int32_t* d_selected_ids, const int32_t* d_row_valid_k,
        const int32_t* d_req_bases, int32_t* d_hot_slots,
        int bs, int topk, uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st_prod,
        int stride_s_override = -1, const int32_t* d_step_idx_override = nullptr, int step_idx = 0,
        bool run_update_price = true
    ) {
        if (bs <= 0 || topk <= 0) return;
        if (bs > v2_max_bs || topk > v2_max_topk) {
            throw std::invalid_argument("ColdKvStore::prefetch_plan_v2_gpu: bs/topk exceeds v2 capacity");
        }
        const auto desc = make_ds_v2_desc(qi, d_hot_kv, d_hot_sc);
        kernels::deepselect::launch_deepselect_v2_prefetch_plan(
            desc, d_selected_ids, d_row_valid_k, d_req_bases,
            (d_hot_slots != nullptr) ? d_hot_slots : d_sparse_hot_slots,
            bs, topk, st_prod, reqs_ready_event(qi),
            stride_s_override, d_step_idx_override, step_idx, nullptr, run_update_price);
    }

    void launch_io_async_v2_gpu(int qi, uint8_t* d_hot_kv, float* d_hot_sc) {
        const auto desc = make_ds_v2_desc(qi, d_hot_kv, d_hot_sc);
        kernels::deepselect::launch_deepselect_v2_io_async(
            desc, st_io_, reqs_ready_event(qi), io_done_event(qi));
    }

    void wait_io_v2_gpu(int qi, cudaStream_t st_cons) const {
        kernels::deepselect::launch_deepselect_v2_wait_io(st_cons, io_done_event(qi));
    }

    void prepare_scatter_slots_v2_gpu(
        int qi, const int32_t* d_pos_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
        int T, uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        if (T <= 0) return;
        if (T > io_max_T) {
            throw std::invalid_argument("ColdKvStore::prepare_scatter_slots_v2_gpu: T exceeds io_max_T");
        }
        const auto desc = make_ds_v2_desc(qi, d_hot_kv, d_hot_sc);
        kernels::deepselect::launch_deepselect_v2_prepare_scatter(
            desc, d_pos_ids, d_req_ids, d_req_bases, d_scatter_phys_blk, T, st);
    }

    // ========================================================================
    // Track D3a-3: Tier-3 Safe File-Backed NVMe Spill Helpers & Staging API
    // ========================================================================
    static inline void hash_kv_block_128_(
        const uint8_t* data, size_t bytes, uint64_t& out_lo, uint64_t& out_hi
    ) noexcept {
        uint64_t h0 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(bytes);
        uint64_t h1 = 0xBF58476D1CE4E5B9ULL ^ (static_cast<uint64_t>(bytes) * 0x94D049BB133111EBULL);
        size_t i = 0;
        for (; i + 16 <= bytes; i += 16) {
            uint64_t w0 = 0, w1 = 0;
            std::memcpy(&w0, data + i, 8);
            std::memcpy(&w1, data + i + 8, 8);
            h0 ^= w0;
            h0 = (h0 ^ (h0 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            h1 ^= w1;
            h1 = (h1 ^ (h1 >> 27)) * 0x94D049BB133111EBULL;
            h0 += h1;
        }
        for (; i < bytes; ++i) {
            h0 ^= static_cast<uint64_t>(data[i]) << ((i & 7) * 8);
            h0 *= 0x9E3779B97F4A7C15ULL;
        }
        out_lo = h0 ^ (h0 >> 31);
        out_hi = h1 ^ (h1 >> 31);
    }

    bool open_tier3_backing_file_(const std::filesystem::path& dir_path, uint64_t required_bytes) {
        close_tier3_backing_file_();
        if (required_bytes == 0 ||
            required_bytes > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            return false;
        }
        static std::atomic<uint64_t> s_next_file_id{1};
        const uint64_t id = s_next_file_id.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
        const std::filesystem::path full_path =
            dir_path / ("cold_kv_t3_" + std::to_string(pid) + "_" + std::to_string(id) + ".bin");
        tier3_spill_file_path_ = full_path.string();

#ifdef _WIN32
        auto try_open_win32 = [&](bool unbuffered) -> bool {
            const DWORD flags = FILE_ATTRIBUTE_TEMPORARY
                | FILE_FLAG_OVERLAPPED
                | FILE_FLAG_DELETE_ON_CLOSE
                | (unbuffered ? FILE_FLAG_NO_BUFFERING : 0u);
            HANDLE h = CreateFileW(
                full_path.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                CREATE_ALWAYS,
                flags,
                nullptr
            );
            if (h == INVALID_HANDLE_VALUE) return false;

            if (unbuffered) {
                FILE_STORAGE_INFO storage_info{};
                if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage_info, sizeof(storage_info))) {
                    if (storage_info.LogicalBytesPerSector > kT3SectorBytes) {
                        CloseHandle(h);
                        return false;
                    }
                }
            }

            DWORD bytes_ret = 0;
            (void)DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, nullptr);

            LARGE_INTEGER eof_li{};
            eof_li.QuadPart = static_cast<LONGLONG>(required_bytes);
            if (!SetFilePointerEx(h, eof_li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
                CloseHandle(h);
                return false;
            }

            (void)SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
            HANDLE iocp = CreateIoCompletionPort(h, nullptr, 1, 0);
            if (!iocp) {
                CloseHandle(h);
                return false;
            }
            t3_file_ = h;
            t3_iocp_ = iocp;
            tier3_direct_iocp_ = unbuffered;
            return true;
        };

        if (try_open_win32(/*unbuffered=*/true)) return true;
        if (try_open_win32(/*unbuffered=*/false)) return true;
        std::error_code ec;
        std::filesystem::remove(full_path, ec);
        tier3_spill_file_path_.clear();
        return false;
#else
        int fd = ::open(tier3_spill_file_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            tier3_spill_file_path_.clear();
            return false;
        }
        if (::ftruncate(fd, static_cast<off_t>(required_bytes)) != 0) {
            ::close(fd);
            ::unlink(tier3_spill_file_path_.c_str());
            tier3_spill_file_path_.clear();
            return false;
        }
        // Unlink immediately for crash-safe delete-on-close semantics matching Win32 FILE_FLAG_DELETE_ON_CLOSE
        ::unlink(tier3_spill_file_path_.c_str());
        tier3_spill_file_path_.clear();
        t3_fd_ = fd;
        tier3_direct_iocp_ = false;
        return true;
#endif
    }

    void close_tier3_backing_file_() noexcept {
#ifdef _WIN32
        if (t3_iocp_ != nullptr) {
            CloseHandle(t3_iocp_);
            t3_iocp_ = nullptr;
        }
        if (t3_file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(t3_file_);
            t3_file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (t3_fd_ >= 0) {
            ::close(t3_fd_);
            t3_fd_ = -1;
        }
#endif
        if (!tier3_spill_file_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(tier3_spill_file_path_), ec);
            tier3_spill_file_path_.clear();
        }
    }

    inline uint64_t tier3_block_file_offset_(int layer, int32_t blk) const noexcept {
        return (static_cast<uint64_t>(layer) * static_cast<uint64_t>(max_blocks) + static_cast<uint64_t>(blk))
            * static_cast<uint64_t>(tier3_nvme_blk_stride_);
    }

    void build_tier3_extents_(const std::vector<T3IoItem>& sorted_items) {
        t3_extents_.clear();
        const size_t n = sorted_items.size();
        const size_t max_ext_blks = std::max<size_t>(1ULL, t3_stage_max_blks_);
        size_t i = 0;
        while (i < n) {
            const int32_t start_blk = sorted_items[i].blk;
            size_t j = i + 1;
            while (j < n &&
                   (j - i) < max_ext_blks &&
                   sorted_items[j].blk == start_blk + static_cast<int32_t>(j - i)) {
                ++j;
            }
            t3_extents_.push_back(T3Extent{start_blk, static_cast<int32_t>(j - i), i});
            i = j;
        }
    }

    bool tier3_nvme_write_batch_(int layer, const std::vector<T3IoItem>& sorted_items) {
        if (sorted_items.empty()) return true;
        build_tier3_extents_(sorted_items);
        const auto& ls = layers[layer];
        const size_t stride = tier3_nvme_blk_stride_;

#ifdef _WIN32
        if (t3_file_ == INVALID_HANDLE_VALUE || t3_iocp_ == nullptr) return false;
        struct T3OverlappedOp {
            OVERLAPPED ov{};
            int        buf_idx = 0;
            DWORD      expected_bytes = 0;
        };
        T3OverlappedOp ops[2][kT3MaxOpsPerBuf];
        int in_flight[2] = {0, 0};
        bool had_err = false;

        auto drain_until = [&](int target_buf, bool drain_all) {
            OVERLAPPED_ENTRY ents[kT3MaxOpsPerBuf * 2];
            while ((drain_all ? (in_flight[0] + in_flight[1]) : in_flight[target_buf]) > 0) {
                ULONG removed = 0;
                if (!GetQueuedCompletionStatusEx(
                        t3_iocp_, ents, static_cast<ULONG>(kT3MaxOpsPerBuf * 2), &removed, 5000, FALSE)) {
                    const DWORD err = GetLastError();
                    if (err == WAIT_TIMEOUT) continue;
                    had_err = true;
                    if (!drain_all) break;
                    // Fatal IOCP failure while draining cancelled IRPs: cancel again and break only if handle invalid
                    if (err == ERROR_INVALID_HANDLE || err == ERROR_ABANDONED_WAIT_0) break;
                    continue;
                }
                if (removed == 0) continue;
                for (ULONG c = 0; c < removed; ++c) {
                    auto* op = reinterpret_cast<T3OverlappedOp*>(ents[c].lpOverlapped);
                    if (op && (op->buf_idx == 0 || op->buf_idx == 1)) {
                        --in_flight[op->buf_idx];
                    }
                    const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                    if (ntstatus != 0u || !op || ents[c].dwNumberOfBytesTransferred != op->expected_bytes) {
                        had_err = true;
                    }
                }
            }
        };

        size_t ext_cursor = 0;
        int cur_buf = 0;
        while (ext_cursor < t3_extents_.size() && !had_err) {
            // Wait only for `cur_buf` while the other staging buffer remains in flight on IOCP!
            drain_until(cur_buf, /*drain_all=*/false);
            if (had_err) break;

            uint8_t* stage_base = h_t3_stage_[cur_buf];
            size_t used_blks = 0;
            int n_ops = 0;

            while (ext_cursor < t3_extents_.size() && n_ops < kT3MaxOpsPerBuf) {
                const auto& ext = t3_extents_[ext_cursor];
                if (used_blks > 0 && (used_blks + static_cast<size_t>(ext.count)) > t3_stage_max_blks_) {
                    break;
                }
                const size_t stage_off = used_blks * stride;
                uint8_t* dst = stage_base + stage_off;
                for (int k = 0; k < ext.count; ++k) {
                    const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                    const uint8_t* src = ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_bytes;
                    uint8_t* slot_dst = dst + static_cast<size_t>(k) * stride;
                    std::memcpy(slot_dst, src, blk_kv_bytes);
                    if (stride > blk_kv_bytes) {
                        std::memset(slot_dst + blk_kv_bytes, 0, stride - blk_kv_bytes);
                    }
                }
                const uint64_t foff = tier3_block_file_offset_(layer, ext.start_blk);
                const DWORD io_bytes = static_cast<DWORD>(static_cast<size_t>(ext.count) * stride);
                auto& op = ops[cur_buf][n_ops];
                std::memset(&op.ov, 0, sizeof(OVERLAPPED));
                op.ov.Offset     = static_cast<DWORD>(foff & 0xFFFFFFFFULL);
                op.ov.OffsetHigh = static_cast<DWORD>(foff >> 32);
                op.buf_idx        = cur_buf;
                op.expected_bytes = io_bytes;

                DWORD written = 0;
                BOOL ok = WriteFile(t3_file_, dst, io_bytes, &written, &op.ov);
                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                    had_err = true;
                    break;
                }
                ++in_flight[cur_buf];
                ++n_ops;
                used_blks += static_cast<size_t>(ext.count);
                ++ext_cursor;
            }
            cur_buf ^= 1;
        }

        if (had_err && (in_flight[0] + in_flight[1]) > 0) {
            CancelIoEx(t3_file_, nullptr);
        }
        drain_until(0, /*drain_all=*/true);
        return !had_err;
#else
        if (t3_fd_ < 0) return false;
        uint8_t* stage_base = h_t3_stage_[0];
        for (const auto& ext : t3_extents_) {
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                const uint8_t* src = ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_bytes;
                uint8_t* slot_dst = stage_base + static_cast<size_t>(k) * stride;
                std::memcpy(slot_dst, src, blk_kv_bytes);
                if (stride > blk_kv_bytes) {
                    std::memset(slot_dst + blk_kv_bytes, 0, stride - blk_kv_bytes);
                }
            }
            const uint64_t foff = tier3_block_file_offset_(layer, ext.start_blk);
            const size_t total_bytes = static_cast<size_t>(ext.count) * stride;
            size_t done = 0;
            while (done < total_bytes) {
                const ssize_t w = ::pwrite(
                    t3_fd_, stage_base + done, total_bytes - done, static_cast<off_t>(foff + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (w == 0) return false;
                done += static_cast<size_t>(w);
            }
        }
        return true;
#endif
    }

    bool tier3_nvme_read_batch_(int layer, const std::vector<T3IoItem>& sorted_items) {
        if (sorted_items.empty()) return true;
        build_tier3_extents_(sorted_items);
        auto& ls = layers[layer];
        const size_t stride = tier3_nvme_blk_stride_;

#ifdef _WIN32
        if (t3_file_ == INVALID_HANDLE_VALUE || t3_iocp_ == nullptr) return false;
        struct T3OverlappedOp {
            OVERLAPPED ov{};
            int        buf_idx = 0;
            DWORD      expected_bytes = 0;
            size_t     extent_idx = 0;
            size_t     stage_byte_off = 0;
        };
        T3OverlappedOp ops[2][kT3MaxOpsPerBuf];
        int in_flight[2] = {0, 0};
        bool had_err = false;

        auto unpack_extent = [&](const T3OverlappedOp& op) {
            const auto& ext = t3_extents_[op.extent_idx];
            const uint8_t* src_base = h_t3_stage_[op.buf_idx] + op.stage_byte_off;
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                uint8_t* dst = ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_bytes;
                std::memcpy(dst, src_base + static_cast<size_t>(k) * stride, blk_kv_bytes);
            }
        };

        auto drain_until = [&](int target_buf, bool drain_all) {
            OVERLAPPED_ENTRY ents[kT3MaxOpsPerBuf * 2];
            while ((drain_all ? (in_flight[0] + in_flight[1]) : in_flight[target_buf]) > 0) {
                ULONG removed = 0;
                if (!GetQueuedCompletionStatusEx(
                        t3_iocp_, ents, static_cast<ULONG>(kT3MaxOpsPerBuf * 2), &removed, 5000, FALSE)) {
                    const DWORD err = GetLastError();
                    if (err == WAIT_TIMEOUT) continue;
                    had_err = true;
                    if (!drain_all) break;
                    if (err == ERROR_INVALID_HANDLE || err == ERROR_ABANDONED_WAIT_0) break;
                    continue;
                }
                if (removed == 0) continue;
                for (ULONG c = 0; c < removed; ++c) {
                    auto* op = reinterpret_cast<T3OverlappedOp*>(ents[c].lpOverlapped);
                    if (op && (op->buf_idx == 0 || op->buf_idx == 1)) {
                        --in_flight[op->buf_idx];
                    }
                    const uint32_t ntstatus = static_cast<uint32_t>(ents[c].Internal);
                    if (ntstatus != 0u || !op || ents[c].dwNumberOfBytesTransferred != op->expected_bytes) {
                        had_err = true;
                    } else if (!had_err) {
                        unpack_extent(*op);
                    }
                }
            }
        };

        size_t ext_cursor = 0;
        int cur_buf = 0;
        while (ext_cursor < t3_extents_.size() && !had_err) {
            drain_until(cur_buf, /*drain_all=*/false);
            if (had_err) break;

            uint8_t* stage_base = h_t3_stage_[cur_buf];
            size_t used_blks = 0;
            int n_ops = 0;

            while (ext_cursor < t3_extents_.size() && n_ops < kT3MaxOpsPerBuf) {
                const auto& ext = t3_extents_[ext_cursor];
                if (used_blks > 0 && (used_blks + static_cast<size_t>(ext.count)) > t3_stage_max_blks_) {
                    break;
                }
                const size_t stage_off = used_blks * stride;
                const uint64_t foff = tier3_block_file_offset_(layer, ext.start_blk);
                const DWORD io_bytes = static_cast<DWORD>(static_cast<size_t>(ext.count) * stride);
                auto& op = ops[cur_buf][n_ops];
                std::memset(&op.ov, 0, sizeof(OVERLAPPED));
                op.ov.Offset      = static_cast<DWORD>(foff & 0xFFFFFFFFULL);
                op.ov.OffsetHigh  = static_cast<DWORD>(foff >> 32);
                op.buf_idx        = cur_buf;
                op.expected_bytes = io_bytes;
                op.extent_idx     = ext_cursor;
                op.stage_byte_off = stage_off;

                DWORD got = 0;
                BOOL ok = ReadFile(t3_file_, stage_base + stage_off, io_bytes, &got, &op.ov);
                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                    had_err = true;
                    break;
                }
                ++in_flight[cur_buf];
                ++n_ops;
                used_blks += static_cast<size_t>(ext.count);
                ++ext_cursor;
            }
            cur_buf ^= 1;
        }

        if (had_err && (in_flight[0] + in_flight[1]) > 0) {
            CancelIoEx(t3_file_, nullptr);
        }
        drain_until(0, /*drain_all=*/true);
        return !had_err;
#else
        if (t3_fd_ < 0) return false;
        uint8_t* stage_base = h_t3_stage_[0];
        for (const auto& ext : t3_extents_) {
            const uint64_t foff = tier3_block_file_offset_(layer, ext.start_blk);
            const size_t total_bytes = static_cast<size_t>(ext.count) * stride;
            size_t done = 0;
            while (done < total_bytes) {
                const ssize_t r = ::pread(
                    t3_fd_, stage_base + done, total_bytes - done, static_cast<off_t>(foff + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                done += static_cast<size_t>(r);
            }
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                uint8_t* dst = ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_bytes;
                std::memcpy(dst, stage_base + static_cast<size_t>(k) * stride, blk_kv_bytes);
            }
        }
        return true;
#endif
    }

    // Ensure all requested logical blocks in `host_needed_blks[0..count-1]` are resident in Tier-2
    // pinned UVA RAM and sync updated `d_blk_to_ram_slot` on `stream` before GPU UVA DMA!
    // No-op (0 overhead) when Tier-3 is disabled.
    bool stage_tier3_blocks(
        int layer, const int32_t* host_needed_blks, int count, cudaStream_t stream = nullptr
    ) {
        if (!tier3_enabled_ || count <= 0 || host_needed_blks == nullptr) return true;
        if (layer < 0 || layer >= n_qsa) return false;

        ++tier3_stats_.stage_calls;
        auto& ls = layers[layer];
        uint32_t pin_gen = ls.ram_cur_pin_gen + 1u;
        if (pin_gen == 0u) {
            std::fill(ls.ram_pin_gen.begin(), ls.ram_pin_gen.end(), 0u);
            pin_gen = 1u;
        }
        ls.ram_cur_pin_gen = pin_gen;

        // Fast path: check if every valid requested block is already in Tier-2 RAM
        t3_unique_needed_.clear();
        for (int i = 0; i < count; ++i) {
            const int32_t b = host_needed_blks[i];
            if (b < 0 || b >= max_blocks) continue;
            const int32_t rs = ls.blk_to_ram_slot[b];
            if (rs >= 0) {
                if (ls.ram_pin_gen[rs] != pin_gen) {
                    ls.ram_pin_gen[rs] = pin_gen;
                    ls.ram_ref[rs] = 1;
                    ++tier3_stats_.ram_hits;
                }
            } else {
                t3_unique_needed_.push_back(b);
            }
        }
        if (t3_unique_needed_.empty()) {
            return true;
        }

        // Deduplicate missing logical blocks deterministically
        std::sort(t3_unique_needed_.begin(), t3_unique_needed_.end());
        t3_unique_needed_.erase(
            std::unique(t3_unique_needed_.begin(), t3_unique_needed_.end()),
            t3_unique_needed_.end());

        // Slow path: synchronize GPU UVA streams BEFORE reading/mutating Tier-2 slots or d_blk_to_ram_slot
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (st_io_ != nullptr && st_io_ != stream) {
            if (cudaStreamSynchronize(st_io_) != cudaSuccess) return false;
        }

        // Pin every block currently resident in Tier-1 VRAM so GPU UVA evictions always have a valid Tier-2 slot
        if (cudaMemcpy(t3_vram_slot_to_blk_.data(), ls.d_slot_to_blk,
                       static_cast<size_t>(hot_cap) * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(t3_vram_slot_dirty_.data(), ls.d_slot_dirty,
                       static_cast<size_t>(hot_cap) * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (int s = 0; s < hot_cap; ++s) {
            const int32_t vblk = t3_vram_slot_to_blk_[s];
            if (vblk >= 0 && vblk < max_blocks) {
                const int32_t rs = ls.blk_to_ram_slot[vblk];
                if (rs >= 0) {
                    ls.ram_pin_gen[rs] = pin_gen;
                    ls.ram_ref[rs] = 1;
                    if (t3_vram_slot_dirty_[s] != 0) {
                        ls.ram_dirty[rs] = 1;
                    }
                }
            }
        }
        // Also pin any resident GPU Prefix Mirror sink blocks in Tier-2 RAM so they never spill to NVMe.
        if (prefix_mirror_enabled_ && prefix_mirror_blocks_ > 0) {
            const int pm_lim = std::min(prefix_mirror_blocks_, max_blocks);
            for (int32_t b = 0; b < pm_lim; ++b) {
                const int32_t rs = ls.blk_to_ram_slot[b];
                if (rs >= 0) {
                    ls.ram_pin_gen[rs] = pin_gen;
                    ls.ram_ref[rs] = 1;
                }
            }
        }

        // Upfront atomic capacity check: refuse cleanly without mutating directory if insufficient unpinned Tier-2 slots
        size_t unpinned_slots = 0;
        for (int s = 0; s < tier3_ram_blocks_; ++s) {
            if (ls.ram_pin_gen[s] != pin_gen) ++unpinned_slots;
        }
        if (unpinned_slots < t3_unique_needed_.size()) {
            return false;
        }

        auto pick_ram_victim = [&]() -> int32_t {
            int hand = ls.ram_clock_hand;
            if (hand < 0 || hand >= tier3_ram_blocks_) hand = 0;
            // First scan for any completely empty slot
            for (int step = 0; step < tier3_ram_blocks_; ++step) {
                const int s = (hand + step) % tier3_ram_blocks_;
                if (ls.ram_pin_gen[s] != pin_gen && ls.ram_slot_to_blk[s] < 0) {
                    ls.ram_clock_hand = (s + 1 < tier3_ram_blocks_) ? (s + 1) : 0;
                    return s;
                }
            }
            // Standard 2-pass CLOCK second-chance sweep skipping pinned Tier-1/current-batch slots
            for (int pass = 0; pass < 2; ++pass) {
                for (int step = 0; step < tier3_ram_blocks_; ++step) {
                    const int s = hand;
                    hand = (hand + 1 < tier3_ram_blocks_) ? (hand + 1) : 0;
                    if (ls.ram_pin_gen[s] == pin_gen) continue;
                    if (pass == 0 && ls.ram_ref[s] != 0) {
                        ls.ram_ref[s] = 0;
                        continue;
                    }
                    ls.ram_clock_hand = hand;
                    return s;
                }
            }
            ls.ram_clock_hand = hand;
            return -1;
        };

        t3_evict_items_.clear();
        t3_fill_items_.clear();

        struct T3DirUndo {
            int32_t  vic         = -1;
            int32_t  old_blk     = -1;
            int32_t  new_blk     = -1;
            uint8_t  old_dirty   = 0;
            uint8_t  old_ref     = 0;
            uint32_t old_pin_gen = 0;
            bool     is_fill     = false;
        };
        const int saved_clock_hand = ls.ram_clock_hand;
        std::vector<T3DirUndo> undo_log;
        undo_log.reserve(t3_unique_needed_.size());

        auto rollback_directory = [&](bool fills_may_have_clobbered_ram) {
            for (auto it = undo_log.rbegin(); it != undo_log.rend(); ++it) {
                ls.blk_to_ram_slot[it->new_blk] = -1;
                if (fills_may_have_clobbered_ram && it->is_fill) {
                    // `h_kv[vic]` may be partially overwritten by a failed NVMe read; old_blk is safe on NVMe.
                    ls.ram_slot_to_blk[it->vic] = -1;
                    ls.ram_dirty[it->vic]       = 0;
                    ls.ram_ref[it->vic]         = 0;
                    ls.ram_pin_gen[it->vic]     = 0;
                } else {
                    ls.ram_slot_to_blk[it->vic] = it->old_blk;
                    if (it->old_blk >= 0) {
                        ls.blk_to_ram_slot[it->old_blk] = it->vic;
                    }
                    ls.ram_dirty[it->vic]   = it->old_dirty;
                    ls.ram_ref[it->vic]     = it->old_ref;
                    ls.ram_pin_gen[it->vic] = it->old_pin_gen;
                }
            }
            ls.ram_clock_hand = saved_clock_hand;
        };

        for (const int32_t blk : t3_unique_needed_) {
            const int32_t vic = pick_ram_victim();
            if (vic < 0) {
                rollback_directory(/*fills_may_have_clobbered_ram=*/false);
                return false;
            }
            const int32_t old_blk = ls.ram_slot_to_blk[vic];
            const bool is_fill = (ls.blk_on_nvme[blk] != 0);
            undo_log.push_back(T3DirUndo{
                vic, old_blk, blk, ls.ram_dirty[vic], ls.ram_ref[vic], ls.ram_pin_gen[vic], is_fill});
            ls.ram_pin_gen[vic] = pin_gen;

            if (old_blk >= 0) {
                bool need_wb = (ls.ram_dirty[vic] != 0) || (ls.blk_on_nvme[old_blk] == 0);
                if (!need_wb) {
                    uint64_t hlo = 0, hhi = 0;
                    hash_kv_block_128_(ls.h_kv + static_cast<size_t>(vic) * blk_kv_bytes, blk_kv_bytes, hlo, hhi);
                    if (hlo != ls.ram_clean_hash_lo[vic] || hhi != ls.ram_clean_hash_hi[vic]) {
                        need_wb = true;
                    }
                }
                if (need_wb) {
                    t3_evict_items_.push_back(T3IoItem{old_blk, vic});
                }
                ls.blk_to_ram_slot[old_blk] = -1;
            }

            ls.ram_slot_to_blk[vic] = blk;
            ls.blk_to_ram_slot[blk] = vic;
            ls.ram_ref[vic]         = 1;
            if (is_fill) {
                t3_fill_items_.push_back(T3IoItem{blk, vic});
                ls.ram_dirty[vic] = 0;
            } else {
                ls.ram_dirty[vic] = 1;
            }
        }

        // 1) Write back dirty Tier-2 victims to Tier-3 NVMe FIRST (before fills overwrite their RAM slots!)
        if (!t3_evict_items_.empty()) {
            std::sort(t3_evict_items_.begin(), t3_evict_items_.end(),
                      [](const T3IoItem& a, const T3IoItem& b) { return a.blk < b.blk; });
            if (!tier3_nvme_write_batch_(layer, t3_evict_items_)) {
                rollback_directory(/*fills_may_have_clobbered_ram=*/false);
                return false;
            }
            for (const auto& it : t3_evict_items_) {
                ls.blk_on_nvme[it.blk] = 1;
            }
            tier3_stats_.nvme_writes += static_cast<uint64_t>(t3_evict_items_.size());
            tier3_stats_.nvme_write_bytes +=
                static_cast<uint64_t>(t3_evict_items_.size()) * static_cast<uint64_t>(tier3_nvme_blk_stride_);
        }

        // 2) Fill requested blocks from Tier-3 NVMe into their newly assigned Tier-2 RAM slots
        if (!t3_fill_items_.empty()) {
            std::sort(t3_fill_items_.begin(), t3_fill_items_.end(),
                      [](const T3IoItem& a, const T3IoItem& b) { return a.blk < b.blk; });
            if (!tier3_nvme_read_batch_(layer, t3_fill_items_)) {
                rollback_directory(/*fills_may_have_clobbered_ram=*/true);
                (void)cudaMemcpyAsync(ls.d_blk_to_ram_slot, ls.blk_to_ram_slot.data(),
                                      static_cast<size_t>(max_blocks) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream);
                return false;
            }
            for (const auto& it : t3_fill_items_) {
                uint64_t hlo = 0, hhi = 0;
                hash_kv_block_128_(ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_bytes, blk_kv_bytes, hlo, hhi);
                ls.ram_clean_hash_lo[it.ram_slot] = hlo;
                ls.ram_clean_hash_hi[it.ram_slot] = hhi;
            }
            tier3_stats_.nvme_reads += static_cast<uint64_t>(t3_fill_items_.size());
            tier3_stats_.nvme_read_bytes +=
                static_cast<uint64_t>(t3_fill_items_.size()) * static_cast<uint64_t>(tier3_nvme_blk_stride_);
        }

        // 3) Sync updated host `blk_to_ram_slot` -> device `d_blk_to_ram_slot` on `stream` before GPU UVA DMA
        if (cudaMemcpyAsync(ls.d_blk_to_ram_slot, ls.blk_to_ram_slot.data(),
                            static_cast<size_t>(max_blocks) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rollback_directory(/*fills_may_have_clobbered_ram=*/!t3_fill_items_.empty());
            return false;
        }
        return true;
    }

    // Step A (before QSA scatter): reserve hot slots for new tokens `pos_ids[0..T-1]` -> `d_scatter_phys_blk[0..T-1]`!
    // Note: if a new token lands in a partial block (`pos & 3 != 0`) that was evicted earlier, load it from Host RAM first!
    void prepare_scatter_slots(
        int qi, const int32_t* h_pos, int T,
        uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        auto& ls = layers[qi];
        ++ls.cur_pin_gen;
        tmp_evict_slots.clear(); tmp_evict_blks.clear();
        tmp_miss_slots.clear();  tmp_miss_blks.clear();

        cudaEventSynchronize(ev_scat_h2d);
        for (int t = 0; t < T; ++t) {
            const int32_t pos = h_pos[t];
            const int32_t blk = pos >> 2;
            const bool partial_existing = ((pos & 3) != 0);
            h_scatter_phys_io[t] = acquire_slot(ls, blk, /*for_write=*/true, /*need_load_if_miss=*/partial_existing);
        }
        flush_evictions_and_load_misses(qi, d_hot_kv, d_hot_sc, st);
        cudaMemcpyAsync(d_scatter_phys_blk, h_scatter_phys_io, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(ev_scat_h2d, st);
    }

    // Step B (after QSA indexer, before FlashDecode): resolve all needed logical blocks into VRAM Hot-LRU slots!
    // Uploads `d_sparse_hot_slots` matching the exact layout expected by `qsa_flash_decode_k8v8` / `s1_4cta`!
    void resolve_attention_slots(
        int qi, const int32_t* h_pos, const int32_t* d_sparse_blocks,
        int T, int B_budget, uint8_t* d_hot_kv, float* d_hot_sc, cudaStream_t st
    ) {
        if (T <= 0) return;
        if (B_budget < 0 || T > io_max_T || B_budget > 512) {
            throw std::invalid_argument("ColdKvStore::resolve_attention_slots: T/B_budget exceeds allocated ColdKvStore capacity");
        }
        const size_t max_lookups = static_cast<size_t>(T) * static_cast<size_t>(B_budget);
        if (d_sparse_blocks != nullptr &&
            max_lookups > static_cast<size_t>(std::min(hot_cap, stage_cap))) {
            throw std::invalid_argument("ColdKvStore::resolve_attention_slots: T * B_budget exceeds hot_cap/stage_cap (sub-batch queries before calling)");
        }
        auto& ls = layers[qi];
        // Fresh pin generation per attention sub-batch (scatter kernel already completed on `st`,
        // so any dirty scatter block evicted here is safely written back to Host RAM first!).
        ++ls.cur_pin_gen;
        tmp_evict_slots.clear(); tmp_evict_blks.clear();
        tmp_miss_slots.clear();  tmp_miss_blks.clear();

        int max_pos = 0;
        for (int t = 0; t < T; ++t) max_pos = std::max(max_pos, h_pos[t]);
        const bool any_sparse = (d_sparse_blocks != nullptr) && ((max_pos + 1) > B_budget * 4);

        if (any_sparse) {
            cudaMemcpyAsync(h_sparse_io, d_sparse_blocks, static_cast<size_t>(T) * B_budget * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            cudaEventSynchronize(ev_phys_h2d);
            for (int t = 0; t < T; ++t) {
                const int causal_len = h_pos[t] + 1;
                const bool use_sp = (causal_len > B_budget * 4);
                const int n_blks = use_sp ? B_budget : ((causal_len + 3) >> 2);
                const int32_t* srow = h_sparse_io + static_cast<size_t>(t) * B_budget;
                int32_t* prow = h_phys_slots_io + static_cast<size_t>(t) * B_budget;
                for (int bi = 0; bi < n_blks; ++bi) {
                    const int32_t blk_id = use_sp ? srow[bi] : bi;
                    if (blk_id < 0 || (blk_id << 2) >= causal_len) { prow[bi] = 0; continue; }
                    prow[bi] = acquire_slot(ls, blk_id, /*for_write=*/false, /*need_load_if_miss=*/true);
                }
            }
            flush_evictions_and_load_misses(qi, d_hot_kv, d_hot_sc, st);
            cudaMemcpyAsync(d_sparse_hot_slots, h_phys_slots_io,
                            static_cast<size_t>(T) * B_budget * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev_phys_h2d, st);
        } else {
            // Dense causal <= B_budget*4 blocks: [0 .. total_blks - 1]
            cudaEventSynchronize(ev_phys_h2d);
            const int total_blks = ((max_pos + 1) + 3) >> 2;
            for (int bi = 0; bi < total_blks; ++bi) {
                h_phys_slots_io[bi] = acquire_slot(ls, bi, /*for_write=*/false, /*need_load_if_miss=*/true);
            }
            flush_evictions_and_load_misses(qi, d_hot_kv, d_hot_sc, st);
            cudaMemcpyAsync(d_sparse_hot_slots, h_phys_slots_io,
                            static_cast<size_t>(total_blks) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev_phys_h2d, st);
        }
    }
};

} // namespace optc
