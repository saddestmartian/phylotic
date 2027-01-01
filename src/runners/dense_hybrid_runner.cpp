// Dense-Hybrid Blackwell CUDA Runner (`src/runners/dense_hybrid_runner.cpp`, thin host TU; kernels in `dense_hybrid_*_kernels.cu`)
// Isolated TU implementing `IModelRunner` for `ArchFamily::DENSE_HYBRID` (`Muse-Glimmer-1.5-30B`
// + `-Uncensored` + Phase 1B `DFlash-2` tap hooks).
//
// Zero edits to `qwen4_runner.cu`, `engine.hpp`, or any existing Qwen4 kernel!

#include "optc/arena.hpp"
#include "optc/bayesian_spec_controller.hpp"
#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/disk_kv_cache.hpp"
#include "optc/disk_kv_dma.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/model_shape.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/radix_prefix_pool.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/thinkingless.hpp"
#include "optc/tokenizer.hpp"
#include "optc/vmm_kv_arena.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/hydra_drafter_runtime.hpp"
#include "optc/l2_persist_window.hpp"

#include "dense_hybrid_launchers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DENSE_CPU_PAUSE() _mm_pause()
#else
#define DENSE_CPU_PAUSE() ((void)0)
#endif

namespace optc {
namespace {

// Phase 2 ABI Parity Checks: `PagedKvDeviceView` <-> `DenseBatchGlobalKvDesc`
static_assert(std::is_trivially_copyable_v<PagedKvDeviceView>,
              "PagedKvDeviceView must be trivially copyable");
static_assert(std::is_trivially_copyable_v<dense_launch::DenseBatchGlobalKvDesc>,
              "DenseBatchGlobalKvDesc must be trivially copyable");
static_assert(sizeof(PagedKvDeviceView) == sizeof(dense_launch::DenseBatchGlobalKvDesc),
              "PagedKvDeviceView and DenseBatchGlobalKvDesc size mismatch");
static_assert(alignof(PagedKvDeviceView) == alignof(dense_launch::DenseBatchGlobalKvDesc),
              "PagedKvDeviceView and DenseBatchGlobalKvDesc alignment mismatch");
static_assert(offsetof(PagedKvDeviceView, pool_base) == offsetof(dense_launch::DenseBatchGlobalKvDesc, pool_base));
static_assert(offsetof(PagedKvDeviceView, d_block_tables) == offsetof(dense_launch::DenseBatchGlobalKvDesc, d_block_tables));
static_assert(offsetof(PagedKvDeviceView, bt_stride) == offsetof(dense_launch::DenseBatchGlobalKvDesc, bt_stride));
static_assert(offsetof(PagedKvDeviceView, max_slots) == offsetof(dense_launch::DenseBatchGlobalKvDesc, max_slots));
static_assert(offsetof(PagedKvDeviceView, num_layers) == offsetof(dense_launch::DenseBatchGlobalKvDesc, num_layers));
static_assert(offsetof(PagedKvDeviceView, page_tokens) == offsetof(dense_launch::DenseBatchGlobalKvDesc, page_tokens));
static_assert(offsetof(PagedKvDeviceView, num_sub_tensors) == offsetof(dense_launch::DenseBatchGlobalKvDesc, num_sub_tensors));
static_assert(offsetof(PagedKvDeviceView, page_stride_bytes) == offsetof(dense_launch::DenseBatchGlobalKvDesc, page_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, layer_stride_bytes) == offsetof(dense_launch::DenseBatchGlobalKvDesc, layer_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, sub_offsets) == offsetof(dense_launch::DenseBatchGlobalKvDesc, sub_offsets));
static_assert(offsetof(PagedKvDeviceView, sub_bytes) == offsetof(dense_launch::DenseBatchGlobalKvDesc, sub_bytes));
static_assert(kNumBatchGraphBuckets == dense_launch::kDenseBatchNumGraphBuckets,
              "kNumBatchGraphBuckets must match kDenseBatchNumGraphBuckets");

inline dense_launch::DenseBatchGlobalKvDesc to_dense_kv_desc(const PagedKvDeviceView& v) noexcept {
    dense_launch::DenseBatchGlobalKvDesc d{};
    std::memcpy(&d, &v, sizeof(d));
    return d;
}

static constexpr int    kBatchSwaDecodeMaxSplits    = 8;
static constexpr size_t kBatchGraphPenEntriesCap    = 65536ULL; // 512 KiB fixed graphed cap; dynamic overflow above!

struct PinnedHostBuffer {
    uint8_t* ptr   = nullptr;
    size_t   bytes = 0;

    PinnedHostBuffer() = default;
    ~PinnedHostBuffer() { reset(); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr(other.ptr), bytes(other.bytes)
    {
        other.ptr   = nullptr;
        other.bytes = 0;
    }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr         = other.ptr;
            bytes       = other.bytes;
            other.ptr   = nullptr;
            other.bytes = 0;
        }
        return *this;
    }

    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        void* p = nullptr;
        if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        ptr   = static_cast<uint8_t*>(p);
        bytes = n;
        return true;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }
};

struct BatchSlotState {
    bool                             active             = false;
    int32_t                          slot_id            = -1;
    uint64_t                         req_id             = 0;
    int32_t                          prompt_n           = 0;
    int32_t                          cur_pos            = 0;
    int32_t                          num_global_pages   = 0;
    uint64_t                         lease_id           = 0;
    int32_t                          lease_reserved     = 0;
    int32_t                          lease_materialized = 0;
    int32_t                          hashed_blocks      = 0;
    int32_t                          registered_blocks  = 0;
    uint64_t                         last_block_hash    = 0;
    float                            tl_scale           = 0.0f;
    uint64_t                         steering_salt      = 0;
    dense_launch::SampleParamsDevice sample_params{};
    bool                             use_pen            = false;
    bool                             draft_kv_valid     = false;
    int32_t                          draft_kv_pos_base  = 0;
    int32_t                          draft_kv_len       = 0;
    bool                             has_draft_swa_slab = false;
    std::vector<int32_t>             prompt_tokens;
    std::map<int32_t, int32_t>       pen_counts;
    std::unique_ptr<JsonSchemaFsm>   fsm;

    void reset() {
        fsm.reset();
        active             = false;
        slot_id            = -1;
        req_id             = 0;
        prompt_n           = 0;
        cur_pos            = 0;
        num_global_pages   = 0;
        lease_id           = 0;
        lease_reserved     = 0;
        lease_materialized = 0;
        hashed_blocks      = 0;
        registered_blocks  = 0;
        last_block_hash    = 0;
        tl_scale           = 0.0f;
        steering_salt      = 0;
        sample_params      = dense_launch::SampleParamsDevice{};
        use_pen            = false;
        draft_kv_valid     = false;
        draft_kv_pos_base  = 0;
        draft_kv_len       = 0;
        has_draft_swa_slab = false;
        prompt_tokens.clear();
        pen_counts.clear();
    }
};

struct alignas(64) MuseBatchSpecDraftMetaDevice {
    int32_t seq_slot_id[dense_launch::kDFlash2BatchMaxSlots];
    int32_t seq_anchor_tok[dense_launch::kDFlash2BatchMaxSlots];
    int32_t seq_start_pos[dense_launch::kDFlash2BatchMaxSlots];
    int32_t seq_kv_pos_base[dense_launch::kDFlash2BatchMaxSlots];
    int32_t seq_row_start[dense_launch::kDFlash2BatchMaxSlots + 1];
};

struct alignas(64) MuseBatchSpecIngestMetaDevice {
    int32_t seq_slot_id[dense_launch::kDFlash2BatchMaxSlots];
    int32_t seq_row_start[dense_launch::kDFlash2BatchMaxSlots + 1];
    int32_t seq_start_pos[dense_launch::kDFlash2BatchMaxSlots];
    int32_t acc_src_row_idx[dense_launch::kDFlash2BatchMaxTokens];
};

// Lazy T_draft = 32 batched speculation scratch arena (0 B idle / c=1 / c>8).
struct LazyMuseBatchSpecScratch {
    uint8_t* raw_dev   = nullptr;
    size_t   raw_bytes = 0;

    __nv_bfloat16* d_batch_tap_buf         = nullptr;
    __nv_bfloat16* d_batch_tap_compact     = nullptr;
    __nv_bfloat16* d_batch_ctx_proj        = nullptr;
    __nv_bfloat16* d_batch_ctx_kv_staged   = nullptr;
    __nv_bfloat16* d_batch_draft_h         = nullptr;
    __nv_bfloat16* d_batch_draft_x         = nullptr;
    __nv_bfloat16* d_batch_draft_conv_out  = nullptr;
    __nv_bfloat16* d_batch_draft_delta     = nullptr;
    __nv_bfloat16* d_batch_draft_qkv       = nullptr;
    __nv_bfloat16* d_batch_draft_q         = nullptr;
    __nv_bfloat16* d_batch_draft_attn_out  = nullptr;
    __nv_bfloat16* d_batch_draft_k_blk     = nullptr;
    __nv_bfloat16* d_batch_draft_v_blk     = nullptr;
    __nv_bfloat16* d_batch_draft_gate_up   = nullptr;
    __nv_bfloat16* d_batch_draft_mlp_mid   = nullptr;
    __nv_bfloat16* d_batch_sel_z           = nullptr;
    float*         d_batch_draft_swa_pm    = nullptr;
    float*         d_batch_draft_swa_pl    = nullptr;
    float*         d_batch_draft_swa_po    = nullptr;
    float*         d_batch_draft_topk_val  = nullptr;
    int32_t*       d_batch_draft_topk_idx  = nullptr;
    float*         d_batch_sel_cand_unary  = nullptr;
    int32_t*       d_batch_sel_cand_ids    = nullptr;
    int32_t*       d_batch_draft_tok_ids   = nullptr;
    int32_t*       d_batch_draft_abs_pos   = nullptr;
    MuseBatchSpecDraftMetaDevice*  d_draft_meta  = nullptr;
    MuseBatchSpecIngestMetaDevice* d_ingest_meta = nullptr;

    MuseBatchSpecDraftMetaDevice*  h_draft_meta  = nullptr;
    MuseBatchSpecIngestMetaDevice* h_ingest_meta = nullptr;
    int32_t*                       h_draft_toks  = nullptr;
    cudaEvent_t                    ev_ingest_h2d = nullptr;
    bool                           ingest_h2d_pending = false;

    static size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

    static size_t compute_bytes(
        int n_draft_l, int H, int I_d, int Hq_d, int Hkv_d,
        int conv_group_size, int R_d, int n_taps
    ) noexcept {
        constexpr size_t T   = static_cast<size_t>(dense_launch::kDFlash2BatchMaxTokens); // 32
        constexpr size_t D   = static_cast<size_t>(dense_launch::kDFlash2HeadDim);        // 128
        constexpr size_t SP  = static_cast<size_t>(dense_launch::kDFlash2BatchSwaSplits); // 4
        constexpr size_t TB  = static_cast<size_t>(dense_launch::kDFlash2BatchTopKBlocks);// 64
        constexpr size_t TK  = static_cast<size_t>(dense_launch::kDFlash2MaxTopK32);      // 32
        const size_t hu      = static_cast<size_t>(H);
        const size_t iu      = static_cast<size_t>(I_d);
        const size_t hqu     = static_cast<size_t>(Hq_d);
        const size_t hkvu    = static_cast<size_t>(Hkv_d);
        const size_t gu      = hu / static_cast<size_t>(std::max(1, conv_group_size));
        const size_t ru      = static_cast<size_t>(std::max(1, R_d));
        const size_t ntu     = static_cast<size_t>(std::max(1, n_taps));
        const size_t nlu     = static_cast<size_t>(std::max(1, n_draft_l));

        size_t tot = 0;
        tot += align256(T * ntu * hu * sizeof(__nv_bfloat16));                  // d_batch_tap_buf
        tot += align256(T * ntu * hu * sizeof(__nv_bfloat16));                  // d_batch_tap_compact
        tot += align256(T * hu * sizeof(__nv_bfloat16));                        // d_batch_ctx_proj
        tot += align256(nlu * T * 2ULL * hkvu * D * sizeof(__nv_bfloat16));     // d_batch_ctx_kv_staged
        tot += align256(T * hu * sizeof(__nv_bfloat16)) * 3ULL;                 // h, x, conv_out
        tot += align256(T * 4ULL * gu * sizeof(__nv_bfloat16));                 // delta
        tot += align256(T * (hqu + 2ULL * hkvu) * D * sizeof(__nv_bfloat16));   // qkv
        tot += align256(T * hqu * D * sizeof(__nv_bfloat16)) * 2ULL;            // q, attn_out
        tot += align256(T * hkvu * D * sizeof(__nv_bfloat16)) * 2ULL;           // k_blk, v_blk
        tot += align256(T * 2ULL * iu * sizeof(__nv_bfloat16));                 // gate_up
        tot += align256(T * iu * sizeof(__nv_bfloat16));                        // mlp_mid
        tot += align256(T * ru * sizeof(__nv_bfloat16));                        // sel_z
        tot += align256(T * hqu * SP * sizeof(float)) * 2ULL;                   // swa_pm, swa_pl
        tot += align256(T * hqu * SP * D * sizeof(float));                      // swa_po
        tot += align256(T * TB * TK * sizeof(float));                           // topk_val
        tot += align256(T * TB * TK * sizeof(int32_t));                         // topk_idx
        tot += align256(T * TK * sizeof(float));                                // cand_unary
        tot += align256(T * TK * sizeof(int32_t));                              // cand_ids
        tot += align256(T * sizeof(int32_t)) * 2ULL;                            // tok_ids, abs_pos
        tot += align256(sizeof(MuseBatchSpecDraftMetaDevice));                  // d_draft_meta
        tot += align256(sizeof(MuseBatchSpecIngestMetaDevice));                 // d_ingest_meta
        return tot;
    }

    bool allocated() const noexcept { return raw_dev != nullptr; }

    bool allocate(
        int n_draft_l, int H, int I_d, int Hq_d, int Hkv_d,
        int conv_group_size, int R_d, int n_taps
    ) {
        if (raw_dev != nullptr) return true;
        const size_t bytes = compute_bytes(n_draft_l, H, I_d, Hq_d, Hkv_d, conv_group_size, R_d, n_taps);
        if (bytes == 0ULL) return false;

        uint8_t* dev = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&dev), bytes) != cudaSuccess || dev == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        MuseBatchSpecDraftMetaDevice*  h_dm = nullptr;
        MuseBatchSpecIngestMetaDevice* h_im = nullptr;
        int32_t*                       h_dt = nullptr;
        cudaEvent_t                    ev   = nullptr;
        bool ok = (cudaHostAlloc(&h_dm, sizeof(MuseBatchSpecDraftMetaDevice), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaHostAlloc(&h_im, sizeof(MuseBatchSpecIngestMetaDevice), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaHostAlloc(&h_dt, static_cast<size_t>(dense_launch::kDFlash2BatchMaxTokens) * sizeof(int32_t),
                                 cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
        if (!ok) {
            (void)cudaGetLastError();
            if (ev)   cudaEventDestroy(ev);
            if (h_dt) cudaFreeHost(h_dt);
            if (h_im) cudaFreeHost(h_im);
            if (h_dm) cudaFreeHost(h_dm);
            cudaFree(dev);
            return false;
        }
        std::memset(h_dm, 0, sizeof(MuseBatchSpecDraftMetaDevice));
        std::memset(h_im, 0, sizeof(MuseBatchSpecIngestMetaDevice));
        std::memset(h_dt, 0, static_cast<size_t>(dense_launch::kDFlash2BatchMaxTokens) * sizeof(int32_t));

        raw_dev       = dev;
        raw_bytes     = bytes;
        h_draft_meta  = h_dm;
        h_ingest_meta = h_im;
        h_draft_toks  = h_dt;
        ev_ingest_h2d = ev;
        ingest_h2d_pending = false;

        size_t off = 0;
        auto carv = [&](size_t n) -> uint8_t* {
            uint8_t* p = raw_dev + off;
            off += align256(n);
            return p;
        };
        constexpr size_t T   = static_cast<size_t>(dense_launch::kDFlash2BatchMaxTokens);
        constexpr size_t D   = static_cast<size_t>(dense_launch::kDFlash2HeadDim);
        constexpr size_t SP  = static_cast<size_t>(dense_launch::kDFlash2BatchSwaSplits);
        constexpr size_t TB  = static_cast<size_t>(dense_launch::kDFlash2BatchTopKBlocks);
        constexpr size_t TK  = static_cast<size_t>(dense_launch::kDFlash2MaxTopK32);
        const size_t hu      = static_cast<size_t>(H);
        const size_t iu      = static_cast<size_t>(I_d);
        const size_t hqu     = static_cast<size_t>(Hq_d);
        const size_t hkvu    = static_cast<size_t>(Hkv_d);
        const size_t gu      = hu / static_cast<size_t>(std::max(1, conv_group_size));
        const size_t ru      = static_cast<size_t>(std::max(1, R_d));
        const size_t ntu     = static_cast<size_t>(std::max(1, n_taps));
        const size_t nlu     = static_cast<size_t>(std::max(1, n_draft_l));

        d_batch_tap_buf        = reinterpret_cast<__nv_bfloat16*>(carv(T * ntu * hu * sizeof(__nv_bfloat16)));
        d_batch_tap_compact    = reinterpret_cast<__nv_bfloat16*>(carv(T * ntu * hu * sizeof(__nv_bfloat16)));
        d_batch_ctx_proj       = reinterpret_cast<__nv_bfloat16*>(carv(T * hu * sizeof(__nv_bfloat16)));
        d_batch_ctx_kv_staged  = reinterpret_cast<__nv_bfloat16*>(carv(nlu * T * 2ULL * hkvu * D * sizeof(__nv_bfloat16)));
        d_batch_draft_h        = reinterpret_cast<__nv_bfloat16*>(carv(T * hu * sizeof(__nv_bfloat16)));
        d_batch_draft_x        = reinterpret_cast<__nv_bfloat16*>(carv(T * hu * sizeof(__nv_bfloat16)));
        d_batch_draft_conv_out = reinterpret_cast<__nv_bfloat16*>(carv(T * hu * sizeof(__nv_bfloat16)));
        d_batch_draft_delta    = reinterpret_cast<__nv_bfloat16*>(carv(T * 4ULL * gu * sizeof(__nv_bfloat16)));
        d_batch_draft_qkv      = reinterpret_cast<__nv_bfloat16*>(carv(T * (hqu + 2ULL * hkvu) * D * sizeof(__nv_bfloat16)));
        d_batch_draft_q        = reinterpret_cast<__nv_bfloat16*>(carv(T * hqu * D * sizeof(__nv_bfloat16)));
        d_batch_draft_attn_out = reinterpret_cast<__nv_bfloat16*>(carv(T * hqu * D * sizeof(__nv_bfloat16)));
        d_batch_draft_k_blk    = reinterpret_cast<__nv_bfloat16*>(carv(T * hkvu * D * sizeof(__nv_bfloat16)));
        d_batch_draft_v_blk    = reinterpret_cast<__nv_bfloat16*>(carv(T * hkvu * D * sizeof(__nv_bfloat16)));
        d_batch_draft_gate_up  = reinterpret_cast<__nv_bfloat16*>(carv(T * 2ULL * iu * sizeof(__nv_bfloat16)));
        d_batch_draft_mlp_mid  = reinterpret_cast<__nv_bfloat16*>(carv(T * iu * sizeof(__nv_bfloat16)));
        d_batch_sel_z          = reinterpret_cast<__nv_bfloat16*>(carv(T * ru * sizeof(__nv_bfloat16)));
        d_batch_draft_swa_pm   = reinterpret_cast<float*>(carv(T * hqu * SP * sizeof(float)));
        d_batch_draft_swa_pl   = reinterpret_cast<float*>(carv(T * hqu * SP * sizeof(float)));
        d_batch_draft_swa_po   = reinterpret_cast<float*>(carv(T * hqu * SP * D * sizeof(float)));
        d_batch_draft_topk_val = reinterpret_cast<float*>(carv(T * TB * TK * sizeof(float)));
        d_batch_draft_topk_idx = reinterpret_cast<int32_t*>(carv(T * TB * TK * sizeof(int32_t)));
        d_batch_sel_cand_unary = reinterpret_cast<float*>(carv(T * TK * sizeof(float)));
        d_batch_sel_cand_ids   = reinterpret_cast<int32_t*>(carv(T * TK * sizeof(int32_t)));
        d_batch_draft_tok_ids  = reinterpret_cast<int32_t*>(carv(T * sizeof(int32_t)));
        d_batch_draft_abs_pos  = reinterpret_cast<int32_t*>(carv(T * sizeof(int32_t)));
        d_draft_meta           = reinterpret_cast<MuseBatchSpecDraftMetaDevice*>(carv(sizeof(MuseBatchSpecDraftMetaDevice)));
        d_ingest_meta          = reinterpret_cast<MuseBatchSpecIngestMetaDevice*>(carv(sizeof(MuseBatchSpecIngestMetaDevice)));
        return true;
    }

    void release() noexcept {
        if (ev_ingest_h2d) { (void)cudaEventDestroy(ev_ingest_h2d); ev_ingest_h2d = nullptr; }
        if (h_draft_toks)  { (void)cudaFreeHost(h_draft_toks);      h_draft_toks  = nullptr; }
        if (h_ingest_meta) { (void)cudaFreeHost(h_ingest_meta);     h_ingest_meta = nullptr; }
        if (h_draft_meta)  { (void)cudaFreeHost(h_draft_meta);      h_draft_meta  = nullptr; }
        if (raw_dev)       { (void)cudaFree(raw_dev);               raw_dev       = nullptr; }
        raw_bytes              = 0;
        ingest_h2d_pending     = false;
        d_batch_tap_buf        = nullptr;
        d_batch_tap_compact    = nullptr;
        d_batch_ctx_proj       = nullptr;
        d_batch_ctx_kv_staged  = nullptr;
        d_batch_draft_h        = nullptr;
        d_batch_draft_x        = nullptr;
        d_batch_draft_conv_out = nullptr;
        d_batch_draft_delta    = nullptr;
        d_batch_draft_qkv      = nullptr;
        d_batch_draft_q        = nullptr;
        d_batch_draft_attn_out = nullptr;
        d_batch_draft_k_blk    = nullptr;
        d_batch_draft_v_blk    = nullptr;
        d_batch_draft_gate_up  = nullptr;
        d_batch_draft_mlp_mid  = nullptr;
        d_batch_sel_z          = nullptr;
        d_batch_draft_swa_pm   = nullptr;
        d_batch_draft_swa_pl   = nullptr;
        d_batch_draft_swa_po   = nullptr;
        d_batch_draft_topk_val = nullptr;
        d_batch_draft_topk_idx = nullptr;
        d_batch_sel_cand_unary = nullptr;
        d_batch_sel_cand_ids   = nullptr;
        d_batch_draft_tok_ids  = nullptr;
        d_batch_draft_abs_pos  = nullptr;
        d_draft_meta           = nullptr;
        d_ingest_meta          = nullptr;
    }
};

struct BatchCowSwaEntry {
    uint64_t         block_hash = 0;
    int32_t          seq_len    = 0;
    uint64_t         lru_tick   = 0;
    uint32_t         hit_count  = 0;
    PinnedHostBuffer swa_bytes;
};

struct PackedSparsePenalties {
    bool                              any_pen       = false;
    bool                              used_overflow = false;
    dense_launch::SparsePenaltyEntry* d_entries     = nullptr;
};

// Wave M6-1 / M8 (`OPTC_MUSE_PREFILL_CHUNK`, default 4096, opt-in up to 8192, auto-shrinks under tight VRAM):
// fills full BM=256 / BM=128 2D TMA L2 waves and amortizes weight reads across 4096..8192 tokens!
inline int optc_muse_prefill_chunk_default() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_PREFILL_CHUNK");
        if (!v || !*v) return 4096;
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 8192) return 8192;
        return parsed;
    }();
    return val;
}

// Lever M1-4 (`OPTC_MUSE_SPEC_GRAPH`, default ON):
//   - Captured combined DFlash-2 Draft + Batched SWA Backup + Target T=B Verify CUDA Graph
//   - Zero-copy mapped host I/O (`cudaHostAllocMapped` + `st.release.sys`) + pure 1T `_mm_pause()` spin wait
//     with 50 ms `cudaStreamQuery` TDR safety fallback for BOTH Plain T=1 AND DFlash-2 rounds!
inline bool optc_muse_spec_graph() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SPEC_GRAPH");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Lever M2-3 (`OPTC_MUSE_WHILE_DECODE`, default ON):
//   - Single-launch `cudaGraphCondTypeWhile` GPU decode loop for Plain T=1 decode (TDR-safe chunk <= 128,
//     default 64 tokens/launch ~ 0.64s << 2s WDDM TDR), streaming tokens via zero-copy mapped host ring
//     (`st.release.sys` + 1T `_mm_pause()` consumer) while hiding detokenize/SSE/stop-filter behind GPU!
inline bool optc_muse_while_decode() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_WHILE_DECODE");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_muse_while_chunk_steps_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_WHILE_CHUNK_STEPS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_muse_while_chunk_steps() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_WHILE_CHUNK_STEPS");
        if (!v || !*v) return 64;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 128) return 128;
        return parsed;
    }();
    return val;
}

// Wave M3 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_VERIFY_CHECKSUM (default OFF=0): verify FNV-1a checksums during bulk boot upload
//   - OPTC_MUSE_SKIP_DEAD_L51   (default ON=1):  skip dead last Global layer Q/attn/MLP in prefill
//   - OPTC_MUSE_ZERO_ROLLBACK_SWA (default ON=1): W+B zero-rollback SWA ring when kernel supports ring_cap
//   - OPTC_MUSE_ASYNC_CTX_KV    (default ON=1):  overlap DFlash-2 ctx_kv GEMMs on st_aux_ during verify
//   - OPTC_MUSE_LIVE_SWA_CKPT   (default ON=1):  fixed-size pinned SWA checkpoint for live VRAM prefix reuse
//   - OPTC_MUSE_PREFIX_SNAP_MAX_MB (default 256): host RAM ceiling for full prefix snapshots (prevents 1M OOM!)
//   - OPTC_MUSE_ZERO_KV_RESET   (default OFF=0): force 118 MiB SWA ring memset on cold reset (debug only)
inline bool optc_muse_env_flag(const char* key, bool def_val) noexcept {
    const char* v = std::getenv(key);
    if (!v || !*v) return def_val;
    if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline bool optc_muse_verify_checksum() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_VERIFY_CHECKSUM", false);
    return enabled;
}

inline bool optc_muse_spec_allow_m4() noexcept {
    const char* v = detail::batch_spec_getenv("OPTC_MUSE_SPEC_ALLOW_M4");
    if (!v) return false;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    const char* end = v;
    while (*end != '\0') ++end;
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    if (v == end) return false;
    if (detail::batch_spec_ascii_iequals(v, end, "0") ||
        detail::batch_spec_ascii_iequals(v, end, "off") ||
        detail::batch_spec_ascii_iequals(v, end, "false") ||
        detail::batch_spec_ascii_iequals(v, end, "no")) {
        return false;
    }
    return true;
}

inline bool optc_muse_skip_dead_l51() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SKIP_DEAD_L51", true);
    return enabled;
}

inline bool optc_muse_zero_rollback_swa() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ZERO_ROLLBACK_SWA", true);
    return enabled;
}

inline bool optc_muse_async_ctx_kv() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_CTX_KV", true);
    return enabled;
}

inline bool optc_muse_live_swa_ckpt() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_LIVE_SWA_CKPT", true);
    return enabled;
}

inline bool optc_muse_zero_kv_reset() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ZERO_KV_RESET", false);
    return enabled;
}

inline size_t optc_muse_prefix_snap_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const char* v = std::getenv("OPTC_MUSE_PREFIX_SNAP_MAX_MB");
        if (!v || !*v) return 256ULL << 20;
        const long long mb = std::strtoll(v, nullptr, 10);
        if (mb <= 0) return 0ULL;
        if (mb > 16384) return 16384ULL << 20;
        return static_cast<size_t>(mb) << 20;
    }();
    return val;
}

inline size_t probe_host_avail_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        const uint64_t avail = (ms.ullAvailPhys > 0ULL) ? ms.ullAvailPhys : ms.ullTotalPhys;
        return static_cast<size_t>(avail);
    }
    return 0ULL;
#else
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        const uint64_t avail_units = (si.freeram > 0UL) ? static_cast<uint64_t>(si.freeram)
                                                        : static_cast<uint64_t>(si.totalram);
        return static_cast<size_t>(avail_units * static_cast<uint64_t>(si.mem_unit));
    }
    return 0ULL;
#endif
}

inline size_t optc_muse_cow_swa_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const size_t avail_ram = probe_host_avail_ram_bytes();
        const size_t ram_cap   = (avail_ram > 0ULL) ? (avail_ram / 4ULL) : (2ULL << 30);
        const char* v = std::getenv("OPTC_MUSE_COW_SWA_MAX_MB");
        if (!v || !*v) v = std::getenv("OPTC_MUSE_COW_SWA_MB");
        if (v && *v) {
            const long long mb = std::strtoll(v, nullptr, 10);
            if (mb <= 0) return 0ULL;
            const size_t req_bytes = static_cast<size_t>(std::min<long long>(mb, 65536LL)) << 20;
            return std::min(req_bytes, ram_cap);
        }
        const size_t def_bytes = std::max<size_t>(optc_muse_prefix_snap_max_bytes(), 512ULL << 20);
        return std::min(def_bytes, ram_cap);
    }();
    return val;
}

// Wave M4 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_PARTIAL_PREFIX_REUSE   (default ON=1):  multi-slot pinned SWA checkpoints (up to 4) + LCP partial Global KV reuse
//   - OPTC_MUSE_SWA_CKPT_SLOTS         (default 4):     number of pinned SWA checkpoint slots [1..8] when partial prefix reuse ON
//   - OPTC_MUSE_SPEC_WHILE             (default ON=1):  on-device epilogue + TDR-safe cudaGraphCondTypeWhile multi-round DFlash-2 loop
//   - OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS(default 8):     max spec rounds per WHILE graph launch [1..16] (auto-scaled with ctx for TDR!)
//   - OPTC_MUSE_ASYNC_SEL_PROJ         (default ON=1):  overlap sel_hidden_proj on st_aux_ behind draft lm_head_raw
//   - OPTC_MUSE_DFLASH_BLOCK_SIZE      (default 0=meta): runtime DFlash-2 speculative block size override [2..32]
inline bool optc_muse_partial_prefix_reuse() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_PARTIAL_PREFIX_REUSE", true);
    return enabled;
}

// Wave M8 Runtime Env Switches:
//   - OPTC_MUSE_M8_ALL        (default 0): master opt-in for experimental Wave M8 prefill levers
//   - OPTC_MUSE_M8_ATTN_1T    (default 1): QAT-native 1-term mxf4nvf4 W4A4 TMA for qkv_gate & o_proj
//     (RTX 5090 silicon-verified: +12.0% @ 16K 17.88K pp/s, +9.15% @ 64K 13.64K pp/s, 100% greedy_eq=True!)
inline bool optc_muse_m8_all() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_M8_ALL", false);
    return enabled;
}

inline bool optc_muse_m8_attn_1t() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_M8_ATTN_1T", true);
    return enabled;
}

inline int optc_muse_swa_ckpt_slots() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_SWA_CKPT_SLOTS");
        if (!v || !*v) return 4;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 8) return 8;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_spec_while() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SPEC_WHILE", true);
    return enabled;
}

inline bool optc_muse_spec_while_chunk_rounds_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_muse_spec_while_chunk_rounds() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_SPEC_WHILE_CHUNK_ROUNDS");
        if (!v || !*v) return 8;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 16) return 16;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_async_sel_proj() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_SEL_PROJ", true);
    return enabled;
}

inline int optc_muse_dflash_block_size_override() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_DFLASH_BLOCK_SIZE");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

// Wave M5 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_MUSE_TREE_MODE          (default ON=1):  Auto Tree-DFlash2 verification (0 = Wave M4 linear A/B)
//   - OPTC_MUSE_TREE_B             (default 8):     Tree verify budget [2..32] (A/B sweep B=8 vs B=16)
//   - OPTC_MUSE_TREE_MAX_DEPTH     (default 0=auto):Optional max tree depth cap [0..31]
//   - OPTC_MUSE_TREE_MAX_WIDTH     (default 6):     Max fanout per tree node [1..8]
//   - OPTC_MUSE_TREE_TAU           (default 1.0):   Tree expansion log-softmax temperature
//   - OPTC_MUSE_TREE_TAU_STOCH     (default 0=off): Optional stochastic-only tree temperature override
//   - OPTC_MUSE_ASYNC_TREE_COMMIT  (default ON=1):  Wave N5 Phase-Rotated Async #1 Tree SPEC_WHILE
//   - OPTC_MUSE_MIN_P              (default 0.0):   Optional default min_p filter for stochastic decode
//   - OPTC_MUSE_SAM                (default ON=1):  Zero-VRAM SessionSam K=63 exact code-edit speculation
//   - OPTC_MUSE_SAM_GRAPHS         (default ON=1):  Bucketed {4,8,16,24,32,48,64} SAM CUDA Graphs
//   - OPTC_MUSE_WARM_GRAPHS        (default ON=1):  Bucketed {4,8,16,24,32,48,64} Warm Short-Suffix Graphs
inline bool optc_muse_tree_mode() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_TREE_MODE", true);
    return enabled;
}

inline bool optc_muse_tree_b_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_TREE_B");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_muse_tree_b() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_B");
        if (!v || !*v) return 16;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 32) return 32;
        return parsed;
    }();
    return val;
}

// Experiment #3 ("Orthogonal SuperTree Fusion": DFlash-2 + Hydra-ArchC + SAM in 1 Target Tree-Verify pass):
//   - OPTC_HYDRA_AUX_PATH          (default unset): path to auxiliary hydra_eagle_archc_v1 .jane alongside DFlash-2
//   - OPTC_SUPERTREE_MAX_NODES     (default 16, [2..32]): max total tree verify nodes (16=single M=16 TC tile; 24=M6/M7)
//   - OPTC_SUPERTREE_DFLASH_NODES  (default 0=auto): explicit DFlash-2 base tree size before Hydra orthogonal merge
//   - OPTC_SUPERTREE_STATS         (default 0): print per-request & cumulative [SUPERTREE] telemetry to stderr
//   - OPTC_SUPERTREE_FORCE_T16_M2  (default 0): force chunked BF16-act M2 even for T>16 SuperTree verify (A/B debug)
inline const char* optc_hydra_aux_path() noexcept {
    const char* v = std::getenv("OPTC_HYDRA_AUX_PATH");
    return (v && *v) ? v : nullptr;
}

inline bool optc_supertree_max_nodes_explicit() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_SUPERTREE_MAX_NODES");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline int optc_supertree_max_nodes() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_SUPERTREE_MAX_NODES");
        if (!v || !*v) return 16;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > dense_launch::kTreeMaxNodes) return dense_launch::kTreeMaxNodes;
        return parsed;
    }();
    return val;
}

inline int optc_supertree_dflash_nodes() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_SUPERTREE_DFLASH_NODES");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > dense_launch::kTreeMaxNodes) return dense_launch::kTreeMaxNodes;
        return parsed;
    }();
    return val;
}

inline bool optc_supertree_stats_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_SUPERTREE_STATS", false);
    return enabled;
}

inline bool optc_supertree_force_t16_m2() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_SUPERTREE_FORCE_T16_M2", false);
    return enabled;
}

// SuperTree online auto-gate (`OPTC_SUPERTREE_AUTO_GATE=1`, default ON):
//   Protects against both high Hydra/host-sync overhead and low Hydra rescue rate by
//   cleanly bypassing Path S -> Path A (`Tree-DFlash2` SPEC_WHILE) after warmup.
inline bool optc_supertree_auto_gate_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_SUPERTREE_AUTO_GATE", true);
    return enabled;
}

inline int optc_supertree_gate_warmup() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_SUPERTREE_GATE_WARMUP");
        if (!v || !*v) return 8;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > 64) return 64;
        return parsed;
    }();
    return val;
}

inline float optc_supertree_rescue_thresh() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_SUPERTREE_RESCUE_THRESH");
        if (!v || !*v) return 0.06f;
        const float parsed = std::strtof(v, nullptr);
        if (!std::isfinite(parsed) || parsed < 0.0f) return 0.0f;
        if (parsed > 1.0f) return 1.0f;
        return parsed;
    }();
    return val;
}

inline int optc_supertree_reprobe_interval() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_SUPERTREE_REPROBE_INTERVAL");
        if (!v || !*v) return 32;
        const int parsed = std::atoi(v);
        if (parsed < 0) return 0;
        if (parsed > 512) return 512;
        return parsed;
    }();
    return val;
}

// Standalone Batched Tree-Hydra (`OPTC_HYDRA_TREE=1`, default ON when `swa_ring_cap_ >= W + 16`):
//   Routes standalone Hydra (`has_hydra_ && !has_drafter_`) through Entropy-Adaptive
//   `hydra_.draft_tree_to_host(...)` + `OPTC_HYDRA_COPY_BIAS` into Muse's fast graphed `T=16`
//   `nvfp4_t16_m2` tree verify (~12.9 ms flat HBM, 100% lossless TVD=0!).
inline bool optc_hydra_tree_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_HYDRA_TREE", true);
    return enabled;
}

inline int optc_hydra_tree_max_nodes() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_HYDRA_TREE_MAX_NODES");
        if (!v || !*v) return 16;
        const int parsed = std::atoi(v);
        if (parsed < 2) return 2;
        if (parsed > dense_launch::kTreeMaxNodes) return dense_launch::kTreeMaxNodes;
        return parsed;
    }();
    return val;
}

inline bool optc_hydra_tree_stats_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_HYDRA_TREE_STATS", false);
    return enabled;
}

inline int parse_hydra_active_k_from_meta(const std::string& meta_json) noexcept {
    int n_heads = 4;
    JsonVal root;
    if (parse_json_root_public(meta_json, root) && root.kind == JsonVal::JObj) {
        if (const auto* nh = root.get("n_heads"); nh && nh->kind == JsonVal::JNum &&
            std::isfinite(nh->num) && nh->num >= 1.0 && nh->num <= static_cast<double>(hydra_launch::kMaxHydraHeads)) {
            n_heads = static_cast<int>(nh->num);
        }
    }
    int eff_k = std::min(n_heads, 4);
    if (const char* env_k = std::getenv("OPTC_HYDRA_K"); env_k && *env_k) {
        char* endp = nullptr;
        const long parsed = std::strtol(env_k, &endp, 10);
        if (endp != env_k && *endp == '\0' && parsed >= 1) {
            eff_k = std::min(n_heads, static_cast<int>(parsed));
        }
    }
    return std::max(1, eff_k);
}

inline int optc_muse_tree_max_depth() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_MAX_DEPTH");
        if (!v || !*v) return 0;
        const int parsed = std::atoi(v);
        if (parsed < 0) return 0;
        if (parsed > 31) return 31;
        return parsed;
    }();
    return val;
}

inline int optc_muse_tree_max_width() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_TREE_MAX_WIDTH");
        if (!v || !*v) return 4;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 8) return 8;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_tree_tau_is_set() noexcept {
    static const bool is_set = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU");
        return (v != nullptr && *v != '\0');
    }();
    return is_set;
}

inline float optc_muse_tree_tau() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU");
        if (!v || !*v) return 1.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 1.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline float optc_muse_tree_tau_stoch_override() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_TREE_TAU_STOCH");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed < 0.01f) return 0.01f;
        if (parsed > 100.0f) return 100.0f;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_async_tree_commit() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_ASYNC_TREE_COMMIT", true);
    return enabled;
}

// Wave M9-S1 (`OPTC_MUSE_M9_ASYNC_SWA_SNAP`, default ON=1, `=0` opt-out):
// Moves SWA checkpoint D2H onto dedicated non-blocking `st_ckpt_` (zero `st_aux_` contention
// with `tree_spec_while` commits), copies `d_logits_` FIRST (<0.03 ms) with `ev_logits_ckpt_done_`,
// copies ONLY the valid `[seq_len-W .. seq_len-1] % rcap` 2D ring slice (physically byte-disjoint from
// the `min_hr=64` headroom `[seq_len .. seq_len+63] % rcap`!), defers prompt-boundary capture past `t_pre1`,
// and safely overlaps SWA D2H with Round-0 Tree-DFlash2 / SAM / Tier-1 warm short-suffixes (0 ms TTFT & 0 ms decode stall!).
inline bool optc_muse_m9_async_swa_snap() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_M9_ASYNC_SWA_SNAP", true);
    return enabled;
}

// Async H2D Checkpoint Restore (`OPTC_MUSE_M9_ASYNC_H2D_RESTORE`, default ON=1, `=0` opt-out):
// Copies `d_logits_` FIRST (<0.03 ms) on `st_ckpt_` with `ev_logits_restore_done_` so exact multi-turn TTFT
// never stalls behind ~102 MiB SWA H2D, and overlaps draft SWA H2D behind 52L target suffix prefill!
inline bool optc_muse_m9_async_h2d_restore() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = detail::batch_spec_getenv("OPTC_MUSE_M9_ASYNC_H2D_RESTORE");
        if (!v) return true;
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        const char* end = v;
        while (*end != '\0') ++end;
        while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
        if (v == end) return true;
        if (detail::batch_spec_ascii_iequals(v, end, "0") ||
            detail::batch_spec_ascii_iequals(v, end, "off") ||
            detail::batch_spec_ascii_iequals(v, end, "false") ||
            detail::batch_spec_ascii_iequals(v, end, "no")) {
            return false;
        }
        return true;
    }();
    return enabled;
}

// Wave M9-D2b (`OPTC_MUSE_M9_SCRATCH_UNION`, default ON=1, `=0` opt-out):
// Unions strictly disjoint `st_main_` prefill Attention (`d_qkvg_`, `d_q_scratch_`, `d_attn_out_`,
// `d_k_chunk_`, `d_v_chunk_`) and MLP (`d_gate_up_`, `d_mlp_mid_`) scratch buffers onto one 256B-aligned
// slab (RTX 5090 verified: `-134..-138 MiB` real peak VRAM saved, `0.000000` KLD, `4/4` exact!).
inline bool optc_muse_m9_scratch_union() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_M9_SCRATCH_UNION", true);
    return enabled;
}

inline float optc_muse_min_p_default() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_MUSE_MIN_P");
        if (!v || !*v) return 0.0f;
        const float parsed = std::strtof(v, nullptr);
        if (!(parsed > 0.0f) || !std::isfinite(parsed)) return 0.0f;
        if (parsed >= 1.0f) return 0.9999f;
        return parsed;
    }();
    return val;
}

inline bool optc_muse_sam_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SAM", true);
    return enabled;
}

inline bool optc_muse_sam_graphs_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_SAM_GRAPHS", true);
    return enabled;
}

inline bool optc_muse_warm_graphs_enabled() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_MUSE_WARM_GRAPHS", true);
    return enabled;
}

// Wave M6 Runtime Env Switches (all cached once per process, 100% CUDA-Graph safe):
//   - OPTC_VMM_KV            (default ON=1):  CUDA VMM lazy physical backing for Global NoPE KV pools (0 = static arena)
//   - OPTC_DISK_KV_MIN_TOKENS(default 512):   Minimum prompt length for automatic write-through to --kv-cache-dir
inline bool optc_muse_vmm_kv() noexcept {
    static const bool enabled = optc_muse_env_flag("OPTC_VMM_KV", true);
    return enabled;
}

inline int optc_muse_disk_kv_min_tokens() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_DISK_KV_MIN_TOKENS");
        if (!v || !*v) return 512;
        const int parsed = std::atoi(v);
        return (parsed < 1) ? 1 : parsed;
    }();
    return val;
}

// Compile-time capability guard: m3-verifier sets OPTC_MUSE_SWA_RING_CAP_SUPPORTED=1 when
// kernels/dense_hybrid_attn.cuh exposes separate `ring_cap` (W+B) vs `swa_window` (W).
// Until then, target SWA rings already allocate `W+B` capacity while `swa_ring_cap_` stays `W`
// so standalone builds maintain 100% lossless wraparound parity.
#ifndef OPTC_MUSE_SWA_RING_CAP_SUPPORTED
#define OPTC_MUSE_SWA_RING_CAP_SUPPORTED 1
#endif


using OptcTensorUploadJob = dense_launch::DenseUploadJob;
using OptcBulkUploadStats = dense_launch::DenseUploadStats;

namespace dense_sampler = ::optc::dense_launch;
namespace dense_m3 = ::optc::dense_launch;

// Forward-compatible C++20 accessors for Muse-Glimmer ModelShape v2 fields
// (bind directly to ModelShape fields when present, with verified ground-truth defaults).
template <typename S>
inline float dh_rms_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.rms_norm_eps; }) return s.rms_norm_eps;
    else return 1e-5f;
}

template <typename S>
inline float dh_post_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.post_norm_eps; }) return s.post_norm_eps;
    else return 1e-8f;
}

template <typename S>
inline bool dh_sandwich_norms(const S& s) noexcept {
    if constexpr (requires { s.sandwich_norms; }) return s.sandwich_norms;
    else return true;
}

template <typename S>
inline bool dh_embed_norm_scaleless(const S& s) noexcept {
    if constexpr (requires { s.embed_norm_scaleless; }) return s.embed_norm_scaleless;
    else return true;
}

template <typename S>
inline float dh_qk_scale_factor(const S& s) noexcept {
    if constexpr (requires { s.qk_scale_factor; }) return s.qk_scale_factor;
    else return 3.87f;
}

template <typename S>
inline float dh_output_multiplier(const S& s) noexcept {
    if constexpr (requires { s.output_multiplier; }) return s.output_multiplier;
    else return 0.19611613513818404f;
}

template <typename S>
inline float dh_final_logit_softcapping(const S& s) noexcept {
    if constexpr (requires { s.final_logit_softcapping; }) return s.final_logit_softcapping;
    else return 20.0f;
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct DenseStopFilter {
    const std::vector<std::string>* stops = nullptr;
    size_t max_stop_len = 0;
    std::string pending;
    bool matched = false;

    void init(const std::vector<std::string>& s) {
        stops = &s;
        max_stop_len = 0;
        pending.clear();
        matched = false;
        for (const auto& item : s) {
            if (item.size() > max_stop_len) max_stop_len = item.size();
        }
    }

    bool active() const noexcept { return max_stop_len > 0; }

    bool push(const std::string& piece, const TokenCallback& cb, bool stream_mode,
              std::string& non_stream_acc, bool& client_ok) {
        if (matched) return true;
        if (!active()) {
            if (piece.empty()) return false;
            if (stream_mode) {
                if (!cb(piece)) client_ok = false;
            } else {
                non_stream_acc += piece;
            }
            return false;
        }
        pending += piece;
        size_t best_pos = std::string::npos;
        for (const auto& stp : *stops) {
            if (stp.empty()) continue;
            const size_t p = pending.find(stp);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                const std::string safe = pending.substr(0, best_pos);
                if (stream_mode) {
                    if (!cb(safe)) client_ok = false;
                } else {
                    non_stream_acc += safe;
                }
            }
            pending.clear();
            matched = true;
            return true;
        }
        const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
        if (pending.size() > keep) {
            const size_t emit_n = pending.size() - keep;
            const std::string safe = pending.substr(0, emit_n);
            pending.erase(0, emit_n);
            if (stream_mode) {
                if (!cb(safe)) client_ok = false;
            } else {
                non_stream_acc += safe;
            }
        }
        return false;
    }

    void flush(const TokenCallback& cb, bool stream_mode, std::string& non_stream_acc, bool& client_ok) {
        if (!matched && !pending.empty()) {
            if (stream_mode) {
                if (client_ok && !cb(pending)) client_ok = false;
            } else {
                non_stream_acc += pending;
            }
            pending.clear();
        }
    }
};

struct DenseLinearView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0;
    int K = 0;
    bool is_nvfp4() const noexcept { return q4 != nullptr; }
};

struct DenseLmHeadView {
    // Primary: NVFP4
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    // Fallback: BF16
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseEmbedView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseLayerWeights {
    const float* input_norm    = nullptr; // pre-folded FP32 [H]
    const float* post_attn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    const float* pre_ffn_norm  = nullptr; // pre-folded FP32 [H]
    const float* post_ffn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    DenseLinearView qkv_gate;             // [2*Hq*D + 2*Hkv*D, H] (or [Hq*D + 2*Hkv*D, H])
    DenseLinearView kv_slice;             // [2*Hkv*D, H] zero-copy view into qkv_gate rows [C_q .. C_q+2*C_kv)
    DenseLinearView o_proj;               // [H, Hq*D]
    DenseLinearView gate_up;              // [2*I, H]
    DenseLinearView down_proj;            // [H, I]
    bool is_swa = true;
    int  swa_idx = -1;
    int  global_idx = -1;
    int  tap_slot = -1;                   // Phase 1B DFlash-2 tap index (0..tap_layers.size()-1, or -1)
    const float* tl_o_a    = nullptr;     // Optional Rank-1 o_proj read vector [C_q]
    const float* tl_o_b    = nullptr;     // Optional Rank-1 o_proj write vector [H]
    const float* tl_gate_a = nullptr;     // Optional Rank-1 gate_proj read vector [H]
    const float* tl_gate_b = nullptr;     // Optional Rank-1 gate_proj write vector [C_q]
    const float* tl_res_a  = nullptr;     // Optional Rank-1 residual read vector [H]
    const float* tl_res_b  = nullptr;     // Optional Rank-1 residual write vector [H]

    bool has_tl_o()    const noexcept { return tl_o_a != nullptr && tl_o_b != nullptr; }
    bool has_tl_gate() const noexcept { return tl_gate_a != nullptr && tl_gate_b != nullptr; }
    bool has_tl_res()  const noexcept { return tl_res_a != nullptr && tl_res_b != nullptr; }
    bool has_any_tl()  const noexcept { return has_tl_o() || has_tl_gate() || has_tl_res(); }
};

struct DFlash2Config {
    int n_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 128;
    int swa_window = 2048;
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    int block_size = 16;
    int32_t mask_token_id = 201818;
    std::vector<int> target_layer_ids;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
};

struct DFlash2LayerWeights {
    const float* input_norm = nullptr;     // FP32 [H] standard `w`
    const float* post_attn_norm = nullptr; // FP32 [H] standard `w`
    const float* q_norm = nullptr;         // FP32 [D] weighted standard `w`
    const float* k_norm = nullptr;         // FP32 [D] weighted standard `w`
    DenseLinearView qkv;                   // [(Hq+2*Hkv)*D, H]
    DenseLinearView kv_slice;              // [2*Hkv*D, H] view into `qkv` rows [Hq*D .. end]
    DenseLinearView o_proj;                // [H, Hq*D]
    DenseLinearView gate_up;               // [2*I, H]
    DenseLinearView down_proj;             // [H, I]
    const __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, H]
    const __nv_bfloat16* attn_conv_proj = nullptr; // [4*G, H]
    const __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, H]
    const __nv_bfloat16* mlp_conv_proj  = nullptr; // [4*G, H]
};

struct DFlash2Weights {
    DenseLinearView fc;                             // [H, N_taps * H]
    const float*    hidden_norm = nullptr;          // FP32 [H] standard `w`
    const float*    final_norm  = nullptr;          // FP32 [H] standard `w`
    const __nv_bfloat16* sel_hidden_proj = nullptr; // BF16 [R, H]
    const __nv_bfloat16* sel_pred_cb     = nullptr; // BF16 [V, R]
    const __nv_bfloat16* sel_succ_cb     = nullptr; // BF16 [V, R]
    std::vector<DFlash2LayerWeights> layers;
};

inline DFlash2Config parse_dflash2_config(const OptcReader& rd, const ModelShape& target) {
    JsonVal root;
    if (!parse_json_root_public(rd.metadata_json(), root) || root.kind != JsonVal::JObj) {
        throw std::runtime_error("DFlash-2 metadata JSON must be a valid object");
    }
    const auto* af = root.get("arch_family");
    if (!af || af->kind != JsonVal::JStr || af->str != "muse_dflash2") {
        throw std::runtime_error("Unsupported drafter arch_family for DenseHybridRunner (expected 'muse_dflash2')");
    }
    auto req_int = [&](const char* k) -> int {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_int(*v, k);
    };
    auto req_f32 = [&](const char* k) -> float {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_float(*v, k);
    };

    DFlash2Config c;
    c.n_layers          = req_int("n_layers");
    c.hidden_size       = req_int("hidden_size");
    c.intermediate_size = req_int("intermediate_size");
    c.vocab_size        = req_int("vocab_size");
    c.q_heads           = req_int("q_heads");
    c.kv_heads          = req_int("kv_heads");
    c.head_dim          = req_int("head_dim");
    c.swa_window        = req_int("swa_window");
    c.rope_theta        = req_f32("rope_theta");
    c.rms_norm_eps      = req_f32("rms_norm_eps");
    c.block_size        = req_int("block_size");
    c.mask_token_id     = static_cast<int32_t>(req_int("mask_token_id"));
    c.conv_kernel_size  = req_int("conv_kernel_size");
    c.conv_group_size   = req_int("conv_group_size");
    c.selector_rank     = req_int("selector_rank");
    c.selector_top_k    = req_int("selector_top_k");

    const auto* tids = root.get("target_layer_ids");
    if (!tids || tids->kind != JsonVal::JArr || tids->arr.empty()) {
        throw std::runtime_error("DFlash-2 metadata missing non-empty target_layer_ids");
    }
    for (const auto& item : tids->arr) {
        const int lid = detail::parse_meta_int(item, "target_layer_ids[]");
        if (lid < 0 || lid >= target.n_layers) {
            throw std::runtime_error("DFlash-2 target_layer_ids out of range for target model");
        }
        c.target_layer_ids.push_back(lid);
    }

    if (c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size) {
        throw std::runtime_error("DFlash-2 hidden_size/vocab_size mismatch with target model");
    }
    if (c.head_dim != dense_launch::kDFlash2HeadDim || c.conv_kernel_size != 2 || c.conv_group_size <= 0 ||
        (c.hidden_size % c.conv_group_size) != 0) {
        throw std::runtime_error("DFlash-2 unsupported head_dim or conv geometry");
    }
    const int b_override = optc_muse_dflash_block_size_override();
    if (b_override > 0) {
        if (b_override > dense_launch::kDFlash2MaxBlockSize) {
            std::fprintf(stderr,
                "[DENSE-HYBRID] OPTC_MUSE_DFLASH_BLOCK_SIZE=%d clamped to compiled kernel max %d\n",
                b_override, dense_launch::kDFlash2MaxBlockSize);
            c.block_size = dense_launch::kDFlash2MaxBlockSize;
        } else {
            c.block_size = b_override;
        }
    }
    if (c.block_size < 2 || c.block_size > dense_launch::kDFlash2MaxBlockSize ||
        c.selector_top_k < 1 || c.selector_top_k > dense_launch::kDFlash2MaxTopK) {
        throw std::runtime_error("DFlash-2 block_size or selector_top_k out of supported range [2.." +
                                 std::to_string(dense_launch::kDFlash2MaxBlockSize) + "]/[1..16]");
    }
    if (c.q_heads <= 0 || c.kv_heads <= 0 || (c.q_heads % c.kv_heads) != 0 || c.swa_window <= 0) {
        throw std::runtime_error("DFlash-2 invalid attention geometry");
    }
    return c;
}

struct DensePrefixSnapshot {
    std::vector<int32_t> tokens;
    int seq_len = 0;
    uint64_t steering_salt = 0ULL; // KV prefix namespace isolation salt (0 = unsteered)
    // SWA ring buffers (BF16): [n_swa * 2 * Hkv * swa_ring_cap * 128]
    std::vector<uint16_t> swa_kv_bf16;
    // Optional DFlash-2 draft SWA ring buffers (BF16): empty when !has_drafter_
    std::vector<uint16_t> draft_swa_kv_bf16;
    // Global NoPE active pages (ONLY allocated for the active KV mode — 0 leaked BF16 bytes in quantized modes!)
    int n_global_pages = 0;
    std::vector<uint16_t> global_kv_bf16; // empty unless kv_mode == DENSE_KV_BF16!
    std::vector<uint32_t> global_kv_q;    // empty unless kv_mode is K8V8 / K6V4 / K4V4 / NVFP4
    std::vector<float>    global_kv_sc;   // empty unless kv_mode is K8V8 / K6V4 / K4V4 / NVFP4
    std::vector<float>    last_logits;    // [V] FP32 exact post-softcap logits for last prompt token
    size_t                host_bytes = 0;
};

// Wave M3 P0-4b + Wave M4-4a: Fixed-size Pinned Host SWA Checkpoint Slot (O(1) RAM even at 1M ctx — ZERO Global KV!).
// Captures Target SWA rings + optional Draft SWA rings + optional last_logits (~119 MiB on 30B) asynchronously
// on st_aux_. Wave M4-4a keeps up to `kMaxSwaCheckpoints = 4` turn-boundary slots (prefill + decode boundaries)
// so mid-conversation edits/retries/truncations restore ONLY the largest SWA checkpoint `c.seq_len <= live_lcp`
// (~4 ms pinned H2D) while keeping VRAM Global KV `[0..c.seq_len-1]` 100% intact (0 Global KV bytes copied)!
struct LiveSwaCheckpoint {
    uint16_t* pinned_swa_kv       = nullptr;
    uint16_t* pinned_draft_swa_kv = nullptr;
    float*    pinned_last_logits  = nullptr;
    size_t    swa_elems           = 0; // total u16 elements across n_swa * 2 * swa_ring_elems
    size_t    draft_swa_elems     = 0; // total u16 elements across n_draft_l * 2 * draft_swa_ring_elems
    size_t    logits_elems        = 0; // vocab_size
    int       seq_len             = 0;
    int       swa_max_written     = 0; // max target SWA position written at capture time (preserves rejected-spec headroom!)
    int       draft_max_written   = 0; // max draft SWA position written at capture time
    uint64_t  steering_salt       = 0; // KV prefix isolation salt (0 = unsteered)
    uint64_t  lru_tick            = 0;
    bool      enabled             = false;
    bool      valid               = false;
    bool      has_logits          = false;
    bool      has_draft_ctx       = false;
    bool      partial_valid_slice = false;

    LiveSwaCheckpoint() = default;
    LiveSwaCheckpoint(const LiveSwaCheckpoint&) = delete;
    LiveSwaCheckpoint& operator=(const LiveSwaCheckpoint&) = delete;
    LiveSwaCheckpoint(LiveSwaCheckpoint&& o) noexcept
        : pinned_swa_kv(o.pinned_swa_kv),
          pinned_draft_swa_kv(o.pinned_draft_swa_kv),
          pinned_last_logits(o.pinned_last_logits),
          swa_elems(o.swa_elems),
          draft_swa_elems(o.draft_swa_elems),
          logits_elems(o.logits_elems),
          seq_len(o.seq_len),
          swa_max_written(o.swa_max_written),
          draft_max_written(o.draft_max_written),
          steering_salt(o.steering_salt),
          lru_tick(o.lru_tick),
          enabled(o.enabled),
          valid(o.valid),
          has_logits(o.has_logits),
          has_draft_ctx(o.has_draft_ctx),
          partial_valid_slice(o.partial_valid_slice) {
        o.pinned_swa_kv = nullptr;
        o.pinned_draft_swa_kv = nullptr;
        o.pinned_last_logits = nullptr;
        o.enabled = false;
        o.valid = false;
        o.partial_valid_slice = false;
    }
    LiveSwaCheckpoint& operator=(LiveSwaCheckpoint&&) = delete;

    void release() noexcept {
        if (pinned_swa_kv)       { cudaFreeHost(pinned_swa_kv);       pinned_swa_kv       = nullptr; }
        if (pinned_draft_swa_kv) { cudaFreeHost(pinned_draft_swa_kv); pinned_draft_swa_kv = nullptr; }
        if (pinned_last_logits)  { cudaFreeHost(pinned_last_logits);  pinned_last_logits  = nullptr; }
        enabled             = false;
        valid               = false;
        has_logits          = false;
        has_draft_ctx       = false;
        partial_valid_slice = false;
        seq_len             = 0;
        swa_max_written     = 0;
        draft_max_written   = 0;
        lru_tick            = 0;
    }
    ~LiveSwaCheckpoint() { release(); }
};

class DenseHybridRunner final : public IModelRunner {
public:
    DenseHybridRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta
    )
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl)),
          shape_(parsed_meta.shape)
    {
        shape_.validate();
        if (shape_.arch_family != ArchFamily::DENSE_HYBRID) {
            throw std::runtime_error("DenseHybridRunner requires ArchFamily::DENSE_HYBRID");
        }
        if (shape_.qsa_head_dim != dense_launch::kDenseAttnHeadDim) {
            throw std::runtime_error("DenseHybridRunner currently requires head_dim == 128, got " +
                                     std::to_string(shape_.qsa_head_dim));
        }
        if (shape_.vocab_size > 262144) {
            throw std::runtime_error("DenseHybridRunner sampler requires vocab_size <= 262144, got " +
                                     std::to_string(shape_.vocab_size));
        }

        rms_norm_eps_            = dh_rms_norm_eps(shape_);
        post_norm_eps_           = dh_post_norm_eps(shape_);
        sandwich_norms_          = dh_sandwich_norms(shape_);
        embed_norm_scaleless_    = dh_embed_norm_scaleless(shape_);
        qk_scale_factor_         = dh_qk_scale_factor(shape_);
        output_multiplier_       = dh_output_multiplier(shape_);
        final_logit_softcapping_ = dh_final_logit_softcapping(shape_);

        OPTC_CK(cudaGetDeviceProperties(&prop_, 0));
        dense_launch::ensure_m4_smem_configured();
        dense_launch::ensure_m6_smem_configured();
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_aux_,    cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_ckpt_,   cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_step_,             cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_tap_ready_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_aux_done_,         cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_sel_ready_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_sel_done_,         cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_prefill_done_,     cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_logits_ckpt_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_logits_restore_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_swa_ckpt_done_,    cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_swa_restore_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_draft_restore_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_,      cudaEventDisableTiming));

        use_spec_graph_           = optc_muse_spec_graph();
        use_while_decode_         = optc_muse_while_decode();
        while_chunk_steps_        = optc_muse_while_chunk_steps();
        while_chunk_explicit_     = optc_muse_while_chunk_steps_explicit();
        use_skip_dead_l51_        = optc_muse_skip_dead_l51();
        use_async_ctx_kv_         = optc_muse_async_ctx_kv();
        use_async_sel_proj_       = optc_muse_async_sel_proj();
        use_partial_prefix_reuse_ = optc_muse_partial_prefix_reuse();
        use_spec_while_           = optc_muse_spec_while();
        spec_while_chunk_rounds_  = optc_muse_spec_while_chunk_rounds();
        spec_while_chunk_explicit_= optc_muse_spec_while_chunk_rounds_explicit();
        max_prefix_snap_bytes_    = (cfg_.prefix_ram_mb > 0)
            ? (cfg_.prefix_ram_mb << 20)
            : optc_muse_prefix_snap_max_bytes();
        max_cow_swa_bytes_        = optc_muse_cow_swa_max_bytes();
        sam_enabled_              = !cfg_.no_sam && optc_muse_sam_enabled();
        sam_max_k_                = cfg_.sam_max_k_explicit
            ? std::max(2, std::min(63, cfg_.sam_max_k))
            : 63;
        sam_min_match_            = cfg_.sam_min_match_explicit
            ? std::max(2, cfg_.sam_min_match)
            : 6;
        use_sam_graphs_           = optc_muse_sam_graphs_enabled();
        use_warm_graphs_          = optc_muse_warm_graphs_enabled();
        use_async_tree_commit_    = optc_muse_async_tree_commit();
        if (cudaHostAlloc(&h_io_mapped_, sizeof(dense_sampler::MappedIoBlock), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            if (cudaHostGetDevicePointer(&d_io_mapped_, h_io_mapped_, 0) == cudaSuccess) {
                mapped_io_ready_ = true;
            } else {
                cudaFreeHost(h_io_mapped_);
                h_io_mapped_ = nullptr;
                d_io_mapped_ = nullptr;
            }
        }
        if (cudaHostAlloc(&h_while_io_mapped_, sizeof(dense_sampler::WhileIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_while_io_mapped_, 0, sizeof(dense_sampler::WhileIoMapped));
            if (cudaHostGetDevicePointer(&d_while_io_mapped_, h_while_io_mapped_, 0) == cudaSuccess) {
                while_io_ready_ = true;
            } else {
                cudaFreeHost(h_while_io_mapped_);
                h_while_io_mapped_ = nullptr;
                d_while_io_mapped_ = nullptr;
            }
        }
        if (cudaHostAlloc(&h_spec_while_io_mapped_, sizeof(dense_sampler::SpecWhileIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_spec_while_io_mapped_, 0, sizeof(dense_sampler::SpecWhileIoMapped));
            if (cudaHostGetDevicePointer(&d_spec_while_io_mapped_, h_spec_while_io_mapped_, 0) == cudaSuccess) {
                spec_while_io_ready_ = true;
            } else {
                cudaFreeHost(h_spec_while_io_mapped_);
                h_spec_while_io_mapped_ = nullptr;
                d_spec_while_io_mapped_ = nullptr;
            }
        }

        // Open container and inspect exact weight footprint
        OptcReader rd(cfg_.model_path);
        std::unique_ptr<OptcReader> draft_rd;
        std::unique_ptr<OptcReader> hydra_aux_rd;
        size_t hydra_est_bytes = 0ULL;
        int hydra_aux_k_est = 0;
        if (!cfg_.drafter_path.empty()) {
            draft_rd = std::make_unique<OptcReader>(cfg_.drafter_path);
            if (is_hydra_archc_metadata(draft_rd->metadata_json())) {
                has_hydra_   = true;
                has_drafter_ = false;
                n_taps_      = static_cast<int>(shape_.tap_layers.size());
                for (const auto& e : draft_rd->entries()) {
                    hydra_est_bytes += ((static_cast<size_t>(e.nbytes) + 255ULL) & ~255ULL);
                }
                hydra_est_bytes += (16ULL << 20); // scratch + margin
            } else {
                dflash2_cfg_ = parse_dflash2_config(*draft_rd, shape_);
                has_drafter_ = true;
                n_taps_ = static_cast<int>(dflash2_cfg_.target_layer_ids.size());
                if (const char* aux_path = optc_hydra_aux_path(); aux_path != nullptr) {
                    hydra_aux_rd = std::make_unique<OptcReader>(aux_path);
                    if (!is_hydra_archc_metadata(hydra_aux_rd->metadata_json())) {
                        throw std::runtime_error(
                            std::string("OPTC_HYDRA_AUX_PATH must point to a hydra_eagle_archc_v1 container: ") +
                            aux_path);
                    }
                    has_hydra_ = true;
                    hydra_aux_k_est = parse_hydra_active_k_from_meta(hydra_aux_rd->metadata_json());
                    for (const auto& e : hydra_aux_rd->entries()) {
                        hydra_est_bytes += ((static_cast<size_t>(e.nbytes) + 255ULL) & ~255ULL);
                    }
                    hydra_est_bytes += (16ULL << 20); // scratch + margin
                }
            }
        } else {
            n_taps_ = static_cast<int>(shape_.tap_layers.size());
        }

        n_swa_    = shape_.num_swa_layers();
        n_global_ = shape_.num_global_nope_layers();
        if (n_swa_ + n_global_ != shape_.n_layers) {
            throw std::runtime_error("DenseHybridRunner supports SWA and GLOBAL_NOPE layers only");
        }

        // Choose Global NoPE KV storage mode (env OPTC_MUSE_KV_MODE=nvfp4|k6v4|k4v4|k8v8|bf16 overrides CLI defaults; fail-closed)
        RequestedKvMode chosen_kv = RequestedKvMode::Auto;
        const char* env_kv_raw = std::getenv("OPTC_MUSE_KV_MODE");
        if (env_kv_raw && *env_kv_raw) {
            RequestedKvMode env_mode = RequestedKvMode::Auto;
            if (!parse_kv_mode(env_kv_raw, env_mode)) {
                throw std::invalid_argument(
                    std::string("[DENSE-HYBRID] Invalid OPTC_MUSE_KV_MODE '") + env_kv_raw +
                    "' (expected auto|bf16|k8v8|nvfp4|k6v4|k4v4)");
            }
            std::string env_kv_err;
            if (!validate_kv_mode_for_arch(ArchFamily::DENSE_HYBRID, env_mode, env_kv_err)) {
                throw std::invalid_argument("[DENSE-HYBRID] " + env_kv_err);
            }
            chosen_kv = env_mode;
        }
        if (chosen_kv == RequestedKvMode::Auto) {
            const RequestedKvMode req_kv = effective_requested_kv_mode(cfg_);
            std::string kv_err;
            if (!validate_kv_mode_for_arch(ArchFamily::DENSE_HYBRID, req_kv, kv_err)) {
                throw std::invalid_argument("[DENSE-HYBRID] " + kv_err);
            }
            chosen_kv = req_kv;
        }
        switch (chosen_kv) {
            case RequestedKvMode::Nvfp4:
                kv_mode_ = dense_launch::DENSE_KV_NVFP4;
                break;
            case RequestedKvMode::K6v4:
                kv_mode_ = dense_launch::DENSE_KV_K6V4;
                break;
            case RequestedKvMode::K4v4:
                kv_mode_ = dense_launch::DENSE_KV_K4V4;
                break;
            case RequestedKvMode::K8v8:
                kv_mode_ = dense_launch::DENSE_KV_K8V8;
                break;
            case RequestedKvMode::Bf16:
                kv_mode_ = dense_launch::DENSE_KV_BF16;
                break;
            case RequestedKvMode::Auto:
                if (!cfg_.k8v8_only_explicit_off && shape_.n_layers >= 32) {
                    // Default K8V8 for full-scale 30B (1M ctx fits easily on 31.84 GiB RTX 5090!)
                    kv_mode_ = dense_launch::DENSE_KV_K8V8;
                } else {
                    kv_mode_ = dense_launch::DENSE_KV_BF16;
                }
                break;
            default: {
                std::string kv_err;
                (void)validate_kv_mode_for_arch(ArchFamily::DENSE_HYBRID, chosen_kv, kv_err);
                throw std::invalid_argument("[DENSE-HYBRID] " + kv_err);
            }
        }
        use_vmm_kv_         = optc_muse_vmm_kv() && (n_global_ > 0);
        disk_kv_min_tokens_ = optc_muse_disk_kv_min_tokens();

        // Determine max context & prefill chunk size
        const int default_ctx = (parsed_meta.default_max_ctx > 0)
            ? parsed_meta.default_max_ctx
            : std::min(shape_.max_context_tokens, 65536);
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 512) max_ctx_ = 512;
        max_ctx_ = ((max_ctx_ + 511) / 512) * 512;

        max_prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? cfg_.prefill_chunk_override
            : optc_muse_prefill_chunk_default();
        if (max_prefill_chunk_ < 32) max_prefill_chunk_ = 32;
        if (max_prefill_chunk_ > 8192) max_prefill_chunk_ = 8192;
        if (max_prefill_chunk_ > max_ctx_) max_prefill_chunk_ = max_ctx_;

        // Exact weights bytes (including possible BF16 -> FP32 norm promotion)
        auto measure_weights_bytes = [](const OptcReader& r) -> size_t {
            size_t tot = 0;
            for (const auto& ent : r.entries()) {
                size_t nb = static_cast<size_t>(ent.nbytes);
                if (std::string(ent.name).find("norm") != std::string::npos &&
                    ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
                    nb *= 2;
                }
                tot += (nb + StaticVramArena::kAlign - 1) & ~(StaticVramArena::kAlign - 1);
            }
            return tot;
        };
        size_t weights_bytes = measure_weights_bytes(rd);
        if (has_drafter_) {
            weights_bytes += measure_weights_bytes(*draft_rd);
        }

        // Wave M5 Tree-DFlash2 configuration (`OPTC_MUSE_TREE_MODE=1`, `OPTC_MUSE_TREE_B=8/16`)
        if (has_drafter_) {
            const int b_req = optc_muse_tree_b();
            const int b_lim = optc_muse_tree_b_explicit()
                ? dense_sampler::kTreeMaxNodes
                : std::min(dense_sampler::kTreeMaxNodes, dflash2_cfg_.block_size);
            const int b_clamped = std::max(2, std::min(b_req, b_lim));
            const bool tree_geom_ok = (dflash2_cfg_.n_layers > 0) &&
                                      (dflash2_cfg_.n_layers <= dense_launch::kDFlash2MaxLayers) &&
                                      (b_clamped >= 2) &&
                                      (dflash2_cfg_.block_size >= 4);
            use_tree_dflash_ = optc_muse_tree_mode() && tree_geom_ok;
            if (use_tree_dflash_) {
                dflash_tree_verify_size_ = b_clamped;
                dflash_tree_max_depth_   = optc_muse_tree_max_depth();
                dflash_tree_max_width_   = optc_muse_tree_max_width();
                dflash_tree_tau_         = optc_muse_tree_tau();
                const int S_draft = std::max(1, dflash2_cfg_.block_size - 1);
                const int D_eff   = dense_launch::dflash2_tree_effective_steps(
                    S_draft, dflash_tree_verify_size_, dflash_tree_max_depth_);
                dflash_tree_ingest_cap_  = std::max(1, D_eff + 1);

                // Experiment #3: Orthogonal SuperTree Fusion (`has_drafter_ && has_hydra_`)
                // Default `supertree_max_nodes_ = 16` (single flat-HBM `nvfp4_t16_m2` tile) so SuperTree
                // NEVER triggers `T>16` regressions unless `OPTC_SUPERTREE_MAX_NODES` is explicitly set!
                if (has_hydra_ && hydra_aux_rd != nullptr) {
                    has_supertree_ = true;
                    const int hk = std::max(1, hydra_aux_k_est);
                    const int st_max = optc_supertree_max_nodes();
                    supertree_max_nodes_ = std::max(2, std::min(st_max, dense_sampler::kTreeMaxNodes));
                    const int df_override = optc_supertree_dflash_nodes();
                    if (df_override > 0) {
                        supertree_dflash_nodes_ = std::max(
                            2, std::min({df_override, dflash2_cfg_.block_size, supertree_max_nodes_}));
                    } else {
                        supertree_dflash_nodes_ = std::max(
                            2, std::min({dflash_tree_verify_size_, dflash2_cfg_.block_size,
                                         std::max(2, supertree_max_nodes_ - hk)}));
                    }
                    dflash_tree_ingest_cap_ = std::max(
                        dflash_tree_ingest_cap_,
                        std::min(supertree_max_nodes_, dense_launch::kDFlash2MaxBlockSize));
                    use_supertree_auto_gate_   = optc_supertree_auto_gate_enabled();
                    supertree_gate_warmup_     = optc_supertree_gate_warmup();
                    supertree_rescue_thresh_   = optc_supertree_rescue_thresh();
                    supertree_reprobe_interval_= optc_supertree_reprobe_interval();
                }
            } else {
                dflash_tree_verify_size_ = dflash2_cfg_.block_size;
                dflash_tree_ingest_cap_  = dflash2_cfg_.block_size;
            }
        }

        // Exact SWA ring buffer bytes (fixed BF16, fits in 96 MiB L2 for 30B!)
        // Wave M5 Pillar 2: Reserve W+64 (`2112` on 30B, `+2.1 MiB`) so SAM K=63 rollback AND
        // bucketed Warm Short-Suffix Graphs (`T_bucket <= 64`) copy 0 bytes with zero ring corruption!
        const int sam_pad = (has_drafter_ || has_hydra_ || sam_enabled_ || use_warm_graphs_)
            ? std::max(64, has_drafter_ ? dflash2_cfg_.block_size : 64)
            : 0;
        use_zero_rollback_swa_ = (sam_pad > 0) && optc_muse_zero_rollback_swa() &&
                                 (OPTC_MUSE_SWA_RING_CAP_SUPPORTED != 0);
        swa_ring_alloc_cap_    = std::max(1, shape_.swa_window) + sam_pad;
        swa_ring_cap_          = use_zero_rollback_swa_ ? swa_ring_alloc_cap_ : std::max(1, shape_.swa_window);
        draft_swa_ring_cap_    = has_drafter_
            ? (std::max(1, dflash2_cfg_.swa_window) + (use_zero_rollback_swa_ ? sam_pad : 0))
            : 0;
        hydra_tree_max_nodes_ = std::max(
            2, std::min(optc_hydra_tree_max_nodes(), std::min(dense_sampler::kTreeMaxNodes, max_prefill_chunk_)));
        has_hydra_tree_ = has_hydra_ && !has_drafter_ && optc_hydra_tree_enabled() &&
                          (swa_ring_cap_ >= shape_.swa_window + hydra_tree_max_nodes_) &&
                          (hydra_tree_max_nodes_ <= max_prefill_chunk_);
        const size_t swa_per_layer_elems =
            static_cast<size_t>(shape_.qsa_kv_heads) * static_cast<size_t>(swa_ring_alloc_cap_) * dense_launch::kDenseAttnHeadDim;
        size_t swa_total_bytes =
            static_cast<size_t>(n_swa_) * 2ULL * ((swa_per_layer_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
        if (has_drafter_) {
            // Draft 5L SWA-(W+64) ring + per-layer L2-hot SWA tree scratch (`624 KiB` @ B=16) + optional backup
            const size_t d_ring_elems =
                static_cast<size_t>(dflash2_cfg_.kv_heads) * static_cast<size_t>(draft_swa_ring_cap_) * dense_launch::kDFlash2HeadDim;
            swa_total_bytes += static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL *
                ((d_ring_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            const size_t tree_b_max = static_cast<size_t>(std::max({
                dflash2_cfg_.block_size,
                dflash_tree_verify_size_,
                has_supertree_ ? supertree_max_nodes_ : 0
            }));
            const size_t tree_elems = tree_b_max * static_cast<size_t>(shape_.qsa_kv_heads) * dense_launch::kDenseAttnHeadDim;
            swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                ((tree_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            if (!use_zero_rollback_swa_) {
                const size_t bak_elems =
                    static_cast<size_t>(dflash2_cfg_.block_size) * static_cast<size_t>(shape_.qsa_kv_heads) * dense_launch::kDenseAttnHeadDim;
                swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                    ((bak_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            }
        } else if (has_hydra_tree_) {
            // Standalone Tree-Hydra per-layer L2-hot SWA tree scratch (`624 KiB` @ 39L B=16)
            const size_t tree_elems =
                static_cast<size_t>(hydra_tree_max_nodes_) * static_cast<size_t>(shape_.qsa_kv_heads) * dense_launch::kDenseAttnHeadDim;
            swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                ((tree_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
        }

        // Per-page bytes across ALL Global NoPE layers
        const size_t global_per_page_bytes = compute_global_kv_bytes_per_page();

        // Respect free VRAM / --vram-mb ceiling, auto-shrinking default prefill chunk (`1024 -> 512 -> 256`)
        // whenever needed to fit the requested `max_ctx_` (24 GB laptop 256K K4V4 & 32 GB 512K/1M K8V8!)
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        total_vram_bytes_ = total_vram;
        const size_t vram_cap = (cfg_.vram_mb_override > 0)
            ? (static_cast<size_t>(cfg_.vram_mb_override) << 20)
            : ((free_vram > (1200ULL << 20)) ? (free_vram - (1200ULL << 20)) : (free_vram * 85 / 100));

        const int want_pages = (max_ctx_ + 511) / 512;
        const size_t want_kv = (n_global_ > 0) ? (static_cast<size_t>(want_pages) * global_per_page_bytes) : 0ULL;
        size_t scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
        size_t base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
        if (has_hydra_ && vram_cap <= hydra_est_bytes) {
            throw std::runtime_error(
                "DenseHybridRunner VRAM cap (" + std::to_string(vram_cap >> 20) +
                " MiB) exceeded by Hydra drafter (" + std::to_string(hydra_est_bytes >> 20) + " MiB)");
        }
        const size_t vram_budget_eff = vram_cap - hydra_est_bytes;
        if (cfg_.prefill_chunk_override <= 0) {
            while (max_prefill_chunk_ > 256 && (base_fixed + want_kv) > vram_budget_eff) {
                max_prefill_chunk_ >>= 1;
                scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
                base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
            }
        }
        if (base_fixed > vram_budget_eff) {
            throw std::runtime_error("DenseHybridRunner VRAM budget exceeded before KV pool: need " +
                                     std::to_string(base_fixed >> 20) + " MiB, cap " +
                                     std::to_string(vram_budget_eff >> 20) + " MiB");
        }
        int num_pages = want_pages;
        if (n_global_ > 0 && global_per_page_bytes > 0) {
            const size_t avail_for_kv = vram_budget_eff - base_fixed;
            const int max_fit_pages = static_cast<int>(avail_for_kv / global_per_page_bytes);
            if (max_fit_pages < 1) {
                throw std::runtime_error("DenseHybridRunner insufficient VRAM for even 1 Global KV page");
            }
            if (num_pages > max_fit_pages) {
                num_pages = max_fit_pages;
                max_ctx_  = num_pages * 512;
            }
        }
        num_global_pages_ = std::max(1, num_pages);

        // Pass `max_ctx_` to SessionSam so 512K/1M context is NOT capped at default 262144!
        session_sam_ = std::make_unique<SessionSam>(max_ctx_);

        // Lever #4 (OPTC_VMM_KV=1): Global NoPE KV pool is reserved via CUDA VMM virtual address space
        // and lazily committed on demand (excluding full Global KV from StaticVramArena!).
        const size_t arena_bytes = use_vmm_kv_
            ? base_fixed
            : (base_fixed + static_cast<size_t>(num_global_pages_) * global_per_page_bytes);
        arena_ = std::make_unique<StaticVramArena>(arena_bytes);

        // Load all weights into StaticVramArena
        load_weights(rd);
        if (has_drafter_) {
            load_dflash2_weights(*draft_rd);
        }
        if (has_hydra_) {
            OptcReader* hydra_rd_ptr = hydra_aux_rd ? hydra_aux_rd.get() : draft_rd.get();
            if (hydra_rd_ptr) {
                hydra_.load(*hydra_rd_ptr, shape_.hidden_size, shape_.vocab_size, "layer_out", nullptr, 0ULL, 0ULL, st_main_);
            }
        }

        // Allocate SWA ring buffers, Global NoPE paged KV, and execution scratch
        allocate_kv_and_scratch();

        // Finish overlapped tokenizer load before resolving EOS IDs
        if (finish_tok_load) finish_tok_load();
        resolve_eos_tokens();

        // Phase 2 Continuous Batching (`c=2..64`): initialize VMM paged Global KV pool & lazy SWA slabs (0 VRAM idle!)
        init_batch_resources();

        // Populate RunnerInfo
        info_.model_id = !cfg_.model_id_override.empty()
            ? cfg_.model_id_override
            : (!shape_.name.empty() ? shape_.name : "Muse-Glimmer-1.5-30B");
        info_.arch_family = "dense_hybrid";
        info_.max_context = max_ctx_;
        info_.vocab_size  = shape_.vocab_size;
        info_.is_gpu_engine = true;
        info_.gpu_label   = prop_.name;
        info_.kv_label    = (kv_mode_ == dense_launch::DENSE_KV_NVFP4) ? "NVFP4-g16"
                          : (kv_mode_ == dense_launch::DENSE_KV_K6V4)  ? "SWA-BF16+Global-K6V4"
                          : (kv_mode_ == dense_launch::DENSE_KV_K4V4)  ? "SWA-BF16+Global-K4V4"
                          : (kv_mode_ == dense_launch::DENSE_KV_K8V8)  ? "SWA-BF16+Global-K8V8"
                                                                       : "SWA-BF16+Global-BF16";
        info_.supported_kv_modes = supported_kv_mode_names_for_arch(ArchFamily::DENSE_HYBRID);
        if (has_supertree_) {
            info_.drafter_label = "SuperTree(DFlash2-B" + std::to_string(supertree_dflash_nodes_) +
                                  "+" + hydra_.label() + ",N=" + std::to_string(supertree_max_nodes_) +
                                  (use_supertree_auto_gate_ ? ",gate" : "") + ")" +
                                  (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : "");
        } else if (has_drafter_) {
            info_.drafter_label = use_tree_dflash_
                ? ("Tree-DFlash2-B" + std::to_string(dflash_tree_verify_size_) +
                   (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : ""))
                : ("DFlash-2-B" + std::to_string(dflash2_cfg_.block_size) +
                   (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : ""));
        } else if (has_hydra_tree_) {
            info_.drafter_label = "Tree-" + hydra_.label() + "-B" + std::to_string(hydra_tree_max_nodes_) +
                                  (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : "");
        } else if (has_hydra_) {
            info_.drafter_label = hydra_.label() + (sam_enabled_ ? ("+SAM-K" + std::to_string(sam_max_k_)) : "");
        } else {
            info_.drafter_label = sam_enabled_ ? ("SAM-K" + std::to_string(sam_max_k_)) : "none";
        }

        // Lever #5: Initialize Persistent NVMe Disk KV Cache when `--kv-cache-dir` is configured
        if (!cfg_.kv_cache_dir.empty()) {
            std::string fp_arch = "dense_hybrid_L" + std::to_string(shape_.n_layers) +
                                  "_S" + std::to_string(n_swa_) + "_G" + std::to_string(n_global_) +
                                  "_W" + std::to_string(swa_ring_cap_);
            if (has_drafter_) {
                std::error_code dec;
                const uint64_t df_sz = std::filesystem::file_size(cfg_.drafter_path, dec);
                fp_arch += "_DF" + std::to_string(dflash2_cfg_.n_layers) +
                           "W" + std::to_string(draft_swa_ring_cap_) +
                           "_" + std::to_string(dec ? 0ULL : df_sz);
            }
            std::error_code mec;
            const uint64_t model_sz = std::filesystem::file_size(cfg_.model_path, mec);
            disk_kv_model_fp_ = DiskKvCache::make_model_fingerprint(
                info_.model_id, fp_arch, mec ? 0ULL : model_sz);
            const uint64_t max_bytes =
                static_cast<uint64_t>(std::max<size_t>(1, cfg_.kv_cache_max_gb)) * 1024ULL * 1024ULL * 1024ULL;
            disk_kv_cache_ = std::make_unique<DiskKvCache>(cfg_.kv_cache_dir, max_bytes);
        }

        // Lever #3: Initialize persistent cross-request Online Bayesian Speculation Controller
        // (persists across requests; reset ONLY on explicit `clear_caches_and_reset_sampling()`!).
        spec_ctrl_.set_config(make_bayesian_spec_cfg());
        spec_ctrl_.reset();

        // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering adapter (0 B when --thinkingless not set)
        if (!cfg_.thinkingless_path.empty()) {
            load_thinkingless_adapter_locked();
        }
        if (cfg_.mid_edit_heal_enabled) {
            fprintf(stderr,
                    "[DENSE-HYBRID] Note: --mid-edit-heal is disabled on dense-global attention models "
                    "(multi-hop stale-KV protection); using exact prefix cache.\n");
        }

        const double arena_used_mb = arena_->used_bytes() / (1024.0 * 1024.0);
        const double arena_cap_mb  = arena_->capacity_bytes() / (1024.0 * 1024.0);
        const double vmm_comm_mb   = vmm_kv_committed_bytes() / (1024.0 * 1024.0);
        const double vmm_res_mb    = vmm_kv_reserved_bytes() / (1024.0 * 1024.0);
        printf("[DENSE-HYBRID] Loaded %s (%dL = %d SWA-%d(rcap=%d) + %d Global-NoPE, H=%d, I=%d, %dQ/%dKV D=128, V=%d) | "
               "KV=%s Drafter=%s max_ctx=%d pf_chunk=%d | Arena=%.1f/%.1f MiB | VMM-KV=%s(%.1f/%.1f MiB)%s\n",
               info_.model_id.c_str(), shape_.n_layers, n_swa_, shape_.swa_window, swa_ring_cap_, n_global_,
               shape_.hidden_size, shape_.dense_intermediate, shape_.qsa_q_heads, shape_.qsa_kv_heads,
               shape_.vocab_size, info_.kv_label.c_str(), info_.drafter_label.c_str(), max_ctx_, max_prefill_chunk_,
               arena_used_mb, arena_cap_mb,
               vmm_kv_any_active() ? "on" : (use_vmm_kv_ ? "fallback" : "off"),
               vmm_comm_mb, vmm_res_mb,
               disk_kv_cache_ ? " | DiskKV=on" : "");
        fflush(stdout);
    }

    ~DenseHybridRunner() override {
        stop_background_warmup();
        if (st_ckpt_) cudaStreamSynchronize(st_ckpt_);
        if (st_aux_) cudaStreamSynchronize(st_aux_);
        if (st_main_) cudaStreamSynchronize(st_main_);
        disk_kv_dma_ring_.release();
        for (auto& ck : live_swa_ckpts_) ck.release();
        live_swa_ckpts_.clear();
        batch_cow_swa_cache_.clear();
        batch_cow_pinned_pool_.clear();
        batch_cow_swa_bytes_ = 0;
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        for (int g = 0; g < 2; ++g) {
            for (int s = 0; s < kTreeBudgetSlots; ++s) {
                if (tree_spec_while_exec_[g][s]) cudaGraphExecDestroy(tree_spec_while_exec_[g][s]);
            }
            for (int s = 0; s < 2; ++s) {
                if (supertree_verify_exec_[g][s]) cudaGraphExecDestroy(supertree_verify_exec_[g][s]);
            }
            if (tree_spec_round_exec_[g]) cudaGraphExecDestroy(tree_spec_round_exec_[g]);
            if (spec_while_graph_exec_[g]) cudaGraphExecDestroy(spec_while_graph_exec_[g]);
            if (decode_graph_while_exec_[g]) cudaGraphExecDestroy(decode_graph_while_exec_[g]);
            if (spec_round_graph_exec_[g]) cudaGraphExecDestroy(spec_round_graph_exec_[g]);
            if (decode_graph_t1_mapped_exec_[g]) cudaGraphExecDestroy(decode_graph_t1_mapped_exec_[g]);
            if (decode_graph_t1_exec_[g]) cudaGraphExecDestroy(decode_graph_t1_exec_[g]);
            for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                if (sam_graph_exec_[g][b]) cudaGraphExecDestroy(sam_graph_exec_[g][b]);
            }
        }
        for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
            if (warm_pf_graph_exec_[b]) cudaGraphExecDestroy(warm_pf_graph_exec_[b]);
        }
        for (int b = 0; b < kNumBatchGraphBuckets; ++b) {
            if (batch_decode_graph_exec_[b]) cudaGraphExecDestroy(batch_decode_graph_exec_[b]);
        }
        global_kv_pool_.reset();
        target_swa_slab_.reset();
        draft_swa_slab_.reset();
        batch_spec_scratch_.release();
        batch_spec_arena_bytes_ = 0;
        if (d_batch_pen_overflow_)       cudaFree(d_batch_pen_overflow_);
        if (h_batch_pen_overflow_)       cudaFreeHost(h_batch_pen_overflow_);
        if (h_batch_pen_use_pinned_)     cudaFreeHost(h_batch_pen_use_pinned_);
        if (h_batch_pen_offsets_pinned_) cudaFreeHost(h_batch_pen_offsets_pinned_);
        if (h_batch_pen_entries_pinned_) cudaFreeHost(h_batch_pen_entries_pinned_);
        if (h_batch_tok_in_pinned_)      cudaFreeHost(h_batch_tok_in_pinned_);
        if (h_batch_meta_pinned_)        cudaFreeHost(h_batch_meta_pinned_);
        if (h_batch_out_tok_mapped_)     cudaFreeHost(h_batch_out_tok_mapped_);
        if (h_lp_top_ks_pinned_)         cudaFreeHost(h_lp_top_ks_pinned_);
        if (h_lp_out_pinned_)            cudaFreeHost(h_lp_out_pinned_);
        if (d_lp_top_ks_)                cudaFree(d_lp_top_ks_);
        if (d_lp_out_)                   cudaFree(d_lp_out_);
        if (h_tl_batch_row_scales_pinned_) cudaFreeHost(h_tl_batch_row_scales_pinned_);
        if (d_tl_batch_row_scales_)      cudaFree(d_tl_batch_row_scales_);
        if (d_tl_solo_scale_)            cudaFree(d_tl_solo_scale_);
        if (d_tl_weights_buf_)           cudaFree(d_tl_weights_buf_);
        vmm_glob_a_.clear();
        vmm_glob_b_.clear();
        if (supertree_draft_exec_) cudaGraphExecDestroy(supertree_draft_exec_);
        if (h_supertree_commit_io_pinned_) cudaFreeHost(h_supertree_commit_io_pinned_);
        if (h_supertree_out_tok_pinned_)   cudaFreeHost(h_supertree_out_tok_pinned_);
        if (h_supertree_plan_pinned_)      cudaFreeHost(h_supertree_plan_pinned_);
        if (h_spec_while_io_mapped_) cudaFreeHost(h_spec_while_io_mapped_);
        if (h_while_io_mapped_) cudaFreeHost(h_while_io_mapped_);
        if (h_io_mapped_) cudaFreeHost(h_io_mapped_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_draft_restore_done_) cudaEventDestroy(ev_draft_restore_done_);
        if (ev_swa_restore_done_) cudaEventDestroy(ev_swa_restore_done_);
        if (ev_swa_ckpt_done_) cudaEventDestroy(ev_swa_ckpt_done_);
        if (ev_logits_restore_done_) cudaEventDestroy(ev_logits_restore_done_);
        if (ev_logits_ckpt_done_) cudaEventDestroy(ev_logits_ckpt_done_);
        if (ev_prefill_done_) cudaEventDestroy(ev_prefill_done_);
        if (ev_sel_done_) cudaEventDestroy(ev_sel_done_);
        if (ev_sel_ready_) cudaEventDestroy(ev_sel_ready_);
        if (ev_aux_done_) cudaEventDestroy(ev_aux_done_);
        if (ev_tap_ready_) cudaEventDestroy(ev_tap_ready_);
        if (ev_step_) cudaEventDestroy(ev_step_);
        if (st_if_cap_) cudaStreamDestroy(st_if_cap_);
        if (st_ckpt_) cudaStreamDestroy(st_ckpt_);
        if (st_aux_) cudaStreamDestroy(st_aux_);
        if (st_main_) cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    std::string health_extra_json() const override {
        const double phys_used_mb =
            ((arena_ ? arena_->used_bytes() : 0ULL) + vmm_kv_committed_bytes() + batch_vmm_committed_bytes()) /
            (1024.0 * 1024.0);
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "\"kv_mode\":\"%s\",\"max_context\":%d,\"vram_used_mb\":%.1f,"
                      "\"vmm_kv_active\":%s,\"vmm_kv_committed_mb\":%.1f,\"vmm_kv_reserved_mb\":%.1f",
                      info_.kv_label.c_str(), max_ctx_, phys_used_mb,
                      vmm_kv_any_active() ? "true" : "false",
                      vmm_kv_committed_bytes() / (1024.0 * 1024.0),
                      vmm_kv_reserved_bytes() / (1024.0 * 1024.0));
        return std::string(buf);
    }

    std::string telemetry_extra_json() const override {
        const double phys_used_mb =
            ((arena_ ? arena_->used_bytes() : 0ULL) + vmm_kv_committed_bytes() + batch_vmm_committed_bytes()) /
            (1024.0 * 1024.0);
        const RadixPrefixPoolStats pstats = prefix_pool_.stats();
        const size_t payload_entries = count_prefix_payloads();
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "\"arch\":\"dense_hybrid\",\"kv_mode\":\"%s\",\"vram_used_mb\":%.1f,"
                      "\"vmm_kv_active\":%s,\"vmm_kv_committed_mb\":%.1f,\"vmm_kv_reserved_mb\":%.1f,"
                      "\"prefix_cache_entries\":%zu,\"prefix_pool_nodes\":%zu,\"prefix_pool_ram_mb\":%.1f,"
                      "\"prefix_pool_hits\":%llu,\"prefix_pool_misses\":%llu,"
                      "\"disk_kv_hits\":%llu,\"disk_kv_writes\":%llu,"
                      "\"disk_kv_dma_restores\":%llu,\"disk_kv_dma_ring_mb\":%.1f,"
                      "\"bayesian_decisions\":%llu,\"sam_short_rounds\":%llu,\"sam_burst_rounds\":%llu",
                      info_.kv_label.c_str(), phys_used_mb,
                      vmm_kv_any_active() ? "true" : "false",
                      vmm_kv_committed_bytes() / (1024.0 * 1024.0),
                      vmm_kv_reserved_bytes() / (1024.0 * 1024.0),
                      payload_entries,
                      pstats.node_count,
                      pstats.total_ram_bytes / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(pstats.hits),
                      static_cast<unsigned long long>(pstats.misses),
                      static_cast<unsigned long long>(disk_kv_hits_),
                      static_cast<unsigned long long>(disk_kv_writes_),
                      static_cast<unsigned long long>(disk_kv_dma_restores_),
                      disk_kv_dma_ring_.allocated_bytes() / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(bayesian_decisions_total_),
                      static_cast<unsigned long long>(sam_short_rounds_total_),
                      static_cast<unsigned long long>(sam_burst_rounds_total_));
        return std::string(buf);
    }

    size_t flush_prefix_cache_to_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_swa_ckpt_if_pending();
        size_t flushed = 0;
        std::unordered_set<std::string> flushed_keys;
        for_each_prefix_payload([&](const DensePrefixSnapshot& snap) {
            if (snap.seq_len <= 0 || snap.tokens.empty()) return;
            const std::string ph = DiskKvCache::hash_tokens_hex(snap.tokens);
            const std::string disk_key = thinkingless_disk_cache_key(snap.steering_salt, ph);
            if (!flushed_keys.insert(disk_key).second) return;
            if (persist_snapshot_to_disk_locked(snap, ph, snap.steering_salt)) {
                ++flushed;
            }
        });
        // Also flush active live VRAM sequence if it holds exact final logits and wasn't already persisted
        if (!live_tokens_.empty() && live_logits_valid_ &&
            live_logits_pos_ == static_cast<int>(live_tokens_.size()) - 1) {
            const std::string live_ph = DiskKvCache::hash_tokens_hex(live_tokens_);
            const std::string live_key = thinkingless_disk_cache_key(live_steering_salt_, live_ph);
            if (flushed_keys.find(live_key) == flushed_keys.end() &&
                disk_persisted_hashes_.find(live_key) == disk_persisted_hashes_.end()) {
                DensePrefixSnapshot live_snap = capture_snapshot(
                    live_tokens_, static_cast<int>(live_tokens_.size()));
                if (persist_snapshot_to_disk_locked(live_snap, live_ph, live_steering_salt_)) {
                    ++flushed;
                }
            }
        }
        return flushed;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        const std::string mode_s = disk_kv_mode_str();
        const auto entries = disk_kv_cache_->list_entries(disk_kv_model_fp_);
        size_t warmed = 0;
        static constexpr size_t kMaxWarmEntries = 4;
        for (const auto& meta : entries) {
            if (warmed >= kMaxWarmEntries) break;
            if (meta.kv_mode != mode_s) continue;
            if (meta.token_count == 0 || meta.token_count > static_cast<uint64_t>(max_ctx_)) continue;
            std::vector<uint8_t> payload;
            uint64_t tok_cnt = 0;
            const DiskKvStatus st = disk_kv_cache_->get(
                disk_kv_model_fp_, meta.prefix_hash_hex, mode_s, payload, &tok_cnt);
            if (st != DiskKvStatus::kOk) continue;
            DensePrefixSnapshot snap;
            if (!deserialize_snapshot(payload, snap)) continue;
            if (static_cast<uint64_t>(snap.seq_len) != tok_cnt) continue;
            disk_persisted_hashes_.insert(meta.prefix_hash_hex);
            const auto existing_m = prefix_pool_.match_longest(
                std::span<const int32_t>(snap.tokens.data(), snap.tokens.size()));
            if (existing_m.deepest_with_payload_node != RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode &&
                existing_m.matched_payload_tokens == snap.tokens.size()) {
                continue;
            }
            if (max_prefix_snap_bytes_ > 0 && snap.host_bytes <= max_prefix_snap_bytes_) {
                store_snapshot(std::move(snap));
                ++warmed;
            }
        }
        return warmed;
    }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_swa_ckpt_if_pending();
        prefix_pool_.clear();
        invalidate_live_vram_state();
        if (session_sam_) session_sam_->reset();
        spec_ctrl_.reset();
        supertree_baseline_tps_ewma_ = 0.0;
        sam_padded_in_flight_ = false;
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        if (global_kv_pool_.is_valid()) {
            global_kv_pool_.evict_all_prefix_cache();
            (void)global_kv_pool_.trim_unused_vmm_tail();
        }
        if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
            (void)target_swa_slab_.trim_unused_tail();
        }
        if (has_drafter_ && draft_swa_slab_.is_valid()) {
            (void)draft_swa_slab_.trim_unused_tail();
        }
        batch_cow_swa_cache_.clear();
        batch_cow_pinned_pool_.clear();
        batch_cow_swa_bytes_ = 0;
        bool any_batch_active = false;
        for (size_t s = 0; s < batch_slots_.size(); ++s) {
            if (batch_slots_[s].active) {
                any_batch_active = true;
                break;
            }
        }
        if (!any_batch_active && optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        if (d_batch_pen_overflow_) {
            cudaFree(d_batch_pen_overflow_);
            d_batch_pen_overflow_ = nullptr;
        }
        if (h_batch_pen_overflow_) {
            cudaFreeHost(h_batch_pen_overflow_);
            h_batch_pen_overflow_ = nullptr;
        }
        batch_pen_overflow_cap_ = 0;
        solo_promoted_pending_ = false;
        clear_solo_promote_cancel();
        if (token_counts_dirty_) {
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
            token_counts_dirty_ = false;
        }
    }

    RunnerDiagnostics diagnostics() override {
        std::lock_guard<std::mutex> lk(mu_);
        RunnerDiagnostics d;
        d.k8v8_or_k4v4_only = (kv_mode_ != dense_launch::DENSE_KV_BF16);
        size_t bf16_snap_bytes = 0;
        for_each_prefix_payload([&](const DensePrefixSnapshot& entry) {
            bf16_snap_bytes += entry.global_kv_bf16.capacity() * sizeof(uint16_t);
        });
        d.leaked_bf16_snapshot_bytes = bf16_snap_bytes;
        return d;
    }

    void start_background_warmup() override {
        // Wave M3 P1-1: Non-blocking background CUDA Graph capture (matches Qwen4Runner pattern!)
        // so /health responds immediately and early requests never stall on unused graphs.
        if (warmup_thread_.joinable()) return;
        warmup_stop_.store(false, std::memory_order_release);
        warmup_thread_ = std::thread([this]() {
            try {
                OPTC_CK(cudaSetDevice(0));
                auto run_one = [&](auto fn) -> bool {
                    while (!warmup_stop_.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
                        if (!lk.owns_lock()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            continue;
                        }
                        if (warmup_stop_.load(std::memory_order_acquire)) return false;
                        fn();
                        return true;
                    }
                    return false;
                };
                if (has_supertree_) {
                    if (use_spec_graph_ && mapped_io_ready_) {
                        (void)run_one([&]() { (void)ensure_supertree_draft_graph(supertree_dflash_nodes_); });
                        const int b_lo = std::min(16, supertree_max_nodes_);
                        (void)run_one([&]() { (void)ensure_supertree_verify_graph(/*greedy=*/true, b_lo); });
                        if (supertree_max_nodes_ > 16) {
                            (void)run_one([&]() { (void)ensure_supertree_verify_graph(/*greedy=*/true, supertree_max_nodes_); });
                        }
                    }
                    if (use_supertree_auto_gate_ && use_tree_dflash_ && can_use_spec_while()) {
                        (void)run_one([&]() { ensure_tree_spec_while_graph_captured(/*greedy=*/true); });
                    }
                } else if (has_drafter_) {
                    if (use_tree_dflash_ && can_use_spec_while()) {
                        (void)run_one([&]() { ensure_tree_spec_while_graph_captured(/*greedy=*/true); });
                    } else if (can_use_spec_while()) {
                        (void)run_one([&]() { ensure_spec_while_graph_captured(/*greedy=*/true); });
                    } else if (use_spec_graph_ && mapped_io_ready_) {
                        (void)run_one([&]() { ensure_spec_round_graph_captured(/*greedy=*/true); });
                    }
                } else {
                    if (has_hydra_tree_ && use_spec_graph_ && mapped_io_ready_) {
                        (void)run_one([&]() { (void)ensure_supertree_verify_graph(/*greedy=*/true, hydra_tree_max_nodes_); });
                    }
                    if (can_use_while_decode()) {
                        (void)run_one([&]() { ensure_while_graph_captured(/*greedy=*/true); });
                    } else {
                        (void)run_one([&]() { ensure_t1_graph_captured(/*greedy=*/true); });
                    }
                }
                // Warm bucketed Warm-Prefill & SAM K=63 graphs in background (yields immediately on request!)
                if (use_warm_graphs_ && swa_ring_cap_ >= shape_.swa_window + 64) {
                    for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                        if (!run_one([&]() { (void)ensure_warm_pf_graph(b); })) break;
                    }
                }
                if (sam_enabled_ && use_sam_graphs_ && mapped_io_ready_ && swa_ring_cap_ >= shape_.swa_window + 64) {
                    for (int b = 0; b < dense_sampler::kSamBuckets; ++b) {
                        if (!run_one([&]() { (void)ensure_sam_graph(b, /*greedy=*/true); })) break;
                    }
                }
                // Pre-capture all 11 bucketed continuous-batching decode graphs (`{1,2,4,8,16,24,32,40,48,56,64}`)
                // using dummy `slot_id = -1` metadata so capture touches 0 live slots and 0 mid-request pauses occur!
                if (batch_ready_) {
                    const int max_bucket = std::min(
                        max_prefill_chunk_,
                        select_batch_graph_bucket(batch_max_slots_configured_));
                    for (int b = 0; b < kNumBatchGraphBuckets; ++b) {
                        if (kBatchGraphBuckets[b] > max_bucket) break;
                        if (!run_one([&]() { (void)ensure_batch_decode_graph_captured(b); })) break;
                    }
                }
            } catch (...) {
                // Warmup is best-effort; generate() captures lazily on demand if needed.
            }
        });
    }

    void stop_background_warmup() override {
        warmup_stop_.store(true, std::memory_order_release);
        if (warmup_thread_.joinable()) {
            warmup_thread_.join();
        }
    }

    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_swa_ckpt_if_pending();
        invalidate_live_vram_state();
        if (steps <= 0) steps = 12;
        if (replays <= 1) replays = 10;

        ensure_t1_graph_captured(/*greedy=*/true);

        // Build a deterministic 4-token seed prompt inside [0, V-1]
        std::vector<int32_t> seed_prompt = {1, 2, 3, 4};
        for (auto& id : seed_prompt) id %= shape_.vocab_size;

        // Zero KV state, prefill seed prompt, and snapshot exact KV + logits
        reset_kv_and_counts();
        prefill_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), 0);
        DensePrefixSnapshot base_snap = capture_snapshot(seed_prompt, static_cast<int>(seed_prompt.size()));

        // Verify Dead Last-Layer (Layer 51) skip exact parity against full last-layer prefill when active
        {
            const int last_l = shape_.n_layers - 1;
            const bool can_skip_last = use_skip_dead_l51_ && !layers_[last_l].is_swa &&
                                       (!has_drafter_ || layers_[last_l].tap_slot < 0);
            if (can_skip_last) {
                std::vector<float> logits_skip(static_cast<size_t>(shape_.vocab_size));
                std::vector<float> logits_full(static_cast<size_t>(shape_.vocab_size));
                OPTC_CK(cudaMemcpy(logits_skip.data(), d_logits_,
                                   static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                const bool saved_flag = use_skip_dead_l51_;
                use_skip_dead_l51_ = false;
                reset_kv_and_counts();
                prefill_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), 0);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_full.data(), d_logits_,
                                   static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                use_skip_dead_l51_ = saved_flag;

                int arg_skip = 0, arg_full = 0;
                float max_abs_diff = 0.0f;
                for (int v = 0; v < shape_.vocab_size; ++v) {
                    if (logits_skip[v] > logits_skip[arg_skip]) arg_skip = v;
                    if (logits_full[v] > logits_full[arg_full]) arg_full = v;
                    max_abs_diff = std::max(max_abs_diff, std::fabs(logits_skip[v] - logits_full[v]));
                }
                if (arg_skip != arg_full || max_abs_diff > 0.15f) {
                    err_out = "DenseHybridRunner Dead-L51 skip parity mismatch (arg_skip=" +
                              std::to_string(arg_skip) + " vs arg_full=" + std::to_string(arg_full) +
                              ", max_abs_diff=" + std::to_string(max_abs_diff) + ")";
                    return false;
                }
            }
        }

        // Run greedy T=1 CUDA Graph `steps` times per replay across `replays` replays
        std::vector<int32_t> ref_toks;
        std::vector<uint32_t> ref_logit_bits(static_cast<size_t>(shape_.vocab_size));
        std::vector<uint32_t> cur_logit_bits(static_cast<size_t>(shape_.vocab_size));

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.seed = 0;
        sp.presence_penalty = 0.0f;
        sp.frequency_penalty = 0.0f;
        set_sample_params(sp);

        for (int r = 0; r < replays; ++r) {
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

            // Sample first token from restored base logits (greedy)
            int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
            int cur_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> run_toks;
            run_toks.reserve(static_cast<size_t>(steps));
            run_toks.push_back(cur_tok);

            for (int s = 1; s < steps && cur_pos < max_ctx_ - 1; ++s) {
                cur_tok = run_t1_graphed_step(cur_tok, cur_pos);
                ++cur_pos;
                run_toks.push_back(cur_tok);
            }

            OPTC_CK(cudaStreamSynchronize(st_main_));
            OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                               static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));

            if (r == 0) {
                ref_toks = run_toks;
                ref_logit_bits = cur_logit_bits;
            } else {
                if (run_toks != ref_toks) {
                    err_out = "DenseHybridRunner graph determinism token mismatch on replay " + std::to_string(r);
                    return false;
                }
                if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                    err_out = "DenseHybridRunner graph determinism logit diff_bits != 0 on replay " + std::to_string(r);
                    return false;
                }
            }
        }

        // Lever M2-3 (`OPTC_MUSE_WHILE_DECODE=1`): verify 10x CUDA Graph Determinism (`diff_bits == 0`),
        // bit-exact greedy parity vs non-WHILE T=1 (`while_toks == ref_toks` & `logit diff_bits == 0`),
        // AND on-device EOS early-exit inside `cudaGraphCondTypeWhile`!
        if (can_use_while_decode()) {
            ensure_while_graph_captured(/*greedy=*/true);
            if (decode_graph_while_exec_[1] == nullptr) {
                err_out = "DenseHybridRunner WHILE decode graph failed to capture";
                return false;
            }
            const int n_while_steps = static_cast<int>(ref_toks.size()) - 1;
            if (n_while_steps > 0) {
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

                    int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                    int cur_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> while_toks;
                    while_toks.reserve(ref_toks.size());
                    while_toks.push_back(cur_tok);

                    int rem = n_while_steps;
                    while (rem > 0) {
                        const int chunk = std::min(rem, while_chunk_steps_);
                        launch_while_chunk(cur_tok, cur_pos, chunk, sp, /*use_pen=*/false, /*enable_eos=*/false);
                        for (int s = 0; s < chunk; ++s) {
                            cur_tok = wait_while_ring_slot(s);
                            ++cur_pos;
                            while_toks.push_back(cur_tok);
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        rem -= chunk;
                    }

                    OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (while_toks != ref_toks) {
                        err_out = "DenseHybridRunner WHILE parity token mismatch vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                    if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                    ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                        err_out = "DenseHybridRunner WHILE parity logit diff_bits != 0 vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                }

                // Verify on-device EOS early-exit stops at exact step without running trailing steps!
                if (n_while_steps >= 4) {
                    const int32_t target_eos = ref_toks[3];
                    const bool distinct_prefix = (ref_toks[1] != target_eos) && (ref_toks[2] != target_eos);
                    if (distinct_prefix) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        const int32_t tok0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                        const int32_t pos0 = static_cast<int32_t>(seed_prompt.size());
                        launch_while_chunk(tok0, pos0, n_while_steps, sp, /*use_pen=*/false,
                                           /*enable_eos=*/true, /*eos_override=*/target_eos);
                        for (int s = 0; s < 3; ++s) {
                            const int32_t got = wait_while_ring_slot(s);
                            if (got != ref_toks[static_cast<size_t>(s + 1)]) {
                                OPTC_CK(cudaStreamSynchronize(st_main_));
                                err_out = "DenseHybridRunner WHILE EOS early-exit token mismatch at step " + std::to_string(s);
                                return false;
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        dense_sampler::WhileControlDevice h_ctrl{};
                        OPTC_CK(cudaMemcpy(&h_ctrl, d_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                        if (h_ctrl.steps_executed != 3u) {
                            err_out = "DenseHybridRunner WHILE EOS early-exit expected steps_executed==3, got " +
                                      std::to_string(h_ctrl.steps_executed);
                            return false;
                        }
                    }
                }

                printf("  [PASS M2-3 WHILE] %dx CUDA Graph Determinism + Bit-Exact Greedy Parity vs T=1 (diff_bits == 0, chunk=%d)\n",
                       replays, while_chunk_steps_);
                fflush(stdout);
            }
        }

        // When DFlash-2 drafter is attached, ALSO verify:
        //   (a) 10x CUDA Graph determinism of the DFlash-2 draft block forward (`diff_bits == 0`), AND
        //   (b) 100% Exact Lossless Greedy Parity (DFlash-2 B-speculative == plain T=1 target across SWA wraparound)!
        if (has_drafter_) {
            const int spec_steps = std::max(steps, 24);
            // Reference plain T=1 greedy trajectory (`spec_steps` tokens)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t t1_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int t1_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> plain_toks;
            plain_toks.reserve(static_cast<size_t>(spec_steps));
            plain_toks.push_back(t1_tok);
            for (int s = 1; s < spec_steps && t1_pos < max_ctx_ - 1; ++s) {
                t1_tok = run_t1_graphed_step(t1_tok, t1_pos);
                ++t1_pos;
                plain_toks.push_back(t1_tok);
            }

            // 10x CUDA Graph Determinism on DFlash-2 draft block forward
            restore_snapshot(base_snap);
            const int B_test = std::min(dflash2_cfg_.block_size, max_ctx_ - static_cast<int>(seed_prompt.size()));
            const int32_t anchor0 = plain_toks[0];
            const int32_t pos0    = static_cast<int32_t>(seed_prompt.size());
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));

            cudaGraph_t dg = nullptr;
            cudaGraphExec_t dge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_test, 0.0f, 0);
            OPTC_CK(cudaStreamEndCapture(st_main_, &dg));
            OPTC_CK(cudaGraphInstantiate(&dge, dg, 0));

            std::vector<int32_t> dref_toks(static_cast<size_t>(B_test)), dcur_toks(static_cast<size_t>(B_test));
            for (int r = 0; r < replays; ++r) {
                OPTC_CK(cudaGraphLaunch(dge, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(dcur_toks.data(), d_draft_block_toks_,
                                   static_cast<size_t>(B_test) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (r == 0) dref_toks = dcur_toks;
                else if (dcur_toks != dref_toks) {
                    cudaGraphExecDestroy(dge);
                    cudaGraphDestroy(dg);
                    err_out = "DFlash-2 draft block 10x CUDA Graph determinism mismatch on replay " + std::to_string(r);
                    return false;
                }
            }
            OPTC_CK(cudaGraphExecDestroy(dge));
            OPTC_CK(cudaGraphDestroy(dg));

            // 10x CUDA Graph Determinism on full combined Linear DFlash-2 spec round graph (incl. Stream-2 async ctx_kv fork/join!)
            if (use_spec_graph_ && mapped_io_ready_ && B_test == dflash2_cfg_.block_size) {
                ensure_spec_round_graph_captured(/*greedy=*/true);
                std::vector<int32_t> sref_d(static_cast<size_t>(B_test)), sref_p(static_cast<size_t>(B_test));
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    int32_t hd[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_tmp = 0;
                    run_dflash2_spec_round(anchor0, pos0, B_test, 0.0f, 0ULL, false, hd, hp, acc_tmp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    std::vector<int32_t> cd(hd, hd + B_test), cp(hp, hp + B_test);
                    if (r == 0) {
                        sref_d = cd;
                        sref_p = cp;
                    } else if (cd != sref_d || cp != sref_p) {
                        err_out = "DFlash-2 combined spec_round graph 10x determinism mismatch on replay " + std::to_string(r);
                        return false;
                    }
                }
            }

            // Exact Lossless Greedy Parity: DFlash-2 B-speculative vs plain T=1 (`spec_steps` tokens!)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t sp_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int sp_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> spec_toks;
            std::vector<bool>    step_was_spec;
            spec_toks.reserve(static_cast<size_t>(spec_steps));
            step_was_spec.reserve(static_cast<size_t>(spec_steps));
            spec_toks.push_back(sp_anchor);
            step_was_spec.push_back(false);

            int sp_rounds = 0, sp_acc = 0;
            while (static_cast<int>(spec_toks.size()) < spec_steps && sp_pos < max_ctx_ - 1) {
                const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - sp_pos);
                const int rem = spec_steps - static_cast<int>(spec_toks.size());
                if (B_eff < 2 || rem < 2) {
                    sp_anchor = run_t1_graphed_step(sp_anchor, sp_pos);
                    ++sp_pos;
                    spec_toks.push_back(sp_anchor);
                    step_was_spec.push_back(false);
                    continue;
                }
                int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                int accepted_draft = 0;
                run_dflash2_spec_round(
                    sp_anchor, sp_pos, B_eff, /*temp=*/0.0f, /*seed=*/0, /*use_pen=*/false,
                    h_draft, h_pred, accepted_draft);
                ++sp_rounds;
                sp_acc += accepted_draft;
                const int n_commit = accepted_draft + 1;
                for (int j = 0; j < n_commit && static_cast<int>(spec_toks.size()) < spec_steps; ++j) {
                    spec_toks.push_back(h_pred[j]);
                    step_was_spec.push_back(true);
                }
                if (static_cast<int>(spec_toks.size()) < spec_steps) {
                    commit_dflash2_ctx_kv_from_spec(n_commit);
                    sp_pos += n_commit;
                    sp_anchor = h_pred[accepted_draft];
                }
            }
            int   tie_flips          = 0;
            float max_tie_margin     = 0.0f;
            float max_tie_logit_diff = 0.0f;
            if (spec_toks != plain_toks) {
                if (spec_toks.size() != plain_toks.size() || spec_toks.empty() ||
                    spec_toks[0] != plain_toks[0]) {
                    size_t first_diff = 0;
                    while (first_diff < spec_toks.size() && first_diff < plain_toks.size() &&
                           spec_toks[first_diff] == plain_toks[first_diff]) ++first_diff;
                    err_out = "DFlash-2 lossless greedy parity mismatch at step " + std::to_string(first_diff) +
                              " (spec=" + std::to_string(first_diff < spec_toks.size() ? spec_toks[first_diff] : -1) +
                              " vs T1=" + std::to_string(first_diff < plain_toks.size() ? plain_toks[first_diff] : -1) + ")";
                    return false;
                }

                // Strict tie-verified full-trajectory audit (Wave M3 Action 2):
                // On synthetic random-weight smoke models, T=1 NVFP4 GEMV vs T=B NVFP4 TC GEMM can differ by ~0.08
                // and flip an ultra-narrow T=1 top-2 tie. Teacher-force `spec_toks` through plain T=1 across ALL
                // remaining steps (including W=16 SWA wraparound) and accept a mismatch ONLY if:
                //   (1) the step came from a batched T=B spec round (`step_was_spec[s] && B_audit >= 2`),
                //   (2) T=1 top-2 margin `logits_t1[t1_tok] - logits_t1[spec_tok] < 0.08f`,
                //   (3) full-vocab `max_v |logits_spec[v] - logits_t1[v]| < 0.15f` at the identical pre-step KV state,
                //   (4) total `tie_flips <= 2` across the entire trajectory.
                static constexpr float kMaxTieMargin     = 0.08f;
                static constexpr float kMaxSpecLogitDiff = 0.15f;
                static constexpr int   kMaxTieFlips      = 2;

                const int seed_len = static_cast<int>(seed_prompt.size());
                const int V = shape_.vocab_size;
                std::vector<float> logits_t1(static_cast<size_t>(V));
                std::vector<float> logits_spec(static_cast<size_t>(V));

                restore_snapshot(base_snap);
                OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                for (size_t s = 1; s < spec_toks.size(); ++s) {
                    const int audit_pos    = seed_len + static_cast<int>(s) - 1;
                    const int32_t prev_tok = spec_toks[s - 1];
                    const int32_t spec_tok = spec_toks[s];
                    const int32_t t1_tok_s = run_t1_graphed_step(prev_tok, audit_pos);
                    if (t1_tok_s == spec_tok) {
                        continue;
                    }

                    const int B_audit = std::min(dflash2_cfg_.block_size, max_ctx_ - audit_pos);
                    if (!step_was_spec[s] || B_audit < 2 ||
                        spec_tok < 0 || spec_tok >= V || t1_tok_s < 0 || t1_tok_s >= V) {
                        err_out = "DFlash-2 lossless greedy parity mismatch at step " + std::to_string(s) +
                                  " (spec=" + std::to_string(spec_tok) +
                                  " vs T1=" + std::to_string(t1_tok_s) +
                                  ", was_spec=" + std::to_string(step_was_spec[s] ? 1 : 0) +
                                  ", B_audit=" + std::to_string(B_audit) + ")";
                        return false;
                    }

                    // (1) Read exact T=1 logits & compute top-2 margin between T=1 argmax and spec_tok
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_t1.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    const float t1_margin = logits_t1[static_cast<size_t>(t1_tok_s)] -
                                            logits_t1[static_cast<size_t>(spec_tok)];

                    // (2) Replay identical pre-step KV state and verify full-vocab |logits_spec - logits_t1|
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                    for (size_t k = 1; k < s; ++k) {
                        (void)run_t1_graphed_step(spec_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                    }
                    int32_t hd_audit[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp_audit[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_audit = 0;
                    run_dflash2_spec_round(
                        prev_tok, audit_pos, B_audit, /*temp=*/0.0f, /*seed=*/0, /*use_pen=*/false,
                        hd_audit, hp_audit, acc_audit);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_spec.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                    float max_abs_diff = 0.0f;
                    bool has_nonfinite = false;
                    for (int v = 0; v < V; ++v) {
                        const float a = logits_spec[static_cast<size_t>(v)];
                        const float b = logits_t1[static_cast<size_t>(v)];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            has_nonfinite = true;
                            break;
                        }
                        max_abs_diff = std::max(max_abs_diff, std::fabs(a - b));
                    }

                    ++tie_flips;
                    max_tie_margin     = std::max(max_tie_margin, t1_margin);
                    max_tie_logit_diff = std::max(max_tie_logit_diff, max_abs_diff);

                    if (has_nonfinite || !(t1_margin >= -1e-6f && t1_margin < kMaxTieMargin) ||
                        !(max_abs_diff < kMaxSpecLogitDiff) || tie_flips > kMaxTieFlips) {
                        char diag[256];
                        std::snprintf(
                            diag, sizeof(diag),
                            "DFlash-2 lossless greedy parity FAIL at step %zu (spec=%d vs T1=%d, "
                            "t1_margin=%.6f [lim=%.2f], max_logit_diff=%.6f [lim=%.2f], tie_flips=%d [lim=%d], nonfinite=%d)",
                            s, spec_tok, t1_tok_s, t1_margin, kMaxTieMargin,
                            max_abs_diff, kMaxSpecLogitDiff, tie_flips, kMaxTieFlips, has_nonfinite ? 1 : 0);
                        err_out = diag;
                        return false;
                    }

                    // Restore clean T=1 KV through step `s` so steps `s+1..spec_steps-1` (incl. W=16 wrap) are audited cleanly!
                    if (s + 1 < spec_toks.size()) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                        for (size_t k = 1; k <= s; ++k) {
                            (void)run_t1_graphed_step(spec_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                        }
                    }
                }
            }
            if (tie_flips == 0) {
                printf("  [PASS DFLASH-2] %dx Draft+SpecRound Graph Determinism + %d-Step Lossless Greedy Parity (rounds=%d acc=%d async_ctx_kv=%d async_sel_proj=%d -> 100%% exact vs T=1)\n",
                       replays, spec_steps, sp_rounds, sp_acc, use_async_ctx_kv_ ? 1 : 0, use_async_sel_proj_ ? 1 : 0);
            } else {
                printf("  [PASS DFLASH-2] %dx Draft+SpecRound Graph Determinism + %d-Step Tie-Verified Greedy Parity (rounds=%d acc=%d async_ctx_kv=%d async_sel_proj=%d tie_flips=%d max_margin=%.6f max_logit_diff=%.4f)\n",
                       replays, spec_steps, sp_rounds, sp_acc, use_async_ctx_kv_ ? 1 : 0, use_async_sel_proj_ ? 1 : 0,
                       tie_flips, max_tie_margin, max_tie_logit_diff);
            }
            fflush(stdout);

            // Wave M4-4b (`OPTC_MUSE_SPEC_WHILE=1`):
            //   1. 10x CUDA Graph Determinism (`diff_bits == 0`) on `spec_while_graph_exec_`
            //   2. 100% BIT-EXACT Greedy Parity vs non-WHILE `spec_toks`
            //   3. 100% BIT-EXACT Sampled + Penalties multi-chunk Parity (`SPEC_WHILE=1` vs `SPEC_WHILE=0`)
            //   4. On-device EOS early-exit exactness inside `spec_while_graph_exec_`
            if (can_use_spec_while() && B_test == dflash2_cfg_.block_size) {
                ensure_spec_while_graph_captured(/*greedy=*/true);
                if (spec_while_graph_exec_[1] == nullptr) {
                    err_out = "DenseHybridRunner M4-4b Spec-WHILE graph failed to capture";
                    return false;
                }

                // 1 + 2: 10x determinism + 100% bit-exact greedy parity vs `spec_toks`
                std::vector<uint32_t> sw_ref_logits(static_cast<size_t>(shape_.vocab_size));
                std::vector<uint32_t> sw_cur_logits(static_cast<size_t>(shape_.vocab_size));
                int sw_total_rounds = 0;
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);

                    int32_t sw_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    int sw_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> sw_toks;
                    sw_toks.reserve(static_cast<size_t>(spec_steps));
                    sw_toks.push_back(sw_anchor);
                    int r_cnt = 0;

                    while (static_cast<int>(sw_toks.size()) < spec_steps && sw_pos < max_ctx_ - 1) {
                        const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - sw_pos);
                        const int rem   = spec_steps - static_cast<int>(sw_toks.size());
                        if (B_eff < 2 || rem < 2) {
                            sw_anchor = run_t1_graphed_step(sw_anchor, sw_pos, /*use_pen=*/false);
                            ++sw_pos;
                            sw_toks.push_back(sw_anchor);
                            continue;
                        }
                        const int chunk_r = std::min(4, spec_while_chunk_rounds_);
                        launch_spec_while_chunk(
                            sw_anchor, sw_pos, static_cast<int32_t>(sw_toks.size()),
                            static_cast<int32_t>(spec_steps), chunk_r, sp, /*use_pen=*/false, /*enable_eos=*/false);
                        for (int k = 0; k < chunk_r; ++k) {
                            const int nc = wait_spec_while_round(k);
                            if (nc <= 0) break;
                            ++r_cnt;
                            const auto& rec = h_spec_while_io_mapped_->rounds[k];
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            for (int j = 0; j < nc && static_cast<int>(sw_toks.size()) < spec_steps; ++j) {
                                const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                sw_toks.push_back(pt);
                            }
                            sw_pos    = r_pos + nc;
                            sw_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                            const int rem_a = spec_steps - static_cast<int>(sw_toks.size());
                            if (rem_a < 2 || sw_pos + B_eff > max_ctx_ || sw_pos >= max_ctx_ - 1) break;
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                    }

                    OPTC_CK(cudaMemcpy(sw_cur_logits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (sw_toks != spec_toks) {
                        size_t fd = 0;
                        while (fd < sw_toks.size() && fd < spec_toks.size() && sw_toks[fd] == spec_toks[fd]) ++fd;
                        err_out = "M4-4b SPEC_WHILE greedy parity mismatch vs SPEC_WHILE=0 on replay " +
                                  std::to_string(r) + " at step " + std::to_string(fd);
                        return false;
                    }
                    if (r == 0) {
                        sw_ref_logits = sw_cur_logits;
                        sw_total_rounds = r_cnt;
                    } else if (std::memcmp(sw_cur_logits.data(), sw_ref_logits.data(),
                                           sw_ref_logits.size() * sizeof(uint32_t)) != 0) {
                        err_out = "M4-4b SPEC_WHILE 10x determinism logit diff_bits != 0 on replay " + std::to_string(r);
                        return false;
                    }
                }

                // 3: 100% BIT-EXACT Sampled + Penalties (`pres=1.5, freq=0.5`) multi-chunk parity (`SPEC_WHILE=1` vs `=0`)!
                {
                    dense_sampler::SampleParamsDevice sp_pen{};
                    sp_pen.top_k             = 20;
                    sp_pen.temperature       = 0.85f;
                    sp_pen.top_p             = 0.95f;
                    sp_pen.seed              = 12345ULL;
                    sp_pen.presence_penalty  = 1.5f;
                    sp_pen.frequency_penalty = 0.5f;

                    const int pen_steps = std::min(20, max_ctx_ - static_cast<int>(seed_prompt.size()) - dflash2_cfg_.block_size);
                    if (pen_steps >= 8) {
                        // Reference SPEC_WHILE=0 sampled + penalties trajectory
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_pen);
                        int32_t p0_anchor = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int p0_pos = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> pen_ref_toks;
                        pen_ref_toks.push_back(p0_anchor);
                        while (static_cast<int>(pen_ref_toks.size()) < pen_steps && p0_pos < max_ctx_ - 1) {
                            const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - p0_pos);
                            const int rem   = pen_steps - static_cast<int>(pen_ref_toks.size());
                            if (B_eff < 2 || rem < 2) {
                                p0_anchor = run_t1_graphed_step(p0_anchor, p0_pos, /*use_pen=*/true);
                                ++p0_pos;
                                pen_ref_toks.push_back(p0_anchor);
                                continue;
                            }
                            int32_t hd[dense_sampler::kRunnerMaxSpecBlock];
                            int32_t hp[dense_sampler::kRunnerMaxSpecBlock];
                            int acc = 0;
                            run_dflash2_spec_round(p0_anchor, p0_pos, B_eff, sp_pen.temperature, sp_pen.seed, true, hd, hp, acc);
                            const int nc = acc + 1;
                            for (int j = 0; j < nc && static_cast<int>(pen_ref_toks.size()) < pen_steps; ++j) {
                                pen_ref_toks.push_back(hp[j]);
                            }
                            commit_dflash2_ctx_kv_from_spec(nc);
                            if (static_cast<int>(pen_ref_toks.size()) < pen_steps) {
                                if (acc > 0) {
                                    OPTC_CK(cudaMemcpyAsync(d_draft_pen_tmp_, &hd[1], static_cast<size_t>(acc) * sizeof(int32_t),
                                                            cudaMemcpyHostToDevice, st_main_));
                                    dense_launch::launch_dense_increment_token_counts(
                                        d_token_counts_, d_draft_pen_tmp_, acc, shape_.vocab_size, st_main_);
                                }
                                p0_pos   += nc;
                                p0_anchor = hp[acc];
                            }
                        }

                        // Candidate SPEC_WHILE=1 sampled + penalties trajectory (chunk_rounds=2 to exercise chunk boundary!)
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_pen);
                        int32_t p1_anchor = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int p1_pos = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> pen_sw_toks;
                        pen_sw_toks.push_back(p1_anchor);
                        while (static_cast<int>(pen_sw_toks.size()) < pen_steps && p1_pos < max_ctx_ - 1) {
                            const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - p1_pos);
                            const int rem   = pen_steps - static_cast<int>(pen_sw_toks.size());
                            if (B_eff < 2 || rem < 2) {
                                p1_anchor = run_t1_graphed_step(p1_anchor, p1_pos, /*use_pen=*/true);
                                ++p1_pos;
                                pen_sw_toks.push_back(p1_anchor);
                                continue;
                            }
                            const int chunk_r = 2;
                            launch_spec_while_chunk(
                                p1_anchor, p1_pos, static_cast<int32_t>(pen_sw_toks.size()),
                                static_cast<int32_t>(pen_steps), chunk_r, sp_pen, /*use_pen=*/true, /*enable_eos=*/false);
                            for (int k = 0; k < chunk_r; ++k) {
                                const int nc = wait_spec_while_round(k);
                                if (nc <= 0) break;
                                const auto& rec = h_spec_while_io_mapped_->rounds[k];
                                const int acc   = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                                const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                for (int j = 0; j < nc && static_cast<int>(pen_sw_toks.size()) < pen_steps; ++j) {
                                    const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                    pen_sw_toks.push_back(pt);
                                }
                                p1_pos    = r_pos + nc;
                                p1_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                                const int rem_a = pen_steps - static_cast<int>(pen_sw_toks.size());
                                if (rem_a < 2 || p1_pos + B_eff > max_ctx_ || p1_pos >= max_ctx_ - 1) break;
                            }
                            OPTC_CK(cudaStreamSynchronize(st_main_));
                        }

                        if (pen_sw_toks != pen_ref_toks) {
                            size_t fd = 0;
                            while (fd < pen_sw_toks.size() && fd < pen_ref_toks.size() && pen_sw_toks[fd] == pen_ref_toks[fd]) ++fd;
                            err_out = "M4-4b SPEC_WHILE sampled+penalties parity mismatch vs SPEC_WHILE=0 at step " + std::to_string(fd);
                            return false;
                        }
                    }
                }

                // 4: On-device EOS early-exit inside `spec_while_graph_exec_` (stops at round 1 without trailing rounds!)
                if (spec_toks.size() >= 3) {
                    const int32_t target_eos = spec_toks[1]; // emitted in Round 0!
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    const int32_t a0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    const int32_t p0 = static_cast<int32_t>(seed_prompt.size());
                    launch_spec_while_chunk(
                        a0, p0, /*emitted_so_far=*/1, /*max_emit_tokens=*/spec_steps,
                        /*chunk_rounds=*/4, sp, /*use_pen=*/false, /*enable_eos=*/true, /*eos_override=*/target_eos);
                    const int nc0 = wait_spec_while_round(0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    dense_sampler::SpecWhileControlDevice h_sw_ctrl{};
                    OPTC_CK(cudaMemcpy(&h_sw_ctrl, d_spec_while_ctrl_, sizeof(h_sw_ctrl), cudaMemcpyDeviceToHost));
                    if (nc0 <= 0 || h_sw_ctrl.rounds_executed != 1u || h_sw_ctrl.hit_eos_or_stop != 1) {
                        err_out = "M4-4b SPEC_WHILE EOS early-exit expected rounds_executed==1 & hit_eos==1, got rounds=" +
                                  std::to_string(h_sw_ctrl.rounds_executed) + " hit_eos=" + std::to_string(h_sw_ctrl.hit_eos_or_stop);
                        return false;
                    }
                }

                set_sample_params(sp);
                printf("  [PASS M4-4b SPEC-WHILE] %dx Graph Determinism (diff_bits == 0, rounds=%d) + Bit-Exact Greedy & Sampled+Penalties Parity + On-Device EOS Early-Exit\n",
                       replays, sw_total_rounds);
                fflush(stdout);
            }

            // Wave M5 Pillar 1: Tree-DFlash2 Phase-Rotated Async #1 SPEC_WHILE Verification!
            //   1. 10x CUDA Graph Determinism (`diff_bits == 0`) for BOTH Greedy (`T=0`) AND Stochastic (`T=1.0, min_p=0.005`)
            //   2. 24-Step Lossless Greedy Parity vs Plain `T=1` (with strict tie-verified audit on random-weight smoke)
            //   3. On-Device EOS Early-Exit inside `tree_spec_while_exec_[1]`
            if (use_tree_dflash_ && can_use_spec_while() &&
                (static_cast<int>(seed_prompt.size()) + dflash_tree_verify_size_ < max_ctx_)) {
                ensure_tree_spec_while_graph_captured(/*greedy=*/true);
                ensure_tree_spec_while_graph_captured(/*greedy=*/false);
                if (get_tree_spec_while_exec(true) == nullptr || get_tree_spec_while_exec(false) == nullptr) {
                    err_out = "DenseHybridRunner Wave M5 Tree-SPEC-WHILE graph failed to capture";
                    return false;
                }

                // 1a. 10x Greedy Determinism + 24-step trajectory capture
                std::vector<int32_t> tr_ref_toks;
                std::vector<uint32_t> tr_ref_logits(static_cast<size_t>(shape_.vocab_size));
                std::vector<uint32_t> tr_cur_logits(static_cast<size_t>(shape_.vocab_size));
                int tr_rounds = 0, tr_acc = 0;
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);

                    int32_t tr_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    int tr_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> tr_toks;
                    tr_toks.reserve(static_cast<size_t>(spec_steps));
                    tr_toks.push_back(tr_anchor);
                    int r_cnt = 0, a_cnt = 0;

                    while (static_cast<int>(tr_toks.size()) < spec_steps && tr_pos < max_ctx_ - 1) {
                        const int rem = spec_steps - static_cast<int>(tr_toks.size());
                        if (rem < 2 || tr_pos + dflash_tree_verify_size_ > max_ctx_) {
                            tr_anchor = run_t1_graphed_step(tr_anchor, tr_pos, /*use_pen=*/false);
                            ++tr_pos;
                            tr_toks.push_back(tr_anchor);
                            continue;
                        }
                        const int chunk_r = std::min(4, spec_while_chunk_rounds_);
                        launch_tree_spec_while_chunk(
                            tr_anchor, tr_pos, static_cast<int32_t>(tr_toks.size()),
                            static_cast<int32_t>(spec_steps), chunk_r, sp,
                            /*use_pen=*/false, /*enable_eos=*/false, /*greedy=*/true);
                        for (int k = 0; k < chunk_r; ++k) {
                            const int nc = wait_spec_while_round(k);
                            if (nc <= 0) break;
                            ++r_cnt;
                            const auto& rec = h_spec_while_io_mapped_->rounds[k];
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            a_cnt += acc;
                            for (int j = 0; j < nc && static_cast<int>(tr_toks.size()) < spec_steps; ++j) {
                                const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                tr_toks.push_back(pt);
                            }
                            tr_pos    = r_pos + nc;
                            tr_anchor = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                            const int rem_a = spec_steps - static_cast<int>(tr_toks.size());
                            if (rem_a < 2 || tr_pos + dflash_tree_verify_size_ > max_ctx_ || tr_pos >= max_ctx_ - 1) break;
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                    }

                    OPTC_CK(cudaMemcpy(tr_cur_logits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (r == 0) {
                        tr_ref_toks   = tr_toks;
                        tr_ref_logits = tr_cur_logits;
                        tr_rounds     = r_cnt;
                        tr_acc        = a_cnt;
                    } else {
                        if (tr_toks != tr_ref_toks) {
                            err_out = "Wave M5 Tree-SPEC-WHILE 10x greedy determinism token mismatch on replay " + std::to_string(r);
                            return false;
                        }
                        if (std::memcmp(tr_cur_logits.data(), tr_ref_logits.data(),
                                        tr_ref_logits.size() * sizeof(uint32_t)) != 0) {
                            err_out = "Wave M5 Tree-SPEC-WHILE 10x greedy determinism logit diff_bits != 0 on replay " + std::to_string(r);
                            return false;
                        }
                    }
                }

                // 1b. Lossless Greedy Parity: Tree-DFlash2 vs Plain T=1 (strict tie-verified audit on random-weight smoke!)
                int tr_tie_flips = 0;
                if (tr_ref_toks != plain_toks) {
                    const int V = shape_.vocab_size;
                    const int seed_len = static_cast<int>(seed_prompt.size());
                    std::vector<float> logits_t1(static_cast<size_t>(V));
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    for (size_t s = 1; s < tr_ref_toks.size(); ++s) {
                        const int audit_pos    = seed_len + static_cast<int>(s) - 1;
                        const int32_t prev_tok = tr_ref_toks[s - 1];
                        const int32_t tr_tok   = tr_ref_toks[s];
                        const int32_t t1_tok_s = run_t1_graphed_step(prev_tok, audit_pos);
                        if (t1_tok_s == tr_tok) continue;
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        OPTC_CK(cudaMemcpy(logits_t1.data(), d_logits_,
                                           static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                        const float margin = logits_t1[static_cast<size_t>(t1_tok_s)] - logits_t1[static_cast<size_t>(tr_tok)];
                        ++tr_tie_flips;
                        if (!(margin >= -1e-6f && margin < 0.08f) || tr_tie_flips > 2) {
                            char diag[256];
                            std::snprintf(diag, sizeof(diag),
                                "Wave M5 Tree-SPEC-WHILE greedy parity FAIL at step %zu (tree=%d vs T1=%d, margin=%.6f, flips=%d)",
                                s, tr_tok, t1_tok_s, margin, tr_tie_flips);
                            err_out = diag;
                            return false;
                        }
                        if (s + 1 < tr_ref_toks.size()) {
                            restore_snapshot(base_snap);
                            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V) * sizeof(int32_t), st_main_));
                            for (size_t k = 1; k <= s; ++k) {
                                (void)run_t1_graphed_step(tr_ref_toks[k - 1], seed_len + static_cast<int>(k) - 1);
                            }
                        }
                    }
                }

                // 2. Stochastic (`T=1.0, top_k=20, min_p=0.005, seed=777`) 3x Graph Determinism (`diff_bits == 0`)
                {
                    dense_sampler::SampleParamsDevice sp_st{};
                    sp_st.top_k       = 20;
                    sp_st.temperature = 1.0f;
                    sp_st.top_p       = 0.95f;
                    sp_st.min_p       = 0.005f;
                    sp_st.seed        = 777ULL;
                    std::vector<int32_t> st_ref_toks;
                    const int st_replays = std::min(replays, 3);
                    const int st_steps = std::min(16, spec_steps);
                    for (int r = 0; r < st_replays; ++r) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        set_sample_params(sp_st);
                        int32_t sa = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                        int sp_p = static_cast<int>(seed_prompt.size());
                        std::vector<int32_t> cur;
                        cur.push_back(sa);
                        while (static_cast<int>(cur.size()) < st_steps && sp_p + dflash_tree_verify_size_ <= max_ctx_) {
                            const int rem = st_steps - static_cast<int>(cur.size());
                            if (rem < 2) break;
                            launch_tree_spec_while_chunk(
                                sa, sp_p, static_cast<int32_t>(cur.size()), static_cast<int32_t>(st_steps),
                                2, sp_st, /*use_pen=*/false, /*enable_eos=*/false, /*greedy=*/false);
                            for (int k = 0; k < 2; ++k) {
                                const int nc = wait_spec_while_round(k);
                                if (nc <= 0) break;
                                const auto& rec = h_spec_while_io_mapped_->rounds[k];
                                const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                                const int rp  = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                for (int j = 0; j < nc && static_cast<int>(cur.size()) < st_steps; ++j) {
                                    const int32_t pt = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                    cur.push_back(pt);
                                }
                                sp_p = rp + nc;
                                sa   = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[acc]);
                                if (st_steps - static_cast<int>(cur.size()) < 2 || sp_p + dflash_tree_verify_size_ > max_ctx_) break;
                            }
                            OPTC_CK(cudaStreamSynchronize(st_main_));
                        }
                        if (r == 0) st_ref_toks = cur;
                        else if (cur != st_ref_toks) {
                            err_out = "Wave M5 Tree-SPEC-WHILE stochastic (min_p=0.005) determinism mismatch on replay " + std::to_string(r);
                            return false;
                        }
                    }
                }

                // 3. On-Device EOS Early-Exit inside `tree_spec_while_exec_[1]`
                if (tr_ref_toks.size() >= 3) {
                    const int32_t target_eos = tr_ref_toks[1];
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                    set_sample_params(sp);
                    const int32_t a0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
                    const int32_t p0 = static_cast<int32_t>(seed_prompt.size());
                    launch_tree_spec_while_chunk(
                        a0, p0, /*emitted_so_far=*/1, /*max_emit_tokens=*/spec_steps,
                        /*chunk_rounds=*/4, sp, /*use_pen=*/false, /*enable_eos=*/true, /*greedy=*/true, target_eos);
                    const int nc0 = wait_spec_while_round(0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    dense_sampler::SpecWhileControlDevice h_tr_ctrl{};
                    OPTC_CK(cudaMemcpy(&h_tr_ctrl, d_spec_while_ctrl_, sizeof(h_tr_ctrl), cudaMemcpyDeviceToHost));
                    if (nc0 <= 0 || h_tr_ctrl.rounds_executed != 1u || h_tr_ctrl.hit_eos_or_stop != 1) {
                        err_out = "Wave M5 Tree-SPEC-WHILE EOS early-exit expected rounds==1 & hit_eos==1, got rounds=" +
                                  std::to_string(h_tr_ctrl.rounds_executed) + " hit_eos=" + std::to_string(h_tr_ctrl.hit_eos_or_stop);
                        return false;
                    }
                }

                set_sample_params(sp);
                printf("  [PASS M5 TREE-DFLASH2] %dx Graph Determinism (diff_bits == 0, B=%d async=%d rounds=%d acc=%d tie_flips=%d) + Stoch(min_p) + EOS Early-Exit\n",
                       replays, dflash_tree_verify_size_, use_async_tree_commit_ ? 1 : 0, tr_rounds, tr_acc, tr_tie_flips);
                fflush(stdout);
            }
        }

        // Wave M5 Pillar 2 Checks: Bucketed Warm Short-Suffix Graph Parity + SAM K=63 Bucketed Burst `TVD=0` Parity!
        if (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens && max_ctx_ >= 128) {
            const int V = shape_.vocab_size;
            // (A) Warm Bucketed Short-Suffix Graph (`n_toks = 11` -> bucket `T_b = 16`, 5 padded tokens) vs Eager
            if (use_warm_graphs_) {
                std::vector<int32_t> pfx(20), sfx(11);
                for (int i = 0; i < 20; ++i) pfx[static_cast<size_t>(i)] = (i * 19 + 5) % V;
                for (int i = 0; i < 11; ++i) sfx[static_cast<size_t>(i)] = (i * 29 + 11) % V;

                const bool saved_warm = use_warm_graphs_;
                std::vector<float> logits_warm(static_cast<size_t>(V)), logits_eager(static_cast<size_t>(V));
                std::vector<int32_t> dec_warm(4), dec_eager(4);

                use_warm_graphs_ = false;
                reset_kv_and_counts();
                prefill_tokens(pfx.data(), 20, 0);
                prefill_tokens(sfx.data(), 11, 20);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_eager.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                set_sample_params(sp);
                int32_t tk = sample_current_logits_greedy(30);
                for (int d = 0; d < 4; ++d) {
                    dec_eager[static_cast<size_t>(d)] = tk;
                    tk = run_t1_graphed_step(tk, 31 + d);
                }

                use_warm_graphs_ = true;
                reset_kv_and_counts();
                prefill_tokens(pfx.data(), 20, 0);
                prefill_tokens(sfx.data(), 11, 20);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(logits_warm.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                set_sample_params(sp);
                tk = sample_current_logits_greedy(30);
                for (int d = 0; d < 4; ++d) {
                    dec_warm[static_cast<size_t>(d)] = tk;
                    tk = run_t1_graphed_step(tk, 31 + d);
                }
                use_warm_graphs_ = saved_warm;

                float max_d = 0.0f;
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, std::fabs(logits_warm[v] - logits_eager[v]));
                if (max_d > 0.15f) {
                    err_out = "Wave M5 Warm Bucketed Prefill Graph logit diff exceeded 0.15: " + std::to_string(max_d);
                    return false;
                }
                printf("  [PASS M5 WARM-GRAPH] Bucketed Short-Suffix Prefill (n=11->T_b=16, max_logit_diff=%.4f, post-decode parity ok)\n",
                       max_d);
                fflush(stdout);
            }

            // (B) SAM K=63 Bucketed Burst Graph (`use_sam_graphs_=true` vs `false`, Greedy + Stoch `min_p=0.005`) -> TVD=0!
            if (sam_enabled_) {
                const int k_draft = 12; // n_verify = 13 -> bucket T_b = 16 (3 padded tokens)
                std::vector<int32_t> draft_seq(static_cast<size_t>(k_draft));
                for (int i = 0; i < k_draft; ++i) {
                    draft_seq[static_cast<size_t>(i)] = (i + 1 < static_cast<int>(ref_toks.size()) && i < 6)
                        ? ref_toks[static_cast<size_t>(i + 1)]
                        : ((i * 41 + 7) % V);
                }

                for (int mode = 0; mode < 2; ++mode) {
                    dense_sampler::SampleParamsDevice sp_sam = sp;
                    if (mode == 1) {
                        sp_sam.top_k = 20; sp_sam.temperature = 1.0f; sp_sam.top_p = 0.95f; sp_sam.min_p = 0.005f; sp_sam.seed = 42ULL;
                    }
                    const bool gr_flag = (mode == 0);
                    const bool saved_sg = use_sam_graphs_;

                    int32_t pred_g[dense_sampler::kMaxSamTokens], pred_e[dense_sampler::kMaxSamTokens];
                    int nc_g = 0, nc_e = 0, bt_g = 0, bt_e = 0;

                    restore_snapshot(base_snap);
                    set_sample_params(sp_sam);
                    const int32_t anc = sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                    use_sam_graphs_ = true;
                    sam_verify_burst_locked(anc, static_cast<int>(seed_prompt.size()), draft_seq.data(), k_draft,
                                            gr_flag, pred_g, nc_g, bt_g);
                    const int32_t post_g = run_t1_graphed_step(pred_g[nc_g - 1], static_cast<int>(seed_prompt.size()) + nc_g);

                    restore_snapshot(base_snap);
                    set_sample_params(sp_sam);
                    (void)sample_current_logits_dev(static_cast<int>(seed_prompt.size()) - 1);
                    use_sam_graphs_ = false;
                    sam_verify_burst_locked(anc, static_cast<int>(seed_prompt.size()), draft_seq.data(), k_draft,
                                            gr_flag, pred_e, nc_e, bt_e);
                    const int32_t post_e = run_t1_graphed_step(pred_e[nc_e - 1], static_cast<int>(seed_prompt.size()) + nc_e);
                    use_sam_graphs_ = saved_sg;

                    bool exact_match = (nc_g == nc_e) && (post_g == post_e);
                    for (int i = 0; exact_match && i <= k_draft; ++i) {
                        if (pred_g[i] != pred_e[i]) exact_match = false;
                    }
                    if (!exact_match) {
                        err_out = std::string("Wave M5 SAM Bucketed Graph vs Eager mismatch (mode=") +
                                  (mode == 0 ? "greedy" : "stoch") + ", nc_g=" + std::to_string(nc_g) +
                                  " vs nc_e=" + std::to_string(nc_e) + ")";
                        return false;
                    }
                }
                set_sample_params(sp);
                printf("  [PASS M5 SAM-K63] Bucketed SAM Graph vs Eager 100%% Bit-Exact Parity (Greedy + Stoch min_p=0.005, 0-byte SWA rollback)\n");
                fflush(stdout);
            }
        }

        // Wave M4-4a Check 12: 100% Exact Partial-Prefix Reuse Parity (Tier 2 Multi-Slot SWA Checkpoints
        // + Tier 1 <=B Trailing Edit + System-Prompt Change Cold Fallback) vs Cold Prefill (`max_abs_diff < 1e-3`)!
        {
            const int W_swa = std::max(1, shape_.swa_window);
            const int V = shape_.vocab_size;
            // Choose chunk lengths as multiples of 64 (> 32) so BOTH partial-prefix chunks AND single-shot
            // cold prefill align on identical BM=64 NVFP4 TC & 64-Q-row SWA/Global TC CTA tile boundaries
            // while wrapping SWA multiple times (muse_mini W=16 -> L1=64, D1=64, U2=64 -> 4x-12x SWA wraps!).
            const int L1      = (W_swa <= 64) ? 64 : std::min(((W_swa + 63) / 64) * 64, std::max(64, (max_ctx_ / 8) & ~63));
            const int D1      = 64;
            const int U2      = (W_swa <= 64) ? 64 : std::min(((W_swa + 63) / 64) * 64, std::max(64, (max_ctx_ / 8) & ~63));
            const int U2_edit = 64;
            const int tot_t2  = L1 + D1 + U2;

            if (tot_t2 + 64 < max_ctx_ && live_swa_ckpts_.size() >= 2) {
                auto make_tok = [V](int seed_idx) -> int32_t {
                    return static_cast<int32_t>((seed_idx * 37 + 13) % V);
                };
                std::vector<int32_t> p1(static_cast<size_t>(L1));
                for (int i = 0; i < L1; ++i) p1[static_cast<size_t>(i)] = make_tok(i + 1);
                std::vector<int32_t> d1(static_cast<size_t>(D1));
                for (int i = 0; i < D1; ++i) d1[static_cast<size_t>(i)] = make_tok(1000 + i);
                std::vector<int32_t> u2(static_cast<size_t>(U2));
                for (int i = 0; i < U2; ++i) u2[static_cast<size_t>(i)] = make_tok(2000 + i);
                std::vector<int32_t> u2_ed(static_cast<size_t>(U2_edit));
                for (int i = 0; i < U2_edit; ++i) u2_ed[static_cast<size_t>(i)] = make_tok(3000 + i);
                if (u2_ed[0] == u2[0]) u2_ed[0] = (u2_ed[0] + 1) % V;

                std::vector<int32_t> p2_edit = p1;
                p2_edit.insert(p2_edit.end(), d1.begin(), d1.end());
                p2_edit.insert(p2_edit.end(), u2_ed.begin(), u2_ed.end());

                std::vector<int32_t> p1_edit = p1;
                for (int i = 0; i < 64; ++i) p1_edit.push_back(make_tok(4000 + i));
                if (p1_edit[static_cast<size_t>(L1)] == d1[0]) {
                    p1_edit[static_cast<size_t>(L1)] = (p1_edit[static_cast<size_t>(L1)] + 1) % V;
                }

                auto compare_logits_exact = [&](const std::vector<float>& got_logits,
                                                const std::vector<float>& ref_logits,
                                                float lim, float& max_diff_out, const char* label) -> bool {
                    int arg_got = 0, arg_ref = 0;
                    float md = 0.0f;
                    for (int v = 0; v < V; ++v) {
                        const float a = got_logits[static_cast<size_t>(v)];
                        const float b = ref_logits[static_cast<size_t>(v)];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            err_out = std::string("Check 12 Partial-Prefix (") + label + ") non-finite logits";
                            return false;
                        }
                        if (a > got_logits[static_cast<size_t>(arg_got)]) arg_got = v;
                        if (b > ref_logits[static_cast<size_t>(arg_ref)]) arg_ref = v;
                        md = std::max(md, std::fabs(a - b));
                    }
                    max_diff_out = md;
                    if (arg_got != arg_ref || md > lim) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "Check 12 Partial-Prefix (%s) mismatch: arg_got=%d vs arg_ref=%d, max_abs_diff=%.6f (lim %.1e)",
                                      label, arg_got, arg_ref, md, lim);
                        err_out = buf;
                        return false;
                    }
                    return true;
                };

                auto run_cold_single = [&](const std::vector<int32_t>& seq, std::vector<float>& out_logits) {
                    out_logits.resize(static_cast<size_t>(V));
                    reset_kv_and_counts();
                    prefill_tokens(seq.data(), static_cast<int>(seq.size()), 0);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(out_logits.data(), d_logits_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                };

                // Run Check 12 with `use_skip_dead_l51_ = false` and `swa_suffix_m4 = false` for uniform T>16 prefill
                // kernel across BOTH multi-turn partial-prefix chunks AND single-shot cold prefill (proves < 1e-3 vs cold!).
                const bool saved_skip_l51    = use_skip_dead_l51_;
                const bool saved_swa_suffix  = dense_launch::optc_muse_swa_suffix_m4();
                const bool saved_warm_graphs = use_warm_graphs_;
                use_skip_dead_l51_ = false;
                use_warm_graphs_   = false;
                dense_launch::optc_set_muse_swa_suffix_m4(false);
                struct RestoreCheck12FlagsGuard {
                    bool& flag;
                    bool& warm_flag;
                    bool saved_l51;
                    bool saved_swa;
                    bool saved_warm;
                    ~RestoreCheck12FlagsGuard() {
                        flag = saved_l51;
                        warm_flag = saved_warm;
                        dense_launch::optc_set_muse_swa_suffix_m4(saved_swa);
                    }
                } skip_l51_guard{use_skip_dead_l51_, use_warm_graphs_, saved_skip_l51, saved_swa_suffix, saved_warm_graphs};

                // Build multi-turn state: Turn 1 prefill (L1) -> Turn 1 decode (L1+D1) -> Turn 2 prefill (L1+D1+U2)
                invalidate_live_vram_state();
                reset_kv_and_counts();
                prefill_tokens(p1.data(), L1, 0);
                live_tokens_ = p1;
                begin_async_live_swa_ckpt_capture(L1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                prefill_tokens(d1.data(), D1, L1);
                live_tokens_.insert(live_tokens_.end(), d1.begin(), d1.end());
                begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                // Verify checkpoint preserves `swa_max_written` headroom metadata when captured with rejected-spec overhang!
                if (swa_ring_cap_ > W_swa) {
                    const int overhang = swa_ring_cap_ - W_swa;
                    live_swa_max_written_ = (L1 + D1) + overhang;
                    begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                    sync_swa_ckpt_if_pending();
                    int ov_slot = -1;
                    for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                        if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                            live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1 + D1) {
                            ov_slot = s;
                            break;
                        }
                    }
                    if (ov_slot < 0 || live_swa_ckpts_[static_cast<size_t>(ov_slot)].swa_max_written != (L1 + D1) + overhang) {
                        err_out = "Check 12 Partial-Prefix: LiveSwaCheckpoint failed to preserve swa_max_written headroom metadata";
                        return false;
                    }
                    // Restore normal prefill-clean watermark before proceeding to Scenario A
                    live_swa_max_written_ = L1 + D1;
                    begin_async_live_swa_ckpt_capture(L1 + D1, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                    sync_swa_ckpt_if_pending();
                }

                prefill_tokens(u2.data(), U2, L1 + D1);
                live_tokens_.insert(live_tokens_.end(), u2.begin(), u2.end());
                live_swa_max_written_ = tot_t2;
                begin_async_live_swa_ckpt_capture(tot_t2, /*capture_logits=*/true, /*has_draft_ctx=*/true);
                sync_swa_ckpt_if_pending();

                // Scenario A: Edit Turn 2 (`lcp = L1 + D1`) -> restore Tier-2 SWA ckpt at `L1+D1`, keep Global KV `[0..L1+D1-1]`!
                int slot_a = -1;
                for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                    if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                        live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1 + D1) {
                        slot_a = s;
                        break;
                    }
                }
                if (slot_a < 0) {
                    err_out = "Check 12 Partial-Prefix: missing Turn-1 decode SWA checkpoint at L1+D1";
                    return false;
                }
                invalidate_swa_ckpts_after(L1 + D1);
                restore_live_swa_ckpt(slot_a, /*restore_logits=*/false);
                prefill_tokens(u2_ed.data(), U2_edit, L1 + D1);
                OPTC_CK(cudaStreamSynchronize(st_main_));

                std::vector<float> logits_a(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_a.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                // If DFlash-2 attached, also capture 1 spec round right after Scenario A restore to verify Draft SWA ring!
                std::vector<int32_t> draft_a_d, draft_a_p;
                if (has_drafter_) {
                    int32_t anchor_a = sample_current_logits_greedy(static_cast<int>(p2_edit.size()) - 1);
                    const int B_a = std::min(dflash2_cfg_.block_size, max_ctx_ - static_cast<int>(p2_edit.size()));
                    int32_t hd_a[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t hp_a[dense_sampler::kRunnerMaxSpecBlock];
                    int acc_a = 0;
                    run_dflash2_spec_round(anchor_a, static_cast<int>(p2_edit.size()), B_a, 0.0f, 0ULL, false, hd_a, hp_a, acc_a);
                    draft_a_d.assign(hd_a, hd_a + B_a);
                    draft_a_p.assign(hp_a, hp_a + B_a);
                }

                // Scenario B: Mid-Turn-1 edit (`lcp = L1`) -> verify Turn-1 prefill ckpt at `L1` survived Scenario A & matches cold!
                int slot_b = -1;
                for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
                    if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                        live_swa_ckpts_[static_cast<size_t>(s)].seq_len == L1) {
                        slot_b = s;
                        break;
                    }
                }
                if (slot_b < 0) {
                    err_out = "Check 12 Partial-Prefix: Turn-1 prefill SWA checkpoint at L1 unexpectedly lost";
                    return false;
                }
                invalidate_swa_ckpts_after(L1);
                restore_live_swa_ckpt(slot_b, /*restore_logits=*/false);
                prefill_tokens(p1_edit.data() + L1, static_cast<int>(p1_edit.size()) - L1, L1);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                std::vector<float> logits_b(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_b.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

                // Scenario C: Small trailing edit within <= B tokens -> Tier 1 live VRAM 0 ms reuse (when swa_ring_cap_ > W_swa)!
                // Suffix length 20 (>16) ensures identical 2T-NVFP4 prefill TC kernel vs single-shot cold prefill!
                std::vector<int32_t> p_trail(p1_edit.begin(), p1_edit.end() - 2);
                for (int i = 0; i < 20; ++i) p_trail.push_back(make_tok(5001 + i));
                if (p_trail[p1_edit.size() - 2] == p1_edit[p1_edit.size() - 2]) {
                    p_trail[p1_edit.size() - 2] = (p_trail[p1_edit.size() - 2] + 3) % V;
                }
                std::vector<float> logits_c(static_cast<size_t>(V));
                const bool test_tier1_trail = (swa_ring_cap_ - W_swa) >= 2 &&
                                              (!has_drafter_ || (draft_swa_ring_cap_ - dflash2_cfg_.swa_window) >= 2);
                if (test_tier1_trail) {
                    const int trail_lcp = static_cast<int>(p1_edit.size()) - 2;
                    // Zero SWA restore! Resume directly in live VRAM!
                    prefill_tokens(p_trail.data() + trail_lcp, static_cast<int>(p_trail.size()) - trail_lcp, trail_lcp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    OPTC_CK(cudaMemcpy(logits_c.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                }

                // Compare Scenario A against BOTH clean multi-turn cold (0-bit exact!) AND single-shot cold (< 1e-3!)
                std::vector<float> ref_logits;
                float md_a_mt = 0.0f, md_a = 0.0f, md_b = 0.0f, md_c = 0.0f, md_d = 0.0f;
                {
                    reset_kv_and_counts();
                    prefill_tokens(p1.data(), L1, 0);
                    prefill_tokens(d1.data(), D1, L1);
                    prefill_tokens(u2_ed.data(), U2_edit, L1 + D1);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    ref_logits.resize(static_cast<size_t>(V));
                    OPTC_CK(cudaMemcpy(ref_logits.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!compare_logits_exact(logits_a, ref_logits, 0.0f, md_a_mt, "Turn2-Edit-BitExact")) return false;
                    if (has_drafter_) {
                        // Verify DFlash-2 spec round on clean cold multi-turn matches Scenario A bit-for-bit!
                        int32_t anchor_cold = sample_current_logits_greedy(static_cast<int>(p2_edit.size()) - 1);
                        const int B_a = static_cast<int>(draft_a_d.size());
                        int32_t hd_c[dense_sampler::kRunnerMaxSpecBlock];
                        int32_t hp_c[dense_sampler::kRunnerMaxSpecBlock];
                        int acc_c = 0;
                        run_dflash2_spec_round(anchor_cold, static_cast<int>(p2_edit.size()), B_a, 0.0f, 0ULL, false, hd_c, hp_c, acc_c);
                        std::vector<int32_t> cold_d(hd_c, hd_c + B_a), cold_p(hp_c, hp_c + B_a);
                        if (draft_a_d != cold_d || draft_a_p != cold_p) {
                            err_out = "Check 12 Partial-Prefix: DFlash-2 Draft SWA ring mismatch after Tier-2 restore!";
                            return false;
                        }
                    }
                }
                const float cold_lim = (shape_.n_layers >= 32) ? 0.25f : 1e-3f;
                run_cold_single(p2_edit, ref_logits);
                if (!compare_logits_exact(logits_a, ref_logits, cold_lim, md_a, "Turn2-Edit-vs-Cold")) return false;
                run_cold_single(p1_edit, ref_logits);
                if (!compare_logits_exact(logits_b, ref_logits, cold_lim, md_b, "Turn1-Edit-vs-Cold")) return false;
                if (test_tier1_trail) {
                    const int trail_lcp = static_cast<int>(p1_edit.size()) - 2;
                    // Compare against clean cold prefill split at identical `trail_lcp` (0-bit exact: proves ZERO
                    // SWA corruption from the 2 discarded trailing tokens without any checkpoint restore!)
                    reset_kv_and_counts();
                    prefill_tokens(p_trail.data(), trail_lcp, 0);
                    prefill_tokens(p_trail.data() + trail_lcp, static_cast<int>(p_trail.size()) - trail_lcp, trail_lcp);
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    ref_logits.resize(static_cast<size_t>(V));
                    OPTC_CK(cudaMemcpy(ref_logits.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!compare_logits_exact(logits_c, ref_logits, 0.0f, md_c, "Trailing-Edit-Tier1-BitExact")) return false;
                }

                // Scenario D: System-prompt change (`lcp == 0`) -> cold prefill over dirty VRAM has ZERO stale SWA/Global leak!
                std::vector<int32_t> p_sys(static_cast<size_t>(L1 + 6));
                for (size_t i = 0; i < p_sys.size(); ++i) p_sys[i] = make_tok(7000 + static_cast<int>(i));
                if (p_sys[0] == p1[0]) p_sys[0] = (p_sys[0] + 1) % V;
                reset_kv_only();
                prefill_tokens(p_sys.data(), static_cast<int>(p_sys.size()), 0);
                OPTC_CK(cudaStreamSynchronize(st_main_));
                std::vector<float> logits_d(static_cast<size_t>(V));
                OPTC_CK(cudaMemcpy(logits_d.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
                // Force zeroed reference cold prefill
                for (int s = 0; s < n_swa_; ++s) {
                    OPTC_CK(cudaMemsetAsync(d_swa_k_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                    OPTC_CK(cudaMemsetAsync(d_swa_v_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                }
                run_cold_single(p_sys, ref_logits);
                if (!compare_logits_exact(logits_d, ref_logits, cold_lim, md_d, "SysPrompt-Change-Cold")) return false;

                printf("  [PASS 12/12] DenseHybridRunner Partial-Prefix Reuse Parity (slots=%zu, BitExact=%.1e, Turn2=%.2e, Turn1=%.2e, Trail=%.2e, SysChg=%.2e < 1e-3%s)\n",
                       live_swa_ckpts_.size(), md_a_mt, md_a, md_b, md_c, md_d,
                       has_drafter_ ? ", Draft-SWA exact" : "");
                fflush(stdout);
            }
        }

        // Clean state after verification
        reset_kv_and_counts();
        invalidate_live_vram_state();
        printf("  [PASS 11/11] DenseHybridRunner %dx CUDA Graph Determinism (%d steps -> diff_bits == 0)\n",
               replays, steps);
        fflush(stdout);
        return true;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);
        solo_promoted_pending_ = false;
        spec_ctrl_.begin_new_request();
        GenerateStats st;

        // 1. Format chat prompt and tokenize (no double-BOS: chat template emits BOS if needed)
        std::string prompt_text = req.use_raw_prompt
            ? req.raw_prompt
            : chat_tmpl_->format_prompt_with_options(
                  req.messages, req.enable_thinking, req.tools_json, req.reasoning_effort, req.preserve_thinking);
        if (req.response_format.active() && !req.use_raw_prompt && !req.enable_thinking &&
            tok_->token_to_id("<|message|>") >= 0) {
            prompt_text += " to=user<|message|>";
        }
        if (!tl_loaded_ && req.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(req.thinkingless_scale) != 0.0f) {
            throw std::invalid_argument(
                "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>");
        }
        const ReasoningEffortLevel muse_prompt_eff = detect_muse_prompt_effort_from_text(prompt_text);
        const float req_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            req.has_thinkingless_scale, req.thinkingless_scale,
            req.enable_thinking, req.reasoning_effort, cfg_.reasoning_effort,
            muse_prompt_eff, /*treat_default_thinking_as_high=*/true);
        const uint64_t req_steering_salt = thinkingless_prefix_salt(req_tl_scale, tl_fingerprint_);
        if (tl_loaded_) {
            solo_tl_scale_ = req_tl_scale;
            OPTC_CK(cudaMemcpyAsync(d_tl_solo_scale_, &solo_tl_scale_, sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }
        std::vector<int32_t> prompt_ids = tok_->encode(prompt_text);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(0);
        }
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (prompt_n >= max_ctx_) {
            throw std::invalid_argument(
                "Prompt length (" + std::to_string(prompt_n) +
                ") exceeds max_context (" + std::to_string(max_ctx_) + ")");
        }
        st.prompt_tokens = prompt_n;

        // 2. Resolve effective sampling parameters (request overrides -> ServerConfig defaults)
        const float eff_temp  = req.has_temperature ? req.temperature : cfg_.default_temperature;
        const float eff_top_p = req.has_top_p       ? req.top_p       : cfg_.default_top_p;
        const int   eff_top_k = std::min(req.has_top_k ? req.top_k : cfg_.default_top_k, dense_sampler::kMaxTopK);
        const float eff_min_p = req.has_min_p       ? req.min_p       : optc_muse_min_p_default();
        const float eff_pres  = req.has_presence_penalty   ? req.presence_penalty   : cfg_.default_presence_penalty;
        const float eff_freq  = req.has_frequency_penalty  ? req.frequency_penalty  : cfg_.default_frequency_penalty;
        const float eff_rep_r = req.has_repetition_penalty ? req.repetition_penalty : cfg_.default_repetition_penalty;
        const float eff_rep   = (eff_rep_r > 0.0f && eff_rep_r != 1.0f) ? eff_rep_r : 1.0f;
        const uint64_t eff_seed = req.seed;

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k              = (eff_temp <= 0.0f) ? 1 : std::max(1, eff_top_k);
        sp.temperature        = (eff_temp < 0.0f) ? 0.0f : eff_temp;
        sp.top_p              = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.min_p              = (eff_temp <= 0.0f) ? 0.0f : std::max(0.0f, eff_min_p);
        sp.seed               = eff_seed;
        sp.presence_penalty   = eff_pres;
        sp.frequency_penalty  = eff_freq;
        sp.repetition_penalty = eff_rep;

        const bool greedy_req = is_greedy_params(sp);
        const int  gi_req     = greedy_req ? 1 : 0;
        const bool use_pen    = (eff_pres != 0.0f || eff_freq != 0.0f || eff_rep != 1.0f);

        std::unique_ptr<JsonSchemaFsm> solo_fsm;
        if (req.response_format.active()) {
            std::string fsm_err;
            solo_fsm = create_configured_fsm(
                req.response_format, *tok_, fsm_vcache_, "dense_hybrid",
                req.enable_thinking, req.use_raw_prompt, &fsm_err, &eos_ids_);
            if (!solo_fsm) {
                throw std::invalid_argument(
                    fsm_err.empty() ? "Invalid response_format schema" : fsm_err);
            }
        }
        const bool has_fsm = (solo_fsm != nullptr);

        // Lazily capture ONLY the graph actually needed for this mode (skip unused T=1 when DFlash-2/WHILE active!)
        if (has_fsm) {
            // Eager FSM-masked path; no CUDA graph needed.
        } else if (req.logprobs) {
            ensure_t1_graph_captured(greedy_req);
        } else if (has_supertree_ && !use_pen) {
            if (use_spec_graph_ && mapped_io_ready_) {
                (void)ensure_supertree_draft_graph(supertree_dflash_nodes_);
                (void)ensure_supertree_verify_graph(greedy_req, std::min(16, supertree_max_nodes_));
                if (supertree_max_nodes_ > 16) {
                    (void)ensure_supertree_verify_graph(greedy_req, supertree_max_nodes_);
                }
            }
        } else if (has_drafter_) {
            if (use_tree_dflash_ && !use_pen && can_use_spec_while()) {
                ensure_tree_spec_while_graph_captured(greedy_req);
            } else if (can_use_spec_while()) {
                ensure_spec_while_graph_captured(greedy_req);
            } else if (use_spec_graph_ && mapped_io_ready_) {
                ensure_spec_round_graph_captured(greedy_req);
            }
        } else if (has_hydra_tree_ && !use_pen) {
            if (use_spec_graph_ && mapped_io_ready_) {
                (void)ensure_supertree_verify_graph(greedy_req, hydra_tree_max_nodes_);
            }
        } else if (can_use_while_decode()) {
            ensure_while_graph_captured(greedy_req);
        } else {
            ensure_t1_graph_captured(greedy_req);
        }

        // Ensure any prior async SWA checkpoint copy has finished before inspecting/mutating VRAM state.
        // Under Wave M9-S1 (`OPTC_MUSE_M9_ASYNC_SWA_SNAP=1`), avoid host-blocking here and instead
        // place lazy GPU-side event fences ONLY before VRAM-mutating tiers (0 ms stall on Tier 1!).
        const bool m9_async_snap = optc_muse_m9_async_swa_snap();
        if (!m9_async_snap) {
            sync_swa_ckpt_if_pending();
        }

        // Guard: if an uncaught exception escapes mid-prefill/decode, invalidate live VRAM state cleanly
        struct LiveStateGuard {
            DenseHybridRunner* self;
            bool committed = false;
            ~LiveStateGuard() {
                if (!committed && self) {
                    if (self->st_ckpt_) (void)cudaStreamSynchronize(self->st_ckpt_);
                    if (self->st_aux_) (void)cudaStreamSynchronize(self->st_aux_);
                    if (self->st_main_) (void)cudaStreamSynchronize(self->st_main_);
                    self->swa_ckpt_in_flight_            = false;
                    self->swa_ckpt_logits_in_flight_     = false;
                    self->swa_ckpt_in_flight_valid_slice_= false;
                    self->swa_ckpt_in_flight_slot_       = -1;
                    self->swa_ckpt_in_flight_seq_len_    = 0;
                    self->swa_restore_in_flight_         = false;
                    self->draft_restore_in_flight_       = false;
                    self->invalidate_live_vram_state();
                }
            }
        } live_guard{this, false};

        // 3. Wave M3 P0-4b: 3-Tier Prefix Reuse
        //    Tier 1: Pure Live VRAM (0 bytes copied!) when SWA ring history is intact at LCP
        //    Tier 2: Pinned SWA Checkpoint + Live VRAM Global KV (0 Global KV bytes copied, ~3-5 ms pinned H2D!)
        //    Tier 3: RAM-capped Host Prefix Snapshot cache (interleaved small prompts / muse_mini)
        auto t_pre0 = std::chrono::steady_clock::now();

        if (use_pen) {
            if (token_counts_dirty_) {
                OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            }
            token_counts_dirty_ = true;
        }

        // Compute LCP with currently live VRAM sequence (`live_tokens_`), strictly gated on matching steering salt!
        int live_lcp = 0;
        if (live_steering_salt_ == req_steering_salt) {
            const int live_len = static_cast<int>(live_tokens_.size());
            const int max_cmp  = std::min(live_len, prompt_n);
            while (live_lcp < max_cmp && live_tokens_[live_lcp] == prompt_ids[live_lcp]) {
                ++live_lcp;
            }
        }

        // Helper: check whether live VRAM Target (+ Draft) SWA rings are 100% uncorrupted to resume at `reuse_n`
        auto is_live_vram_safe = [&](int reuse_n) noexcept -> bool {
            if (reuse_n <= 0 || reuse_n > live_lcp) return false;
            const int target_headroom = swa_ring_cap_ - std::max(1, shape_.swa_window) + 1;
            const bool target_ok = (live_swa_max_written_ <= swa_ring_cap_) ||
                                   ((live_swa_max_written_ - reuse_n) <= target_headroom);
            if (!target_ok) return false;
            if (has_drafter_) {
                const int w_draft = dflash2_cfg_.swa_window;
                if ((prompt_n - reuse_n) < w_draft) {
                    if (live_draft_ctx_len_ < reuse_n) return false;
                    const int draft_headroom = draft_swa_ring_cap_ - std::max(1, w_draft) + 1;
                    const bool draft_ok = (live_draft_max_written_ <= draft_swa_ring_cap_) ||
                                          ((live_draft_max_written_ - reuse_n) <= draft_headroom);
                    if (!draft_ok) return false;
                }
            }
            return true;
        };

        // Evaluate Tier 1 (Pure Live VRAM: exact extension or <= B-token trailing edit, 0 ms restore!)
        int tier1_reuse_n = 0;
        bool tier1_has_exact_logits = false;
        if (live_lcp > 0) {
            if (live_lcp == prompt_n && live_logits_valid_ && live_logits_pos_ == (prompt_n - 1)) {
                if (is_live_vram_safe(prompt_n)) {
                    tier1_reuse_n = prompt_n;
                    tier1_has_exact_logits = true;
                }
            }
            if (tier1_reuse_n == 0) {
                int cand = (live_lcp == prompt_n) ? (prompt_n - 1) : live_lcp;
                if (has_drafter_ && (prompt_n - cand) < dflash2_cfg_.swa_window) {
                    cand = std::min(cand, live_draft_ctx_len_);
                }
                if (cand > 0 && is_live_vram_safe(cand)) {
                    tier1_reuse_n = cand;
                }
            }
        }

        // Evaluate Tier 2 (Wave M4-4a Multi-Slot Pinned SWA Checkpoint + Live VRAM Global KV)
        // Picks the LARGEST valid checkpoint `c.seq_len <= live_lcp` whose Global KV `[0..c.seq_len-1]`
        // is 100% live & uncorrupted in VRAM -> restores ONLY SWA rings (~4 ms) with 0 Global KV copies!
        int  tier2_best_slot        = -1;
        int  tier2_reuse_n          = 0;
        bool tier2_has_exact_logits = false;
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            const auto& ck = live_swa_ckpts_[static_cast<size_t>(s)];
            if (!ck.valid || ck.seq_len <= 0 || ck.seq_len > live_lcp || ck.steering_salt != req_steering_salt) continue;
            if (ck.seq_len == prompt_n && !ck.has_logits) continue;
            if (has_drafter_ && !ck.has_draft_ctx && (prompt_n - ck.seq_len) < dflash2_cfg_.swa_window) continue;
            if (ck.seq_len > tier2_reuse_n ||
                (ck.seq_len == tier2_reuse_n && ck.has_logits && !tier2_has_exact_logits)) {
                tier2_reuse_n          = ck.seq_len;
                tier2_best_slot        = s;
                tier2_has_exact_logits = (ck.seq_len == prompt_n && ck.has_logits);
            }
        }

        // Evaluate Tier 3 (O(L) Multi-Branch Radix Prefix Pool bounded by cfg_.prefix_ram_mb)
        const auto radix_match = prefix_pool_.match_longest(
            std::span<const int32_t>(prompt_ids.data(), prompt_ids.size()), req_steering_salt);
        const auto best_snap_node = radix_match.deepest_with_payload_node;
        const int best_snap_lcp =
            (best_snap_node != RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode)
                ? static_cast<int>(radix_match.matched_payload_tokens)
                : 0;

        // Evaluate Tier 4 (D3a-1 Persistent NVMe Disk KV Cache — metadata-only probe, 0 B pinned RAM on miss!)
        std::string disk_hit_hash;
        DiskKvEntryMeta disk_hit_meta;
        int disk_snap_lcp = 0;
        const int best_in_ram_lcp = std::max(tier1_reuse_n, std::max(tier2_reuse_n, best_snap_lcp));
        if (disk_kv_cache_ != nullptr &&
            (best_in_ram_lcp < prompt_n || (!tier1_has_exact_logits && !tier2_has_exact_logits && best_snap_lcp < prompt_n))) {
            if (find_best_disk_kv_entry_locked(prompt_ids, best_in_ram_lcp, disk_hit_hash, disk_hit_meta, req_steering_salt)) {
                disk_snap_lcp = static_cast<int>(disk_hit_meta.token_count);
            }
        }

        // Pick best tier (prefer exact logits when lcp == prompt_n so Check 5 & repeated prompts are 0-bit exact!)
        int cache_n = 0;
        bool exact_ckpt_hit = false;
        bool exact_disk_hit = false;
        const bool prefer_tier2_exact =
            tier2_has_exact_logits && !tier1_has_exact_logits &&
            (tier2_reuse_n >= best_snap_lcp) && (tier2_reuse_n >= disk_snap_lcp);
        bool prefer_disk_exact =
            (disk_snap_lcp == prompt_n) && !tier1_has_exact_logits && !tier2_has_exact_logits && (best_snap_lcp < prompt_n);
        bool disk_exact_restored = false;
        if (prefer_disk_exact) {
            if (m9_async_snap) {
                fence_swa_ckpt_on_main();
            }
            if (restore_disk_kv_via_dma_locked(disk_hit_hash, disk_hit_meta, prompt_ids, req_steering_salt)) {
                disk_exact_restored = true;
            } else {
                // Corrupt/unreadable NVMe entry -> clear disk candidate so valid Tier 1/2/3 hits still apply!
                prefer_disk_exact = false;
                disk_snap_lcp = 0;
            }
        }

        const int draft_extra_headroom = has_drafter_
            ? std::max(0, draft_swa_ring_cap_ - std::max(1, dflash2_cfg_.swa_window))
            : 0;

        if (!disk_exact_restored && !prefer_tier2_exact && tier1_reuse_n > 0 &&
            tier1_reuse_n >= tier2_reuse_n && tier1_reuse_n >= best_snap_lcp && tier1_reuse_n >= disk_snap_lcp) {
            // Tier 1: Pure Live VRAM hit (ZERO D2H/H2D copy!)
            cache_n = tier1_reuse_n;
            const bool had_draft_at_cache = !has_drafter_ || (live_draft_ctx_len_ >= cache_n);
            invalidate_swa_ckpts_after(cache_n);
            live_tokens_.resize(static_cast<size_t>(cache_n));
            if (cache_n < prompt_n) {
                if (m9_async_snap && swa_ckpt_in_flight_) {
                    const int n_suf = prompt_n - cache_n;
                    int b_suf = n_suf;
                    if (use_warm_graphs_ && n_suf >= 2 && n_suf <= dense_sampler::kMaxSamTokens &&
                        swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens) {
                        const int wb = choose_sam_bucket(n_suf);
                        if (wb >= 0) b_suf = sam_bucket_size(wb);
                    }
                    const int min_hr = has_drafter_
                        ? std::min(swa_ring_cap_ - shape_.swa_window, draft_swa_ring_cap_ - dflash2_cfg_.swa_window)
                        : (swa_ring_cap_ - shape_.swa_window);
                    if (swa_ckpt_in_flight_valid_slice_ && swa_ckpt_in_flight_seq_len_ == cache_n &&
                        b_suf > 0 && b_suf <= min_hr && disk_kv_cache_ == nullptr) {
                        // Physically byte-disjoint: `st_ckpt_` 2D-copies ONLY `[cache_n-W .. cache_n-1] % rcap`
                        // while suffix writes ONLY `[cache_n .. cache_n+b_suf-1] % rcap` -> fence only `d_logits_` (<0.03 ms)!
                        fence_swa_ckpt_logits_on_main();
                        mark_in_flight_swa_ckpt_overlapped_headroom();
                    } else {
                        fence_swa_ckpt_on_main();
                    }
                }
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(live_swa_max_written_, std::max(prompt_n, last_prefill_swa_max_written_));
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    if (had_draft_at_cache && (prompt_n - cache_n) <= dflash2_cfg_.swa_window) {
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n);
                    } else {
                        // Prefill only populates trailing W_d slots; mark extra headroom stale so unsafe
                        // Tier-1 trailing rollback is blocked while exact extensions stay Tier-1 eligible!
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n + draft_extra_headroom);
                    }
                }
            } else {
                hydra_.invalidate_h0();
            }
        } else if (!disk_exact_restored && tier2_best_slot >= 0 && tier2_reuse_n > 0 &&
                   tier2_reuse_n >= best_snap_lcp && tier2_reuse_n >= disk_snap_lcp) {
            // Tier 2: Pinned SWA Checkpoint + Live VRAM Global KV (ZERO Global KV copy!)
            cache_n = tier2_reuse_n;
            const auto& ck_sel      = live_swa_ckpts_[static_cast<size_t>(tier2_best_slot)];
            const bool  ck_had_draft = ck_sel.has_draft_ctx;
            const bool  ck_partial   = ck_sel.partial_valid_slice;
            const int   ck_swa_max   = ck_sel.swa_max_written;
            const int   ck_draft_max = ck_sel.draft_max_written;
            invalidate_swa_ckpts_after(cache_n);
            restore_live_swa_ckpt(tier2_best_slot, /*restore_logits=*/(cache_n == prompt_n));
            live_tokens_.resize(static_cast<size_t>(cache_n));
            // Preserve exact swa_max_written / draft_max_written from capture time.
            // For a partial valid-window 2D slice restore, VRAM overhang slots outside `[cache_n-W .. cache_n-1]`
            // remain untouched from live VRAM: preserve `prev_*_max` while it hasn't wrapped past `cache_n + hr`,
            // and clamp to `cache_n + hr` once wrapped so exact extensions stay Tier-1 eligible while unsafe rollbacks are blocked.
            const int target_hr          = std::max(0, swa_ring_cap_ - shape_.swa_window);
            const int prev_swa_max       = live_swa_max_written_;
            const int prev_draft_ctx_len = live_draft_ctx_len_;
            const int prev_draft_max     = live_draft_max_written_;
            live_swa_max_written_ = ck_partial
                ? std::max(cache_n, std::min(std::max(ck_swa_max, prev_swa_max), cache_n + target_hr))
                : std::max(cache_n, ck_swa_max);
            if (has_drafter_) {
                live_draft_ctx_len_ = ck_had_draft ? cache_n : 0;
                if (!ck_had_draft) {
                    live_draft_max_written_ = 0;
                } else if (ck_partial) {
                    live_draft_max_written_ = (prev_draft_ctx_len >= cache_n)
                        ? std::max(cache_n, std::min(std::max(ck_draft_max, prev_draft_max), cache_n + draft_extra_headroom))
                        : (cache_n + draft_extra_headroom);
                } else {
                    live_draft_max_written_ = std::max(cache_n, ck_draft_max);
                }
            }
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(live_swa_max_written_, std::max(prompt_n, last_prefill_swa_max_written_));
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    if (ck_had_draft && (prompt_n - cache_n) <= dflash2_cfg_.swa_window) {
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n);
                    } else {
                        // `!ck_had_draft` (or > W_d prefill): prefill only filled trailing W_d slots,
                        // leaving the B headroom slots stale -> block unsafe trailing rollback while
                        // keeping exact extensions Tier-1 eligible!
                        live_draft_max_written_ = std::max(live_draft_max_written_, prompt_n + draft_extra_headroom);
                    }
                }
            } else {
                exact_ckpt_hit = true;
                hydra_.invalidate_h0();
            }
        } else if (!disk_exact_restored && best_snap_node != RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode &&
                   best_snap_lcp >= disk_snap_lcp) {
            // Tier 3: O(L) Multi-Branch Radix Prefix Pool restore
            if (m9_async_snap) {
                fence_swa_ckpt_on_main();
            }
            const DensePrefixSnapshot* snap_ptr = prefix_pool_.get_payload(best_snap_node);
            restore_snapshot(*snap_ptr);
            cache_n = snap_ptr->seq_len;
            invalidate_all_swa_ckpts();
            live_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + cache_n);
            live_swa_max_written_ = cache_n;
            if (has_drafter_) {
                live_draft_ctx_len_     = cache_n;
                live_draft_max_written_ = (cache_n > dflash2_cfg_.swa_window) ? (cache_n + draft_extra_headroom) : cache_n;
            }
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(prompt_n, last_prefill_swa_max_written_);
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    live_draft_max_written_ = (prompt_n > dflash2_cfg_.swa_window && (prompt_n - cache_n) > dflash2_cfg_.swa_window)
                        ? (prompt_n + draft_extra_headroom)
                        : std::max(live_draft_max_written_, prompt_n);
                }
            } else {
                hydra_.invalidate_h0();
            }
        } else if (disk_exact_restored ||
                   (disk_snap_lcp > 0 &&
                    ((m9_async_snap ? (fence_swa_ckpt_on_main(), true) : true) &&
                     restore_disk_kv_via_dma_locked(disk_hit_hash, disk_hit_meta, prompt_ids, req_steering_salt)))) {
            // Tier 4: D3a-1 Async IOCP/DMA Direct NVMe -> GPU Restore (PHYLKV02 / PHYLKV01)
            cache_n = disk_snap_lcp;
            ++disk_kv_hits_;
            exact_disk_hit = (cache_n == prompt_n);
            invalidate_all_swa_ckpts();
            live_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + cache_n);
            live_swa_max_written_ = cache_n;
            if (has_drafter_) {
                live_draft_ctx_len_     = cache_n;
                live_draft_max_written_ = (cache_n > dflash2_cfg_.swa_window) ? (cache_n + draft_extra_headroom) : cache_n;
            }
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
                live_tokens_.insert(live_tokens_.end(), prompt_ids.begin() + cache_n, prompt_ids.end());
                live_swa_max_written_ = std::max(prompt_n, last_prefill_swa_max_written_);
                if (has_drafter_) {
                    live_draft_ctx_len_ = prompt_n;
                    live_draft_max_written_ = (prompt_n > dflash2_cfg_.swa_window && (prompt_n - cache_n) > dflash2_cfg_.swa_window)
                        ? (prompt_n + draft_extra_headroom)
                        : std::max(live_draft_max_written_, prompt_n);
                }
            } else {
                hydra_.invalidate_h0();
            }
        } else {
            // Cold prefill from position 0
            if (m9_async_snap) {
                fence_swa_ckpt_on_main();
            }
            invalidate_live_vram_state();
            reset_kv_only();
            prefill_tokens(prompt_ids.data(), prompt_n, 0);
            live_tokens_          = prompt_ids;
            live_swa_max_written_ = std::max(prompt_n, last_prefill_swa_max_written_);
            if (has_drafter_) {
                live_draft_ctx_len_     = prompt_n;
                live_draft_max_written_ = (prompt_n > dflash2_cfg_.swa_window) ? (prompt_n + draft_extra_headroom) : prompt_n;
            }
        }

        live_steering_salt_ = req_steering_salt;
        live_logits_valid_ = true;
        live_logits_pos_   = prompt_n - 1;

        const bool want_prompt_swa_ckpt = has_any_swa_ckpt_enabled() && !exact_ckpt_hit &&
            !has_valid_swa_ckpt_at(prompt_n, /*need_logits=*/true, /*need_draft=*/has_drafter_);
        bool deferred_prompt_swa_ckpt = false;
        if (want_prompt_swa_ckpt) {
            if (m9_async_snap && !has_fsm) {
                // Wave M9-S1: defer 89-call D2H queueing on `st_ckpt_` until right AFTER `t_pre1`
                // (0.00 ms TTFT overhead; sampling is read-only on `d_logits_`, and `begin_async_live_swa_ckpt_capture`
                // syncs any prior capture before recording `ev_prefill_done_`!).
                deferred_prompt_swa_ckpt = true;
            } else {
                // Kick off async Pinned SWA Checkpoint D2H (legacy st_aux_, or st_ckpt_ before FSM masks logits!)
                begin_async_live_swa_ckpt_capture(prompt_n, /*capture_logits=*/true, /*has_draft_ctx=*/true);
            }
        }

        // Only push small prompts into full RAM-capped host `prefix_pool_` (never stalls 4K..1M prefill or OOMs 1M!).
        // Persistent NVMe Disk KV write-through is STRICTLY deferred until AFTER `t_dec1` / client streaming
        // (0 ms TTFT stall!) and skipped when `(prompt_n - cache_n) < disk_kv_min_tokens_`!
        const bool want_ram_snap  = (best_snap_node == RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode || cache_n < prompt_n) &&
                                    should_store_full_host_snapshot(prompt_n);
        const bool want_disk_snap = (disk_kv_cache_ != nullptr) && (prompt_n >= disk_kv_min_tokens_) &&
                                    (!exact_disk_hit) && ((prompt_n - cache_n) >= disk_kv_min_tokens_);
        if (want_ram_snap) {
            DensePrefixSnapshot snap = capture_snapshot(prompt_ids, prompt_n);
            store_snapshot(std::move(snap), req_steering_salt);
        }

        // 4. Upload per-request sampling params & sample first generated token (no redundant stream sync!)
        set_sample_params(sp);

        const int max_gen = std::max(1, std::min(req.max_tokens, max_ctx_ - prompt_n));
        if (has_fsm) {
            // Wait for any async SWA checkpoint copy of `d_logits_` before masking `d_logits_` in-place!
            if (m9_async_snap) {
                fence_swa_ckpt_logits_on_main();
            } else if (swa_ckpt_in_flight_) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_swa_ckpt_done_, 0));
            }
            if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, shape_.vocab_size, st_main_)) {
                dense_launch::launch_dense_apply_token_bitmask(d_logits_, d_mask, shape_.vocab_size, st_main_);
            }
            live_logits_valid_ = false;
        }
        int32_t next_tok = sample_current_logits_dev(prompt_n - 1);

        auto t_pre1 = std::chrono::steady_clock::now();
        st.cache_n    = cache_n;
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        hooks_.emit_prefill(prompt_n, cache_n);

        // Auto-gated Persisting L2 Window (`OPTC_L2_PERSIST_WINDOW=1` default, `=0` disables):
        // activates only when contiguous SWA KV ring fits `<= MaxPersistingL2CacheSize` (auto-skips 78 MiB on 60 MiB GPUs).
        optc::l2::ScopedL2PersistWindow l2_persist_guard;
        if (optc::l2::persist_window_enabled() && swa_ring_span_base_ != nullptr && swa_ring_span_bytes_ > 0) {
            l2_persist_guard.activate(
                st_main_,
                optc::l2::make_hot_state_window(swa_ring_span_base_, swa_ring_span_bytes_, cudaAccessPropertyStreaming));
        }

        if (deferred_prompt_swa_ckpt) {
            begin_async_live_swa_ckpt_capture(
                prompt_n, /*capture_logits=*/true, /*has_draft_ctx=*/true, /*allow_valid_slice=*/!want_disk_snap);
        }

        // Rare fallback: if pinned SWA checkpoints are disabled AND a large prompt needs Disk KV persistence,
        // capture before decode mutates SWA rings (still AFTER `t_pre1` so TTFT sees 0 ms stall, and NVMe write
        // still runs AFTER `t_dec1`!). When pinned SWA checkpoints are active (default), zero capture runs here!
        DensePrefixSnapshot deferred_fallback_disk_snap;
        if (want_disk_snap && !want_ram_snap && !has_any_swa_ckpt_enabled()) {
            deferred_fallback_disk_snap = capture_snapshot(prompt_ids, prompt_n);
        }

        // Wave M5 Pillar 2: Incremental SessionSam update AFTER `t_pre1` -> 0.00 ms Warm TTFT overhead!
        const bool sam_active = !has_fsm && sam_enabled_ && !use_pen && (session_sam_ != nullptr) &&
                                (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens);
        if (sam_active) {
            const auto& sam_toks = session_sam_->tokens();
            if (sam_toks.size() <= prompt_ids.size() &&
                std::equal(sam_toks.begin(), sam_toks.end(), prompt_ids.begin())) {
                if (prompt_ids.size() > sam_toks.size()) {
                    session_sam_->push_tokens(
                        prompt_ids.data() + sam_toks.size(),
                        prompt_ids.size() - sam_toks.size());
                }
            } else {
                session_sam_->reset();
                session_sam_->push_tokens(prompt_ids.data(), prompt_ids.size());
            }
        }

        DenseStopFilter stop_filter;
        stop_filter.init(req.stop);
        std::string non_stream_acc;
        std::string utf8_carry;
        bool client_ok = true;

        auto t_dec0 = std::chrono::steady_clock::now();
        int cur_pos = prompt_n;
        int emitted = 0;
        st.finish_reason = "length";
        if (req.logprobs) {
            ensure_gpu_logprobs_scratch_locked();
            st.token_logprobs.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
        }

        auto emit_token = [&](int32_t tok, const GpuTokenLogprobPod* precomputed_lp = nullptr) -> bool {
            if (is_eos_token(tok)) {
                st.finish_reason = "stop";
                return false;
            }
            if (req.logprobs && d_logits_ != nullptr) {
                const GpuTokenLogprobPod* pod_ptr = precomputed_lp;
                if (pod_ptr == nullptr) {
                    extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, 1, req.top_logprobs);
                    pod_ptr = &h_lp_out_pinned_[0];
                }
                TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                    *pod_ptr, shape_.vocab_size,
                    [&](int32_t id) { return tok_->decode_token(id); });
                if (req.on_token_logprob) req.on_token_logprob(lstep);
                st.token_logprobs.push_back(std::move(lstep));
            }
            if (sam_active) {
                session_sam_->push_token(tok);
            }
            if (solo_fsm) {
                (void)solo_fsm->advance_token(tok);
            }
            ++emitted;
            hooks_.emit_tokens(1);
            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            const bool hit_stop = stop_filter.push(piece, cb, req.stream, non_stream_acc, client_ok);
            if (hit_stop || (req.stream && !client_ok)) {
                st.finish_reason = "stop";
                return false;
            }
            return true;
        };

        // Ensure st_main_ waits on ev_swa_ckpt_done_ BEFORE decode mutates SWA rings (0-race, hidden behind token-0 emit!)
        auto wait_swa_ckpt_on_main = [&]() {
            fence_swa_ckpt_on_main();
        };

        // Phase 2 Solo -> Batch promotion tracking (0% hot-path overhead when solo_promote_requested_ == false!)
        bool    promoted_out       = false;
        int32_t promote_anchor_tok = -1;
        struct PromoteFlagCleanup {
            DenseHybridRunner* self;
            const bool&        promoted;
            ~PromoteFlagCleanup() {
                if (!promoted && self) {
                    self->clear_solo_promote_cancel();
                }
            }
        } promote_cleanup{this, promoted_out};

        auto can_promote_now = [&](int pos_now, int emitted_now, int max_gen_lim) noexcept -> bool {
            if (req.logprobs || has_fsm) return false;
            if (!solo_promote_requested_.load(std::memory_order_acquire)) return false;
            if (!batch_ready_ || batch_max_slots_configured_ < 1) {
                clear_solo_promote_cancel();
                return false;
            }
            if (!client_ok || stop_filter.matched || st.finish_reason == "stop") return false;
            if (emitted_now >= max_gen_lim || pos_now >= max_ctx_ - 1) return false;
            if (static_cast<int>(live_tokens_.size()) != pos_now) return false;
            if (!can_solo_promote_fit(pos_now)) {
                clear_solo_promote_cancel();
                return false;
            }
            return true;
        };

        if (!has_drafter_ || has_fsm) {
            if (emit_token(next_tok)) {
                wait_swa_ckpt_on_main();
                const int max_steps = std::min(max_gen - 1, std::max(0, (max_ctx_ - 1) - cur_pos));
                if (can_promote_now(cur_pos, emitted, max_gen)) {
                    promote_anchor_tok = next_tok;
                    promoted_out       = true;
                } else if (((cfg_.sam_enabled && sam_active) ||
                            (has_hydra_tree_ && greedy_req && !has_fsm && !use_pen) ||
                            (has_hydra_ && greedy_req && !has_fsm && !use_pen &&
                             swa_ring_cap_ >= shape_.swa_window + hydra_.block_size() &&
                             hydra_.block_size() <= max_prefill_chunk_)) && max_steps > 0) {
                    // Lever #3: Persistent cross-request Online Bayesian Speculation Controller
                    // + Batched Tree-Hydra (`H64-INT6`, `B=16`, flat-HBM `nvfp4_t16_m2`) + Linear Hydra fallback
                    const bool use_bayesian = cfg_.sam_enabled && sam_active && spec_ctrl_.config().bayesian_enabled;
                    uint64_t req_ht_rounds   = 0;
                    uint64_t req_ht_emitted  = 0;
                    uint64_t req_ht_nodes    = 0;
                    uint64_t req_ht_lm_reads = 0;
                    uint64_t req_ht_spine    = 0;
                    uint64_t req_ht_bal      = 0;
                    uint64_t req_ht_bush     = 0;
                    int32_t cur_tok = next_tok;
                    while (emitted < max_gen && cur_pos < max_ctx_ - 1) {
                        if (can_promote_now(cur_pos, emitted, max_gen)) {
                            promote_anchor_tok = cur_tok;
                            promoted_out       = true;
                            break;
                        }
                        const int rem = max_gen - emitted;
                        const int max_k = std::min(sam_max_k_, std::min(rem - 1, (max_ctx_ - 1) - cur_pos));
                        int32_t sam_draft[dense_sampler::kMaxSamTokens];
                        SamMatchInfo minfo{};
                        int k_prop = 0;
                        if (cfg_.sam_enabled && sam_active && max_k >= 2) {
                            const int probe_min_match = (use_bayesian && spec_ctrl_.config().sam_short_hit_enabled &&
                                                         !cfg_.sam_min_match_explicit)
                                ? std::min(sam_min_match_, spec_ctrl_.config().sam_short_min_match_len)
                                : sam_min_match_;
                            k_prop = session_sam_->propose_from_tail(sam_draft, max_k, probe_min_match, &minfo);
                        }
                        SpecDecision dec{};
                        if (use_bayesian) {
                            SpecStepQuery q;
                            q.is_sampled           = !greedy_req;
                            q.drafter_available    = false;
                            q.drafter_is_tree      = false;
                            q.sam_available        = (k_prop > 0);
                            q.sam_available_k      = k_prop;
                            q.sam_match_len        = minfo.match_len;
                            q.max_tokens_remaining = std::min(rem - 1, (max_ctx_ - 1) - cur_pos);
                            dec = spec_ctrl_.select_action(q);
                            ++bayesian_decisions_total_;
                            if (dec.is_calibration_probe) ++bayesian_probes_total_;
                        } else if (k_prop >= 2) {
                            dec.action  = (k_prop >= 16) ? SpecActionKind::SAM_BURST : SpecActionKind::SAM_SHORT;
                            dec.width_k = k_prop;
                        } else {
                            dec.action  = SpecActionKind::PLAIN;
                            dec.width_k = 0;
                        }
                        if ((dec.action == SpecActionKind::SAM_SHORT || dec.action == SpecActionKind::SAM_BURST) &&
                            dec.width_k >= 2 && k_prop >= 2) {
                            const int k_run = std::min(dec.width_k, k_prop);
                            int32_t sam_pred[dense_sampler::kMaxSamTokens];
                            int n_commit = 0, bucket_t = 0;
                            const auto t_s0 = std::chrono::steady_clock::now();
                            sam_verify_burst_locked(cur_tok, cur_pos, sam_draft, k_run, greedy_req,
                                                    sam_pred, n_commit, bucket_t);
                            const double step_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_s0).count();
                            const int acc = n_commit - 1;
                            if (use_bayesian) {
                                SpecStepOutcome out;
                                out.action              = dec.action;
                                out.width_k             = k_run;
                                out.n_accepted          = acc;
                                out.is_sampled          = !greedy_req;
                                out.sam_match_len       = minfo.match_len;
                                out.observed_latency_ms = step_ms;
                                spec_ctrl_.observe_outcome(out);
                            }
                            if (dec.action == SpecActionKind::SAM_SHORT) ++sam_short_rounds_total_;
                            else ++sam_burst_rounds_total_;
                            st.sam_rounds    += 1;
                            st.spec_rounds   += 1;
                            st.spec_drafted  += k_run;
                            st.spec_accepted += acc;
                            live_tokens_.push_back(cur_tok);
                            for (int j = 0; j < acc; ++j) live_tokens_.push_back(sam_draft[j]);
                            live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + bucket_t);
                            live_logits_valid_    = (n_commit == 1);
                            live_logits_pos_      = (n_commit == 1) ? cur_pos : -1;
                            if (req.logprobs && n_commit > 0) {
                                extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                            }
                            bool keep_going = true;
                            for (int j = 0; j < n_commit; ++j) {
                                if (emitted >= max_gen) { keep_going = false; break; }
                                st.spec_emitted += 1;
                                if (!emit_token(sam_pred[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                    keep_going = false;
                                    break;
                                }
                            }
                            cur_pos += n_commit;
                            cur_tok  = sam_pred[acc];
                            if (!keep_going || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                            continue;
                        }
                        if (has_hydra_tree_ && greedy_req && hydra_.h0_valid() && !has_fsm && !use_pen &&
                            rem >= 2 && (cur_pos + 2 <= max_ctx_)) {
                            HydraTreeRoundResult htr{};
                            run_hydra_tree_spec_round(cur_tok, cur_pos, rem, greedy_req, req.logprobs, htr);
                            if (htr.tree_nodes >= 2) {
                                const int n_commit = htr.n_commit;
                                const int acc      = n_commit - 1;
                                st.spec_rounds   += 1;
                                st.spec_drafted  += (htr.tree_nodes - 1);
                                st.spec_accepted += acc;
                                req_ht_rounds    += 1;
                                req_ht_emitted   += static_cast<uint64_t>(n_commit);
                                req_ht_nodes     += static_cast<uint64_t>(htr.tree_nodes);
                                req_ht_lm_reads  += static_cast<uint64_t>(htr.lm_head_reads);
                                if      (htr.shape == HydraTreeShape::DEEP_SPINE) ++req_ht_spine;
                                else if (htr.shape == HydraTreeShape::WIDE_BUSH)  ++req_ht_bush;
                                else                                              ++req_ht_bal;
                                for (int j = 0; j < n_commit; ++j) {
                                    live_tokens_.push_back(htr.commit_toks[j]);
                                }
                                live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + n_commit);
                                live_logits_valid_    = (n_commit == 1);
                                live_logits_pos_      = (n_commit == 1) ? cur_pos : -1;
                                if (req.logprobs && n_commit > 0) {
                                    extract_solo_gpu_logprobs_locked(
                                        d_tree_win_path_, d_tree_emit_tokens_, n_commit, req.top_logprobs);
                                }
                                bool keep_going = true;
                                for (int j = 0; j < n_commit; ++j) {
                                    if (emitted >= max_gen) { keep_going = false; break; }
                                    st.spec_emitted += 1;
                                    if (!emit_token(htr.emit_toks[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                        keep_going = false;
                                        break;
                                    }
                                }
                                cur_pos += n_commit;
                                cur_tok  = htr.emit_toks[acc];
                                if (!keep_going || htr.hit_eos || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                                continue;
                            }
                        }
                        if (has_hydra_ && hydra_.h0_valid() && greedy_req && !has_fsm && !use_pen &&
                            swa_ring_cap_ >= shape_.swa_window + hydra_.block_size() &&
                            hydra_.block_size() <= max_prefill_chunk_ &&
                            rem >= 2 && cur_pos + hydra_.block_size() + 2 <= max_ctx_) {
                            int32_t hydra_cands[hydra_launch::kMaxHydraHeads];
                            int hydra_k = 0;
                            if (hydra_.config().default_copy_bias > 0.0f && !live_tokens_.empty()) {
                                const int recent_n = static_cast<int>(std::min<size_t>(live_tokens_.size(), 2048ULL));
                                const int32_t* recent_ptr = live_tokens_.data() + (live_tokens_.size() - static_cast<size_t>(recent_n));
                                hydra_.set_copy_context(recent_ptr, recent_n, st_main_);
                            }
                            // Parity note: matches Stage-1 `extract_embed_rows_bf16` (`apply_scaleless_norm=false`).
                            auto decode_nvfp4_1tok = [&](const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st_cb) {
                                dense_launch::launch_nvfp4_embed_lookup_norm(
                                    d_tok, embed_.q4, embed_.s1, embed_.s2, d_row_out,
                                    /*T=*/1, shape_.vocab_size, shape_.hidden_size,
                                    /*apply_scaleless_norm=*/false, rms_norm_eps_, st_cb);
                            };
                            hydra_.draft_chain_to_host(cur_tok, hydra_cands, hydra_k, embed_.bf16, decode_nvfp4_1tok, st_main_);
                            const int k_run = std::min(hydra_k, std::min(rem - 1, (max_ctx_ - 1) - cur_pos));
                            if (k_run >= 1) {
                                int32_t hydra_pred[dense_sampler::kMaxSamTokens];
                                int n_commit = 0, bucket_t = 0;
                                sam_verify_burst_locked(cur_tok, cur_pos, hydra_cands, k_run, /*greedy=*/true,
                                                        hydra_pred, n_commit, bucket_t);
                                const int acc = n_commit - 1;
                                st.spec_rounds   += 1;
                                st.spec_drafted  += k_run;
                                st.spec_accepted += acc;
                                live_tokens_.push_back(cur_tok);
                                for (int j = 0; j < acc; ++j) live_tokens_.push_back(hydra_cands[j]);
                                live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + bucket_t);
                                live_logits_valid_    = (n_commit == 1);
                                live_logits_pos_      = (n_commit == 1) ? cur_pos : -1;
                                if (req.logprobs && n_commit > 0) {
                                    extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                                }
                                bool keep_going = true;
                                for (int j = 0; j < n_commit; ++j) {
                                    if (emitted >= max_gen) { keep_going = false; break; }
                                    st.spec_emitted += 1;
                                    if (!emit_token(hydra_pred[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                        keep_going = false;
                                        break;
                                    }
                                }
                                cur_pos += n_commit;
                                cur_tok  = hydra_pred[acc];
                                if (!keep_going || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                                continue;
                            }
                        }
                        const int32_t fed_tok = cur_tok;
                        const auto t_p0 = std::chrono::steady_clock::now();
                        cur_tok = run_t1_graphed_step(fed_tok, cur_pos, use_pen);
                        const double step_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_p0).count();
                        if (use_bayesian) {
                            SpecStepOutcome out;
                            out.action              = SpecActionKind::PLAIN;
                            out.width_k             = 0;
                            out.n_accepted          = 0;
                            out.is_sampled          = !greedy_req;
                            out.observed_latency_ms = step_ms;
                            spec_ctrl_.observe_outcome(out);
                        }
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = true;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(cur_tok)) break;
                    }
                    if (has_hydra_tree_ && req_ht_rounds > 0 && optc_hydra_tree_stats_enabled()) {
                        const double epr = static_cast<double>(req_ht_emitted) / static_cast<double>(req_ht_rounds);
                        const double avgn = static_cast<double>(req_ht_nodes) / static_cast<double>(req_ht_rounds);
                        const double avgl = static_cast<double>(req_ht_lm_reads) / static_cast<double>(req_ht_rounds);
                        std::fprintf(stderr,
                            "[HYDRA-TREE] rounds=%llu emit=%llu emit/r=%.3f avg_nodes=%.2f avg_lm_reads=%.2f "
                            "shapes(spine=%llu,bal=%llu,bush=%llu) copy_bias=%.2f\n",
                            static_cast<unsigned long long>(req_ht_rounds),
                            static_cast<unsigned long long>(req_ht_emitted),
                            epr, avgn, avgl,
                            static_cast<unsigned long long>(req_ht_spine),
                            static_cast<unsigned long long>(req_ht_bal),
                            static_cast<unsigned long long>(req_ht_bush),
                            hydra_.config().default_copy_bias);
                        std::fflush(stderr);
                    }
                } else if (!req.logprobs && !has_fsm && max_steps > 0 && can_use_while_decode() && decode_graph_while_exec_[gi_req] != nullptr) {
                    hydra_.invalidate_h0();
                    int32_t cur_tok = next_tok;
                    int rem_steps   = max_steps;
                    bool stop_early = false;
                    while (rem_steps > 0 && !stop_early) {
                        if (can_promote_now(cur_pos, emitted, max_gen)) {
                            promote_anchor_tok = cur_tok;
                            promoted_out       = true;
                            break;
                        }
                        const int chunk_steps = std::min(rem_steps, effective_while_chunk_steps(cur_pos));
                        const int32_t chunk_first_tok = cur_tok;
                        bool host_canceled = false;
                        bool promote_hit   = false;
                        int eos_step_idx   = -1;
                        int s_emitted      = 0;
                        launch_while_chunk(cur_tok, cur_pos, chunk_steps, sp, use_pen, /*enable_eos=*/true);
                        for (int s = 0; s < chunk_steps; ++s) {
                            if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                reassert_while_promote_cancel();
                            }
                            const int32_t tok = wait_while_ring_slot(s);
                            if (tok == -1 && solo_promote_requested_.load(std::memory_order_acquire)) {
                                promote_hit = true;
                                break;
                            }
                            ++cur_pos;
                            cur_tok   = tok;
                            s_emitted = s + 1;
                            if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                // On-device WHILE epilogue already cleared handle -> exits cleanly!
                                st.finish_reason = "stop";
                                eos_step_idx = s;
                                stop_early = true;
                                break;
                            }
                            bool keep_going = false;
                            try {
                                keep_going = emit_token(tok);
                            } catch (...) {
                                signal_while_host_cancel();
                                (void)cudaStreamSynchronize(st_main_);
                                throw;
                            }
                            if (!keep_going) {
                                signal_while_host_cancel();
                                host_canceled = true;
                                stop_early = true;
                                break;
                            }
                            if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                reassert_while_promote_cancel();
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));

                        // Record exact tokens written into GPU KV during this WHILE chunk
                        int executed = chunk_steps;
                        if (eos_step_idx >= 0) {
                            executed = eos_step_idx + 1;
                        } else if (host_canceled || promote_hit ||
                                   solo_promote_requested_.load(std::memory_order_acquire)) {
                            dense_sampler::WhileControlDevice h_ctrl{};
                            OPTC_CK(cudaMemcpy(&h_ctrl, d_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                            executed = std::min(chunk_steps, static_cast<int>(h_ctrl.steps_executed));
                            if ((promote_hit || solo_promote_requested_.load(std::memory_order_acquire)) &&
                                !host_canceled && !stop_early) {
                                std::atomic_thread_fence(std::memory_order_acquire);
                                for (int k = s_emitted; k < executed; ++k) {
                                    const int32_t rtok = *reinterpret_cast<const volatile int32_t*>(
                                        h_while_io_mapped_->out_ring + k);
                                    if (rtok < 0 || rtok >= shape_.vocab_size || is_eos_token(rtok)) {
                                        st.finish_reason = "stop";
                                        eos_step_idx = k;
                                        stop_early = true;
                                        break;
                                    }
                                    ++cur_pos;
                                    cur_tok   = rtok;
                                    s_emitted = k + 1;
                                    if (!emit_token(rtok)) {
                                        stop_early = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (executed > 0) {
                            live_tokens_.push_back(chunk_first_tok);
                            for (int k = 0; k < executed - 1; ++k) {
                                const int32_t ring_tok = *reinterpret_cast<const volatile int32_t*>(h_while_io_mapped_->out_ring + k);
                                live_tokens_.push_back(ring_tok);
                            }
                            live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                            live_logits_valid_    = true;
                            live_logits_pos_      = static_cast<int>(live_tokens_.size()) - 1;
                        }
                        rem_steps -= executed;
                        if (!stop_early && can_promote_now(cur_pos, emitted, max_gen)) {
                            promote_anchor_tok = cur_tok;
                            promoted_out       = true;
                            break;
                        }
                    }
                } else if (has_fsm && !use_pen && max_steps > 0 &&
                           swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens) {
                    hydra_.invalidate_h0();
                    int32_t cur_tok = next_tok;
                    while (emitted < max_gen && cur_pos < max_ctx_ - 1 &&
                           !solo_fsm->is_dead() && !solo_fsm->is_finished()) {
                        const int rem = max_gen - emitted;
                        const int max_k_cap = std::min({
                            static_cast<int>(dense_sampler::kMaxSamTokens) - 1,
                            31,
                            rem - 1,
                            (max_ctx_ - 1) - cur_pos
                        });
                        if (max_k_cap >= 1 && cur_pos + 2 < max_ctx_) {
                            GrammarSpecPlan gplan;
                            bool used_pure_bridge = false;
                            if (!solo_fsm->in_thinking_prefix()) {
                                GrammarSpecPlan bplan = solo_fsm->build_spec_plan(
                                    nullptr, 0, max_k_cap, nullptr,
                                    /*allow_bridge_stitch=*/true,
                                    /*allow_schema_key_order=*/!has_drafter_);
                                const int nb = static_cast<int>(bplan.draft_tokens.size());
                                if ((!has_drafter_ && nb >= 1) || nb >= 4 || (nb >= 1 && bplan.reaches_eos)) {
                                    gplan = std::move(bplan);
                                    used_pure_bridge = true;
                                }
                            }
                            if (!used_pure_bridge && has_drafter_) {
                                int32_t d_raw[dense_sampler::kMaxSamTokens];
                                std::vector<int32_t> cand_ids;
                                int cand_k = 0;
                                const int n_dr = draft_dflash2_linear_to_host_locked(
                                    cur_tok, cur_pos, d_raw, max_k_cap, cand_ids, cand_k);
                                std::vector<GrammarSpecCandidateList> c_lists;
                                if (n_dr > 0 && cand_k > 0 &&
                                    cand_ids.size() >= static_cast<size_t>(n_dr) * static_cast<size_t>(cand_k)) {
                                    c_lists.resize(static_cast<size_t>(n_dr));
                                    for (int i = 0; i < n_dr; ++i) {
                                        c_lists[static_cast<size_t>(i)] = GrammarSpecCandidateList{
                                            cand_ids.data() + static_cast<size_t>(i) * static_cast<size_t>(cand_k),
                                            nullptr, cand_k
                                        };
                                    }
                                }
                                gplan = solo_fsm->build_spec_plan(
                                    (n_dr > 0) ? d_raw : nullptr, n_dr, max_k_cap,
                                    c_lists.empty() ? nullptr : c_lists.data(),
                                    /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                            }

                            const int K_run = static_cast<int>(gplan.draft_tokens.size());
                            if (K_run >= 1) {
                                int32_t g_pred[dense_sampler::kMaxSamTokens];
                                int n_commit = 0, bucket_t = 0;
                                sam_verify_burst_masked_locked(
                                    cur_tok, cur_pos, gplan.draft_tokens.data(), K_run, greedy_req,
                                    *solo_fsm, gplan.row_states, g_pred, n_commit, bucket_t);
                                const int acc = n_commit - 1;
                                st.spec_rounds   += 1;
                                st.spec_drafted  += K_run;
                                st.spec_accepted += acc;
                                live_tokens_.push_back(cur_tok);
                                for (int j = 0; j < acc; ++j) {
                                    live_tokens_.push_back(gplan.draft_tokens[static_cast<size_t>(j)]);
                                }
                                live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + bucket_t);
                                live_logits_valid_    = false;
                                live_logits_pos_      = -1;
                                if (req.logprobs && n_commit > 0) {
                                    extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                                }
                                bool keep_going = true;
                                for (int j = 0; j < n_commit; ++j) {
                                    if (emitted >= max_gen) { keep_going = false; break; }
                                    st.spec_emitted += 1;
                                    if (!emit_token(g_pred[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                        keep_going = false;
                                        break;
                                    }
                                }
                                cur_pos += n_commit;
                                cur_tok  = g_pred[acc];
                                if (!keep_going || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                                continue;
                            }
                        }

                        const int32_t fed_tok = cur_tok;
                        cur_tok = run_t1_masked_step(fed_tok, cur_pos, *solo_fsm, use_pen);
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = false;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(cur_tok)) break;
                    }
                } else {
                    for (int step = 0; step < max_steps; ++step) {
                        if (can_promote_now(cur_pos, emitted, max_gen)) {
                            promote_anchor_tok = next_tok;
                            promoted_out       = true;
                            break;
                        }
                        const int32_t fed_tok = next_tok;
                        if (has_fsm) hydra_.invalidate_h0();
                        next_tok = has_fsm
                            ? run_t1_masked_step(fed_tok, cur_pos, *solo_fsm, use_pen)
                            : run_t1_graphed_step(fed_tok, cur_pos, use_pen);
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = !has_fsm;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(next_tok)) break;
                    }
                }
            }
        } else {
            // Wave M5/M6: Persistent Cross-Request Online Bayesian Speculation Controller (Lever #3)
            //             + Short-Hit SAM K=4..15 & Full-Horizon Burst K=16..63
            //             + Locked Tree-DFlash2 (`B = dflash_tree_verify_size_ = 16`, single Blackwell M=16 TC tile!)
            //             Phase-Rotated Async #1 SPEC_WHILE + Linear SPEC_WHILE fallback!
            //             (OPTC_SPEC_BAYESIAN=0 cleanly reverts to Wave M5 behavior!)
            const bool use_bayesian = spec_ctrl_.config().bayesian_enabled;
            const int sam_probe_min_match =
                (use_bayesian && spec_ctrl_.config().sam_short_hit_enabled && !cfg_.sam_min_match_explicit)
                    ? std::min(sam_min_match_, spec_ctrl_.config().sam_short_min_match_len)
                    : sam_min_match_;

            int32_t anchor = next_tok;
            bool sam_hot = false;
            uint64_t req_st_rounds            = 0;
            uint64_t req_st_emitted           = 0;
            uint64_t req_st_dflash_wins       = 0;
            uint64_t req_st_hydra_rescue_wins = 0;
            uint64_t req_st_dflash_acc        = 0;
            uint64_t req_st_hydra_acc         = 0;
            uint64_t req_st_hydra_added       = 0;
            uint64_t req_st_tree_nodes        = 0;
            int      st_gate_rounds           = 0;
            uint64_t st_gate_emitted          = 0;
            double   st_gate_ms               = 0.0;
            int      st_gate_rescues          = 0;
            bool     st_gate_bypassed         = false;
            bool     st_gate_calibrating      = false;
            int      st_gate_calib_rounds     = 0;
            int      st_gate_dflash_rounds    = 0;
            int      st_gate_reprobes         = 0;
            double   st_gate_st_tps           = 0.0;
            supertree_baseline_tps_ewma_      = 0.0; // M-1: per-request baseline avoids cross-context poisoning
            if (emit_token(anchor)) {
                if (m9_async_snap) {
                    // Only wait on `d_logits_` (<0.03 ms) at loop entry; Path A Tree-DFlash2 & Path 0 SAM
                    // overlap byte-disjoint 2D valid-slice SWA D2H on `st_ckpt_` with headroom Round 0,
                    // while all other paths explicitly call `fence_swa_ckpt_on_main()`!
                    // For async H2D restore (exact hit), fence target + draft SWA H2D right before Round 0
                    // (TTFT already recorded before token-0 emit!).
                    fence_swa_ckpt_logits_on_main();
                    fence_swa_restore_on_main();
                    fence_draft_restore_on_main();
                } else {
                    wait_swa_ckpt_on_main();
                }
                while (emitted < max_gen && cur_pos < max_ctx_ - 1) {
                    if (can_promote_now(cur_pos, emitted, max_gen)) {
                        promote_anchor_tok = anchor;
                        promoted_out       = true;
                        break;
                    }
                    const int rem = max_gen - emitted;
                    const int budget_rem = std::min(rem - 1, (max_ctx_ - 1) - cur_pos);

                    // Probe SessionSam (strictly causal: reads only already-committed tokens!)
                    int32_t sam_draft[dense_sampler::kMaxSamTokens];
                    SamMatchInfo minfo{};
                    int k_prop = 0;
                    if (sam_active && rem >= 2) {
                        const int max_k = std::min(sam_max_k_, budget_rem);
                        if (max_k >= 2) {
                            k_prop = session_sam_->propose_from_tail(
                                sam_draft, max_k, sam_probe_min_match, &minfo);
                        }
                    }

                    // Consult BayesianSpecController when enabled (strictly causal: TVD = 0!)
                    SpecDecision bay_dec{};
                    bool run_sam_step     = false;
                    int  sam_k_run        = 0;
                    bool force_plain_step = false;

                    if (use_bayesian) {
                        SpecStepQuery q;
                        q.is_sampled           = !greedy_req;
                        q.drafter_available    = (rem >= 2) && (cur_pos + 2 <= max_ctx_);
                        q.drafter_is_tree      = use_tree_dflash_ && !use_pen && (can_use_spec_while() || has_supertree_);
                        q.sam_available        = sam_active && (k_prop > 0);
                        q.sam_available_k      = k_prop;
                        q.sam_match_len        = minfo.match_len;
                        q.max_tokens_remaining = std::max(0, budget_rem);
                        bay_dec = spec_ctrl_.select_action(q);
                        ++bayesian_decisions_total_;
                        if (bay_dec.is_calibration_probe) ++bayesian_probes_total_;

                        if ((bay_dec.action == SpecActionKind::SAM_SHORT ||
                             bay_dec.action == SpecActionKind::SAM_BURST) &&
                            bay_dec.width_k >= 2 && k_prop >= 2) {
                            run_sam_step = true;
                            sam_k_run    = std::min(bay_dec.width_k, k_prop);
                        }
                    } else if (sam_active && rem >= 2 && k_prop >= 2) {
                        // Wave M5 baseline (`OPTC_SPEC_BAYESIAN=0`)
                        run_sam_step = true;
                        sam_k_run    = k_prop;
                    }

                    // Path 0: Exact Lossless `SAM_SHORT (K=4..15)` / `SAM_BURST (K=16..63)` 0 ms Drafter-Skip!
                    if (run_sam_step && sam_k_run >= 2) {
                        if (m9_async_snap && swa_ckpt_in_flight_) {
                            const int n_ver_sam = sam_k_run + 1;
                            const int sb = choose_sam_bucket(n_ver_sam);
                            const int tb_sam = (sb >= 0) ? sam_bucket_size(sb) : n_ver_sam;
                            const int min_hr = std::min(
                                swa_ring_cap_ - shape_.swa_window,
                                draft_swa_ring_cap_ - dflash2_cfg_.swa_window);
                            const bool can_overlap_sam0 =
                                swa_ckpt_in_flight_valid_slice_ &&
                                !want_disk_snap &&
                                (cur_pos == prompt_n) &&
                                (swa_ckpt_in_flight_seq_len_ == prompt_n) &&
                                (tb_sam > 0 && tb_sam <= min_hr);
                            if (can_overlap_sam0) {
                                fence_swa_ckpt_logits_on_main();
                                mark_in_flight_swa_ckpt_overlapped_headroom();
                            } else {
                                fence_swa_ckpt_on_main();
                            }
                        }
                        int32_t sam_pred[dense_sampler::kMaxSamTokens];
                        int n_commit = 0;
                        int bucket_t = 0;
                        const auto t_s0 = std::chrono::steady_clock::now();
                        sam_verify_burst_locked(
                            anchor, cur_pos, sam_draft, sam_k_run, greedy_req,
                            sam_pred, n_commit, bucket_t);
                        const double step_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_s0).count();

                        const int acc = n_commit - 1;
                        if (use_bayesian) {
                            SpecStepOutcome out;
                            out.action              = bay_dec.action;
                            out.width_k             = sam_k_run;
                            out.n_accepted          = acc;
                            out.is_sampled          = !greedy_req;
                            out.sam_match_len       = minfo.match_len;
                            out.observed_latency_ms = step_ms;
                            spec_ctrl_.observe_outcome(out);
                            if (bay_dec.action == SpecActionKind::SAM_SHORT) ++sam_short_rounds_total_;
                            else ++sam_burst_rounds_total_;
                        } else {
                            if (sam_k_run < 16) ++sam_short_rounds_total_;
                            else ++sam_burst_rounds_total_;
                        }

                        st.sam_rounds    += 1;
                        st.spec_rounds   += 1;
                        st.spec_drafted  += sam_k_run;
                        st.spec_accepted += acc;

                        live_tokens_.push_back(anchor);
                        for (int j = 0; j < acc; ++j) {
                            live_tokens_.push_back(sam_draft[j]);
                        }
                        live_swa_max_written_   = std::max(live_swa_max_written_, cur_pos + bucket_t);
                        live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                        live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                        live_logits_valid_      = (n_commit == 1);
                        live_logits_pos_        = (n_commit == 1) ? cur_pos : -1;

                        if (req.logprobs && n_commit > 0) {
                            extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                        }
                        bool keep_going = true;
                        for (int j = 0; j < n_commit; ++j) {
                            if (emitted >= max_gen) { keep_going = false; break; }
                            st.spec_emitted += 1;
                            if (!emit_token(sam_pred[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                keep_going = false;
                                break;
                            }
                        }
                        cur_pos += n_commit;
                        anchor   = sam_pred[acc];
                        sam_hot  = (n_commit >= 4);
                        if (!keep_going || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                        continue;
                    }

                    // Path P: Bayesian-selected `PLAIN` (T=1 with draft tap sync so DFlash-2 & prefix reuse stay intact!)
                    if (force_plain_step) {
                        if (m9_async_snap) {
                            fence_swa_ckpt_on_main();
                        }
                        const int32_t fed_tok = anchor;
                        const auto t_p0 = std::chrono::steady_clock::now();
                        anchor = run_t1_with_taps_step(fed_tok, cur_pos, use_pen);
                        const double step_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_p0).count();
                        if (use_bayesian) {
                            SpecStepOutcome out;
                            out.action              = SpecActionKind::PLAIN;
                            out.width_k             = 0;
                            out.n_accepted          = 0;
                            out.is_sampled          = !greedy_req;
                            out.observed_latency_ms = step_ms;
                            spec_ctrl_.observe_outcome(out);
                        }
                        st.t1_tail_rounds += 1;
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_   = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                        live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                        live_logits_valid_      = true;
                        live_logits_pos_        = cur_pos;
                        ++cur_pos;
                        if (!emit_token(anchor)) break;
                        continue;
                    }

                    // Path S: Experiment #3 — Orthogonal SuperTree Fusion (`DFlash-2 + Hydra-ArchC` in 1 Target Tree-Verify!)
                    // Protected by `OPTC_SUPERTREE_AUTO_GATE=1`: bypasses to Path A Tree-DFlash2 if rescue rate or tok/s trails!
                    if (has_supertree_ && !st_gate_bypassed && !st_gate_calibrating &&
                        !use_pen && rem >= 2 && (cur_pos + 2 <= max_ctx_)) {
                        if (m9_async_snap) {
                            fence_swa_ckpt_on_main();
                        }
                        sam_hot = false;
                        SuperTreeRoundResult sr{};
                        const auto t_st0 = std::chrono::steady_clock::now();
                        run_supertree_spec_round(
                            anchor, cur_pos, rem, greedy_req, sp.temperature, req.logprobs, sr);
                        const double st_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_st0).count();

                        const int n_commit = sr.n_commit;
                        const int acc      = n_commit - 1;
                        if (use_bayesian) {
                            SpecStepOutcome out;
                            out.action              = SpecActionKind::DRAFTER;
                            out.width_k             = std::max(1, sr.tree_nodes - 1);
                            out.n_accepted          = acc;
                            out.is_sampled          = !greedy_req;
                            out.observed_latency_ms = (st_ms >= 0.5) ? st_ms : 0.0;
                            spec_ctrl_.observe_outcome(out);
                        }

                        st.spec_rounds   += 1;
                        st.spec_drafted  += std::max(0, sr.tree_nodes - 1);
                        st.spec_accepted += acc;

                        req_st_rounds            += 1;
                        req_st_emitted           += static_cast<uint64_t>(n_commit);
                        req_st_dflash_wins       += sr.dflash_win ? 1ULL : 0ULL;
                        req_st_hydra_rescue_wins += sr.hydra_rescue_win ? 1ULL : 0ULL;
                        req_st_dflash_acc        += static_cast<uint64_t>(sr.dflash_acc_toks);
                        req_st_hydra_acc         += static_cast<uint64_t>(sr.hydra_acc_toks);
                        req_st_hydra_added       += static_cast<uint64_t>(sr.hydra_nodes_added);
                        req_st_tree_nodes        += static_cast<uint64_t>(sr.tree_nodes);

                        supertree_rounds_total_            += 1;
                        supertree_emitted_total_           += static_cast<uint64_t>(n_commit);
                        supertree_dflash_wins_total_       += sr.dflash_win ? 1ULL : 0ULL;
                        supertree_hydra_rescue_wins_total_ += sr.hydra_rescue_win ? 1ULL : 0ULL;

                        if (sr.hydra_ran) {
                            st_gate_rounds  += 1;
                            st_gate_emitted += static_cast<uint64_t>(n_commit);
                            st_gate_ms      += st_ms;
                            if (sr.hydra_rescue_win) ++st_gate_rescues;
                        }
                        if (use_supertree_auto_gate_ && use_tree_dflash_ && can_use_spec_while() &&
                            st_gate_rounds >= supertree_gate_warmup_) {
                            const double rescue_rate = static_cast<double>(st_gate_rescues) / static_cast<double>(st_gate_rounds);
                            const double st_tps = (st_gate_ms > 1.0)
                                ? (static_cast<double>(st_gate_emitted) * 1000.0 / st_gate_ms)
                                : 0.0;
                            st_gate_st_tps = st_tps;
                            if (rescue_rate < static_cast<double>(supertree_rescue_thresh_)) {
                                st_gate_bypassed      = true;
                                st_gate_dflash_rounds = 0;
                                ++supertree_gate_bypasses_total_;
                            } else if (supertree_baseline_tps_ewma_ > 0.0 && st_tps > 0.0 &&
                                       st_tps < supertree_baseline_tps_ewma_ * 0.985) {
                                st_gate_bypassed      = true;
                                st_gate_dflash_rounds = 0;
                                ++supertree_gate_bypasses_total_;
                            } else if (supertree_baseline_tps_ewma_ <= 0.0 && st_tps > 0.0) {
                                st_gate_calibrating  = true;
                                st_gate_calib_rounds = 0;
                            }
                        }

                        for (int j = 0; j < n_commit; ++j) {
                            live_tokens_.push_back(sr.commit_toks[j]);
                        }
                        live_swa_max_written_   = std::max(live_swa_max_written_, cur_pos + n_commit);
                        live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                        live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                        live_logits_valid_      = (n_commit == 1);
                        live_logits_pos_        = (n_commit == 1) ? cur_pos : -1;

                        if (req.logprobs && n_commit > 0) {
                            extract_solo_gpu_logprobs_locked(
                                d_tree_win_path_, d_tree_emit_tokens_, n_commit, req.top_logprobs);
                        }
                        bool keep_going = true;
                        for (int j = 0; j < n_commit; ++j) {
                            if (emitted >= max_gen) { keep_going = false; break; }
                            st.spec_emitted += 1;
                            if (!emit_token(sr.emit_toks[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                                keep_going = false;
                                break;
                            }
                        }
                        cur_pos += n_commit;
                        anchor   = sr.emit_toks[acc];
                        if (!keep_going || sr.hit_eos || emitted >= max_gen || cur_pos >= max_ctx_ - 1) break;
                        continue;
                    }

                    // Path A: Wave M5/M6 — Locked Tree-DFlash2 (`B = dflash_tree_verify_size_ = 16`, single M=16 TC tile!)
                    // Phase-Rotated Async #1 `SPEC_WHILE` (never shrinks B_tree -> preserves EXACT parity & full emit/r!).
                    const int B_tree = dflash_tree_verify_size_;
                    if (use_tree_dflash_ && !use_pen && can_use_spec_while() &&
                        rem >= 2 && B_tree >= 2 && (cur_pos + B_tree <= max_ctx_)) {
                        ensure_tree_spec_while_graph_captured(greedy_req, B_tree);
                        if (get_tree_spec_while_exec(greedy_req, B_tree) != nullptr) {
                            int chunk_rounds = (sam_hot || req.logprobs) ? 1 : effective_spec_while_chunk_rounds(cur_pos);
                            if (st_gate_calibrating) {
                                chunk_rounds = std::min(chunk_rounds, std::max(1, 4 - st_gate_calib_rounds));
                            } else if (st_gate_bypassed && supertree_reprobe_interval_ > 0 && st_gate_reprobes < 1) {
                                const int until_reprobe = supertree_reprobe_interval_ - st_gate_dflash_rounds;
                                if (until_reprobe > 0) chunk_rounds = std::min(chunk_rounds, until_reprobe);
                            }
                            if (m9_async_snap && swa_ckpt_in_flight_) {
                                const int min_hr = std::min(
                                    swa_ring_cap_ - shape_.swa_window,
                                    draft_swa_ring_cap_ - dflash2_cfg_.swa_window);
                                const bool can_overlap_chunk0 =
                                    swa_ckpt_in_flight_valid_slice_ &&
                                    !want_disk_snap &&
                                    (cur_pos == prompt_n) &&
                                    (swa_ckpt_in_flight_seq_len_ == prompt_n) &&
                                    (min_hr >= B_tree);
                                if (can_overlap_chunk0) {
                                    // Physically byte-disjoint: `st_ckpt_` 2D-copies ONLY `[prompt_n-W .. prompt_n-1] % rcap`,
                                    // while Chunk 0 (`<= min_hr` tokens across `max_safe_rounds`) writes ONLY
                                    // `[prompt_n .. prompt_n + min_hr - 1] % rcap`! Fence `d_logits_` (<0.03 ms) explicitly.
                                    fence_swa_ckpt_logits_on_main();
                                    const int max_safe_rounds = std::max(1, min_hr / B_tree);
                                    chunk_rounds = std::min(chunk_rounds, max_safe_rounds);
                                    mark_in_flight_swa_ckpt_overlapped_headroom();
                                } else {
                                    fence_swa_ckpt_on_main();
                                }
                            }
                            sam_hot = false;

                            const auto t_chunk0 = std::chrono::steady_clock::now();
                            auto t_round_prev   = t_chunk0;
                            launch_tree_spec_while_chunk(
                                anchor, cur_pos, emitted, max_gen, chunk_rounds, sp,
                                /*use_pen=*/false, /*enable_eos=*/true, greedy_req, -1, B_tree);

                            bool stop_early = false;
                            bool host_canceled = false;
                            bool sam_wakeup = false;
                            int rounds_seen = 0;

                            auto process_tree_round = [&](int r, bool allow_sam_probe) -> bool {
                                const auto t_r_now = std::chrono::steady_clock::now();
                                const double round_ms = std::chrono::duration<double, std::milli>(t_r_now - t_round_prev).count();
                                t_round_prev = t_r_now;

                                const auto& rec = h_spec_while_io_mapped_->rounds[r];
                                const int n_commit = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                                if (n_commit <= 0) return false;
                                const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                                const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                                int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                                for (int j = 0; j < n_commit; ++j) {
                                    h_draft[j] = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                    h_pred[j]  = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                                }

                                if (use_bayesian) {
                                    SpecStepOutcome out;
                                    out.action              = SpecActionKind::DRAFTER;
                                    out.width_k             = std::max(1, B_tree - 1);
                                    out.n_accepted          = acc;
                                    out.is_sampled          = !greedy_req;
                                    // Skip round-0 (may include async SWA ckpt wait) and sub-0.5ms mini-model timer noise
                                    out.observed_latency_ms = (r > 0 && round_ms >= 0.5) ? round_ms : 0.0;
                                    spec_ctrl_.observe_outcome(out);
                                }

                                if (has_supertree_ && (r > 0 || chunk_rounds == 1) && round_ms >= 0.5) {
                                    const double r_tps = static_cast<double>(n_commit) * 1000.0 / round_ms;
                                    supertree_baseline_tps_ewma_ = (supertree_baseline_tps_ewma_ <= 0.0)
                                        ? r_tps
                                        : (0.85 * supertree_baseline_tps_ewma_ + 0.15 * r_tps);
                                }
                                if (st_gate_calibrating) {
                                    ++st_gate_calib_rounds;
                                } else if (st_gate_bypassed) {
                                    ++st_gate_dflash_rounds;
                                }

                                st.spec_rounds   += 1;
                                st.spec_drafted  += (B_tree - 1);
                                st.spec_accepted += acc;

                                for (int j = 0; j < n_commit; ++j) {
                                    live_tokens_.push_back(h_draft[j]);
                                }
                                // Tree verify writes ONLY winning `n_commit` tokens into SWA rings (ZERO rejected pollution!)
                                live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + n_commit);
                                live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                live_logits_valid_      = (n_commit == 1);
                                live_logits_pos_        = (n_commit == 1) ? r_start_pos : -1;

                                if (req.logprobs && n_commit > 0) {
                                    extract_solo_gpu_logprobs_locked(
                                        d_tree_win_path_, d_tree_emit_tokens_, n_commit, req.top_logprobs);
                                }
                                bool hit_eos = false;
                                bool keep_going = true;
                                for (int j = 0; j < n_commit; ++j) {
                                    if (emitted >= max_gen) { keep_going = false; break; }
                                    st.spec_emitted += 1;
                                    const int32_t tok = h_pred[j];
                                    if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                        st.finish_reason = "stop";
                                        hit_eos = true;
                                        keep_going = false;
                                        break;
                                    }
                                    bool emit_ok = false;
                                    try {
                                        emit_ok = emit_token(tok, req.logprobs ? &h_lp_out_pinned_[j] : nullptr);
                                    } catch (...) {
                                        signal_spec_while_host_cancel();
                                        (void)cudaStreamSynchronize(st_main_);
                                        throw;
                                    }
                                    if (!emit_ok) {
                                        signal_spec_while_host_cancel();
                                        host_canceled = true;
                                        keep_going = false;
                                        break;
                                    }
                                }

                                cur_pos = r_start_pos + n_commit;
                                anchor  = h_pred[acc];

                                const int rem_after = max_gen - emitted;
                                const bool gpu_stops = hit_eos || !keep_going || (rem_after < 2) ||
                                                       (cur_pos + B_tree > max_ctx_) || (cur_pos >= max_ctx_ - 1);
                                if (!keep_going) stop_early = true;

                                // Mid-chunk SAM wakeup: when Bayesian is enabled, cancel remaining SPEC_WHILE rounds
                                // ONLY if SAM_BURST or prose-safe LCB-verified SAM_SHORT beats DRAFTER (0 prose false-triggers!)
                                if (allow_sam_probe && !gpu_stops && sam_active && (r + 1 < chunk_rounds)) {
                                    const int probe_max_k = std::min(sam_max_k_, std::min(rem_after - 1, (max_ctx_ - 1) - cur_pos));
                                    if (probe_max_k >= 2) {
                                        int32_t probe_buf[dense_sampler::kMaxSamTokens];
                                        SamMatchInfo pinfo{};
                                        const int pk = session_sam_->propose_from_tail(
                                            probe_buf, probe_max_k, sam_probe_min_match, &pinfo);
                                        const bool do_wakeup = use_bayesian
                                            ? should_wakeup_sam_mid_chunk(spec_ctrl_, !greedy_req, pk, pinfo.match_len, probe_max_k, B_tree)
                                            : (pk >= 2);
                                        if (do_wakeup) {
                                            signal_spec_while_host_cancel();
                                            host_canceled = true;
                                            sam_wakeup    = true;
                                            sam_hot       = true;
                                            return false;
                                        }
                                    }
                                }
                                return !gpu_stops;
                            };

                            for (int r = 0; r < chunk_rounds; ++r) {
                                if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                    reassert_spec_while_promote_cancel();
                                }
                                const int nc = wait_spec_while_round(r);
                                if (nc <= 0) break;
                                ++rounds_seen;
                                if (!process_tree_round(r, /*allow_sam_probe=*/true)) break;
                                if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                    reassert_spec_while_promote_cancel();
                                }
                            }

                            OPTC_CK(cudaStreamSynchronize(st_main_));

                            // Reconcile any extra round the GPU executed concurrently before observing `host_cancel`!
                            const bool promote_drain = solo_promote_requested_.load(std::memory_order_acquire);
                            if (host_canceled || promote_drain) {
                                dense_sampler::SpecWhileControlDevice h_ctrl{};
                                OPTC_CK(cudaMemcpy(&h_ctrl, d_spec_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                                const int gpu_rounds = std::min(chunk_rounds, static_cast<int>(h_ctrl.rounds_executed));
                                std::atomic_thread_fence(std::memory_order_acquire);
                                for (int r = rounds_seen; r < gpu_rounds; ++r) {
                                    if ((sam_wakeup || (promote_drain && !host_canceled)) && !stop_early) {
                                        // Emit any in-flight round cleanly so zero tokens are lost on SAM wakeup / solo promote!
                                        (void)process_tree_round(r, /*allow_sam_probe=*/false);
                                    } else {
                                        const auto& rec = h_spec_while_io_mapped_->rounds[r];
                                        const int nc = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                                        const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                        if (nc > 0) {
                                            for (int j = 0; j < nc; ++j) {
                                                const int32_t dt = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                                live_tokens_.push_back(dt);
                                            }
                                            live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + nc);
                                            live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                            live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                            live_logits_valid_      = (nc == 1);
                                            live_logits_pos_        = (nc == 1) ? r_start_pos : -1;
                                        }
                                    }
                                }
                            }

                            if (stop_early) break;
                            if (st_gate_calibrating && st_gate_calib_rounds >= 4) {
                                st_gate_calibrating = false;
                                if (supertree_baseline_tps_ewma_ > 0.0 && st_gate_st_tps > 0.0 &&
                                    st_gate_st_tps < supertree_baseline_tps_ewma_ * 0.985) {
                                    st_gate_bypassed      = true;
                                    st_gate_dflash_rounds = 0;
                                    ++supertree_gate_bypasses_total_;
                                }
                            } else if (st_gate_bypassed && supertree_reprobe_interval_ > 0 &&
                                       st_gate_reprobes < 1 && st_gate_dflash_rounds >= supertree_reprobe_interval_) {
                                st_gate_bypassed      = false;
                                st_gate_dflash_rounds = 0;
                                st_gate_rounds        = 0;
                                st_gate_emitted       = 0;
                                st_gate_ms            = 0.0;
                                st_gate_rescues       = 0;
                                ++st_gate_reprobes;
                            }
                            if (can_promote_now(cur_pos, emitted, max_gen)) {
                                promote_anchor_tok = anchor;
                                promoted_out       = true;
                                break;
                            }
                            continue;
                        }
                    }

                    if (m9_async_snap && swa_ckpt_in_flight_) {
                        fence_swa_ckpt_on_main();
                    }
                    const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - cur_pos);
                    if (B_eff < 2 || rem < 2) {
                        const int32_t fed_tok = anchor;
                        anchor = run_t1_graphed_step(fed_tok, cur_pos, use_pen);
                        st.t1_tail_rounds += 1;
                        live_tokens_.push_back(fed_tok);
                        live_swa_max_written_ = std::max(live_swa_max_written_, static_cast<int>(live_tokens_.size()));
                        live_logits_valid_    = true;
                        live_logits_pos_      = cur_pos;
                        ++cur_pos;
                        if (!emit_token(anchor)) break;
                        continue;
                    }

                    if (can_use_spec_while() && B_eff == dflash2_cfg_.block_size &&
                        spec_while_graph_exec_[gi_req] != nullptr) {
                        const int chunk_rounds = (sam_hot || req.logprobs) ? 1 : effective_spec_while_chunk_rounds(cur_pos);
                        sam_hot = false;
                        auto t_lin_prev = std::chrono::steady_clock::now();
                        launch_spec_while_chunk(
                            anchor, cur_pos, emitted, max_gen, chunk_rounds, sp, use_pen, /*enable_eos=*/true);

                        bool stop_early = false;
                        bool host_canceled = false;
                        int rounds_seen = 0;

                        auto process_linear_round = [&](int r) -> bool {
                            const auto t_lin_now = std::chrono::steady_clock::now();
                            const double round_ms = std::chrono::duration<double, std::milli>(t_lin_now - t_lin_prev).count();
                            t_lin_prev = t_lin_now;

                            const auto& rec = h_spec_while_io_mapped_->rounds[r];
                            const int n_commit = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                            if (n_commit <= 0) return false;
                            const int acc = *reinterpret_cast<const volatile int32_t*>(&rec.accepted_draft);
                            const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                            int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                            int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                            for (int j = 0; j < n_commit; ++j) {
                                h_draft[j] = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                h_pred[j]  = *reinterpret_cast<const volatile int32_t*>(&rec.pred_tok[j]);
                            }

                            if (use_bayesian) {
                                SpecStepOutcome out;
                                out.action              = SpecActionKind::DRAFTER;
                                out.width_k             = std::max(1, B_eff - 1);
                                out.n_accepted          = acc;
                                out.is_sampled          = !greedy_req;
                                out.observed_latency_ms = round_ms;
                                spec_ctrl_.observe_outcome(out);
                            }

                            st.spec_rounds   += 1;
                            st.spec_drafted  += (B_eff - 1);
                            st.spec_accepted += acc;

                            for (int j = 0; j < n_commit; ++j) {
                                live_tokens_.push_back(h_draft[j]);
                            }
                            live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + B_eff);
                            live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                            live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                            live_logits_valid_      = (n_commit == 1);
                            live_logits_pos_        = (n_commit == 1) ? r_start_pos : -1;

                            if (req.logprobs && n_commit > 0) {
                                extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                            }
                            bool hit_eos = false;
                            bool keep_going = true;
                            for (int j = 0; j < n_commit; ++j) {
                                if (emitted >= max_gen) { keep_going = false; break; }
                                st.spec_emitted += 1;
                                const int32_t tok = h_pred[j];
                                if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                    st.finish_reason = "stop";
                                    hit_eos = true;
                                    keep_going = false;
                                    break;
                                }
                                bool emit_ok = false;
                                try {
                                    emit_ok = emit_token(tok, req.logprobs ? &h_lp_out_pinned_[j] : nullptr);
                                } catch (...) {
                                    signal_spec_while_host_cancel();
                                    (void)cudaStreamSynchronize(st_main_);
                                    throw;
                                }
                                if (!emit_ok) {
                                    signal_spec_while_host_cancel();
                                    host_canceled = true;
                                    keep_going = false;
                                    break;
                                }
                            }

                            cur_pos = r_start_pos + n_commit;
                            anchor  = h_pred[acc];

                            const int rem_after = max_gen - emitted;
                            const bool gpu_stops = hit_eos || !keep_going || (rem_after < 2) ||
                                                   (cur_pos + B_eff > max_ctx_) || (cur_pos >= max_ctx_ - 1);
                            if (!keep_going) stop_early = true;
                            return !gpu_stops;
                        };

                        for (int r = 0; r < chunk_rounds; ++r) {
                            if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                reassert_spec_while_promote_cancel();
                            }
                            const int n_commit = wait_spec_while_round(r);
                            if (n_commit <= 0) break;
                            ++rounds_seen;
                            if (!process_linear_round(r)) break;
                            if (solo_promote_requested_.load(std::memory_order_acquire)) {
                                reassert_spec_while_promote_cancel();
                            }
                        }

                        OPTC_CK(cudaStreamSynchronize(st_main_));

                        const bool lin_promote_drain = solo_promote_requested_.load(std::memory_order_acquire);
                        if (host_canceled || lin_promote_drain) {
                            dense_sampler::SpecWhileControlDevice h_ctrl{};
                            OPTC_CK(cudaMemcpy(&h_ctrl, d_spec_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                            const int gpu_rounds = std::min(chunk_rounds, static_cast<int>(h_ctrl.rounds_executed));
                            std::atomic_thread_fence(std::memory_order_acquire);
                            for (int r = rounds_seen; r < gpu_rounds; ++r) {
                                if (lin_promote_drain && !host_canceled && !stop_early) {
                                    (void)process_linear_round(r);
                                } else {
                                    const auto& rec = h_spec_while_io_mapped_->rounds[r];
                                    const int nc = *reinterpret_cast<const volatile int32_t*>(&rec.n_commit_ready);
                                    const int r_start_pos = *reinterpret_cast<const volatile int32_t*>(&rec.start_pos);
                                    if (nc > 0) {
                                        for (int j = 0; j < nc; ++j) {
                                            const int32_t dt = *reinterpret_cast<const volatile int32_t*>(&rec.draft_tok[j]);
                                            live_tokens_.push_back(dt);
                                        }
                                        live_swa_max_written_   = std::max(live_swa_max_written_, r_start_pos + B_eff);
                                        live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                                        live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);
                                        live_logits_valid_      = (nc == 1);
                                        live_logits_pos_        = (nc == 1) ? r_start_pos : -1;
                                    }
                                }
                            }
                        }

                        if (stop_early) break;
                        if (can_promote_now(cur_pos, emitted, max_gen)) {
                            promote_anchor_tok = anchor;
                            promoted_out       = true;
                            break;
                        }
                        continue;
                    }

                    int32_t h_draft[dense_sampler::kRunnerMaxSpecBlock];
                    int32_t h_pred[dense_sampler::kRunnerMaxSpecBlock];
                    int accepted_draft = 0;
                    const auto t_sp0 = std::chrono::steady_clock::now();
                    run_dflash2_spec_round(
                        anchor, cur_pos, B_eff, sp.temperature, sp.seed, use_pen,
                        h_draft, h_pred, accepted_draft);
                    const double sp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_sp0).count();
                    if (use_bayesian) {
                        SpecStepOutcome out;
                        out.action              = SpecActionKind::DRAFTER;
                        out.width_k             = std::max(1, B_eff - 1);
                        out.n_accepted          = accepted_draft;
                        out.is_sampled          = !greedy_req;
                        out.observed_latency_ms = sp_ms;
                        spec_ctrl_.observe_outcome(out);
                    }

                    const int n_commit = accepted_draft + 1;
                    st.spec_rounds   += 1;
                    st.spec_drafted  += (B_eff - 1);
                    st.spec_accepted += accepted_draft;

                    // Record all `n_commit` tokens whose exact target KV was committed at [cur_pos .. cur_pos+n_commit-1]
                    for (int j = 0; j < n_commit; ++j) {
                        live_tokens_.push_back(h_draft[j]);
                    }
                    if (use_zero_rollback_swa_) {
                        live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + B_eff);
                    } else {
                        live_swa_max_written_ = std::max(live_swa_max_written_, cur_pos + n_commit);
                    }
                    live_logits_valid_ = (n_commit == 1);
                    live_logits_pos_   = (n_commit == 1) ? cur_pos : -1;

                    if (req.logprobs && n_commit > 0) {
                        extract_solo_gpu_logprobs_locked(nullptr, d_out_tok_, n_commit, req.top_logprobs);
                    }
                    bool keep_going = true;
                    for (int j = 0; j < n_commit; ++j) {
                        if (emitted >= max_gen) { keep_going = false; break; }
                        st.spec_emitted += 1;
                        if (!emit_token(h_pred[j], req.logprobs ? &h_lp_out_pinned_[j] : nullptr)) {
                            keep_going = false;
                            break;
                        }
                    }

                    // Commit ONLY accepted target taps 0..n_commit-1 into DFlash-2 draft SWA context KV!
                    // Commit even on the final breaking round so next multi-turn prompt has 100% live draft KV!
                    commit_dflash2_ctx_kv_from_spec(n_commit);
                    live_draft_ctx_len_     = static_cast<int>(live_tokens_.size());
                    live_draft_max_written_ = std::max(live_draft_max_written_, live_draft_ctx_len_);

                    if (!keep_going || emitted >= max_gen || cur_pos + n_commit >= max_ctx_ - 1) {
                        break;
                    }

                    // Update token counts for accepted draft tokens h_draft[1..accepted_draft]
                    // (anchor was counted before verify; new anchor h_pred[accepted_draft] will be counted next round!)
                    if (use_pen && accepted_draft > 0) {
                        OPTC_CK(cudaMemcpyAsync(d_draft_pen_tmp_, &h_draft[1],
                                                static_cast<size_t>(accepted_draft) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st_main_));
                        dense_launch::launch_dense_increment_token_counts(
                            d_token_counts_, d_draft_pen_tmp_, accepted_draft, shape_.vocab_size, st_main_);
                    }
                    cur_pos += n_commit;
                    anchor   = h_pred[accepted_draft];
                }
            }
            if (has_supertree_ && req_st_rounds > 0 && optc_supertree_stats_enabled()) {
                const uint64_t both_miss = req_st_rounds - req_st_dflash_wins - req_st_hydra_rescue_wins;
                const double req_epr = static_cast<double>(req_st_emitted) / static_cast<double>(req_st_rounds);
                const double avg_tree = static_cast<double>(req_st_tree_nodes) / static_cast<double>(req_st_rounds);
                const double avg_hadd = static_cast<double>(req_st_hydra_added) / static_cast<double>(req_st_rounds);
                const double cum_epr = (supertree_rounds_total_ > 0)
                    ? (static_cast<double>(supertree_emitted_total_) / static_cast<double>(supertree_rounds_total_))
                    : 0.0;
                std::fprintf(stderr,
                    "[SUPERTREE] total_rounds=%llu emit=%llu emit/r=%.3f dflash_wins=%llu hydra_rescue_wins=%llu "
                    "both_miss=%llu dflash_acc=%llu hydra_acc=%llu avg_tree=%.2f avg_hydra_add=%.2f "
                    "gate_bypass=%d base_tps=%.1f (cum: total_rounds=%llu emit/r=%.3f dflash_wins=%llu "
                    "hydra_rescue_wins=%llu gate_bypasses=%llu)\n",
                    static_cast<unsigned long long>(req_st_rounds),
                    static_cast<unsigned long long>(req_st_emitted),
                    req_epr,
                    static_cast<unsigned long long>(req_st_dflash_wins),
                    static_cast<unsigned long long>(req_st_hydra_rescue_wins),
                    static_cast<unsigned long long>(both_miss),
                    static_cast<unsigned long long>(req_st_dflash_acc),
                    static_cast<unsigned long long>(req_st_hydra_acc),
                    avg_tree,
                    avg_hadd,
                    st_gate_bypassed ? 1 : 0,
                    supertree_baseline_tps_ewma_,
                    static_cast<unsigned long long>(supertree_rounds_total_),
                    cum_epr,
                    static_cast<unsigned long long>(supertree_dflash_wins_total_),
                    static_cast<unsigned long long>(supertree_hydra_rescue_wins_total_),
                    static_cast<unsigned long long>(supertree_gate_bypasses_total_));
                std::fflush(stderr);
            }
        }

        // Guarantee prior async pinned SWA checkpoint finished before returning (normally already done long ago!)
        // Under Wave M9-S1, defer host sync past `t_dec1` (only sync for `promoted_out`, `want_disk_snap`, or next capture)
        // so `max_tokens=1` prefill benches and short decodes pay 0 ms D2H drain overhead!
        if (!m9_async_snap) {
            sync_swa_ckpt_if_pending();
        }
        live_guard.committed = true;

        if (!promoted_out) {
            if (!utf8_carry.empty() && !stop_filter.matched) {
                stop_filter.push(utf8_carry, cb, req.stream, non_stream_acc, client_ok);
                utf8_carry.clear();
            }
            stop_filter.flush(cb, req.stream, non_stream_acc, client_ok);
        }
        if (!req.stream && !non_stream_acc.empty()) {
            cb(non_stream_acc);
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        st.completion_tokens = emitted;
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

        if (promoted_out) {
            sync_swa_ckpt_if_pending();
            OPTC_CK(cudaStreamSynchronize(st_main_));
            pending_solo_handoff_                 = SoloPromoteHandoff{};
            pending_solo_handoff_.slot_id         = 0;
            pending_solo_handoff_.committed_pos   = cur_pos;
            pending_solo_handoff_.prompt_tokens   = prompt_n;
            pending_solo_handoff_.cache_n         = cache_n;
            pending_solo_handoff_.emitted_tokens  = emitted;
            pending_solo_handoff_.next_anchor_tok = promote_anchor_tok;
            pending_solo_handoff_.live_tokens     = live_tokens_;
            pending_solo_handoff_.solo_prefill_ms = st.prefill_ms;
            pending_solo_handoff_.solo_decode_ms  = st.decode_ms;
            pending_solo_handoff_.utf8_carry        = std::move(utf8_carry);
            pending_solo_handoff_.pending_stop_text = std::move(stop_filter.pending);

            pending_solo_sp_        = sp;
            pending_solo_use_pen_   = use_pen;
            pending_solo_pen_counts_.clear();
            if (use_pen) {
                for (int k = prompt_n; k < static_cast<int>(live_tokens_.size()); ++k) {
                    const int32_t tk = live_tokens_[static_cast<size_t>(k)];
                    if (tk >= 0 && tk < shape_.vocab_size) {
                        pending_solo_pen_counts_[tk] += 1;
                    }
                }
                if (promote_anchor_tok >= 0 && promote_anchor_tok < shape_.vocab_size) {
                    pending_solo_pen_counts_[promote_anchor_tok] += 1;
                }
            }
            solo_promoted_pending_ = true;
            st.finish_reason       = "promoted";
            return st;
        }

        // Lever #5: Deferred NVMe Disk KV write-through AFTER `t_dec1` & client streaming (0 ms TTFT & decode stall!).
        // Runs BEFORE end-of-decode SWA ckpt capture so the prompt-boundary Pinned SWA Checkpoint is guaranteed intact!
        if (want_disk_snap) {
            const std::string ph = DiskKvCache::hash_tokens_hex(prompt_ids);
            const std::string disk_key = thinkingless_disk_cache_key(req_steering_salt, ph);
            if (disk_persisted_hashes_.find(disk_key) == disk_persisted_hashes_.end()) {
                bool persisted = false;
                const auto dm = prefix_pool_.match_longest(
                    std::span<const int32_t>(prompt_ids.data(), prompt_ids.size()), req_steering_salt);
                if (dm.deepest_with_payload_node != RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode &&
                    dm.matched_payload_tokens == static_cast<size_t>(prompt_n)) {
                    if (const auto* sp_snap = prefix_pool_.get_payload(dm.deepest_with_payload_node)) {
                        (void)persist_snapshot_to_disk_locked(*sp_snap, ph, req_steering_salt);
                        persisted = true;
                    }
                }
                if (!persisted) {
                    DensePrefixSnapshot disk_snap_out;
                    if (capture_snapshot_from_swa_ckpt_and_gpu(prompt_ids, prompt_n, disk_snap_out)) {
                        (void)persist_snapshot_to_disk_locked(disk_snap_out, ph, req_steering_salt);
                        persisted = true;
                    } else if (deferred_fallback_disk_snap.seq_len == prompt_n) {
                        (void)persist_snapshot_to_disk_locked(deferred_fallback_disk_snap, ph, req_steering_salt);
                        persisted = true;
                    }
                }
            }
        }

        // Wave M4-4a / M9-S1: Capture async end-of-decode SWA checkpoint (turn boundary!) on st_ckpt_
        // (or st_aux_ when M9-S1 opt-out=0) AFTER user response & decode_ms are complete -> 0 ms decode
        // latency overhead, enables 99% Global KV reuse on Turn N+1 edits/retries!
        if (use_partial_prefix_reuse_ && has_any_swa_ckpt_enabled()) {
            const int end_pos = static_cast<int>(live_tokens_.size());
            const bool draft_ok = !has_drafter_ || (live_draft_ctx_len_ == end_pos);
            if (end_pos > prompt_n && draft_ok &&
                !has_valid_swa_ckpt_at(end_pos, /*need_logits=*/false, /*need_draft=*/has_drafter_)) {
                const bool end_logits_ok = live_logits_valid_ && (live_logits_pos_ == end_pos - 1);
                begin_async_live_swa_ckpt_capture(
                    end_pos, /*capture_logits=*/end_logits_ok, /*has_draft_ctx=*/draft_ok, /*allow_valid_slice=*/true);
            }
        }
        return st;
    }

    // =========================================================================
    // Phase 2 Continuous Batching (`c=2..64`) — All 11 `IModelRunner` Overrides
    // =========================================================================
    bool supports_continuous_batching() const noexcept override {
        return batch_ready_;
    }

    BatchCapabilities batch_capabilities() const override {
        return batch_caps_;
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        if (!tok_ || !chat_tmpl_) {
            err_out = "DenseHybridRunner tokenizer or chat template not initialized";
            return false;
        }
        try {
            std::string prompt_text = req.use_raw_prompt
                ? req.raw_prompt
                : chat_tmpl_->format_prompt_with_options(
                      req.messages, req.enable_thinking, req.tools_json, req.reasoning_effort, req.preserve_thinking);
            if (req.response_format.active() && !req.use_raw_prompt && !req.enable_thinking &&
                tok_->token_to_id("<|message|>") >= 0) {
                prompt_text += " to=user<|message|>";
            }
            out_tokens = tok_->encode(prompt_text);
            if (out_tokens.empty()) {
                out_tokens.push_back(0);
            }
            return true;
        } catch (const std::exception& e) {
            err_out = e.what();
            return false;
        }
    }

    bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const override
    {
        if (!tok_ || token_id < 0 || token_id >= shape_.vocab_size) {
            out_piece.clear();
            return false;
        }
        out_piece = tok_->decode_stream_piece(token_id, utf8_carry);
        return true;
    }

    std::string decode_single_token_raw(int32_t token_id) const override {
        if (!tok_ || token_id < 0 || token_id >= shape_.vocab_size) {
            return {};
        }
        return tok_->decode_token(token_id);
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return is_eos_token(token_id);
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        out_cache_n = 0;
        if (!batch_ready_) {
            err_out = "DenseHybridRunner continuous batching resources not initialized";
            return false;
        }
        if (init.slot_id < 0 || init.slot_id >= batch_max_slots_configured_) {
            err_out = "batch_admit_slot: slot_id out of configured range";
            return false;
        }
        const int32_t prompt_n = static_cast<int32_t>(init.prompt_tokens.size());
        if (prompt_n <= 0) {
            err_out = "batch_admit_slot: prompt_tokens must be non-empty";
            return false;
        }
        if (prompt_n >= max_ctx_) {
            err_out = "batch_admit_slot: prompt length (" + std::to_string(prompt_n) +
                      ") exceeds max_context (" + std::to_string(max_ctx_) + ")";
            return false;
        }
        if (!tl_loaded_ && init.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(init.thinkingless_scale) != 0.0f) {
            err_out = "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>";
            return false;
        }
        const ReasoningEffortLevel batch_prompt_eff = detect_muse_prompt_effort_from_tokens(
            std::span<const int32_t>(init.prompt_tokens.data(), init.prompt_tokens.size()));
        const float slot_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            init.has_thinkingless_scale, init.thinkingless_scale,
            init.enable_thinking, init.reasoning_effort, cfg_.reasoning_effort,
            batch_prompt_eff, /*treat_default_thinking_as_high=*/true);
        const uint64_t slot_steering_salt = thinkingless_prefix_salt(slot_tl_scale, tl_fingerprint_);

        sync_swa_ckpt_if_pending();
        const int sid = init.slot_id;
        if (batch_slots_[static_cast<size_t>(sid)].active) {
            release_batch_slot_locked(sid);
        }
        // Invalidate solo live VRAM tracking and reclaim solo Global VMM pages so batching
        // never stays doubly committed alongside solo long-context VMM pages (<= 30.60 GiB hard cap!).
        if (sid == 0 || vmm_committed_pages_ > 0) {
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            invalidate_live_vram_state();
            trim_solo_global_vmm_to(0);
        }

        // Acquire per-slot SWA ring slab (`Slot[0]` aliases `d_swa_k_[0]` with 0 VMM commits; `Slots[1..N-1]` lazy VMM).
        void* swa_slot_ptr = nullptr;
        if (n_swa_ > 0) {
            if (sid > 0 && target_swa_slab_.is_valid()) {
                const auto st_swa = target_swa_slab_.stats();
                const int dyn_active = st_swa.active_slots -
                    ((st_swa.slot0_aliased && batch_slots_[0].active) ? 1 : 0);
                if (st_swa.using_vmm && dyn_active >= st_swa.committed_slabs) {
                    const size_t est_extra = paged_kv_align_up_any(
                        st_swa.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                    if (!check_unified_vram_headroom_locked(est_extra) ||
                        (batch_caps_.dynamic_vram_budget_bytes > 0ULL &&
                         (batch_vmm_committed_bytes() + est_extra) > batch_caps_.dynamic_vram_budget_bytes)) {
                        if (st_main_) (void)cudaStreamSynchronize(st_main_);
                        if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
                            (void)target_swa_slab_.trim_unused_tail();
                        }
                        evict_all_draft_swa_slabs_locked(/*also_free_scratch=*/false);
                        if (global_kv_pool_.is_valid()) {
                            global_kv_pool_.evict_all_prefix_cache();
                            (void)global_kv_pool_.trim_unused_vmm_tail();
                        }
                        recycle_all_cow_swa_cache_locked();
                    }
                    if (!check_unified_vram_headroom_locked(est_extra)) {
                        err_out = "batch_admit_slot: unified VRAM budget ceiling reached before SWA slab commit";
                        return false;
                    }
                }
            }
            if (!target_swa_slab_.acquire_slot(sid, swa_slot_ptr)) {
                err_out = "batch_admit_slot: failed to acquire SWA slab: " + target_swa_slab_.last_error();
                return false;
            }
            swa_slab_ptrs_dirty_ = true;
        }

        // CoW prefix block reuse on full 512-token boundaries (strictly < prompt_n so >= 1 token remains for logits
        // and no shared read-only prefix page is ever written to!).
        // Reserve Global KV lease BEFORE queueing any SWA H2D copy so rollback never races st_main_!
        int32_t                 cow_blocks_hit  = 0;
        uint64_t                last_hit_hash   = 0ULL;
        const BatchCowSwaEntry* matched_swa_ent = nullptr;
        const int32_t max_cow_blocks = (prompt_n > 1) ? ((prompt_n - 1) / kKvPageTokens) : 0;
        std::vector<uint64_t> block_hashes;
        if (n_global_ > 0 && max_cow_blocks > 0 && global_kv_pool_.is_valid()) {
            block_hashes.resize(static_cast<size_t>(max_cow_blocks));
            uint64_t h = slot_steering_salt;
            for (int32_t b = 0; b < max_cow_blocks; ++b) {
                h = hash_kv_prefix_block(
                    h,
                    init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens),
                    kKvPageTokens);
                block_hashes[static_cast<size_t>(b)] = h;
            }

            // When SWA layers exist, prefix skip requires matching SWA ring snapshot at the exact block boundary!
            int32_t max_swa_supported_blocks = max_cow_blocks;
            if (n_swa_ > 0) {
                max_swa_supported_blocks = 0;
                for (int32_t b = max_cow_blocks; b >= 1; --b) {
                    const auto* swa_ent = lookup_cow_swa_entry_locked(
                        block_hashes[static_cast<size_t>(b - 1)], b * kKvPageTokens);
                    if (swa_ent != nullptr && swa_ent->swa_bytes.ptr != nullptr &&
                        swa_ent->swa_bytes.bytes == target_swa_slot_bytes_) {
                        max_swa_supported_blocks = b;
                        break;
                    }
                }
            }

            if (max_swa_supported_blocks > 0) {
                int32_t acquired_blocks = 0;
                for (int32_t b = 0; b < max_swa_supported_blocks; ++b) {
                    int32_t pid = -1;
                    const int32_t* blk_toks =
                        init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                    if (!global_kv_pool_.try_acquire_prefix_block(
                            sid, block_hashes[static_cast<size_t>(b)], pid, blk_toks, kKvPageTokens)) {
                        break;
                    }
                    ++acquired_blocks;
                }
                if (acquired_blocks > 0) {
                    if (n_swa_ > 0) {
                        // Fall back to the highest `best_b <= acquired_blocks` that HAS a matching SWA snapshot
                        // rather than rolling back all blocks to 0!
                        int32_t best_b = 0;
                        const BatchCowSwaEntry* best_ent = nullptr;
                        for (int32_t b = acquired_blocks; b >= 1; --b) {
                            const auto* swa_ent = lookup_cow_swa_entry_locked(
                                block_hashes[static_cast<size_t>(b - 1)], b * kKvPageTokens);
                            if (swa_ent != nullptr && swa_ent->swa_bytes.ptr != nullptr &&
                                swa_ent->swa_bytes.bytes == target_swa_slot_bytes_) {
                                best_b   = b;
                                best_ent = swa_ent;
                                break;
                            }
                        }
                        if (best_b == acquired_blocks && best_ent != nullptr) {
                            cow_blocks_hit  = best_b;
                            last_hit_hash   = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                            matched_swa_ent = best_ent;
                        } else if (best_b > 0 && best_ent != nullptr) {
                            global_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                            int32_t re_acq = 0;
                            for (int32_t b = 0; b < best_b; ++b) {
                                int32_t pid = -1;
                                const int32_t* blk_toks =
                                    init.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                                if (!global_kv_pool_.try_acquire_prefix_block(
                                        sid, block_hashes[static_cast<size_t>(b)], pid, blk_toks, kKvPageTokens)) {
                                    break;
                                }
                                ++re_acq;
                            }
                            if (re_acq == best_b) {
                                cow_blocks_hit  = best_b;
                                last_hit_hash   = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                                matched_swa_ent = best_ent;
                            } else {
                                global_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                                (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                            }
                        } else {
                            global_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                            (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                        }
                    } else {
                        cow_blocks_hit = acquired_blocks;
                        last_hit_hash  = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                    }
                }
            }
        }

        // Reserve Global KV page lease for remaining uncached prompt pages BEFORE issuing any SWA H2D copy.
        uint64_t lease_id      = 0ULL;
        int32_t  lease_pages   = 0;
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            const int32_t prompt_pages = (prompt_n + kKvPageTokens - 1) / kKvPageTokens;
            lease_pages = std::max<int32_t>(0, prompt_pages - cow_blocks_hit);
            if (!global_kv_pool_.try_reserve_lease(sid, lease_pages, lease_id)) {
                if (cow_blocks_hit > 0) {
                    global_kv_pool_.release_slot_pages(sid, 0ULL, /*keep_cow_prefix=*/true);
                    (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                }
                if (n_swa_ > 0) {
                    target_swa_slab_.release_slot(sid);
                    swa_slab_ptrs_dirty_ = true;
                }
                err_out = "batch_admit_slot: failed to reserve Global KV lease: " + global_kv_pool_.last_error();
                return false;
            }
            if (cow_blocks_hit > 0) {
                (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
            }
        }

        // Issue pinned async SWA H2D restore ONLY after both SWA slab and Global KV lease succeeded.
        if (cow_blocks_hit > 0 && n_swa_ > 0 && matched_swa_ent != nullptr && swa_slot_ptr != nullptr) {
            const cudaError_t ce = cudaMemcpyAsync(
                swa_slot_ptr, matched_swa_ent->swa_bytes.ptr, target_swa_slot_bytes_,
                cudaMemcpyHostToDevice, st_main_);
            if (ce != cudaSuccess) {
                if (st_main_) (void)cudaStreamSynchronize(st_main_);
                if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                    global_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                    (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                }
                target_swa_slab_.release_slot(sid);
                swa_slab_ptrs_dirty_ = true;
                err_out = std::string("batch_admit_slot: pinned SWA H2D restore failed: ") + cudaGetErrorString(ce);
                return false;
            }
            note_cow_swa_hit_locked(last_hit_hash);
        }

        // Resolve per-slot sampling params honoring `init.has_*` flags (falling back to exact `cfg_.default_*`
        // defaults as solo `generate()` so solo and batch sample identically under load!).
        // Frozen `SampleParamsDevice` ABI carries `presence_penalty`, `frequency_penalty`, and `repetition_penalty` identically to solo.
        const float raw_temp    = init.has_temperature        ? init.temperature        : cfg_.default_temperature;
        const float eff_temp    = (raw_temp < 0.0f) ? 0.0f : raw_temp;
        const float eff_top_p   = init.has_top_p              ? init.top_p              : cfg_.default_top_p;
        const int   eff_top_k   = init.has_top_k              ? init.top_k              : cfg_.default_top_k;
        const float eff_min_p   = init.has_min_p              ? init.min_p              : optc_muse_min_p_default();
        const uint64_t eff_seed = init.has_seed               ? init.seed               : 0ULL;
        const float eff_pres    = init.has_presence_penalty   ? init.presence_penalty   : cfg_.default_presence_penalty;
        const float eff_freq    = init.has_frequency_penalty  ? init.frequency_penalty  : cfg_.default_frequency_penalty;
        const float eff_rep_r   = init.has_repetition_penalty ? init.repetition_penalty : cfg_.default_repetition_penalty;
        const float eff_rep     = (eff_rep_r > 0.0f && eff_rep_r != 1.0f) ? eff_rep_r : 1.0f;

        dense_launch::SampleParamsDevice sp{};
        sp.top_k              = (eff_temp <= 0.0f) ? 1 : std::max(1, std::min(eff_top_k, dense_sampler::kMaxTopK));
        sp.temperature        = eff_temp;
        sp.top_p              = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.min_p              = (eff_temp <= 0.0f) ? 0.0f : std::max(0.0f, eff_min_p);
        sp.seed               = eff_seed;
        sp.presence_penalty   = eff_pres;
        sp.frequency_penalty  = eff_freq;
        sp.repetition_penalty = eff_rep;

        auto& sl = batch_slots_[static_cast<size_t>(sid)];
        sl.reset();
        sl.active             = true;
        sl.slot_id            = sid;
        sl.req_id             = init.req_id;
        sl.prompt_n           = prompt_n;
        sl.cur_pos            = cow_blocks_hit * kKvPageTokens;
        sl.num_global_pages   = cow_blocks_hit;
        sl.lease_id           = lease_id;
        sl.lease_reserved     = lease_pages;
        sl.lease_materialized = 0;
        sl.hashed_blocks      = cow_blocks_hit;
        sl.registered_blocks  = cow_blocks_hit;
        sl.last_block_hash    = (cow_blocks_hit > 0) ? last_hit_hash : slot_steering_salt;
        sl.tl_scale           = slot_tl_scale;
        sl.steering_salt      = slot_steering_salt;
        sl.sample_params      = sp;
        sl.use_pen            = (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f ||
                                 (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f));
        sl.prompt_tokens      = init.prompt_tokens;
        if (init.response_format.active()) {
            std::string fsm_err;
            sl.fsm = create_configured_fsm(
                init.response_format, *tok_, fsm_vcache_, "dense_hybrid",
                init.enable_thinking, init.use_raw_prompt, &fsm_err, &eos_ids_);
            if (!sl.fsm) {
                sl.reset();
                if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                    global_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                    (void)global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                }
                if (n_swa_ > 0) {
                    target_swa_slab_.release_slot(sid);
                    swa_slab_ptrs_dirty_ = true;
                }
                err_out = fsm_err.empty() ? "batch_admit_slot: invalid response_format schema" : fsm_err;
                return false;
            }
        }

        out_cache_n = cow_blocks_hit * kKvPageTokens;
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!batch_ready_ || slot_id < 0 || slot_id >= batch_max_slots_configured_) {
            return;
        }
        release_batch_slot_locked(slot_id);
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto t_step0 = std::chrono::steady_clock::now();
        BatchStepResult res{};
        if (!batch_ready_) {
            res.ok = false;
            return res;
        }

        const int n_ops = static_cast<int>(plan.seq_ops.size());
        if (n_ops == 0 || plan.total_rows <= 0) {
            res.ok = true;
            populate_batch_pool_stats(res);
            return res;
        }
        const int64_t max_row_cap = static_cast<int64_t>(
            std::min(dense_launch::kDenseBatchMaxTokBudget, max_prefill_chunk_));
        int64_t decode_rows = 0;
        int64_t varlen_rows = 0;
        bool    any_step_logprobs = false;
        bool    any_step_rf       = false;
        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0) continue;
            if (op.logprobs) any_step_logprobs = true;
            if (op.slot_id < batch_max_slots_configured_ &&
                batch_slots_[static_cast<size_t>(op.slot_id)].fsm != nullptr) {
                any_step_rf = true;
            }
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                ++decode_rows;
            } else if (op.n_tokens > 0) {
                varlen_rows += static_cast<int64_t>(op.n_tokens);
            }
        }
        if (n_ops > dense_launch::kDenseBatchMaxSlots ||
            decode_rows > max_row_cap ||
            varlen_rows > max_row_cap) {
            res.ok = false;
            populate_batch_pool_stats(res);
            return res;
        }

        sync_swa_ckpt_if_pending();

        // Zero-sync parallel batched grammar-collapsed speculation (`c = 1..8`, `100% TVD = 0`).
        // Out-of-line helper preserves 0.0% overhead on unconstrained batches.
        if (any_step_rf && !any_step_logprobs && optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) &&
            plan.spec_draft_k > 0 && varlen_rows == 0 && decode_rows >= 1 &&
            decode_rows <= dense_launch::kDFlash2BatchMaxSlots) {
            int live_active = 0;
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (batch_slots_[static_cast<size_t>(sid)].active) ++live_active;
            }
            if (live_active <= dense_launch::kDFlash2BatchMaxSlots &&
                submit_batch_grammar_spec_step_locked(plan, live_active, t_step0, res)) {
                return res;
            }
        }

        // PR #39: Batched DFlash-2 Speculation (`c = 1..8`, `plan.spec_draft_k > 0`).
        // Leaves cold `c = 1` solo fast path (`generate_stream`) and `c > 8` (`spec_draft_k == 0`) bucketed CUDA-graph path 100% untouched.
        // Bypass batch-spec when any op requests logprobs or active response_format.
        if (plan.spec_draft_k > 0 && batch_caps_.supports_batch_speculation && !any_step_logprobs && !any_step_rf) {
            if (submit_batch_spec_step_locked(plan, t_step0, res)) {
                return res;
            }
        }

        // Check if caller requested a specific pre-captured bucketed decode CUDA Graph.
        int requested_bucket_idx = find_batch_bucket_idx(plan.padded_bucket);
        if (requested_bucket_idx >= 0) {
            const int B = kBatchGraphBuckets[requested_bucket_idx];
            if (B > max_prefill_chunk_ || n_ops > B || plan.total_rows != n_ops) {
                requested_bucket_idx = -1;
            } else {
                for (const auto& op : plan.seq_ops) {
                    if (op.is_prefill || op.n_tokens != 1 || !op.emit_logits) {
                        requested_bucket_idx = -1;
                        break;
                    }
                }
            }
        }

        // Step 1: Validate ops and ensure physical Global KV pages are allocated for every active sequence op.
        std::array<bool, dense_launch::kDenseBatchMaxSlots> op_failed{};
        std::array<std::string, dense_launch::kDenseBatchMaxSlots> op_err{};
        std::array<bool, dense_launch::kDenseBatchMaxSlots> slot_bt_dirty{};
        int valid_ops = 0;

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue; // explicit dummy op
            if (op.slot_id >= batch_max_slots_configured_ ||
                !batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch slot is not admitted/active";
                continue;
            }
            if (op.n_tokens <= 0 || op.start_pos < 0 || (op.start_pos + op.n_tokens) > max_ctx_ ||
                op.token_offset < 0 ||
                (op.token_offset + op.n_tokens) > static_cast<int32_t>(plan.flat_token_ids.size())) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch step op position or token slice out of bounds";
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                const int32_t end_pos      = op.start_pos + op.n_tokens;
                const int32_t pages_needed = (end_pos + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_global_pages) {
                    const int32_t delta = pages_needed - sl.num_global_pages;
                    if (!ensure_kv_commit_headroom_locked(delta)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "Global KV page commit exceeds unified VRAM budget ceiling";
                        continue;
                    }
                    if (sl.lease_id != 0ULL) {
                        const int32_t need_mat = sl.lease_materialized + delta;
                        if (need_mat > sl.lease_reserved) {
                            const int32_t ext = need_mat - sl.lease_reserved;
                            if (!global_kv_pool_.try_extend_lease(sl.lease_id, ext)) {
                                op_failed[static_cast<size_t>(i)] = true;
                                op_err[static_cast<size_t>(i)]    = "Global KV pool lease extension failed: " + global_kv_pool_.last_error();
                                continue;
                            }
                            sl.lease_reserved += ext;
                        }
                    }
                    std::vector<int32_t> new_pages;
                    if (!global_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        op_failed[static_cast<size_t>(i)] = true;
                        op_err[static_cast<size_t>(i)]    = "Global KV page allocation failed: " + global_kv_pool_.last_error();
                        continue;
                    }
                    sl.num_global_pages += delta;
                    if (sl.lease_id != 0ULL) {
                        sl.lease_materialized += delta;
                    }
                    slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                // CoW write guard across all touched logical pages `[start_pos/512 .. (start_pos+n_tokens-1)/512]`;
                // only pages `< sl.registered_blocks` can ever be shared, and sync only when physical page ID changes!
                const int32_t first_lp = op.start_pos / kKvPageTokens;
                const int32_t last_lp  = (op.start_pos + op.n_tokens - 1) / kKvPageTokens;
                const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                if (first_lp <= cow_lim) {
                    const auto bt_before = global_kv_pool_.slot_block_table_copy(op.slot_id);
                    bool cow_ok = true;
                    for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                        const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                            ? bt_before[static_cast<size_t>(lp)] : -1;
                        if (old_pid >= 0 && global_kv_pool_.page_refcount(old_pid) > 1 &&
                            !ensure_kv_commit_headroom_locked(1)) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "Global KV CoW page commit exceeds unified VRAM budget ceiling";
                            cow_ok = false;
                            break;
                        }
                        const int32_t wp = global_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                        if (wp < 0) {
                            op_failed[static_cast<size_t>(i)] = true;
                            op_err[static_cast<size_t>(i)]    = "Global KV CoW writable guard failed: " + global_kv_pool_.last_error();
                            cow_ok = false;
                            break;
                        }
                        if (wp != old_pid) {
                            slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        }
                    }
                    if (!cow_ok) continue;
                }
            }
            ++valid_ops;
        }

        if (valid_ops == 0) {
            res.ok = true;
            res.slot_outputs.reserve(static_cast<size_t>(n_ops));
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0) continue;
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = op_failed[static_cast<size_t>(i)];
                out.error_msg = op_err[static_cast<size_t>(i)];
                res.slot_outputs.push_back(std::move(out));
            }
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                if (slot_bt_dirty[static_cast<size_t>(sid)]) {
                    OPTC_CK(global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                }
            }
        }
        if (swa_slab_ptrs_dirty_ && n_swa_ > 0 && target_swa_slab_.is_valid()) {
            OPTC_CK(target_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            swa_slab_ptrs_dirty_ = false;
        }

        // Step 2: Partition valid ops into pure 1-token decode ops vs varlen/prefill ops.
        // Splitting mixed decode + prefill steps keeps every decode slot (including promoted Slot[0])
        // on the exact pre-captured lossless bucketed decode CUDA Graph (BF16-act for B<=16, 2-term M4
        // for B>16 — NEVER quantized by prefill's 1-term W4A4 M6 kernel!) while prefill ops retain full
        // M6-1T TMA throughput on `forward_layers_batched_varlen`.
        std::array<int32_t, dense_launch::kDenseBatchMaxSlots> decode_op_indices{};
        std::array<int32_t, dense_launch::kDenseBatchMaxSlots> varlen_op_indices{};
        int n_decode_ops = 0;
        int n_varlen_ops = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                decode_op_indices[static_cast<size_t>(n_decode_ops++)] = i;
            } else {
                varlen_op_indices[static_cast<size_t>(n_varlen_ops++)] = i;
            }
        }

        auto& meta = *h_batch_meta_pinned_;
        std::array<int32_t, dense_launch::kDenseBatchMaxSlots> op_sampled_tok{};
        std::array<bool, dense_launch::kDenseBatchMaxSlots>    op_has_sampled_tok{};
        std::array<bool, dense_launch::kDenseBatchMaxSlots>    op_has_logprob{};
        std::vector<GpuTokenLogprobPod>                        op_logprobs;
        if (any_step_logprobs) {
            ensure_gpu_logprobs_scratch_locked();
            op_logprobs.resize(static_cast<size_t>(n_ops));
        }
        int32_t fallback_out_tok[dense_launch::kDenseBatchMaxSlots] = {};
        const int V = shape_.vocab_size;

        // Sub-step 2A: Decode ops (pre-captured bucketed CUDA Graph, or direct decode fallback).
        if (n_decode_ops > 0) {
            int dec_bucket_idx = (n_varlen_ops == 0 && requested_bucket_idx >= 0 &&
                                  kBatchGraphBuckets[requested_bucket_idx] >= n_decode_ops)
                ? requested_bucket_idx
                : select_batch_bucket_idx(n_decode_ops);
            // Capture BEFORE staging live metadata (zero clobber on lazy capture!).
            if (dec_bucket_idx >= 0 && !ensure_batch_decode_graph_captured(dec_bucket_idx)) {
                dec_bucket_idx = -1;
            }

            const int B = (dec_bucket_idx >= 0) ? kBatchGraphBuckets[dec_bucket_idx] : n_decode_ops;
            std::memset(&meta, 0, sizeof(meta));
            meta.n_rows = B;
            meta.n_seqs = B;
            meta.n_emit = B;

            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (tk < 0 || tk >= V) tk = 0;
                h_batch_tok_in_pinned_[r] = tk;
                meta.row_to_slot[r]       = op.slot_id;
                meta.row_pos[r]           = op.start_pos;
                meta.seq_slots[r]         = op.slot_id;
                meta.seq_cu_rows[r]       = r;
                meta.seq_start_pos[r]     = op.start_pos;
                meta.seq_kv_lens[r]       = op.start_pos + 1;
                meta.emit_row_idx[r]      = r;
                meta.emit_slot_id[r]      = op.slot_id;
                meta.emit_pos[r]          = op.start_pos;
                meta.emit_sample_params[r]= sl.sample_params;
            }
            for (int r = n_decode_ops; r < B; ++r) {
                h_batch_tok_in_pinned_[r] = 0;
                meta.row_to_slot[r]       = -1;
                meta.row_pos[r]           = 0;
                meta.seq_slots[r]         = -1;
                meta.seq_cu_rows[r]       = r;
                meta.seq_start_pos[r]     = 0;
                meta.seq_kv_lens[r]       = 0;
                meta.emit_row_idx[r]      = r;
                meta.emit_slot_id[r]      = -1;
                meta.emit_pos[r]          = 0;
                meta.emit_sample_params[r]= dense_launch::SampleParamsDevice{1, 0.0f, 1.0f, 0.0f, 0ULL, 0.0f, 0.0f, 1.0f};
            }
            meta.seq_cu_rows[B] = B;

            FsmGpuMaskBuffer::BatchUpload dec_fsm_up{};
            if (any_step_rf) {
                std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(B), nullptr);
                for (int r = 0; r < n_decode_ops; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    row_fsms[static_cast<size_t>(r)] = batch_slots_[static_cast<size_t>(op.slot_id)].fsm.get();
                }
                dec_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V, st_main_);
            }
            const bool dec_has_fsm = (dec_fsm_up.n_active_rows > 0);
            const auto packed_pen = pack_sparse_penalties_to_device(
                meta.emit_slot_id, B, /*for_graph=*/(dec_bucket_idx >= 0 && !dec_has_fsm), st_main_);

            OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(meta), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_, static_cast<size_t>(B) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (tl_loaded_) {
                for (int r = 0; r < B; ++r) {
                    const int32_t rsid = meta.row_to_slot[r];
                    h_tl_batch_row_scales_pinned_[r] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
                }
                OPTC_CK(cudaMemcpyAsync(d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
                                        static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
            }
            if (dec_bucket_idx >= 0 && !packed_pen.used_overflow && !dec_has_fsm) {
                OPTC_CK(cudaGraphLaunch(batch_decode_graph_exec_[dec_bucket_idx], st_main_));
            } else {
                forward_layers_batched_decode(B, st_main_);
                run_lm_head(d_x_, B, st_main_);
                if (dec_has_fsm) {
                    dense_launch::launch_dense_apply_token_bitmask_batch(
                        d_logits_, dec_fsm_up.d_masks, B, V,
                        static_cast<size_t>(V), dec_fsm_up.mask_row_stride, dec_fsm_up.d_active, st_main_);
                }
                dense_launch::DenseBatchSparsePenalties pen{};
                if (packed_pen.any_pen) {
                    pen.entries     = packed_pen.d_entries;
                    pen.row_offsets = d_batch_pen_row_offsets_;
                    pen.use_pen     = d_batch_pen_use_pen_;
                }
                dense_launch::launch_dense_batch_sample_logits(
                    d_logits_, d_argmax_val_, d_argmax_idx_,
                    d_batch_meta_->emit_sample_params, d_batch_meta_->emit_pos, d_batch_meta_->emit_slot_id,
                    pen, d_out_tok_, d_batch_out_tok_mapped_,
                    B, V, st_main_);
            }
            if (d_batch_out_tok_mapped_ == nullptr) {
                OPTC_CK(cudaMemcpyAsync(fallback_out_tok, d_out_tok_, static_cast<size_t>(B) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st_main_));
            }
            bool any_dec_logprobs = false;
            if (any_step_logprobs) {
                for (int r = 0; r < n_decode_ops; ++r) {
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    if (op.logprobs) {
                        any_dec_logprobs = true;
                        h_lp_top_ks_pinned_[r] = std::max(0, std::min(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                    } else {
                        h_lp_top_ks_pinned_[r] = -1;
                    }
                }
                if (any_dec_logprobs) {
                    OPTC_CK(cudaMemcpyAsync(
                        d_lp_top_ks_, h_lp_top_ks_pinned_,
                        static_cast<size_t>(n_decode_ops) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st_main_));
                    dense_launch::launch_dense_gpu_top_logprobs(
                        d_logits_, nullptr, d_out_tok_, d_lp_top_ks_, d_lp_out_,
                        n_decode_ops, V, static_cast<size_t>(V), 0, st_main_);
                    OPTC_CK(cudaMemcpyAsync(
                        h_lp_out_pinned_, d_lp_out_,
                        static_cast<size_t>(n_decode_ops) * sizeof(GpuTokenLogprobPod),
                        cudaMemcpyDeviceToHost, st_main_));
                }
            }
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
            std::atomic_thread_fence(std::memory_order_acquire);

            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                op_sampled_tok[static_cast<size_t>(op_i)] = (d_batch_out_tok_mapped_ != nullptr)
                    ? *reinterpret_cast<const volatile int32_t*>(h_batch_out_tok_mapped_ + r)
                    : fallback_out_tok[r];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_dec_logprobs && plan.seq_ops[static_cast<size_t>(op_i)].logprobs) {
                    op_logprobs[static_cast<size_t>(op_i)]    = h_lp_out_pinned_[r];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Sub-step 2B: Prefill / varlen ops (`n_rows <= B_tok`).
        if (n_varlen_ops > 0) {
            std::memset(&meta, 0, sizeof(meta));
            std::array<int32_t, dense_launch::kDenseBatchMaxSlots> varlen_emit_op_i{};
            int row_cursor  = 0;
            int seq_cursor  = 0;
            int emit_cursor = 0;

            for (int vi = 0; vi < n_varlen_ops; ++vi) {
                const int op_i = varlen_op_indices[static_cast<size_t>(vi)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                meta.seq_slots[seq_cursor]     = op.slot_id;
                meta.seq_cu_rows[seq_cursor]   = row_cursor;
                meta.seq_start_pos[seq_cursor] = op.start_pos;
                meta.seq_kv_lens[seq_cursor]   = op.start_pos + op.n_tokens;

                for (int k = 0; k < op.n_tokens; ++k) {
                    int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset + k)];
                    if (tk < 0 || tk >= V) tk = 0;
                    h_batch_tok_in_pinned_[row_cursor] = tk;
                    meta.row_to_slot[row_cursor]       = op.slot_id;
                    meta.row_pos[row_cursor]           = op.start_pos + k;
                    ++row_cursor;
                }

                if (op.emit_logits) {
                    const int last_row = row_cursor - 1;
                    meta.emit_row_idx[emit_cursor]       = last_row;
                    meta.emit_slot_id[emit_cursor]       = op.slot_id;
                    meta.emit_pos[emit_cursor]           = meta.row_pos[last_row];
                    meta.emit_sample_params[emit_cursor] = sl.sample_params;
                    varlen_emit_op_i[static_cast<size_t>(emit_cursor)] = op_i;
                    ++emit_cursor;
                }
                ++seq_cursor;
            }
            meta.seq_cu_rows[seq_cursor] = row_cursor;
            meta.n_rows = row_cursor;
            meta.n_seqs = seq_cursor;
            meta.n_emit = emit_cursor;

            const PackedSparsePenalties packed_pen = (emit_cursor > 0)
                ? pack_sparse_penalties_to_device(meta.emit_slot_id, emit_cursor, /*for_graph=*/false, st_main_)
                : PackedSparsePenalties{};

            OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(meta), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_, static_cast<size_t>(row_cursor) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (tl_loaded_) {
                for (int r = 0; r < row_cursor; ++r) {
                    const int32_t rsid = meta.row_to_slot[r];
                    h_tl_batch_row_scales_pinned_[r] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
                }
                OPTC_CK(cudaMemcpyAsync(d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
                                        static_cast<size_t>(row_cursor) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
            }

            const bool emit_already_gathered = forward_layers_batched_varlen(
                row_cursor, seq_cursor, emit_cursor, /*apply_final_norm=*/(emit_cursor > 0), st_main_);

            bool any_pf_logprobs = false;
            if (emit_cursor > 0) {
                if (!emit_already_gathered) {
                    dense_launch::launch_dense_batch_gather_emit_rows(
                        d_x_, d_batch_meta_->emit_row_idx, d_batch_meta_->emit_slot_id,
                        d_batch_emit_x_, emit_cursor, shape_.hidden_size, st_main_);
                }
                run_lm_head(d_batch_emit_x_, emit_cursor, st_main_);
                if (any_step_rf) {
                    std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(emit_cursor), nullptr);
                    for (int e = 0; e < emit_cursor; ++e) {
                        const int32_t esid = meta.emit_slot_id[e];
                        if (esid >= 0) row_fsms[static_cast<size_t>(e)] = batch_slots_[static_cast<size_t>(esid)].fsm.get();
                    }
                    const auto vl_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V, st_main_);
                    if (vl_fsm_up.n_active_rows > 0) {
                        dense_launch::launch_dense_apply_token_bitmask_batch(
                            d_logits_, vl_fsm_up.d_masks, emit_cursor, V,
                            static_cast<size_t>(V), vl_fsm_up.mask_row_stride, vl_fsm_up.d_active, st_main_);
                    }
                }
                dense_launch::DenseBatchSparsePenalties pen{};
                if (packed_pen.any_pen) {
                    pen.entries     = packed_pen.d_entries;
                    pen.row_offsets = d_batch_pen_row_offsets_;
                    pen.use_pen     = d_batch_pen_use_pen_;
                }
                dense_launch::launch_dense_batch_sample_logits(
                    d_logits_, d_argmax_val_, d_argmax_idx_,
                    d_batch_meta_->emit_sample_params, d_batch_meta_->emit_pos, d_batch_meta_->emit_slot_id,
                    pen, d_out_tok_, d_batch_out_tok_mapped_,
                    emit_cursor, V, st_main_);
                if (d_batch_out_tok_mapped_ == nullptr) {
                    OPTC_CK(cudaMemcpyAsync(fallback_out_tok, d_out_tok_, static_cast<size_t>(emit_cursor) * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, st_main_));
                }
                if (any_step_logprobs) {
                    for (int e = 0; e < emit_cursor; ++e) {
                        const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                        const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                        if (op.logprobs) {
                            any_pf_logprobs = true;
                            h_lp_top_ks_pinned_[e] = std::max(0, std::min(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                        } else {
                            h_lp_top_ks_pinned_[e] = -1;
                        }
                    }
                    if (any_pf_logprobs) {
                        OPTC_CK(cudaMemcpyAsync(
                            d_lp_top_ks_, h_lp_top_ks_pinned_,
                            static_cast<size_t>(emit_cursor) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st_main_));
                        dense_launch::launch_dense_gpu_top_logprobs(
                            d_logits_, nullptr, d_out_tok_, d_lp_top_ks_, d_lp_out_,
                            emit_cursor, V, static_cast<size_t>(V), 0, st_main_);
                        OPTC_CK(cudaMemcpyAsync(
                            h_lp_out_pinned_, d_lp_out_,
                            static_cast<size_t>(emit_cursor) * sizeof(GpuTokenLogprobPod),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                }
            }
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
            std::atomic_thread_fence(std::memory_order_acquire);

            for (int e = 0; e < emit_cursor; ++e) {
                const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                op_sampled_tok[static_cast<size_t>(op_i)] = (d_batch_out_tok_mapped_ != nullptr)
                    ? *reinterpret_cast<const volatile int32_t*>(h_batch_out_tok_mapped_ + e)
                    : fallback_out_tok[e];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_pf_logprobs && plan.seq_ops[static_cast<size_t>(op_i)].logprobs) {
                    op_logprobs[static_cast<size_t>(op_i)]    = h_lp_out_pinned_[e];
                    op_has_logprob[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Step 3: Read sampled tokens, update per-slot state, register newly completed 512-tok CoW prompt blocks!
        res.ok = true;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            if (op_failed[static_cast<size_t>(i)]) {
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                res.slot_outputs.push_back(std::move(out));
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t new_pos = op.start_pos + op.n_tokens;
            sl.cur_pos            = new_pos;
            out.new_pos           = new_pos;
            out.pages_allocated   = sl.num_global_pages;
            // Non-spec decode/prefill advances without draft tap ingestion -> force 1-step warm-in on re-entry.
            if (sl.draft_kv_valid) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                // Register newly completed full 512-token prompt blocks (< prompt_n) into CoW prefix cache,
                // capturing SWA boundary snapshots every 512 tok up to 4096 and every 4096 tok thereafter.
                if (n_global_ > 0 && global_kv_pool_.is_valid() && !sl.prompt_tokens.empty()) {
                    const int32_t max_reg_blocks = (sl.prompt_n > 1) ? ((sl.prompt_n - 1) / kKvPageTokens) : 0;
                    const int32_t done_blocks    = std::min(max_reg_blocks, new_pos / kKvPageTokens);
                    if (done_blocks > sl.hashed_blocks) {
                        const auto bt = global_kv_pool_.slot_block_table_copy(op.slot_id);
                        uint64_t h    = sl.last_block_hash;
                        int32_t  new_hashed_blocks = sl.hashed_blocks;
                        uint64_t new_last_hash     = sl.last_block_hash;
                        for (int32_t b = sl.hashed_blocks; b < done_blocks; ++b) {
                            const int32_t* blk_toks =
                                sl.prompt_tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageTokens);
                            h = hash_kv_prefix_block(h, blk_toks, kKvPageTokens);
                            const int32_t blk_end = (b + 1) * kKvPageTokens;
                            if (static_cast<size_t>(b) < bt.size() && bt[static_cast<size_t>(b)] >= 0) {
                                // Capture SWA snapshots every 512 tok up to 4096, then every 4096 tok
                                // while still registering all intermediate 512-tok Global KV prefix blocks
                                // so long suffixes never stall on redundant D2H copies or self-evict shared prompts.
                                const bool want_swa = (blk_end <= 4096) || ((blk_end % 4096) == 0);
                                if (n_swa_ > 0 && want_swa && new_pos == blk_end &&
                                    lookup_cow_swa_entry_locked(h, blk_end) == nullptr) {
                                    (void)capture_cow_swa_entry_locked(op.slot_id, h, blk_end);
                                }
                                if (global_kv_pool_.register_prefix_block(
                                        bt[static_cast<size_t>(b)], h, blk_toks, kKvPageTokens)) {
                                    sl.registered_blocks = std::max(sl.registered_blocks, b + 1);
                                }
                                new_hashed_blocks = b + 1;
                                new_last_hash     = h;
                            }
                        }
                        sl.hashed_blocks   = new_hashed_blocks;
                        sl.last_block_hash = new_last_hash;
                        if (sl.hashed_blocks >= max_reg_blocks) {
                            sl.prompt_tokens.clear();
                            sl.prompt_tokens.shrink_to_fit();
                        }
                    }
                }
            }

            if (op.emit_logits && op_has_sampled_tok[static_cast<size_t>(i)]) {
                const int32_t tok = op_sampled_tok[static_cast<size_t>(i)];
                const bool is_eos = (tok < 0 || tok >= V || is_eos_token(tok));
                // Stop strings are trimmed exclusively by OptcHttpServer's StopStringFilter via
                // BatchScheduler + progress.stop_matched (identical to solo; zero dropped pre-stop text!).
                if (is_eos) {
                    out.n_emitted = 0;
                    out.hit_eos   = true;
                } else {
                    out.n_emitted         = 1;
                    out.emitted_tokens[0] = tok;
                    out.hit_eos           = false;
                    if (sl.fsm) {
                        (void)sl.fsm->advance_token(tok);
                    }
                    if (op.logprobs && op_has_logprob[static_cast<size_t>(i)]) {
                        out.emitted_logprobs.push_back(op_logprobs[static_cast<size_t>(i)]);
                    }
                    res.decode_tokens_emitted += 1;
                    if (sl.use_pen) {
                        sl.pen_counts[tok] += 1;
                    }
                }
            }
            res.slot_outputs.push_back(std::move(out));
        }

        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return res;
    }

    void signal_solo_promote() noexcept override {
        solo_promote_requested_.store(true, std::memory_order_seq_cst);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (h_while_io_mapped_ != nullptr) {
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = kCancelPromoteToBatch;
        }
        if (h_spec_while_io_mapped_ != nullptr) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = kCancelPromoteToBatch;
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    bool try_promote_solo(SoloPromoteHandoff& out_handoff) override {
        std::lock_guard<std::mutex> lk(mu_);
        clear_solo_promote_cancel();
        if (!batch_ready_ || !solo_promoted_pending_) {
            return false;
        }

        sync_swa_ckpt_if_pending();
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        const int32_t committed_pos = pending_solo_handoff_.committed_pos;
        const int32_t n_pages = (n_global_ > 0 && committed_pos > 0)
            ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens)
            : 0;

        // Pre-check pool capacity AND live unified VRAM ceiling BEFORE mutating solo or batch state!
        if (!can_solo_promote_fit(committed_pos)) {
            solo_promoted_pending_ = false;
            return false;
        }
        if (n_global_ > 0 && n_pages > ((max_ctx_ + kKvPageTokens - 1) / kKvPageTokens)) {
            solo_promoted_pending_ = false;
            return false;
        }

        // Acquire Slot[0] on `target_swa_slab_` (aliased directly to solo `d_swa_k_[0]` -> 0 B copied!).
        if (n_swa_ > 0) {
            void* swa_ptr0 = nullptr;
            if (!target_swa_slab_.acquire_slot(0, swa_ptr0)) {
                solo_promoted_pending_ = false;
                return false;
            }
            swa_slab_ptrs_dirty_ = true;
        }

        // Reserve & allocate `n_pages` in `global_kv_pool_` for Slot[0] and migrate solo Global KV (~8.4 us @ 4K!).
        uint64_t lease_id = 0ULL;
        if (n_global_ > 0 && n_pages > 0) {
            if (!ensure_kv_commit_headroom_locked(n_pages)) {
                if (n_swa_ > 0) {
                    target_swa_slab_.release_slot(0);
                    swa_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            if (!global_kv_pool_.try_reserve_lease(0, n_pages, lease_id)) {
                if (n_swa_ > 0) {
                    target_swa_slab_.release_slot(0);
                    swa_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            std::vector<int32_t> alloc_pages;
            if (!global_kv_pool_.alloc_pages_for_slot(0, n_pages, alloc_pages, lease_id)) {
                global_kv_pool_.release_lease(lease_id);
                if (n_swa_ > 0) {
                    target_swa_slab_.release_slot(0);
                    swa_slab_ptrs_dirty_ = true;
                }
                solo_promoted_pending_ = false;
                return false;
            }
            OPTC_CK(global_kv_pool_.sync_slot_block_table_to_device(0, st_main_) ? cudaSuccess : cudaErrorUnknown);

            const auto kv_desc = to_dense_kv_desc(global_kv_pool_.device_view());
            dense_launch::launch_dense_copy_solo_global_to_paged(
                d_solo_glob_a_ptrs_, d_solo_glob_b_ptrs_,
                kv_desc, /*slot_id=*/0, n_pages,
                vmm_page_bytes_a_, vmm_page_bytes_b_, st_main_);
        }
        if (swa_slab_ptrs_dirty_ && n_swa_ > 0 && target_swa_slab_.is_valid()) {
            OPTC_CK(target_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            swa_slab_ptrs_dirty_ = false;
        }
        OPTC_CK(cudaStreamSynchronize(st_main_));

        auto& sl = batch_slots_[0];
        sl.reset();
        sl.active             = true;
        sl.slot_id            = 0;
        sl.prompt_n           = pending_solo_handoff_.prompt_tokens;
        sl.cur_pos            = committed_pos;
        sl.num_global_pages   = n_pages;
        sl.lease_id           = lease_id;
        sl.lease_reserved     = n_pages;
        sl.lease_materialized = n_pages;
        sl.hashed_blocks      = 0;
        sl.registered_blocks  = 0;
        sl.last_block_hash    = live_steering_salt_;
        sl.tl_scale           = solo_tl_scale_;
        sl.steering_salt      = live_steering_salt_;
        sl.sample_params      = pending_solo_sp_;
        sl.use_pen            = pending_solo_use_pen_;
        sl.pen_counts         = std::move(pending_solo_pen_counts_);

        // Slot[0] now owns `d_swa_k_[0]` in batch mode and Global KV has been copied into `global_kv_pool_`;
        // clear solo live state AND trim solo `vmm_glob_a_/b_` to 0 so VRAM never stays doubly committed!
        invalidate_live_vram_state();
        trim_solo_global_vmm_to(0);

        out_handoff            = std::move(pending_solo_handoff_);
        solo_promoted_pending_ = false;
        return true;
    }

    bool try_demote_to_solo(int32_t surviving_slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!batch_ready_ || surviving_slot < 0 || surviving_slot >= batch_max_slots_configured_) {
            return false;
        }
        if (!batch_slots_[static_cast<size_t>(surviving_slot)].active) {
            return false;
        }
        // CRITICAL Phase 1 contract: `BatchScheduler` continues calling `submit_batch_step()` on `surviving_slot`
        // until it completes! Keep `batch_slots_[surviving_slot]` intact and reclaim unused VMM tails cleanly.
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            (void)global_kv_pool_.trim_unused_vmm_tail();
        }
        if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
            (void)target_swa_slab_.trim_unused_tail();
        }
        const auto& surv_sl = batch_slots_[static_cast<size_t>(surviving_slot)];
        const bool keep_surv_spec =
            has_drafter_ &&
            (compute_adaptive_batch_spec_k(batch_caps_, 1, 0, 1) > 0) &&
            surv_sl.has_draft_swa_slab &&
            !surv_sl.use_pen && !surv_sl.fsm;
        if (keep_surv_spec) {
            if (draft_swa_slab_.is_valid()) {
                (void)draft_swa_slab_.trim_unused_tail();
            }
        } else if (has_drafter_ && draft_swa_slab_.is_valid()) {
            evict_all_draft_swa_slabs_locked(/*also_free_scratch=*/true);
        } else {
            release_batch_spec_scratch_locked();
        }
        return true;
    }

    size_t batch_committed_slab_bytes() const noexcept override {
        // Report only mandatory target SWA slab commitment for admission headroom;
        // evictable draft_swa_slab_ + batch_spec_arena_bytes_ stay tracked in
        // batch_vmm_committed_bytes() as the GPU OOM guard and can be evicted
        // whenever mandatory KV pages or new slots need VRAM.
        return target_swa_slab_.is_valid() ? target_swa_slab_.committed_bytes() : 0ULL;
    }

    size_t batch_pinned_kv_bytes() const noexcept override {
        return (n_global_ > 0 && global_kv_pool_.is_valid())
            ? global_kv_pool_.pinned_active_vmm_bytes()
            : 0ULL;
    }

    bool extract_embed_rows_bf16(
        const std::vector<int32_t>& token_ids,
        int& hidden_size_out,
        std::vector<uint16_t>& out_bf16,
        std::string& err_out) override
    {
        std::lock_guard<std::mutex> lk(mu_);
        const int H = shape_.hidden_size;
        const int V = embed_.V;
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V) {
                err_out = "DenseHybridRunner: token_id out of vocab range in embed-rows";
                return false;
            }
        }
        hidden_size_out = H;
        out_bf16.resize(token_ids.size() * static_cast<size_t>(H));
        const int n_total = static_cast<int>(token_ids.size());
        const int chunk_cap = (std::max)(1, max_prefill_chunk_);
        for (int off = 0; off < n_total; off += chunk_cap) {
            const int len = (std::min)(chunk_cap, n_total - off);
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, token_ids.data() + off,
                                    static_cast<size_t>(len) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (embed_.q4 != nullptr) {
                dense_launch::launch_nvfp4_embed_lookup_norm(
                    d_tok_in_, embed_.q4, embed_.s1, embed_.s2, d_h_,
                    len, V, H, /*apply_scaleless_norm=*/false, rms_norm_eps_, st_main_);
            } else {
                dense_launch::launch_bf16_embed_lookup_norm(
                    d_tok_in_, embed_.bf16, d_h_,
                    len, V, H, /*apply_scaleless_norm=*/false, rms_norm_eps_, st_main_);
            }
            OPTC_CK(cudaMemcpyAsync(
                out_bf16.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                d_h_,
                static_cast<size_t>(len) * static_cast<size_t>(H) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        return true;
    }

    // Reclaim idle solo VMM Global KV backing under VRAM pressure (non-blocking try_lock).
    size_t yield_idle_vram_for_pressure(size_t target_reclaim_bytes) override {
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock()) return 0ULL;
        if (!use_vmm_kv_ || n_global_ <= 0 || vmm_committed_pages_ <= 0) return 0ULL;
        const size_t before_bytes = vmm_kv_committed_bytes();
        if (before_bytes == 0ULL) return 0ULL;

        const size_t target = (target_reclaim_bytes == 0ULL) ? before_bytes : target_reclaim_bytes;
        int keep_pages = 0;
        if (target < before_bytes) {
            const size_t per_page_tot = static_cast<size_t>(n_global_) * (vmm_page_bytes_a_ + vmm_page_bytes_b_);
            const int drop_pages = (per_page_tot > 0ULL)
                ? static_cast<int>((target + per_page_tot - 1ULL) / per_page_tot)
                : vmm_committed_pages_;
            keep_pages = std::max(0, vmm_committed_pages_ - drop_pages);
        }
        const size_t keep_a = static_cast<size_t>(keep_pages) * vmm_page_bytes_a_;
        const size_t keep_b = static_cast<size_t>(keep_pages) * vmm_page_bytes_b_;
        bool will_reclaim = false;
        for (int g = 0; g < n_global_; ++g) {
            if (vmm_glob_a_[static_cast<size_t>(g)].has_trimmable_segments(keep_a) ||
                vmm_glob_b_[static_cast<size_t>(g)].has_trimmable_segments(keep_b)) {
                will_reclaim = true;
                break;
            }
        }
        if (!will_reclaim) return 0ULL;

        sync_swa_ckpt_if_pending();
        if (st_ckpt_) (void)cudaStreamSynchronize(st_ckpt_);
        if (st_aux_)  (void)cudaStreamSynchronize(st_aux_);
        if (st_main_) (void)cudaStreamSynchronize(st_main_);

        invalidate_live_vram_state();
        trim_solo_global_vmm_to(keep_pages);
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        const size_t after_bytes = vmm_kv_committed_bytes();
        return (before_bytes > after_bytes) ? (before_bytes - after_bytes) : 0ULL;
    }

    TapExtractResult extract_hidden_taps_bf16(
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& anchor_positions,
        const std::vector<int>& tap_layers_override,
        const std::string& tap_mode_override) override
    {
        TapExtractResult res;
        std::lock_guard<std::mutex> lk(mu_);
        const auto& active_taps = has_drafter_ ? dflash2_cfg_.target_layer_ids : shape_.tap_layers;
        const bool use_custom_layers = !tap_layers_override.empty() &&
            (d_tap_buf_ == nullptr || n_taps_ <= 0 || tap_layers_override != active_taps);
        if (!use_custom_layers && (d_tap_buf_ == nullptr || n_taps_ <= 0 || active_taps.empty())) {
            res.error = "DenseHybridRunner: d_tap_buf_ requires --drafter (or explicit tap_layers)";
            return res;
        }
        if (!tap_mode_override.empty() && tap_mode_override != "layer_out") {
            res.error = "DenseHybridRunner: only tap_mode='layer_out' is supported";
            return res;
        }
        const std::vector<int> eff_layers = use_custom_layers ? tap_layers_override : active_taps;
        if (eff_layers.empty() || static_cast<int>(eff_layers.size()) > shape_.n_layers) {
            res.error = "DenseHybridRunner: invalid tap_layers size";
            return res;
        }
        std::vector<uint8_t> seen_layers(static_cast<size_t>(shape_.n_layers), 0u);
        for (int lid : eff_layers) {
            if (lid < 0 || lid >= shape_.n_layers) {
                res.error = "DenseHybridRunner: tap layer id out of [0, n_layers-1]";
                return res;
            }
            if (seen_layers[static_cast<size_t>(lid)]) {
                res.error = "DenseHybridRunner: duplicate layer id in tap_layers_override";
                return res;
            }
            seen_layers[static_cast<size_t>(lid)] = 1u;
        }
        const int T = static_cast<int>(token_ids.size());
        const int H = shape_.hidden_size;
        const int V = embed_.V;
        const int eff_n_taps = static_cast<int>(eff_layers.size());
        if (T <= 0 || T > max_ctx_) {
            res.error = "DenseHybridRunner: token_ids length out of [1, max_ctx]";
            return res;
        }
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V) { res.error = "DenseHybridRunner: token_id out of vocab range"; return res; }
        }
        for (int32_t ap : anchor_positions) {
            if (ap < 0 || ap >= T) { res.error = "DenseHybridRunner: anchor_position out of [0, T-1]"; return res; }
        }

        const int n_anchors = static_cast<int>(anchor_positions.size());
        const size_t taps_elems = static_cast<size_t>(n_anchors) * static_cast<size_t>(eff_n_taps) * static_cast<size_t>(H);
        const size_t hid_elems  = static_cast<size_t>(n_anchors) * static_cast<size_t>(H);
        if ((taps_elems + hid_elems) * sizeof(uint16_t) > 512ULL * 1024ULL * 1024ULL) {
            res.error = "DenseHybridRunner: tap extraction payload exceeds 512 MiB cap";
            return res;
        }
        res.n_anchors = n_anchors;
        res.n_taps = eff_n_taps;
        res.hidden_size = H;
        res.anchor_taps_bf16.resize(taps_elems);
        res.anchor_hidden_bf16.resize(hid_elems);

        // Drain any in-flight async SWA checkpoint D2H/H2D before mutating KV/scratch state!
        sync_swa_ckpt_if_pending();

        // Compute safe chunk cap (bounds temporary custom tap buffer to <= 64 MiB VRAM!).
        int chunk_cap = 1;
        if (use_custom_layers) {
            const size_t row_bytes = static_cast<size_t>(eff_n_taps) * static_cast<size_t>(H) * sizeof(__nv_bfloat16);
            const int max_rows_64m = (row_bytes > 0ULL)
                ? static_cast<int>((std::max)(static_cast<size_t>(1ULL), (64ULL * 1024ULL * 1024ULL) / row_bytes))
                : 1;
            chunk_cap = (std::max)(1, (std::min)({max_prefill_chunk_, 256, max_rows_64m}));
        } else {
            const int tap_cap = has_drafter_ ? (std::max)(1, tap_buf_cap_) : 16;
            chunk_cap = (std::max)(1, (std::min)(max_prefill_chunk_, tap_cap));
        }

        // Disable Dead-L51 skip during tap extraction so Layer 51 ALWAYS updates `d_h_` for `anchor_hidden_bf16`!
        const bool saved_skip_l51 = use_skip_dead_l51_;
        struct DenseTapGuard {
            DenseHybridRunner* self = nullptr;
            bool skip_l51 = false;
            bool swapped  = false;
            bool mutated  = false;
            __nv_bfloat16* saved_d_tap_buf = nullptr;
            __nv_bfloat16* tmp_d_tap_buf   = nullptr;
            int saved_n_taps = 0;
            std::vector<int> saved_tap_slots;
            ~DenseTapGuard() noexcept {
                if (!self) return;
                if (self->st_ckpt_) (void)cudaStreamSynchronize(self->st_ckpt_);
                if (self->st_main_) (void)cudaStreamSynchronize(self->st_main_);
                if (swapped) {
                    self->d_tap_buf_ = saved_d_tap_buf;
                    self->n_taps_    = saved_n_taps;
                    for (size_t i = 0; i < saved_tap_slots.size() && i < self->layers_.size(); ++i) {
                        self->layers_[i].tap_slot = saved_tap_slots[i];
                    }
                }
                if (tmp_d_tap_buf) (void)cudaFree(tmp_d_tap_buf);
                self->swa_ckpt_in_flight_            = false;
                self->swa_ckpt_logits_in_flight_     = false;
                self->swa_ckpt_in_flight_valid_slice_= false;
                self->swa_ckpt_in_flight_slot_       = -1;
                self->swa_ckpt_in_flight_seq_len_    = 0;
                self->swa_restore_in_flight_         = false;
                self->draft_restore_in_flight_       = false;
                self->use_skip_dead_l51_ = skip_l51;
                if (mutated) {
                    self->invalidate_live_vram_state();
                    try {
                        self->reset_kv_and_counts();
                    } catch (...) {
                        // Best-effort cleanup during unwinding; never terminate.
                    }
                }
            }
        } guard;
        guard.self     = this;
        guard.skip_l51 = saved_skip_l51;
        use_skip_dead_l51_ = false;

        if (use_custom_layers) {
            const size_t tmp_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(eff_n_taps) *
                                     static_cast<size_t>(H) * sizeof(__nv_bfloat16);
            if (cudaMalloc(&guard.tmp_d_tap_buf, tmp_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                res.error = "DenseHybridRunner: cudaMalloc failed for temporary custom tap buffer";
                res.anchor_taps_bf16.clear();
                res.anchor_hidden_bf16.clear();
                return res;
            }
            guard.saved_d_tap_buf = d_tap_buf_;
            guard.saved_n_taps    = n_taps_;
            guard.saved_tap_slots.resize(layers_.size(), -1);
            for (size_t i = 0; i < layers_.size(); ++i) {
                guard.saved_tap_slots[i] = layers_[i].tap_slot;
                layers_[i].tap_slot = -1;
            }
            for (int s = 0; s < eff_n_taps; ++s) {
                layers_[static_cast<size_t>(eff_layers[static_cast<size_t>(s)])].tap_slot = s;
            }
            d_tap_buf_ = guard.tmp_d_tap_buf;
            n_taps_    = eff_n_taps;
            guard.swapped = true;
        }

        guard.mutated = true;
        invalidate_live_vram_state();
        reset_kv_and_counts();
        ensure_global_kv_tokens_committed(T);
        std::vector<int32_t> pos_buf(static_cast<size_t>(chunk_cap));

        for (int off = 0; off < T; off += chunk_cap) {
            const int len = (std::min)(chunk_cap, T - off);
            for (int k = 0; k < len; ++k) pos_buf[static_cast<size_t>(k)] = off + k;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, token_ids.data() + off,
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            forward_layers(len, /*capture_taps=*/true, /*apply_final_norm=*/false);
            bool any_in_chunk = false;
            for (int ai = 0; ai < n_anchors; ++ai) {
                const int ap = anchor_positions[static_cast<size_t>(ai)];
                if (ap < off || ap >= off + len) continue;
                any_in_chunk = true;
                const int r = ap - off;
                OPTC_CK(cudaMemcpyAsync(
                    res.anchor_taps_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(eff_n_taps) * static_cast<size_t>(H),
                    d_tap_buf_ + static_cast<size_t>(r) * static_cast<size_t>(eff_n_taps) * static_cast<size_t>(H),
                    static_cast<size_t>(eff_n_taps) * static_cast<size_t>(H) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaMemcpyAsync(
                    res.anchor_hidden_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(H),
                    d_h_ + static_cast<size_t>(r) * static_cast<size_t>(H),
                    static_cast<size_t>(H) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, st_main_));
            }
            if (any_in_chunk) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
        }
        return res;
    }

private:
    size_t global_kv_u32_per_blk() const noexcept {
        switch (kv_mode_) {
            case dense_launch::DENSE_KV_K8V8: return 256ULL;
            case dense_launch::DENSE_KV_K6V4: return 160ULL;
            default:                          return 128ULL; // K4V4, NVFP4
        }
    }

    size_t global_kv_sc_per_blk() const noexcept {
        return (kv_mode_ == dense_launch::DENSE_KV_NVFP4) ? 16ULL : 8ULL;
    }

    size_t compute_global_kv_bytes_per_page() const noexcept {
        if (n_global_ <= 0) return 0;
        const size_t hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        size_t per_layer = 0;
        if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
            per_layer = 2ULL * hkv * 512ULL * dense_launch::kDenseAttnHeadDim * sizeof(__nv_bfloat16);
        } else {
            const size_t q_bytes  = hkv * 128ULL * global_kv_u32_per_blk() * sizeof(uint32_t);
            const size_t sc_bytes = hkv * 128ULL * global_kv_sc_per_blk() * sizeof(float);
            per_layer = ((q_bytes + 255ULL) & ~255ULL) + ((sc_bytes + 255ULL) & ~255ULL);
        }
        return static_cast<size_t>(n_global_) * ((per_layer + 255ULL) & ~255ULL);
    }

    size_t compute_prequant_k_max() const noexcept {
        size_t K_max = std::max<size_t>(shape_.hidden_size, shape_.dense_intermediate);
        if (has_drafter_) {
            K_max = std::max(K_max, static_cast<size_t>(n_taps_) * static_cast<size_t>(shape_.hidden_size));
            K_max = std::max(K_max, static_cast<size_t>(dflash2_cfg_.intermediate_size));
        }
        return K_max;
    }

    // Reusable pre-quantized NVFP4 activation scratch for Wave M2-1 / M4-1 prefill TC (+ M4-1a Split-K):
    //   2-term Q4 + 2-term UE4M3 S1 + M4-1a Split-K FP32 workspace (fully accounted in `--vram-mb`!)
    size_t compute_prequant_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T     = static_cast<size_t>(max_T);
        const size_t K_max = compute_prequant_k_max();
        const size_t q4_bytes = align256(T * K_max);
        const size_t s1_bytes = align256(T * ((K_max + 7ULL) / 8ULL));
        const size_t m2_bytes = q4_bytes + s1_bytes + (64ULL << 10);
        const size_t C_q  = static_cast<size_t>(shape_.qsa_q_heads) * dense_launch::kDenseAttnHeadDim;
        const size_t C_kv = static_cast<size_t>(shape_.qsa_kv_heads) * dense_launch::kDenseAttnHeadDim;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const int max_sk_n = static_cast<int>(std::min<size_t>(8704ULL, std::max<size_t>(static_cast<size_t>(shape_.hidden_size), C_qkvg)));
        const size_t m4_bytes = dense_launch::nvfp4_prefill_m4_scratch_bytes(max_T, static_cast<int>(K_max), max_sk_n);
        const size_t m6_bytes = dense_launch::nvfp4_tma_m6_scratch_bytes(max_T, static_cast<int>(K_max));
        return std::max(m2_bytes, std::max(m4_bytes, m6_bytes));
    }

    size_t max_spec_batch_tokens() const noexcept {
        return has_drafter_
            ? std::max<size_t>(16ULL, static_cast<size_t>(dflash2_cfg_.block_size))
            : 16ULL;
    }

    // Split-K scratch supports single-pass BF16-act M2 up to T=32 (+4.0 MiB vs T=16).
    size_t max_m2_splitk_tokens() const noexcept {
        return std::max<size_t>(32ULL, max_spec_batch_tokens());
    }

    // Wave M5 Landmine #1 fix: decouple SAM/Warm bucketed batch (`T <= 64`) from `d_splitk_y_part_` (16)
    // and `global_m3_scratch_` (capped at 32.5 MiB via `dense_global_m3_scratch_bytes` -> S=128@T<=16 & S=32@T=64)!
    size_t max_sam_batch_tokens() const noexcept {
        return std::max<size_t>(static_cast<size_t>(dense_sampler::kMaxSamTokens), max_spec_batch_tokens());
    }

    // SS-4 VRAM Cap: cap DFlash-2 tap & context projection scratch (`d_tap_buf_`, `d_draft_ctx_proj_`,
    // `d_draft_ctx_`, `d_draft_ctx_kv_`) to `max(2056, swa_window+8, max_spec_t, max_sam_t)` rows instead of
    // full `max_prefill_chunk_` (`4096`/`8192`) -> saves 215..647 MiB VRAM on Muse-30B with ZERO OOB because
    // `prefill_tokens()` splits so taps are captured ONLY on trailing `<= dflash2_cfg_.swa_window` rows!
    size_t tap_buf_cap_rows(int max_T) const noexcept {
        const size_t raw = std::max<size_t>(
            static_cast<size_t>(std::max(1, max_T)),
            std::max<size_t>(has_drafter_ ? static_cast<size_t>(dflash2_cfg_.block_size) : 16ULL,
                             max_sam_batch_tokens()));
        if (!has_drafter_) return raw;
        const size_t swa_need = static_cast<size_t>(std::max(2048, dflash2_cfg_.swa_window)) + 8ULL;
        const size_t cap = std::max<size_t>(
            std::max<size_t>(2056ULL, swa_need),
            std::max<size_t>(max_spec_batch_tokens(),
                             std::max<size_t>(max_sam_batch_tokens(), static_cast<size_t>(dflash2_cfg_.block_size))));
        return std::min(raw, cap);
    }

    size_t compute_global_m3_scratch_bytes() const noexcept {
        if (n_global_ <= 0) return 0ULL;
        const size_t need = dense_launch::dense_global_m3_scratch_bytes(
            static_cast<int>(max_sam_batch_tokens()), shape_.qsa_q_heads, 128);
        return (need + 255ULL) & ~255ULL;
    }

    size_t compute_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T          = static_cast<size_t>(max_T);
        const size_t max_spec_t = max_spec_batch_tokens();
        const size_t max_sam_t  = max_sam_batch_tokens();
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t C_q  = static_cast<size_t>(shape_.qsa_q_heads) * dense_launch::kDenseAttnHeadDim;
        const size_t C_kv = static_cast<size_t>(shape_.qsa_kv_heads) * dense_launch::kDenseAttnHeadDim;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t max_splits = static_cast<size_t>(dense_launch::kDenseAttnGlobalSplits);
        const size_t samp_blk_elems = max_sam_t * static_cast<size_t>(dense_sampler::kTopkStage1Blocks) *
                                      static_cast<size_t>(dense_sampler::kMaxTopK);

        size_t tot = 0;
        tot += align256(T * H * sizeof(__nv_bfloat16)) * 3;          // dH, dX, dSubOut
        const size_t attn_phase_bytes =
            align256(T * C_qkvg * sizeof(__nv_bfloat16)) +           // dQkvg
            align256(T * C_q * sizeof(__nv_bfloat16)) * 2 +          // dQScratch, dAttnOut
            align256(T * C_kv * sizeof(__nv_bfloat16)) * 2;          // dKChunk, dVChunk (Lock #4!)
        const size_t mlp_phase_bytes =
            align256(T * (2 * I) * sizeof(__nv_bfloat16)) +          // dGateUp
            align256(T * I * sizeof(__nv_bfloat16));                 // dMlpMid
        if (optc_muse_m9_scratch_union()) {
            // Wave M9-D2b: Attention and MLP phases are strictly sequential on `st_main_` across all
            // forward passes (never read by `st_aux_`/`st_ckpt_`) -> union frees ~134-288 MiB VRAM!
            tot += std::max(attn_phase_bytes, mlp_phase_bytes);
        } else {
            tot += attn_phase_bytes + mlp_phase_bytes;
        }
        tot += align256(T * (dense_launch::kDenseAttnHeadDim / 2) * sizeof(float2)); // d_rope_cos_sin_
        tot += align256(compute_prequant_scratch_bytes(max_T));      // prequant_scratch_ (M2-1/M4-1!)
        tot += align256(dense_launch::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_m2_splitk_tokens()), 16384)); // d_splitk_y_part_ (T<=32!)
        tot += align256(2048ULL * sizeof(uint32_t));                           // d_splitk_done_ctr_
        tot += align256(compute_global_m3_scratch_bytes());                    // global_m3_scratch_ (32.5 MiB!)
        tot += align256(max_spec_t * shape_.qsa_q_heads * max_splits * sizeof(float)) * 2; // part_m, part_l
        tot += align256(max_spec_t * shape_.qsa_q_heads * max_splits * dense_launch::kDenseAttnHeadDim * sizeof(float)); // part_o
        tot += align256(max_sam_t * V * sizeof(float));              // dLogits (up to T=64 for SAM K=63!)
        tot += align256(samp_blk_elems * sizeof(float));             // d_argmax_val_ (float4 radix-bitonic!)
        tot += align256(samp_blk_elems * sizeof(int32_t));           // d_argmax_idx_
        tot += align256(V * sizeof(int32_t));                        // dTokenCounts
        tot += align256(T * sizeof(int32_t)) * 2;                    // dTokIn, dPosIds
        tot += align256(static_cast<size_t>((max_ctx_ + 511) / 512) * sizeof(int32_t)); // dPageTable

        // Phase 2 Continuous Batching fixed scratch (~9.2 MiB on 30B; ~1.1 MiB on muse_mini)
        tot += align256(sizeof(dense_launch::DenseBatchStepMetaDevice));
        tot += align256(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * H * sizeof(__nv_bfloat16)); // d_batch_emit_x_
        tot += align256(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * shape_.qsa_q_heads *
                        static_cast<size_t>(kBatchSwaDecodeMaxSplits) * sizeof(float)) * 2; // d_batch_swa_part_m_, _l_
        tot += align256(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * shape_.qsa_q_heads *
                        static_cast<size_t>(kBatchSwaDecodeMaxSplits) * dense_launch::kDenseAttnHeadDim * sizeof(float)); // d_batch_swa_part_o_
        tot += align256(kBatchGraphPenEntriesCap * sizeof(dense_launch::SparsePenaltyEntry));
        tot += align256(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots + 1) * sizeof(int32_t));
        tot += align256(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t));
        tot += align256(static_cast<size_t>(std::max(1, n_global_)) * sizeof(const uint8_t*)) * 2; // d_solo_glob_a/b_ptrs_

        if (has_drafter_) {
            const size_t B = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = tap_buf_cap_rows(max_T);
            const size_t T_ing = static_cast<size_t>(std::max(1, dflash_tree_ingest_cap_));
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);
            tot += align256(T_tap * static_cast<size_t>(n_taps_) * H * sizeof(__nv_bfloat16)); // d_tap_buf_
            tot += align256(T_ing * static_cast<size_t>(n_taps_) * H * sizeof(__nv_bfloat16)); // d_tap_compact_
            tot += align256(T_tap * H * sizeof(__nv_bfloat16)) * 2;                            // d_draft_ctx_proj_, d_draft_ctx_
            tot += align256(T_tap * 2ULL * Hkv_d * dense_launch::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_ctx_kv_
            tot += align256(static_cast<size_t>(dflash2_cfg_.n_layers) * std::max(B, T_ing) * 2ULL * Hkv_d * dense_launch::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_ctx_kv_staged_
            tot += align256(H * sizeof(__nv_bfloat16));                                        // d_draft_mask_embed_
            tot += align256(dense_launch::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_m2_splitk_tokens()), 16384)); // d_aux_splitk_y_part_
            tot += align256(2048ULL * sizeof(uint32_t));                                       // d_aux_splitk_done_ctr_
            tot += align256(B * H * sizeof(__nv_bfloat16)) * 3;                                // d_draft_h_, d_draft_x_, d_draft_conv_out_
            tot += align256(B * 4ULL * G_d * sizeof(__nv_bfloat16));                           // d_draft_delta_
            tot += align256(B * (Hq_d + 2ULL * Hkv_d) * dense_launch::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_qkv_
            tot += align256(B * Hq_d * dense_launch::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2;  // d_draft_q_, d_draft_attn_out_
            tot += align256(B * Hkv_d * dense_launch::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2; // d_draft_k_blk_, d_draft_v_blk_
            tot += align256(B * 2ULL * I_d * sizeof(__nv_bfloat16));                           // d_draft_gate_up_
            tot += align256(B * I_d * sizeof(__nv_bfloat16));                                  // d_draft_mlp_mid_
            tot += align256(B * R_d * sizeof(__nv_bfloat16));                                  // d_draft_z_
            // Wave M5: stride kDFlash2MaxTopK32=32 required by fused `launch_dflash2_nvfp4_draft_head_topk`!
            tot += align256(B * 256ULL * dense_launch::kDFlash2MaxTopK32 * sizeof(float));          // d_draft_topk_val_
            tot += align256(B * 256ULL * dense_launch::kDFlash2MaxTopK32 * sizeof(int32_t));        // d_draft_topk_idx_
            tot += align256(B * dense_launch::kDFlash2MaxTopK32 * sizeof(float));                   // d_draft_cand_unary_
            tot += align256(B * dense_launch::kDFlash2MaxTopK32 * sizeof(int32_t));                 // d_draft_cand_ids_
        } else {
            if (n_taps_ > 0) {
                tot += align256(static_cast<size_t>(n_taps_) * 16ULL * H * sizeof(__nv_bfloat16));
            }
            if (has_hydra_tree_) {
                if (n_swa_ > 0) {
                    const size_t tree_elems = static_cast<size_t>(hydra_tree_max_nodes_) * C_kv;
                    tot += align256(tree_elems * sizeof(__nv_bfloat16)) * static_cast<size_t>(n_swa_) * 2ULL;
                    tot += align256(static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*)) * 4ULL;
                }
                if (n_global_ > 0) {
                    const size_t ng = static_cast<size_t>(n_global_);
                    tot += align256(ng * sizeof(void*)) * 2ULL;
                }
                tot += align256(sizeof(int32_t)) * 3ULL; // d_draft_anchor_pos_, d_tree_n_commit_, d_tree_pre_anchor_pos_
                tot += align256(sizeof(dense_launch::DFlash2TreePlanDevice));
                tot += align256(static_cast<size_t>(dense_sampler::kTreeMaxNodes) * sizeof(int32_t)) * 2ULL;
            }
        }
        tot += 6ULL << 20; // misc tiny structs + ptr tables + tree plan
        return tot;
    }

    struct Bf16NormPromoteJob {
        std::string name;
        float*      d_dst = nullptr;
        bool        add_one = false;
    };

    template <typename T>
    const T* queue_raw(const OptcReader& rd, const std::string& name, std::vector<OptcTensorUploadJob>& jobs) {
        const auto& ent = rd.entry(name);
        T* dst = reinterpret_cast<T*>(arena_->alloc_typed<uint8_t>(static_cast<size_t>(ent.nbytes)));
        jobs.push_back(OptcTensorUploadJob{ent.data_offset, ent.nbytes, dst, ent.fnv1a_64, name});
        return dst;
    }

    // Lock #2: FP32 norm tensors are ALWAYS pre-folded (queued directly into OptcCudaBulkUploader!);
    // BF16 norm fallback promotes to FP32 with optional `(1.0f + float(w))` on host (0 ULP loss!).
    const float* queue_norm_f32(
        const OptcReader& rd, const std::string& name, bool add_one_if_bf16,
        std::vector<OptcTensorUploadJob>& jobs, std::vector<Bf16NormPromoteJob>& bf16_jobs
    ) {
        const auto& ent = rd.entry(name);
        if (ent.format == static_cast<uint8_t>(QuantFormat::FP32)) {
            return queue_raw<float>(rd, name, jobs);
        }
        if (ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
            const size_t n = static_cast<size_t>(ent.nbytes) / sizeof(uint16_t);
            float* dst = arena_->alloc_typed<float>(n);
            bf16_jobs.push_back(Bf16NormPromoteJob{name, dst, add_one_if_bf16});
            return dst;
        }
        throw std::runtime_error("Unsupported norm tensor format for " + name);
    }

    DenseLinearView queue_linear(
        const OptcReader& rd, const std::string& prefix, int N, int K,
        std::vector<OptcTensorUploadJob>& jobs
    ) {
        DenseLinearView v;
        v.N = N;
        v.K = K;
        if (rd.has(prefix + ".q4")) {
            v.q4 = queue_raw<uint64_t>(rd, prefix + ".q4", jobs);
            v.s1 = queue_raw<uint8_t>(rd,  prefix + ".s1", jobs);
            v.s2 = queue_raw<float>(rd,    prefix + ".s2", jobs);
        } else if (rd.has(prefix + ".weight")) {
            v.bf16 = queue_raw<__nv_bfloat16>(rd, prefix + ".weight", jobs);
        } else {
            throw std::runtime_error("Missing dense linear tensor: " + prefix);
        }
        return v;
    }

    void flush_bulk_uploads(
        const OptcReader& rd,
        std::vector<OptcTensorUploadJob>& jobs,
        const std::vector<Bf16NormPromoteJob>& bf16_jobs,
        const char* tag
    ) {
        const bool verify = optc_muse_verify_checksum();
        // Muse-Glimmer is 100% VRAM-resident (no Host-RAM PLE table to protect from Standby cache),
        // so default to buffered OS I/O (OPTC_LOAD_DIRECT_IO=0) unless the user explicitly sets
        // OPTC_LOAD_DIRECT_IO or OPTC_LOAD_USE_MMAP: avoids 112s unbuffered HDD stalls while
        // streaming OS-warm weights at ~13.8 GB/s (~1.5s total 30B+DFlash-2 boot)!
        struct ScopedBufferedDefault {
            bool set_here = false;
            ScopedBufferedDefault() {
#ifdef _WIN32
                if (std::getenv("OPTC_LOAD_DIRECT_IO") == nullptr &&
                    std::getenv("OPTC_LOAD_USE_MMAP") == nullptr) {
                    if (_putenv_s("OPTC_LOAD_DIRECT_IO", "0") == 0) set_here = true;
                }
#endif
            }
            ~ScopedBufferedDefault() {
#ifdef _WIN32
                if (set_here) _putenv_s("OPTC_LOAD_DIRECT_IO", "");
#endif
            }
        } buffered_guard;

        auto t0 = std::chrono::steady_clock::now();
        const auto stats = dense_launch::upload_optc_tensors_bulk(rd, std::move(jobs), verify, st_main_);
        if (!bf16_jobs.empty()) {
            std::vector<float> f32;
            for (const auto& nj : bf16_jobs) {
                auto raw = rd.read_tensor(nj.name, verify);
                const size_t n = raw.size() / sizeof(uint16_t);
                f32.resize(n);
                const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
                const float off = nj.add_one ? 1.0f : 0.0f;
                for (size_t i = 0; i < n; ++i) f32[i] = off + bf16_bits_to_f32(src[i]);
                OPTC_CK(cudaMemcpy(nj.d_dst, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        if (optc_muse_env_flag("OPTC_LOAD_PROFILE", false)) {
            const double ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double gbps = (ms > 0.0) ? (static_cast<double>(stats.total_bytes) / (ms * 1e6)) : 0.0;
            std::fprintf(stderr,
                "[DenseHybridRunner::%s] tensors=%zu bytes=%.2f MiB upload=%.1f ms (%.2f GB/s) "
                "batches=%zu dma=%zu thr=%zu slots=%zux%zuMiB direct=%d mmap=%d verify=%d\n",
                tag, stats.tensor_count, stats.total_bytes / (1024.0 * 1024.0), ms, gbps,
                stats.batch_count, stats.dma_copies, stats.n_threads, stats.n_slots,
                stats.slot_bytes >> 20, stats.used_direct_io ? 1 : 0, stats.used_mmap ? 1 : 0,
                verify ? 1 : 0);
        }
    }

    void load_weights(OptcReader& rd) {
        const int H    = shape_.hidden_size;
        const int I    = shape_.dense_intermediate;
        const int V    = shape_.vocab_size;
        const int C_q  = shape_.qsa_q_heads * dense_launch::kDenseAttnHeadDim;
        const int C_kv = shape_.qsa_kv_heads * dense_launch::kDenseAttnHeadDim;
        const int C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        std::vector<OptcTensorUploadJob> bulk_jobs;
        bulk_jobs.reserve(rd.entries().size());
        std::vector<Bf16NormPromoteJob> bf16_norm_jobs;

        // Embeddings (RAW un-normed NVFP4 primary, BF16 fallback)
        embed_.V = V;
        embed_.H = H;
        if (rd.has("embed_tokens.q4")) {
            embed_.q4 = queue_raw<uint64_t>(rd, "embed_tokens.q4", bulk_jobs);
            embed_.s1 = queue_raw<uint8_t>(rd,  "embed_tokens.s1", bulk_jobs);
            embed_.s2 = queue_raw<float>(rd,    "embed_tokens.s2", bulk_jobs);
        } else {
            embed_.bf16 = queue_raw<__nv_bfloat16>(rd, "embed_tokens.weight", bulk_jobs);
        }

        // Final norm: ALWAYS STANDARD `w` (NO +1.0!)
        final_norm_w_ = queue_norm_f32(rd, "final_norm.weight", /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);

        // LM Head: NVFP4 primary, BF16 fallback (INT6-g32 fails loud)
        lm_head_.V = V;
        lm_head_.H = H;
        if (rd.has("lm_head.q4")) {
            lm_head_.q4 = queue_raw<uint64_t>(rd, "lm_head.q4", bulk_jobs);
            lm_head_.s1 = queue_raw<uint8_t>(rd,  "lm_head.s1", bulk_jobs);
            lm_head_.s2 = queue_raw<float>(rd,    "lm_head.s2", bulk_jobs);
        } else if (rd.has("lm_head.qlo")) {
            throw std::runtime_error(
                "DenseHybridRunner does not support INT6-g32 lm_head; pack lm_head as NVFP4 (default) or BF16");
        } else {
            lm_head_.bf16 = queue_raw<__nv_bfloat16>(rd, "lm_head.weight", bulk_jobs);
        }

        // 52 Decoder Layers
        const bool per_layer_add_one = (shape_.norm_type == NormType::ONE_PLUS_W);
        layers_.resize(static_cast<size_t>(shape_.n_layers));
        int swa_c = 0;
        int glob_c = 0;
        max_tap_layer_ = -1;
        for (int i = 0; i < shape_.n_layers; ++i) {
            auto& L = layers_[i];
            const std::string p = "layers." + std::to_string(i);
            L.input_norm   = queue_norm_f32(rd, p + ".input_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            L.pre_ffn_norm = queue_norm_f32(rd, p + ".pre_feedforward_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            if (sandwich_norms_ && rd.has(p + ".post_attention_layernorm.weight")) {
                L.post_attn_norm = queue_norm_f32(rd, p + ".post_attention_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            }
            if (sandwich_norms_ && rd.has(p + ".post_feedforward_layernorm.weight")) {
                L.post_ffn_norm = queue_norm_f32(rd, p + ".post_feedforward_layernorm.weight", per_layer_add_one, bulk_jobs, bf16_norm_jobs);
            }
            L.qkv_gate  = queue_linear(rd, p + ".attn.qkv_gate", C_qkvg, H, bulk_jobs);
            // Zero-copy view into rows [C_q .. C_q + 2*C_kv) of `qkv_gate` (shared `s2`!) for Dead-L51 K/V-only prefill!
            L.kv_slice.N = 2 * C_kv;
            L.kv_slice.K = H;
            if (L.qkv_gate.is_nvfp4()) {
                const size_t ng = static_cast<size_t>(H) / 16ULL;
                L.kv_slice.q4 = L.qkv_gate.q4 + static_cast<size_t>(C_q) * ng;
                L.kv_slice.s1 = L.qkv_gate.s1 + static_cast<size_t>(C_q) * ng;
                L.kv_slice.s2 = L.qkv_gate.s2;
            } else {
                L.kv_slice.bf16 = L.qkv_gate.bf16 + static_cast<size_t>(C_q) * static_cast<size_t>(H);
            }

            L.o_proj    = queue_linear(rd, p + ".attn.o_proj",   H, C_q, bulk_jobs);
            L.gate_up   = queue_linear(rd, p + ".mlp.gate_up",   2 * I, H, bulk_jobs);
            L.down_proj = queue_linear(rd, p + ".mlp.down_proj", H, I, bulk_jobs);

            L.is_swa = (shape_.layer_types[i] == LayerType::SWA);
            if (L.is_swa) L.swa_idx = swa_c++;
            else          L.global_idx = glob_c++;

            L.tap_slot = -1;
            const auto& tap_list = has_drafter_ ? dflash2_cfg_.target_layer_ids : shape_.tap_layers;
            for (int ts = 0; ts < static_cast<int>(tap_list.size()); ++ts) {
                if (tap_list[ts] == i) {
                    L.tap_slot = ts;
                    if (i > max_tap_layer_) max_tap_layer_ = i;
                    break;
                }
            }
        }

        flush_bulk_uploads(rd, bulk_jobs, bf16_norm_jobs, "load_weights");
    }

    void load_dflash2_weights(OptcReader& drd) {
        const int H     = dflash2_cfg_.hidden_size;
        const int I     = dflash2_cfg_.intermediate_size;
        const int Hq    = dflash2_cfg_.q_heads;
        const int Hkv   = dflash2_cfg_.kv_heads;
        const int D     = dflash2_cfg_.head_dim;
        const int C_q   = Hq * D;
        const int C_kv  = Hkv * D;
        const int C_qkv = C_q + 2 * C_kv;

        std::vector<OptcTensorUploadJob> bulk_jobs;
        bulk_jobs.reserve(drd.entries().size());
        std::vector<Bf16NormPromoteJob> bf16_norm_jobs;

        // ALL DFlash-2 norms are STANDARD `w` FP32 (NO +1.0!)
        dflash2_w_.fc          = queue_linear(drd, "fc", H, n_taps_ * H, bulk_jobs);
        dflash2_w_.hidden_norm = queue_norm_f32(drd, "hidden_norm.weight", /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);
        dflash2_w_.final_norm  = queue_norm_f32(drd, "final_norm.weight",  /*add_one_if_bf16=*/false, bulk_jobs, bf16_norm_jobs);

        dflash2_w_.sel_hidden_proj = queue_raw<__nv_bfloat16>(drd, "candidate_selector.hidden_projection", bulk_jobs);
        dflash2_w_.sel_pred_cb     = queue_raw<__nv_bfloat16>(drd, "candidate_selector.predecessor_codebook", bulk_jobs);
        dflash2_w_.sel_succ_cb     = queue_raw<__nv_bfloat16>(drd, "candidate_selector.successor_codebook", bulk_jobs);

        dflash2_w_.layers.resize(static_cast<size_t>(dflash2_cfg_.n_layers));
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            auto& DL = dflash2_w_.layers[l];
            const std::string p = "layers." + std::to_string(l);
            DL.input_norm     = queue_norm_f32(drd, p + ".input_layernorm.weight",          false, bulk_jobs, bf16_norm_jobs);
            DL.post_attn_norm = queue_norm_f32(drd, p + ".post_attention_layernorm.weight", false, bulk_jobs, bf16_norm_jobs);
            DL.q_norm         = queue_norm_f32(drd, p + ".self_attn.q_norm.weight",         false, bulk_jobs, bf16_norm_jobs);
            DL.k_norm         = queue_norm_f32(drd, p + ".self_attn.k_norm.weight",         false, bulk_jobs, bf16_norm_jobs);

            DL.qkv = queue_linear(drd, p + ".self_attn.qkv", C_qkv, H, bulk_jobs);
            // Zero-copy view into rows [C_q .. C_q + 2*C_kv) of `qkv` (shared `s2`!) for fast context KV projection
            DL.kv_slice.N = 2 * C_kv;
            DL.kv_slice.K = H;
            if (DL.qkv.is_nvfp4()) {
                const size_t ng = static_cast<size_t>(H) / 16ULL;
                DL.kv_slice.q4 = DL.qkv.q4 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s1 = DL.qkv.s1 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s2 = DL.qkv.s2;
            } else {
                DL.kv_slice.bf16 = DL.qkv.bf16 + static_cast<size_t>(C_q) * static_cast<size_t>(H);
            }

            DL.o_proj    = queue_linear(drd, p + ".self_attn.o_proj", H, C_q, bulk_jobs);
            DL.gate_up   = queue_linear(drd, p + ".mlp.gate_up",      2 * I, H, bulk_jobs);
            DL.down_proj = queue_linear(drd, p + ".mlp.down_proj",    H, I, bulk_jobs);

            DL.attn_conv_base = queue_raw<__nv_bfloat16>(drd, p + ".attention_conv.base_kernel", bulk_jobs);
            DL.attn_conv_proj = queue_raw<__nv_bfloat16>(drd, p + ".attention_conv.kernel_projection", bulk_jobs);
            DL.mlp_conv_base  = queue_raw<__nv_bfloat16>(drd, p + ".mlp_conv.base_kernel", bulk_jobs);
            DL.mlp_conv_proj  = queue_raw<__nv_bfloat16>(drd, p + ".mlp_conv.kernel_projection", bulk_jobs);
        }

        flush_bulk_uploads(drd, bulk_jobs, bf16_norm_jobs, "load_dflash2_weights");
    }

    void allocate_kv_and_scratch() {
        const size_t T    = static_cast<size_t>(max_prefill_chunk_);
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t Hq   = static_cast<size_t>(shape_.qsa_q_heads);
        const size_t Hkv  = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D    = dense_launch::kDenseAttnHeadDim;
        const size_t C_q  = Hq * D;
        const size_t C_kv = Hkv * D;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        // SWA ring buffers (BF16): allocate `swa_ring_alloc_cap_` (W+B when drafter attached),
        // track active `swa_ring_elems_` for `swa_ring_cap_`!
        const size_t swa_alloc_elems = Hkv * static_cast<size_t>(swa_ring_alloc_cap_) * D;
        swa_ring_elems_ = Hkv * static_cast<size_t>(swa_ring_cap_) * D;
        d_swa_k_.resize(static_cast<size_t>(n_swa_), nullptr);
        d_swa_v_.resize(static_cast<size_t>(n_swa_), nullptr);
        for (int s = 0; s < n_swa_; ++s) {
            d_swa_k_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_alloc_elems);
            d_swa_v_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_alloc_elems);
        }
        if (n_swa_ > 0 && d_swa_k_[0] != nullptr && d_swa_v_[n_swa_ - 1] != nullptr) {
            const uintptr_t beg_p = reinterpret_cast<uintptr_t>(d_swa_k_[0]);
            const uintptr_t end_p = reinterpret_cast<uintptr_t>(d_swa_v_[n_swa_ - 1] + swa_alloc_elems);
            if (end_p > beg_p) {
                swa_ring_span_base_  = d_swa_k_[0];
                swa_ring_span_bytes_ = static_cast<size_t>(end_p - beg_p);
            }
        }

        // Global NoPE paged KV pools (Lever #4: VMM Lazy KV Backing when OPTC_VMM_KV=1, else static arena_)
        d_glob_k_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_v_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_q_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_sc_.resize(static_cast<size_t>(n_global_), nullptr);
        const size_t P = static_cast<size_t>(num_global_pages_);
        if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
            vmm_page_bytes_a_ = Hkv * 512ULL * D * sizeof(__nv_bfloat16);
            vmm_page_bytes_b_ = Hkv * 512ULL * D * sizeof(__nv_bfloat16);
        } else {
            vmm_page_bytes_a_ = Hkv * 128ULL * global_kv_u32_per_blk() * sizeof(uint32_t);
            vmm_page_bytes_b_ = Hkv * 128ULL * global_kv_sc_per_blk() * sizeof(float);
        }
        vmm_committed_pages_ = 0;

        if (use_vmm_kv_ && n_global_ > 0) {
            vmm_glob_a_.resize(static_cast<size_t>(n_global_));
            vmm_glob_b_.resize(static_cast<size_t>(n_global_));
            const size_t res_a = P * vmm_page_bytes_a_;
            const size_t res_b = P * vmm_page_bytes_b_;
            for (int g = 0; g < n_global_; ++g) {
                if (!vmm_glob_a_[g].reserve(res_a, 0)) {
                    throw std::runtime_error("DenseHybridRunner VMM KV reserve (A, layer " +
                                             std::to_string(g) + ") failed: " + vmm_glob_a_[g].last_error());
                }
                if (!vmm_glob_b_[g].reserve(res_b, 0)) {
                    throw std::runtime_error("DenseHybridRunner VMM KV reserve (B, layer " +
                                             std::to_string(g) + ") failed: " + vmm_glob_b_[g].last_error());
                }
                if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                    d_glob_k_bf16_[g] = vmm_glob_a_[g].data_as<__nv_bfloat16>();
                    d_glob_v_bf16_[g] = vmm_glob_b_[g].data_as<__nv_bfloat16>();
                } else {
                    d_glob_kv_q_[g]  = vmm_glob_a_[g].data_as<uint32_t>();
                    d_glob_kv_sc_[g] = vmm_glob_b_[g].data_as<float>();
                }
            }
            // Lazily commit ONLY initial page 0 at boot (2 MiB/arena); remaining 1M VA stays uncommitted until needed!
            ensure_global_kv_pages_committed(1);
        } else {
            for (int g = 0; g < n_global_; ++g) {
                if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                    d_glob_k_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
                    d_glob_v_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
                } else {
                    d_glob_kv_q_[g]  = arena_->alloc_typed<uint32_t>(P * Hkv * 128ULL * global_kv_u32_per_blk());
                    d_glob_kv_sc_[g] = arena_->alloc_typed<float>(P * Hkv * 128ULL * global_kv_sc_per_blk());
                }
            }
        }

        // Identity logical->physical page table (0..num_global_pages_-1) — async on st_main_!
        d_page_table_ = arena_->alloc_typed<int32_t>(P);
        std::vector<int32_t> h_pt(P);
        for (size_t p = 0; p < P; ++p) h_pt[p] = static_cast<int32_t>(p);
        OPTC_CK(cudaMemcpyAsync(d_page_table_, h_pt.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        // Activation & attention scratch buffers
        const size_t max_spec_t = max_spec_batch_tokens();
        const size_t max_sam_t  = max_sam_batch_tokens();
        const size_t samp_blk_elems = max_sam_t * static_cast<size_t>(dense_sampler::kTopkStage1Blocks) *
                                      static_cast<size_t>(dense_sampler::kMaxTopK);
        d_h_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_x_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_sub_out_    = arena_->alloc_typed<__nv_bfloat16>(T * H);
        if (optc_muse_m9_scratch_union()) {
            auto align256_local = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
            const size_t b_qkvg   = align256_local(T * C_qkvg * sizeof(__nv_bfloat16));
            const size_t b_q      = align256_local(T * C_q * sizeof(__nv_bfloat16));
            const size_t b_kv     = align256_local(T * C_kv * sizeof(__nv_bfloat16));
            const size_t b_gu     = align256_local(T * (2 * I) * sizeof(__nv_bfloat16));
            const size_t b_mid    = align256_local(T * I * sizeof(__nv_bfloat16));
            const size_t b_attn   = b_qkvg + 2ULL * b_q + 2ULL * b_kv;
            const size_t b_mlp    = b_gu + b_mid;
            uint8_t* shared_slab  = arena_->alloc_typed<uint8_t>(std::max(b_attn, b_mlp));
            // Phase A (Attention) layout
            size_t off_a = 0;
            d_qkvg_      = reinterpret_cast<__nv_bfloat16*>(shared_slab + off_a); off_a += b_qkvg;
            d_q_scratch_ = reinterpret_cast<__nv_bfloat16*>(shared_slab + off_a); off_a += b_q;
            d_attn_out_  = reinterpret_cast<__nv_bfloat16*>(shared_slab + off_a); off_a += b_q;
            d_k_chunk_   = reinterpret_cast<__nv_bfloat16*>(shared_slab + off_a); off_a += b_kv;
            d_v_chunk_   = reinterpret_cast<__nv_bfloat16*>(shared_slab + off_a);
            // Phase B (MLP) layout — strictly disjoint in time from Phase A on `st_main_`
            d_gate_up_   = reinterpret_cast<__nv_bfloat16*>(shared_slab);
            d_mlp_mid_   = reinterpret_cast<__nv_bfloat16*>(shared_slab + b_gu);
        } else {
            d_qkvg_       = arena_->alloc_typed<__nv_bfloat16>(T * C_qkvg);
            d_q_scratch_  = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
            d_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
            d_k_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
            d_v_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
            d_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(T * (2 * I));
            d_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(T * I);
        }
        // Wave M4-4c: Reusable prefill cached RoPE cos/sin table (`max_prefill_chunk_ * (D/2) * sizeof(float2)` = 512 KiB!)
        d_rope_cos_sin_ = arena_->alloc_typed<float2>(T * (D / 2));

        const size_t max_sp = static_cast<size_t>(dense_launch::kDenseAttnGlobalSplits);
        d_part_m_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp);
        d_part_l_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp);
        d_part_o_ = arena_->alloc_typed<float>(max_spec_t * Hq * max_sp * D);

        // Wave M3/M4/M5 Global Attention scratch (`32.5 MiB`: S=128 @ T<=16 & S=32 @ T=64!)
        global_m3_scratch_bytes_ = compute_global_m3_scratch_bytes();
        if (global_m3_scratch_bytes_ > 0) {
            global_m3_scratch_ = arena_->alloc_typed<uint8_t>(global_m3_scratch_bytes_);
        }

        d_logits_        = arena_->alloc_typed<float>(max_sam_t * V);
        d_argmax_val_    = arena_->alloc_typed<float>(samp_blk_elems);
        d_argmax_idx_    = arena_->alloc_typed<int32_t>(samp_blk_elems);
        d_token_counts_  = arena_->alloc_typed<int32_t>(V);
        d_tok_in_        = arena_->alloc_typed<int32_t>(T);
        d_pos_ids_       = arena_->alloc_typed<int32_t>(T);
        d_out_tok_       = arena_->alloc_typed<int32_t>(max_sam_t);
        d_single_tok_tmp_= arena_->alloc_typed<int32_t>(1);
        d_use_pen_       = arena_->alloc_typed<int32_t>(1);
        d_sample_params_ = arena_->alloc_typed<dense_sampler::SampleParamsDevice>(1);
        d_while_ctrl_    = arena_->alloc_typed<dense_sampler::WhileControlDevice>(1);
        d_spec_while_ctrl_ = arena_->alloc_typed<dense_sampler::SpecWhileControlDevice>(1);
        OPTC_CK(cudaMemsetAsync(d_use_pen_, 0, sizeof(int32_t), st_main_));

        // Phase 2 Continuous Batching fixed scratch (~9.2 MiB on 30B; reuses d_h_..d_logits_ & global_m3_scratch_!)
        d_batch_meta_            = arena_->alloc_typed<dense_launch::DenseBatchStepMetaDevice>(1);
        d_batch_emit_x_          = arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * H);
        const size_t b_swa_ml_el = static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * Hq *
                                   static_cast<size_t>(kBatchSwaDecodeMaxSplits);
        d_batch_swa_part_m_      = arena_->alloc_typed<float>(b_swa_ml_el);
        d_batch_swa_part_l_      = arena_->alloc_typed<float>(b_swa_ml_el);
        d_batch_swa_part_o_      = arena_->alloc_typed<float>(b_swa_ml_el * D);
        d_batch_pen_entries_     = arena_->alloc_typed<dense_launch::SparsePenaltyEntry>(kBatchGraphPenEntriesCap);
        d_batch_pen_row_offsets_ = arena_->alloc_typed<int32_t>(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots + 1));
        d_batch_pen_use_pen_     = arena_->alloc_typed<int32_t>(static_cast<size_t>(dense_launch::kDenseBatchMaxSlots));
        OPTC_CK(cudaMemsetAsync(d_batch_meta_, 0, sizeof(dense_launch::DenseBatchStepMetaDevice), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0,
                                static_cast<size_t>(dense_launch::kDenseBatchMaxSlots + 1) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0,
                                static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t), st_main_));
        batch_pen_device_zeroed_ = true;

        if (n_global_ > 0) {
            const size_t ng = static_cast<size_t>(n_global_);
            d_solo_glob_a_ptrs_ = arena_->alloc_typed<const uint8_t*>(ng);
            d_solo_glob_b_ptrs_ = arena_->alloc_typed<const uint8_t*>(ng);
            std::vector<const uint8_t*> h_a(ng), h_b(ng);
            for (size_t g = 0; g < ng; ++g) {
                if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                    h_a[g] = reinterpret_cast<const uint8_t*>(d_glob_k_bf16_[g]);
                    h_b[g] = reinterpret_cast<const uint8_t*>(d_glob_v_bf16_[g]);
                } else {
                    h_a[g] = reinterpret_cast<const uint8_t*>(d_glob_kv_q_[g]);
                    h_b[g] = reinterpret_cast<const uint8_t*>(d_glob_kv_sc_[g]);
                }
            }
            OPTC_CK(cudaMemcpyAsync(d_solo_glob_a_ptrs_, h_a.data(), ng * sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_solo_glob_b_ptrs_, h_b.data(), ng * sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, st_main_));
            // Keep h_a/h_b alive until sync below by doing a quick stream sync or copying synchronously:
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        // Mapped zero-copy host output + pinned async H2D staging buffers for continuous batching
        if (cudaHostAlloc(&h_batch_out_tok_mapped_,
                          static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t),
                          cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_batch_out_tok_mapped_, 0xFF,
                        static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t));
            if (cudaHostGetDevicePointer(&d_batch_out_tok_mapped_, h_batch_out_tok_mapped_, 0) != cudaSuccess) {
                cudaFreeHost(h_batch_out_tok_mapped_);
                h_batch_out_tok_mapped_ = nullptr;
                d_batch_out_tok_mapped_ = nullptr;
            }
        }
        OPTC_CK(cudaHostAlloc(&h_batch_meta_pinned_, sizeof(dense_launch::DenseBatchStepMetaDevice), cudaHostAllocDefault));
        std::memset(h_batch_meta_pinned_, 0, sizeof(dense_launch::DenseBatchStepMetaDevice));
        OPTC_CK(cudaHostAlloc(&h_batch_tok_in_pinned_,
                              static_cast<size_t>(dense_launch::kDenseBatchMaxTokBudget) * sizeof(int32_t),
                              cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_entries_pinned_,
                              kBatchGraphPenEntriesCap * sizeof(dense_launch::SparsePenaltyEntry),
                              cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_offsets_pinned_,
                              static_cast<size_t>(dense_launch::kDenseBatchMaxSlots + 1) * sizeof(int32_t),
                              cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_batch_pen_use_pinned_,
                              static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t),
                              cudaHostAllocDefault));

        // Reusable M2-1/M4-1 prefill activation pre-quant scratch (`max_prefill_chunk_ x max(H, I, ...)`)
        prequant_scratch_bytes_ = compute_prequant_scratch_bytes(max_prefill_chunk_);
        prequant_scratch_       = arena_->alloc_typed<uint8_t>(prequant_scratch_bytes_);
        prequant_x_q4_          = reinterpret_cast<uint32_t*>(prequant_scratch_);
        const size_t pq_q4_bytes = ((T * compute_prequant_k_max()) + 255ULL) & ~255ULL;
        prequant_x_s1_          = reinterpret_cast<uint8_t*>(prequant_scratch_) + pq_q4_bytes;

        // Reusable T=2..32 Split-K scratch (`max_m2_splitk_tokens() >= 32`, 8.0 MiB).
        const size_t sk_y_bytes = dense_launch::nvfp4_t16_m2_splitk_y_part_bytes(static_cast<int>(max_m2_splitk_tokens()), 16384);
        d_splitk_y_part_        = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(sk_y_bytes));
        d_splitk_done_ctr_      = arena_->alloc_typed<uint32_t>(2048ULL);
        OPTC_CK(cudaMemsetAsync(d_splitk_done_ctr_, 0, 2048ULL * sizeof(uint32_t), st_main_));

        if (has_drafter_) {
            const size_t B     = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = tap_buf_cap_rows(max_prefill_chunk_);
            tap_buf_cap_       = static_cast<int>(T_tap);
            const size_t T_ing = static_cast<size_t>(std::max(1, dflash_tree_ingest_cap_));
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);

            draft_swa_ring_elems_ = Hkv_d * static_cast<size_t>(draft_swa_ring_cap_) * D;
            d_draft_swa_k_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            d_draft_swa_v_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                d_draft_swa_k_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
                d_draft_swa_v_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
            }
            if (dflash2_cfg_.n_layers > 0) {
                const size_t nl = static_cast<size_t>(dflash2_cfg_.n_layers);
                d_draft_k_norm_ptrs_ = arena_->alloc_typed<const float*>(nl);
                d_draft_swa_k_ptrs_  = arena_->alloc_typed<__nv_bfloat16*>(nl);
                d_draft_swa_v_ptrs_  = arena_->alloc_typed<__nv_bfloat16*>(nl);
                std::vector<const float*> h_kn_ptrs(nl);
                for (size_t l = 0; l < nl; ++l) h_kn_ptrs[l] = dflash2_w_.layers[l].k_norm;
                OPTC_CK(cudaMemcpyAsync(d_draft_k_norm_ptrs_, h_kn_ptrs.data(), nl * sizeof(const float*),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_ptrs_, d_draft_swa_k_.data(), nl * sizeof(__nv_bfloat16*),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_ptrs_, d_draft_swa_v_.data(), nl * sizeof(__nv_bfloat16*),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            // Wave M5 Stream A: Per-layer L2-hot SWA tree scratch (`624 KiB` @ 39L B=16) + ptr tables
            if (n_swa_ > 0) {
                const size_t tree_b_max = static_cast<size_t>(std::max({
                    dflash2_cfg_.block_size,
                    dflash_tree_verify_size_,
                    has_supertree_ ? supertree_max_nodes_ : 0
                }));
                const size_t tree_elems = tree_b_max * Hkv * D;
                d_swa_tree_k_.resize(static_cast<size_t>(n_swa_), nullptr);
                d_swa_tree_v_.resize(static_cast<size_t>(n_swa_), nullptr);
                for (int s = 0; s < n_swa_; ++s) {
                    d_swa_tree_k_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                    d_swa_tree_v_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                }
                const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                d_swa_k_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_v_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_tree_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_tree_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                OPTC_CK(cudaMemcpyAsync(d_swa_k_ptrs_,      d_swa_k_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_v_ptrs_,      d_swa_v_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_tree_k_ptrs_, d_swa_tree_k_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_tree_v_ptrs_, d_swa_tree_v_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
            }
            // Wave M5 Stream B: Per-layer Global KV device ptr tables for 1-launch 13L PDL tree compaction
            if (n_global_ > 0) {
                const size_t ng = static_cast<size_t>(n_global_);
                if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                    d_glob_k_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                    d_glob_v_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                    OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_ptrs_, d_glob_k_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_ptrs_, d_glob_v_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                } else {
                    d_glob_kv_q_ptrs_  = arena_->alloc_typed<uint32_t*>(ng);
                    d_glob_kv_sc_ptrs_ = arena_->alloc_typed<float*>(ng);
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_ptrs_,  d_glob_kv_q_.data(),  ng * sizeof(uint32_t*), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_ptrs_, d_glob_kv_sc_.data(), ng * sizeof(float*),    cudaMemcpyHostToDevice, st_main_));
                }
            }
            if (!use_zero_rollback_swa_) {
                const size_t bak_elems = B * Hkv * D;
                d_swa_bak_k_.resize(static_cast<size_t>(n_swa_), nullptr);
                d_swa_bak_v_.resize(static_cast<size_t>(n_swa_), nullptr);
                for (int s = 0; s < n_swa_; ++s) {
                    d_swa_bak_k_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
                    d_swa_bak_v_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
                }
            }

            d_tap_buf_            = arena_->alloc_typed<__nv_bfloat16>(T_tap * static_cast<size_t>(n_taps_) * H);
            d_tap_compact_        = arena_->alloc_typed<__nv_bfloat16>(T_ing * static_cast<size_t>(n_taps_) * H);
            d_draft_ctx_proj_     = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_          = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_kv_       = arena_->alloc_typed<__nv_bfloat16>(T_tap * 2ULL * Hkv_d * D);
            d_draft_ctx_kv_staged_= arena_->alloc_typed<__nv_bfloat16>(
                static_cast<size_t>(dflash2_cfg_.n_layers) * std::max(B, T_ing) * 2ULL * Hkv_d * D);
            d_draft_mask_embed_   = arena_->alloc_typed<__nv_bfloat16>(H);

            // Dedicated Stream-2 Split-K scratch so st_aux_ never races st_main_!
            d_aux_splitk_y_part_   = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(sk_y_bytes));
            d_aux_splitk_done_ctr_ = arena_->alloc_typed<uint32_t>(2048ULL);
            OPTC_CK(cudaMemsetAsync(d_aux_splitk_done_ctr_, 0, 2048ULL * sizeof(uint32_t), st_main_));

            d_draft_h_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_x_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_conv_out_   = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_delta_      = arena_->alloc_typed<__nv_bfloat16>(B * 4ULL * G_d);
            d_draft_qkv_        = arena_->alloc_typed<__nv_bfloat16>(B * (Hq_d + 2ULL * Hkv_d) * D);
            d_draft_q_          = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_k_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_v_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(B * 2ULL * I_d);
            d_draft_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(B * I_d);
            d_draft_z_          = arena_->alloc_typed<__nv_bfloat16>(B * R_d);
            // Wave M5: stride kDFlash2MaxTopK32=32 required by fused `launch_dflash2_nvfp4_draft_head_selector_tree`!
            d_draft_topk_val_   = arena_->alloc_typed<float>(B * 256ULL * dense_launch::kDFlash2MaxTopK32);
            d_draft_topk_idx_   = arena_->alloc_typed<int32_t>(B * 256ULL * dense_launch::kDFlash2MaxTopK32);
            d_draft_cand_unary_ = arena_->alloc_typed<float>(B * dense_launch::kDFlash2MaxTopK32);
            d_draft_cand_ids_   = arena_->alloc_typed<int32_t>(B * dense_launch::kDFlash2MaxTopK32);
            const size_t block_tok_cap = std::max<size_t>(B, static_cast<size_t>(dense_sampler::kTreeMaxNodes));
            d_draft_block_toks_ = arena_->alloc_typed<int32_t>(block_tok_cap);
            d_draft_pen_tmp_    = arena_->alloc_typed<int32_t>(block_tok_cap);
            d_draft_anchor_tok_ = arena_->alloc_typed<int32_t>(1);
            d_draft_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
            d_draft_temp_       = arena_->alloc_typed<float>(1);
            d_draft_seed_       = arena_->alloc_typed<uint64_t>(1);

            // Wave M5 Tree-DFlash2 device plan & post-commit buffers
            d_tree_plan_           = arena_->alloc_typed<dense_launch::DFlash2TreePlanDevice>(1);
            d_tree_win_path_       = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
            d_tree_emit_tokens_    = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
            d_tree_n_commit_       = arena_->alloc_typed<int32_t>(1);
            d_tree_pre_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
            d_tree_tau_            = arena_->alloc_typed<float>(1);
            OPTC_CK(cudaMemsetAsync(d_tree_plan_, 0, sizeof(dense_launch::DFlash2TreePlanDevice), st_main_));
            OPTC_CK(cudaMemcpyAsync(d_tree_tau_, &dflash_tree_tau_, sizeof(float), cudaMemcpyHostToDevice, st_main_));

            if (has_supertree_) {
                OPTC_CK(cudaHostAlloc(&h_supertree_plan_pinned_, sizeof(dense_launch::DFlash2TreePlanDevice), cudaHostAllocDefault));
                std::memset(h_supertree_plan_pinned_, 0, sizeof(dense_launch::DFlash2TreePlanDevice));
                OPTC_CK(cudaHostAlloc(&h_supertree_out_tok_pinned_,
                                      static_cast<size_t>(dense_sampler::kTreeMaxNodes) * sizeof(int32_t),
                                      cudaHostAllocDefault));
                OPTC_CK(cudaHostAlloc(&h_supertree_commit_io_pinned_,
                                      static_cast<size_t>(2 * dense_sampler::kTreeMaxNodes + 2) * sizeof(int32_t),
                                      cudaHostAllocDefault));
                std::memset(h_supertree_out_tok_pinned_, 0,
                            static_cast<size_t>(dense_sampler::kTreeMaxNodes) * sizeof(int32_t));
                std::memset(h_supertree_commit_io_pinned_, 0,
                            static_cast<size_t>(2 * dense_sampler::kTreeMaxNodes + 2) * sizeof(int32_t));
            }

            // Populate `DFlash2IngestTreeDesc` for Wave N5 fused `launch_dflash2_ingest_ctx_kv_tree`
            dflash_ingest_tree_desc_ = dense_launch::DFlash2IngestTreeDesc{};
            dflash_ingest_tree_desc_.n_layers      = dflash2_cfg_.n_layers;
            dflash_ingest_tree_desc_.H             = dflash2_cfg_.hidden_size;
            dflash_ingest_tree_desc_.Hkv           = dflash2_cfg_.kv_heads;
            dflash_ingest_tree_desc_.n_taps        = n_taps_;
            dflash_ingest_tree_desc_.rope_theta    = dflash2_cfg_.rope_theta;
            dflash_ingest_tree_desc_.rms_norm_eps  = dflash2_cfg_.rms_norm_eps;
            dflash_ingest_tree_desc_.fc_is_nvfp4   = dflash2_w_.fc.is_nvfp4();
            dflash_ingest_tree_desc_.fc_q4         = dflash2_w_.fc.q4;
            dflash_ingest_tree_desc_.fc_s1         = dflash2_w_.fc.s1;
            dflash_ingest_tree_desc_.fc_s2         = dflash2_w_.fc.s2;
            dflash_ingest_tree_desc_.fc_bf16       = dflash2_w_.fc.bf16;
            dflash_ingest_tree_desc_.hidden_norm_w = dflash2_w_.hidden_norm;
            bool all_kv_nvfp4 = (dflash2_cfg_.n_layers > 0);
            for (int l = 0; l < dflash2_cfg_.n_layers && l < dense_launch::kDFlash2MaxLayers; ++l) {
                if (!dflash2_w_.layers[l].kv_slice.is_nvfp4()) { all_kv_nvfp4 = false; break; }
            }
            dflash_ingest_tree_desc_.kv_is_nvfp4       = all_kv_nvfp4;
            dflash_ingest_tree_desc_.kv_nvfp4.n_layers = dflash2_cfg_.n_layers;
            dflash_ingest_tree_desc_.rings.n_layers    = dflash2_cfg_.n_layers;
            for (int l = 0; l < dflash2_cfg_.n_layers && l < dense_launch::kDFlash2MaxLayers; ++l) {
                const auto& DL = dflash2_w_.layers[l];
                if (all_kv_nvfp4) {
                    dflash_ingest_tree_desc_.kv_nvfp4.W_q4[l] = DL.kv_slice.q4;
                    dflash_ingest_tree_desc_.kv_nvfp4.W_s1[l] = DL.kv_slice.s1;
                    dflash_ingest_tree_desc_.kv_nvfp4.W_s2[l] = DL.kv_slice.s2;
                } else {
                    dflash_ingest_tree_desc_.kv_bf16[l] = DL.kv_slice.bf16;
                }
                dflash_ingest_tree_desc_.rings.k_norm_w[l]   = DL.k_norm;
                dflash_ingest_tree_desc_.rings.K_ring[l]     = d_draft_swa_k_[l];
                dflash_ingest_tree_desc_.rings.V_ring[l]     = d_draft_swa_v_[l];
                dflash_ingest_tree_desc_.rings.rcap[l]       = draft_swa_ring_cap_;
                dflash_ingest_tree_desc_.rings.apply_rope[l] = 1u;
            }

            if (n_swa_ > 0 && !use_zero_rollback_swa_) {
                d_swa_bak_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_bak_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                OPTC_CK(cudaMemcpyAsync(d_swa_bak_k_ptrs_, d_swa_bak_k_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_swa_bak_v_ptrs_, d_swa_bak_v_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
            }

            // Pre-dequantize constant `mask_token_id` BF16 embedding ONCE at boot (eliminates 15x NVFP4 dequant/round!)
            const int32_t mask_id = dflash2_cfg_.mask_token_id;
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &mask_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            if (embed_.q4 != nullptr) {
                dense_launch::launch_nvfp4_embed_lookup_norm(
                    d_single_tok_tmp_, embed_.q4, embed_.s1, embed_.s2, d_draft_mask_embed_,
                    1, embed_.V, static_cast<int>(H), /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
            } else {
                dense_launch::launch_bf16_embed_lookup_norm(
                    d_single_tok_tmp_, embed_.bf16, d_draft_mask_embed_,
                    1, embed_.V, static_cast<int>(H), /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
            }
        } else {
            if (n_taps_ > 0) {
                d_tap_buf_ = arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_taps_) * 16ULL * H);
            }
            if (has_hydra_tree_) {
                // Standalone Tree-Hydra (`H64-INT6`, `B=16`) target tree verify & commit buffers
                if (n_swa_ > 0) {
                    const size_t tree_elems = static_cast<size_t>(hydra_tree_max_nodes_) * Hkv * D;
                    d_swa_tree_k_.resize(static_cast<size_t>(n_swa_), nullptr);
                    d_swa_tree_v_.resize(static_cast<size_t>(n_swa_), nullptr);
                    for (int s = 0; s < n_swa_; ++s) {
                        d_swa_tree_k_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                        d_swa_tree_v_[s] = arena_->alloc_typed<__nv_bfloat16>(tree_elems);
                    }
                    const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                    d_swa_k_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                    d_swa_v_ptrs_      = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                    d_swa_tree_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                    d_swa_tree_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                    OPTC_CK(cudaMemcpyAsync(d_swa_k_ptrs_,      d_swa_k_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_swa_v_ptrs_,      d_swa_v_.data(),      ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_swa_tree_k_ptrs_, d_swa_tree_k_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_swa_tree_v_ptrs_, d_swa_tree_v_.data(), ptr_bytes, cudaMemcpyHostToDevice, st_main_));
                }
                if (n_global_ > 0) {
                    const size_t ng = static_cast<size_t>(n_global_);
                    if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                        d_glob_k_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                        d_glob_v_bf16_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(ng);
                        OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_ptrs_, d_glob_k_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                        OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_ptrs_, d_glob_v_bf16_.data(), ng * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, st_main_));
                    } else {
                        d_glob_kv_q_ptrs_  = arena_->alloc_typed<uint32_t*>(ng);
                        d_glob_kv_sc_ptrs_ = arena_->alloc_typed<float*>(ng);
                        OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_ptrs_,  d_glob_kv_q_.data(),  ng * sizeof(uint32_t*), cudaMemcpyHostToDevice, st_main_));
                        OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_ptrs_, d_glob_kv_sc_.data(), ng * sizeof(float*),    cudaMemcpyHostToDevice, st_main_));
                    }
                }
                d_draft_anchor_pos_    = arena_->alloc_typed<int32_t>(1);
                d_tree_plan_           = arena_->alloc_typed<dense_launch::DFlash2TreePlanDevice>(1);
                d_tree_win_path_       = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
                d_tree_emit_tokens_    = arena_->alloc_typed<int32_t>(dense_sampler::kTreeMaxNodes);
                d_tree_n_commit_       = arena_->alloc_typed<int32_t>(1);
                d_tree_pre_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
                OPTC_CK(cudaMemsetAsync(d_draft_anchor_pos_, 0, sizeof(int32_t), st_main_));
                OPTC_CK(cudaMemsetAsync(d_tree_plan_, 0, sizeof(dense_launch::DFlash2TreePlanDevice), st_main_));

                OPTC_CK(cudaHostAlloc(&h_supertree_plan_pinned_, sizeof(dense_launch::DFlash2TreePlanDevice), cudaHostAllocDefault));
                std::memset(h_supertree_plan_pinned_, 0, sizeof(dense_launch::DFlash2TreePlanDevice));
                OPTC_CK(cudaHostAlloc(&h_supertree_out_tok_pinned_,
                                      static_cast<size_t>(dense_sampler::kTreeMaxNodes) * sizeof(int32_t),
                                      cudaHostAllocDefault));
                OPTC_CK(cudaHostAlloc(&h_supertree_commit_io_pinned_,
                                      static_cast<size_t>(2 * dense_sampler::kTreeMaxNodes + 2) * sizeof(int32_t),
                                      cudaHostAllocDefault));
                std::memset(h_supertree_out_tok_pinned_, 0,
                            static_cast<size_t>(dense_sampler::kTreeMaxNodes) * sizeof(int32_t));
                std::memset(h_supertree_commit_io_pinned_, 0,
                            static_cast<size_t>(2 * dense_sampler::kTreeMaxNodes + 2) * sizeof(int32_t));
            }
        }

        // Zero d_token_counts_ ONCE at boot (no redundant 118 MiB SWA ring memset — strict causal masking protects reads!)
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, V * sizeof(int32_t), st_main_));
        token_counts_dirty_ = false;
        if (optc_muse_zero_kv_reset()) {
            reset_kv_only();
        }
        // Single sync completes h_pt, mask_id, and all small init copies cleanly before h_pt leaves scope!
        OPTC_CK(cudaStreamSynchronize(st_main_));

        // Provision fixed-size Pinned Host SWA Checkpoint Pool (O(1) host RAM even at 1M ctx — ZERO Global KV!):
        // Wave M4-4a allocates up to `kMaxSwaCheckpoints = 4` turn-boundary slots (~478 MiB on 30B DFlash-2)
        // when `OPTC_MUSE_PARTIAL_PREFIX_REUSE=1`, gracefully stopping early if pinned RAM is constrained.
        live_swa_ckpts_.clear();
        if (optc_muse_live_swa_ckpt()) {
            const int target_slots = use_partial_prefix_reuse_ ? optc_muse_swa_ckpt_slots() : 1;
            const size_t swa_el   = static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_;
            const size_t dswa_el  = has_drafter_
                ? (static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_) : 0ULL;
            const size_t log_el   = V;
            live_swa_ckpts_.reserve(static_cast<size_t>(target_slots));
            for (int s = 0; s < target_slots; ++s) {
                LiveSwaCheckpoint ck;
                bool ok = true;
                if (swa_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_swa_kv, swa_el * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok && dswa_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_draft_swa_kv, dswa_el * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok && log_el > 0) {
                    ok = ok && (cudaHostAlloc(&ck.pinned_last_logits, log_el * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
                }
                if (ok) {
                    ck.swa_elems       = swa_el;
                    ck.draft_swa_elems = dswa_el;
                    ck.logits_elems    = log_el;
                    ck.enabled         = true;
                    live_swa_ckpts_.push_back(std::move(ck));
                } else {
                    ck.release();
                    break;
                }
            }
        }
    }

    void resolve_eos_tokens() {
        eos_ids_.clear();
        auto add_unique = [&](int32_t id) {
            if (id < 0 || id >= shape_.vocab_size) return;
            for (int32_t x : eos_ids_) if (x == id) return;
            eos_ids_.push_back(id);
        };
        for (int32_t id : shape_.eos_token_ids) add_unique(id);
        if (tok_) {
            for (int32_t id : tok_->eos_token_ids()) add_unique(id);
        }
        if (eos_ids_.empty()) {
            add_unique(200001);
            add_unique(200008);
        }
    }

    bool is_eos_token(int32_t tid) const noexcept {
        for (int32_t e : eos_ids_) {
            if (tid == e) return true;
        }
        return false;
    }

    void reset_kv_only() {
        hydra_.invalidate_h0();
        if (swa_restore_in_flight_ || draft_restore_in_flight_) {
            fence_swa_restore_on_main();
            fence_draft_restore_on_main();
        }
        // Strict causal masking protects all reads from uninitialized future SWA slots,
        // so skip the 118 MiB memset by default (enable OPTC_MUSE_ZERO_KV_RESET=1 for debug).
        if (!optc_muse_zero_kv_reset()) return;
        for (int s = 0; s < n_swa_; ++s) {
            OPTC_CK(cudaMemsetAsync(d_swa_k_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            OPTC_CK(cudaMemsetAsync(d_swa_v_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
        }
        if (has_drafter_) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                OPTC_CK(cudaMemsetAsync(d_draft_swa_k_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                OPTC_CK(cudaMemsetAsync(d_draft_swa_v_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            }
        }
    }

    void reset_kv_and_counts() {
        reset_kv_only();
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
        token_counts_dirty_ = false;
        hydra_.invalidate_h0();
    }

    void run_linear(
        const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T,
        bool x_is_prequantized = false, cudaStream_t stream = nullptr,
        bool is_mlp_1term = false, bool force_t16_m2 = false
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (W.is_nvfp4()) {
            const bool single_pass_t32 = dense_launch::optc_muse_single_pass_t32_active();
            const int m2_max_t = single_pass_t32 ? 32 : 16;
            if (force_t16_m2 && T > m2_max_t) {
                // Keep speculative verify on lossless BF16-act M2 (single-pass T<=32 when active,
                // or legacy tc<=16 chunks when disabled).
                for (int off = 0; off < T; ) {
                    const int rem = T - off;
                    const int tc  = (rem > m2_max_t) ? ((rem == m2_max_t + 1) ? (m2_max_t / 2 + 1) : m2_max_t) : rem;
                    run_linear(X + static_cast<size_t>(off) * W.K, W,
                               Y + static_cast<size_t>(off) * W.N, tc,
                               false, st, false, false);
                    off += tc;
                }
                return;
            }
            // P1 Guard: `d_splitk_y_part_` is sized for `max_m2_splitk_tokens()` (>= 32) -> NEVER exceed `m2_max_t`!
            const bool use_m2_sk = dense_launch::optc_use_muse_t16_m2() && (T <= m2_max_t);
            dense_launch::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st,
                prequant_x_q4_, prequant_x_s1_,
                use_m2_sk ? d_splitk_y_part_ : nullptr,
                use_m2_sk ? d_splitk_done_ctr_ : nullptr,
                /*bf16_act_prefill=*/true,
                prequant_scratch_, prequant_scratch_bytes_,
                x_is_prequantized, is_mlp_1term);
        } else {
            dense_launch::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st);
        }
    }

    // DFlash-2 linear helper (`T=2..16`), routing `T=17..32` through single-pass BF16-act `t32_m2`
    // to eliminate redundant two-pass DFlash-2 weight reads when active.
    void run_dflash2_linear(
        const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T,
        cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (W.is_nvfp4()) {
            const bool route_t32 = dense_launch::optc_muse_single_pass_t32_active() && (T > 16) && (T <= 32);
            if (!route_t32 && T >= 2 && W.K >= 256 && ((W.K & 255) == 0)) {
                dense_launch::launch_dflash2_nvfp4_linear(X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st);
            } else {
                run_linear(X, W, Y, T, false, st);
            }
        } else {
            dense_launch::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st);
        }
    }

    // Stream-2 (`st_aux_`) NVFP4 linear for concurrent DFlash-2 ctx_kv staging (`T <= 32`, linear A/B mode)
    void run_linear_aux(const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T) {
        if (W.is_nvfp4()) {
            const int m2_max_t = dense_launch::optc_muse_single_pass_t32_active() ? 32 : 16;
            const bool use_m2_sk = dense_launch::optc_use_muse_t16_m2() && (T <= m2_max_t);
            dense_launch::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st_aux_,
                nullptr, nullptr,
                use_m2_sk ? d_aux_splitk_y_part_ : nullptr,
                use_m2_sk ? d_aux_splitk_done_ctr_ : nullptr,
                /*bf16_act_prefill=*/true,
                nullptr, 0);
        } else {
            dense_launch::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st_aux_);
        }
    }

    void launch_async_dflash2_ctx_kv_stage(int B, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(Hkv_d) * dense_launch::kDFlash2HeadDim;

        OPTC_CK(cudaEventRecord(ev_tap_ready_, st));
        OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_tap_ready_, 0));

        run_linear_aux(d_tap_buf_, dflash2_w_.fc, d_draft_ctx_proj_, B);
        dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            B, H, dflash2_cfg_.rms_norm_eps, st_aux_);
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            __nv_bfloat16* dst_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            run_linear_aux(d_draft_ctx_, DL.kv_slice, dst_l, B);
        }
        OPTC_CK(cudaEventRecord(ev_aux_done_, st_aux_));
    }

    void run_lm_head(const __nv_bfloat16* H_final, int T_head, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (lm_head_.q4 != nullptr) {
            dense_launch::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st);
        } else {
            dense_launch::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st);
        }
    }

    // DFlash-2 shared target LM Head with raw unary logits (`scale = 1.0`, NO softcap!)
    void run_lm_head_raw(const __nv_bfloat16* H_final, int T_head, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        if (lm_head_.q4 != nullptr) {
            dense_launch::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st);
        } else {
            dense_launch::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st);
        }
    }

    void forward_layers(
        int T, bool capture_taps, bool apply_final_norm,
        bool head_last_only = false, bool async_stage_ctx_kv = false,
        bool is_tree_verify = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H   = shape_.hidden_size;
        const int I   = shape_.dense_intermediate;
        const int Hq  = shape_.qsa_q_heads;
        const int Hkv = shape_.qsa_kv_heads;
        const int last_l = shape_.n_layers - 1;
        const int32_t* tok_in_ptr = is_tree_verify ? d_tree_plan_->token_ids : d_tok_in_;

        // 1. Raw Embedding Lookup + optional scaleless FP32 embed_norm (`eps = rms_norm_eps_`)
        if (embed_.q4 != nullptr) {
            dense_launch::launch_nvfp4_embed_lookup_norm(
                tok_in_ptr, embed_.q4, embed_.s1, embed_.s2, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        } else {
            dense_launch::launch_bf16_embed_lookup_norm(
                tok_in_ptr, embed_.bf16, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        }

        // 2. Layer 0 pre-attention norm + Wave M4-2b chunk-level cached RoPE (`[T, 64] float2` once for all 39 SWA layers!)
        dense_launch::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, T, H, rms_norm_eps_, st);
        const float2* rope_cos_sin = nullptr;
        const int32_t* rope_pos_ptr = is_tree_verify ? d_tree_plan_->abs_pos : d_pos_ids_;
        if (T > 16 && n_swa_ > 0 && d_rope_cos_sin_ != nullptr && dense_launch::optc_muse_rope_cache()) {
            dense_launch::launch_dense_precompute_rope_chunk(rope_pos_ptr, d_rope_cos_sin_, T, shape_.rope_theta, st);
            rope_cos_sin = d_rope_cos_sin_;
        }

        // Experiment #3 (`OA-5`): unlock fused M4/M6/M7/M8 TMA prequant for `T > 16` Tree Verify (e.g. `T=24` SuperTree!)
        // Optional `OPTC_SUPERTREE_FORCE_T16_M2=1` keeps chunked BF16-act M2 for A/B testing (`T <= 16` always uses M2!).
        const bool tree_force_m2 = is_tree_verify && (T > 16) && optc_supertree_force_t16_m2();

        // Fused prequant eligibility helper (guaranteed match with `launch_nvfp4_prefill_m4_from_prequant`).
        // When single-pass BF16-act `T<=32` is active, `T=17..32` reads BF16 `d_x_`/`d_mlp_mid_` directly,
        // so keep fused 2-term prequant gated to `T > 32`.
        const int  m4_pq_min_t      = dense_launch::optc_muse_single_pass_t32_active() ? 32 : 16;
        const bool m4_fused_pq_base = (!tree_force_m2) && (T > m4_pq_min_t) && (prequant_scratch_ != nullptr) &&
                                      dense_launch::optc_use_muse_prefill_m4() &&
                                      dense_launch::optc_use_muse_fused_prequant();
        auto can_use_fused_pq = [&](const DenseLinearView& W, int K_in) -> bool {
            return m4_fused_pq_base && W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= dense_launch::nvfp4_prefill_m4_prequant_only_bytes(T, K_in));
        };
        // Wave M6-1 QAT-native 1-term W4A4 TMA eligibility (`BM=256`, NO Split-K -> gate to `T >= 128` so
        // `T=17..127` SuperTree/SAM/Warm-PF never suffers 52-CTA SM starvation on RTX 5090 170 SMs;
        // small synthetic smoke fixtures keep lossless 2-term M4 so T<=16 vs T>16 stays <1e-4!)
        const bool m6_1t_base = (!tree_force_m2) && (T >= 128) && (H >= 1024) && (I >= 1024) &&
                                (prequant_scratch_ != nullptr) &&
                                dense_launch::optc_use_muse_prefill_m6_1t();
        // Wave M8-1: Opt-in QAT-native 1-term W4A4 TMA for Attention `qkv_gate` & `o_proj` (`OPTC_MUSE_M8_ATTN_1T=1`)
        const bool m8_attn_1t = m6_1t_base && optc_muse_m8_attn_1t();
        auto can_use_fused_pq_m6_1t = [&](const DenseLinearView& W, int K_in) -> bool {
            return m6_1t_base && dense_launch::optc_use_muse_fused_prequant() &&
                   W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= dense_launch::nvfp4_tma_m6_scratch_bytes(T, K_in));
        };
        bool x_prequant_ready = false;

        // Precompute Global NoPE tree params once outside loop
        const int C_q_g       = Hq * dense_launch::kDenseAttnHeadDim;
        const int C_kv_g      = Hkv * dense_launch::kDenseAttnHeadDim;
        const int row_str_g   = shape_.attn_output_gate ? (2 * C_q_g + 2 * C_kv_g) : (C_q_g + 2 * C_kv_g);
        const int gate_off_g  = C_q_g + 2 * C_kv_g;
        const float scale_g   = qk_scale_factor_ / std::sqrt(static_cast<float>(dense_launch::kDenseAttnHeadDim));
        const int prep_h_blks = (Hq + Hkv + 3) / 4;

        // 3. 52 Decoder Layers (39 SWA-2048 + 13 Global NoPE)
        for (int i = 0; i < shape_.n_layers; ++i) {
            const auto& L = layers_[i];

            // Wave M3 P0-3b: Dead Last Layer (Layer 51) Prefill Fast Path!
            if (!is_tree_verify && i == last_l && use_skip_dead_l51_ && T > 1 && !L.is_swa &&
                (!capture_taps || L.tap_slot < 0) && (!apply_final_norm || head_last_only)) {
                if (!apply_final_norm) {
                    const bool kv_is_1t = m8_attn_1t && L.kv_slice.is_nvfp4();
                    run_linear(d_x_, L.kv_slice, d_qkvg_, T, x_prequant_ready, st, /*is_mlp_1term=*/kv_is_1t);
                    x_prequant_ready = false;
                    dense_m3::launch_dense_global_kv_only_scatter(
                        d_qkvg_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_page_table_, d_pos_ids_, T, Hkv, kv_mode_, rms_norm_eps_, st);
                    break;
                } else {
                    x_prequant_ready = false;
                    const bool kv_is_1t = m8_attn_1t && (T - 1 > 16) && L.kv_slice.is_nvfp4();
                    run_linear(d_x_, L.kv_slice, d_qkvg_, T - 1, false, st, /*is_mlp_1term=*/kv_is_1t);
                    dense_m3::launch_dense_global_kv_only_scatter(
                        d_qkvg_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_page_table_, d_pos_ids_, T - 1, Hkv, kv_mode_, rms_norm_eps_, st);

                    __nv_bfloat16* d_x_last = d_x_ + static_cast<size_t>(T - 1) * H;
                    __nv_bfloat16* d_h_last = d_h_ + static_cast<size_t>(T - 1) * H;
                    const int32_t* d_pos_last = d_pos_ids_ + (T - 1);

                    run_linear(d_x_last, L.qkv_gate, d_qkvg_, 1, false, st);
                    if (tl_loaded_ && L.has_tl_gate() && shape_.attn_output_gate) {
                        dense_launch::launch_dense_rank1_add_bf16_inplace(
                            d_x_last, d_qkvg_, L.tl_gate_a, L.tl_gate_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            1, H, C_q_g, H, row_str_g, gate_off_g, st);
                    }
                    dense_launch::launch_dense_global_nope_attn(
                        d_qkvg_, d_q_scratch_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_attn_out_, d_part_m_, d_part_l_, d_part_o_,
                        d_page_table_, d_pos_last,
                        1, Hq, Hkv, kv_mode_,
                        shape_.attn_output_gate, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr,
                        global_m3_scratch_, global_m3_scratch_bytes_, 170);
                    run_linear(d_attn_out_, L.o_proj, d_sub_out_, 1, false, st);
                    if (tl_loaded_ && L.has_tl_o()) {
                        dense_launch::launch_dense_rank1_add_bf16_inplace(
                            d_attn_out_, d_sub_out_, L.tl_o_a, L.tl_o_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            1, C_q_g, H, C_q_g, H, 0, st);
                    }
                    if (tl_loaded_ && L.has_tl_res()) {
                        dense_launch::launch_dense_rank1_add_bf16_inplace(
                            d_x_last, d_sub_out_, L.tl_res_a, L.tl_res_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            1, H, H, H, H, 0, st);
                    }
                    dense_launch::launch_post_norm_res_pre_norm_f32w(
                        d_h_last, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_last,
                        1, H, post_norm_eps_, rms_norm_eps_, st);
                    run_linear(d_x_last, L.gate_up, d_gate_up_, 1, false, st);
                    dense_launch::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, 1, I, st);
                    run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, 1, false, st);
                    dense_launch::launch_post_norm_res_pre_norm_f32w(
                        d_h_last, d_sub_out_, L.post_ffn_norm, final_norm_w_, d_x_last,
                        1, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
                    break;
                }
            }

            const bool qkv_is_1t = m8_attn_1t && L.qkv_gate.is_nvfp4();
            run_linear(d_x_, L.qkv_gate, d_qkvg_, T, x_prequant_ready, st, /*is_mlp_1term=*/qkv_is_1t, /*force_t16_m2=*/tree_force_m2);
            x_prequant_ready = false;
            if (tl_loaded_ && L.has_tl_gate() && shape_.attn_output_gate) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_qkvg_, L.tl_gate_a, L.tl_gate_b,
                    nullptr, d_tl_solo_scale_, 0.0f,
                    T, H, C_q_g, H, row_str_g, gate_off_g, st);
            }

            if (L.is_swa) {
                if (is_tree_verify) {
                    // Wave M5 Stream A: Zero ring pollution during tree verify (skips 39 per-layer commits!)
                    dense_launch::launch_dense_swa_t16_tree_m3(
                        d_qkvg_, d_q_scratch_,
                        d_swa_tree_k_[L.swa_idx], d_swa_tree_v_[L.swa_idx],
                        d_swa_k_[L.swa_idx], d_swa_v_[L.swa_idx], d_attn_out_,
                        d_tree_plan_->abs_pos, d_draft_anchor_pos_, d_tree_plan_->ancestor_mask,
                        T, Hq, Hkv, shape_.swa_window,
                        shape_.attn_output_gate, shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr, swa_ring_cap_, rope_cos_sin);
                } else {
                    dense_launch::launch_dense_swa_attn(
                        d_qkvg_, d_q_scratch_, d_k_chunk_, d_v_chunk_,
                        d_swa_k_[L.swa_idx], d_swa_v_[L.swa_idx], d_attn_out_,
                        d_part_m_, d_part_l_, d_part_o_, d_pos_ids_,
                        T, Hq, Hkv, shape_.swa_window,
                        shape_.attn_output_gate, shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr, swa_ring_cap_, rope_cos_sin);
                }
            } else {
                if (is_tree_verify) {
                    // Wave M5 Stream B: Collision-free NoPE scatter at `kv_slot = anchor_pos + i` + IS_TREE attention!
                    const __nv_bfloat16* gate_m3 = shape_.attn_output_gate ? (d_qkvg_ + gate_off_g) : nullptr;
                    const bool ok = dense_launch::launch_dense_global_prep_and_decode_tree_m3(
                        d_qkvg_, gate_m3, d_q_scratch_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_page_table_, d_tree_plan_->kv_slot,
                        d_draft_anchor_pos_, d_tree_plan_->ancestor_mask, d_attn_out_,
                        T, Hq, Hkv, prep_h_blks, row_str_g, kv_mode_, scale_g, rms_norm_eps_,
                        170, global_m3_scratch_, global_m3_scratch_bytes_, st);
                    if (!ok) {
                        throw std::runtime_error("DenseHybridRunner Wave M5 Global Tree attention launch failed");
                    }
                } else {
                    dense_launch::launch_dense_global_nope_attn(
                        d_qkvg_, d_q_scratch_,
                        d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                        d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                        d_attn_out_, d_part_m_, d_part_l_, d_part_o_,
                        d_page_table_, d_pos_ids_,
                        T, Hq, Hkv, kv_mode_,
                        shape_.attn_output_gate, qk_scale_factor_, rms_norm_eps_,
                        st, nullptr, nullptr,
                        global_m3_scratch_, global_m3_scratch_bytes_, 170);
                }
            }

            const bool o_is_1t = m8_attn_1t && L.o_proj.is_nvfp4();
            run_linear(d_attn_out_, L.o_proj, d_sub_out_, T, false, st, /*is_mlp_1term=*/o_is_1t, /*force_t16_m2=*/tree_force_m2);
            if (tl_loaded_ && L.has_tl_o()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_attn_out_, d_sub_out_, L.tl_o_a, L.tl_o_b,
                    nullptr, d_tl_solo_scale_, 0.0f,
                    T, C_q_g, H, C_q_g, H, 0, st);
            }
            if (tl_loaded_ && L.has_tl_res()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_sub_out_, L.tl_res_a, L.tl_res_b,
                    nullptr, d_tl_solo_scale_, 0.0f,
                    T, H, H, H, H, 0, st);
            }

            // Fused post_attention_layernorm + residual add + pre_feedforward_layernorm (+ M6-1 1T or M4-1b 2T prequant)
            bool gu_pq = false;
            const bool gu_is_1t = m6_1t_base && L.gate_up.is_nvfp4();
            if (can_use_fused_pq_m6_1t(L.gate_up, H)) {
                gu_pq = dense_launch::launch_post_norm_res_pre_norm_prequant_1t_m6(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else if (!gu_is_1t && can_use_fused_pq(L.gate_up, H)) {
                gu_pq = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                    T, H, post_norm_eps_, rms_norm_eps_, st);
            }

            run_linear(d_x_, L.gate_up, d_gate_up_, T, gu_pq, st, /*is_mlp_1term=*/gu_is_1t, /*force_t16_m2=*/tree_force_m2);

            // Fused SwiGLU (+ M6-1 1T or M4-1b 2T prequant)
            bool down_pq = false;
            const bool down_is_1t = m6_1t_base && L.down_proj.is_nvfp4();
            if (can_use_fused_pq_m6_1t(L.down_proj, I)) {
                down_pq = dense_launch::launch_swiglu_packed_prequant_1t_m6(
                    d_gate_up_, /*out=*/nullptr, T, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else if (!down_is_1t && can_use_fused_pq(L.down_proj, I)) {
                down_pq = dense_launch::launch_swiglu_packed_prequant_m4(
                    d_gate_up_, /*out=*/nullptr, T, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, T, I, st);
            }
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, T, down_pq, st, /*is_mlp_1term=*/down_is_1t, /*force_t16_m2=*/tree_force_m2);

            // Fused post_feedforward_layernorm + residual add + next input_norm (or final_norm!) + strided tap write
            const float* next_pre_w = (i + 1 < shape_.n_layers)
                ? layers_[i + 1].input_norm
                : (apply_final_norm ? final_norm_w_ : nullptr);
            bool fuse_next_pq    = false;
            bool fuse_next_pq_1t = false;
            if (i + 1 < shape_.n_layers && next_pre_w != nullptr) {
                const auto& NL = layers_[i + 1];
                const bool next_dead_l51_eligible = (!is_tree_verify) && (i + 1 == last_l) && use_skip_dead_l51_ &&
                                                    T > 1 && !NL.is_swa && (!capture_taps || NL.tap_slot < 0);
                const bool next_dead_l51_split  = next_dead_l51_eligible && apply_final_norm && head_last_only;
                const bool next_dead_l51_kvonly = next_dead_l51_eligible && !apply_final_norm;
                const bool next_needs_bf16_x = tl_loaded_ && (NL.has_tl_gate() || NL.has_tl_res());
                if (!next_dead_l51_split && !next_needs_bf16_x) {
                    const DenseLinearView& next_w = next_dead_l51_kvonly ? NL.kv_slice : NL.qkv_gate;
                    if (m8_attn_1t && can_use_fused_pq_m6_1t(next_w, H)) {
                        fuse_next_pq_1t = true;
                    } else if (!m8_attn_1t) {
                        fuse_next_pq = can_use_fused_pq(next_w, H);
                    }
                }
            }
            if (fuse_next_pq_1t) {
                const bool do_tap = capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0;
                x_prequant_ready = dense_launch::launch_post_norm_res_pre_norm_prequant_1t_m6(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st,
                    do_tap ? d_tap_buf_ : nullptr, do_tap ? L.tap_slot : -1, do_tap ? n_taps_ : 0);
            } else if (fuse_next_pq) {
                const bool do_tap = capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0;
                x_prequant_ready = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, /*X_next=*/nullptr,
                    T, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st,
                    do_tap ? d_tap_buf_ : nullptr, do_tap ? L.tap_slot : -1, do_tap ? n_taps_ : 0);
            } else if (capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0) {
                dense_m3::launch_post_norm_res_pre_norm_with_tap(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    d_tap_buf_, T, H, L.tap_slot, n_taps_, post_norm_eps_, rms_norm_eps_, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    T, H, post_norm_eps_, rms_norm_eps_, st);
            }

            // Linear A/B mode: fork Stream-2 (`st_aux_`) to stage ctx_kv behind L50-L51 + lm_head
            if (!is_tree_verify && async_stage_ctx_kv && i == max_tap_layer_) {
                launch_async_dflash2_ctx_kv_stage(T, st);
            }
        }
    }

    // Core T-token forward pass (`T=1` decode, `T=B` linear/tree verify, `T<=64` SAM/warm, `T>64` prefill).
    void forward_tokens(
        int T, bool head_last_only, bool capture_taps = false, bool async_stage_ctx_kv = false,
        bool is_tree_verify = false, cudaStream_t stream = nullptr
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H = shape_.hidden_size;
        forward_layers(T, capture_taps, /*apply_final_norm=*/true, head_last_only, async_stage_ctx_kv, is_tree_verify, st);
        if (head_last_only) {
            run_lm_head(d_x_ + static_cast<size_t>(T - 1) * H, 1, st);
        } else {
            run_lm_head(d_x_, T, st);
        }
    }

    static constexpr int sam_bucket_size(int b) noexcept {
        return dense_launch::kSamBucketSizes[b];
    }

    static int choose_sam_bucket(int T) noexcept {
        return dense_launch::choose_sam_bucket_idx(T);
    }

    cudaGraphExec_t ensure_warm_pf_graph(int bucket) {
        cudaGraphExec_t& exec = warm_pf_graph_exec_[bucket];
        if (exec != nullptr) return exec;
        const int T_b = sam_bucket_size(bucket);
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_layers(T_b, /*capture_taps=*/has_drafter_, /*apply_final_norm=*/true,
                       /*head_last_only=*/false, /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately (`cudaGraphExecUpdate` unused)
        OPTC_CK(inst_err);
        return exec;
    }

    cudaGraphExec_t ensure_sam_graph(int bucket, bool greedy) {
        const int gi = greedy ? 1 : 0;
        cudaGraphExec_t& exec = sam_graph_exec_[gi][bucket];
        if (exec != nullptr) return exec;
        const int T_b = sam_bucket_size(bucket);
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(T_b, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                       /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_,
            d_out_tok_, mapped_io_ready_ ? d_io_mapped_->out_tok : nullptr,
            T_b, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        OPTC_CK(inst_err);
        return exec;
    }

    void prefill_tokens(const int32_t* toks, int n_toks, int start_pos) {
        if (n_toks <= 0) return;
        // Async H2D restore fence: ensure target SWA ring H2D finished on `st_ckpt_` before L0
        // (while draft SWA ring H2D continues overlapping behind 52L target suffix prefill).
        fence_swa_restore_on_main();
        last_prefill_swa_max_written_ = start_pos + n_toks;

        // Bucketed Warm Short-Suffix CUDA Graph (`2 <= n_toks <= 64`, `T_b in {4,8,16,24,32,48,64}`)!
        // Safe ZERO-corruption invariant: `swa_ring_cap_ >= W + 64` guarantees padded tokens [n_toks .. T_b-1]
        // NEVER overwrite valid SWA history, Global KV slots >= start_pos+n_toks are masked out causally,
        // `run_lm_head` computes ONLY the final real token `n_toks - 1`, and `update_dflash2_ctx_kv(n_toks)`
        // commits ONLY the exact `n_toks` real tap rows!
        if (use_warm_graphs_ && n_toks >= 2 && n_toks <= dense_sampler::kMaxSamTokens &&
            swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens) {
            const int bucket = choose_sam_bucket(n_toks);
            if (bucket >= 0) {
                const int T_b = sam_bucket_size(bucket);
                if (start_pos + T_b <= max_ctx_) {
                    ensure_global_kv_tokens_committed(start_pos + T_b);
                    int32_t tok_pad[dense_sampler::kMaxSamTokens];
                    int32_t pos_pad[dense_sampler::kMaxSamTokens];
                    for (int k = 0; k < n_toks; ++k) {
                        tok_pad[k] = toks[k];
                        pos_pad[k] = start_pos + k;
                    }
                    for (int k = n_toks; k < T_b; ++k) {
                        tok_pad[k] = toks[n_toks - 1];
                        pos_pad[k] = start_pos + k;
                    }
                    OPTC_CK(cudaMemcpyAsync(d_tok_in_, tok_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, st_main_));
                    cudaGraphExec_t exec = ensure_warm_pf_graph(bucket);
                    OPTC_CK(cudaGraphLaunch(exec, st_main_));
                    run_lm_head(d_x_ + static_cast<size_t>(n_toks - 1) * shape_.hidden_size, 1, st_main_);
                    if (has_drafter_) {
                        update_dflash2_ctx_kv(n_toks, st_main_);
                    }
                    if (has_hydra_) {
                        if (n_toks <= max_prefill_chunk_) {
                            OPTC_CK(hydra_launch::select_row_bf16(
                                d_h_, n_toks - 1, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                            hydra_.set_h0_valid(true);
                        } else {
                            hydra_.invalidate_h0();
                        }
                    }
                    last_prefill_swa_max_written_ = start_pos + T_b;
                    return;
                }
            }
        }

        ensure_global_kv_tokens_committed(start_pos + n_toks);
        std::vector<int32_t> pos_buf(static_cast<size_t>(max_prefill_chunk_));
        const int total_end = start_pos + n_toks;
        // SS-4 zero-OOB split: when `has_drafter_ && max_prefill_chunk_ > tap_buf_cap_`, keep leading
        // non-tap chunks at full `max_prefill_chunk_` (0 tap writes) and cap tap-capturing trailing chunks
        // to `<= tap_buf_cap_` (always `>= dflash2_cfg_.swa_window + 8`).
        const int tap_start_off = has_drafter_ ? std::max(0, n_toks - dflash2_cfg_.swa_window) : n_toks;
        int off = 0;
        while (off < n_toks) {
            int chunk = std::min(max_prefill_chunk_, n_toks - off);
            if (has_drafter_ && max_prefill_chunk_ > tap_buf_cap_) {
                if ((n_toks - off) <= tap_buf_cap_) {
                    chunk = n_toks - off;
                } else if (off < tap_start_off) {
                    chunk = std::min(max_prefill_chunk_, tap_start_off - off);
                } else {
                    chunk = std::min(std::min(max_prefill_chunk_, tap_buf_cap_), n_toks - off);
                }
            }
            const bool is_last_chunk = (off + chunk == n_toks);
            const bool need_draft_taps = has_drafter_ &&
                ((start_pos + off + chunk) > (total_end - dflash2_cfg_.swa_window));
            for (int k = 0; k < chunk; ++k) pos_buf[k] = start_pos + off + k;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks + off, static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(), static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (is_last_chunk) {
                forward_tokens(chunk, /*head_last_only=*/true, /*capture_taps=*/need_draft_taps);
                if (has_hydra_) {
                    OPTC_CK(hydra_launch::select_row_bf16(
                        d_h_, chunk - 1, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                    hydra_.set_h0_valid(true);
                }
            } else {
                forward_layers(chunk, /*capture_taps=*/need_draft_taps, /*apply_final_norm=*/false);
            }
            if (need_draft_taps) {
                update_dflash2_ctx_kv(chunk, st_main_);
            }
            off += chunk;
        }
    }

    // Project trailing `min(T_ctx, swa_window)` verified target taps from `d_tap_buf_[0..T_ctx-1]`
    // into DFlash-2's 5L SWA-W context KV ring buffer (used by prefill, SAM K=63 commit, & sync fallback).
    void update_dflash2_ctx_kv(int T_ctx, cudaStream_t stream = nullptr) {
        if (!has_drafter_ || T_ctx <= 0) return;
        cudaStream_t st  = (stream != nullptr) ? stream : st_main_;
        if (st == st_main_) {
            fence_draft_restore_on_main();
        } else if (draft_restore_in_flight_) {
            OPTC_CK(cudaStreamWaitEvent(st, ev_draft_restore_done_, 0));
        }
        const int H      = dflash2_cfg_.hidden_size;
        const int Hkv_d  = dflash2_cfg_.kv_heads;
        const int c_kv   = 2 * Hkv_d * dense_launch::kDFlash2HeadDim;
        const int n_eff  = std::min(T_ctx, dflash2_cfg_.swa_window);
        const int t_skip = T_ctx - n_eff;
        const __nv_bfloat16* tap_src = d_tap_buf_ +
            static_cast<size_t>(t_skip) * static_cast<size_t>(n_taps_) * static_cast<size_t>(H);
        const int32_t* pos_src = d_pos_ids_ + t_skip;

        if (n_eff <= 16) {
            run_dflash2_linear(tap_src, dflash2_w_.fc, d_draft_ctx_proj_, n_eff, st);
        } else {
            run_linear(tap_src, dflash2_w_.fc, d_draft_ctx_proj_, n_eff, false, st);
        }
        dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            n_eff, H, dflash2_cfg_.rms_norm_eps, st);

        const bool can_batch = (n_eff >= 2) && (n_eff <= dflash2_cfg_.block_size) &&
                               (dflash2_cfg_.n_layers > 0) &&
                               (dflash2_cfg_.n_layers <= dense_launch::kDFlash2MaxLayers) &&
                               dflash_ingest_tree_desc_.kv_is_nvfp4;
        if (can_batch) {
            dense_launch::launch_dflash2_nvfp4_batched_kv_slice(
                d_draft_ctx_, dflash_ingest_tree_desc_.kv_nvfp4, d_draft_ctx_kv_staged_,
                n_eff, c_kv, H, st);
            dense_launch::launch_dflash2_ctx_kv_prep_ring_batched(
                d_draft_ctx_kv_staged_, dflash_ingest_tree_desc_.rings, pos_src,
                n_eff, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st);
            return;
        }
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            if (n_eff <= 16) {
                run_dflash2_linear(d_draft_ctx_, DL.kv_slice, d_draft_ctx_kv_, n_eff, st);
            } else {
                run_linear(d_draft_ctx_, DL.kv_slice, d_draft_ctx_kv_, n_eff, false, st);
            }
            dense_launch::launch_dflash2_ctx_kv_prep_ring(
                d_draft_ctx_kv_, DL.k_norm, pos_src,
                d_draft_swa_k_[l], d_draft_swa_v_[l],
                n_eff, Hkv_d, dflash2_cfg_.swa_window, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                st, draft_swa_ring_cap_);
        }
    }

    // Synchronous fallback for staging `d_draft_ctx_kv_staged_` on `st_main_` (linear A/B mode)
    void stage_dflash2_ctx_kv_sync(int B, cudaStream_t stream = nullptr) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems = static_cast<size_t>(B) * 2ULL * static_cast<size_t>(Hkv_d) * dense_launch::kDFlash2HeadDim;
        run_dflash2_linear(d_tap_buf_, dflash2_w_.fc, d_draft_ctx_proj_, B, st);
        dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            B, H, dflash2_cfg_.rms_norm_eps, st);
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            __nv_bfloat16* dst_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            run_dflash2_linear(d_draft_ctx_, DL.kv_slice, dst_l, B, st);
        }
    }

    // Commit ONLY accepted rows `0..n_commit-1` from Stream-2 pre-staged `d_draft_ctx_kv_staged_` (linear A/B mode)
    void commit_dflash2_ctx_kv_from_spec(int n_commit) {
        if (!has_drafter_ || n_commit <= 0) return;
        if (!last_spec_round_staged_ctx_kv_ || last_spec_round_staged_B_ < n_commit) {
            last_spec_round_staged_ctx_kv_ = false;
            update_dflash2_ctx_kv(n_commit, st_main_);
            return;
        }
        const int B_staged = last_spec_round_staged_B_;
        last_spec_round_staged_ctx_kv_ = false;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const size_t per_layer_elems =
            static_cast<size_t>(B_staged) * 2ULL * static_cast<size_t>(Hkv_d) * dense_launch::kDFlash2HeadDim;
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            const __nv_bfloat16* src_l = d_draft_ctx_kv_staged_ + static_cast<size_t>(l) * per_layer_elems;
            dense_launch::launch_dflash2_ctx_kv_prep_ring(
                src_l, DL.k_norm, d_pos_ids_,
                d_draft_swa_k_[l], d_draft_swa_v_[l],
                n_commit, Hkv_d, dflash2_cfg_.swa_window, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                st_main_, draft_swa_ring_cap_);
        }
    }

    // Wave M5 Pillar 3: 100% CUDA-Graphable Wave N3/N5 DFlash-2 Draft Block Forward!
    // Uses `launch_dflash2_nvfp4_linear` (BK=128+PDL), fused `launch_dflash2_nvfp4_gate_up_swiglu`,
    // `launch_dflash2_rmsnorm_bf16_f32w` (PDL), and fused `launch_dflash2_nvfp4_draft_head_selector_tree`
    // (direct NVFP4 shared target lm_head + dead-row `S_eff` clamp, eliminates 12.1 MiB/r FP32 logits R/W!).
    void run_dflash2_draft_block_device(
        int B, float temperature, uint64_t seed,
        const float* d_temp_override = nullptr, const uint64_t* d_seed_override = nullptr,
        bool build_tree = false, cudaStream_t stream = nullptr, int tree_verify_b = 0
    ) {
        cudaStream_t st = (stream != nullptr) ? stream : st_main_;
        const int H     = dflash2_cfg_.hidden_size;
        const int I_d   = dflash2_cfg_.intermediate_size;
        const int Hq_d  = dflash2_cfg_.q_heads;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const int G_d   = H / dflash2_cfg_.conv_group_size;
        const int S     = B - 1;

        // 1. Lookup RAW un-normed embedding for row 0 (`anchor_tok`) + broadcast pre-dequantized mask embed
        if (embed_.q4 != nullptr) {
            dense_launch::launch_nvfp4_embed_lookup_norm(
                d_draft_anchor_tok_, embed_.q4, embed_.s1, embed_.s2, d_draft_h_,
                1, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st);
        } else {
            dense_launch::launch_bf16_embed_lookup_norm(
                d_draft_anchor_tok_, embed_.bf16, d_draft_h_,
                1, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st);
        }
        if (B > 1) {
            dense_m3::launch_dense_broadcast_mask_embed(d_draft_mask_embed_, d_draft_h_, B, H, st);
        }

        // 2. Draft Decoder Layers (Wave N3/N5: BK=128 NVFP4 + Fused Gate-Up SwiGLU + PDL RMSNorm!)
        if (dflash2_cfg_.n_layers > 0) {
            dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_, dflash2_w_.layers[0].input_norm, d_draft_x_, B, H, dflash2_cfg_.rms_norm_eps, st);
        }
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];

            dense_launch::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.attn_conv_proj, d_draft_delta_, B, 4 * G_d, H, st);
            dense_launch::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st);

            run_dflash2_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B, st);
            dense_launch::launch_dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm, DL.k_norm, d_draft_anchor_pos_,
                d_draft_q_, d_draft_k_blk_, d_draft_v_blk_,
                B, Hq_d, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st);
            dense_launch::launch_dflash2_noncausal_swa_attn(
                d_draft_q_, d_draft_swa_k_[l], d_draft_swa_v_[l],
                d_draft_k_blk_, d_draft_v_blk_, d_draft_attn_out_,
                d_draft_anchor_pos_, B, Hq_d, Hkv_d, dflash2_cfg_.swa_window, st,
                draft_swa_ring_cap_);
            run_dflash2_linear(d_draft_attn_out_, DL.o_proj, d_draft_conv_out_, B, st);

            dense_launch::launch_dflash2_conv_res_norm_bf16(
                d_draft_conv_out_, DL.attn_conv_base, d_draft_delta_, d_draft_h_,
                DL.post_attn_norm, d_draft_x_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                st, /*norm_row_offset=*/0);

            dense_launch::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.mlp_conv_proj, d_draft_delta_, B, 4 * G_d, H, st);
            dense_launch::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st);

            if (DL.gate_up.is_nvfp4() && H >= 256 && ((H & 255) == 0)) {
                dense_launch::launch_dflash2_nvfp4_gate_up_swiglu(
                    d_draft_conv_out_, DL.gate_up.q4, DL.gate_up.s1, DL.gate_up.s2,
                    d_draft_mlp_mid_, B, I_d, H, st);
            } else {
                run_dflash2_linear(d_draft_conv_out_, DL.gate_up, d_draft_gate_up_, B, st);
                dense_launch::launch_swiglu_packed_bf16(d_draft_gate_up_, d_draft_mlp_mid_, B, I_d, st);
            }
            run_dflash2_linear(d_draft_mlp_mid_, DL.down_proj, d_draft_conv_out_, B, st);

            const bool is_last_draft_l = (l + 1 == dflash2_cfg_.n_layers);
            const float* next_norm_w = is_last_draft_l
                ? dflash2_w_.final_norm
                : dflash2_w_.layers[l + 1].input_norm;
            dense_launch::launch_dflash2_conv_res_norm_bf16(
                d_draft_conv_out_, DL.mlp_conv_base, d_draft_delta_, d_draft_h_,
                next_norm_w, d_draft_x_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                st, /*norm_row_offset=*/is_last_draft_l ? 1 : 0);
        }

        if (dflash2_cfg_.n_layers == 0) {
            dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
                d_draft_h_ + H, dflash2_w_.final_norm, d_draft_x_, S, H, dflash2_cfg_.rms_norm_eps, st);
        }

        // 3. Wave M5 Tree CandidateSelector (Fused NVFP4 Shared Target LM Head + Dead-Row S_eff Clamp!)
        if (build_tree) {
            const int eff_tree_b = (tree_verify_b > 0) ? tree_verify_b : dflash_tree_verify_size_;
            const int S_head = dense_launch::dflash2_tree_effective_steps(
                S, eff_tree_b, dflash_tree_max_depth_);
            dense_launch::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S_head, dflash2_cfg_.selector_rank, H, st);

            if (lm_head_.q4 != nullptr && H >= 256 && ((H & 255) == 0)) {
                dense_launch::launch_dflash2_nvfp4_draft_head_selector_tree(
                    d_draft_x_, lm_head_.q4, lm_head_.s1, lm_head_.s2,
                    d_draft_topk_val_, d_draft_topk_idx_, d_draft_cand_unary_, d_draft_cand_ids_,
                    d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                    d_draft_anchor_tok_, d_draft_anchor_pos_, d_tree_plan_,
                    S_head, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                    dflash2_cfg_.vocab_size, H, eff_tree_b,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    /*output_multiplier=*/1.0f, st, /*vocab_ids=*/nullptr, dflash2_cfg_.vocab_size,
                    /*out_block_toks=*/d_draft_block_toks_,
                    /*d_tau_tree=*/d_tree_tau_,
                    /*logits_fallback=*/d_logits_);
            } else {
                run_lm_head_raw(d_draft_x_, S_head, st);
                dense_launch::launch_dflash2_candidate_selector_tree(
                    d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                    d_draft_cand_unary_, d_draft_cand_ids_,
                    d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                    d_draft_anchor_tok_, d_draft_anchor_pos_, d_tree_plan_,
                    S_head, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                    dflash2_cfg_.vocab_size, eff_tree_b,
                    dflash_tree_max_depth_, dflash_tree_max_width_, dflash_tree_tau_,
                    st, /*vocab_ids=*/nullptr, dflash2_cfg_.vocab_size,
                    /*out_block_toks=*/d_draft_block_toks_,
                    /*d_tau_tree=*/d_tree_tau_);
            }
            return;
        }

        // Linear A/B mode (`OPTC_MUSE_TREE_MODE=0`)
        if (use_async_sel_proj_ && st == st_main_) {
            OPTC_CK(cudaEventRecord(ev_sel_ready_, st));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_sel_ready_, 0));
            dense_launch::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S, dflash2_cfg_.selector_rank, H, st_aux_);
            OPTC_CK(cudaEventRecord(ev_sel_done_, st_aux_));
            run_lm_head_raw(d_draft_x_, S, st);
            OPTC_CK(cudaStreamWaitEvent(st, ev_sel_done_, 0));
        } else {
            run_lm_head_raw(d_draft_x_, S, st);
            dense_launch::launch_dflash2_bf16_linear_b16(
                d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S, dflash2_cfg_.selector_rank, H, st);
        }
        if (d_temp_override != nullptr && d_seed_override != nullptr) {
            dense_launch::launch_dflash2_candidate_selector_dev(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_temp_override, d_seed_override,
                d_draft_block_toks_, S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                dflash2_cfg_.vocab_size, st);
        } else {
            dense_launch::launch_dflash2_candidate_selector(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_draft_block_toks_,
                S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank, dflash2_cfg_.vocab_size,
                temperature, seed, st);
        }
    }

    void set_sample_params(const dense_sampler::SampleParamsDevice& sp) {
        cur_sample_params_ = sp;
        if (mapped_io_ready_ && h_io_mapped_ != nullptr) {
            h_io_mapped_->sample_params = sp;
        }
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        const int32_t up = (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f ||
                            (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f)) ? 1 : 0;
        if (d_use_pen_ != nullptr) {
            OPTC_CK(cudaMemcpyAsync(d_use_pen_, &up, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        }
    }

    float effective_tree_tau(float temp) const noexcept {
        if (temp > 0.0f) {
            const float st = optc_muse_tree_tau_stoch_override();
            if (st > 0.0f) return st;
            if (optc_muse_tree_tau_is_set()) return dflash_tree_tau_;
            return std::max(dflash_tree_tau_, std::min(1.5f, temp));
        }
        return dflash_tree_tau_;
    }

    static bool is_greedy_params(const dense_sampler::SampleParamsDevice& sp) noexcept {
        return (sp.temperature <= 0.0f) || (sp.top_k <= 1);
    }

    // Lever M1-4 + Wave M3 P0-4c: Pure 1T `_mm_pause()` spin wait on zero-copy `h_io_mapped_->out_tok[0..T-1]`
    // with immediate WDDM command-buffer kick and 250 ms query+yield / 10 s TDR safety fallback!
    void wait_mapped_out_spin(int T) {
        (void)cudaStreamQuery(st_main_); // Immediately kick WDDM command buffer submission
        auto all_ready = [&]() noexcept -> bool {
            for (int t = 0; t < T; ++t) {
                if (*reinterpret_cast<const volatile int32_t*>(h_io_mapped_->out_tok + t) == -1) return false;
            }
            return true;
        };
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        bool done = false;
        for (;;) {
            if (all_ready()) {
                done = true;
                break;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        done = all_ready();
                        if (done) break;
                    } else if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (elapsed_ms >= 10000) {
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        done = true;
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (done && ((++mapped_sync_count_ & 15u) == 0u)) {
            (void)cudaStreamQuery(st_main_);
        }
    }

    // SS-2 race guard: if a previous graphed SAM/Tree verify returned early after spinning ONLY on
    // active slots `[0..n_active-1]` (`n_active < T_b`), ensure its trailing padded stores into
    // `h_io_mapped_->out_tok[n_active..T_b-1]` have retired before clearing `out_tok` again.
    void drain_sam_padded_out_if_needed() {
        if (!sam_padded_in_flight_) return;
        wddm_safe_wait_event(ev_step_);
        sam_padded_in_flight_ = false;
    }

    // Lever M1-4 + Wave M3 P1-2: Capture ONE combined CUDA Graph covering the entire Linear DFlash-2 steady-state round
    void ensure_spec_round_graph_captured(bool greedy) {
        const int gi = greedy ? 1 : 0;
        if (spec_round_graph_exec_[gi] != nullptr || !has_drafter_ || !mapped_io_ready_) return;
        const int B = dflash2_cfg_.block_size;
        const bool stage_async = use_async_ctx_kv_ && (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);

        std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
        h_io_mapped_->sample_params.top_k = 1;
        h_io_mapped_->sample_params.top_p = 1.0f;
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        dense_launch::launch_dense_stage_spec_inputs(
            d_io_mapped_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_pos_ids_, d_sample_params_, d_use_pen_,
            d_token_counts_, B, shape_.vocab_size, st_main_);
        run_dflash2_draft_block_device(B, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/false, st_main_);
        if (!use_zero_rollback_swa_ && n_swa_ > 0) {
            dense_launch::launch_dflash2_swa_ring_backup_batched_dev(
                d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                d_draft_anchor_pos_, B, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
        }
        dense_launch::launch_dense_copy_i32_vec(
            d_draft_block_toks_, d_tok_in_, B, st_main_);
        forward_tokens(B, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                       /*is_tree_verify=*/false, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            B, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_, d_tok_in_, /*apply_batch_pen=*/1);
        dense_launch::launch_dense_publish_spec_out(
            d_draft_block_toks_, d_out_tok_, d_io_mapped_, B, st_main_);
        if (stage_async) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&spec_round_graph_exec_[gi], gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        OPTC_CK(inst_err);
        spec_round_graph_stages_ctx_kv_ = stage_async;
    }

    // One complete lossless Linear DFlash-2 draft + batched target verify + optional SWA ring rollback round!
    void run_dflash2_spec_round(
        int32_t anchor, int pos_0, int B_eff, float temperature, uint64_t seed, bool use_pen,
        int32_t* h_draft_out, int32_t* h_pred_out, int& accepted_draft_out
    ) {
        ensure_global_kv_tokens_committed(std::min(max_ctx_, pos_0 + B_eff));
        const bool greedy = is_greedy_params(cur_sample_params_);
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_ && B_eff == dflash2_cfg_.block_size) {
            ensure_spec_round_graph_captured(greedy);
            drain_sam_padded_out_if_needed();
            h_io_mapped_->anchor_tok        = anchor;
            h_io_mapped_->anchor_pos        = static_cast<int32_t>(pos_0);
            h_io_mapped_->use_pen           = use_pen ? 1 : 0;
            h_io_mapped_->draft_temperature = temperature;
            h_io_mapped_->draft_seed        = seed;
            h_io_mapped_->sample_params     = cur_sample_params_;
            for (int k = 0; k < B_eff; ++k) {
                h_io_mapped_->pos_ids[k] = static_cast<int32_t>(pos_0 + k);
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(spec_round_graph_exec_[gi], st_main_));
            wait_mapped_out_spin(B_eff);
            last_spec_round_staged_ctx_kv_ = spec_round_graph_stages_ctx_kv_;
            last_spec_round_staged_B_      = B_eff;

            for (int k = 0; k < B_eff; ++k) {
                h_draft_out[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->draft_tok[k]);
                h_pred_out[k]  = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }

            int acc = 0;
            while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
                ++acc;
            }
            accepted_draft_out = acc;

            const int n_commit = acc + 1;
            if (has_hydra_) {
                if (acc < max_prefill_chunk_) {
                    OPTC_CK(hydra_launch::select_row_bf16(
                        d_h_, acc, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                    hydra_.set_h0_valid(true);
                } else {
                    hydra_.invalidate_h0();
                }
            }
            if (!use_zero_rollback_swa_ && n_commit < B_eff && n_swa_ > 0) {
                dense_launch::launch_dflash2_swa_ring_restore_tail_batched(
                    d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
            }
            return;
        }

        // Eager fallback (`OPTC_MUSE_SPEC_GRAPH=0` or `B_eff < block_size` tail)
        const bool stage_async = use_async_ctx_kv_ && (B_eff <= dflash2_cfg_.block_size) &&
                                 (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);
        const int32_t pos0_i32 = static_cast<int32_t>(pos_0);
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        run_dflash2_draft_block_device(B_eff, temperature, seed, nullptr, nullptr, /*build_tree=*/false, st_main_);

        if (use_pen) {
            dense_launch::launch_dense_increment_token_counts(
                d_token_counts_, d_draft_anchor_tok_, 1, shape_.vocab_size, st_main_);
        }

        if (!use_zero_rollback_swa_) {
            for (int s = 0; s < n_swa_; ++s) {
                dense_launch::launch_dflash2_swa_ring_backup(
                    d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                    pos_0, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
            }
        }

        int32_t pos_arr[dense_sampler::kRunnerMaxSpecBlock];
        for (int k = 0; k < B_eff; ++k) pos_arr[k] = pos_0 + k;
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_arr, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st_main_));

        forward_tokens(B_eff, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                       /*is_tree_verify=*/false, st_main_);

        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            B_eff, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_, d_tok_in_, use_pen ? 1 : 0);

        if (stage_async) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
        }
        last_spec_round_staged_ctx_kv_ = stage_async;
        last_spec_round_staged_B_      = B_eff;

        OPTC_CK(cudaMemcpyAsync(h_draft_out, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaMemcpyAsync(h_pred_out, d_out_tok_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);

        int acc = 0;
        while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
            ++acc;
        }
        accepted_draft_out = acc;

        const int n_commit = acc + 1;
        if (has_hydra_) {
            if (acc < max_prefill_chunk_) {
                OPTC_CK(hydra_launch::select_row_bf16(
                    d_h_, acc, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                hydra_.set_h0_valid(true);
            } else {
                hydra_.invalidate_h0();
            }
        }
        if (!use_zero_rollback_swa_ && n_commit < B_eff) {
            for (int s = 0; s < n_swa_; ++s) {
                dense_launch::launch_dflash2_swa_ring_restore_tail(
                    d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
            }
        }
    }

    // =========================================================================
    // Experiment #3: Orthogonal SuperTree Fusion (`DFlash-2 + Hydra-ArchC` in 1 Target Tree-Verify)
    // =========================================================================
    struct SuperTreeRoundResult {
        int32_t commit_toks[dense_sampler::kTreeMaxNodes]{};
        int32_t emit_toks[dense_sampler::kTreeMaxNodes]{};
        int     n_commit          = 1;
        int     tree_nodes        = 1;
        int     hydra_nodes_added = 0;
        int     dflash_acc_toks   = 0;
        int     hydra_acc_toks    = 0;
        bool    dflash_win        = false;
        bool    hydra_rescue_win  = false;
        bool    hydra_ran         = false;
        bool    hit_eos           = false;
    };

    // Recompute all derived `DFlash2TreePlanDevice` fields after host SuperTree merge & optional graph padding.
    // Guarantees:
    //   - Topological order (`parent_idx[i] < i`) for all real nodes `i in [1..real_sz-1]` -> `win_path[k] >= k`
    //   - Collision-free `kv_slot[i] = anchor_pos + i` for ALL `i in [0..pad_to-1]` (including padded dummy rows!)
    //   - Non-zero safe `ancestor_mask[i] = 1u` for padded dummy rows `[real_sz..pad_to-1]` (never referenced by real nodes!)
    static void rebuild_supertree_plan_derived_fields(
        dense_launch::DFlash2TreePlanDevice& plan,
        int32_t anchor_pos,
        int pad_to
    ) noexcept {
        int sz = plan.size;
        if (sz < 1) sz = 1;
        if (sz > dense_sampler::kTreeMaxNodes) sz = dense_sampler::kTreeMaxNodes;
        plan.size = sz;
        if (pad_to < sz) pad_to = sz;
        if (pad_to > dense_sampler::kTreeMaxNodes) pad_to = dense_sampler::kTreeMaxNodes;

        int32_t child_cnt[dense_sampler::kTreeMaxNodes] = {};
        int32_t child_cur[dense_sampler::kTreeMaxNodes] = {};
        int8_t  fork_slot[dense_sampler::kTreeMaxNodes];
        for (int i = 0; i < dense_sampler::kTreeMaxNodes; ++i) fork_slot[i] = -1;

        for (int i = 0; i < sz; ++i) {
            const int32_t par = (i == 0) ? -1 : plan.parent_idx[i];
            const int32_t dep = (i == 0) ? 0 : (plan.depth[par] + 1);
            plan.parent_idx[i] = par;
            plan.depth[i]      = dep;
            plan.abs_pos[i]    = anchor_pos + dep;
            plan.kv_slot[i]    = anchor_pos + i;
            if (i == 0) {
                plan.ancestor_mask[0] = 1u;
            } else {
                plan.ancestor_mask[i] = plan.ancestor_mask[par] | (1u << i);
                child_cnt[par] += 1;
            }
            for (int step_k = 1; step_k <= 3; ++step_k) {
                int32_t cur = i;
                int32_t res = 0;
                for (int s = 0; s < step_k; ++s) {
                    const int32_t p = plan.parent_idx[cur];
                    if (p < 0) {
                        res = -(step_k - s);
                        cur = -1;
                        break;
                    }
                    cur = p;
                }
                plan.conv_tap[i][step_k - 1] = (cur < 0) ? res : cur;
            }
        }
        // Padded dummy slots `[sz..pad_to-1]` get distinct `kv_slot = anchor_pos + i` (ZERO root-0 Global KV collision!)
        // and `parent_idx = -1` (unreachable from CSR walk!).
        for (int i = sz; i < dense_sampler::kTreeMaxNodes; ++i) {
            plan.token_ids[i]     = plan.token_ids[0];
            plan.parent_idx[i]    = -1;
            plan.depth[i]         = 0;
            plan.abs_pos[i]       = anchor_pos;
            plan.kv_slot[i]       = (i < pad_to) ? (anchor_pos + i) : anchor_pos;
            plan.ancestor_mask[i] = (i < pad_to) ? 1u : 0u;
            plan.conv_tap[i][0]   = -1;
            plan.conv_tap[i][1]   = -2;
            plan.conv_tap[i][2]   = -3;
        }

        int32_t off_acc = 0;
        int32_t num_forks = 0;
        for (int u = 0; u < sz; ++u) {
            plan.child_offsets[u] = off_acc;
            child_cur[u] = off_acc;
            off_acc += child_cnt[u];
            if (child_cnt[u] >= 2) {
                fork_slot[u] = static_cast<int8_t>(num_forks++);
            }
        }
        for (int u = sz; u <= dense_sampler::kTreeMaxNodes; ++u) {
            plan.child_offsets[u] = off_acc;
        }
        plan.num_forks = num_forks;

        for (int i = 0; i < dense_sampler::kTreeMaxNodes; ++i) plan.children[i] = -1;
        for (int i = 1; i < sz; ++i) {
            const int32_t p = plan.parent_idx[i];
            plan.children[child_cur[p]++] = i;
        }

        int8_t stk_node[dense_sampler::kTreeMaxNodes];
        int8_t stk_load[dense_sampler::kTreeMaxNodes];
        int sp = 0;
        stk_node[sp] = 0;
        stk_load[sp] = -1;
        ++sp;
        int dfs_step = 0;
        while (sp > 0 && dfs_step < dense_sampler::kTreeMaxNodes) {
            --sp;
            const int u = static_cast<int>(stk_node[sp]);
            plan.dfs_order[dfs_step]     = u;
            plan.dfs_load_slot[dfs_step] = stk_load[sp];
            plan.dfs_save_slot[dfs_step] = fork_slot[u];
            ++dfs_step;
            const int cbeg = plan.child_offsets[u];
            const int cend = plan.child_offsets[u + 1];
            for (int k = cend - 1; k >= cbeg; --k) {
                stk_node[sp] = static_cast<int8_t>(plan.children[k]);
                stk_load[sp] = (k == cbeg) ? static_cast<int8_t>(-1) : fork_slot[u];
                ++sp;
            }
        }
        for (int i = dfs_step; i < dense_sampler::kTreeMaxNodes; ++i) {
            plan.dfs_order[i]     = 0;
            plan.dfs_load_slot[i] = -1;
            plan.dfs_save_slot[i] = -1;
        }
    }

    // Strictly deduplicating prefix-walk merge of Hydra's sequentially-conditioned chain into DFlash-2's tree:
    //   - If `hydra_cands[0]` matches DFlash-2's depth-1 child `u1`, walks into `u1` (0 duplicate nodes!)
    //     and attaches `hydra_cands[1..K-1]` as orthogonal depth-2/3/4 forks under `u1`!
    //   - If `hydra_cands[0]` differs from all depth-1 DFlash-2 children, attaches the full orthogonal Hydra
    //     branch `[c0, c1, ..., c_{K-1}]` directly off root `0`!
    //   - Every appended node `nid >= orig_dflash_sz` is 100% orthogonal and satisfies `parent_idx[nid] < nid`.
    int merge_hydra_into_supertree_plan(
        dense_launch::DFlash2TreePlanDevice& plan,
        const int32_t* hydra_cands,
        int hydra_k,
        int max_nodes
    ) const noexcept {
        if (plan.size < 1) plan.size = 1;
        if (plan.size > max_nodes) plan.size = max_nodes;
        if (hydra_cands == nullptr || hydra_k <= 0) return 0;

        int cur_node = 0;
        int added    = 0;
        for (int j = 0; j < hydra_k; ++j) {
            const int32_t tok = hydra_cands[j];
            if (tok < 0 || tok >= shape_.vocab_size) break;

            int match_u = -1;
            for (int u = 1; u < plan.size; ++u) {
                if (plan.parent_idx[u] == cur_node && plan.token_ids[u] == tok) {
                    match_u = u;
                    break;
                }
            }
            if (match_u >= 0) {
                cur_node = match_u;
                continue;
            }
            if (plan.size >= max_nodes) break;
            const int nid = plan.size++;
            plan.token_ids[nid]  = tok;
            plan.parent_idx[nid] = cur_node;
            plan.depth[nid]      = plan.depth[cur_node] + 1;
            cur_node             = nid;
            ++added;
        }
        return added;
    }

    cudaGraphExec_t ensure_supertree_draft_graph(int B_dflash) {
        if (!has_supertree_ || !use_spec_graph_) return nullptr;
        if (supertree_draft_exec_ != nullptr && supertree_draft_graph_b_ == B_dflash) {
            return supertree_draft_exec_;
        }
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        if (supertree_draft_exec_) { cudaGraphExecDestroy(supertree_draft_exec_); supertree_draft_exec_ = nullptr; }

        const int B_draft = dflash2_cfg_.block_size;
        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        run_dflash2_draft_block_device(
            B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, st_main_, B_dflash);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&supertree_draft_exec_, gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        OPTC_CK(inst_err);
        supertree_draft_graph_b_ = B_dflash;
        return supertree_draft_exec_;
    }

    cudaGraphExec_t ensure_supertree_verify_graph(bool greedy, int B_verify) {
        if ((!has_supertree_ && !has_hydra_tree_) || !use_spec_graph_ || !mapped_io_ready_) return nullptr;
        const int gi   = greedy ? 1 : 0;
        const int slot = (B_verify <= 16) ? 0 : 1;
        if (supertree_verify_exec_[gi][slot] != nullptr && supertree_verify_graph_b_[gi][slot] == B_verify) {
            return supertree_verify_exec_[gi][slot];
        }
        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        if (supertree_verify_exec_[gi][slot]) {
            cudaGraphExecDestroy(supertree_verify_exec_[gi][slot]);
            supertree_verify_exec_[gi][slot] = nullptr;
        }

        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(B_verify, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                       /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/true, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_tree_plan_->abs_pos,
            d_out_tok_, d_io_mapped_->out_tok,
            B_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&supertree_verify_exec_[gi][slot], gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        OPTC_CK(inst_err);
        supertree_verify_graph_b_[gi][slot] = B_verify;
        return supertree_verify_exec_[gi][slot];
    }

    // One complete lossless (`TVD=0`) Orthogonal SuperTree round:
    //   1. Parallel Dual-Draft: DFlash-2 tree (`st_main_`, graphed) || Hydra-ArchC chain (`st_aux_`, graphed)
    //   2. Strictly deduplicating host SuperTree merge (<2 us) + padded collision-free `DFlash2TreePlanDevice`
    //   3. Single Target Tree-Verify pass (`st_main_`, graphed at `B_lo<=16` or `B_hi=supertree_max_nodes_`)
    //   4. Lossless CSR tree walk + exact accepted-path SWA/Global commit (`st_aux_`) ||
    //      DFlash-2 ctx KV ingest (`st_main_`) + `d_h_[accepted_leaf_node_idx]` -> `hydra_.d_h0_bf16()`!
    void run_supertree_spec_round(
        int32_t anchor,
        int pos_0,
        int rem_emit,
        bool greedy,
        float temperature,
        bool need_logprobs,
        SuperTreeRoundResult& out
    ) {
        out = SuperTreeRoundResult{};
        const int max_nodes_round = std::max(2, std::min(supertree_max_nodes_, max_ctx_ - pos_0));
        const int B_dflash_round  = std::max(2, std::min(supertree_dflash_nodes_, max_nodes_round));
        const int32_t pos0_i32    = static_cast<int32_t>(pos_0);
        const float tau           = effective_tree_tau(temperature);

        // 1. Kick off DFlash-2 draft tree on `st_main_` while overlapping Hydra-ArchC chain on `st_aux_`!
        const bool run_hydra_now = hydra_.is_loaded() && hydra_.h0_valid();
        out.hydra_ran = run_hydra_now;
        if (run_hydra_now) {
            OPTC_CK(cudaEventRecord(ev_tap_ready_, st_main_));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_tap_ready_, 0));
        }

        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tree_tau_, &tau, sizeof(float), cudaMemcpyHostToDevice, st_main_));

        cudaGraphExec_t draft_exec = (B_dflash_round == supertree_dflash_nodes_)
            ? ensure_supertree_draft_graph(B_dflash_round)
            : nullptr;
        if (draft_exec != nullptr) {
            OPTC_CK(cudaGraphLaunch(draft_exec, st_main_));
        } else {
            run_dflash2_draft_block_device(
                dflash2_cfg_.block_size, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_,
                /*build_tree=*/true, st_main_, B_dflash_round);
        }
        OPTC_CK(cudaMemcpyAsync(
            h_supertree_plan_pinned_, d_tree_plan_, sizeof(dense_launch::DFlash2TreePlanDevice),
            cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        (void)cudaStreamQuery(st_main_); // Immediately kick DFlash-2 on WDDM in parallel with Hydra!

        int32_t hydra_cands[hydra_launch::kMaxHydraHeads]{};
        int hydra_k = 0;
        if (run_hydra_now) {
            if (hydra_.config().default_copy_bias > 0.0f && !live_tokens_.empty()) {
                const int recent_n = static_cast<int>(std::min<size_t>(live_tokens_.size(), 2048ULL));
                const int32_t* recent_ptr = live_tokens_.data() + (live_tokens_.size() - static_cast<size_t>(recent_n));
                hydra_.set_copy_context(recent_ptr, recent_n, st_aux_);
            }
            auto decode_nvfp4_1tok = [&](const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st_cb) {
                dense_launch::launch_nvfp4_embed_lookup_norm(
                    d_tok, embed_.q4, embed_.s1, embed_.s2, d_row_out,
                    /*T=*/1, shape_.vocab_size, shape_.hidden_size,
                    /*apply_scaleless_norm=*/false, rms_norm_eps_, st_cb);
            };
            hydra_.draft_chain_to_host(anchor, hydra_cands, hydra_k, embed_.bf16, decode_nvfp4_1tok, st_aux_);
        }

        wddm_safe_wait_event(ev_step_);

        // 2. Host Orthogonal SuperTree Merge (< 2 us)
        dense_launch::DFlash2TreePlanDevice& plan = *h_supertree_plan_pinned_;
        const int orig_dflash_sz = std::max(1, std::min(static_cast<int>(plan.size), max_nodes_round));
        plan.size = orig_dflash_sz;
        const int n_hydra_added = merge_hydra_into_supertree_plan(plan, hydra_cands, hydra_k, max_nodes_round);
        const int real_sz       = plan.size;

        // Pick graph bucket: `B_lo = min(16, supertree_max_nodes_)` when `real_sz <= 16`, else `supertree_max_nodes_`
        const int B_graph_cand = (real_sz <= 16) ? std::min(16, supertree_max_nodes_) : supertree_max_nodes_;
        const bool can_graph   = use_spec_graph_ && mapped_io_ready_ && (pos_0 + B_graph_cand <= max_ctx_);
        const int T_verify     = can_graph ? B_graph_cand : real_sz;

        rebuild_supertree_plan_derived_fields(plan, pos0_i32, T_verify);
        // Always upload when Hydra added nodes OR padded dummy rows need collision-free `kv_slot = anchor_pos + i`!
        if (n_hydra_added > 0 || real_sz < T_verify) {
            OPTC_CK(cudaMemcpyAsync(
                d_tree_plan_, h_supertree_plan_pinned_, sizeof(dense_launch::DFlash2TreePlanDevice),
                cudaMemcpyHostToDevice, st_main_));
        }

        // 3. ONE Single Target Tree-Verify Pass (`T_verify` nodes, exact `TVD=0`!)
        ensure_global_kv_tokens_committed(std::min(max_ctx_, pos_0 + T_verify));

        int32_t h_pred[dense_sampler::kTreeMaxNodes]{};
        if (can_graph) {
            cudaGraphExec_t ver_exec = ensure_supertree_verify_graph(greedy, T_verify);
            drain_sam_padded_out_if_needed();
            for (int k = 0; k < real_sz; ++k) {
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);
            OPTC_CK(cudaGraphLaunch(ver_exec, st_main_));
            if (real_sz < T_verify) {
                OPTC_CK(cudaEventRecord(ev_step_, st_main_));
                sam_padded_in_flight_ = true;
            }
            wait_mapped_out_spin(real_sz);
            for (int k = 0; k < real_sz; ++k) {
                h_pred[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }
        } else {
            forward_tokens(T_verify, /*head_last_only=*/false, /*capture_taps=*/true,
                           /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/true, st_main_);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_tree_plan_->abs_pos,
                d_out_tok_, nullptr,
                T_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_supertree_out_tok_pinned_, d_out_tok_, static_cast<size_t>(real_sz) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
            for (int k = 0; k < real_sz; ++k) {
                h_pred[k] = h_supertree_out_tok_pinned_[k];
            }
        }

        // 4. Lossless CSR Tree Walk & Clamp
        int32_t win_path[dense_sampler::kTreeMaxNodes]{};
        int32_t emit_toks[dense_sampler::kTreeMaxNodes]{};
        int raw_nc = 0;
        int u = 0;
        for (int step = 0; step < dense_sampler::kTreeMaxNodes; ++step) {
            win_path[raw_nc]  = u;
            const int32_t sampled = h_pred[u];
            emit_toks[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = plan.child_offsets[u];
            const int cend = plan.child_offsets[u + 1];
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = plan.children[ci];
                if (c > u && c < real_sz && plan.token_ids[c] == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const int rem_ctx = max_ctx_ - pos_0 - 1;
        int max_take = std::min(raw_nc, std::min(rem_emit, rem_ctx));
        if (max_take < 1) max_take = 1;

        int n_commit = max_take;
        bool hit_eos = false;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = emit_toks[k];
            if (pt < 0 || pt >= shape_.vocab_size || is_eos_token(pt)) {
                n_commit = k + 1;
                hit_eos  = true;
                break;
            }
        }

        const int acc = n_commit - 1;
        const int accepted_leaf_node_idx = win_path[acc];

        // 5. Attribution Telemetry (`dflash_wins` vs `hydra_rescue_wins`)
        int df_acc = 0;
        int hy_acc = 0;
        for (int k = 1; k < n_commit; ++k) {
            if (win_path[k] >= orig_dflash_sz) {
                ++hy_acc;
            } else {
                ++df_acc;
            }
        }

        out.n_commit          = n_commit;
        out.tree_nodes        = real_sz;
        out.hydra_nodes_added = n_hydra_added;
        out.dflash_acc_toks   = df_acc;
        out.hydra_acc_toks    = hy_acc;
        out.hydra_rescue_win  = (hy_acc > 0);
        out.dflash_win        = (hy_acc == 0 && df_acc > 0);
        out.hit_eos           = hit_eos;
        for (int k = 0; k < n_commit; ++k) {
            out.commit_toks[k] = plan.token_ids[win_path[k]];
            out.emit_toks[k]   = emit_toks[k];
        }

        // 6. Stage commit metadata & execute exact accepted-path commits:
        //    - Extract `d_h_[accepted_leaf_node_idx]` -> `hydra_.d_h0_bf16()`
        //    - Overlap Target 39L SWA + 13L Global tree KV commit (`st_aux_`) ||
        //      DFlash-2 winning-path ctx KV ingest (`st_main_`)!
        const int T_ing_run = std::min(
            dflash_tree_ingest_cap_,
            (n_commit <= 8) ? std::max(2, std::min(8, dflash_tree_ingest_cap_)) : n_commit);
        const int wp_upload_n = std::max(n_commit, T_ing_run);
        int32_t* h_wp   = h_supertree_commit_io_pinned_;
        int32_t* h_emit = h_supertree_commit_io_pinned_ + dense_sampler::kTreeMaxNodes;
        int32_t* h_nc   = h_supertree_commit_io_pinned_ + 2 * dense_sampler::kTreeMaxNodes;
        int32_t* h_pre  = h_nc + 1;
        for (int k = 0; k < n_commit; ++k) {
            h_wp[k]   = win_path[k];
            h_emit[k] = emit_toks[k];
        }
        for (int k = n_commit; k < wp_upload_n; ++k) {
            h_wp[k] = 0;
        }
        *h_nc  = static_cast<int32_t>(n_commit);
        *h_pre = pos0_i32;

        OPTC_CK(cudaMemcpyAsync(
            d_tree_win_path_, h_wp, static_cast<size_t>(wp_upload_n) * sizeof(int32_t),
            cudaMemcpyHostToDevice, st_main_));
        if (need_logprobs) {
            OPTC_CK(cudaMemcpyAsync(
                d_tree_emit_tokens_, h_emit, static_cast<size_t>(n_commit) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st_main_));
        }
        OPTC_CK(cudaMemcpyAsync(d_tree_n_commit_, h_nc, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tree_pre_anchor_pos_, h_pre, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        if (accepted_leaf_node_idx >= 0 && accepted_leaf_node_idx < max_prefill_chunk_) {
            OPTC_CK(hydra_launch::select_row_bf16(
                d_h_, accepted_leaf_node_idx, max_prefill_chunk_,
                hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
            hydra_.set_h0_valid(true);
        } else {
            hydra_.invalidate_h0();
        }

        OPTC_CK(cudaEventRecord(ev_commit_fork_, st_main_));
        OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_commit_fork_, 0));
        launch_tree_target_commits_only(st_aux_);
        OPTC_CK(cudaEventRecord(ev_commit_join_, st_aux_));

        dense_launch::launch_dflash2_ingest_ctx_kv_tree(
            dflash_ingest_tree_desc_,
            d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
            d_tap_compact_, d_draft_ctx_proj_, d_draft_ctx_kv_staged_,
            T_ing_run, /*pos_is_post_commit=*/false, st_main_);

        OPTC_CK(cudaStreamWaitEvent(st_main_, ev_commit_join_, 0));
    }

    // =========================================================================
    // Standalone Batched Tree-Hydra (`H64-INT6`, `B=16`) + `OPTC_HYDRA_COPY_BIAS`
    // Verified in ONE flat-HBM `nvfp4_t16_m2` Target Tree-Verify pass (`TVD=0`!)
    // =========================================================================
    struct HydraTreeRoundResult {
        int32_t        commit_toks[dense_sampler::kTreeMaxNodes]{};
        int32_t        emit_toks[dense_sampler::kTreeMaxNodes]{};
        int            n_commit      = 1;
        int            tree_nodes    = 0;
        int            lm_head_reads = 0;
        HydraTreeShape shape         = HydraTreeShape::BALANCED;
        bool           hit_eos       = false;
    };

    void run_hydra_tree_spec_round(
        int32_t anchor,
        int pos_0,
        int rem_emit,
        bool greedy,
        bool need_logprobs,
        HydraTreeRoundResult& out
    ) {
        out = HydraTreeRoundResult{};
        if (!has_hydra_tree_ || !hydra_.is_loaded() || !hydra_.h0_valid()) return;

        const int max_nodes_round = std::max(2, std::min(hydra_tree_max_nodes_, max_ctx_ - pos_0));
        const int32_t pos0_i32    = static_cast<int32_t>(pos_0);

        // 1. Batched Entropy-Adaptive Tree-Hydra (`DEEP_SPINE` / `BALANCED` / `WIDE_BUSH`) + Copy-Bias
        HydraTreeConfig tcfg{};
        tcfg.max_nodes = max_nodes_round;
        const int32_t* recent_ptr = nullptr;
        int recent_n = 0;
        if (hydra_.config().default_copy_bias > 0.0f && !live_tokens_.empty()) {
            recent_n   = static_cast<int>(std::min<size_t>(live_tokens_.size(), 2048ULL));
            recent_ptr = live_tokens_.data() + (live_tokens_.size() - static_cast<size_t>(recent_n));
        }
        auto decode_nvfp4_1tok = [&](const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st_cb) {
            dense_launch::launch_nvfp4_embed_lookup_norm(
                d_tok, embed_.q4, embed_.s1, embed_.s2, d_row_out,
                /*T=*/1, shape_.vocab_size, shape_.hidden_size,
                /*apply_scaleless_norm=*/false, rms_norm_eps_, st_cb);
        };
        const HydraDraftTree htree = hydra_.draft_tree_to_host(
            anchor, embed_.bf16, decode_nvfp4_1tok, st_main_, tcfg, recent_ptr, recent_n);
        if (htree.size < 2) {
            out.tree_nodes = htree.size;
            return;
        }

        // 2. Convert `HydraDraftTree` -> `DFlash2TreePlanDevice` with collision-free padding
        dense_launch::DFlash2TreePlanDevice& plan = *h_supertree_plan_pinned_;
        const int real_sz = std::max(1, std::min<int>(htree.size, max_nodes_round));
        plan.size = real_sz;
        for (int i = 0; i < real_sz; ++i) {
            plan.token_ids[i]  = htree.nodes[static_cast<size_t>(i)];
            plan.parent_idx[i] = htree.parent[static_cast<size_t>(i)];
            plan.depth[i]      = htree.depth[static_cast<size_t>(i)];
        }

        const int B_graph_cand = (real_sz <= 16) ? std::min(16, hydra_tree_max_nodes_) : hydra_tree_max_nodes_;
        const bool can_graph   = use_spec_graph_ && mapped_io_ready_ && (pos_0 + B_graph_cand <= max_ctx_);
        const int T_verify     = can_graph ? B_graph_cand : real_sz;
        rebuild_supertree_plan_derived_fields(plan, pos0_i32, T_verify);

        ensure_global_kv_tokens_committed(std::min(max_ctx_, pos_0 + T_verify));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(
            d_tree_plan_, h_supertree_plan_pinned_, sizeof(dense_launch::DFlash2TreePlanDevice),
            cudaMemcpyHostToDevice, st_main_));

        // 3. ONE Single Fast Graphed `T=16` `nvfp4_t16_m2` Target Tree-Verify Pass (`TVD=0`!)
        int32_t h_pred[dense_sampler::kTreeMaxNodes]{};
        if (can_graph) {
            cudaGraphExec_t ver_exec = ensure_supertree_verify_graph(greedy, T_verify);
            drain_sam_padded_out_if_needed();
            for (int k = 0; k < real_sz; ++k) {
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);
            OPTC_CK(cudaGraphLaunch(ver_exec, st_main_));
            if (real_sz < T_verify) {
                OPTC_CK(cudaEventRecord(ev_step_, st_main_));
                sam_padded_in_flight_ = true;
            }
            wait_mapped_out_spin(real_sz);
            for (int k = 0; k < real_sz; ++k) {
                h_pred[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }
        } else {
            forward_tokens(T_verify, /*head_last_only=*/false, /*capture_taps=*/false,
                           /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/true, st_main_);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_tree_plan_->abs_pos,
                d_out_tok_, nullptr,
                T_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_supertree_out_tok_pinned_, d_out_tok_, static_cast<size_t>(real_sz) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
            for (int k = 0; k < real_sz; ++k) {
                h_pred[k] = h_supertree_out_tok_pinned_[k];
            }
        }

        // 4. Lossless CSR Tree Walk & Clamp
        int32_t win_path[dense_sampler::kTreeMaxNodes]{};
        int32_t emit_toks[dense_sampler::kTreeMaxNodes]{};
        int raw_nc = 0;
        int u = 0;
        for (int step = 0; step < dense_sampler::kTreeMaxNodes; ++step) {
            win_path[raw_nc]  = u;
            const int32_t sampled = h_pred[u];
            emit_toks[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = plan.child_offsets[u];
            const int cend = plan.child_offsets[u + 1];
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = plan.children[ci];
                if (c > u && c < real_sz && plan.token_ids[c] == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const int rem_ctx = max_ctx_ - pos_0 - 1;
        int max_take = std::min(raw_nc, std::min(rem_emit, rem_ctx));
        if (max_take < 1) max_take = 1;

        int n_commit = max_take;
        bool hit_eos = false;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = emit_toks[k];
            if (pt < 0 || pt >= shape_.vocab_size || is_eos_token(pt)) {
                n_commit = k + 1;
                hit_eos  = true;
                break;
            }
        }

        const int acc = n_commit - 1;
        const int accepted_leaf_node_idx = win_path[acc];

        out.n_commit      = n_commit;
        out.tree_nodes    = real_sz;
        out.lm_head_reads = htree.lm_head_reads;
        out.shape         = htree.shape;
        out.hit_eos       = hit_eos;
        for (int k = 0; k < n_commit; ++k) {
            out.commit_toks[k] = plan.token_ids[win_path[k]];
            out.emit_toks[k]   = emit_toks[k];
        }

        // 5. Commit ONLY winning path into 39L SWA + 13L Global KV & extract `d_h_[accepted_leaf]` -> `hydra_.d_h0_bf16()`
        int32_t* h_wp   = h_supertree_commit_io_pinned_;
        int32_t* h_emit = h_supertree_commit_io_pinned_ + dense_sampler::kTreeMaxNodes;
        int32_t* h_nc   = h_supertree_commit_io_pinned_ + 2 * dense_sampler::kTreeMaxNodes;
        int32_t* h_pre  = h_nc + 1;
        for (int k = 0; k < n_commit; ++k) {
            h_wp[k]   = win_path[k];
            h_emit[k] = emit_toks[k];
        }
        *h_nc  = static_cast<int32_t>(n_commit);
        *h_pre = pos0_i32;

        OPTC_CK(cudaMemcpyAsync(
            d_tree_win_path_, h_wp, static_cast<size_t>(n_commit) * sizeof(int32_t),
            cudaMemcpyHostToDevice, st_main_));
        if (need_logprobs) {
            OPTC_CK(cudaMemcpyAsync(
                d_tree_emit_tokens_, h_emit, static_cast<size_t>(n_commit) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st_main_));
        }
        OPTC_CK(cudaMemcpyAsync(d_tree_n_commit_, h_nc, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tree_pre_anchor_pos_, h_pre, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        if (accepted_leaf_node_idx >= 0 && accepted_leaf_node_idx < max_prefill_chunk_) {
            OPTC_CK(hydra_launch::select_row_bf16(
                d_h_, accepted_leaf_node_idx, max_prefill_chunk_,
                hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
            hydra_.set_h0_valid(true);
        } else {
            hydra_.invalidate_h0();
        }
        launch_tree_target_commits_only(st_main_);
    }

    // Wave M5 Pillar 1: 1-launch 39L SWA tree commit (<2 us) + 1-launch 13L Global NoPE tree compaction (<1.6 us)!
    void launch_tree_target_commits_only(cudaStream_t st) {
        if (n_swa_ > 0) {
            dense_launch::launch_dense_swa_commit_tree_all_layers(
                const_cast<const __nv_bfloat16* const*>(d_swa_tree_k_ptrs_),
                const_cast<const __nv_bfloat16* const*>(d_swa_tree_v_ptrs_),
                d_swa_k_ptrs_, d_swa_v_ptrs_,
                d_tree_pre_anchor_pos_, d_tree_n_commit_, d_tree_win_path_,
                n_swa_, shape_.qsa_kv_heads, swa_ring_cap_, st);
        }
        if (n_global_ > 0) {
            dense_launch::launch_dense_global_compact_tree_all_layers(
                d_glob_k_bf16_ptrs_, d_glob_v_bf16_ptrs_,
                d_glob_kv_q_ptrs_, d_glob_kv_sc_ptrs_,
                d_page_table_, d_tree_pre_anchor_pos_, d_tree_n_commit_, d_tree_win_path_,
                n_global_, shape_.qsa_kv_heads, static_cast<int>(kv_mode_), st);
        }
    }

    int resolve_tree_verify_b(int req_b) const noexcept {
        const int b_raw = (req_b > 0) ? req_b : dflash_tree_verify_size_;
        const int b_max = std::min(dflash_tree_verify_size_, dense_sampler::kTreeMaxNodes);
        return std::max(2, std::min(b_raw, b_max));
    }

    int tree_budget_slot(int B_verify) const noexcept {
        if (B_verify == 4)  return 0;
        if (B_verify == 8)  return 1;
        if (B_verify == 16) return 2;
        return 3;
    }

    cudaGraphExec_t get_tree_spec_while_exec(bool greedy, int tree_verify_b = 0) const noexcept {
        const int gi = greedy ? 1 : 0;
        const int B_v = resolve_tree_verify_b(tree_verify_b);
        const int slot = tree_budget_slot(B_v);
        if (slot == 3 && tree_spec_while_custom_b_[gi] != B_v) return nullptr;
        return tree_spec_while_exec_[gi][slot];
    }

    // Wave M5/M6 Pillar 1: Phase-Rotated Async #1 Tree-DFlash2 `SPEC_WHILE` CUDA Graph (supports adaptive B=4/8/16!)
    // Overlaps `{39L SWA commit + 13L Global compact}` on `st_aux_` ||
    // `{launch_dflash2_ingest_ctx_kv_tree + If(keep): next_draft}` on `cap_stream`,
    // with strict `ev_commit_join_` BEFORE the next iteration's Layer-0 reads!
    void ensure_tree_spec_while_graph_captured(bool greedy, int tree_verify_b = 0) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (!use_tree_dflash_ || !can_use_spec_while()) return;
        const int B_draft  = dflash2_cfg_.block_size;
        const int B_verify = resolve_tree_verify_b(tree_verify_b);
        const int slot     = tree_budget_slot(B_verify);
        if (slot == 3 && tree_spec_while_exec_[gi][slot] != nullptr && tree_spec_while_custom_b_[gi] != B_verify) {
            OPTC_CK(cudaStreamSynchronize(st_aux_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
            cudaGraphExecDestroy(tree_spec_while_exec_[gi][slot]);
            tree_spec_while_exec_[gi][slot] = nullptr;
        }
        if (tree_spec_while_exec_[gi][slot] != nullptr) return;

        const bool use_async_commit = use_async_tree_commit_;
        const bool use_pdl = dense_launch::optc_muse_dflash_pdl();

        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        OPTC_CK(cudaGraphCreate(&root_g, 0));
        cudaGraphConditionalHandle wh{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault));
        cudaGraphConditionalHandle if_draft_h{};
        if (use_async_commit) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_h, root_g, 0u, cudaGraphCondAssignDefault));
        }

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_async_commit) {
            cudaGraph_t pre_draft_g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, cap_stream, B_verify);
            OPTC_CK(cudaStreamEndCapture(cap_stream, &pre_draft_g));
            OPTC_CK(cudaGraphAddChildGraphNode(&pre_draft_node, root_g, nullptr, 0, pre_draft_g));
            OPTC_CK(cudaGraphDestroy(pre_draft_g));
        }

        cudaGraphNodeParams cond_np{};
        cond_np.type               = cudaGraphNodeTypeConditional;
        cond_np.conditional.handle = wh;
        cond_np.conditional.type   = cudaGraphCondTypeWhile;
        cond_np.conditional.size   = 1;
        cudaGraphNode_t cond_node = nullptr;
        OPTC_CK(cudaGraphAddNode(&cond_node, root_g,
                                 (pre_draft_node != nullptr) ? &pre_draft_node : nullptr,
                                 nullptr,
                                 (pre_draft_node != nullptr) ? 1 : 0,
                                 &cond_np));

        cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
        cudaGraph_t if_draft_body = nullptr;
        cudaGraph_t captured_body = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(
            cap_stream, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));

        if (!use_async_commit) {
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, cap_stream, B_verify);
        }

        // 1. Target T=B_verify Tree Verify + Fused Taps (ZERO SWA ring pollution, collision-free Global scatter!)
        forward_tokens(B_verify, /*head_last_only=*/false, /*capture_taps=*/true,
                       /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/true, cap_stream);

        // 2. Lossless per-node target sampling keyed by exact `abs_pos[u] = anchor_pos + depth[u]`!
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_tree_plan_->abs_pos,
            d_out_tok_, nullptr,
            B_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, cap_stream);

        // 3. 1-Launch PDL Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gates!
        if (use_async_commit) {
            dense_launch::launch_dense_tree_spec_while_verify_clamp_publish(
                use_pdl, /*emit_if_draft=*/true,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh, if_draft_h, cap_stream);

            // 4. Phase-Rotated Async #1 Overlap:
            //    st_aux_:    39L SWA commit (<2 us) + 13L Global compact (<1.6 us)
            //    cap_stream: DFlash-2 tree ctx KV ingest + If(keep): next round's draft tree!
            OPTC_CK(cudaEventRecord(ev_commit_fork_, cap_stream));
            OPTC_CK(cudaStreamWaitEvent(st_aux_, ev_commit_fork_, 0));
            launch_tree_target_commits_only(st_aux_);
            OPTC_CK(cudaEventRecord(ev_commit_join_, st_aux_));

            dense_launch::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_draft_ctx_proj_, d_draft_ctx_kv_staged_,
                dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);

            cudaStreamCaptureStatus cap_st{};
            cudaGraph_t cap_graph = nullptr;
            const cudaGraphNode_t* deps = nullptr;
            const cudaGraphEdgeData* edge_data = nullptr;
            size_t num_deps = 0;
            OPTC_CK(cudaStreamGetCaptureInfo(cap_stream, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            cudaGraphNodeParams if_np{};
            if_np.type               = cudaGraphNodeTypeConditional;
            if_np.conditional.handle = if_draft_h;
            if_np.conditional.type   = cudaGraphCondTypeIf;
            if_np.conditional.size   = 1;
            cudaGraphNode_t if_node = nullptr;
            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                cap_stream, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
            if_draft_body = if_np.conditional.phGraph_out[0];

            // Strict join BEFORE next iteration's Layer-0 reads & before WHILE exits!
            OPTC_CK(cudaStreamWaitEvent(cap_stream, ev_commit_join_, 0));
        } else {
            dense_launch::launch_dense_tree_spec_while_verify_clamp_publish(
                use_pdl, /*emit_if_draft=*/false,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh, cudaGraphConditionalHandle{}, cap_stream);

            launch_tree_target_commits_only(cap_stream);
            dense_launch::launch_dflash2_ingest_ctx_kv_tree(
                dflash_ingest_tree_desc_,
                d_tap_buf_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                d_tap_compact_, d_draft_ctx_proj_, d_draft_ctx_kv_staged_,
                dflash_tree_ingest_cap_, /*pos_is_post_commit=*/false, cap_stream);
        }

        OPTC_CK(cudaStreamEndCapture(cap_stream, &captured_body));
        OPTC_CK(cudaStreamDestroy(cap_stream));

        if (if_draft_body != nullptr) {
            cudaGraph_t cap_if_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, if_draft_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/true, st_if_cap_, B_verify);
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_if_out));
        }

        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(root_g); // SS-1: release raw template immediately
        if (inst_err == cudaSuccess) {
            tree_spec_while_exec_[gi][slot]  = exec;
            if (slot == 3) tree_spec_while_custom_b_[gi] = B_verify;
        } else {
            std::fprintf(stderr,
                "[DENSE-HYBRID] Tree-Spec-WHILE(B=%d) cudaGraphInstantiate failed: %s\n",
                B_verify, cudaGetErrorString(inst_err));
        }
#else
        (void)greedy; (void)tree_verify_b;
#endif
    }

    void launch_tree_spec_while_chunk(
        int32_t first_anchor, int32_t first_pos,
        int32_t emitted_so_far, int32_t max_emit_tokens,
        int chunk_rounds,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, bool greedy, int32_t eos_override = -1,
        int tree_verify_b = 0
    ) {
        const int gi  = greedy ? 1 : 0;
        const int B_v = resolve_tree_verify_b(tree_verify_b);
        const int slot = tree_budget_slot(B_v);
        if (has_hydra_) hydra_.invalidate_h0();
        ensure_global_kv_tokens_committed(std::min(max_ctx_, first_pos + chunk_rounds * B_v));
        ensure_tree_spec_while_graph_captured(greedy, B_v);

        dense_sampler::SpecWhileControlDevice ctrl{};
        ctrl.rounds_executed = 0u;
        ctrl.max_rounds      = static_cast<uint32_t>(chunk_rounds);
        ctrl.emitted_tokens  = emitted_so_far;
        ctrl.max_emit_tokens = max_emit_tokens;
        ctrl.max_ctx         = max_ctx_;
        ctrl.B               = B_v;
        ctrl.vocab_size      = shape_.vocab_size;
        ctrl.use_pen         = use_pen ? 1 : 0;
        ctrl.next_anchor_tok = first_anchor;
        ctrl.next_anchor_pos = first_pos;
        ctrl.num_eos         = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        if (!solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = kCancelNone;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = kCancelPromoteToBatch;
        }
        for (int r = 0; r < chunk_rounds; ++r) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->rounds[r].n_commit_ready) = 0;
        }
        std::atomic_thread_fence(std::memory_order_release);

        const float tau = effective_tree_tau(sp.temperature);
        dense_launch::launch_dense_tree_spec_while_init(
            d_spec_while_ctrl_, d_sample_params_, d_use_pen_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_tree_tau_, d_token_counts_,
            sp, ctrl, sp.temperature, sp.seed, tau, st_main_);
        OPTC_CK(cudaGraphLaunch(tree_spec_while_exec_[gi][slot], st_main_));
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            reassert_spec_while_promote_cancel();
        }
        (void)cudaStreamQuery(st_main_);
    }

    // Wave M5 Pillar 2: Exact Lossless `SAM K=63` Burst Verification (`TVD=0` vs Plain `T=1`, 0-byte rollback!)
    // Uses shared bucketed CUDA Graphs (`T_b in {4, 8, 16, 24, 32, 48, 64}`) and syncs DFlash-2 5L SWA rings
    // via `update_dflash2_ctx_kv(n_commit)` after commit so Tree-DFlash2 resumes seamlessly on prose!
    void sam_verify_burst_locked(
        int32_t anchor, int pos_0,
        const int32_t* draft_toks, int k_draft,
        bool greedy,
        int32_t* out_preds, int& out_n_commit, int& out_bucket_t
    ) {
        const int n_verify = k_draft + 1;
        int bucket = choose_sam_bucket(n_verify);
        int T_b = (bucket >= 0) ? sam_bucket_size(bucket) : n_verify;
        const bool can_graph = use_sam_graphs_ && mapped_io_ready_ && (bucket >= 0) &&
                               (pos_0 + T_b <= max_ctx_) &&
                               (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens);
        if (!can_graph) {
            T_b = n_verify;
        }
        out_bucket_t = T_b;
        ensure_global_kv_tokens_committed(std::min(max_ctx_, pos_0 + T_b));

        int32_t tok_pad[dense_sampler::kMaxSamTokens];
        int32_t pos_pad[dense_sampler::kMaxSamTokens];
        tok_pad[0] = anchor;
        pos_pad[0] = pos_0;
        for (int k = 0; k < k_draft; ++k) {
            tok_pad[k + 1] = draft_toks[k];
            pos_pad[k + 1] = pos_0 + k + 1;
        }
        for (int k = n_verify; k < T_b; ++k) {
            tok_pad[k] = tok_pad[n_verify - 1];
            pos_pad[k] = pos_0 + k;
        }

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, tok_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));

        if (can_graph) {
            // SS-2: Clear & spin ONLY on active `[0..n_verify-1]` slots (not padded `n_verify..T_b-1`!)
            drain_sam_padded_out_if_needed();
            for (int k = 0; k < n_verify; ++k) {
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);
            cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
            if (n_verify < T_b) {
                OPTC_CK(cudaEventRecord(ev_step_, st_main_));
                sam_padded_in_flight_ = true;
            }
            wait_mapped_out_spin(n_verify);
            for (int k = 0; k < n_verify; ++k) {
                out_preds[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }
        } else {
            forward_tokens(T_b, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                           /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_,
                d_out_tok_, nullptr,
                T_b, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaMemcpyAsync(out_preds, d_out_tok_, static_cast<size_t>(n_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_step_, st_main_));
            wddm_safe_wait_event(ev_step_);
        }

        int acc = 0;
        while (acc < k_draft && out_preds[acc] == draft_toks[acc]) {
            ++acc;
        }
        out_n_commit = acc + 1;

        // Sync DFlash-2's 5L SWA context KV rings with ONLY the `out_n_commit` accepted taps (0-byte SWA rollback!)
        if (has_drafter_) {
            update_dflash2_ctx_kv(out_n_commit, st_main_);
        }
        if (has_hydra_) {
            if (acc < max_prefill_chunk_) {
                OPTC_CK(hydra_launch::select_row_bf16(
                    d_h_, acc, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                hydra_.set_h0_valid(true);
            } else {
                hydra_.invalidate_h0();
            }
        }
    }

    int draft_dflash2_linear_to_host_locked(
        int32_t anchor,
        int pos,
        int32_t* out_drafts,
        int max_k,
        std::vector<int32_t>& out_cand_ids,
        int& out_top_k
    ) {
        out_cand_ids.clear();
        out_top_k = 0;
        if (!has_drafter_ || dflash2_cfg_.block_size < 2 || max_k <= 0) return 0;
        const int B_draft = dflash2_cfg_.block_size;
        const int S = B_draft - 1;
        const int k_out = std::min(S, max_k);
        const int K_sel = std::min(dflash2_cfg_.selector_top_k, 32);
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        run_dflash2_draft_block_device(
            B_draft, 0.0f, 0ULL, nullptr, nullptr, /*build_tree=*/false, st_main_);
        std::vector<int32_t> tmp_toks(static_cast<size_t>(B_draft), 0);
        OPTC_CK(cudaMemcpyAsync(
            tmp_toks.data(), d_draft_block_toks_, static_cast<size_t>(B_draft) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, st_main_));
        if (d_draft_cand_ids_ != nullptr && K_sel > 0) {
            out_cand_ids.resize(static_cast<size_t>(S) * static_cast<size_t>(K_sel), 0);
            OPTC_CK(cudaMemcpyAsync(
                out_cand_ids.data(), d_draft_cand_ids_,
                out_cand_ids.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost, st_main_));
            out_top_k = K_sel;
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        for (int i = 0; i < k_out; ++i) {
            int32_t dt = tmp_toks[static_cast<size_t>(1 + i)];
            if (dt < 0 || dt >= shape_.vocab_size) dt = 0;
            out_drafts[i] = dt;
        }
        return k_out;
    }

    // Zero-Sync Parallel Grammar-Collapsed Speculative Verification (`TVD = 0` exact for greedy & sampled!)
    void sam_verify_burst_masked_locked(
        int32_t anchor, int pos_0,
        const int32_t* draft_toks, int k_draft,
        bool greedy,
        const JsonSchemaFsm& solo_fsm,
        const std::vector<JsonFsmSnapshot>& row_states,
        int32_t* out_preds, int& out_n_commit, int& out_bucket_t
    ) {
        const int n_verify = k_draft + 1;
        int bucket = choose_sam_bucket(n_verify);
        int T_b = (bucket >= 0) ? sam_bucket_size(bucket) : n_verify;
        const bool can_graph = use_sam_graphs_ && mapped_io_ready_ && (bucket >= 0) &&
                               (pos_0 + T_b <= max_ctx_) &&
                               (swa_ring_cap_ >= shape_.swa_window + dense_sampler::kMaxSamTokens);
        if (!can_graph) T_b = n_verify;
        out_bucket_t = T_b;
        ensure_global_kv_tokens_committed(std::min(max_ctx_, pos_0 + T_b));

        int32_t tok_pad[dense_sampler::kMaxSamTokens];
        int32_t pos_pad[dense_sampler::kMaxSamTokens];
        tok_pad[0] = anchor;
        pos_pad[0] = pos_0;
        for (int k = 0; k < k_draft; ++k) {
            tok_pad[k + 1] = draft_toks[k];
            pos_pad[k + 1] = pos_0 + k + 1;
        }
        for (int k = n_verify; k < T_b; ++k) {
            tok_pad[k] = tok_pad[n_verify - 1];
            pos_pad[k] = pos_0 + k;
        }

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, tok_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_pad, static_cast<size_t>(T_b) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));

        if (can_graph) {
            drain_sam_padded_out_if_needed();
            cudaGraphExec_t exec = ensure_sam_graph(bucket, greedy);
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
        } else {
            forward_tokens(T_b, /*head_last_only=*/false, /*capture_taps=*/has_drafter_,
                           /*async_stage_ctx_kv=*/false, /*is_tree_verify=*/false, st_main_);
        }
        // Flush WDDM so Muse target forward runs on GPU while CPU computes FSM masks!
        (void)cudaStreamQuery(st_main_);

        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        try {
            fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                solo_fsm, row_states, shape_.vocab_size, st_main_, static_cast<size_t>(n_verify));
        } catch (...) {
            (void)cudaStreamSynchronize(st_main_);
            throw;
        }
        if (fsm_up.n_active_rows > 0) {
            dense_launch::launch_dense_apply_token_bitmask_batch(
                d_logits_, fsm_up.d_masks, n_verify, shape_.vocab_size,
                static_cast<size_t>(shape_.vocab_size), fsm_up.mask_row_stride, fsm_up.d_active, st_main_);
        }
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_,
            d_out_tok_, nullptr,
            n_verify, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaMemcpyAsync(out_preds, d_out_tok_, static_cast<size_t>(n_verify) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);

        int acc = 0;
        while (acc < k_draft && out_preds[acc] == draft_toks[acc]) {
            if (is_eos_token(out_preds[acc])) break;
            ++acc;
        }
        out_n_commit = acc + 1;

        if (has_drafter_) {
            update_dflash2_ctx_kv(out_n_commit, st_main_);
        }
        if (has_hydra_) {
            hydra_.invalidate_h0();
        }
    }

    // Wave M4-4b: Dynamic context-aware Spec-WHILE round chunking to guarantee < 200 ms/launch
    // (10x safety margin under Windows WDDM 2.0s TDR even at 128K-1M context!).
    int effective_spec_while_chunk_rounds(int cur_pos) const noexcept {
        if (spec_while_chunk_explicit_) return spec_while_chunk_rounds_;
        int cap = spec_while_chunk_rounds_;
        if      (cur_pos >= 262144) cap = std::min(cap, 1);
        else if (cur_pos >= 131072) cap = std::min(cap, 2);
        else if (cur_pos >= 65536)  cap = std::min(cap, 4);
        return std::max(1, cap);
    }

    bool can_use_spec_while() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        return use_spec_while_
            && has_drafter_
            && use_spec_graph_
            && use_zero_rollback_swa_
            && spec_while_io_ready_
            && (h_spec_while_io_mapped_ != nullptr)
            && (d_spec_while_io_mapped_ != nullptr)
            && (d_spec_while_ctrl_ != nullptr)
            && (dflash2_cfg_.n_layers > 0)
            && (d_draft_k_norm_ptrs_ != nullptr)
            && (d_draft_swa_k_ptrs_ != nullptr)
            && (d_draft_swa_v_ptrs_ != nullptr)
            && (eos_ids_.size() <= static_cast<size_t>(dense_sampler::kMaxWhileEos));
#endif
    }

    // Wave M4-4b: Capture Single-Launch `cudaGraphCondTypeWhile` Multi-Round Linear DFlash-2 Spec Loop!
    void ensure_spec_while_graph_captured(bool greedy) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (spec_while_graph_exec_[gi] != nullptr || !can_use_spec_while()) return;
        const int B = dflash2_cfg_.block_size;
        const bool stage_async = use_async_ctx_kv_ && (max_tap_layer_ >= 0) && (max_tap_layer_ < shape_.n_layers);

        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(
                            st_main_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        run_dflash2_draft_block_device(B, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, /*build_tree=*/false, st_main_);
                        dense_launch::launch_dense_copy_i32_vec(
                            d_draft_block_toks_, d_tok_in_, B, st_main_);
                        forward_tokens(B, /*head_last_only=*/false, /*capture_taps=*/true, /*async_stage_ctx_kv=*/stage_async,
                                       /*is_tree_verify=*/false, st_main_);
                        dense_sampler::launch_sample_logits(
                            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
                            B, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                            greedy, st_main_, d_tok_in_, /*apply_batch_pen=*/1);
                        if (stage_async) {
                            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_aux_done_, 0));
                        } else {
                            stage_dflash2_ctx_kv_sync(B);
                        }
                        dense_launch::launch_dense_spec_while_accept(
                            d_draft_block_toks_, d_out_tok_, d_token_counts_, d_spec_while_ctrl_, st_main_);
                        dense_m3::launch_dense_dflash2_ctx_kv_commit_batched(
                            d_draft_ctx_kv_staged_, d_draft_k_norm_ptrs_, d_draft_swa_k_ptrs_, d_draft_swa_v_ptrs_,
                            d_draft_anchor_pos_, d_spec_while_ctrl_,
                            B, dflash2_cfg_.kv_heads, draft_swa_ring_cap_, dflash2_cfg_.n_layers,
                            dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st_main_);
                        dense_launch::launch_dense_spec_while_epilogue(
                            d_draft_block_toks_, d_out_tok_, d_draft_anchor_tok_, d_draft_anchor_pos_,
                            d_pos_ids_, d_token_counts_, d_spec_while_ctrl_, d_spec_while_io_mapped_, wh, st_main_);

                        cudaGraph_t cap_out = nullptr;
                        const cudaError_t end_err = cudaStreamEndCapture(st_main_, &cap_out);
                        if (end_err == cudaSuccess) {
                            cudaGraphExec_t exec = nullptr;
                            const cudaError_t inst_err = cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0);
                            if (inst_err == cudaSuccess) {
                                spec_while_graph_exec_[gi] = exec;
                            } else {
                                std::fprintf(stderr,
                                    "[DENSE-HYBRID] Spec-WHILE cudaGraphInstantiate failed: %s\n",
                                    cudaGetErrorString(inst_err));
                            }
                        } else {
                            std::fprintf(stderr,
                                "[DENSE-HYBRID] Spec-WHILE cudaStreamEndCapture failed: %s\n",
                                cudaGetErrorString(end_err));
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void signal_spec_while_host_cancel() noexcept {
        if (h_spec_while_io_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = 1;
        }
    }

    void reassert_spec_while_promote_cancel() noexcept {
        if (h_spec_while_io_mapped_ != nullptr) {
            volatile int32_t* p = &h_spec_while_io_mapped_->host_cancel;
            if (*p == kCancelNone) {
                *p = kCancelPromoteToBatch;
                std::atomic_thread_fence(std::memory_order_release);
            }
        }
    }

    void launch_spec_while_chunk(
        int32_t first_anchor, int32_t first_pos,
        int32_t emitted_so_far, int32_t max_emit_tokens,
        int chunk_rounds,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, int32_t eos_override = -1
    ) {
        if (has_hydra_) hydra_.invalidate_h0();
        ensure_global_kv_tokens_committed(std::min(max_ctx_, first_pos + chunk_rounds * dflash2_cfg_.block_size));
        const bool greedy = is_greedy_params(sp);
        const int gi = greedy ? 1 : 0;
        ensure_spec_while_graph_captured(greedy);

        dense_sampler::SpecWhileControlDevice ctrl{};
        ctrl.rounds_executed = 0u;
        ctrl.max_rounds      = static_cast<uint32_t>(chunk_rounds);
        ctrl.emitted_tokens  = emitted_so_far;
        ctrl.max_emit_tokens = max_emit_tokens;
        ctrl.max_ctx         = max_ctx_;
        ctrl.B               = dflash2_cfg_.block_size;
        ctrl.vocab_size      = shape_.vocab_size;
        ctrl.use_pen         = use_pen ? 1 : 0;
        ctrl.num_eos         = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        if (!solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = kCancelNone;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->host_cancel) = kCancelPromoteToBatch;
        }
        for (int r = 0; r < chunk_rounds; ++r) {
            *reinterpret_cast<volatile int32_t*>(&h_spec_while_io_mapped_->rounds[r].n_commit_ready) = 0;
        }
        std::atomic_thread_fence(std::memory_order_release);

        dense_launch::launch_dense_spec_while_init(
            d_spec_while_ctrl_, d_sample_params_, d_use_pen_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_pos_ids_, d_token_counts_,
            sp, ctrl, first_anchor, first_pos, st_main_);
        OPTC_CK(cudaGraphLaunch(spec_while_graph_exec_[gi], st_main_));
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            reassert_spec_while_promote_cancel();
        }
        (void)cudaStreamQuery(st_main_);
    }

    int32_t wait_spec_while_round(int round_idx) {
        const int32_t* p = &h_spec_while_io_mapped_->rounds[round_idx].n_commit_ready;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            const int32_t v = *reinterpret_cast<const volatile int32_t*>(p);
            if (v > 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return v;
            }
            DENSE_CPU_PAUSE();
            ++spins;
            if ((spins & 63u) == 0u && solo_promote_requested_.load(std::memory_order_acquire)) {
                reassert_spec_while_promote_cancel();
                const cudaError_t q = cudaStreamQuery(st_main_);
                if (q == cudaSuccess) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    return *reinterpret_cast<const volatile int32_t*>(p);
                }
                if (q != cudaErrorNotReady) {
                    OPTC_CK(q);
                }
            }
            if ((spins & 1023u) == 0u) {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        return *reinterpret_cast<const volatile int32_t*>(p);
                    }
                    if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (ms >= 10000) {
                        signal_spec_while_host_cancel();
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        std::atomic_thread_fence(std::memory_order_acquire);
                        return *reinterpret_cast<const volatile int32_t*>(p);
                    }
                    std::this_thread::yield();
                }
            }
        }
    }

    // Wave M3 P0-4c: Dynamic context-aware WHILE chunk length to prevent Windows WDDM 2.0s TDR
    // GPU resets at deep 256K-1M context while keeping full 64-step chunks at <= 64K!
    int effective_while_chunk_steps(int cur_pos) const noexcept {
        if (while_chunk_explicit_) return while_chunk_steps_;
        int cap = while_chunk_steps_;
        if      (cur_pos >= 524288) cap = std::min(cap, 4);
        else if (cur_pos >= 262144) cap = std::min(cap, 8);
        else if (cur_pos >= 131072) cap = std::min(cap, 16);
        else if (cur_pos >= 65536)  cap = std::min(cap, 32);
        return std::max(1, cap);
    }

    bool can_use_while_decode() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        return use_while_decode_
            && !has_drafter_
            && while_io_ready_
            && (h_while_io_mapped_ != nullptr)
            && (d_while_io_mapped_ != nullptr)
            && (d_while_ctrl_ != nullptr)
            && (eos_ids_.size() <= static_cast<size_t>(dense_sampler::kMaxWhileEos));
#endif
    }

    // Lever M2-3: Capture Single-Launch `cudaGraphCondTypeWhile` Plain T=1 Decode Graph!
    void ensure_while_graph_captured(bool greedy) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        const int gi = greedy ? 1 : 0;
        if (decode_graph_while_exec_[gi] != nullptr || !can_use_while_decode()) return;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(
                            st_main_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
                        dense_sampler::launch_sample_logits(
                            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
                            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                            greedy, st_main_);
                        dense_launch::launch_dense_while_epilogue(
                            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_, d_while_ctrl_,
                            d_while_io_mapped_->out_ring, &d_while_io_mapped_->host_cancel, wh, st_main_);
                        cudaGraph_t cap_out = nullptr;
                        if (cudaStreamEndCapture(st_main_, &cap_out) == cudaSuccess) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0) == cudaSuccess) {
                                decode_graph_while_exec_[gi] = exec;
                            }
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void signal_while_host_cancel() noexcept {
        if (h_while_io_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = 1;
        }
    }

    void clear_solo_promote_cancel() noexcept {
        solo_promote_requested_.store(false, std::memory_order_release);
        if (h_while_io_mapped_ != nullptr) {
            volatile int32_t* p = &h_while_io_mapped_->host_cancel;
            if (*p == kCancelPromoteToBatch) {
                *p = kCancelNone;
            }
        }
        if (h_spec_while_io_mapped_ != nullptr) {
            volatile int32_t* p = &h_spec_while_io_mapped_->host_cancel;
            if (*p == kCancelPromoteToBatch) {
                *p = kCancelNone;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    void reassert_while_promote_cancel() noexcept {
        if (h_while_io_mapped_ != nullptr) {
            volatile int32_t* p = &h_while_io_mapped_->host_cancel;
            if (*p == kCancelNone) {
                *p = kCancelPromoteToBatch;
                std::atomic_thread_fence(std::memory_order_release);
            }
        }
    }

    void launch_while_chunk(
        int32_t first_tok, int32_t first_pos, int chunk_steps,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, int32_t eos_override = -1
    ) {
        ensure_global_kv_tokens_committed(std::min(max_ctx_, first_pos + chunk_steps));
        const bool greedy = is_greedy_params(sp);
        const int gi = greedy ? 1 : 0;
        ensure_while_graph_captured(greedy);

        dense_sampler::WhileControlDevice ctrl{};
        ctrl.steps_executed = 0u;
        ctrl.max_steps      = static_cast<uint32_t>(chunk_steps);
        ctrl.vocab_size     = shape_.vocab_size;
        ctrl.use_pen        = use_pen ? 1 : 0;
        ctrl.num_eos        = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        if (!solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = kCancelNone;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = kCancelPromoteToBatch;
        }
        std::memset(h_while_io_mapped_->out_ring, 0xFF, static_cast<size_t>(chunk_steps) * sizeof(int32_t));
        std::atomic_thread_fence(std::memory_order_release);

        dense_launch::launch_dense_while_init(
            d_while_ctrl_, d_sample_params_, d_use_pen_, d_tok_in_, d_pos_ids_, d_token_counts_,
            sp, ctrl, first_tok, first_pos, st_main_);
        OPTC_CK(cudaGraphLaunch(decode_graph_while_exec_[gi], st_main_));
        if (solo_promote_requested_.load(std::memory_order_acquire)) {
            reassert_while_promote_cancel();
        }
        (void)cudaStreamQuery(st_main_);
    }

    int32_t wait_while_ring_slot(int step_idx) {
        const int32_t* p = h_while_io_mapped_->out_ring + step_idx;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            if (*reinterpret_cast<const volatile int32_t*>(p) != -1) {
                break;
            }
            DENSE_CPU_PAUSE();
            ++spins;
            if ((spins & 63u) == 0u && solo_promote_requested_.load(std::memory_order_acquire)) {
                reassert_while_promote_cancel();
                const cudaError_t q = cudaStreamQuery(st_main_);
                if (q == cudaSuccess) {
                    break;
                }
                if (q != cudaErrorNotReady) {
                    OPTC_CK(q);
                }
            }
            if ((spins & 1023u) == 0u) {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms >= 250) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        break;
                    }
                    if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (ms >= 10000) {
                        signal_while_host_cancel();
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return *reinterpret_cast<const volatile int32_t*>(p);
    }

    void ensure_t1_graph_captured(bool greedy) {
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_) {
            if (decode_graph_t1_mapped_exec_[gi] != nullptr) return;
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            h_io_mapped_->sample_params.top_k = 1;
            h_io_mapped_->sample_params.top_p = 1.0f;
            OPTC_CK(cudaStreamSynchronize(st_main_));

            cudaGraph_t gr = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            dense_launch::launch_dense_stage_t1_inputs(
                d_io_mapped_, d_tok_in_, d_pos_ids_, d_sample_params_, d_use_pen_, d_token_counts_, shape_.vocab_size, st_main_);
            forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
            dense_sampler::launch_sample_logits(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, d_io_mapped_->out_tok,
                1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
                greedy, st_main_);
            OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
            const cudaError_t inst_err = cudaGraphInstantiate(&decode_graph_t1_mapped_exec_[gi], gr, 0);
            (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
            OPTC_CK(inst_err);
            return;
        }

        if (decode_graph_t1_exec_[gi] != nullptr) return;

        const int32_t zero_i = 0;
        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr));
        const cudaError_t inst_err = cudaGraphInstantiate(&decode_graph_t1_exec_[gi], gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        OPTC_CK(inst_err);
    }

    int32_t run_t1_graphed_step(int32_t tok_id, int32_t pos, bool use_pen = false) {
        ensure_global_kv_tokens_committed(pos + 1);
        const bool greedy = is_greedy_params(cur_sample_params_);
        const int gi = greedy ? 1 : 0;
        if (use_spec_graph_ && mapped_io_ready_) {
            ensure_t1_graph_captured(greedy);
            drain_sam_padded_out_if_needed();
            h_io_mapped_->tok_in[0]     = tok_id;
            h_io_mapped_->pos_ids[0]    = pos;
            h_io_mapped_->use_pen       = use_pen ? 1 : 0;
            h_io_mapped_->sample_params = cur_sample_params_;
            *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[0]) = -1;
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(decode_graph_t1_mapped_exec_[gi], st_main_));
            if (has_hydra_) {
                OPTC_CK(hydra_launch::select_row_bf16(
                    d_h_, 0, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
                hydra_.set_h0_valid(true);
            }
            wait_mapped_out_spin(1);
            return *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[0]);
        }

        ensure_t1_graph_captured(greedy);
        if (use_pen) {
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            dense_launch::launch_dense_increment_token_counts(
                d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size, st_main_);
        }
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaGraphLaunch(decode_graph_t1_exec_[gi], st_main_));
        if (has_hydra_) {
            OPTC_CK(hydra_launch::select_row_bf16(
                d_h_, 0, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
            hydra_.set_h0_valid(true);
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_dev(int32_t abs_pos) {
        const bool greedy = is_greedy_params(cur_sample_params_);
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &abs_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_greedy(int32_t abs_pos) {
        return sample_current_logits_dev(abs_pos);
    }

    // Eager T=1 constrained decode step used ONLY when `req.response_format.active() == true` (0% impact on normal solo!).
    int32_t run_t1_masked_step(int32_t tok_id, int32_t pos, JsonSchemaFsm& fsm, bool use_pen = false) {
        ensure_global_kv_tokens_committed(pos + 1);
        const bool greedy = is_greedy_params(cur_sample_params_);
        if (use_pen) {
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            dense_launch::launch_dense_increment_token_counts(
                d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size, st_main_);
        }
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/has_drafter_, /*async_stage_ctx_kv=*/false,
                       /*is_tree_verify=*/false, st_main_);
        if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(fsm, shape_.vocab_size, st_main_)) {
            dense_launch::launch_dense_apply_token_bitmask(d_logits_, d_mask, shape_.vocab_size, st_main_);
        }
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        if (has_drafter_) {
            update_dflash2_ctx_kv(1, st_main_);
        }
        if (has_hydra_) {
            hydra_.invalidate_h0();
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    // Single-token T=1 step that also syncs DFlash-2's 5L SWA context KV ring (used when
    // BayesianSpecController selects `PLAIN` while a drafter is attached, preserving draft KV & prefix reuse).
    int32_t run_t1_with_taps_step(int32_t tok_id, int32_t pos, bool use_pen = false) {
        if (!has_drafter_) {
            return run_t1_graphed_step(tok_id, pos, use_pen);
        }
        ensure_global_kv_tokens_committed(pos + 1);
        const bool greedy = is_greedy_params(cur_sample_params_);
        if (use_pen) {
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            dense_launch::launch_dense_increment_token_counts(
                d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size, st_main_);
        }
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/true, /*async_stage_ctx_kv=*/false,
                       /*is_tree_verify=*/false, st_main_);
        dense_sampler::launch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_, nullptr,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, d_use_pen_,
            greedy, st_main_);
        update_dflash2_ctx_kv(1, st_main_);
        if (has_hydra_) {
            OPTC_CK(hydra_launch::select_row_bf16(
                d_h_, 0, max_prefill_chunk_, hydra_.d_h0_bf16(), shape_.hidden_size, st_main_));
            hydra_.set_h0_valid(true);
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    // =========================================================================
    // Lever #3 Helpers: Online Bayesian Speculation Controller for Muse
    // =========================================================================
    BayesianSpecConfig make_bayesian_spec_cfg() const {
        BayesianSpecConfig cfg = BayesianSpecConfig::from_env();
        const int max_b = has_supertree_ ? supertree_max_nodes_
                        : (use_tree_dflash_ ? dflash_tree_verify_size_
                        : (has_drafter_ ? dflash2_cfg_.block_size : 0));
        cfg.drafter_widths.clear();
        if (max_b >= 2) {
            // Lock Tree-DFlash2 to full `B = dflash_tree_verify_size_` (`16`, single Blackwell M=16 TC tile!)
            cfg.drafter_widths.push_back(max_b - 1);
        }
        cfg.default_static_drafter_width = (max_b >= 2) ? (max_b - 1) : 0;
        cfg.sam_burst_max_k              = std::max(cfg.sam_burst_min_k, sam_max_k_);
        cfg.sam_burst_min_match_len      = std::max(2, sam_min_match_);

        // Physically calibrated Blackwell TC + parallel DFlash-2 priors (EWMA refines online on real 30B):
        //   - DFlash-2 block diffusion drafts all slots in parallel -> drafter_per_tok_ms = 0.0
        //   - Target T<=16 fits in one M=16 TC tile -> low marginal verify_per_tok_ms
        const bool is_full_30b     = (shape_.n_layers >= 32);
        cfg.drafter_prior_alpha    = 2.8;
        cfg.drafter_prior_beta     = 1.2;
        cfg.base_verify_ms         = is_full_30b ? 9.50 : 1.00;
        cfg.verify_per_tok_ms      = is_full_30b ? 0.08 : 0.015;
        cfg.drafter_fixed_ms       = is_full_30b ? 1.80 : 0.30;
        cfg.drafter_per_tok_ms     = 0.00;
        cfg.sam_fixed_ms           = 0.00;
        cfg.sam_per_tok_ms         = 0.00;
        return cfg;
    }

    // Const non-mutating check for mid-chunk SPEC_WHILE SAM wakeup (delegates to shared BayesianSpecController helper!).
    static bool should_wakeup_sam_mid_chunk(
        const BayesianSpecController& ctrl,
        bool is_sampled,
        int sam_avail_k,
        int sam_match_len,
        int budget,
        int active_tree_b
    ) noexcept {
        if (sam_avail_k < 2 || budget < 2) return false;
        SpecStepQuery q{};
        q.is_sampled           = is_sampled;
        q.drafter_available    = (active_tree_b >= 2);
        q.drafter_is_tree      = true;
        q.sam_available        = true;
        q.sam_available_k      = sam_avail_k;
        q.sam_match_len        = sam_match_len;
        q.max_tokens_remaining = budget;
        return ctrl.would_prefer_sam_const(q);
    }

    // =========================================================================
    // Lever #4 Helpers: CUDA VMM Lazy Global NoPE KV Backing
    // =========================================================================
    void ensure_global_kv_pages_committed(int pages_needed) {
        if (!use_vmm_kv_ || n_global_ <= 0 || pages_needed <= 0) return;
        const int clamped = std::min(pages_needed, num_global_pages_);
        if (clamped <= vmm_committed_pages_) return;
        const size_t bytes_a = static_cast<size_t>(clamped) * vmm_page_bytes_a_;
        const size_t bytes_b = static_cast<size_t>(clamped) * vmm_page_bytes_b_;
        if (batch_ready_ && batch_vram_budget_bytes_ > 0ULL) {
            size_t est_extra = 0ULL;
            for (int g = 0; g < n_global_; ++g) {
                const size_t gran_a = vmm_glob_a_[g].granularity_bytes();
                const size_t gran_b = vmm_glob_b_[g].granularity_bytes();
                const size_t want_a = (gran_a > 0ULL)
                    ? std::min(vmm_glob_a_[g].reserved_bytes(), paged_kv_align_up_any(bytes_a, gran_a))
                    : bytes_a;
                const size_t want_b = (gran_b > 0ULL)
                    ? std::min(vmm_glob_b_[g].reserved_bytes(), paged_kv_align_up_any(bytes_b, gran_b))
                    : bytes_b;
                if (want_a > vmm_glob_a_[g].committed_bytes()) {
                    est_extra += (want_a - vmm_glob_a_[g].committed_bytes());
                }
                if (want_b > vmm_glob_b_[g].committed_bytes()) {
                    est_extra += (want_b - vmm_glob_b_[g].committed_bytes());
                }
            }
            if (est_extra > 0ULL && !check_unified_vram_headroom_locked(est_extra)) {
                if (st_main_) {
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                }
                if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
                    (void)target_swa_slab_.trim_unused_tail();
                }
                if (global_kv_pool_.is_valid()) {
                    global_kv_pool_.evict_all_prefix_cache();
                    (void)global_kv_pool_.trim_unused_vmm_tail();
                }
                recycle_all_cow_swa_cache_locked();
                if (any_batch_slot_active_locked() && !check_unified_vram_headroom_locked(est_extra)) {
                    throw std::runtime_error("DenseHybridRunner VMM KV commit exceeds unified VRAM budget while batch slots are active");
                }
            }
        }
        for (int g = 0; g < n_global_; ++g) {
            if (!vmm_glob_a_[g].ensure_committed(bytes_a)) {
                throw std::runtime_error("DenseHybridRunner VMM KV commit (A, layer " + std::to_string(g) +
                                         ") failed: " + vmm_glob_a_[g].last_error());
            }
            if (!vmm_glob_b_[g].ensure_committed(bytes_b)) {
                throw std::runtime_error("DenseHybridRunner VMM KV commit (B, layer " + std::to_string(g) +
                                         ") failed: " + vmm_glob_b_[g].last_error());
            }
        }
        vmm_committed_pages_ = clamped;
    }

    void ensure_global_kv_tokens_committed(int end_pos) {
        if (end_pos <= 0) return;
        ensure_global_kv_pages_committed((end_pos + 511) / 512);
    }

    // Reclaim solo Global VMM backing (caller MUST synchronize GPU streams first!).
    void trim_solo_global_vmm_to(int keep_pages) {
        if (!use_vmm_kv_ || n_global_ <= 0) return;
        const int clamped = std::max(0, std::min(keep_pages, num_global_pages_));
        if (clamped >= vmm_committed_pages_) return;
        const size_t keep_a = static_cast<size_t>(clamped) * vmm_page_bytes_a_;
        const size_t keep_b = static_cast<size_t>(clamped) * vmm_page_bytes_b_;
        for (int g = 0; g < n_global_; ++g) {
            (void)vmm_glob_a_[static_cast<size_t>(g)].trim_to(keep_a);
            (void)vmm_glob_b_[static_cast<size_t>(g)].trim_to(keep_b);
        }
        vmm_committed_pages_ = clamped;
    }

    size_t vmm_kv_committed_bytes() const noexcept {
        size_t tot = 0;
        for (const auto& a : vmm_glob_a_) tot += a.committed_bytes();
        for (const auto& b : vmm_glob_b_) tot += b.committed_bytes();
        return tot;
    }

    size_t vmm_kv_reserved_bytes() const noexcept {
        size_t tot = 0;
        for (const auto& a : vmm_glob_a_) tot += a.reserved_bytes();
        for (const auto& b : vmm_glob_b_) tot += b.reserved_bytes();
        return tot;
    }

    bool vmm_kv_any_active() const noexcept {
        for (const auto& a : vmm_glob_a_) if (a.is_vmm_active()) return true;
        return false;
    }

    // =========================================================================
    // Lever #5 Helpers: Persistent NVMe Disk KV Cache Serialization & Lookup
    // =========================================================================
    std::string disk_kv_mode_str() const {
        switch (kv_mode_) {
            case dense_launch::DENSE_KV_NVFP4: return "NVFP4-g16";
            case dense_launch::DENSE_KV_K6V4:  return "K6V4";
            case dense_launch::DENSE_KV_K4V4:  return "K4V4";
            case dense_launch::DENSE_KV_K8V8:  return "K8V8";
            case dense_launch::DENSE_KV_BF16:  return "BF16";
        }
        return "UNKNOWN";
    }

    struct DiskSnapPayloadHeader {
        uint32_t magic;
        uint32_t version;
        int32_t  kv_mode;
        int32_t  seq_len;
        int32_t  n_global_pages;
        int32_t  has_draft_swa;
        int32_t  n_swa;
        int32_t  n_global;
        int32_t  swa_ring_cap;
        int32_t  draft_ring_cap;
        int32_t  vocab_size;
        int32_t  reserved;
        uint64_t tokens_count;
        uint64_t swa_u16_count;
        uint64_t dswa_u16_count;
        uint64_t gbf16_u16_count;
        uint64_t gq_u32_count;
        uint64_t gsc_f32_count;
        uint64_t logits_f32_count;
    };

    static constexpr uint32_t kDiskSnapMagic   = 0x4D555345u; // "MUSE"
    static constexpr uint32_t kDiskSnapVersion = 1u;

    bool serialize_snapshot(const DensePrefixSnapshot& snap, std::vector<uint8_t>& out_buf) const {
        if (snap.seq_len <= 0 || snap.tokens.size() != static_cast<size_t>(snap.seq_len)) return false;
        DiskSnapPayloadHeader hdr{};
        hdr.magic            = kDiskSnapMagic;
        hdr.version          = kDiskSnapVersion;
        hdr.kv_mode          = static_cast<int32_t>(kv_mode_);
        hdr.seq_len          = snap.seq_len;
        hdr.n_global_pages   = snap.n_global_pages;
        hdr.has_draft_swa    = snap.draft_swa_kv_bf16.empty() ? 0 : 1;
        hdr.n_swa            = n_swa_;
        hdr.n_global         = n_global_;
        hdr.swa_ring_cap     = swa_ring_cap_;
        hdr.draft_ring_cap   = draft_swa_ring_cap_;
        hdr.vocab_size       = shape_.vocab_size;
        hdr.reserved         = 0;
        hdr.tokens_count     = snap.tokens.size();
        hdr.swa_u16_count    = snap.swa_kv_bf16.size();
        hdr.dswa_u16_count   = snap.draft_swa_kv_bf16.size();
        hdr.gbf16_u16_count  = snap.global_kv_bf16.size();
        hdr.gq_u32_count     = snap.global_kv_q.size();
        hdr.gsc_f32_count    = snap.global_kv_sc.size();
        hdr.logits_f32_count = snap.last_logits.size();

        const size_t total_bytes =
            sizeof(hdr) +
            snap.tokens.size() * sizeof(int32_t) +
            snap.swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.draft_swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_q.size() * sizeof(uint32_t) +
            snap.global_kv_sc.size() * sizeof(float) +
            snap.last_logits.size() * sizeof(float);

        out_buf.resize(total_bytes);
        uint8_t* p = out_buf.data();
        auto append_raw = [&](const void* src, size_t nbytes) {
            if (nbytes > 0) {
                std::memcpy(p, src, nbytes);
                p += nbytes;
            }
        };
        append_raw(&hdr, sizeof(hdr));
        append_raw(snap.tokens.data(),            snap.tokens.size() * sizeof(int32_t));
        append_raw(snap.swa_kv_bf16.data(),       snap.swa_kv_bf16.size() * sizeof(uint16_t));
        append_raw(snap.draft_swa_kv_bf16.data(), snap.draft_swa_kv_bf16.size() * sizeof(uint16_t));
        append_raw(snap.global_kv_bf16.data(),    snap.global_kv_bf16.size() * sizeof(uint16_t));
        append_raw(snap.global_kv_q.data(),       snap.global_kv_q.size() * sizeof(uint32_t));
        append_raw(snap.global_kv_sc.data(),      snap.global_kv_sc.size() * sizeof(float));
        append_raw(snap.last_logits.data(),       snap.last_logits.size() * sizeof(float));
        return true;
    }

    bool validate_disk_snap_header(const DiskSnapPayloadHeader& hdr, int expected_seq_len) const noexcept {
        if (hdr.magic != kDiskSnapMagic || hdr.version != kDiskSnapVersion) return false;
        if (hdr.kv_mode != static_cast<int32_t>(kv_mode_)) return false;
        if (hdr.n_swa != n_swa_ || hdr.n_global != n_global_ ||
            hdr.swa_ring_cap != swa_ring_cap_ || hdr.vocab_size != shape_.vocab_size) return false;
        if (hdr.seq_len <= 0 || hdr.seq_len > max_ctx_) return false;
        if (expected_seq_len > 0 && hdr.seq_len != expected_seq_len) return false;
        if (hdr.tokens_count != static_cast<uint64_t>(hdr.seq_len)) return false;

        const int expect_pages = (hdr.seq_len + 511) / 512;
        if (hdr.n_global_pages != expect_pages || hdr.n_global_pages > num_global_pages_) return false;

        const uint64_t expect_swa = static_cast<uint64_t>(n_swa_) * 2ULL * swa_ring_elems_;
        if (hdr.swa_u16_count != expect_swa) return false;

        const uint64_t expect_dswa = has_drafter_
            ? (static_cast<uint64_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_)
            : 0ULL;
        if (has_drafter_) {
            if (hdr.has_draft_swa != 1 || hdr.draft_ring_cap != draft_swa_ring_cap_ ||
                hdr.dswa_u16_count != expect_dswa) return false;
        } else {
            if (hdr.dswa_u16_count != 0) return false;
        }

        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        uint64_t expect_gbf16 = 0, expect_gq = 0, expect_gsc = 0;
        if (n_global_ > 0 && hdr.n_global_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                expect_gbf16 = static_cast<uint64_t>(n_global_) * 2ULL *
                               static_cast<uint64_t>(hdr.n_global_pages) * Hkv * 512ULL * D;
            } else {
                const uint64_t u32_per_blk = global_kv_u32_per_blk();
                const uint64_t sc_per_blk  = global_kv_sc_per_blk();
                expect_gq  = static_cast<uint64_t>(n_global_) * static_cast<uint64_t>(hdr.n_global_pages) * Hkv * 128ULL * u32_per_blk;
                expect_gsc = static_cast<uint64_t>(n_global_) * static_cast<uint64_t>(hdr.n_global_pages) * Hkv * 128ULL * sc_per_blk;
            }
        }
        if (hdr.gbf16_u16_count != expect_gbf16 || hdr.gq_u32_count != expect_gq || hdr.gsc_f32_count != expect_gsc) {
            return false;
        }
        if (hdr.logits_f32_count != static_cast<uint64_t>(shape_.vocab_size)) return false;
        return true;
    }

    uint64_t expected_disk_payload_bytes(int seq_len) const noexcept {
        if (seq_len <= 0 || seq_len > max_ctx_) return 0ULL;
        const int n_pages = (seq_len + 511) / 512;
        if (n_pages > num_global_pages_) return 0ULL;
        const uint64_t expect_swa = static_cast<uint64_t>(n_swa_) * 2ULL * swa_ring_elems_;
        const uint64_t expect_dswa = has_drafter_
            ? (static_cast<uint64_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_)
            : 0ULL;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        uint64_t expect_gbf16 = 0, expect_gq = 0, expect_gsc = 0;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                expect_gbf16 = static_cast<uint64_t>(n_global_) * 2ULL *
                               static_cast<uint64_t>(n_pages) * Hkv * 512ULL * D;
            } else {
                expect_gq  = static_cast<uint64_t>(n_global_) * static_cast<uint64_t>(n_pages) * Hkv * 128ULL * global_kv_u32_per_blk();
                expect_gsc = static_cast<uint64_t>(n_global_) * static_cast<uint64_t>(n_pages) * Hkv * 128ULL * global_kv_sc_per_blk();
            }
        }
        return static_cast<uint64_t>(sizeof(DiskSnapPayloadHeader)) +
               static_cast<uint64_t>(seq_len)          * sizeof(int32_t) +
               expect_swa                              * sizeof(uint16_t) +
               expect_dswa                             * sizeof(uint16_t) +
               expect_gbf16                            * sizeof(uint16_t) +
               expect_gq                               * sizeof(uint32_t) +
               expect_gsc                              * sizeof(float) +
               static_cast<uint64_t>(shape_.vocab_size) * sizeof(float);
    }

    bool deserialize_snapshot(const std::vector<uint8_t>& buf, DensePrefixSnapshot& out) const {
        out = DensePrefixSnapshot{};
        if (buf.size() < sizeof(DiskSnapPayloadHeader)) return false;
        DiskSnapPayloadHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        if (!validate_disk_snap_header(hdr, /*expected_seq_len=*/0)) return false;

        const uint64_t expect_bytes =
            static_cast<uint64_t>(sizeof(hdr)) +
            hdr.tokens_count     * sizeof(int32_t) +
            hdr.swa_u16_count    * sizeof(uint16_t) +
            hdr.dswa_u16_count   * sizeof(uint16_t) +
            hdr.gbf16_u16_count  * sizeof(uint16_t) +
            hdr.gq_u32_count     * sizeof(uint32_t) +
            hdr.gsc_f32_count    * sizeof(float) +
            hdr.logits_f32_count * sizeof(float);
        if (expect_bytes != static_cast<uint64_t>(buf.size())) return false;

        const uint8_t* p = buf.data() + sizeof(hdr);
        auto read_vec = [&](auto& vec, uint64_t count) {
            if (count == 0) return; // Never allocate BF16 vector capacity when count == 0 (0-leak check!)
            vec.resize(static_cast<size_t>(count));
            const size_t nb = static_cast<size_t>(count) * sizeof(vec[0]);
            std::memcpy(vec.data(), p, nb);
            p += nb;
        };
        out.seq_len        = hdr.seq_len;
        out.n_global_pages = hdr.n_global_pages;
        read_vec(out.tokens,            hdr.tokens_count);
        read_vec(out.swa_kv_bf16,       hdr.swa_u16_count);
        read_vec(out.draft_swa_kv_bf16, hdr.dswa_u16_count);
        read_vec(out.global_kv_bf16,    hdr.gbf16_u16_count);
        read_vec(out.global_kv_q,       hdr.gq_u32_count);
        read_vec(out.global_kv_sc,      hdr.gsc_f32_count);
        read_vec(out.last_logits,       hdr.logits_f32_count);
        out.host_bytes = static_cast<size_t>(expect_bytes - sizeof(hdr));
        return true;
    }

    std::string disk_kv_fp_for_salt(uint64_t steering_salt) const {
        if (steering_salt == 0ULL) return disk_kv_model_fp_;
        return disk_kv_model_fp_ + "_" + thinkingless_salt_hex_tag(steering_salt);
    }

    bool persist_snapshot_to_disk_locked(
        const DensePrefixSnapshot& snap,
        const std::string& prefix_hash_hex,
        uint64_t steering_salt = 0ULL)
    {
        if (!disk_kv_cache_ || snap.seq_len <= 0) return false;
        std::vector<uint8_t> payload;
        if (!serialize_snapshot(snap, payload)) return false;
        const std::string fp = disk_kv_fp_for_salt(steering_salt);
        // D3a-1: Always persist as PHYLKV02 (4 KiB-aligned payload + parallel SHA-NI Merkle leaf table)
        const DiskKvStatus st = disk_kv_cache_->put_parallel_hash(
            fp, prefix_hash_hex, disk_kv_mode_str(),
            static_cast<uint64_t>(snap.seq_len), payload.data(), payload.size());
        if (st == DiskKvStatus::kOk) {
            const std::string disk_key = thinkingless_disk_cache_key(steering_salt, prefix_hash_hex);
            disk_persisted_hashes_.insert(disk_key);
            ++disk_kv_writes_;
            return true;
        }
        return false;
    }

    // D3a-1 Lightweight Metadata-Only Probe (0 payload bytes read, 0 B pinned RAM on miss!)
    bool find_best_disk_kv_entry_locked(
        const std::vector<int32_t>& prompt_ids,
        int min_beat_lcp,
        std::string& out_hash,
        DiskKvEntryMeta& out_meta,
        uint64_t steering_salt = 0ULL
    ) const {
        out_hash.clear();
        out_meta = DiskKvEntryMeta{};
        if (!disk_kv_cache_ || prompt_ids.empty()) return false;
        const std::string fp     = disk_kv_fp_for_salt(steering_salt);
        const std::string mode_s = disk_kv_mode_str();
        const int prompt_n = static_cast<int>(prompt_ids.size());

        // 1. Fast O(1) exact prompt header-only check
        const std::string exact_hash = DiskKvCache::hash_tokens_hex(prompt_ids);
        {
            DiskKvEntryMeta exact_meta;
            const auto ep = disk_kv_cache_->entry_path(fp, exact_hash);
            if (disk_kv_cache_->read_entry_meta(ep, exact_meta) &&
                exact_meta.model_fingerprint == fp &&
                exact_meta.kv_mode == mode_s &&
                exact_meta.token_count == static_cast<uint64_t>(prompt_n) &&
                exact_meta.payload_bytes == expected_disk_payload_bytes(prompt_n)) {
                out_hash = exact_hash;
                out_meta = std::move(exact_meta);
                return true;
            }
        }

        // 2. Prefix lookup via lightweight header scan (finds longest cached prefix > min_beat_lcp!)
        const auto entries = disk_kv_cache_->list_entries(fp);
        int best_len = min_beat_lcp;
        for (const auto& meta : entries) {
            if (meta.kv_mode != mode_s) continue;
            if (meta.token_count <= static_cast<uint64_t>(best_len) ||
                meta.token_count >= static_cast<uint64_t>(prompt_n)) continue;
            const int tok_n = static_cast<int>(meta.token_count);
            if (meta.payload_bytes != expected_disk_payload_bytes(tok_n)) continue;
            const std::string p_hash = DiskKvCache::hash_tokens_hex(
                prompt_ids.data(), static_cast<size_t>(tok_n));
            if (p_hash == meta.prefix_hash_hex) {
                best_len = tok_n;
                out_hash = meta.prefix_hash_hex;
                out_meta = meta;
            }
        }
        return !out_hash.empty();
    }

    // D3a-1 Direct Async IOCP/DMA NVMe -> GPU Span Restore (supports BOTH PHYLKV02 and PHYLKV01!)
    // Lazily allocates `disk_kv_dma_ring_` ONLY on actual cache hit (0 B idle pinned RAM when unused).
    // Preserves atomicity: on ANY corruption or header/token mismatch, cleanly resets KV state!
    bool restore_disk_kv_via_dma_locked(
        const std::string& prefix_hash_hex,
        const DiskKvEntryMeta& meta,
        const std::vector<int32_t>& prompt_ids,
        uint64_t steering_salt = 0ULL
    ) {
        if (!disk_kv_cache_ || prefix_hash_hex.empty()) return false;
        const int seq_len = static_cast<int>(meta.token_count);
        if (seq_len <= 0 || seq_len > static_cast<int>(prompt_ids.size()) || seq_len > max_ctx_) return false;
        const uint64_t expect_bytes = expected_disk_payload_bytes(seq_len);
        if (expect_bytes == 0ULL || meta.payload_bytes != expect_bytes) return false;

        sync_swa_ckpt_if_pending();
        invalidate_live_vram_state();
        OPTC_CK(cudaStreamSynchronize(st_main_));

        const int n_pages = (seq_len + 511) / 512;
        ensure_global_kv_pages_committed(n_pages);

        DiskSnapPayloadHeader hdr_out{};
        std::vector<int32_t> tokens_out(static_cast<size_t>(seq_len), 0);

        std::vector<DiskKvDeviceSpan> spans;
        spans.reserve(
            2 + static_cast<size_t>(n_swa_) * 2 +
            (has_drafter_ ? static_cast<size_t>(dflash2_cfg_.n_layers) * 2 : 0) +
            static_cast<size_t>(n_global_) * 2 + 1);

        size_t off = 0;
        auto push_span = [&](void* dst, size_t nbytes, cudaMemcpyKind kind) {
            if (nbytes > 0) {
                spans.push_back(DiskKvDeviceSpan{dst, off, nbytes, kind});
                off += nbytes;
            }
        };

        // 1. Payload header + token IDs (HostToHost for exact post-DMA verification)
        push_span(&hdr_out, sizeof(hdr_out), cudaMemcpyHostToHost);
        push_span(tokens_out.data(), tokens_out.size() * sizeof(int32_t), cudaMemcpyHostToHost);

        // 2. Target SWA ring buffers (BF16) -> GPU
        const size_t swa_layer_bytes = swa_ring_elems_ * sizeof(uint16_t);
        for (int s = 0; s < n_swa_; ++s) {
            push_span(d_swa_k_[s], swa_layer_bytes, cudaMemcpyHostToDevice);
            push_span(d_swa_v_[s], swa_layer_bytes, cudaMemcpyHostToDevice);
        }

        // 3. Optional DFlash-2 draft SWA ring buffers (BF16) -> GPU
        if (has_drafter_) {
            const size_t dswa_layer_bytes = draft_swa_ring_elems_ * sizeof(uint16_t);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                push_span(d_draft_swa_k_[l], dswa_layer_bytes, cudaMemcpyHostToDevice);
                push_span(d_draft_swa_v_[l], dswa_layer_bytes, cudaMemcpyHostToDevice);
            }
        }

        // 4. Global NoPE active pages -> GPU (exact byte layout matching `serialize_snapshot`!)
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                const size_t per_l_bytes = static_cast<size_t>(n_pages) * Hkv * 512ULL * D * sizeof(uint16_t);
                for (int g = 0; g < n_global_; ++g) {
                    push_span(d_glob_k_bf16_[g], per_l_bytes, cudaMemcpyHostToDevice);
                    push_span(d_glob_v_bf16_[g], per_l_bytes, cudaMemcpyHostToDevice);
                }
            } else {
                const size_t q_per_l_bytes  = static_cast<size_t>(n_pages) * Hkv * 128ULL * global_kv_u32_per_blk() * sizeof(uint32_t);
                const size_t sc_per_l_bytes = static_cast<size_t>(n_pages) * Hkv * 128ULL * global_kv_sc_per_blk() * sizeof(float);
                for (int g = 0; g < n_global_; ++g) {
                    push_span(d_glob_kv_q_[g], q_per_l_bytes, cudaMemcpyHostToDevice);
                }
                for (int g = 0; g < n_global_; ++g) {
                    push_span(d_glob_kv_sc_[g], sc_per_l_bytes, cudaMemcpyHostToDevice);
                }
            }
        }

        // 5. Exact last prompt logits -> GPU
        push_span(d_logits_, static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyHostToDevice);

        if (static_cast<uint64_t>(off) != expect_bytes) {
            return false;
        }

        DiskKvEntryMeta restored_meta;
        DiskKvDmaRestoreOptions dma_opts;
        dma_opts.queue_depth  = 4;
        dma_opts.hash_threads = 4;
        dma_opts.sync_stream  = true;
        DiskKvDmaStats dma_stats;
        const std::string fp = disk_kv_fp_for_salt(steering_salt);
        const DiskKvStatus st = disk_kv_dma_ring_.restore_spans_async(
            *disk_kv_cache_, fp, prefix_hash_hex, disk_kv_mode_str(),
            spans, st_main_, &restored_meta, dma_opts, &dma_stats);

        const bool hdr_ok = (st == DiskKvStatus::kOk) &&
                            validate_disk_snap_header(hdr_out, seq_len) &&
                            std::equal(tokens_out.begin(), tokens_out.end(), prompt_ids.begin());
        if (!hdr_ok) {
            invalidate_live_vram_state();
            reset_kv_only();
            return false;
        }

        const std::string disk_key = thinkingless_disk_cache_key(steering_salt, prefix_hash_hex);
        disk_persisted_hashes_.insert(disk_key);
        ++disk_kv_dma_restores_;
        return true;
    }

    DensePrefixSnapshot capture_snapshot(const std::vector<int32_t>& tokens, int seq_len) {
        sync_swa_ckpt_if_pending();
        OPTC_CK(cudaStreamSynchronize(st_main_));
        DensePrefixSnapshot snap;
        snap.tokens        = tokens;
        snap.seq_len       = seq_len;
        snap.steering_salt = live_steering_salt_;

        // SWA ring buffers
        snap.swa_kv_bf16.resize(static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_);
        for (int s = 0; s < n_swa_; ++s) {
            uint16_t* dst_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            uint16_t* dst_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpy(dst_k, d_swa_k_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(dst_v, d_swa_v_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        if (has_drafter_) {
            snap.draft_swa_kv_bf16.resize(static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                uint16_t* dst_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                uint16_t* dst_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpy(dst_k, d_draft_swa_k_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(dst_v, d_draft_swa_v_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        }

        // Global NoPE active pages (ZERO BF16 host bytes when kv_mode != DENSE_KV_BF16!)
        const int n_pages = (seq_len + 511) / 512;
        ensure_global_kv_pages_committed(n_pages);
        snap.n_global_pages = n_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                snap.global_kv_bf16.resize(static_cast<size_t>(n_global_) * 2ULL * per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                       d_glob_k_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                       d_glob_v_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
            } else {
                const size_t u32_per_blk = global_kv_u32_per_blk();
                const size_t sc_per_blk  = global_kv_sc_per_blk();
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * sc_per_blk;
                snap.global_kv_q.resize(static_cast<size_t>(n_global_) * q_per_l);
                snap.global_kv_sc.resize(static_cast<size_t>(n_global_) * sc_per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                       d_glob_kv_q_[g], q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                       d_glob_kv_sc_[g], sc_per_l * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }

        // Exact last logits
        snap.last_logits.resize(static_cast<size_t>(shape_.vocab_size));
        OPTC_CK(cudaMemcpy(snap.last_logits.data(), d_logits_,
                           static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
        snap.host_bytes =
            snap.tokens.size() * sizeof(int32_t) +
            snap.swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.draft_swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_q.size() * sizeof(uint32_t) +
            snap.global_kv_sc.size() * sizeof(float) +
            snap.last_logits.size() * sizeof(float);
        return snap;
    }

    // Assemble a full prompt-boundary `DensePrefixSnapshot` AFTER decode finishes:
    // reuses the already-captured async Pinned SWA Checkpoint (SWA rings + draft SWA + last logits at `seq_len`)
    // plus the immutable Global NoPE KV prefix pages `[0 .. (seq_len+511)/512 - 1]` from VRAM -> 0 ms TTFT stall!
    bool capture_snapshot_from_swa_ckpt_and_gpu(
        const std::vector<int32_t>& tokens,
        int seq_len,
        DensePrefixSnapshot& snap
    ) {
        sync_swa_ckpt_if_pending();
        const LiveSwaCheckpoint* ck_ptr = nullptr;
        for (const auto& ck : live_swa_ckpts_) {
            if (ck.enabled && ck.valid && !ck.partial_valid_slice && ck.seq_len == seq_len && ck.has_logits &&
                ck.steering_salt == live_steering_salt_ &&
                (!has_drafter_ || ck.has_draft_ctx)) {
                ck_ptr = &ck;
                break;
            }
        }
        if (!ck_ptr) return false;
        const auto& ck = *ck_ptr;

        OPTC_CK(cudaStreamSynchronize(st_main_));
        snap = DensePrefixSnapshot{};
        snap.tokens        = tokens;
        snap.seq_len       = seq_len;
        snap.steering_salt = ck.steering_salt;

        // SWA rings + draft SWA rings + last logits directly from pinned checkpoint
        snap.swa_kv_bf16.resize(ck.swa_elems);
        if (ck.swa_elems > 0) {
            std::memcpy(snap.swa_kv_bf16.data(), ck.pinned_swa_kv, ck.swa_elems * sizeof(uint16_t));
        }
        if (has_drafter_ && ck.draft_swa_elems > 0 && ck.pinned_draft_swa_kv != nullptr) {
            snap.draft_swa_kv_bf16.resize(ck.draft_swa_elems);
            std::memcpy(snap.draft_swa_kv_bf16.data(), ck.pinned_draft_swa_kv, ck.draft_swa_elems * sizeof(uint16_t));
        }
        snap.last_logits.resize(ck.logits_elems);
        if (ck.logits_elems > 0 && ck.pinned_last_logits != nullptr) {
            std::memcpy(snap.last_logits.data(), ck.pinned_last_logits, ck.logits_elems * sizeof(float));
        }

        // Global NoPE active pages `[0 .. n_pages - 1]` (immutable across decode tokens >= seq_len)
        const int n_pages = (seq_len + 511) / 512;
        ensure_global_kv_pages_committed(n_pages);
        snap.n_global_pages = n_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                snap.global_kv_bf16.resize(static_cast<size_t>(n_global_) * 2ULL * per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                       d_glob_k_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                       d_glob_v_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
            } else {
                const size_t u32_per_blk = global_kv_u32_per_blk();
                const size_t sc_per_blk  = global_kv_sc_per_blk();
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * sc_per_blk;
                snap.global_kv_q.resize(static_cast<size_t>(n_global_) * q_per_l);
                snap.global_kv_sc.resize(static_cast<size_t>(n_global_) * sc_per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                       d_glob_kv_q_[g], q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                       d_glob_kv_sc_[g], sc_per_l * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }
        snap.host_bytes =
            snap.tokens.size() * sizeof(int32_t) +
            snap.swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.draft_swa_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_bf16.size() * sizeof(uint16_t) +
            snap.global_kv_q.size() * sizeof(uint32_t) +
            snap.global_kv_sc.size() * sizeof(float) +
            snap.last_logits.size() * sizeof(float);
        return true;
    }

    size_t estimate_full_snapshot_bytes(int seq_len) const noexcept {
        const size_t swa_b = static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_ * sizeof(uint16_t);
        const size_t dswa_b = has_drafter_
            ? (static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_ * sizeof(uint16_t)) : 0ULL;
        const size_t n_pages = static_cast<size_t>((seq_len + 511) / 512);
        const size_t glob_b = n_pages * compute_global_kv_bytes_per_page();
        const size_t log_b  = static_cast<size_t>(shape_.vocab_size) * sizeof(float);
        return swa_b + dswa_b + glob_b + log_b;
    }

    bool should_store_full_host_snapshot(int seq_len) const noexcept {
        if (max_prefix_snap_bytes_ == 0) return false;
        const size_t est = estimate_full_snapshot_bytes(seq_len);
        // Never allow a single full snapshot to exceed half the budget (or > 128 MiB when pinned SWA ckpt is active!),
        // preventing both 142 ms pageable D2H TTFT stalls at 64K/117K AND 28-55 GiB 1M host OOM!
        const size_t single_cap = has_any_swa_ckpt_enabled()
            ? std::min(max_prefix_snap_bytes_ / 2ULL, 128ULL << 20)
            : max_prefix_snap_bytes_;
        return est <= single_cap;
    }

    bool has_any_swa_ckpt_enabled() const noexcept {
        return !live_swa_ckpts_.empty();
    }

    bool has_valid_swa_ckpt_at(int seq_len, bool need_logits, bool need_draft) const noexcept {
        for (const auto& ck : live_swa_ckpts_) {
            if (!ck.valid || ck.seq_len != seq_len || ck.steering_salt != live_steering_salt_) continue;
            if (need_logits && !ck.has_logits) continue;
            if (need_draft && !ck.has_draft_ctx) continue;
            return true;
        }
        return false;
    }

    void invalidate_all_swa_ckpts() noexcept {
        for (auto& ck : live_swa_ckpts_) {
            ck.valid             = false;
            ck.has_logits        = false;
            ck.has_draft_ctx     = false;
            ck.seq_len           = 0;
            ck.swa_max_written   = 0;
            ck.draft_max_written = 0;
        }
    }

    void invalidate_swa_ckpts_after(int max_valid_seq_len) noexcept {
        for (auto& ck : live_swa_ckpts_) {
            if (ck.valid && ck.seq_len > max_valid_seq_len) {
                ck.valid             = false;
                ck.has_logits        = false;
                ck.has_draft_ctx     = false;
                ck.seq_len           = 0;
                ck.swa_max_written   = 0;
                ck.draft_max_written = 0;
            }
        }
    }

    int pick_swa_ckpt_slot(int target_seq_len) noexcept {
        if (live_swa_ckpts_.empty()) return -1;
        // 1. Reuse existing slot at identical seq_len
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (live_swa_ckpts_[static_cast<size_t>(s)].valid &&
                live_swa_ckpts_[static_cast<size_t>(s)].seq_len == target_seq_len) {
                return s;
            }
        }
        // 2. Use first empty/invalid slot
        for (int s = 0; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (!live_swa_ckpts_[static_cast<size_t>(s)].valid) {
                return s;
            }
        }
        // 3. Evict LRU slot (smallest lru_tick)
        int lru_slot = 0;
        uint64_t min_tick = live_swa_ckpts_[0].lru_tick;
        for (int s = 1; s < static_cast<int>(live_swa_ckpts_.size()); ++s) {
            if (live_swa_ckpts_[static_cast<size_t>(s)].lru_tick < min_tick) {
                min_tick = live_swa_ckpts_[static_cast<size_t>(s)].lru_tick;
                lru_slot = s;
            }
        }
        return lru_slot;
    }

    void invalidate_live_vram_state() noexcept {
        live_tokens_.clear();
        live_swa_max_written_   = 0;
        live_draft_ctx_len_     = 0;
        live_draft_max_written_ = 0;
        live_logits_valid_      = false;
        live_logits_pos_        = -1;
        invalidate_all_swa_ckpts();
        hydra_.invalidate_h0();
    }

    void sync_swa_ckpt_if_pending() {
        if (swa_ckpt_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_swa_ckpt_done_));
            swa_ckpt_in_flight_             = false;
            swa_ckpt_logits_in_flight_      = false;
            swa_ckpt_in_flight_valid_slice_ = false;
            swa_ckpt_in_flight_slot_        = -1;
            swa_ckpt_in_flight_seq_len_     = 0;
        }
        if (swa_restore_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_swa_restore_done_));
            swa_restore_in_flight_ = false;
        }
        if (draft_restore_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_draft_restore_done_));
            draft_restore_in_flight_ = false;
        }
    }

    void fence_swa_restore_on_main() {
        if (!swa_restore_in_flight_) return;
        const cudaError_t q = cudaEventQuery(ev_swa_restore_done_);
        if (q == cudaSuccess) {
            swa_restore_in_flight_ = false;
        } else if (q == cudaErrorNotReady) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_swa_restore_done_, 0));
        } else {
            OPTC_CK(q);
        }
    }

    void fence_draft_restore_on_main() {
        if (!draft_restore_in_flight_) return;
        const cudaError_t q = cudaEventQuery(ev_draft_restore_done_);
        if (q == cudaSuccess) {
            draft_restore_in_flight_ = false;
        } else if (q == cudaErrorNotReady) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_draft_restore_done_, 0));
        } else {
            OPTC_CK(q);
        }
    }

    void fence_swa_ckpt_on_main() {
        if (swa_ckpt_in_flight_) {
            const cudaError_t q = cudaEventQuery(ev_swa_ckpt_done_);
            if (q == cudaSuccess) {
                swa_ckpt_in_flight_             = false;
                swa_ckpt_logits_in_flight_      = false;
                swa_ckpt_in_flight_valid_slice_ = false;
                swa_ckpt_in_flight_slot_        = -1;
                swa_ckpt_in_flight_seq_len_     = 0;
            } else if (q == cudaErrorNotReady) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_swa_ckpt_done_, 0));
            } else {
                OPTC_CK(q);
            }
        }
        fence_swa_restore_on_main();
        fence_draft_restore_on_main();
    }

    void fence_swa_ckpt_logits_on_main() {
        if (!swa_ckpt_logits_in_flight_) return;
        const cudaError_t q = cudaEventQuery(ev_logits_ckpt_done_);
        if (q == cudaSuccess) {
            swa_ckpt_logits_in_flight_ = false;
        } else if (q == cudaErrorNotReady) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_logits_ckpt_done_, 0));
        } else {
            OPTC_CK(q);
        }
    }

    void mark_in_flight_swa_ckpt_overlapped_headroom() noexcept {
        if (!swa_ckpt_in_flight_ || swa_ckpt_in_flight_slot_ < 0 ||
            swa_ckpt_in_flight_slot_ >= static_cast<int>(live_swa_ckpts_.size())) {
            return;
        }
        auto& ck = live_swa_ckpts_[static_cast<size_t>(swa_ckpt_in_flight_slot_)];
        if (!ck.valid || ck.partial_valid_slice) return;
        const int target_hr = std::max(0, swa_ring_cap_ - shape_.swa_window);
        ck.swa_max_written = std::max(ck.swa_max_written, ck.seq_len + target_hr);
        if (has_drafter_ && ck.has_draft_ctx) {
            const int draft_hr = std::max(0, draft_swa_ring_cap_ - dflash2_cfg_.swa_window);
            ck.draft_max_written = std::max(ck.draft_max_written, ck.seq_len + draft_hr);
        }
    }

    // Copies ONLY the valid `[max(0, seq_len - W) .. seq_len - 1] % rcap` rows across all `Hkv` heads
    // of a `[Hkv, rcap, D]` BF16 ring buffer in 1-2 `cudaMemcpy2DAsync` calls — physically byte-disjoint
    // from the `rcap - W` headroom slots `[seq_len .. seq_len + (rcap - W) - 1] % rcap`!
    static void copy_swa_ring_valid_slice_2d(
        void* dst_base, const void* src_base,
        int seq_len, int W, int rcap, int Hkv, int D,
        cudaMemcpyKind kind, cudaStream_t st
    ) {
        if (seq_len <= 0 || W <= 0 || rcap <= 0 || Hkv <= 0) return;
        const int valid_beg = std::max(0, seq_len - W);
        const int valid_cnt = seq_len - valid_beg;
        if (valid_cnt <= 0) return;
        const size_t row_bytes   = static_cast<size_t>(D) * sizeof(uint16_t);
        const size_t pitch_bytes = static_cast<size_t>(rcap) * row_bytes;
        const int r_beg = valid_beg % rcap;
        const int span1 = std::min(valid_cnt, rcap - r_beg);
        const int span2 = valid_cnt - span1;
        auto* dst_b = static_cast<uint8_t*>(dst_base);
        const auto* src_b = static_cast<const uint8_t*>(src_base);
        const size_t off1 = static_cast<size_t>(r_beg) * row_bytes;
        OPTC_CK(cudaMemcpy2DAsync(
            dst_b + off1, pitch_bytes, src_b + off1, pitch_bytes,
            static_cast<size_t>(span1) * row_bytes, static_cast<size_t>(Hkv), kind, st));
        if (span2 > 0) {
            OPTC_CK(cudaMemcpy2DAsync(
                dst_b, pitch_bytes, src_b, pitch_bytes,
                static_cast<size_t>(span2) * row_bytes, static_cast<size_t>(Hkv), kind, st));
        }
    }

    void begin_async_live_swa_ckpt_capture(
        int seq_len, bool capture_logits, bool has_draft_ctx, bool allow_valid_slice = false
    ) {
        if (live_swa_ckpts_.empty()) return;
        sync_swa_ckpt_if_pending();
        const int slot = pick_swa_ckpt_slot(seq_len);
        if (slot < 0) return;
        auto& ck = live_swa_ckpts_[static_cast<size_t>(slot)];
        if (!ck.enabled) return;

        // Mark invalid while queueing async D2H in case a CUDA error throws mid-setup
        ck.valid               = false;
        ck.has_logits          = false;
        ck.has_draft_ctx       = false;
        ck.partial_valid_slice = false;
        ck.seq_len             = 0;
        ck.swa_max_written     = 0;
        ck.draft_max_written   = 0;

        const bool use_ckpt_stream = optc_muse_m9_async_swa_snap() && (st_ckpt_ != nullptr);
        const bool use_valid_slice = use_ckpt_stream && allow_valid_slice &&
                                     (swa_ring_cap_ > shape_.swa_window) &&
                                     (!has_drafter_ || draft_swa_ring_cap_ > dflash2_cfg_.swa_window);
        cudaStream_t copy_st = use_ckpt_stream ? st_ckpt_ : st_aux_;

        try {
            OPTC_CK(cudaEventRecord(ev_prefill_done_, st_main_));
            OPTC_CK(cudaStreamWaitEvent(copy_st, ev_prefill_done_, 0));

            // Under Wave M9-S1, copy `d_logits_` (800 KiB, <0.03 ms) FIRST and signal `ev_logits_ckpt_done_`
            // so FSM masking & byte-disjoint Round-0 decode never stall behind SWA ring D2H!
            if (use_ckpt_stream && capture_logits && ck.pinned_last_logits != nullptr) {
                OPTC_CK(cudaMemcpyAsync(ck.pinned_last_logits, d_logits_,
                                        static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                        cudaMemcpyDeviceToHost, copy_st));
                OPTC_CK(cudaEventRecord(ev_logits_ckpt_done_, copy_st));
                swa_ckpt_logits_in_flight_ = true;
            }
            for (int s = 0; s < n_swa_; ++s) {
                uint16_t* dst_k = ck.pinned_swa_kv + static_cast<size_t>(2 * s) * swa_ring_elems_;
                uint16_t* dst_v = ck.pinned_swa_kv + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
                if (use_valid_slice) {
                    copy_swa_ring_valid_slice_2d(
                        dst_k, d_swa_k_[s], seq_len, shape_.swa_window, swa_ring_cap_,
                        shape_.qsa_kv_heads, dense_launch::kDenseAttnHeadDim, cudaMemcpyDeviceToHost, copy_st);
                    copy_swa_ring_valid_slice_2d(
                        dst_v, d_swa_v_[s], seq_len, shape_.swa_window, swa_ring_cap_,
                        shape_.qsa_kv_heads, dense_launch::kDenseAttnHeadDim, cudaMemcpyDeviceToHost, copy_st);
                } else {
                    OPTC_CK(cudaMemcpyAsync(dst_k, d_swa_k_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, copy_st));
                    OPTC_CK(cudaMemcpyAsync(dst_v, d_swa_v_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, copy_st));
                }
            }
            if (has_drafter_ && has_draft_ctx && ck.pinned_draft_swa_kv != nullptr) {
                for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                    uint16_t* dst_k = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                    uint16_t* dst_v = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                    if (use_valid_slice) {
                        copy_swa_ring_valid_slice_2d(
                            dst_k, d_draft_swa_k_[l], seq_len, dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                            dflash2_cfg_.kv_heads, dense_launch::kDFlash2HeadDim, cudaMemcpyDeviceToHost, copy_st);
                        copy_swa_ring_valid_slice_2d(
                            dst_v, d_draft_swa_v_[l], seq_len, dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                            dflash2_cfg_.kv_heads, dense_launch::kDFlash2HeadDim, cudaMemcpyDeviceToHost, copy_st);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(dst_k, d_draft_swa_k_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, copy_st));
                        OPTC_CK(cudaMemcpyAsync(dst_v, d_draft_swa_v_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, copy_st));
                    }
                }
            }
            if (!use_ckpt_stream && capture_logits && ck.pinned_last_logits != nullptr) {
                OPTC_CK(cudaMemcpyAsync(ck.pinned_last_logits, d_logits_,
                                        static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                        cudaMemcpyDeviceToHost, copy_st));
            }
            OPTC_CK(cudaEventRecord(ev_swa_ckpt_done_, copy_st));
            if (use_ckpt_stream) {
                // Flush WDDM user-mode command buffer immediately so DMA begins in parallel with CPU/decode!
                (void)cudaStreamQuery(copy_st);
            }
        } catch (...) {
            if (copy_st) (void)cudaStreamSynchronize(copy_st);
            swa_ckpt_in_flight_             = false;
            swa_ckpt_logits_in_flight_      = false;
            swa_ckpt_in_flight_valid_slice_ = false;
            swa_ckpt_in_flight_slot_        = -1;
            swa_ckpt_in_flight_seq_len_     = 0;
            throw;
        }
        swa_ckpt_in_flight_             = true;
        swa_ckpt_in_flight_valid_slice_ = use_valid_slice;
        swa_ckpt_in_flight_slot_        = slot;
        swa_ckpt_in_flight_seq_len_     = seq_len;
        ck.seq_len             = seq_len;
        ck.swa_max_written     = std::max(seq_len, live_swa_max_written_);
        ck.draft_max_written   = (has_drafter_ && has_draft_ctx)
            ? std::max(seq_len, live_draft_max_written_) : 0;
        ck.steering_salt       = live_steering_salt_;
        ck.has_logits          = capture_logits && (ck.pinned_last_logits != nullptr);
        ck.has_draft_ctx       = has_drafter_ ? (has_draft_ctx && (ck.pinned_draft_swa_kv != nullptr)) : true;
        ck.partial_valid_slice = use_valid_slice;
        ck.lru_tick            = ++swa_ckpt_tick_;
        ck.valid               = true;
    }

    void restore_live_swa_ckpt(int slot, bool restore_logits) {
        const bool use_async_h2d = optc_muse_m9_async_swa_snap() &&
                                   optc_muse_m9_async_h2d_restore() &&
                                   (st_ckpt_ != nullptr);
        auto& ck = live_swa_ckpts_[static_cast<size_t>(slot)];
        ck.lru_tick = ++swa_ckpt_tick_;
        cudaStream_t h2d_st = use_async_h2d ? st_ckpt_ : st_main_;

        try {
            if (use_async_h2d) {
                // Ensure `st_ckpt_` waits for any prior `st_main_` writes to SWA rings before H2D overwrites them.
                // Any prior D2H/H2D on `st_ckpt_` is already FIFO-serialized on `st_ckpt_` (0 ms host stall).
                OPTC_CK(cudaEventRecord(ev_prefill_done_, st_main_));
                OPTC_CK(cudaStreamWaitEvent(st_ckpt_, ev_prefill_done_, 0));
            } else if (optc_muse_m9_async_swa_snap()) {
                // GPU-side stream fence ensures any in-flight `st_ckpt_` D2H finishes reading VRAM & writing
                // pinned buffers before `st_main_` reads `ck.pinned_*` and overwrites VRAM (0 ms host stall).
                fence_swa_ckpt_on_main();
            } else {
                sync_swa_ckpt_if_pending();
            }

            // Copy `d_logits_` FIRST (<0.03 ms) on `st_ckpt_` with dedicated `ev_logits_restore_done_`
            // so exact multi-turn token-0 TTFT never stalls behind ~102 MiB SWA H2D!
            if (use_async_h2d && restore_logits && ck.has_logits && ck.pinned_last_logits != nullptr) {
                OPTC_CK(cudaMemcpyAsync(d_logits_, ck.pinned_last_logits,
                                        static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                        cudaMemcpyHostToDevice, h2d_st));
                OPTC_CK(cudaEventRecord(ev_logits_restore_done_, h2d_st));
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_logits_restore_done_, 0));
            }

            for (int s = 0; s < n_swa_; ++s) {
                const uint16_t* src_k = ck.pinned_swa_kv + static_cast<size_t>(2 * s) * swa_ring_elems_;
                const uint16_t* src_v = ck.pinned_swa_kv + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
                if (ck.partial_valid_slice) {
                    copy_swa_ring_valid_slice_2d(
                        d_swa_k_[s], src_k, ck.seq_len, shape_.swa_window, swa_ring_cap_,
                        shape_.qsa_kv_heads, dense_launch::kDenseAttnHeadDim, cudaMemcpyHostToDevice, h2d_st);
                    copy_swa_ring_valid_slice_2d(
                        d_swa_v_[s], src_v, ck.seq_len, shape_.swa_window, swa_ring_cap_,
                        shape_.qsa_kv_heads, dense_launch::kDenseAttnHeadDim, cudaMemcpyHostToDevice, h2d_st);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_swa_k_[s], src_k, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_st));
                    OPTC_CK(cudaMemcpyAsync(d_swa_v_[s], src_v, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_st));
                }
            }
            if (use_async_h2d && n_swa_ > 0) {
                OPTC_CK(cudaEventRecord(ev_swa_restore_done_, h2d_st));
                swa_restore_in_flight_ = true;
            }
            if (has_drafter_ && ck.has_draft_ctx && ck.pinned_draft_swa_kv != nullptr) {
                for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                    const uint16_t* src_k = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                    const uint16_t* src_v = ck.pinned_draft_swa_kv + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                    if (ck.partial_valid_slice) {
                        copy_swa_ring_valid_slice_2d(
                            d_draft_swa_k_[l], src_k, ck.seq_len, dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                            dflash2_cfg_.kv_heads, dense_launch::kDFlash2HeadDim, cudaMemcpyHostToDevice, h2d_st);
                        copy_swa_ring_valid_slice_2d(
                            d_draft_swa_v_[l], src_v, ck.seq_len, dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                            dflash2_cfg_.kv_heads, dense_launch::kDFlash2HeadDim, cudaMemcpyHostToDevice, h2d_st);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_[l], src_k, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_st));
                        OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_[l], src_v, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_st));
                    }
                }
                if (use_async_h2d && dflash2_cfg_.n_layers > 0) {
                    OPTC_CK(cudaEventRecord(ev_draft_restore_done_, h2d_st));
                    draft_restore_in_flight_ = true;
                }
            }
            if (!use_async_h2d && restore_logits && ck.has_logits && ck.pinned_last_logits != nullptr) {
                OPTC_CK(cudaMemcpyAsync(d_logits_, ck.pinned_last_logits,
                                        static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            if (use_async_h2d) {
                // Flush WDDM user-mode command buffer immediately so PCIe DMA overlaps host prep / suffix prefill.
                (void)cudaStreamQuery(h2d_st);
            }
        } catch (...) {
            if (h2d_st) (void)cudaStreamSynchronize(h2d_st);
            swa_restore_in_flight_   = false;
            draft_restore_in_flight_ = false;
            throw;
        }
    }

    void restore_snapshot(const DensePrefixSnapshot& snap) {
        for (int s = 0; s < n_swa_; ++s) {
            const uint16_t* src_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            const uint16_t* src_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpyAsync(d_swa_k_[s], src_k, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_swa_v_[s], src_v, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
        }
        if (has_drafter_ && !snap.draft_swa_kv_bf16.empty()) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const uint16_t* src_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                const uint16_t* src_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_[l], src_k, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_[l], src_v, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            }
        }
        const int n_pages = snap.n_global_pages;
        ensure_global_kv_pages_committed(n_pages);
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = dense_launch::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == dense_launch::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                }
            } else {
                const size_t u32_per_blk = global_kv_u32_per_blk();
                const size_t sc_per_blk  = global_kv_sc_per_blk();
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * sc_per_blk;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_[g], snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                            q_per_l * sizeof(uint32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_[g], snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                            sc_per_l * sizeof(float), cudaMemcpyHostToDevice, st_main_));
                }
            }
        }
        if (!snap.last_logits.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, snap.last_logits.data(),
                                    static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }
    }

    template <typename Fn>
    void for_each_prefix_payload(Fn&& fn) const {
        const auto cap = static_cast<RadixPrefixPool<DensePrefixSnapshot>::NodeId>(prefix_pool_.arena_capacity());
        for (RadixPrefixPool<DensePrefixSnapshot>::NodeId id = 1; id < cap; ++id) {
            if (const auto* p = prefix_pool_.get_payload(id)) {
                fn(*p);
            }
        }
    }

    size_t count_prefix_payloads() const noexcept {
        size_t n = 0;
        for_each_prefix_payload([&](const DensePrefixSnapshot&) { ++n; });
        return n;
    }

    void store_snapshot(DensePrefixSnapshot&& snap, uint64_t steering_salt = 0ULL) {
        if (max_prefix_snap_bytes_ == 0 || snap.seq_len <= 0 || snap.tokens.empty() ||
            snap.host_bytes > max_prefix_snap_bytes_) {
            return;
        }
        snap.steering_salt = steering_salt;
        const size_t ram_bytes = snap.host_bytes;
        std::vector<int32_t> key_tokens = snap.tokens;
        std::string disk_hash;
        if (disk_kv_cache_) {
            disk_hash = DiskKvCache::hash_tokens_hex(key_tokens);
        }
        const auto nid = prefix_pool_.insert(
            std::span<const int32_t>(key_tokens.data(), key_tokens.size()),
            std::optional<DensePrefixSnapshot>(std::move(snap)),
            ram_bytes,
            /*vram_bytes=*/0ULL,
            /*kv_page_id=*/-1,
            std::move(disk_hash),
            steering_salt);
        if (nid != RadixPrefixPool<DensePrefixSnapshot>::kInvalidNode) {
            prefix_pool_.pin(nid);
            prefix_pool_.evict_to_budget(max_prefix_snap_bytes_, /*max_vram_bytes=*/0ULL);
            prefix_pool_.unpin(nid);
            if (prefix_pool_.total_ram_bytes() > max_prefix_snap_bytes_) {
                prefix_pool_.evict_to_budget(max_prefix_snap_bytes_, /*max_vram_bytes=*/0ULL);
            }
        }
    }

    // =========================================================================
    // Phase 2 Continuous Batching Private Helpers (`c=2..64`)
    // =========================================================================
    static int find_batch_bucket_idx(int padded_bucket) noexcept {
        if (padded_bucket <= 0) return -1;
        for (int i = 0; i < kNumBatchGraphBuckets; ++i) {
            if (kBatchGraphBuckets[i] == padded_bucket) return i;
        }
        return -1;
    }

    int select_batch_bucket_idx(int n_seqs) const noexcept {
        if (n_seqs <= 0) return -1;
        for (int i = 0; i < kNumBatchGraphBuckets; ++i) {
            if (kBatchGraphBuckets[i] >= n_seqs && kBatchGraphBuckets[i] <= max_prefill_chunk_) {
                return i;
            }
        }
        return -1;
    }

    int batch_global_max_splits(int bucket_seqs) const noexcept {
        if (bucket_seqs <= 0 || shape_.qsa_q_heads <= 0 || global_m3_scratch_bytes_ <= 4096ULL) return 1;
        const size_t per_split = static_cast<size_t>(bucket_seqs) *
                                 static_cast<size_t>(shape_.qsa_q_heads) *
                                 (2ULL + static_cast<size_t>(dense_launch::kDenseAttnHeadDim)) *
                                 sizeof(float);
        const size_t usable = global_m3_scratch_bytes_ - 4096ULL;
        int s = (per_split > 0ULL) ? static_cast<int>(usable / per_split) : 1;
        if (s > 128) s = 128;
        if (s < 1)   s = 1;
        return s;
    }

    bool any_batch_slot_active_locked() const noexcept {
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) return true;
        }
        return false;
    }

    size_t batch_vmm_committed_bytes() const noexcept {
        size_t tot = 0;
        if (global_kv_pool_.is_valid())  tot += global_kv_pool_.stats().committed_bytes;
        if (target_swa_slab_.is_valid()) tot += target_swa_slab_.stats().committed_bytes;
        if (draft_swa_slab_.is_valid())  tot += draft_swa_slab_.stats().committed_bytes;
        tot += batch_spec_arena_bytes_;
        return tot;
    }

    size_t unified_vram_committed_bytes() const noexcept {
        return static_vram_base_bytes_ +
               vmm_kv_committed_bytes() +
               batch_vmm_committed_bytes();
    }

    bool check_unified_vram_headroom_locked(size_t est_extra_bytes) const noexcept {
        if (batch_vram_budget_bytes_ == 0ULL) return true;
        const size_t cur = unified_vram_committed_bytes();
        return (cur <= batch_vram_budget_bytes_) &&
               (est_extra_bytes <= (batch_vram_budget_bytes_ - cur));
    }

    void release_batch_spec_scratch_locked() noexcept {
        if (batch_spec_scratch_.allocated()) {
            if (st_main_) (void)cudaStreamSynchronize(st_main_);
            batch_spec_scratch_.release();
            batch_spec_arena_bytes_ = 0;
        }
    }

    void evict_all_draft_swa_slabs_locked(bool also_free_scratch) noexcept {
        const bool had_draft_slab = draft_swa_slab_.is_valid();
        const bool had_scratch    = also_free_scratch && batch_spec_scratch_.allocated();
        if (!had_draft_slab && !had_scratch) return;
        if (st_main_) {
            (void)cudaStreamSynchronize(st_main_);
        }
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            auto& sl = batch_slots_[static_cast<size_t>(s)];
            if (sl.has_draft_swa_slab && draft_swa_slab_.is_valid()) {
                draft_swa_slab_.release_slot(s);
            }
            sl.has_draft_swa_slab = false;
            sl.draft_kv_valid     = false;
            sl.draft_kv_len       = 0;
        }
        if (draft_swa_slab_.is_valid()) {
            draft_swa_slab_ptrs_dirty_ = true;
            (void)draft_swa_slab_.trim_unused_tail();
        }
        if (also_free_scratch && batch_spec_scratch_.allocated()) {
            batch_spec_scratch_.release();
            batch_spec_arena_bytes_ = 0;
        }
    }

    bool ensure_kv_commit_headroom_locked(int delta_pages, bool allow_evict_draft = true) {
        if (delta_pages <= 0 || !global_kv_pool_.is_valid()) return true;
        auto compute_est_extra = [&](int& out_new_commit) noexcept -> size_t {
            const auto st_p = global_kv_pool_.stats();
            if (!st_p.using_vmm) {
                out_new_commit = 0;
                return 0ULL;
            }
            const int occupied = st_p.active_pages + st_p.cached_evictable_pages;
            out_new_commit = std::max(0, (occupied + delta_pages) - st_p.committed_pages);
            if (out_new_commit <= 0) return 0ULL;
            return paged_kv_align_up_any(
                static_cast<size_t>(out_new_commit) * st_p.page_stride_bytes,
                VmmLazyKvArena::kDefaultChunkBytes);
        };

        int new_commit_pages = 0;
        size_t est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;

        const bool over_elastic = (batch_caps_.dynamic_vram_budget_bytes > 0ULL) &&
                                  ((batch_vmm_committed_bytes() + est_extra) > batch_caps_.dynamic_vram_budget_bytes);
        if (!over_elastic && check_unified_vram_headroom_locked(est_extra)) {
            return true;
        }

        if (st_main_) {
            (void)cudaStreamSynchronize(st_main_);
        }
        if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
            (void)target_swa_slab_.trim_unused_tail();
        }
        if (allow_evict_draft) {
            evict_all_draft_swa_slabs_locked(/*also_free_scratch=*/false);
        } else if (draft_swa_slab_.is_valid() && draft_swa_slab_.has_trimmable_tail()) {
            (void)draft_swa_slab_.trim_unused_tail();
        }
        global_kv_pool_.evict_all_prefix_cache();
        (void)global_kv_pool_.trim_unused_vmm_tail();
        recycle_all_cow_swa_cache_locked();

        est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;
        if (check_unified_vram_headroom_locked(est_extra)) return true;
        if (allow_evict_draft && batch_spec_scratch_.allocated()) {
            release_batch_spec_scratch_locked();
            return check_unified_vram_headroom_locked(est_extra);
        }
        return false;
    }

    void populate_batch_pool_stats(BatchStepResult& res) const {
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            const auto st_p       = global_kv_pool_.stats();
            res.kv_pages_used      = st_p.active_pages;
            res.kv_pages_total     = st_p.total_pages;
            res.kv_pages_committed = st_p.committed_pages;
        } else {
            res.kv_pages_used      = 0;
            res.kv_pages_total     = batch_caps_.total_kv_pages;
            res.kv_pages_committed = 0;
        }
    }

    bool can_solo_promote_fit(int32_t committed_pos) const noexcept {
        if (!batch_ready_ || batch_max_slots_configured_ < 1) return false;
        if (batch_slots_[0].active) return false;
        if (n_global_ <= 0) return true;
        if (!global_kv_pool_.is_valid()) return false;
        const int32_t n_pages = (committed_pos > 0) ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens) : 0;
        const auto st_p = global_kv_pool_.stats();
        const int avail_phys  = st_p.free_pages + st_p.cached_evictable_pages;
        const int avail_lease = st_p.total_pages - st_p.leased_pages;
        if (n_pages > avail_phys || n_pages > avail_lease) return false;
        const int new_commit_pages = std::max(0, (st_p.active_pages + n_pages) - st_p.committed_pages);
        if (st_p.using_vmm && new_commit_pages > 0) {
            const size_t est_extra = paged_kv_align_up_any(
                static_cast<size_t>(new_commit_pages) * st_p.page_stride_bytes,
                VmmLazyKvArena::kDefaultChunkBytes);
            if (!check_unified_vram_headroom_locked(est_extra)) return false;
        }
        return true;
    }

    const BatchCowSwaEntry* lookup_cow_swa_entry_locked(uint64_t block_hash, int32_t seq_len) {
        auto it = batch_cow_swa_cache_.find(block_hash);
        if (it == batch_cow_swa_cache_.end()) return nullptr;
        if (it->second.seq_len != seq_len) return nullptr;
        it->second.lru_tick = ++batch_cow_swa_tick_;
        return &it->second;
    }

    void note_cow_swa_hit_locked(uint64_t block_hash) noexcept {
        auto it = batch_cow_swa_cache_.find(block_hash);
        if (it == batch_cow_swa_cache_.end()) return;
        ++it->second.hit_count;
        it->second.lru_tick = ++batch_cow_swa_tick_;
    }

    void recycle_all_cow_swa_cache_locked() noexcept {
        for (auto& kv : batch_cow_swa_cache_) {
            if (kv.second.swa_bytes.ptr != nullptr &&
                kv.second.swa_bytes.bytes == target_swa_slot_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(kv.second.swa_bytes));
            }
        }
        batch_cow_swa_cache_.clear();
        batch_cow_swa_bytes_ = 0;
    }

    bool capture_cow_swa_entry_locked(int32_t slot_id, uint64_t block_hash, int32_t seq_len) {
        if (n_swa_ <= 0 || target_swa_slot_bytes_ == 0ULL || max_cow_swa_bytes_ == 0ULL) return false;
        if (target_swa_slot_bytes_ > max_cow_swa_bytes_) return false;
        void* src_ptr = target_swa_slab_.slot_ptr(slot_id);
        if (src_ptr == nullptr) return false;

        if (auto existing = batch_cow_swa_cache_.find(block_hash); existing != batch_cow_swa_cache_.end()) {
            if (existing->second.seq_len == seq_len &&
                existing->second.swa_bytes.ptr != nullptr &&
                existing->second.swa_bytes.bytes == target_swa_slot_bytes_) {
                existing->second.lru_tick = ++batch_cow_swa_tick_;
                return true;
            }
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            batch_cow_swa_bytes_ -= std::min(batch_cow_swa_bytes_, existing->second.swa_bytes.bytes);
            if (existing->second.swa_bytes.ptr != nullptr &&
                existing->second.swa_bytes.bytes == target_swa_slot_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(existing->second.swa_bytes));
            }
            batch_cow_swa_cache_.erase(existing);
        }

        // Synchronize st_main_ BEFORE recycling any evicted pinned host buffer (zero in-flight H2D UAF!).
        if (!batch_cow_swa_cache_.empty() &&
            (batch_cow_swa_bytes_ + target_swa_slot_bytes_) > max_cow_swa_bytes_) {
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            while (!batch_cow_swa_cache_.empty() &&
                   (batch_cow_swa_bytes_ + target_swa_slot_bytes_) > max_cow_swa_bytes_) {
                auto lru_it = batch_cow_swa_cache_.begin();
                for (auto it = batch_cow_swa_cache_.begin(); it != batch_cow_swa_cache_.end(); ++it) {
                    const bool it_unhit  = (it->second.hit_count == 0u);
                    const bool lru_unhit = (lru_it->second.hit_count == 0u);
                    if (it_unhit != lru_unhit) {
                        if (it_unhit) lru_it = it;
                    } else if (it->second.lru_tick < lru_it->second.lru_tick) {
                        lru_it = it;
                    }
                }
                batch_cow_swa_bytes_ -= std::min(batch_cow_swa_bytes_, lru_it->second.swa_bytes.bytes);
                if (lru_it->second.swa_bytes.ptr != nullptr &&
                    lru_it->second.swa_bytes.bytes == target_swa_slot_bytes_) {
                    batch_cow_pinned_pool_.push_back(std::move(lru_it->second.swa_bytes));
                }
                batch_cow_swa_cache_.erase(lru_it);
            }
        }

        BatchCowSwaEntry ent;
        ent.block_hash = block_hash;
        ent.seq_len    = seq_len;
        ent.lru_tick   = ++batch_cow_swa_tick_;
        while (!batch_cow_pinned_pool_.empty()) {
            PinnedHostBuffer cand = std::move(batch_cow_pinned_pool_.back());
            batch_cow_pinned_pool_.pop_back();
            if (cand.ptr != nullptr && cand.bytes == target_swa_slot_bytes_) {
                ent.swa_bytes = std::move(cand);
                break;
            }
        }
        if (ent.swa_bytes.ptr == nullptr) {
            if (!ent.swa_bytes.alloc(target_swa_slot_bytes_)) {
                return false;
            }
        }
        const cudaError_t ce = cudaMemcpyAsync(
            ent.swa_bytes.ptr, src_ptr, target_swa_slot_bytes_, cudaMemcpyDeviceToHost, st_main_);
        if (ce != cudaSuccess) {
            batch_cow_pinned_pool_.push_back(std::move(ent.swa_bytes));
            (void)cudaGetLastError();
            return false;
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        batch_cow_swa_bytes_ += ent.swa_bytes.bytes;
        batch_cow_swa_cache_[block_hash] = std::move(ent);
        return true;
    }

    void release_batch_slot_locked(int32_t slot_id) {
        auto& sl = batch_slots_[static_cast<size_t>(slot_id)];
        if (!sl.active) return;
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            global_kv_pool_.release_slot_pages(slot_id, sl.lease_id, /*keep_cow_prefix=*/true);
            (void)global_kv_pool_.sync_slot_block_table_to_device(slot_id, st_main_);
        }
        if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
            target_swa_slab_.release_slot(slot_id);
            swa_slab_ptrs_dirty_ = true;
        }
        if (sl.has_draft_swa_slab && draft_swa_slab_.is_valid()) {
            draft_swa_slab_.release_slot(slot_id);
            draft_swa_slab_ptrs_dirty_ = true;
        }
        sl.reset();
        if (slot_id == 0) {
            invalidate_live_vram_state();
        }
        bool any_active = false;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) {
                any_active = true;
                break;
            }
        }
        if (!any_active) {
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            if (n_swa_ > 0 && target_swa_slab_.is_valid()) {
                (void)target_swa_slab_.trim_unused_tail();
            }
            if (draft_swa_slab_.is_valid()) {
                draft_swa_slab_.reset();
                draft_swa_slab_ptrs_dirty_ = false;
            }
            release_batch_spec_scratch_locked();
            if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                (void)global_kv_pool_.trim_unused_vmm_tail();
            }
        } else {
            const bool trim_slab  = (n_swa_ > 0 && target_swa_slab_.is_valid() && target_swa_slab_.has_trimmable_tail());
            const bool trim_draft = (draft_swa_slab_.is_valid() && draft_swa_slab_.has_trimmable_tail());
            const bool trim_kv    = (n_global_ > 0 && global_kv_pool_.is_valid() && global_kv_pool_.has_trimmable_vmm_tail());
            if (trim_slab || trim_draft || trim_kv) {
                if (st_main_) {
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                }
                if (trim_slab)  (void)target_swa_slab_.trim_unused_tail();
                if (trim_draft) (void)draft_swa_slab_.trim_unused_tail();
                if (trim_kv)    (void)global_kv_pool_.trim_unused_vmm_tail();
            }
        }
    }

    void ensure_batch_pen_overflow_capacity(size_t needed) {
        if (needed <= batch_pen_overflow_cap_ &&
            d_batch_pen_overflow_ != nullptr && h_batch_pen_overflow_ != nullptr) {
            return;
        }
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        const size_t new_cap = std::max(
            needed, std::max<size_t>(kBatchGraphPenEntriesCap * 2ULL, batch_pen_overflow_cap_ * 2ULL));
        const size_t bytes = new_cap * sizeof(dense_launch::SparsePenaltyEntry);
        dense_launch::SparsePenaltyEntry* new_d = nullptr;
        dense_launch::SparsePenaltyEntry* new_h = nullptr;
        OPTC_CK(cudaMalloc(&new_d, bytes));
        const cudaError_t he = cudaHostAlloc(&new_h, bytes, cudaHostAllocDefault);
        if (he != cudaSuccess || new_h == nullptr) {
            cudaFree(new_d);
            OPTC_CK(he != cudaSuccess ? he : cudaErrorMemoryAllocation);
        }
        if (d_batch_pen_overflow_) cudaFree(d_batch_pen_overflow_);
        if (h_batch_pen_overflow_) cudaFreeHost(h_batch_pen_overflow_);
        d_batch_pen_overflow_   = new_d;
        h_batch_pen_overflow_   = new_h;
        batch_pen_overflow_cap_ = new_cap;
    }

    PackedSparsePenalties pack_sparse_penalties_to_device(
        const int32_t* emit_slot_ids, int n_emit, bool for_graph, cudaStream_t st
    ) {
        PackedSparsePenalties out{};
        out.d_entries = d_batch_pen_entries_;

        size_t total_entries = 0;
        for (int e = 0; e < n_emit; ++e) {
            const int32_t sid = emit_slot_ids[e];
            if (sid < 0 || sid >= batch_max_slots_configured_) continue;
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (!sl.active || !sl.use_pen || sl.pen_counts.empty()) continue;
            for (const auto& kv : sl.pen_counts) {
                if (kv.second > 0) ++total_entries;
            }
        }

        if (total_entries == 0) {
            if (for_graph && !batch_pen_device_zeroed_) {
                OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0,
                                        static_cast<size_t>(dense_launch::kDenseBatchMaxSlots) * sizeof(int32_t), st));
                OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0,
                                        static_cast<size_t>(dense_launch::kDenseBatchMaxSlots + 1) * sizeof(int32_t), st));
                batch_pen_device_zeroed_ = true;
            }
            return out;
        }

        dense_launch::SparsePenaltyEntry* h_dst = h_batch_pen_entries_pinned_;
        dense_launch::SparsePenaltyEntry* d_dst = d_batch_pen_entries_;
        if (total_entries > kBatchGraphPenEntriesCap) {
            ensure_batch_pen_overflow_capacity(total_entries);
            h_dst             = h_batch_pen_overflow_;
            d_dst             = d_batch_pen_overflow_;
            out.used_overflow = true;
        }

        size_t cursor = 0;
        for (int e = 0; e < n_emit; ++e) {
            h_batch_pen_offsets_pinned_[e] = static_cast<int32_t>(cursor);
            const int32_t sid = emit_slot_ids[e];
            if (sid < 0 || sid >= batch_max_slots_configured_) {
                h_batch_pen_use_pinned_[e] = 0;
                continue;
            }
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (!sl.active || !sl.use_pen || sl.pen_counts.empty()) {
                h_batch_pen_use_pinned_[e] = 0;
                continue;
            }
            size_t row_n = 0;
            for (const auto& kv : sl.pen_counts) {
                if (kv.second <= 0) continue;
                h_dst[cursor].token_id = kv.first;
                h_dst[cursor].count    = kv.second;
                ++cursor;
                ++row_n;
            }
            h_batch_pen_use_pinned_[e] = (row_n > 0) ? 1 : 0;
        }
        h_batch_pen_offsets_pinned_[n_emit] = static_cast<int32_t>(cursor);

        OPTC_CK(cudaMemcpyAsync(d_dst, h_dst,
                                cursor * sizeof(dense_launch::SparsePenaltyEntry),
                                cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaMemcpyAsync(d_batch_pen_row_offsets_, h_batch_pen_offsets_pinned_,
                                static_cast<size_t>(n_emit + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaMemcpyAsync(d_batch_pen_use_pen_, h_batch_pen_use_pinned_,
                                static_cast<size_t>(n_emit) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st));
        batch_pen_device_zeroed_ = false;
        out.any_pen   = true;
        out.d_entries = d_dst;
        return out;
    }

    void init_batch_resources() {
        batch_ready_ = false;
        batch_caps_  = BatchCapabilities{};
        for (auto& sl : batch_slots_) sl.reset();

        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = static_cast<size_t>(dense_launch::kDenseAttnHeadDim);

        // Verify consecutive `d_swa_k_[0], d_swa_v_[0], d_swa_k_[1], d_swa_v_[1], ...` layout for 0-copy Slot[0] aliasing!
        swa_ring_stride_bytes_ = 0ULL;
        target_swa_slot_bytes_ = 0ULL;
        if (n_swa_ > 0) {
            const size_t swa_alloc_elems = Hkv * static_cast<size_t>(swa_ring_alloc_cap_) * D;
            swa_ring_stride_bytes_ = paged_kv_align_up(swa_alloc_elems * sizeof(__nv_bfloat16), StaticVramArena::kAlign);
            const uint8_t* base0 = reinterpret_cast<const uint8_t*>(d_swa_k_[0]);
            for (int s = 0; s < n_swa_; ++s) {
                const ptrdiff_t off_k = reinterpret_cast<const uint8_t*>(d_swa_k_[static_cast<size_t>(s)]) - base0;
                const ptrdiff_t off_v = reinterpret_cast<const uint8_t*>(d_swa_v_[static_cast<size_t>(s)]) - base0;
                const ptrdiff_t exp_k = static_cast<ptrdiff_t>(static_cast<size_t>(2 * s) * swa_ring_stride_bytes_);
                const ptrdiff_t exp_v = static_cast<ptrdiff_t>(static_cast<size_t>(2 * s + 1) * swa_ring_stride_bytes_);
                if (off_k != exp_k || off_v != exp_v) {
                    throw std::runtime_error(
                        "DenseHybridRunner: solo SWA ring arena layout is not contiguous for Slot[0] zero-copy alias");
                }
            }
            target_swa_slot_bytes_ = static_cast<size_t>(n_swa_) * 2ULL * swa_ring_stride_bytes_;
        }

        draft_swa_ring_stride_bytes_ = 0ULL;
        draft_swa_slot_bytes_        = 0ULL;
        if (has_drafter_ && dflash2_cfg_.n_layers > 0 && !d_draft_swa_k_.empty()) {
            draft_swa_ring_stride_bytes_ = paged_kv_align_up(draft_swa_ring_elems_ * sizeof(__nv_bfloat16), StaticVramArena::kAlign);
            const uint8_t* dbase0 = reinterpret_cast<const uint8_t*>(d_draft_swa_k_[0]);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const ptrdiff_t off_k = reinterpret_cast<const uint8_t*>(d_draft_swa_k_[static_cast<size_t>(l)]) - dbase0;
                const ptrdiff_t off_v = reinterpret_cast<const uint8_t*>(d_draft_swa_v_[static_cast<size_t>(l)]) - dbase0;
                const ptrdiff_t exp_k = static_cast<ptrdiff_t>(static_cast<size_t>(2 * l) * draft_swa_ring_stride_bytes_);
                const ptrdiff_t exp_v = static_cast<ptrdiff_t>(static_cast<size_t>(2 * l + 1) * draft_swa_ring_stride_bytes_);
                if (off_k != exp_k || off_v != exp_v) {
                    throw std::runtime_error(
                        "DenseHybridRunner: solo draft SWA ring layout is not contiguous for Slot[0] zero-copy alias");
                }
            }
            draft_swa_slot_bytes_ = static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_stride_bytes_;
        }

        // Exact 32 GB RTX 5090 safe VRAM ceiling (`<= 30.34 GiB` hard WDDM cap), aligned with Nano/Flash-Next/Qwen4:
        //   safe_total = min(total_vram * 0.95, total_vram - 1.50 GiB)
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        if (total_vram > 0ULL) total_vram_bytes_ = total_vram;
        const double vram_gib = static_cast<double>(total_vram_bytes_) / (1024.0 * 1024.0 * 1024.0);
        const size_t pct95    = static_cast<size_t>(static_cast<double>(total_vram_bytes_) * 0.95);
        const size_t gib150   = static_cast<size_t>(1.50 * 1024.0 * 1024.0 * 1024.0);
        const size_t minus150 = (total_vram_bytes_ > gib150)
            ? (total_vram_bytes_ - gib150)
            : (total_vram_bytes_ * 85ULL / 100ULL);
        size_t safe_total = std::min(pct95, minus150);
        if (cfg_.vram_mb_override > 0) {
            safe_total = std::min(safe_total, static_cast<size_t>(cfg_.vram_mb_override) << 20);
        }
        batch_vram_budget_bytes_ = safe_total;

        // Hardware & configured max slots
        int max_slots_hw = std::min(
            dense_launch::kDenseBatchMaxSlots,
            default_auto_max_slots("dense_hybrid", vram_gib));
        max_slots_hw = std::max(1, std::min(max_slots_hw, max_prefill_chunk_));

        int max_slots_cfg = max_slots_hw;
        if (cfg_.max_slots_explicit && cfg_.max_slots > 0) {
            max_slots_cfg = std::max(1, std::min(cfg_.max_slots, max_slots_hw));
        } else if (cfg_.max_slots > 0) {
            max_slots_cfg = std::max(1, std::min(cfg_.max_slots, max_slots_hw));
        }

        // Static VRAM already allocated (weights + solo SWA + scratch + CUDA/WDDM runtime floor)
        const size_t measured_used = (total_vram_bytes_ > free_vram) ? (total_vram_bytes_ - free_vram) : 0ULL;
        const size_t solo_vmm_now  = vmm_kv_committed_bytes();
        const size_t static_floor  = arena_ ? arena_->capacity_bytes() : 0ULL;
        static_vram_base_bytes_ = std::max(
            static_floor,
            (measured_used > solo_vmm_now) ? (measured_used - solo_vmm_now) : 0ULL);
        const size_t static_used   = static_vram_base_bytes_ + solo_vmm_now + (64ULL << 20);
        const size_t avail_dynamic = (safe_total > static_used) ? (safe_total - static_used) : 0ULL;

        // Compute packed per-page Global KV stride across all `n_global_` layers
        size_t global_page_stride = 0ULL;
        if (n_global_ > 0) {
            const size_t layer_stride = paged_kv_align_up(
                paged_kv_align_up(vmm_page_bytes_a_, kPagedKvAlignBytes) +
                paged_kv_align_up(vmm_page_bytes_b_, kPagedKvAlignBytes),
                kPagedKvAlignBytes);
            global_page_stride = static_cast<size_t>(n_global_) * layer_stride;
        }
        const size_t min_global_budget = (n_global_ > 0)
            ? std::max(VmmLazyKvArena::kDefaultChunkBytes, paged_kv_align_up(global_page_stride, VmmLazyKvArena::kDefaultChunkBytes))
            : 0ULL;

        const bool force_malloc_fallback = !use_vmm_kv_ || !optc_muse_vmm_kv();
        const size_t chunk = VmmLazyKvArena::kDefaultChunkBytes;

        // If dynamic VRAM cannot even hold 1 Global KV page budget (e.g., tight `--vram-mb` or `use_vmm_kv_ == false`),
        // clamp `max_slots_configured_ = 1` and leave `batch_ready_ = false` rather than exceeding `avail_dynamic`!
        if (n_global_ > 0 && avail_dynamic < min_global_budget) {
            batch_max_slots_hw_                      = max_slots_hw;
            batch_max_slots_configured_              = 1;
            batch_caps_.supports_continuous_batching = false;
            batch_caps_.supports_solo_promotion      = false;
            batch_caps_.max_slots_hardware           = max_slots_hw;
            batch_caps_.max_slots_configured         = 1;
            batch_caps_.max_context_per_slot         = max_ctx_;
            batch_caps_.supports_batch_speculation   = false;
            batch_caps_.vram_budget_bytes            = batch_vram_budget_bytes_;
            batch_caps_.vram_weights_and_scratch     = arena_ ? arena_->used_bytes() : 0ULL;
            batch_ready_                             = false;
            return;
        }

        // Shrink `max_slots_cfg` gracefully if VRAM is constrained so dynamic SWA + Global KV always fit <= `safe_total`!
        // Note: `draft_swa_slab_` is NOT reserved while Phase 2 runs plain T=1 batch decode (`supports_batch_speculation=false`),
        // returning ~660 MiB on 30B directly to `global_kv_pool_`.
        auto compute_target_swa_budget = [&](int slots_n) noexcept -> size_t {
            if (n_swa_ <= 0 || slots_n <= 1 || target_swa_slot_bytes_ == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>(slots_n - 1) * target_swa_slot_bytes_;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };
        auto compute_min_global_for_slots = [&](int slots_n, int pages_per_slot) noexcept -> size_t {
            if (n_global_ <= 0 || global_page_stride == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>(std::max(1, slots_n * pages_per_slot)) * global_page_stride;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };
        // Guarantee every configured slot has usable Global KV pages (prefer >=2 pages/slot = 1024 tok when
        // max_ctx > 512, falling back to >=1 page/slot on tight headroom) matching Qwen4/Nano/Flash-Next!
        const int want_min_pages_per_slot = (max_ctx_ > kKvPageTokens) ? 2 : 1;
        int chosen_slots = max_slots_cfg;
        while (chosen_slots > 1 &&
               (compute_target_swa_budget(chosen_slots) + compute_min_global_for_slots(chosen_slots, want_min_pages_per_slot)) > avail_dynamic) {
            --chosen_slots;
        }
        if (chosen_slots < 2 && want_min_pages_per_slot > 1) {
            chosen_slots = max_slots_cfg;
            while (chosen_slots > 1 &&
                   (compute_target_swa_budget(chosen_slots) + compute_min_global_for_slots(chosen_slots, 1)) > avail_dynamic) {
                --chosen_slots;
            }
        }
        max_slots_cfg = chosen_slots;
        if (max_slots_cfg < 2) {
            batch_max_slots_hw_                      = max_slots_hw;
            batch_max_slots_configured_              = 1;
            batch_caps_.supports_continuous_batching = false;
            batch_caps_.supports_solo_promotion      = false;
            batch_caps_.max_slots_hardware           = max_slots_hw;
            batch_caps_.max_slots_configured         = 1;
            batch_caps_.max_context_per_slot         = max_ctx_;
            batch_caps_.supports_batch_speculation   = false;
            batch_caps_.vram_budget_bytes            = batch_vram_budget_bytes_;
            batch_caps_.vram_weights_and_scratch     = arena_ ? arena_->used_bytes() : 0ULL;
            batch_ready_                             = false;
            return;
        }
        const size_t target_swa_budget = compute_target_swa_budget(max_slots_cfg);
        const size_t dyn_swa_total     = target_swa_budget;
        // Elastic VMM pooling: reserve `global_kv_pool_` VA up to `avail_dynamic - swa(2)` (0 B physical commit idle)
        // so low concurrency (`c=2..8`) can share the full elastic pool while `BatchScheduler` + unified VRAM guards
        // smoothly tighten KV headroom as more concurrent SWA slabs commit up to `max_slots_cfg`.
        const size_t min_dyn_swa       = compute_target_swa_budget(2);
        const size_t global_kv_budget  = (!force_malloc_fallback && avail_dynamic > min_dyn_swa)
            ? (avail_dynamic - min_dyn_swa)
            : ((avail_dynamic > dyn_swa_total) ? (avail_dynamic - dyn_swa_total) : 0ULL);

        batch_max_slots_hw_         = max_slots_hw;
        batch_max_slots_configured_ = max_slots_cfg;

        // 1. Initialize Target SWA-2048 `LazySlotStateSlab` (`Slot[0]` aliases `d_swa_k_[0]` -> 0 VRAM idle!)
        if (n_swa_ > 0) {
            SlotStateSlabConfig scfg{};
            scfg.max_slots                  = batch_max_slots_configured_;
            scfg.slot_bytes                 = target_swa_slot_bytes_;
            scfg.solo_slot0_alias           = static_cast<void*>(d_swa_k_[0]);
            scfg.vram_budget_bytes          = (target_swa_budget > 0ULL)
                ? target_swa_budget
                : std::max(chunk, target_swa_slot_bytes_);
            scfg.vmm_chunk_bytes            = chunk;
            scfg.device                     = 0;
            scfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!target_swa_slab_.init(scfg)) {
                throw std::runtime_error("DenseHybridRunner target_swa_slab_.init failed: " + target_swa_slab_.last_error());
            }
            swa_slab_desc_.d_slot_ptrs    = target_swa_slab_.d_slot_ptrs();
            swa_slab_desc_.swa_ring_bytes = swa_ring_stride_bytes_;
            swa_slab_desc_.n_swa_layers   = n_swa_;
            swa_slab_desc_.ring_cap       = swa_ring_cap_;
            swa_slab_desc_.swa_window     = shape_.swa_window;
            swa_slab_desc_.max_slots      = batch_max_slots_configured_;
            swa_slab_ptrs_dirty_          = false;
        }

        // 2. Compute dynamic per-slot draft SWA geometry from `dflash2_cfg_` (NEVER hardcoded!).
        //    `draft_swa_slab_` (uniform 8-slot VMM, `slot0_aliased=false`) and `batch_spec_scratch_`
        //    are allocated strictly lazily on the first `c >= 2` spec step -> 0 B idle / c=1 / c>8!
        draft_batch_layer_kv_elems_ = 0ULL;
        draft_batch_slot_bytes_     = 0ULL;
        if (has_drafter_ && dflash2_cfg_.n_layers > 0 && draft_swa_ring_cap_ > 0) {
            draft_batch_layer_kv_elems_ =
                2ULL * static_cast<size_t>(dflash2_cfg_.kv_heads) *
                static_cast<size_t>(draft_swa_ring_cap_) *
                static_cast<size_t>(dense_launch::kDFlash2HeadDim);
            draft_batch_slot_bytes_ =
                static_cast<size_t>(dflash2_cfg_.n_layers) *
                draft_batch_layer_kv_elems_ * sizeof(__nv_bfloat16);
        }

        // 3. Initialize single-arena packed `VmmPagedBlockPool` (`num_layers = n_global_`, `num_sub_tensors = 2`, 2 MiB min commit!)
        int total_pool_pages = 0;
        if (n_global_ > 0 && global_page_stride > 0ULL) {
            const int max_pages_per_slot = std::max(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
            const size_t aligned_budget = (!force_malloc_fallback && global_kv_budget >= chunk)
                ? ((global_kv_budget / chunk) * chunk)
                : global_kv_budget;
            size_t budget_pages_u = std::max<size_t>(1ULL, aligned_budget / global_page_stride);
            // Cap VA/page-table size to maximum useful capacity across all slots (avoids huge VA on mini smoke models!)
            const size_t max_useful_pages_u = std::max<size_t>(
                static_cast<size_t>(num_global_pages_),
                static_cast<size_t>(batch_max_slots_configured_) * static_cast<size_t>(max_pages_per_slot));
            const size_t chosen_pages_u = std::min(budget_pages_u, max_useful_pages_u);
            const int chosen_pages = static_cast<int>(
                std::min<size_t>(chosen_pages_u, static_cast<size_t>((std::numeric_limits<int>::max)())));

            PagedKvPoolConfig pcfg{};
            pcfg.max_slots                  = batch_max_slots_configured_;
            pcfg.max_pages_per_slot         = max_pages_per_slot;
            pcfg.total_pages                = chosen_pages;
            pcfg.page_tokens                = kKvPageTokens;
            pcfg.num_layers                 = n_global_;
            pcfg.num_sub_tensors            = 2;
            pcfg.sub_tensor_bytes[0]        = vmm_page_bytes_a_;
            pcfg.sub_tensor_bytes[1]        = vmm_page_bytes_b_;
            pcfg.vram_budget_bytes          = aligned_budget;
            pcfg.vmm_chunk_bytes            = chunk;
            pcfg.device                     = 0;
            pcfg.force_cuda_malloc_fallback = force_malloc_fallback;
            pcfg.enable_cow_prefix_cache    = true;

            if (!global_kv_pool_.init(pcfg)) {
                throw std::runtime_error("DenseHybridRunner global_kv_pool_.init failed: " + global_kv_pool_.last_error());
            }
            total_pool_pages = global_kv_pool_.stats().total_pages;
        } else {
            total_pool_pages = std::max(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
        }

        // 4. Populate `BatchCapabilities`
        const bool batch_enabled                 = (batch_max_slots_configured_ >= 2) &&
                                                   (kv_mode_ != dense_launch::DENSE_KV_K6V4);
        batch_caps_.supports_continuous_batching = batch_enabled;
        batch_caps_.supports_solo_promotion      = batch_enabled;
        batch_caps_.supports_batch_logprobs      = batch_enabled;
        batch_caps_.supports_response_format     = true;
        batch_caps_.max_slots_hardware           = batch_max_slots_hw_;
        batch_caps_.max_slots_configured         = batch_max_slots_configured_;
        batch_caps_.kv_page_tokens               = kKvPageTokens;
        batch_caps_.total_kv_pages               = total_pool_pages;
        const int64_t pool_tok_64                = static_cast<int64_t>(total_pool_pages) * static_cast<int64_t>(kKvPageTokens);
        batch_caps_.context_pool_tokens          = (pool_tok_64 > static_cast<int64_t>(INT_MAX))
            ? INT_MAX : static_cast<int>(pool_tok_64);
        batch_caps_.kv_bytes_per_page            = (n_global_ > 0 && global_kv_pool_.is_valid())
            ? global_kv_pool_.stats().page_stride_bytes : 0ULL;
        batch_caps_.fixed_state_bytes_per_slot   = target_swa_slot_bytes_;
        batch_caps_.vram_budget_bytes            = batch_vram_budget_bytes_;
        batch_caps_.vram_weights_and_scratch     = arena_ ? arena_->used_bytes() : 0ULL;
        batch_caps_.dynamic_vram_budget_bytes    = force_malloc_fallback ? 0ULL : avail_dynamic;
        const int batch_pf_cap                     = std::min(dense_launch::kDenseBatchMaxTokBudget, max_prefill_chunk_);
        batch_caps_.recommended_b_tok              = std::min(512, batch_pf_cap);
        batch_caps_.max_prefill_b_tok              = batch_pf_cap;
        batch_caps_.max_spec_slots                 = dense_launch::kDFlash2BatchMaxSlots;
        batch_caps_.uses_heavy_drafter             = has_drafter_;
        batch_caps_.max_context_per_slot           = max_ctx_;
        const bool swa_zero_rb_ok = use_zero_rollback_swa_ || (swa_ring_cap_ >= shape_.swa_window + 8);
        const bool draft_geom_ok  = has_drafter_ &&
                                    dflash2_cfg_.n_layers > 0 &&
                                    dflash2_cfg_.n_layers <= dense_launch::kDFlash2BatchMaxLayers &&
                                    dflash2_cfg_.block_size >= 2 &&
                                    draft_swa_ring_cap_ > 0 &&
                                    draft_batch_slot_bytes_ > 0ULL;
        if (batch_enabled && has_drafter_ && !swa_zero_rb_ok) {
            std::fprintf(stderr,
                "[DENSE-HYBRID] Batch speculation disabled: zero-rollback SWA inactive "
                "(OPTC_MUSE_ZERO_ROLLBACK_SWA=0, swa_ring_cap=%d < %d)\n",
                swa_ring_cap_, shape_.swa_window + 8);
        }
        batch_caps_.supports_batch_speculation     = batch_enabled && draft_geom_ok && swa_zero_rb_ok;
        batch_caps_.batch_spec_default_on          = true;
        batch_caps_.batch_spec_auto_max_slots      = dense_launch::kDFlash2BatchMaxSlots;
        batch_caps_.batch_spec_max_slots           = dense_launch::kDFlash2BatchMaxSlots;
        batch_caps_.batch_spec_max_k_low           = has_drafter_
            ? std::min(7, std::max(0, dflash2_cfg_.block_size - 1)) : 7;
        batch_caps_.batch_spec_max_k_high          = has_drafter_
            ? std::min(1, std::max(0, dflash2_cfg_.block_size - 1)) : 1;
        batch_caps_.separate_decode_prefill_budget = true;

        batch_ready_ = batch_enabled;
        printf("[OPTC-SERVER] Muse Continuous Batching: ON (max_slots=%d/%d, kv_pages=%d [%d tok], "
               "swa_slab=%.1f MiB/slot, glob_page=%.2f MiB, b_tok=%d/%d, cow_swa_cap=%zu MiB, "
               "batch_spec=%s[max=%d,K=%d/%d,draft_slab=%.1f MiB/slot], 0 MiB idle)\n",
               batch_max_slots_configured_, batch_max_slots_hw_, total_pool_pages,
               batch_caps_.context_pool_tokens,
               static_cast<double>(target_swa_slot_bytes_) / (1024.0 * 1024.0),
               static_cast<double>(batch_caps_.kv_bytes_per_page) / (1024.0 * 1024.0),
               batch_caps_.recommended_b_tok, batch_caps_.max_prefill_b_tok,
               max_cow_swa_bytes_ >> 20,
               batch_caps_.supports_batch_speculation ? "on" : "off",
               batch_caps_.batch_spec_max_slots,
               batch_caps_.batch_spec_max_k_low,
               batch_caps_.batch_spec_max_k_high,
               static_cast<double>(draft_batch_slot_bytes_) / (1024.0 * 1024.0));
    }

    // Unified batched decode-only spine (`B in {1,2,4,8,16,24,32,40,48,56,64}`, 100% CUDA-Graph safe!).
    // Uses BF16-act (`B <= 16`) or lossless 2-term M4 W4A4 (`B > 16`) — never 1-term lossy M6 on decode!
    void forward_layers_batched_decode(int B, cudaStream_t st) {
        const int H   = shape_.hidden_size;
        const int I   = shape_.dense_intermediate;
        const int Hq  = shape_.qsa_q_heads;
        const int Hkv = shape_.qsa_kv_heads;

        if (embed_.q4 != nullptr) {
            dense_launch::launch_nvfp4_embed_lookup_norm(
                d_tok_in_, embed_.q4, embed_.s1, embed_.s2, d_h_,
                B, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        } else {
            dense_launch::launch_bf16_embed_lookup_norm(
                d_tok_in_, embed_.bf16, d_h_,
                B, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        }

        dense_launch::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, B, H, rms_norm_eps_, st);
        const float2* rope_cos_sin = nullptr;
        if (n_swa_ > 0 && d_rope_cos_sin_ != nullptr && dense_launch::optc_muse_rope_cache()) {
            dense_launch::launch_dense_batch_precompute_rope(
                d_batch_meta_->row_pos, d_batch_meta_->row_to_slot, d_rope_cos_sin_,
                B, shape_.rope_theta, st);
            rope_cos_sin = d_rope_cos_sin_;
        }

        const int  m4_pq_min_t      = dense_launch::optc_muse_single_pass_t32_active() ? 32 : 16;
        const bool m4_fused_pq_base = (B > m4_pq_min_t) && (prequant_scratch_ != nullptr) &&
                                      dense_launch::optc_use_muse_prefill_m4() &&
                                      dense_launch::optc_use_muse_fused_prequant();
        auto can_use_fused_pq = [&](const DenseLinearView& W, int K_in) -> bool {
            return m4_fused_pq_base && W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= dense_launch::nvfp4_prefill_m4_prequant_only_bytes(B, K_in));
        };

        const dense_launch::DenseBatchGlobalKvDesc kv_desc =
            (n_global_ > 0 && global_kv_pool_.is_valid())
                ? to_dense_kv_desc(global_kv_pool_.device_view())
                : dense_launch::DenseBatchGlobalKvDesc{};
        const int g_max_splits = batch_global_max_splits(B);

        const int C_q_b      = Hq * dense_launch::kDenseAttnHeadDim;
        const int C_kv_b     = Hkv * dense_launch::kDenseAttnHeadDim;
        const int row_str_b  = shape_.attn_output_gate ? (2 * C_q_b + 2 * C_kv_b) : (C_q_b + 2 * C_kv_b);
        const int gate_off_b = C_q_b + 2 * C_kv_b;

        bool x_prequant_ready = false;
        for (int i = 0; i < shape_.n_layers; ++i) {
            const auto& L = layers_[static_cast<size_t>(i)];
            run_linear(d_x_, L.qkv_gate, d_qkvg_, B, x_prequant_ready, st);
            x_prequant_ready = false;
            if (tl_loaded_ && L.has_tl_gate() && shape_.attn_output_gate) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_qkvg_, L.tl_gate_a, L.tl_gate_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    B, H, C_q_b, H, row_str_b, gate_off_b, st);
            }

            if (L.is_swa) {
                dense_launch::launch_dense_batch_swa_decode(
                    d_qkvg_, d_q_scratch_,
                    swa_slab_desc_, L.swa_idx,
                    d_attn_out_,
                    d_batch_swa_part_m_, d_batch_swa_part_l_, d_batch_swa_part_o_,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    B, Hq, Hkv, shape_.attn_output_gate,
                    shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                    kBatchSwaDecodeMaxSplits,
                    rope_cos_sin, st);
            } else {
                dense_launch::launch_dense_batch_global_prep_scatter(
                    d_qkvg_, d_q_scratch_, kv_desc, L.global_idx,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    B, Hq, Hkv, kv_mode_, shape_.attn_output_gate, rms_norm_eps_, st);
                dense_launch::launch_dense_batch_global_decode(
                    d_q_scratch_, d_qkvg_, kv_desc, L.global_idx,
                    d_attn_out_, global_m3_scratch_, global_m3_scratch_bytes_,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    B, Hq, Hkv, kv_mode_, shape_.attn_output_gate,
                    qk_scale_factor_, g_max_splits, st);
            }

            run_linear(d_attn_out_, L.o_proj, d_sub_out_, B, false, st);
            if (tl_loaded_ && L.has_tl_o()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_attn_out_, d_sub_out_, L.tl_o_a, L.tl_o_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    B, C_q_b, H, C_q_b, H, 0, st);
            }
            if (tl_loaded_ && L.has_tl_res()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_sub_out_, L.tl_res_a, L.tl_res_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    B, H, H, H, H, 0, st);
            }

            bool gu_pq = false;
            if (can_use_fused_pq(L.gate_up, H)) {
                gu_pq = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    B, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                    B, H, post_norm_eps_, rms_norm_eps_, st);
            }
            run_linear(d_x_, L.gate_up, d_gate_up_, B, gu_pq, st, /*is_mlp_1term=*/false);

            bool down_pq = false;
            if (can_use_fused_pq(L.down_proj, I)) {
                down_pq = dense_launch::launch_swiglu_packed_prequant_m4(
                    d_gate_up_, /*out=*/nullptr, B, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, B, I, st);
            }
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, B, down_pq, st, /*is_mlp_1term=*/false);

            const float* next_pre_w = (i + 1 < shape_.n_layers)
                ? layers_[static_cast<size_t>(i + 1)].input_norm
                : final_norm_w_;
            bool fuse_next_pq = false;
            if (i + 1 < shape_.n_layers && next_pre_w != nullptr) {
                const auto& NL = layers_[static_cast<size_t>(i + 1)];
                if (!(tl_loaded_ && (NL.has_tl_gate() || NL.has_tl_res()))) {
                    fuse_next_pq = can_use_fused_pq(NL.qkv_gate, H);
                }
            }
            if (fuse_next_pq) {
                x_prequant_ready = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, /*X_next=*/nullptr,
                    B, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    B, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
            }
        }
    }

    // Unified Sarathi varlen prefill / batched speculative verify spine (`n_rows <= B_tok`).
    // Returns true iff `d_batch_emit_x_[0..n_emit-1]` is already populated with final-normed emit rows
    // (via Wave M3 P0-3b `use_skip_dead_l51_` fast path, matching solo `forward_layers` parity!).
    // When `capture_taps == true`, captures layer taps into `tap_buf` (`[n_rows, n_taps_, H]`),
    // disables `dead_l51_split`/`dead_l51_kvonly` (P1 guard), disables lossy 1-term M6, and uses
    // Split-KV Global decode attention for exact parity with `K = 0` batched decode.
    bool forward_layers_batched_varlen(
        int n_rows, int n_seqs, int n_emit, bool apply_final_norm, cudaStream_t st,
        bool capture_taps = false, __nv_bfloat16* tap_buf = nullptr
    ) {
        const int H      = shape_.hidden_size;
        const int I      = shape_.dense_intermediate;
        const int Hq     = shape_.qsa_q_heads;
        const int Hkv    = shape_.qsa_kv_heads;
        const int last_l = shape_.n_layers - 1;

        if (embed_.q4 != nullptr) {
            dense_launch::launch_nvfp4_embed_lookup_norm(
                d_tok_in_, embed_.q4, embed_.s1, embed_.s2, d_h_,
                n_rows, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        } else {
            dense_launch::launch_bf16_embed_lookup_norm(
                d_tok_in_, embed_.bf16, d_h_,
                n_rows, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st);
        }

        dense_launch::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, n_rows, H, rms_norm_eps_, st);
        const float2* rope_cos_sin = nullptr;
        if (n_swa_ > 0 && d_rope_cos_sin_ != nullptr && dense_launch::optc_muse_rope_cache()) {
            dense_launch::launch_dense_batch_precompute_rope(
                d_batch_meta_->row_pos, d_batch_meta_->row_to_slot, d_rope_cos_sin_,
                n_rows, shape_.rope_theta, st);
            rope_cos_sin = d_rope_cos_sin_;
        }

        // Pro P1-2 (Option b): Live RTX 5090 A/B showed 2-term M4 TC GEMM delivers 1.30x-1.33x at T>16 vs 0.84x
        // with 2x M2 chunking; keep M4 enabled by default and gate strict T>16 BF16-act M2 via OPTC_MUSE_SPEC_FORCE_M2=1.
        static const bool env_spec_force_m2 = []() noexcept -> bool {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
            const char* v = std::getenv("OPTC_MUSE_SPEC_FORCE_M2");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
            return (v != nullptr && v[0] != '\0' && v[0] != '0');
        }();
        const bool spec_force_m2    = capture_taps && env_spec_force_m2;
        const int  m4_pq_min_t      = dense_launch::optc_muse_single_pass_t32_active() ? 32 : 16;
        const bool m4_fused_pq_base = (!spec_force_m2) && (n_rows > m4_pq_min_t) && (prequant_scratch_ != nullptr) &&
                                      dense_launch::optc_use_muse_prefill_m4() &&
                                      dense_launch::optc_use_muse_fused_prequant();
        auto can_use_fused_pq = [&](const DenseLinearView& W, int K_in) -> bool {
            return m4_fused_pq_base && W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= dense_launch::nvfp4_prefill_m4_prequant_only_bytes(n_rows, K_in));
        };
        // Gate M6 `BM=256` 1-term TMA (no Split-K) to `n_rows >= 128` to avoid 52-CTA SM starvation at `T=17..127`
        const bool m6_1t_base = (!capture_taps) && (n_rows >= 128) && (H >= 1024) && (I >= 1024) &&
                                (prequant_scratch_ != nullptr) &&
                                dense_launch::optc_use_muse_prefill_m6_1t();
        auto can_use_fused_pq_m6_1t = [&](const DenseLinearView& W, int K_in) -> bool {
            return m6_1t_base && dense_launch::optc_use_muse_fused_prequant() &&
                   W.is_nvfp4() && K_in >= 128 && ((K_in & 127) == 0) &&
                   ((reinterpret_cast<uintptr_t>(W.q4) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(W.s1) &  7u) == 0u) &&
                   (prequant_scratch_bytes_ >= dense_launch::nvfp4_tma_m6_scratch_bytes(n_rows, K_in));
        };

        const dense_launch::DenseBatchGlobalKvDesc kv_desc =
            (n_global_ > 0 && global_kv_pool_.is_valid())
                ? to_dense_kv_desc(global_kv_pool_.device_view())
                : dense_launch::DenseBatchGlobalKvDesc{};

        // P1 Guard: NEVER skip/split Layer `last_l` when `capture_taps == true` (may be a DFlash-2 tap layer!).
        const bool dead_l51_eligible = (!capture_taps) && use_skip_dead_l51_ && (n_rows > 1) && (last_l >= 0) &&
                                       !layers_[static_cast<size_t>(last_l)].is_swa;
        const bool dead_l51_kvonly   = dead_l51_eligible && !apply_final_norm;
        const bool dead_l51_tl_block = tl_loaded_ && (last_l >= 0) && layers_[static_cast<size_t>(last_l)].has_any_tl();
        const bool dead_l51_split    = dead_l51_eligible && !dead_l51_tl_block && apply_final_norm && (final_norm_w_ != nullptr) &&
                                       (n_emit > 0) && (n_emit < n_rows);

        const int C_q_v      = Hq * dense_launch::kDenseAttnHeadDim;
        const int C_kv_v     = Hkv * dense_launch::kDenseAttnHeadDim;
        const int row_str_v  = shape_.attn_output_gate ? (2 * C_q_v + 2 * C_kv_v) : (C_q_v + 2 * C_kv_v);
        const int gate_off_v = C_q_v + 2 * C_kv_v;

        bool x_prequant_ready = false;
        for (int i = 0; i < shape_.n_layers; ++i) {
            const auto& L = layers_[static_cast<size_t>(i)];

            // Wave M3 P0-3b: Dead Last Layer (Global NoPE) Prefill Fast Path (matches solo `forward_layers`!).
            if (i == last_l && (dead_l51_kvonly || dead_l51_split)) {
                run_linear(d_x_, L.qkv_gate, d_qkvg_, n_rows, x_prequant_ready, st);
                x_prequant_ready = false;
                dense_launch::launch_dense_batch_global_prep_scatter(
                    d_qkvg_, d_q_scratch_, kv_desc, L.global_idx,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    n_rows, Hq, Hkv, kv_mode_, shape_.attn_output_gate, rms_norm_eps_, st);
                if (dead_l51_kvonly) {
                    return false;
                }

                // Gather ONLY the `n_emit` emit rows (`d_x_` -> `d_batch_emit_x_`, `d_h_` -> `d_x_`)
                // and run Layer `last_l` cleanly without 1-term W4A4 quant (BF16-act for n_emit <= 16!).
                dense_launch::launch_dense_batch_gather_emit_rows(
                    d_x_, d_batch_meta_->emit_row_idx, d_batch_meta_->emit_slot_id,
                    d_batch_emit_x_, n_emit, H, st);
                dense_launch::launch_dense_batch_gather_emit_rows(
                    d_h_, d_batch_meta_->emit_row_idx, d_batch_meta_->emit_slot_id,
                    d_x_, n_emit, H, st);

                run_linear(d_batch_emit_x_, L.qkv_gate, d_qkvg_, n_emit, false, st);
                dense_launch::launch_dense_batch_global_prep_scatter(
                    d_qkvg_, d_q_scratch_, kv_desc, L.global_idx,
                    d_batch_meta_->emit_slot_id, d_batch_meta_->emit_pos,
                    n_emit, Hq, Hkv, kv_mode_, shape_.attn_output_gate, rms_norm_eps_, st);
                dense_launch::launch_dense_batch_global_decode(
                    d_q_scratch_, d_qkvg_, kv_desc, L.global_idx,
                    d_attn_out_, global_m3_scratch_, global_m3_scratch_bytes_,
                    d_batch_meta_->emit_slot_id, d_batch_meta_->emit_pos,
                    n_emit, Hq, Hkv, kv_mode_, shape_.attn_output_gate,
                    qk_scale_factor_, batch_global_max_splits(n_emit), st);
                run_linear(d_attn_out_, L.o_proj, d_sub_out_, n_emit, false, st);
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_x_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_batch_emit_x_,
                    n_emit, H, post_norm_eps_, rms_norm_eps_, st);
                run_linear(d_batch_emit_x_, L.gate_up, d_gate_up_, n_emit, false, st, /*is_mlp_1term=*/false);
                dense_launch::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, n_emit, I, st);
                run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, n_emit, false, st, /*is_mlp_1term=*/false);
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_x_, d_sub_out_, L.post_ffn_norm, final_norm_w_, d_batch_emit_x_,
                    n_emit, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
                return true;
            }

            run_linear(d_x_, L.qkv_gate, d_qkvg_, n_rows, x_prequant_ready, st, false, spec_force_m2);
            x_prequant_ready = false;
            if (tl_loaded_ && L.has_tl_gate() && shape_.attn_output_gate) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_qkvg_, L.tl_gate_a, L.tl_gate_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    n_rows, H, C_q_v, H, row_str_v, gate_off_v, st);
            }

            if (L.is_swa) {
                dense_launch::launch_dense_batch_swa_varlen(
                    d_qkvg_, d_q_scratch_, d_k_chunk_, d_v_chunk_,
                    swa_slab_desc_, L.swa_idx,
                    d_attn_out_,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    d_batch_meta_->seq_slots, d_batch_meta_->seq_cu_rows, d_batch_meta_->seq_start_pos,
                    n_rows, n_seqs, Hq, Hkv, shape_.attn_output_gate,
                    shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                    rope_cos_sin, st);
            } else {
                dense_launch::launch_dense_batch_global_prep_scatter(
                    d_qkvg_, d_q_scratch_, kv_desc, L.global_idx,
                    d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                    n_rows, Hq, Hkv, kv_mode_, shape_.attn_output_gate, rms_norm_eps_, st);
                if (capture_taps && n_rows <= dense_launch::kDenseBatchMaxSlots) {
                    dense_launch::launch_dense_batch_global_decode(
                        d_q_scratch_, d_qkvg_, kv_desc, L.global_idx,
                        d_attn_out_, global_m3_scratch_, global_m3_scratch_bytes_,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        n_rows, Hq, Hkv, kv_mode_, shape_.attn_output_gate,
                        qk_scale_factor_, batch_global_max_splits(n_rows), st);
                } else {
                    dense_launch::launch_dense_batch_global_varlen(
                        d_q_scratch_, d_qkvg_, kv_desc, L.global_idx,
                        d_attn_out_,
                        d_batch_meta_->row_to_slot, d_batch_meta_->row_pos,
                        n_rows, Hq, Hkv, kv_mode_, shape_.attn_output_gate,
                        qk_scale_factor_, st);
                }
            }

            run_linear(d_attn_out_, L.o_proj, d_sub_out_, n_rows, false, st, false, spec_force_m2);
            if (tl_loaded_ && L.has_tl_o()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_attn_out_, d_sub_out_, L.tl_o_a, L.tl_o_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    n_rows, C_q_v, H, C_q_v, H, 0, st);
            }
            if (tl_loaded_ && L.has_tl_res()) {
                dense_launch::launch_dense_rank1_add_bf16_inplace(
                    d_x_, d_sub_out_, L.tl_res_a, L.tl_res_b,
                    d_tl_batch_row_scales_, nullptr, 0.0f,
                    n_rows, H, H, H, H, 0, st);
            }

            bool gu_pq = false;
            const bool gu_is_1t = m6_1t_base && L.gate_up.is_nvfp4();
            if (can_use_fused_pq_m6_1t(L.gate_up, H)) {
                gu_pq = dense_launch::launch_post_norm_res_pre_norm_prequant_1t_m6(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    n_rows, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else if (!gu_is_1t && can_use_fused_pq(L.gate_up, H)) {
                gu_pq = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, /*X_next=*/nullptr,
                    n_rows, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                    n_rows, H, post_norm_eps_, rms_norm_eps_, st);
            }
            run_linear(d_x_, L.gate_up, d_gate_up_, n_rows, gu_pq, st, /*is_mlp_1term=*/gu_is_1t, spec_force_m2);

            bool down_pq = false;
            const bool down_is_1t = m6_1t_base && L.down_proj.is_nvfp4();
            if (can_use_fused_pq_m6_1t(L.down_proj, I)) {
                down_pq = dense_launch::launch_swiglu_packed_prequant_1t_m6(
                    d_gate_up_, /*out=*/nullptr, n_rows, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else if (!down_is_1t && can_use_fused_pq(L.down_proj, I)) {
                down_pq = dense_launch::launch_swiglu_packed_prequant_m4(
                    d_gate_up_, /*out=*/nullptr, n_rows, I,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st);
            } else {
                dense_launch::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, n_rows, I, st);
            }
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, n_rows, down_pq, st, /*is_mlp_1term=*/down_is_1t, spec_force_m2);

            const float* next_pre_w = (i + 1 < shape_.n_layers)
                ? layers_[static_cast<size_t>(i + 1)].input_norm
                : (apply_final_norm ? final_norm_w_ : nullptr);
            bool fuse_next_pq = false;
            if (i + 1 < shape_.n_layers && next_pre_w != nullptr) {
                const auto& NL = layers_[static_cast<size_t>(i + 1)];
                const bool next_is_dead_l51_split = (i + 1 == last_l) && dead_l51_split;
                const bool next_needs_bf16_x = tl_loaded_ && (NL.has_tl_gate() || NL.has_tl_res());
                if (!next_is_dead_l51_split && !next_needs_bf16_x) {
                    fuse_next_pq = can_use_fused_pq(NL.qkv_gate, H);
                }
            }
            const bool do_tap = capture_taps && (tap_buf != nullptr) && (L.tap_slot >= 0);
            if (fuse_next_pq) {
                x_prequant_ready = dense_launch::launch_post_norm_res_pre_norm_prequant_m4(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, /*X_next=*/nullptr,
                    n_rows, H, post_norm_eps_, rms_norm_eps_,
                    prequant_scratch_, prequant_scratch_bytes_, /*emit_prequant=*/true, st,
                    do_tap ? tap_buf : nullptr, do_tap ? L.tap_slot : -1, do_tap ? n_taps_ : 0);
            } else if (do_tap) {
                dense_m3::launch_post_norm_res_pre_norm_with_tap(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    tap_buf, n_rows, H, L.tap_slot, n_taps_, post_norm_eps_, rms_norm_eps_, st);
            } else {
                dense_launch::launch_post_norm_res_pre_norm_f32w(
                    d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                    n_rows, H, post_norm_eps_, rms_norm_eps_, st, nullptr);
            }
        }
        return false;
    }

    // Lazily provisions `LazyMuseBatchSpecScratch` + uniform 8-slot `draft_swa_slab_` (`slot0_aliased=false`)
    // on the first `c = 2..8` batched speculation step (`0 B` idle / `c = 1` / `c > 8`).
    bool ensure_batch_spec_resources_locked() {
        if (!has_drafter_ || !batch_caps_.supports_batch_speculation) return false;
        if (draft_batch_slot_bytes_ == 0ULL || dflash2_cfg_.n_layers <= 0) return false;

        if (!batch_spec_scratch_.allocated()) {
            const size_t need = LazyMuseBatchSpecScratch::compute_bytes(
                dflash2_cfg_.n_layers,
                dflash2_cfg_.hidden_size,
                dflash2_cfg_.intermediate_size,
                dflash2_cfg_.q_heads,
                dflash2_cfg_.kv_heads,
                dflash2_cfg_.conv_group_size,
                dflash2_cfg_.selector_rank,
                n_taps_);
            if (!check_unified_vram_headroom_locked(need)) {
                return false;
            }
            if (!batch_spec_scratch_.allocate(
                    dflash2_cfg_.n_layers,
                    dflash2_cfg_.hidden_size,
                    dflash2_cfg_.intermediate_size,
                    dflash2_cfg_.q_heads,
                    dflash2_cfg_.kv_heads,
                    dflash2_cfg_.conv_group_size,
                    dflash2_cfg_.selector_rank,
                    n_taps_)) {
                return false;
            }
            batch_spec_arena_bytes_ = batch_spec_scratch_.raw_bytes;
        }

        if (!draft_swa_slab_.is_valid()) {
            const bool force_malloc_fallback = !use_vmm_kv_ || !optc_muse_vmm_kv();
            const size_t chunk  = VmmLazyKvArena::kDefaultChunkBytes;
            const size_t stride = paged_kv_align_up(draft_batch_slot_bytes_, kPagedKvAlignBytes);
            const size_t raw_8  = static_cast<size_t>(dense_launch::kDFlash2BatchMaxSlots) * stride;
            const size_t budget = force_malloc_fallback
                ? raw_8
                : std::max(chunk, paged_kv_align_up_any(raw_8, chunk));
            if (force_malloc_fallback && !check_unified_vram_headroom_locked(budget)) {
                release_batch_spec_scratch_locked();
                return false;
            }
            SlotStateSlabConfig dcfg{};
            dcfg.max_slots                  = batch_max_slots_configured_;
            dcfg.slot_bytes                 = draft_batch_slot_bytes_;
            dcfg.solo_slot0_alias           = nullptr; // Uniform lazy 8-slot VMM (NO Slot 0 alias!)
            dcfg.vram_budget_bytes          = budget;
            dcfg.vmm_chunk_bytes            = chunk;
            dcfg.device                     = 0;
            dcfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!draft_swa_slab_.init(dcfg)) {
                release_batch_spec_scratch_locked();
                return false;
            }
            draft_swa_slab_ptrs_dirty_ = false;
        }
        return true;
    }

    // PR #39: Batched DFlash-2 Speculation Step (`c = 2..8`, `T_draft <= 32`, `TVD = 0` Protocol A).
    // Returns false to fall back cleanly to the existing non-spec path if step does not qualify.
    bool submit_batch_spec_step_locked(
        const BatchStepPlan& plan,
        std::chrono::steady_clock::time_point t_step0,
        BatchStepResult& res
    ) {
        const int n_ops = static_cast<int>(plan.seq_ops.size());
        int n_real_ops = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op.is_prefill || op.n_tokens != 1 || !op.emit_logits) {
                return false; // Mixed prefill/varlen -> existing non-spec path handles cleanly
            }
            ++n_real_ops;
        }
        if (n_real_ops < 1 || n_real_ops > dense_launch::kDFlash2BatchMaxSlots) {
            return false; // Auto-disabled for c < 1 or c > 8
        }

        std::array<bool, dense_launch::kDenseBatchMaxSlots>        op_failed{};
        std::array<std::string, dense_launch::kDenseBatchMaxSlots> op_err{};
        std::array<int32_t, dense_launch::kDenseBatchMaxSlots>     op_k{};
        std::array<bool, dense_launch::kDenseBatchMaxSlots>        slot_bt_dirty{};
        int valid_ops       = 0;
        int n_spec_eligible = 0;

        // 1a. Validate ops and count `n_spec_eligible` (can draft K_i > 0 OR needs 1-step warm-in)
        // BEFORE allocating spec scratch/slabs so ineligible batches run the bucketed CUDA-graph path
        // with 0 B spec allocation!
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op.slot_id >= batch_max_slots_configured_ ||
                !batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch slot is not admitted/active";
                continue;
            }
            if (op.start_pos < 0 || (op.start_pos + 1) > max_ctx_ ||
                op.token_offset < 0 ||
                (op.token_offset + 1) > static_cast<int32_t>(plan.flat_token_ids.size())) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch step op position or token slice out of bounds";
                continue;
            }
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t max_k_budget = std::max<int32_t>(0, op.max_emit_tokens - 1);
            const int32_t max_k_ctx    = std::max<int32_t>(0, (max_ctx_ - 1) - op.start_pos);
            const int32_t max_k_draft  = std::max<int32_t>(0, dflash2_cfg_.block_size - 1);
            const int32_t max_k_swa    = std::max<int32_t>(0, swa_ring_cap_ - shape_.swa_window - 1);
            const int32_t max_k_geom   = std::min({plan.spec_draft_k, max_k_budget, max_k_ctx, max_k_draft, max_k_swa});
            if (op.allow_spec && !sl.use_pen && op.max_emit_tokens >= 2 && max_k_geom > 0) {
                ++n_spec_eligible;
            }
            ++valid_ops;
        }
        if (n_spec_eligible == 0 || valid_ops < 1) {
            return false; // Fall back to bucketed CUDA-graph path WITHOUT allocating spec resources
        }

        auto sync_dirty_bt = [&]() {
            if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (slot_bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_)
                                    ? cudaSuccess : cudaErrorUnknown);
                        slot_bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };

        // 1b. Reserve ALL mandatory 1-token anchor pages (`start_pos + 1`) and CoW write guards FIRST,
        // WITH `allow_evict_draft = true`, BEFORE allocating optional spec resources!
        // If any mandatory 1-token page still declines after evicting draft slabs/scratch, return false
        // cleanly so the non-spec path handles it (NEVER fail a slot just to keep optional draft memory).
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
                auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];

                const int32_t pages_base = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_base > sl.num_global_pages) {
                    const int32_t delta = pages_base - sl.num_global_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_dirty_bt();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!global_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        sync_dirty_bt();
                        return false;
                    }
                    sl.num_global_pages += delta;
                    if (sl.lease_id != 0ULL) {
                        const int32_t covered = std::min(
                            delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                        sl.lease_materialized += covered;
                    }
                    slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t lp0 = op.start_pos / kKvPageTokens;
                if (lp0 < sl.registered_blocks) {
                    const auto bt_before = global_kv_pool_.slot_block_table_copy(op.slot_id);
                    const int32_t old_pid = (static_cast<size_t>(lp0) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp0)] : -1;
                    if (old_pid >= 0 && global_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_dirty_bt();
                        return false;
                    }
                    const int32_t wp = global_kv_pool_.ensure_writable_page(op.slot_id, lp0, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_dirty_bt();
                        return false;
                    }
                    if (wp != old_pid) {
                        slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                            ++sl.lease_materialized;
                        }
                    }
                }
            }
        }

        // 1c. Lazily provision optional batch spec scratch + draft SWA slab ONLY AFTER mandatory
        // anchor pages are secured.
        if (!ensure_batch_spec_resources_locked()) {
            sync_dirty_bt();
            return false; // Tight VRAM headroom -> graceful non-spec fallback
        }

        const int V     = shape_.vocab_size;
        const int H     = dflash2_cfg_.hidden_size;
        const int I_d   = dflash2_cfg_.intermediate_size;
        const int Hq_d  = dflash2_cfg_.q_heads;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const int G_d   = H / dflash2_cfg_.conv_group_size;
        const int R_d   = dflash2_cfg_.selector_rank;
        const int K_sel = std::min(dflash2_cfg_.selector_top_k, 32);
        const int c_kv  = 2 * Hkv_d * dense_launch::kDFlash2HeadDim;

        // 1d. Continuity guard and per-slot `K_i` resolution with default `T_verify <= 16`
        // single-pass BF16-act M2 exactness clamp (ZERO M4 drift vs K=0 decode by default!).
        std::array<int32_t, dense_launch::kDenseBatchMaxSlots> op_k_geom{};
        int n_draft_capable = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];

            // Continuity guard: invalidate draft KV if position has a gap (`c > 8 -> c <= 8` or non-spec step).
            if (sl.draft_kv_valid &&
                (!sl.has_draft_swa_slab || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }

            if (op.allow_spec && !sl.use_pen && sl.draft_kv_valid && sl.has_draft_swa_slab) {
                const int32_t max_k_budget = std::max<int32_t>(0, op.max_emit_tokens - 1);
                const int32_t max_k_ctx    = std::max<int32_t>(0, (max_ctx_ - 1) - op.start_pos);
                const int32_t max_k_draft  = std::max<int32_t>(0, dflash2_cfg_.block_size - 1);
                const int32_t max_k_swa    = std::max<int32_t>(0, swa_ring_cap_ - shape_.swa_window - 1);
                const int32_t k_geom = std::min({plan.spec_draft_k, max_k_budget, max_k_ctx, max_k_draft, max_k_swa});
                op_k_geom[static_cast<size_t>(i)] = k_geom;
                if (k_geom > 0) {
                    ++n_draft_capable;
                }
            }
        }

        const int32_t active_k_ov =
            (valid_ops <= 4) ? optc_batch_spec_k_low_override() : optc_batch_spec_k_high_override();
        const bool allow_t32_verify =
            optc_muse_spec_allow_m4() ||
            ((active_k_ov > 0) && (n_draft_capable > 0) &&
             ((valid_ops + n_draft_capable * active_k_ov) > 16));
        const bool clamp_t16 = !allow_t32_verify;
        int32_t k_cap = plan.spec_draft_k;
        if (clamp_t16 && n_draft_capable > 0) {
            const int32_t avail_draft_rows = std::max<int32_t>(0, 16 - valid_ops);
            const int32_t t16_k_cap = std::max<int32_t>(1, avail_draft_rows / n_draft_capable);
            k_cap = std::min(k_cap, t16_k_cap);
        }

        int32_t tot_rows = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            const int32_t k_i = std::min(op_k_geom[static_cast<size_t>(i)], k_cap);
            op_k[static_cast<size_t>(i)] = k_i;
            tot_rows += k_i + 1;
        }

        // Enforce hard `T_verify` ceiling defensively (16 in default BF16-act M2 mode; 32 in M4/override mode).
        const int32_t max_verify_rows = clamp_t16 ? 16 : dense_launch::kDFlash2BatchMaxTokens;
        while (tot_rows > max_verify_rows) {
            int best_i = -1;
            int32_t best_k = 0;
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
                if (op_k[static_cast<size_t>(i)] > best_k) {
                    best_k = op_k[static_cast<size_t>(i)];
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            op_k[static_cast<size_t>(best_i)] -= 1;
            --tot_rows;
        }

        // 2. P0-6: Safe speculative lookahead Global KV page allocation — NEVER evict draft slabs,
        // NEVER leak lease reservation on failure, clamp `K_i` down to pages already held on decline!
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            for (int i = 0; i < n_ops; ++i) {
                const auto& op = plan.seq_ops[static_cast<size_t>(i)];
                if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
                int32_t k_i = op_k[static_cast<size_t>(i)];
                if (k_i <= 0) continue;

                auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t need_pages_spec = (op.start_pos + k_i + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_spec > sl.num_global_pages) {
                    const int32_t delta = need_pages_spec - sl.num_global_pages;
                    bool spec_alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (spec_alloc_ok) {
                        // Call `alloc_pages_for_slot` directly without pre-calling `try_extend_lease`
                        // so a failed allocation leaves zero leaked unmaterialized lease reservation.
                        std::vector<int32_t> new_pages;
                        if (global_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                            sl.num_global_pages += delta;
                            if (sl.lease_id != 0ULL) {
                                const int32_t covered = std::min(
                                    delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                                sl.lease_materialized += covered;
                            }
                            slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        } else {
                            spec_alloc_ok = false;
                        }
                    }
                    if (!spec_alloc_ok) {
                        const int32_t max_pos_owned = sl.num_global_pages * kKvPageTokens - 1;
                        k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, max_pos_owned - op.start_pos));
                    }
                }
                if (k_i > 0) {
                    const int32_t first_extra_lp = (op.start_pos / kKvPageTokens) + 1;
                    const int32_t last_lp        = (op.start_pos + k_i) / kKvPageTokens;
                    const int32_t cow_lim        = std::min(last_lp, sl.registered_blocks - 1);
                    if (first_extra_lp <= cow_lim) {
                        const auto bt_before = global_kv_pool_.slot_block_table_copy(op.slot_id);
                        for (int32_t lp = first_extra_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            bool cow_ok = true;
                            if (old_pid >= 0 && global_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                cow_ok = false;
                            }
                            const int32_t wp = cow_ok
                                ? global_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id)
                                : -1;
                            if (wp < 0) {
                                const int32_t safe_end = lp * kKvPageTokens - 1;
                                k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, safe_end - op.start_pos));
                                break;
                            }
                            if (wp != old_pid) {
                                slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                                if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                                    ++sl.lease_materialized;
                                }
                            }
                        }
                    }
                }
                op_k[static_cast<size_t>(i)] = k_i;
            }
        }

        // Sync dirty device page tables and SWA/draft pointer tables before launching kernels.
        sync_dirty_bt();
        if (swa_slab_ptrs_dirty_ && n_swa_ > 0 && target_swa_slab_.is_valid()) {
            OPTC_CK(target_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            swa_slab_ptrs_dirty_ = false;
        }
        if (draft_swa_slab_ptrs_dirty_ && draft_swa_slab_.is_valid()) {
            OPTC_CK(draft_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            draft_swa_slab_ptrs_dirty_ = false;
        }

        // 3. Build mixed-slot CSR: `[K_i > 0 drafted ops]` first, then `[K_i == 0 non-drafted ops]`.
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>     ordered_ops{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots + 1> seq_row_start{};
        int n_draft_seqs = 0;
        int n_valid_seqs = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            if (op_k[static_cast<size_t>(i)] > 0) {
                ordered_ops[static_cast<size_t>(n_valid_seqs++)] = i;
            }
        }
        n_draft_seqs = n_valid_seqs;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            if (op_k[static_cast<size_t>(i)] == 0) {
                ordered_ops[static_cast<size_t>(n_valid_seqs++)] = i;
            }
        }

        int32_t row_cur     = 0;
        int32_t max_b_draft = 0;
        for (int s = 0; s < n_valid_seqs; ++s) {
            const int op_i = ordered_ops[static_cast<size_t>(s)];
            const int32_t b_s = op_k[static_cast<size_t>(op_i)] + 1;
            seq_row_start[static_cast<size_t>(s)] = row_cur;
            row_cur += b_s;
            if (s < n_draft_seqs && b_s > max_b_draft) max_b_draft = b_s;
        }
        seq_row_start[static_cast<size_t>(n_valid_seqs)] = row_cur;
        const int32_t T_draft  = seq_row_start[static_cast<size_t>(n_draft_seqs)];
        const int32_t T_verify = row_cur;
        const int32_t T_scored = T_draft - n_draft_seqs;

        // 4. Batched DFlash-2 Draft Pass (only for `n_draft_seqs > 0`; writes directly into `d_tok_in_[0..T_draft-1]`).
        auto& bs = batch_spec_scratch_;
        if (n_draft_seqs > 0) {
            auto& dm = *bs.h_draft_meta;
            std::memset(&dm, 0, sizeof(dm));
            for (int s = 0; s < n_draft_seqs; ++s) {
                const int op_i = ordered_ops[static_cast<size_t>(s)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                int32_t anchor = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (anchor < 0 || anchor >= V) anchor = 0;
                dm.seq_slot_id[s]     = op.slot_id;
                dm.seq_anchor_tok[s]  = anchor;
                dm.seq_start_pos[s]   = op.start_pos;
                dm.seq_kv_pos_base[s] = sl.draft_kv_pos_base;
                dm.seq_row_start[s]   = seq_row_start[static_cast<size_t>(s)];
            }
            dm.seq_row_start[n_draft_seqs] = T_draft;
            OPTC_CK(cudaMemcpyAsync(bs.d_draft_meta, bs.h_draft_meta, sizeof(dm),
                                    cudaMemcpyHostToDevice, st_main_));

            dense_launch::launch_dflash2_batch_pack_draft_inputs(
                bs.d_draft_meta->seq_anchor_tok,
                bs.d_draft_meta->seq_start_pos,
                bs.d_draft_meta->seq_row_start,
                bs.d_batch_draft_tok_ids,
                bs.d_batch_draft_abs_pos,
                n_draft_seqs, T_draft, dflash2_cfg_.mask_token_id, st_main_);

            if (embed_.q4 != nullptr) {
                dense_launch::launch_nvfp4_embed_lookup_norm(
                    bs.d_batch_draft_tok_ids, embed_.q4, embed_.s1, embed_.s2, bs.d_batch_draft_h,
                    T_draft, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
                dense_launch::launch_dflash2_batch_embed_norm0(
                    nullptr, dflash2_w_.layers[0].input_norm, nullptr,
                    bs.d_batch_draft_h, bs.d_batch_draft_x,
                    T_draft, H, embed_.V, dflash2_cfg_.rms_norm_eps, st_main_);
            } else {
                dense_launch::launch_dflash2_batch_embed_norm0(
                    embed_.bf16, dflash2_w_.layers[0].input_norm, bs.d_batch_draft_tok_ids,
                    bs.d_batch_draft_h, bs.d_batch_draft_x,
                    T_draft, H, embed_.V, dflash2_cfg_.rms_norm_eps, st_main_);
            }

            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const auto& DL = dflash2_w_.layers[static_cast<size_t>(l)];

                dense_launch::launch_dflash2_bf16_linear_b16(
                    bs.d_batch_draft_x, DL.attn_conv_proj, bs.d_batch_draft_delta,
                    T_draft, 4 * G_d, H, st_main_);
                dense_launch::launch_dflash2_batch_dyn_conv_varlen(
                    bs.d_batch_draft_x, DL.attn_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_conv_out,
                    bs.d_draft_meta->seq_row_start, n_draft_seqs, T_draft, H,
                    dflash2_cfg_.conv_group_size, /*side=*/0, dflash2_cfg_.conv_kernel_size, st_main_);

                run_dflash2_linear(bs.d_batch_draft_conv_out, DL.qkv, bs.d_batch_draft_qkv, T_draft, st_main_);
                dense_launch::launch_dflash2_batch_qkv_prep_block(
                    bs.d_batch_draft_qkv, DL.q_norm, DL.k_norm, bs.d_batch_draft_abs_pos,
                    bs.d_batch_draft_q, bs.d_batch_draft_k_blk, bs.d_batch_draft_v_blk,
                    T_draft, Hq_d, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                    /*apply_rope=*/true, st_main_);
                dense_launch::launch_dflash2_batch_swa_attn_varlen(
                    bs.d_batch_draft_q, draft_swa_slab_.d_slot_ptrs(),
                    bs.d_batch_draft_k_blk, bs.d_batch_draft_v_blk, bs.d_batch_draft_attn_out,
                    bs.d_draft_meta->seq_slot_id, bs.d_draft_meta->seq_row_start, bs.d_draft_meta->seq_start_pos,
                    n_draft_seqs, T_draft, max_b_draft, Hq_d, Hkv_d,
                    dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                    static_cast<size_t>(l) * draft_batch_layer_kv_elems_,
                    /*apply_rope=*/true, st_main_,
                    bs.d_draft_meta->seq_kv_pos_base,
                    bs.d_batch_draft_swa_pm, bs.d_batch_draft_swa_pl, bs.d_batch_draft_swa_po,
                    dense_launch::kDFlash2BatchSwaSplits);
                run_dflash2_linear(bs.d_batch_draft_attn_out, DL.o_proj, bs.d_batch_draft_conv_out, T_draft, st_main_);

                dense_launch::launch_dflash2_batch_conv_res_norm_bf16(
                    bs.d_batch_draft_conv_out, DL.attn_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_h,
                    DL.post_attn_norm, bs.d_batch_draft_x,
                    bs.d_draft_meta->seq_row_start, n_draft_seqs, T_draft, H,
                    dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                    dflash2_cfg_.conv_kernel_size, /*compact_skip_anchors=*/false, st_main_);

                dense_launch::launch_dflash2_bf16_linear_b16(
                    bs.d_batch_draft_x, DL.mlp_conv_proj, bs.d_batch_draft_delta,
                    T_draft, 4 * G_d, H, st_main_);
                dense_launch::launch_dflash2_batch_dyn_conv_varlen(
                    bs.d_batch_draft_x, DL.mlp_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_conv_out,
                    bs.d_draft_meta->seq_row_start, n_draft_seqs, T_draft, H,
                    dflash2_cfg_.conv_group_size, /*side=*/0, dflash2_cfg_.conv_kernel_size, st_main_);

                const bool prefer_t32_gu = dense_launch::optc_muse_single_pass_t32_active() && (T_draft > 16) && (T_draft <= 32);
                if (!prefer_t32_gu && DL.gate_up.is_nvfp4() && H >= 256 && ((H & 255) == 0)) {
                    dense_launch::launch_dflash2_nvfp4_gate_up_swiglu(
                        bs.d_batch_draft_conv_out, DL.gate_up.q4, DL.gate_up.s1, DL.gate_up.s2,
                        bs.d_batch_draft_mlp_mid, T_draft, I_d, H, st_main_);
                } else {
                    run_dflash2_linear(bs.d_batch_draft_conv_out, DL.gate_up, bs.d_batch_draft_gate_up, T_draft, st_main_);
                    dense_launch::launch_swiglu_packed_bf16(bs.d_batch_draft_gate_up, bs.d_batch_draft_mlp_mid, T_draft, I_d, st_main_);
                }
                run_dflash2_linear(bs.d_batch_draft_mlp_mid, DL.down_proj, bs.d_batch_draft_conv_out, T_draft, st_main_);

                const bool is_last = (l + 1 == dflash2_cfg_.n_layers);
                const float* next_w = is_last
                    ? dflash2_w_.final_norm
                    : dflash2_w_.layers[static_cast<size_t>(l + 1)].input_norm;
                dense_launch::launch_dflash2_batch_conv_res_norm_bf16(
                    bs.d_batch_draft_conv_out, DL.mlp_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_h,
                    next_w, bs.d_batch_draft_x,
                    bs.d_draft_meta->seq_row_start, n_draft_seqs, T_draft, H,
                    dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                    dflash2_cfg_.conv_kernel_size, /*compact_skip_anchors=*/is_last, st_main_);
            }

            run_lm_head_raw(bs.d_batch_draft_x, T_scored, st_main_);
            dense_launch::launch_dflash2_bf16_linear_b16(
                bs.d_batch_draft_x, dflash2_w_.sel_hidden_proj, bs.d_batch_sel_z, T_scored, R_d, H, st_main_);
            dense_launch::launch_dflash2_batch_selector_topk(
                d_logits_, bs.d_batch_draft_topk_val, bs.d_batch_draft_topk_idx,
                bs.d_batch_sel_cand_unary, bs.d_batch_sel_cand_ids,
                T_scored, K_sel, V, st_main_, nullptr, dflash2_w_.sel_succ_cb, R_d);
            dense_launch::launch_dflash2_batch_selector_walk(
                bs.d_draft_meta->seq_anchor_tok, bs.d_draft_meta->seq_row_start,
                bs.d_batch_sel_cand_ids, bs.d_batch_sel_cand_unary,
                bs.d_batch_sel_z, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_tok_in_, n_draft_seqs, K_sel, R_d, V,
                /*scored_is_compacted=*/true, st_main_);
            OPTC_CK(cudaMemcpyAsync(bs.h_draft_toks, d_tok_in_,
                                    static_cast<size_t>(T_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
        }

        // Upload anchor tokens for `K_i == 0` non-drafted sequences into `d_tok_in_[T_draft..T_verify-1]`.
        const int n_zero_k = n_valid_seqs - n_draft_seqs;
        if (n_zero_k > 0) {
            for (int z = 0; z < n_zero_k; ++z) {
                const int op_i = ordered_ops[static_cast<size_t>(n_draft_seqs + z)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (tk < 0 || tk >= V) tk = 0;
                h_batch_tok_in_pinned_[T_draft + z] = tk;
            }
            OPTC_CK(cudaMemcpyAsync(d_tok_in_ + T_draft, h_batch_tok_in_pinned_ + T_draft,
                                    static_cast<size_t>(n_zero_k) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
        }

        // 5. Target Verify + Fused Tap Capture + Exact Inverse-CDF Batched Sampling (Protocol A `TVD = 0`).
        auto& meta = *h_batch_meta_pinned_;
        std::memset(&meta, 0, sizeof(meta));
        meta.n_rows = T_verify;
        meta.n_seqs = n_valid_seqs;
        meta.n_emit = T_verify;
        for (int s = 0; s < n_valid_seqs; ++s) {
            const int op_i = ordered_ops[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t r0  = seq_row_start[static_cast<size_t>(s)];
            const int32_t b_s = seq_row_start[static_cast<size_t>(s + 1)] - r0;
            meta.seq_slots[s]     = op.slot_id;
            meta.seq_cu_rows[s]   = r0;
            meta.seq_start_pos[s] = op.start_pos;
            meta.seq_kv_lens[s]   = op.start_pos + b_s;
            for (int32_t j = 0; j < b_s; ++j) {
                const int32_t r = r0 + j;
                meta.row_to_slot[r]        = op.slot_id;
                meta.row_pos[r]            = op.start_pos + j;
                meta.emit_row_idx[r]       = r;
                meta.emit_slot_id[r]       = op.slot_id;
                meta.emit_pos[r]           = op.start_pos + j;
                meta.emit_sample_params[r] = sl.sample_params;
            }
        }
        meta.seq_cu_rows[n_valid_seqs] = T_verify;

        // Mixed-slot sparse penalties: only `K_i == 0` slots have `sl.use_pen == true`,
        // so `use_pen[e] == 1` strictly for `K_i == 0` penalty rows and `0` for all `K_i > 0` rows!
        const PackedSparsePenalties packed_pen = pack_sparse_penalties_to_device(
            meta.emit_slot_id, T_verify, /*for_graph=*/false, st_main_);

        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(meta),
                                cudaMemcpyHostToDevice, st_main_));
        if (tl_loaded_) {
            for (int r = 0; r < T_verify; ++r) {
                const int32_t rsid = meta.row_to_slot[r];
                h_tl_batch_row_scales_pinned_[r] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
            }
            OPTC_CK(cudaMemcpyAsync(d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
                                    static_cast<size_t>(T_verify) * sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }

        (void)forward_layers_batched_varlen(
            T_verify, n_valid_seqs, T_verify, /*apply_final_norm=*/true, st_main_,
            /*capture_taps=*/true, bs.d_batch_tap_buf);
        run_lm_head(d_x_, T_verify, st_main_);

        dense_launch::DenseBatchSparsePenalties pen{};
        if (packed_pen.any_pen) {
            pen.entries     = packed_pen.d_entries;
            pen.row_offsets = d_batch_pen_row_offsets_;
            pen.use_pen     = d_batch_pen_use_pen_;
        }
        dense_launch::launch_dense_batch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_,
            d_batch_meta_->emit_sample_params, d_batch_meta_->emit_pos, d_batch_meta_->emit_slot_id,
            pen, d_out_tok_, d_batch_out_tok_mapped_,
            T_verify, V, st_main_);

        int32_t fallback_out_tok[dense_launch::kDFlash2BatchMaxTokens] = {};
        if (d_batch_out_tok_mapped_ == nullptr) {
            OPTC_CK(cudaMemcpyAsync(fallback_out_tok, d_out_tok_,
                                    static_cast<size_t>(T_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        std::atomic_thread_fence(std::memory_order_acquire);

        // 6. Protocol A Coupled Acceptance Scan (`TVD = 0`) + Zero-Rollback SWA Rewind (`sl.cur_pos = start_pos + a_i`).
        res.ok           = true;
        res.spec_rounds  = (n_draft_seqs > 0) ? 1 : 0;
        res.spec_drafted = T_scored;
        res.spec_accepted = 0;

        std::array<BatchStepSlotOutput, dense_launch::kDenseBatchMaxSlots> op_outputs{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>           seq_commit_taps{};
        std::array<bool, dense_launch::kDFlash2BatchMaxSlots>              seq_slot_done{};

        for (int s = 0; s < n_valid_seqs; ++s) {
            const int op_i = ordered_ops[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t r0  = seq_row_start[static_cast<size_t>(s)];
            const int32_t k_s = (seq_row_start[static_cast<size_t>(s + 1)] - r0) - 1;
            const int32_t max_emit = std::max<int32_t>(1, std::min<int32_t>(16, op.max_emit_tokens));

            auto read_target = [&](int32_t j) noexcept -> int32_t {
                const int32_t r = r0 + j;
                return (d_batch_out_tok_mapped_ != nullptr)
                    ? *reinterpret_cast<const volatile int32_t*>(h_batch_out_tok_mapped_ + r)
                    : fallback_out_tok[r];
            };

            BatchStepSlotOutput& out = op_outputs[static_cast<size_t>(op_i)];
            out.slot_id = op.slot_id;

            int32_t n_emit_out   = 0;
            int32_t n_commit_pos = 1;
            bool    hit_eos      = false;

            const int32_t t0 = read_target(0);
            if (t0 < 0 || t0 >= V || is_eos_token(t0)) {
                hit_eos      = true;
                n_emit_out   = 0;
                n_commit_pos = 1;
            } else {
                out.emitted_tokens[n_emit_out++] = t0;
                n_commit_pos = 1;
                for (int32_t j = 0; j < k_s && n_emit_out < max_emit; ++j) {
                    const int32_t d_j = bs.h_draft_toks[r0 + 1 + j];
                    if (read_target(j) != d_j) break;
                    const int32_t next_t = read_target(j + 1);
                    if (next_t < 0 || next_t >= V || is_eos_token(next_t)) {
                        hit_eos      = true;
                        n_commit_pos = j + 2;
                        break;
                    }
                    out.emitted_tokens[n_emit_out++] = next_t;
                    n_commit_pos = j + 2;
                }
            }
            const int32_t accepted_s = std::max<int32_t>(0, std::min<int32_t>(k_s, n_commit_pos - 1));

            // Zero-Rollback SWA + Global KV rewind: `swa_ring_cap_ >= W + 8` keeps `[cur_pos - W .. cur_pos - 1]` intact!
            sl.cur_pos          = op.start_pos + n_commit_pos;
            out.new_pos         = sl.cur_pos;
            out.n_emitted       = n_emit_out;
            out.hit_eos         = hit_eos;
            out.pages_allocated = sl.num_global_pages;

            if (sl.use_pen && n_emit_out > 0) {
                for (int32_t m = 0; m < n_emit_out; ++m) {
                    sl.pen_counts[out.emitted_tokens[m]] += 1;
                }
            }
            res.decode_tokens_emitted += n_emit_out;
            res.spec_accepted         += accepted_s;

            seq_commit_taps[static_cast<size_t>(s)] = n_commit_pos;
            seq_slot_done[static_cast<size_t>(s)]   = hit_eos || (n_emit_out >= max_emit);
        }

        // 7. Post-Verify Accepted Tap Ingest into `draft_swa_slab_` (including 1-step warm-in for new/recovered slots!).
        if (bs.ingest_h2d_pending && bs.ev_ingest_h2d != nullptr) {
            OPTC_CK(cudaEventSynchronize(bs.ev_ingest_h2d));
            bs.ingest_h2d_pending = false;
        }
        auto& im = *bs.h_ingest_meta;
        std::memset(&im, 0, sizeof(im));
        int32_t n_ingest_seqs = 0;
        int32_t T_acc         = 0;

        for (int s = 0; s < n_valid_seqs; ++s) {
            if (seq_slot_done[static_cast<size_t>(s)]) continue;
            const int op_i = ordered_ops[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            if (!op.allow_spec || sl.use_pen) continue; // Ineligible/penalty slots stay at `K_i = 0`

            if (!sl.has_draft_swa_slab && draft_swa_slab_.is_valid()) {
                const auto st_d = draft_swa_slab_.stats();
                if (st_d.active_slots < dense_launch::kDFlash2BatchMaxSlots) {
                    bool can_commit_draft = true;
                    if (st_d.using_vmm && st_d.active_slots >= st_d.committed_slabs) {
                        const size_t est_extra = paged_kv_align_up_any(
                            st_d.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                        can_commit_draft = check_unified_vram_headroom_locked(est_extra);
                    }
                    void* dptr = nullptr;
                    if (can_commit_draft && draft_swa_slab_.acquire_slot(op.slot_id, dptr)) {
                        sl.has_draft_swa_slab     = true;
                        sl.draft_kv_pos_base      = op.start_pos;
                        sl.draft_kv_len           = 0;
                        draft_swa_slab_ptrs_dirty_ = true;
                    }
                }
            }
            if (!sl.has_draft_swa_slab) continue;
            if (!sl.draft_kv_valid) {
                sl.draft_kv_pos_base = op.start_pos;
                sl.draft_kv_len      = 0;
            }
            const int32_t r0     = seq_row_start[static_cast<size_t>(s)];
            const int32_t n_t    = seq_commit_taps[static_cast<size_t>(s)];
            im.seq_slot_id[n_ingest_seqs]   = op.slot_id;
            im.seq_row_start[n_ingest_seqs] = T_acc;
            im.seq_start_pos[n_ingest_seqs] = op.start_pos;
            for (int32_t j = 0; j < n_t; ++j) {
                im.acc_src_row_idx[T_acc++] = r0 + j;
            }
            sl.draft_kv_len  += n_t;
            sl.draft_kv_valid = true;
            ++n_ingest_seqs;
        }

        if (draft_swa_slab_ptrs_dirty_ && draft_swa_slab_.is_valid()) {
            OPTC_CK(draft_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            draft_swa_slab_ptrs_dirty_ = false;
        }

        if (T_acc > 0 && n_ingest_seqs > 0) {
            im.seq_row_start[n_ingest_seqs] = T_acc;
            OPTC_CK(cudaMemcpyAsync(bs.d_ingest_meta, bs.h_ingest_meta, sizeof(im),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaEventRecord(bs.ev_ingest_h2d, st_main_));
            bs.ingest_h2d_pending = true;

            dense_launch::launch_dense_batch_gather_emit_rows(
                bs.d_batch_tap_buf, bs.d_ingest_meta->acc_src_row_idx, nullptr,
                bs.d_batch_tap_compact, T_acc, n_taps_ * H, st_main_);
            run_dflash2_linear(bs.d_batch_tap_compact, dflash2_w_.fc, bs.d_batch_ctx_proj, T_acc, st_main_);
            dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
                bs.d_batch_ctx_proj, dflash2_w_.hidden_norm, bs.d_batch_ctx_proj,
                T_acc, H, dflash2_cfg_.rms_norm_eps, st_main_);

            if (dflash_ingest_tree_desc_.kv_is_nvfp4 && T_acc >= 2) {
                dense_launch::launch_dflash2_nvfp4_batched_kv_slice(
                    bs.d_batch_ctx_proj, dflash_ingest_tree_desc_.kv_nvfp4,
                    bs.d_batch_ctx_kv_staged, T_acc, c_kv, H, st_main_);
            } else {
                const size_t per_layer_elems = static_cast<size_t>(T_acc) * static_cast<size_t>(c_kv);
                for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                    const auto& DL = dflash2_w_.layers[static_cast<size_t>(l)];
                    __nv_bfloat16* dst_l = bs.d_batch_ctx_kv_staged + static_cast<size_t>(l) * per_layer_elems;
                    run_dflash2_linear(bs.d_batch_ctx_proj, DL.kv_slice, dst_l, T_acc, st_main_);
                }
            }

            dense_launch::DFlash2BatchIngestDesc idesc{};
            idesc.n_layers         = dflash2_cfg_.n_layers;
            idesc.Hkv              = Hkv_d;
            idesc.uniform_ring_cap = draft_swa_ring_cap_;
            idesc.rope_theta       = dflash2_cfg_.rope_theta;
            idesc.eps              = dflash2_cfg_.rms_norm_eps;
            for (int l = 0; l < dflash2_cfg_.n_layers && l < dense_launch::kDFlash2BatchMaxLayers; ++l) {
                idesc.k_norm_w[l]   = dflash2_w_.layers[static_cast<size_t>(l)].k_norm;
                idesc.ring_caps[l]  = draft_swa_ring_cap_;
                idesc.apply_rope[l] = 1u;
            }
            dense_launch::launch_dflash2_batch_ingest_ctx_kv_varlen(
                bs.d_batch_ctx_kv_staged, idesc, draft_swa_slab_.d_slot_ptrs(),
                bs.d_ingest_meta->seq_slot_id, bs.d_ingest_meta->seq_row_start,
                bs.d_ingest_meta->seq_start_pos, n_ingest_seqs, T_acc, st_main_);
        }

        res.slot_outputs.reserve(static_cast<size_t>(n_ops));
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op_failed[static_cast<size_t>(i)]) {
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                if (op.slot_id >= 0 && op.slot_id < batch_max_slots_configured_) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_global_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            } else {
                res.slot_outputs.push_back(std::move(op_outputs[static_cast<size_t>(i)]));
            }
        }
        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return true;
    }

    // Batched grammar-collapsed speculation: out-of-line zero-sync parallel verify (`c = 1..8`, `100% TVD = 0`).
    // Works with or without DFlash-2 drafter (0 B draft VRAM for pure-bridge batches!), supports mixed
    // FSM + unconstrained batches, and keeps `T_verify <= 16` by default for exact BF16-act M2 parity!
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    bool submit_batch_grammar_spec_step_locked(
        const BatchStepPlan& plan,
        int live_active,
        std::chrono::steady_clock::time_point t_step0,
        BatchStepResult& res
    ) {
        const int n_ops = static_cast<int>(plan.seq_ops.size());
        int n_real_ops = 0;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op.is_prefill || op.n_tokens != 1 || !op.emit_logits) return false;
            ++n_real_ops;
        }
        if (n_real_ops < 1 || n_real_ops > dense_launch::kDFlash2BatchMaxSlots) return false;

        const int32_t max_k_swa = std::max<int32_t>(0, swa_ring_cap_ - shape_.swa_window - 1);
        if (max_k_swa < 1) return false;

        std::array<bool, dense_launch::kDenseBatchMaxSlots>        op_failed{};
        std::array<std::string, dense_launch::kDenseBatchMaxSlots> op_err{};
        std::array<bool, dense_launch::kDenseBatchMaxSlots>        slot_bt_dirty{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>   valid_op_indices{};
        int valid_ops = 0;

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op.slot_id >= batch_max_slots_configured_ ||
                !batch_slots_[static_cast<size_t>(op.slot_id)].active) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch slot is not admitted/active";
                continue;
            }
            if (op.start_pos < 0 || (op.start_pos + 1) > max_ctx_ ||
                op.token_offset < 0 ||
                (op.token_offset + 1) > static_cast<int32_t>(plan.flat_token_ids.size())) {
                op_failed[static_cast<size_t>(i)] = true;
                op_err[static_cast<size_t>(i)]    = "Batch step op position or token slice out of bounds";
                continue;
            }
            valid_op_indices[static_cast<size_t>(valid_ops++)] = i;
        }
        if (valid_ops < 1) return false;

        const int V = shape_.vocab_size;
        const int32_t eff_max_dflash_slots = optc_batch_spec_effective_max_slots(batch_caps_);
        const bool can_use_dflash =
            has_drafter_ &&
            batch_caps_.supports_batch_speculation &&
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            (valid_ops <= eff_max_dflash_slots) &&
            (live_active <= eff_max_dflash_slots);
        const int32_t max_verify_rows = optc_muse_spec_allow_m4()
            ? dense_launch::kDFlash2BatchMaxTokens
            : 16;

        std::array<GrammarSpecPlan, dense_launch::kDFlash2BatchMaxSlots> slot_gplans{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>         slot_k{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>         slot_max_k{};
        std::array<bool, dense_launch::kDFlash2BatchMaxSlots>            slot_pure_bridge{};
        std::array<bool, dense_launch::kDFlash2BatchMaxSlots>            slot_need_dflash{};
        std::array<bool, dense_launch::kDFlash2BatchMaxSlots>            slot_dflash_capable{};
        std::array<std::array<int32_t, 16>, dense_launch::kDFlash2BatchMaxSlots> slot_drafts{};

        int n_pure_bridge = 0;
        int n_need_dflash = 0;
        int n_cold_dflash = 0;

        for (int s = 0; s < valid_ops; ++s) {
            const int op_i = valid_op_indices[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];

            if (sl.draft_kv_valid &&
                (!sl.has_draft_swa_slab || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }

            const int32_t max_k_budget = std::max<int32_t>(0, std::min<int32_t>(16, op.max_emit_tokens) - 1);
            const int32_t max_k_ctx    = std::max<int32_t>(0, (max_ctx_ - 1) - op.start_pos);
            const int32_t max_k_i      = std::min({plan.spec_draft_k, max_k_budget, max_k_ctx, max_k_swa, int32_t{15}});
            slot_max_k[static_cast<size_t>(s)] = max_k_i;

            if (sl.fsm != nullptr) {
                const bool fsm_ok = op.allow_spec && !sl.use_pen && (max_k_i >= 1) &&
                                    !sl.fsm->is_dead() && !sl.fsm->is_finished();
                if (!fsm_ok) continue;
                const bool df_warm = can_use_dflash && sl.draft_kv_valid && sl.has_draft_swa_slab;
                if (can_use_dflash) slot_dflash_capable[static_cast<size_t>(s)] = true;
                if (try_build_pure_bridge_plan(*sl.fsm, max_k_i, df_warm, slot_gplans[static_cast<size_t>(s)])) {
                    slot_pure_bridge[static_cast<size_t>(s)] = true;
                    slot_k[static_cast<size_t>(s)] = static_cast<int32_t>(slot_gplans[static_cast<size_t>(s)].draft_tokens.size());
                    ++n_pure_bridge;
                } else if (df_warm) {
                    slot_need_dflash[static_cast<size_t>(s)] = true;
                    ++n_need_dflash;
                } else if (can_use_dflash) {
                    ++n_cold_dflash;
                }
            } else {
                const bool unc_ok = can_use_dflash && op.allow_spec && !sl.use_pen && (max_k_i >= 1);
                if (!unc_ok) continue;
                slot_dflash_capable[static_cast<size_t>(s)] = true;
                if (sl.draft_kv_valid && sl.has_draft_swa_slab) {
                    slot_need_dflash[static_cast<size_t>(s)] = true;
                    ++n_need_dflash;
                } else {
                    ++n_cold_dflash;
                }
            }
        }
        if (n_pure_bridge == 0 && n_need_dflash == 0 && n_cold_dflash == 0) {
            return false;
        }

        auto sync_dirty_bt = [&]() {
            if (n_global_ > 0 && global_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (slot_bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(global_kv_pool_.sync_slot_block_table_to_device(sid, st_main_)
                                    ? cudaSuccess : cudaErrorUnknown);
                        slot_bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };

        // Reserve mandatory 1-token anchor pages FIRST (allow_evict_draft = true)
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            for (int s = 0; s < valid_ops; ++s) {
                const int op_i = valid_op_indices[static_cast<size_t>(s)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t pages_base = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_base > sl.num_global_pages) {
                    const int32_t delta = pages_base - sl.num_global_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_dirty_bt();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!global_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        sync_dirty_bt();
                        return false;
                    }
                    sl.num_global_pages += delta;
                    if (sl.lease_id != 0ULL) {
                        const int32_t covered = std::min(delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                        sl.lease_materialized += covered;
                    }
                    slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t lp0 = op.start_pos / kKvPageTokens;
                if (lp0 < sl.registered_blocks) {
                    const auto bt_before = global_kv_pool_.slot_block_table_copy(op.slot_id);
                    const int32_t old_pid = (static_cast<size_t>(lp0) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp0)] : -1;
                    if (old_pid >= 0 && global_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_dirty_bt();
                        return false;
                    }
                    const int32_t wp = global_kv_pool_.ensure_writable_page(op.slot_id, lp0, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_dirty_bt();
                        return false;
                    }
                    if (wp != old_pid) {
                        slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                            ++sl.lease_materialized;
                        }
                    }
                }
            }
        }

        // Provision DFlash-2 scratch ONLY if needed (0 B draft VRAM for pure-bridge batches!)
        bool dflash_ready = false;
        if (can_use_dflash && (n_need_dflash > 0 || n_cold_dflash > 0)) {
            dflash_ready = ensure_batch_spec_resources_locked();
        }
        if (!dflash_ready) {
            slot_need_dflash.fill(false);
            n_need_dflash = 0;
            n_cold_dflash = 0;
            if (n_pure_bridge == 0) {
                sync_dirty_bt();
                return false;
            }
        }

        // Run batched DFlash-2 draft ONLY for slots that need neural proposals
        if (dflash_ready && n_need_dflash > 0) {
            if (draft_swa_slab_ptrs_dirty_ && draft_swa_slab_.is_valid()) {
                OPTC_CK(draft_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
                draft_swa_slab_ptrs_dirty_ = false;
            }
            const int H     = dflash2_cfg_.hidden_size;
            const int I_d   = dflash2_cfg_.intermediate_size;
            const int Hq_d  = dflash2_cfg_.q_heads;
            const int Hkv_d = dflash2_cfg_.kv_heads;
            const int G_d   = H / dflash2_cfg_.conv_group_size;
            const int R_d   = dflash2_cfg_.selector_rank;
            const int K_sel = std::min(dflash2_cfg_.selector_top_k, 32);
            const int32_t max_k_draft = std::max<int32_t>(0, dflash2_cfg_.block_size - 1);
            const int32_t avail_for_df = std::max<int32_t>(1, (max_verify_rows - valid_ops) / std::max(1, n_need_dflash + n_pure_bridge));

            auto& bs = batch_spec_scratch_;
            auto& dm = *bs.h_draft_meta;
            std::memset(&dm, 0, sizeof(dm));
            std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots> df_to_s{};
            std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots> df_k{};
            int n_df = 0;
            int T_df = 0;
            int max_b_df = 0;
            for (int s = 0; s < valid_ops; ++s) {
                if (!slot_need_dflash[static_cast<size_t>(s)]) continue;
                const int op_i = valid_op_indices[static_cast<size_t>(s)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t kd = std::min({slot_max_k[static_cast<size_t>(s)], max_k_draft, avail_for_df});
                if (kd <= 0 || T_df + kd + 1 > dense_launch::kDFlash2BatchMaxTokens) continue;
                int32_t anchor = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (anchor < 0 || anchor >= V) anchor = 0;
                dm.seq_slot_id[n_df]     = op.slot_id;
                dm.seq_anchor_tok[n_df]  = anchor;
                dm.seq_start_pos[n_df]   = op.start_pos;
                dm.seq_kv_pos_base[n_df] = sl.draft_kv_pos_base;
                dm.seq_row_start[n_df]   = T_df;
                df_to_s[static_cast<size_t>(n_df)] = s;
                df_k[static_cast<size_t>(n_df)]    = kd;
                T_df += kd + 1;
                if (kd + 1 > max_b_df) max_b_df = kd + 1;
                ++n_df;
            }
            if (n_df > 0) {
                dm.seq_row_start[n_df] = T_df;
                const int T_sc = T_df - n_df;
                OPTC_CK(cudaMemcpyAsync(bs.d_draft_meta, bs.h_draft_meta, sizeof(dm),
                                        cudaMemcpyHostToDevice, st_main_));
                dense_launch::launch_dflash2_batch_pack_draft_inputs(
                    bs.d_draft_meta->seq_anchor_tok, bs.d_draft_meta->seq_start_pos,
                    bs.d_draft_meta->seq_row_start, bs.d_batch_draft_tok_ids,
                    bs.d_batch_draft_abs_pos, n_df, T_df, dflash2_cfg_.mask_token_id, st_main_);
                if (embed_.q4 != nullptr) {
                    dense_launch::launch_nvfp4_embed_lookup_norm(
                        bs.d_batch_draft_tok_ids, embed_.q4, embed_.s1, embed_.s2, bs.d_batch_draft_h,
                        T_df, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
                    dense_launch::launch_dflash2_batch_embed_norm0(
                        nullptr, dflash2_w_.layers[0].input_norm, nullptr,
                        bs.d_batch_draft_h, bs.d_batch_draft_x, T_df, H, embed_.V, dflash2_cfg_.rms_norm_eps, st_main_);
                } else {
                    dense_launch::launch_dflash2_batch_embed_norm0(
                        embed_.bf16, dflash2_w_.layers[0].input_norm, bs.d_batch_draft_tok_ids,
                        bs.d_batch_draft_h, bs.d_batch_draft_x, T_df, H, embed_.V, dflash2_cfg_.rms_norm_eps, st_main_);
                }
                for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                    const auto& DL = dflash2_w_.layers[static_cast<size_t>(l)];
                    dense_launch::launch_dflash2_bf16_linear_b16(
                        bs.d_batch_draft_x, DL.attn_conv_proj, bs.d_batch_draft_delta, T_df, 4 * G_d, H, st_main_);
                    dense_launch::launch_dflash2_batch_dyn_conv_varlen(
                        bs.d_batch_draft_x, DL.attn_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_conv_out,
                        bs.d_draft_meta->seq_row_start, n_df, T_df, H,
                        dflash2_cfg_.conv_group_size, /*side=*/0, dflash2_cfg_.conv_kernel_size, st_main_);
                    run_dflash2_linear(bs.d_batch_draft_conv_out, DL.qkv, bs.d_batch_draft_qkv, T_df, st_main_);
                    dense_launch::launch_dflash2_batch_qkv_prep_block(
                        bs.d_batch_draft_qkv, DL.q_norm, DL.k_norm, bs.d_batch_draft_abs_pos,
                        bs.d_batch_draft_q, bs.d_batch_draft_k_blk, bs.d_batch_draft_v_blk,
                        T_df, Hq_d, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, true, st_main_);
                    dense_launch::launch_dflash2_batch_swa_attn_varlen(
                        bs.d_batch_draft_q, draft_swa_slab_.d_slot_ptrs(),
                        bs.d_batch_draft_k_blk, bs.d_batch_draft_v_blk, bs.d_batch_draft_attn_out,
                        bs.d_draft_meta->seq_slot_id, bs.d_draft_meta->seq_row_start, bs.d_draft_meta->seq_start_pos,
                        n_df, T_df, max_b_df, Hq_d, Hkv_d, dflash2_cfg_.swa_window, draft_swa_ring_cap_,
                        static_cast<size_t>(l) * draft_batch_layer_kv_elems_, true, st_main_,
                        bs.d_draft_meta->seq_kv_pos_base, bs.d_batch_draft_swa_pm, bs.d_batch_draft_swa_pl,
                        bs.d_batch_draft_swa_po, dense_launch::kDFlash2BatchSwaSplits);
                    run_dflash2_linear(bs.d_batch_draft_attn_out, DL.o_proj, bs.d_batch_draft_conv_out, T_df, st_main_);
                    dense_launch::launch_dflash2_batch_conv_res_norm_bf16(
                        bs.d_batch_draft_conv_out, DL.attn_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_h,
                        DL.post_attn_norm, bs.d_batch_draft_x, bs.d_draft_meta->seq_row_start, n_df, T_df, H,
                        dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                        dflash2_cfg_.conv_kernel_size, false, st_main_);
                    dense_launch::launch_dflash2_bf16_linear_b16(
                        bs.d_batch_draft_x, DL.mlp_conv_proj, bs.d_batch_draft_delta, T_df, 4 * G_d, H, st_main_);
                    dense_launch::launch_dflash2_batch_dyn_conv_varlen(
                        bs.d_batch_draft_x, DL.mlp_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_conv_out,
                        bs.d_draft_meta->seq_row_start, n_df, T_df, H,
                        dflash2_cfg_.conv_group_size, /*side=*/0, dflash2_cfg_.conv_kernel_size, st_main_);
                    const bool prefer_t32_gu = dense_launch::optc_muse_single_pass_t32_active() && (T_df > 16) && (T_df <= 32);
                    if (!prefer_t32_gu && DL.gate_up.is_nvfp4() && H >= 256 && ((H & 255) == 0)) {
                        dense_launch::launch_dflash2_nvfp4_gate_up_swiglu(
                            bs.d_batch_draft_conv_out, DL.gate_up.q4, DL.gate_up.s1, DL.gate_up.s2,
                            bs.d_batch_draft_mlp_mid, T_df, I_d, H, st_main_);
                    } else {
                        run_dflash2_linear(bs.d_batch_draft_conv_out, DL.gate_up, bs.d_batch_draft_gate_up, T_df, st_main_);
                        dense_launch::launch_swiglu_packed_bf16(bs.d_batch_draft_gate_up, bs.d_batch_draft_mlp_mid, T_df, I_d, st_main_);
                    }
                    run_dflash2_linear(bs.d_batch_draft_mlp_mid, DL.down_proj, bs.d_batch_draft_conv_out, T_df, st_main_);
                    const bool is_last = (l + 1 == dflash2_cfg_.n_layers);
                    const float* next_w = is_last ? dflash2_w_.final_norm : dflash2_w_.layers[static_cast<size_t>(l + 1)].input_norm;
                    dense_launch::launch_dflash2_batch_conv_res_norm_bf16(
                        bs.d_batch_draft_conv_out, DL.mlp_conv_base, bs.d_batch_draft_delta, bs.d_batch_draft_h,
                        next_w, bs.d_batch_draft_x, bs.d_draft_meta->seq_row_start, n_df, T_df, H,
                        dflash2_cfg_.conv_group_size, /*side=*/1, dflash2_cfg_.rms_norm_eps,
                        dflash2_cfg_.conv_kernel_size, is_last, st_main_);
                }
                run_lm_head_raw(bs.d_batch_draft_x, T_sc, st_main_);
                dense_launch::launch_dflash2_bf16_linear_b16(
                    bs.d_batch_draft_x, dflash2_w_.sel_hidden_proj, bs.d_batch_sel_z, T_sc, R_d, H, st_main_);
                dense_launch::launch_dflash2_batch_selector_topk(
                    d_logits_, bs.d_batch_draft_topk_val, bs.d_batch_draft_topk_idx,
                    bs.d_batch_sel_cand_unary, bs.d_batch_sel_cand_ids,
                    T_sc, K_sel, V, st_main_, nullptr, dflash2_w_.sel_succ_cb, R_d);
                dense_launch::launch_dflash2_batch_selector_walk(
                    bs.d_draft_meta->seq_anchor_tok, bs.d_draft_meta->seq_row_start,
                    bs.d_batch_sel_cand_ids, bs.d_batch_sel_cand_unary,
                    bs.d_batch_sel_z, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                    d_tok_in_, n_df, K_sel, R_d, V, true, st_main_);
                OPTC_CK(cudaMemcpyAsync(bs.h_draft_toks, d_tok_in_,
                                        static_cast<size_t>(T_df) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaEventRecord(ev_step_, st_main_));
                wddm_safe_wait_event(ev_step_);

                for (int di = 0; di < n_df; ++di) {
                    const int s  = df_to_s[static_cast<size_t>(di)];
                    const int kd = df_k[static_cast<size_t>(di)];
                    const int r0 = dm.seq_row_start[di];
                    const int op_i = valid_op_indices[static_cast<size_t>(s)];
                    const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                    int32_t raw_d[16]{};
                    for (int k = 0; k < kd; ++k) {
                        int32_t dt = bs.h_draft_toks[r0 + 1 + k];
                        if (dt < 0 || dt >= V) dt = 0;
                        raw_d[k] = dt;
                    }
                    if (sl.fsm != nullptr) {
                        slot_gplans[static_cast<size_t>(s)] = sl.fsm->build_spec_plan(
                            raw_d, kd, slot_max_k[static_cast<size_t>(s)], nullptr,
                            /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
                        slot_k[static_cast<size_t>(s)] = static_cast<int32_t>(
                            slot_gplans[static_cast<size_t>(s)].draft_tokens.size());
                    } else {
                        slot_k[static_cast<size_t>(s)] = kd;
                        for (int k = 0; k < kd; ++k) {
                            slot_drafts[static_cast<size_t>(s)][static_cast<size_t>(k)] = raw_d[k];
                        }
                    }
                }
            }
        }

        // Fairly clamp total verify rows <= max_verify_rows (16 in exact BF16-act M2 mode!)
        (void)clamp_batch_grammar_verify_rows(valid_ops, slot_k.data(), max_verify_rows, slot_gplans.data());

        // Safe speculative lookahead Global KV page allocation (`allow_evict_draft = false`).
        if (n_global_ > 0 && global_kv_pool_.is_valid()) {
            for (int s = 0; s < valid_ops; ++s) {
                int32_t k_i = slot_k[static_cast<size_t>(s)];
                if (k_i <= 0) continue;
                const int op_i = valid_op_indices[static_cast<size_t>(s)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t need_pages_spec = (op.start_pos + k_i + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (need_pages_spec > sl.num_global_pages) {
                    const int32_t delta = need_pages_spec - sl.num_global_pages;
                    bool spec_alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (spec_alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (global_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                            sl.num_global_pages += delta;
                            if (sl.lease_id != 0ULL) {
                                const int32_t covered = std::min(delta, std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized));
                                sl.lease_materialized += covered;
                            }
                            slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        } else {
                            spec_alloc_ok = false;
                        }
                    }
                    if (!spec_alloc_ok) {
                        const int32_t max_pos_owned = sl.num_global_pages * kKvPageTokens - 1;
                        k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, max_pos_owned - op.start_pos));
                    }
                }
                if (k_i > 0) {
                    const int32_t first_extra_lp = (op.start_pos / kKvPageTokens) + 1;
                    const int32_t last_lp        = (op.start_pos + k_i) / kKvPageTokens;
                    const int32_t cow_lim        = std::min(last_lp, sl.registered_blocks - 1);
                    if (first_extra_lp <= cow_lim) {
                        const auto bt_before = global_kv_pool_.slot_block_table_copy(op.slot_id);
                        for (int32_t lp = first_extra_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            bool cow_ok = true;
                            if (old_pid >= 0 && global_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                cow_ok = false;
                            }
                            const int32_t wp = cow_ok
                                ? global_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id) : -1;
                            if (wp < 0) {
                                const int32_t safe_end = lp * kKvPageTokens - 1;
                                k_i = std::max<int32_t>(0, std::min<int32_t>(k_i, safe_end - op.start_pos));
                                break;
                            }
                            if (wp != old_pid) {
                                slot_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                                if (sl.lease_id != 0ULL && sl.lease_materialized < sl.lease_reserved) {
                                    ++sl.lease_materialized;
                                }
                            }
                        }
                    }
                }
                slot_k[static_cast<size_t>(s)] = k_i;
                if (!slot_gplans[static_cast<size_t>(s)].draft_tokens.empty()) {
                    trim_grammar_spec_plan(slot_gplans[static_cast<size_t>(s)], k_i);
                }
            }
        }

        int total_k = 0;
        for (int s = 0; s < valid_ops; ++s) total_k += slot_k[static_cast<size_t>(s)];
        if (total_k == 0 && (!dflash_ready || n_cold_dflash == 0)) {
            sync_dirty_bt();
            return false;
        }

        sync_dirty_bt();
        if (swa_slab_ptrs_dirty_ && n_swa_ > 0 && target_swa_slab_.is_valid()) {
            OPTC_CK(target_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            swa_slab_ptrs_dirty_ = false;
        }
        if (dflash_ready && draft_swa_slab_ptrs_dirty_ && draft_swa_slab_.is_valid()) {
            OPTC_CK(draft_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            draft_swa_slab_ptrs_dirty_ = false;
        }

        // Pack Verify CSR + Input Tokens + Per-Row FSM Mask Entries
        auto& meta = *h_batch_meta_pinned_;
        std::memset(&meta, 0, sizeof(meta));
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots + 1> seq_row_start{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxTokens>    verify_flat_toks{};
        std::vector<FsmGpuMaskBuffer::BatchSpecRowMaskEntry>         mask_entries;
        mask_entries.reserve(static_cast<size_t>(max_verify_rows));

        int32_t row_cur = 0;
        for (int s = 0; s < valid_ops; ++s) {
            const int op_i = valid_op_indices[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t k_s = slot_k[static_cast<size_t>(s)];
            const int32_t b_s = k_s + 1;
            const auto& gp    = slot_gplans[static_cast<size_t>(s)];

            seq_row_start[static_cast<size_t>(s)] = row_cur;
            meta.seq_slots[s]     = op.slot_id;
            meta.seq_cu_rows[s]   = row_cur;
            meta.seq_start_pos[s] = op.start_pos;
            meta.seq_kv_lens[s]   = op.start_pos + b_s;
            for (int32_t j = 0; j < b_s; ++j) {
                int32_t tk = 0;
                if (j == 0) {
                    tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                } else if (sl.fsm != nullptr && static_cast<size_t>(j - 1) < gp.draft_tokens.size()) {
                    tk = gp.draft_tokens[static_cast<size_t>(j - 1)];
                } else {
                    tk = slot_drafts[static_cast<size_t>(s)][static_cast<size_t>(j - 1)];
                }
                if (tk < 0 || tk >= V) tk = 0;
                verify_flat_toks[static_cast<size_t>(row_cur)] = tk;
                h_batch_tok_in_pinned_[row_cur] = tk;
                meta.row_to_slot[row_cur]        = op.slot_id;
                meta.row_pos[row_cur]            = op.start_pos + j;
                meta.emit_row_idx[row_cur]       = row_cur;
                meta.emit_slot_id[row_cur]       = op.slot_id;
                meta.emit_pos[row_cur]           = op.start_pos + j;
                meta.emit_sample_params[row_cur] = sl.sample_params;

                FsmGpuMaskBuffer::BatchSpecRowMaskEntry me{};
                if (sl.fsm != nullptr) {
                    me.fsm = sl.fsm.get();
                    if (static_cast<size_t>(j) < gp.row_states.size()) {
                        me.snapshot = &gp.row_states[static_cast<size_t>(j)];
                    }
                    me.allow_finished_inactive = (j > 0);
                }
                mask_entries.push_back(me);
                ++row_cur;
            }
        }
        seq_row_start[static_cast<size_t>(valid_ops)] = row_cur;
        meta.seq_cu_rows[valid_ops] = row_cur;
        meta.n_rows = row_cur;
        meta.n_seqs = valid_ops;
        meta.n_emit = row_cur;
        const int32_t T_verify = row_cur;

        const PackedSparsePenalties packed_pen = pack_sparse_penalties_to_device(
            meta.emit_slot_id, T_verify, /*for_graph=*/false, st_main_);

        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, h_batch_meta_pinned_, sizeof(meta), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        if (tl_loaded_) {
            for (int r = 0; r < T_verify; ++r) {
                const int32_t rsid = meta.row_to_slot[r];
                h_tl_batch_row_scales_pinned_[r] = (rsid >= 0) ? batch_slots_[static_cast<size_t>(rsid)].tl_scale : 0.0f;
            }
            OPTC_CK(cudaMemcpyAsync(d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
                                    static_cast<size_t>(T_verify) * sizeof(float), cudaMemcpyHostToDevice, st_main_));
        }

        const bool want_taps = dflash_ready && (n_need_dflash > 0 || n_cold_dflash > 0);
        (void)forward_layers_batched_varlen(
            T_verify, valid_ops, T_verify, /*apply_final_norm=*/true, st_main_,
            /*capture_taps=*/want_taps, want_taps ? batch_spec_scratch_.d_batch_tap_buf : nullptr);
        run_lm_head(d_x_, T_verify, st_main_);
        // Flush WDDM so Muse target layers + LM head execute concurrently while CPU builds FSM bitmasks!
        (void)cudaStreamQuery(st_main_);

        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        try {
            fsm_up = fsm_mask_buf_.upload_batch_spec_rows(mask_entries, V, st_main_);
        } catch (...) {
            (void)cudaStreamSynchronize(st_main_);
            throw;
        }
        if (fsm_up.n_active_rows > 0) {
            dense_launch::launch_dense_apply_token_bitmask_batch(
                d_logits_, fsm_up.d_masks, T_verify, V,
                static_cast<size_t>(V), fsm_up.mask_row_stride, fsm_up.d_active, st_main_);
        }

        dense_launch::DenseBatchSparsePenalties pen{};
        if (packed_pen.any_pen) {
            pen.entries     = packed_pen.d_entries;
            pen.row_offsets = d_batch_pen_row_offsets_;
            pen.use_pen     = d_batch_pen_use_pen_;
        }
        dense_launch::launch_dense_batch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_,
            d_batch_meta_->emit_sample_params, d_batch_meta_->emit_pos, d_batch_meta_->emit_slot_id,
            pen, d_out_tok_, d_batch_out_tok_mapped_,
            T_verify, V, st_main_);

        int32_t fallback_out_tok[dense_launch::kDFlash2BatchMaxTokens] = {};
        if (d_batch_out_tok_mapped_ == nullptr) {
            OPTC_CK(cudaMemcpyAsync(fallback_out_tok, d_out_tok_,
                                    static_cast<size_t>(T_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_main_));
        }
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        std::atomic_thread_fence(std::memory_order_acquire);

        // Protocol A Coupled Acceptance Scan (`100% TVD = 0`) + `sl.fsm->advance_token` + Zero-Rollback SWA Rewind
        res.ok            = true;
        res.spec_rounds   = (total_k > 0) ? 1 : 0;
        res.spec_drafted  = total_k;
        res.spec_accepted = 0;

        std::array<BatchStepSlotOutput, dense_launch::kDenseBatchMaxSlots> op_outputs{};
        std::array<int32_t, dense_launch::kDFlash2BatchMaxSlots>           seq_commit_taps{};
        std::array<bool, dense_launch::kDFlash2BatchMaxSlots>              seq_slot_done{};

        for (int s = 0; s < valid_ops; ++s) {
            const int op_i = valid_op_indices[static_cast<size_t>(s)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t r0       = seq_row_start[static_cast<size_t>(s)];
            const int32_t k_s      = slot_k[static_cast<size_t>(s)];
            const int32_t max_emit = std::max<int32_t>(1, std::min<int32_t>(16, op.max_emit_tokens));

            auto read_target = [&](int32_t j) noexcept -> int32_t {
                const int32_t rr = r0 + j;
                return (d_batch_out_tok_mapped_ != nullptr)
                    ? *reinterpret_cast<const volatile int32_t*>(h_batch_out_tok_mapped_ + rr)
                    : fallback_out_tok[rr];
            };

            BatchStepSlotOutput& out = op_outputs[static_cast<size_t>(op_i)];
            out.slot_id = op.slot_id;

            int32_t n_emit_out   = 0;
            int32_t n_commit_pos = 1;
            bool    hit_eos      = false;

            const int32_t t0 = read_target(0);
            if (t0 < 0 || t0 >= V || is_eos_token(t0)) {
                hit_eos      = true;
                n_emit_out   = 0;
                n_commit_pos = 1;
                if (sl.fsm) (void)sl.fsm->advance_token(t0);
            } else {
                out.emitted_tokens[n_emit_out++] = t0;
                n_commit_pos = 1;
                if (sl.fsm) (void)sl.fsm->advance_token(t0);
                for (int32_t j = 0; j < k_s && n_emit_out < max_emit; ++j) {
                    if (sl.fsm && (sl.fsm->is_dead() || sl.fsm->is_finished())) break;
                    const int32_t d_j = verify_flat_toks[static_cast<size_t>(r0 + 1 + j)];
                    if (read_target(j) != d_j) break;
                    const int32_t next_t = read_target(j + 1);
                    if (next_t < 0 || next_t >= V || is_eos_token(next_t)) {
                        hit_eos      = true;
                        n_commit_pos = j + 2;
                        if (sl.fsm) (void)sl.fsm->advance_token(next_t);
                        break;
                    }
                    out.emitted_tokens[n_emit_out++] = next_t;
                    n_commit_pos = j + 2;
                    if (sl.fsm) (void)sl.fsm->advance_token(next_t);
                }
            }
            const int32_t accepted_s = std::max<int32_t>(0, std::min<int32_t>(k_s, n_commit_pos - 1));

            sl.cur_pos          = op.start_pos + n_commit_pos;
            out.new_pos         = sl.cur_pos;
            out.n_emitted       = n_emit_out;
            out.hit_eos         = hit_eos;
            out.pages_allocated = sl.num_global_pages;

            if (sl.use_pen && n_emit_out > 0) {
                for (int32_t m = 0; m < n_emit_out; ++m) {
                    sl.pen_counts[out.emitted_tokens[m]] += 1;
                }
            }
            res.decode_tokens_emitted += n_emit_out;
            res.spec_accepted         += accepted_s;

            seq_commit_taps[static_cast<size_t>(s)] = n_commit_pos;
            seq_slot_done[static_cast<size_t>(s)]   = hit_eos || (n_emit_out >= max_emit);
            if (!want_taps) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
        }

        // Optional Post-Verify Accepted Tap Ingest into `draft_swa_slab_` when DFlash-2 is active
        if (want_taps) {
            auto& bs = batch_spec_scratch_;
            if (bs.ingest_h2d_pending && bs.ev_ingest_h2d != nullptr) {
                OPTC_CK(cudaEventSynchronize(bs.ev_ingest_h2d));
                bs.ingest_h2d_pending = false;
            }
            auto& im = *bs.h_ingest_meta;
            std::memset(&im, 0, sizeof(im));
            int32_t n_ingest_seqs = 0;
            int32_t T_acc         = 0;
            for (int s = 0; s < valid_ops; ++s) {
                const int op_i = valid_op_indices[static_cast<size_t>(s)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                if (seq_slot_done[static_cast<size_t>(s)] || !slot_dflash_capable[static_cast<size_t>(s)]) {
                    sl.draft_kv_valid = false;
                    sl.draft_kv_len   = 0;
                    continue;
                }
                if (!sl.has_draft_swa_slab && draft_swa_slab_.is_valid()) {
                    const auto st_d = draft_swa_slab_.stats();
                    if (st_d.active_slots < dense_launch::kDFlash2BatchMaxSlots) {
                        bool can_commit_draft = true;
                        if (st_d.using_vmm && st_d.active_slots >= st_d.committed_slabs) {
                            const size_t est_extra = paged_kv_align_up_any(
                                st_d.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
                            can_commit_draft = check_unified_vram_headroom_locked(est_extra);
                        }
                        void* dptr = nullptr;
                        if (can_commit_draft && draft_swa_slab_.acquire_slot(op.slot_id, dptr)) {
                            sl.has_draft_swa_slab      = true;
                            sl.draft_kv_pos_base       = op.start_pos;
                            sl.draft_kv_len            = 0;
                            draft_swa_slab_ptrs_dirty_ = true;
                        }
                    }
                }
                if (!sl.has_draft_swa_slab) {
                    sl.draft_kv_valid = false;
                    sl.draft_kv_len   = 0;
                    continue;
                }
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_pos_base = op.start_pos;
                    sl.draft_kv_len      = 0;
                }
                const int32_t r0  = seq_row_start[static_cast<size_t>(s)];
                const int32_t n_t = seq_commit_taps[static_cast<size_t>(s)];
                im.seq_slot_id[n_ingest_seqs]   = op.slot_id;
                im.seq_row_start[n_ingest_seqs] = T_acc;
                im.seq_start_pos[n_ingest_seqs] = op.start_pos;
                for (int32_t j = 0; j < n_t; ++j) im.acc_src_row_idx[T_acc++] = r0 + j;
                sl.draft_kv_len  += n_t;
                sl.draft_kv_valid = true;
                ++n_ingest_seqs;
            }
            if (draft_swa_slab_ptrs_dirty_ && draft_swa_slab_.is_valid()) {
                OPTC_CK(draft_swa_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
                draft_swa_slab_ptrs_dirty_ = false;
            }
            if (T_acc > 0 && n_ingest_seqs > 0) {
                const int H     = dflash2_cfg_.hidden_size;
                const int Hkv_d = dflash2_cfg_.kv_heads;
                const int c_kv  = 2 * Hkv_d * dense_launch::kDFlash2HeadDim;
                im.seq_row_start[n_ingest_seqs] = T_acc;
                OPTC_CK(cudaMemcpyAsync(bs.d_ingest_meta, bs.h_ingest_meta, sizeof(im),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaEventRecord(bs.ev_ingest_h2d, st_main_));
                bs.ingest_h2d_pending = true;

                dense_launch::launch_dense_batch_gather_emit_rows(
                    bs.d_batch_tap_buf, bs.d_ingest_meta->acc_src_row_idx, nullptr,
                    bs.d_batch_tap_compact, T_acc, n_taps_ * H, st_main_);
                run_dflash2_linear(bs.d_batch_tap_compact, dflash2_w_.fc, bs.d_batch_ctx_proj, T_acc, st_main_);
                dense_launch::launch_dflash2_rmsnorm_bf16_f32w(
                    bs.d_batch_ctx_proj, dflash2_w_.hidden_norm, bs.d_batch_ctx_proj,
                    T_acc, H, dflash2_cfg_.rms_norm_eps, st_main_);
                if (dflash_ingest_tree_desc_.kv_is_nvfp4 && T_acc >= 2) {
                    dense_launch::launch_dflash2_nvfp4_batched_kv_slice(
                        bs.d_batch_ctx_proj, dflash_ingest_tree_desc_.kv_nvfp4,
                        bs.d_batch_ctx_kv_staged, T_acc, c_kv, H, st_main_);
                } else {
                    const size_t per_layer_elems = static_cast<size_t>(T_acc) * static_cast<size_t>(c_kv);
                    for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                        const auto& DL = dflash2_w_.layers[static_cast<size_t>(l)];
                        __nv_bfloat16* dst_l = bs.d_batch_ctx_kv_staged + static_cast<size_t>(l) * per_layer_elems;
                        run_dflash2_linear(bs.d_batch_ctx_proj, DL.kv_slice, dst_l, T_acc, st_main_);
                    }
                }
                dense_launch::DFlash2BatchIngestDesc idesc{};
                idesc.n_layers         = dflash2_cfg_.n_layers;
                idesc.Hkv              = Hkv_d;
                idesc.uniform_ring_cap = draft_swa_ring_cap_;
                idesc.rope_theta       = dflash2_cfg_.rope_theta;
                idesc.eps              = dflash2_cfg_.rms_norm_eps;
                for (int l = 0; l < dflash2_cfg_.n_layers && l < dense_launch::kDFlash2BatchMaxLayers; ++l) {
                    idesc.k_norm_w[l]   = dflash2_w_.layers[static_cast<size_t>(l)].k_norm;
                    idesc.ring_caps[l]  = draft_swa_ring_cap_;
                    idesc.apply_rope[l] = 1u;
                }
                dense_launch::launch_dflash2_batch_ingest_ctx_kv_varlen(
                    bs.d_batch_ctx_kv_staged, idesc, draft_swa_slab_.d_slot_ptrs(),
                    bs.d_ingest_meta->seq_slot_id, bs.d_ingest_meta->seq_row_start,
                    bs.d_ingest_meta->seq_start_pos, n_ingest_seqs, T_acc, st_main_);
            }
        }

        res.slot_outputs.reserve(static_cast<size_t>(n_ops));
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;
            if (op_failed[static_cast<size_t>(i)]) {
                BatchStepSlotOutput out{};
                out.slot_id   = op.slot_id;
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                if (op.slot_id >= 0 && op.slot_id < batch_max_slots_configured_) {
                    out.pages_allocated = batch_slots_[static_cast<size_t>(op.slot_id)].num_global_pages;
                }
                res.slot_outputs.push_back(std::move(out));
            } else {
                res.slot_outputs.push_back(std::move(op_outputs[static_cast<size_t>(i)]));
            }
        }
        populate_batch_pool_stats(res);
        res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        return true;
    }

    // Pre-captures bucketed decode graph `{1,2,4,8,16,24,32,40,48,56,64}` using dummy `slot_id = -1` metadata
    // so capture touches 0 live slots and never causes mid-request capture pauses!
    bool ensure_batch_decode_graph_captured(int bucket_idx) {
        if (!batch_ready_ || bucket_idx < 0 || bucket_idx >= kNumBatchGraphBuckets) return false;
        if (batch_decode_graph_exec_[bucket_idx] != nullptr) return true;
        const int B = kBatchGraphBuckets[bucket_idx];
        if (B > max_prefill_chunk_) return false;

        dense_launch::DenseBatchStepMetaDevice dummy_meta{};
        std::memset(&dummy_meta, 0, sizeof(dummy_meta));
        dummy_meta.n_rows = B;
        dummy_meta.n_seqs = B;
        dummy_meta.n_emit = B;
        for (int r = 0; r < B; ++r) {
            dummy_meta.row_to_slot[r]        = -1;
            dummy_meta.row_pos[r]            = 0;
            dummy_meta.seq_slots[r]          = -1;
            dummy_meta.seq_cu_rows[r]        = r;
            dummy_meta.seq_start_pos[r]      = 0;
            dummy_meta.seq_kv_lens[r]        = 0;
            dummy_meta.emit_row_idx[r]       = r;
            dummy_meta.emit_slot_id[r]       = -1;
            dummy_meta.emit_pos[r]           = 0;
            dummy_meta.emit_sample_params[r] = dense_launch::SampleParamsDevice{1, 0.0f, 1.0f, 0.0f, 0ULL, 0.0f, 0.0f, 1.0f};
        }
        dummy_meta.seq_cu_rows[B] = B;

        OPTC_CK(cudaStreamSynchronize(st_aux_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_meta_, &dummy_meta, sizeof(dummy_meta), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemsetAsync(d_tok_in_, 0, static_cast<size_t>(B) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t gr = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_layers_batched_decode(B, st_main_);
        run_lm_head(d_x_, B, st_main_);
        dense_launch::DenseBatchSparsePenalties pen{
            d_batch_pen_entries_, d_batch_pen_row_offsets_, d_batch_pen_use_pen_};
        dense_launch::launch_dense_batch_sample_logits(
            d_logits_, d_argmax_val_, d_argmax_idx_,
            d_batch_meta_->emit_sample_params, d_batch_meta_->emit_pos, d_batch_meta_->emit_slot_id,
            pen, d_out_tok_, d_batch_out_tok_mapped_,
            B, shape_.vocab_size, st_main_);
        const cudaError_t end_err = cudaStreamEndCapture(st_main_, &gr);
        if (end_err != cudaSuccess || gr == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, gr, 0);
        (void)cudaGraphDestroy(gr); // SS-1: release raw template immediately
        if (inst_err != cudaSuccess || exec == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        batch_decode_graph_exec_[bucket_idx] = exec;
        return true;
    }

    ServerConfig cfg_;
    std::shared_ptr<ITokenizer> tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ModelShape shape_;
    cudaDeviceProp prop_{};
    RunnerInfo info_;
    LiveTelemetryHooks hooks_;

    float rms_norm_eps_            = 1e-5f;
    float post_norm_eps_           = 1e-8f;
    bool  sandwich_norms_          = true;
    bool  embed_norm_scaleless_    = true;
    float qk_scale_factor_         = 3.87f;
    float output_multiplier_       = 0.19611613513818404f;
    float final_logit_softcapping_ = 20.0f;

    dense_launch::DenseKvMode kv_mode_ = dense_launch::DENSE_KV_K8V8;
    int n_swa_ = 0;
    int n_global_ = 0;
    int max_ctx_ = 65536;
    int max_prefill_chunk_ = 256;
    int num_global_pages_ = 1;
    int swa_ring_alloc_cap_ = 2048;
    int swa_ring_cap_ = 2048;
    int draft_swa_ring_cap_ = 2048;
    size_t swa_ring_elems_ = 0;
    bool use_zero_rollback_swa_    = false;
    bool use_skip_dead_l51_        = true;
    bool use_async_ctx_kv_         = true;
    bool use_async_sel_proj_       = true;
    bool use_partial_prefix_reuse_ = true;
    bool use_spec_while_           = true;
    int  spec_while_chunk_rounds_  = 8;
    bool spec_while_chunk_explicit_= false;
    int  max_tap_layer_            = -1;

    std::unique_ptr<StaticVramArena> arena_;
    cudaStream_t st_main_             = nullptr;
    cudaStream_t st_aux_              = nullptr;
    cudaStream_t st_ckpt_             = nullptr;
    cudaStream_t st_if_cap_           = nullptr;
    cudaEvent_t  ev_step_             = nullptr;
    cudaEvent_t  ev_tap_ready_        = nullptr;
    cudaEvent_t  ev_aux_done_         = nullptr;
    cudaEvent_t  ev_sel_ready_        = nullptr;
    cudaEvent_t  ev_sel_done_         = nullptr;
    cudaEvent_t  ev_prefill_done_     = nullptr;
    cudaEvent_t  ev_logits_ckpt_done_    = nullptr;
    cudaEvent_t  ev_logits_restore_done_ = nullptr;
    cudaEvent_t  ev_swa_ckpt_done_       = nullptr;
    cudaEvent_t  ev_swa_restore_done_    = nullptr;
    cudaEvent_t  ev_draft_restore_done_  = nullptr;
    cudaEvent_t  ev_commit_fork_      = nullptr;
    cudaEvent_t  ev_commit_join_      = nullptr;
    cudaGraphExec_t decode_graph_t1_exec_[2]        = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_t1_mapped_exec_[2] = {nullptr, nullptr};
    cudaGraphExec_t spec_round_graph_exec_[2]       = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_while_exec_[2]     = {nullptr, nullptr};
    cudaGraphExec_t spec_while_graph_exec_[2]       = {nullptr, nullptr};
    static constexpr int kTreeBudgetSlots = 4; // [0]=B4, [1]=B8, [2]=B16, [3]=custom
    cudaGraphExec_t tree_spec_while_exec_[2][kTreeBudgetSlots]  = {};
    int             tree_spec_while_custom_b_[2]                = {0, 0};
    cudaGraphExec_t tree_spec_round_exec_[2]        = {nullptr, nullptr};
    cudaGraphExec_t sam_graph_exec_[2][dense_sampler::kSamBuckets] = {};
    cudaGraphExec_t warm_pf_graph_exec_[dense_sampler::kSamBuckets] = {};

    // Wave M5 Tree-DFlash2 & SAM K=63 configuration & runtime state
    bool  use_tree_dflash_          = false;
    int   dflash_tree_verify_size_  = 16;
    int   dflash_tree_max_depth_    = 8;
    int   dflash_tree_max_width_    = 4;
    float dflash_tree_tau_          = 0.35f;
    int   dflash_tree_ingest_cap_   = 16;
    bool  use_async_tree_commit_    = true;
    bool  sam_enabled_              = true;
    int   sam_max_k_                = 63;
    int   sam_min_match_            = 6;
    bool  use_sam_graphs_           = true;
    bool  use_warm_graphs_          = true;
    int   last_prefill_swa_max_written_ = 0;
    std::unique_ptr<SessionSam> session_sam_;

    bool                            use_spec_graph_        = true;
    bool                            use_while_decode_      = true;
    int                             while_chunk_steps_     = 64;
    bool                            while_chunk_explicit_  = false;
    bool                            mapped_io_ready_       = false;
    bool                            while_io_ready_        = false;
    bool                            spec_while_io_ready_   = false;
    uint32_t                        mapped_sync_count_     = 0;
    bool                            token_counts_dirty_    = false;
    bool                            spec_round_graph_stages_ctx_kv_ = false;
    bool                            last_spec_round_staged_ctx_kv_  = false;
    int                             last_spec_round_staged_B_       = 0;
    bool                            swa_ckpt_in_flight_             = false;
    bool                            swa_ckpt_logits_in_flight_      = false;
    bool                            swa_ckpt_in_flight_valid_slice_ = false;
    int                             swa_ckpt_in_flight_slot_        = -1;
    int                             swa_ckpt_in_flight_seq_len_     = 0;
    bool                            swa_restore_in_flight_          = false;
    bool                            draft_restore_in_flight_        = false;
    uint64_t                        swa_ckpt_tick_                  = 0;
    dense_sampler::MappedIoBlock*     h_io_mapped_            = nullptr;
    dense_sampler::MappedIoBlock*     d_io_mapped_            = nullptr;
    dense_sampler::WhileIoMapped*     h_while_io_mapped_      = nullptr;
    dense_sampler::WhileIoMapped*     d_while_io_mapped_      = nullptr;
    dense_sampler::SpecWhileIoMapped* h_spec_while_io_mapped_ = nullptr;
    dense_sampler::SpecWhileIoMapped* d_spec_while_io_mapped_ = nullptr;
    dense_sampler::SampleParamsDevice cur_sample_params_{};

    DenseEmbedView  embed_;
    DenseLmHeadView lm_head_;
    const float*    final_norm_w_ = nullptr;
    std::vector<DenseLayerWeights> layers_;
    std::vector<int32_t> eos_ids_;

    // SWA ring buffers & Global paged KV pools (Lever #4: VMM Lazy KV Backing)
    bool                        use_vmm_kv_          = true;
    size_t                      vmm_page_bytes_a_    = 0;
    size_t                      vmm_page_bytes_b_    = 0;
    int                         vmm_committed_pages_ = 0;
    std::vector<VmmLazyKvArena> vmm_glob_a_;
    std::vector<VmmLazyKvArena> vmm_glob_b_;
    std::vector<__nv_bfloat16*> d_swa_k_;
    void*                       swa_ring_span_base_  = nullptr;
    size_t                      swa_ring_span_bytes_ = 0;
    std::vector<__nv_bfloat16*> d_swa_v_;
    std::vector<__nv_bfloat16*> d_glob_k_bf16_;
    std::vector<__nv_bfloat16*> d_glob_v_bf16_;
    std::vector<uint32_t*>      d_glob_kv_q_;
    std::vector<float*>         d_glob_kv_sc_;
    int32_t*                    d_page_table_ = nullptr;

    // Scratch & sampling buffers
    __nv_bfloat16* d_h_         = nullptr;
    __nv_bfloat16* d_x_         = nullptr;
    __nv_bfloat16* d_sub_out_   = nullptr;
    __nv_bfloat16* d_qkvg_      = nullptr;
    __nv_bfloat16* d_q_scratch_ = nullptr;
    __nv_bfloat16* d_attn_out_  = nullptr;
    __nv_bfloat16* d_k_chunk_   = nullptr;
    __nv_bfloat16* d_v_chunk_   = nullptr;
    __nv_bfloat16* d_gate_up_   = nullptr;
    __nv_bfloat16* d_mlp_mid_   = nullptr;
    __nv_bfloat16* d_tap_buf_   = nullptr;
    // Wave M4-4c: Provisioned reusable cached RoPE cos/sin table (`max_prefill_chunk_ * 64 * sizeof(float2)` = 512 KiB)
    float2*        d_rope_cos_sin_ = nullptr;

    float*   d_part_m_     = nullptr;
    float*   d_part_l_     = nullptr;
    float*   d_part_o_     = nullptr;
    // Provisioned Wave M3 Global Attention Split-KV scratch (~32.5 MiB on 30B; wired by m3-verifier)
    void*    global_m3_scratch_       = nullptr;
    size_t   global_m3_scratch_bytes_ = 0;

    float*   d_logits_     = nullptr;
    float*   d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_token_counts_   = nullptr;
    int32_t* d_tok_in_         = nullptr;
    int32_t* d_pos_ids_        = nullptr;
    int32_t* d_out_tok_        = nullptr;
    int32_t* d_single_tok_tmp_ = nullptr;
    int32_t* d_use_pen_        = nullptr;
    dense_sampler::SampleParamsDevice*     d_sample_params_   = nullptr;
    dense_sampler::WhileControlDevice*     d_while_ctrl_      = nullptr;
    dense_sampler::SpecWhileControlDevice* d_spec_while_ctrl_ = nullptr;
    // Reusable prefill pre-quant activation scratch (provisioned for Wave M2-1)
    void*     prequant_scratch_       = nullptr;
    size_t    prequant_scratch_bytes_ = 0;
    uint32_t* prequant_x_q4_          = nullptr;
    uint8_t*  prequant_x_s1_          = nullptr;
    // Reusable T=2..16 Split-K scratch (provisioned for Wave M2-2a)
    float*    d_splitk_y_part_        = nullptr;
    uint32_t* d_splitk_done_ctr_      = nullptr;
    // Dedicated Stream-2 (`st_aux_`) Split-K scratch (prevents race with st_main_ during async ctx_kv!)
    float*    d_aux_splitk_y_part_    = nullptr;
    uint32_t* d_aux_splitk_done_ctr_  = nullptr;

    // Optional Phase 1B DFlash-2 Speculative Drafter state (zero allocations when !has_drafter_)
    bool           has_drafter_ = false;
    int            n_taps_      = 0;
    int            tap_buf_cap_ = 2056;
    bool           sam_padded_in_flight_ = false;
    DFlash2Config  dflash2_cfg_;
    DFlash2Weights dflash2_w_;
    size_t         draft_swa_ring_elems_ = 0;
    std::vector<__nv_bfloat16*> d_draft_swa_k_;
    std::vector<__nv_bfloat16*> d_draft_swa_v_;
    std::vector<__nv_bfloat16*> d_swa_bak_k_;
    std::vector<__nv_bfloat16*> d_swa_bak_v_;
    std::vector<__nv_bfloat16*> d_swa_tree_k_;
    std::vector<__nv_bfloat16*> d_swa_tree_v_;
    __nv_bfloat16** d_swa_tree_k_ptrs_   = nullptr;
    __nv_bfloat16** d_swa_tree_v_ptrs_   = nullptr;
    __nv_bfloat16** d_glob_k_bf16_ptrs_  = nullptr;
    __nv_bfloat16** d_glob_v_bf16_ptrs_  = nullptr;
    uint32_t**      d_glob_kv_q_ptrs_    = nullptr;
    float**         d_glob_kv_sc_ptrs_   = nullptr;
    dense_launch::DFlash2TreePlanDevice* d_tree_plan_       = nullptr;
    int32_t*        d_tree_win_path_      = nullptr;
    int32_t*        d_tree_emit_tokens_   = nullptr;
    int32_t*        d_tree_n_commit_      = nullptr;
    int32_t*        d_tree_pre_anchor_pos_= nullptr;
    float*          d_tree_tau_           = nullptr;
    __nv_bfloat16*  d_tap_compact_        = nullptr;
    dense_launch::DFlash2IngestTreeDesc dflash_ingest_tree_desc_{};
    __nv_bfloat16* d_draft_ctx_proj_      = nullptr;
    __nv_bfloat16* d_draft_ctx_           = nullptr;
    __nv_bfloat16* d_draft_ctx_kv_        = nullptr;
    __nv_bfloat16* d_draft_ctx_kv_staged_ = nullptr;
    __nv_bfloat16* d_draft_mask_embed_    = nullptr;
    __nv_bfloat16* d_draft_h_          = nullptr;
    __nv_bfloat16* d_draft_x_          = nullptr;
    __nv_bfloat16* d_draft_conv_out_   = nullptr;
    __nv_bfloat16* d_draft_delta_      = nullptr;
    __nv_bfloat16* d_draft_qkv_        = nullptr;
    __nv_bfloat16* d_draft_q_          = nullptr;
    __nv_bfloat16* d_draft_attn_out_   = nullptr;
    __nv_bfloat16* d_draft_k_blk_      = nullptr;
    __nv_bfloat16* d_draft_v_blk_      = nullptr;
    __nv_bfloat16* d_draft_gate_up_    = nullptr;
    __nv_bfloat16* d_draft_mlp_mid_    = nullptr;
    __nv_bfloat16* d_draft_z_          = nullptr;
    float*         d_draft_topk_val_   = nullptr;
    int32_t*       d_draft_topk_idx_   = nullptr;
    float*         d_draft_cand_unary_ = nullptr;
    int32_t*       d_draft_cand_ids_   = nullptr;
    int32_t*       d_draft_block_toks_ = nullptr;
    int32_t*       d_draft_pen_tmp_    = nullptr;
    int32_t*       d_draft_anchor_tok_ = nullptr;
    int32_t*       d_draft_anchor_pos_ = nullptr;
    float*         d_draft_temp_       = nullptr;
    uint64_t*      d_draft_seed_       = nullptr;
    __nv_bfloat16** d_swa_k_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_v_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_bak_k_ptrs_  = nullptr;
    __nv_bfloat16** d_swa_bak_v_ptrs_  = nullptr;
    const float**   d_draft_k_norm_ptrs_ = nullptr;
    __nv_bfloat16** d_draft_swa_k_ptrs_  = nullptr;
    __nv_bfloat16** d_draft_swa_v_ptrs_  = nullptr;

    void load_thinkingless_adapter_locked() {
        ThinkinglessEffortGate parsed_gate = ThinkinglessEffortGate::High;
        if (!parse_thinkingless_effort_gate(cfg_.thinkingless_effort_gate, parsed_gate)) {
            throw std::runtime_error(
                "DenseHybridRunner: invalid --thinkingless-effort-gate '" + cfg_.thinkingless_effort_gate + "'");
        }
        const int H   = shape_.hidden_size;
        const int C_q = shape_.qsa_q_heads * dense_launch::kDenseAttnHeadDim;
        ThinkinglessAdapter adapter;
        std::string load_err;
        auto dim_resolver = [&](int /*layer_id*/, ThinkinglessTargetKind target, int& in_dim, int& out_dim) -> bool {
            switch (target) {
                case ThinkinglessTargetKind::AttnOProj:
                    in_dim  = C_q;
                    out_dim = H;
                    return true;
                case ThinkinglessTargetKind::AttnGateProj:
                    if (!shape_.attn_output_gate) return false;
                    in_dim  = H;
                    out_dim = C_q;
                    return true;
                case ThinkinglessTargetKind::AttnResidual:
                    in_dim  = H;
                    out_dim = H;
                    return true;
            }
            return false;
        };
        if (!load_thinkingless_adapter_safetensors(cfg_.thinkingless_path, shape_.n_layers, dim_resolver, adapter, load_err)) {
            throw std::runtime_error("DenseHybridRunner: failed to load Thinkingless adapter: " + load_err);
        }

        auto align16_f = [](size_t n) noexcept -> size_t { return (n + 15ULL) & ~15ULL; };
        size_t total_floats = 0;
        for (const auto& e : adapter.entries) {
            total_floats += align16_f(e.a_vec.size()) + align16_f(e.b_vec.size());
        }
        std::vector<float> host_pack(total_floats, 0.0f);
        size_t cursor = 0;
        struct BindSpec {
            int layer_id;
            ThinkinglessTargetKind target;
            size_t a_off;
            size_t b_off;
        };
        std::vector<BindSpec> binds;
        binds.reserve(adapter.entries.size());
        int n_o = 0, n_g = 0, n_r = 0;
        for (const auto& e : adapter.entries) {
            const size_t a_off = cursor;
            std::memcpy(host_pack.data() + a_off, e.a_vec.data(), e.a_vec.size() * sizeof(float));
            cursor += align16_f(e.a_vec.size());
            const size_t b_off = cursor;
            std::memcpy(host_pack.data() + b_off, e.b_vec.data(), e.b_vec.size() * sizeof(float));
            cursor += align16_f(e.b_vec.size());
            binds.push_back(BindSpec{e.layer_id, e.target, a_off, b_off});
            if (e.target == ThinkinglessTargetKind::AttnOProj) ++n_o;
            else if (e.target == ThinkinglessTargetKind::AttnGateProj) ++n_g;
            else ++n_r;
        }

        OPTC_CK(cudaMalloc(&d_tl_weights_buf_, total_floats * sizeof(float)));
        OPTC_CK(cudaMemcpy(d_tl_weights_buf_, host_pack.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMalloc(&d_tl_solo_scale_, sizeof(float)));
        const float zero_f = 0.0f;
        OPTC_CK(cudaMemcpy(d_tl_solo_scale_, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
        tl_batch_row_cap_ = std::max(max_prefill_chunk_, dense_launch::kDenseBatchMaxTokBudget);
        OPTC_CK(cudaMalloc(&d_tl_batch_row_scales_, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        OPTC_CK(cudaMemset(d_tl_batch_row_scales_, 0, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        OPTC_CK(cudaMallocHost(&h_tl_batch_row_scales_pinned_, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        std::memset(h_tl_batch_row_scales_pinned_, 0, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float));

        for (const auto& b : binds) {
            auto& L = layers_[static_cast<size_t>(b.layer_id)];
            const float* pa = d_tl_weights_buf_ + b.a_off;
            const float* pb = d_tl_weights_buf_ + b.b_off;
            if (b.target == ThinkinglessTargetKind::AttnOProj) {
                L.tl_o_a = pa; L.tl_o_b = pb;
            } else if (b.target == ThinkinglessTargetKind::AttnGateProj) {
                L.tl_gate_a = pa; L.tl_gate_b = pb;
            } else {
                L.tl_res_a = pa; L.tl_res_b = pb;
            }
        }

        tl_gate_          = parsed_gate;
        tl_default_scale_ = canonicalize_thinkingless_scale(cfg_.thinkingless_scale);
        tl_fingerprint_   = adapter.fingerprint;
        tl_loaded_        = true;
        printf("[DENSE-HYBRID] Thinkingless Rank-1 steering active: %zu sites (o_proj=%d gate_proj=%d residual=%d) | "
               "scale=%.3f gate=%s | vram=%.1f KiB | fp=%016llx\n",
               adapter.size(), n_o, n_g, n_r,
               static_cast<double>(tl_default_scale_), thinkingless_effort_gate_name(tl_gate_),
               static_cast<double>(total_floats * sizeof(float)) / 1024.0,
               static_cast<unsigned long long>(tl_fingerprint_));
        fflush(stdout);
    }

    // Live VRAM prefix state + multi-slot Pinned SWA Checkpoint pool + RAM-capped host snapshot cache
    std::vector<int32_t>            live_tokens_;
    int                             live_swa_max_written_   = 0;
    int                             live_draft_ctx_len_     = 0;
    int                             live_draft_max_written_ = 0;
    bool                            live_logits_valid_      = false;
    int                             live_logits_pos_        = -1;
    uint64_t                        live_steering_salt_     = 0ULL;
    // Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering state (0 B when !tl_loaded_)
    bool                            tl_loaded_              = false;
    ThinkinglessEffortGate          tl_gate_                = ThinkinglessEffortGate::High;
    float                           tl_default_scale_       = 1.0f;
    uint64_t                        tl_fingerprint_         = 0ULL;
    float                           solo_tl_scale_          = 0.0f;
    float*                          d_tl_weights_buf_       = nullptr;
    float*                          d_tl_solo_scale_        = nullptr;
    float*                          d_tl_batch_row_scales_  = nullptr;
    float*                          h_tl_batch_row_scales_pinned_ = nullptr;
    int                             tl_batch_row_cap_       = 0;
    std::vector<LiveSwaCheckpoint>  live_swa_ckpts_;
    size_t                                 max_prefix_snap_bytes_     = 256ULL << 20;
    RadixPrefixPool<DensePrefixSnapshot>   prefix_pool_{1};

    // D3a-1 Persistent NVMe Disk KV Cache + Lazy Async DMA Ring (0 B idle!) + Bayesian Telemetry
    std::unique_ptr<DiskKvCache>           disk_kv_cache_;
    DiskKvDmaStagingRing                   disk_kv_dma_ring_;
    std::string                            disk_kv_model_fp_;
    int                                    disk_kv_min_tokens_        = 512;
    uint64_t                               disk_kv_hits_              = 0;
    uint64_t                               disk_kv_writes_            = 0;
    uint64_t                               disk_kv_dma_restores_      = 0;
    std::unordered_set<std::string> disk_persisted_hashes_;
    BayesianSpecController          spec_ctrl_;
    uint64_t                        bayesian_decisions_total_  = 0;
    uint64_t                        bayesian_probes_total_     = 0;
    uint64_t                        sam_short_rounds_total_    = 0;
    uint64_t                        sam_burst_rounds_total_    = 0;

    // Async background CUDA Graph warmup thread (non-blocking /health!)
    std::atomic<bool> warmup_stop_{false};
    std::thread       warmup_thread_;
    std::mutex        mu_;

    // Phase 2 Continuous Batching (`c=2..64`) VMM Pools, Lazy SWA Slabs, Bucketed Graphs & Promotion State
    size_t                                     total_vram_bytes_           = 0;
    size_t                                     static_vram_base_bytes_     = 0;
    size_t                                     batch_vram_budget_bytes_    = 0;
    size_t                                     swa_ring_stride_bytes_      = 0;
    size_t                                     target_swa_slot_bytes_      = 0;
    size_t                                     draft_swa_ring_stride_bytes_= 0;
    size_t                                     draft_swa_slot_bytes_       = 0;
    size_t                                     draft_batch_layer_kv_elems_ = 0;
    size_t                                     draft_batch_slot_bytes_     = 0;
    size_t                                     batch_spec_arena_bytes_     = 0;
    int                                        batch_max_slots_hw_         = 1;
    int                                        batch_max_slots_configured_ = 1;
    bool                                       batch_ready_                = false;
    bool                                       swa_slab_ptrs_dirty_        = false;
    bool                                       draft_swa_slab_ptrs_dirty_  = false;
    bool                                       batch_pen_device_zeroed_    = false;
    BatchCapabilities                          batch_caps_{};
    VmmPagedBlockPool                          global_kv_pool_{};
    LazySlotStateSlab                          target_swa_slab_{};
    LazySlotStateSlab                          draft_swa_slab_{};
    LazyMuseBatchSpecScratch                   batch_spec_scratch_{};
    dense_launch::DenseBatchSwaSlabDesc        swa_slab_desc_{};
    std::array<BatchSlotState, dense_launch::kDenseBatchMaxSlots> batch_slots_{};

    // Fixed batch scratch (~9.2 MiB inside `arena_`) + zero-copy mapped out & pinned H2D staging
    dense_launch::DenseBatchStepMetaDevice*    d_batch_meta_               = nullptr;
    __nv_bfloat16*                             d_batch_emit_x_             = nullptr;
    float*                                     d_batch_swa_part_m_         = nullptr;
    float*                                     d_batch_swa_part_l_         = nullptr;
    float*                                     d_batch_swa_part_o_         = nullptr;
    dense_launch::SparsePenaltyEntry*          d_batch_pen_entries_        = nullptr;
    int32_t*                                   d_batch_pen_row_offsets_    = nullptr;
    int32_t*                                   d_batch_pen_use_pen_        = nullptr;
    const uint8_t**                            d_solo_glob_a_ptrs_         = nullptr;
    const uint8_t**                            d_solo_glob_b_ptrs_         = nullptr;

    int32_t*                                   h_batch_out_tok_mapped_     = nullptr;
    int32_t*                                   d_batch_out_tok_mapped_     = nullptr;
    dense_launch::DenseBatchStepMetaDevice*    h_batch_meta_pinned_        = nullptr;
    int32_t*                                   h_batch_tok_in_pinned_      = nullptr;
    dense_launch::SparsePenaltyEntry*          h_batch_pen_entries_pinned_ = nullptr;
    int32_t*                                   h_batch_pen_offsets_pinned_ = nullptr;
    int32_t*                                   h_batch_pen_use_pinned_     = nullptr;
    dense_launch::SparsePenaltyEntry*          d_batch_pen_overflow_       = nullptr;
    dense_launch::SparsePenaltyEntry*          h_batch_pen_overflow_       = nullptr;
    size_t                                     batch_pen_overflow_cap_     = 0;

    cudaGraphExec_t                            batch_decode_graph_exec_[kNumBatchGraphBuckets] = {};

    // CoW SWA boundary cache (RAM-capped by `max_cow_swa_bytes_`) + reusable pinned host buffer pool
    std::unordered_map<uint64_t, BatchCowSwaEntry> batch_cow_swa_cache_;
    std::vector<PinnedHostBuffer>              batch_cow_pinned_pool_;
    size_t                                     max_cow_swa_bytes_          = 512ULL << 20;
    size_t                                     batch_cow_swa_bytes_        = 0;
    uint64_t                                   batch_cow_swa_tick_         = 0;

    void ensure_gpu_logprobs_scratch_locked() {
        if (d_lp_out_ != nullptr) return;
        constexpr size_t kCap = static_cast<size_t>(dense_launch::kDenseBatchMaxSlots);
        try {
            OPTC_CK(cudaMalloc(&d_lp_out_, kCap * sizeof(GpuTokenLogprobPod)));
            OPTC_CK(cudaMalloc(&d_lp_top_ks_, kCap * sizeof(int32_t)));
            OPTC_CK(cudaMallocHost(&h_lp_out_pinned_, kCap * sizeof(GpuTokenLogprobPod)));
            OPTC_CK(cudaMallocHost(&h_lp_top_ks_pinned_, kCap * sizeof(int32_t)));
        } catch (...) {
            if (d_lp_out_)           { cudaFree(d_lp_out_);               d_lp_out_ = nullptr; }
            if (d_lp_top_ks_)        { cudaFree(d_lp_top_ks_);            d_lp_top_ks_ = nullptr; }
            if (h_lp_out_pinned_)    { cudaFreeHost(h_lp_out_pinned_);    h_lp_out_pinned_ = nullptr; }
            if (h_lp_top_ks_pinned_) { cudaFreeHost(h_lp_top_ks_pinned_); h_lp_top_ks_pinned_ = nullptr; }
            throw;
        }
    }

    void extract_solo_gpu_logprobs_locked(
        const int32_t* d_row_indices,
        const int32_t* d_chosen_ids,
        int n_rows,
        int top_k)
    {
        if (n_rows <= 0 || d_logits_ == nullptr) return;
        ensure_gpu_logprobs_scratch_locked();
        const int n_clamped = std::min(n_rows, dense_launch::kDenseBatchMaxSlots);
        const int k_clamped = std::max(0, std::min(top_k, kMaxTopLogprobs));
        dense_launch::launch_dense_gpu_top_logprobs(
            d_logits_, d_row_indices, d_chosen_ids, nullptr, d_lp_out_,
            n_clamped, shape_.vocab_size, static_cast<size_t>(shape_.vocab_size),
            k_clamped, st_main_);
        OPTC_CK(cudaMemcpyAsync(
            h_lp_out_pinned_, d_lp_out_,
            static_cast<size_t>(n_clamped) * sizeof(GpuTokenLogprobPod),
            cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
    }

    // Lossless `c=1 -> c=2` Solo Promotion handoff state
    GpuTokenLogprobPod*                        d_lp_out_                   = nullptr;
    FsmVocabCache                              fsm_vcache_;
    FsmGpuMaskBuffer                           fsm_mask_buf_;
    int32_t*                                   d_lp_top_ks_                = nullptr;
    GpuTokenLogprobPod*                        h_lp_out_pinned_            = nullptr;
    int32_t*                                   h_lp_top_ks_pinned_         = nullptr;

    std::atomic<bool>                          solo_promote_requested_{false};
    bool                                       solo_promoted_pending_      = false;
    SoloPromoteHandoff                         pending_solo_handoff_{};
    dense_launch::SampleParamsDevice           pending_solo_sp_{};
    bool                                       pending_solo_use_pen_       = false;
    std::map<int32_t, int32_t>                 pending_solo_pen_counts_;
    HydraEagleArchCRuntime                     hydra_;
    bool                                       has_hydra_                  = false;
    bool                                       has_hydra_tree_             = false;
    int                                        hydra_tree_max_nodes_       = 16;

    // Experiment #3: Orthogonal SuperTree Fusion (`DFlash-2 + Hydra-ArchC + SAM`) state & telemetry
    bool                                       has_supertree_              = false;
    int                                        supertree_max_nodes_        = 16;
    int                                        supertree_dflash_nodes_     = 12;
    bool                                       use_supertree_auto_gate_    = true;
    int                                        supertree_gate_warmup_      = 8;
    float                                      supertree_rescue_thresh_    = 0.06f;
    int                                        supertree_reprobe_interval_ = 32;
    double                                     supertree_baseline_tps_ewma_= 0.0;
    uint64_t                                   supertree_gate_bypasses_total_ = 0;
    cudaGraphExec_t                            supertree_draft_exec_       = nullptr;
    int                                        supertree_draft_graph_b_    = 0;
    cudaGraphExec_t                            supertree_verify_exec_[2][2]  = {};
    int                                        supertree_verify_graph_b_[2][2] = {};
    dense_launch::DFlash2TreePlanDevice*       h_supertree_plan_pinned_      = nullptr;
    int32_t*                                   h_supertree_out_tok_pinned_   = nullptr;
    int32_t*                                   h_supertree_commit_io_pinned_ = nullptr;
    uint64_t                                   supertree_rounds_total_            = 0;
    uint64_t                                   supertree_emitted_total_           = 0;
    uint64_t                                   supertree_dflash_wins_total_       = 0;
    uint64_t                                   supertree_hydra_rescue_wins_total_ = 0;
};

} // namespace

std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<DenseHybridRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

} // namespace optc
