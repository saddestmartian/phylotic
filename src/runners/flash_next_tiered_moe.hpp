#pragma once
// Opaque Host Interface for M5 2-Tier VRAM+RAM EXL3 Routed Experts in FlashNextRunner (`Agnes-3.1-Pro` 56L Path 1).
// Keeps `src/runners/flash_next_runner.cpp` pure C++ (cl.exe) while reusing `TieredExl3MoeDispatcherT<__half>`
// and `Tier0VramExpertPool` / `Tier1HostExpertStore` / `Tier2NvmeExpertStore` (`OPMEv001 v2`) with zero duplication!

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>

namespace optc::fn_tiered {

struct FnTieredMoeStats {
    int      bits_x2             = 0;
    int      hot_slots_per_layer = 0;
    int      num_experts         = 0;
    int      ram_slots           = 0;
    int      ram_pinned_slots    = 0;
    int      ram_chunks          = 0;
    double   vram_gib            = 0.0;
    double   ram_gib             = 0.0;
    double   ram_pinned_gib      = 0.0;
    bool     ram_pinned          = false;
    bool     nvme_open           = false;
    bool     zipf_enabled        = false;
    uint64_t hot_hits            = 0;
    uint64_t cold_streams        = 0;
    uint64_t nvme_faults         = 0;
    uint64_t zipf_swaps          = 0;
    uint64_t bidir_swaps         = 0;
};

class FnTieredExl3Moe {
public:
    FnTieredExl3Moe();
    ~FnTieredExl3Moe();

    FnTieredExl3Moe(const FnTieredExl3Moe&) = delete;
    FnTieredExl3Moe& operator=(const FnTieredExl3Moe&) = delete;

    // Opens `OPMEv001 v2` EXL3 pack, auto-allocates Tier-0 VRAM hot pool + Tier-1 pinned RAM cold store,
    // preloads initial hot/cold experts, and initializes `TieredExl3MoeDispatcherT<__half>`.
    void init(
        const std::string& opme_path,
        int num_layers,
        int num_experts,
        int top_k,
        int hidden_dim,
        int inter_dim,
        int max_tokens
    );

    void release() noexcept;

    // Dispatches layer `layer`'s routed EXL3 experts for `T` tokens into `d_Y_slots[T * top_k, H]` (FP16, canonical order).
    void run_layer(
        int layer,
        int T,
        const __half*  d_X,
        const int32_t* d_top_idx,
        __half*        d_Y_slots,
        cudaStream_t   st_compute,
        bool           allow_zipf_swaps
    );

    void reset_conversation() noexcept;

    // Lever #2: Bulk-promote prefill-tracked domain-hot experts into Tier-0 VRAM right after prefill.
    int promote_prefill_hot_experts(cudaStream_t stream, int max_swaps_per_layer = 32);

    FnTieredMoeStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace optc::fn_tiered
