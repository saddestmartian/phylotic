// M5 2-Tier VRAM+RAM EXL3 Routed Expert Bridge for FlashNextRunner (`Agnes-3.1-Pro` 56L Path 1).
// Reuses `Tier0VramExpertPool`, `Tier1HostExpertStore`, `Tier2NvmeExpertStore`, and
// `TieredExl3MoeDispatcherT<__half>` (`OPMEv001 v2`) with 0-ULP invariance vs All-VRAM!

#include "flash_next_tiered_moe.hpp"

#include "optc/tiered_moe_cache.hpp"
#include "afmoe_tiered_moe.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace optc::fn_tiered {

struct FnTieredExl3Moe::Impl {
    optc::tiered_moe::TieredMoeShape         shape{};
    optc::tiered_moe::ExpertSlotLayout       layout{};
    optc::tiered_moe::Tier0VramExpertPool    tier0_pool;
    optc::tiered_moe::Tier1HostExpertStore   tier1_ram;
    optc::tiered_moe::Tier2NvmeExpertStore   tier2_nvme;
    optc::afmoe::TieredExl3MoeDispatcherT<__half> disp;

    bool     ram_pinned         = false;
    bool     zipf_swaps_enabled = false;
    uint64_t total_hot_hits     = 0;
    uint64_t total_cold_streams = 0;
    uint64_t total_nvme_faults  = 0;
};

FnTieredExl3Moe::FnTieredExl3Moe() : impl_(std::make_unique<Impl>()) {}
FnTieredExl3Moe::~FnTieredExl3Moe() { release(); }

void FnTieredExl3Moe::release() noexcept {
    if (!impl_) return;
    impl_->disp.release();
    impl_->tier0_pool.release();
    impl_->tier1_ram.release();
    impl_->tier2_nvme.close();
}

void FnTieredExl3Moe::init(
    const std::string& opme_path,
    int num_layers,
    int num_experts,
    int top_k,
    int hidden_dim,
    int inter_dim,
    int max_tokens
) {
    using namespace optc::tiered_moe;
    release();

    if (!impl_->tier2_nvme.open(opme_path)) {
        throw std::runtime_error("FnTieredExl3Moe: failed to open OPMEv001 expert pack '" + opme_path + "'");
    }
    const auto& hdr = impl_->tier2_nvme.header();
    if (static_cast<SlabQuantKind>(hdr.quant_kind) != SlabQuantKind::EXL3_MUL1) {
        throw std::runtime_error("FnTieredExl3Moe: expected OPMEv001 v2 EXL3_MUL1 pack for Flash-Next/Agnes-Pro");
    }

    impl_->shape.num_layers   = num_layers;
    impl_->shape.num_experts  = num_experts;
    impl_->shape.top_k        = top_k;
    impl_->shape.hidden_dim   = hidden_dim;
    impl_->shape.inter_dim    = inter_dim;
    impl_->shape.act          = MoeActivationKind::SWIGLU;
    impl_->shape.quant_kind   = SlabQuantKind::EXL3_MUL1;
    impl_->shape.exl3_bits_x2 = static_cast<int>(hdr.exl3_bits_x2);

    if (!impl_->shape.valid()) {
        throw std::runtime_error("FnTieredExl3Moe: OPMEv001 header incompatible with Flash-Next MoE geometry");
    }
    impl_->layout = ExpertSlotLayout::compute(impl_->shape);
    if (!impl_->tier2_nvme.matches_shape(impl_->shape, impl_->layout)) {
        throw std::runtime_error("FnTieredExl3Moe: OPMEv001 geometry/slab mismatch with .jane backbone");
    }

    // Reserve >= 1.5 GiB VRAM headroom + 32 ping-pong cold scratch slots + dispatcher workspace
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        throw std::runtime_error("FnTieredExl3Moe: cudaMemGetInfo failed");
    }
    const int cold_scratch_slots = 32;
    const size_t disp_ws_bytes =
        optc::afmoe::TieredExl3MoeDispatcherT<__half>::workspace_bytes(impl_->shape, max_tokens);
    const size_t disp_mid_bytes =
        static_cast<size_t>(max_tokens) * static_cast<size_t>(top_k) * static_cast<size_t>(inter_dim) * sizeof(__half);
    const size_t disp_est_bytes = disp_ws_bytes + disp_mid_bytes + (16ULL << 20);
    const size_t reserve_vram = (1536ULL << 20) +
        static_cast<size_t>(cold_scratch_slots) * static_cast<size_t>(impl_->layout.slab_bytes) +
        disp_est_bytes;
    const size_t usable_vram = (free_b > reserve_vram) ? (free_b - reserve_vram) : 0ULL;
    const size_t per_slot_all_layers = static_cast<size_t>(num_layers) * static_cast<size_t>(impl_->layout.slab_bytes);

    int vram_slots_per_layer = (per_slot_all_layers > 0)
        ? static_cast<int>(std::min<size_t>(static_cast<size_t>(num_experts), usable_vram / per_slot_all_layers))
        : 0;
    if (const char* v = std::getenv("OPTC_FN_VRAM_SLOTS"); v && *v) {
        vram_slots_per_layer = std::clamp(std::atoi(v), 0, num_experts);
    }

    if (!impl_->tier0_pool.allocate(impl_->shape, impl_->layout, vram_slots_per_layer, cold_scratch_slots, /*allocate_gpu=*/true)) {
        throw std::runtime_error("FnTieredExl3Moe: Tier0VramExpertPool allocation failed");
    }

    // Tier-1 Pinned Host RAM: Path 1 default holds ALL remaining cold experts in pinned RAM (0 SSD paging!)
    const int total_experts = num_layers * num_experts;
    const int cold_needed   = total_experts - (num_layers * vram_slots_per_layer);
    int ram_slots = std::max(cold_needed, std::min(total_experts, 64));
    if (const char* v = std::getenv("OPTC_FN_RAM_SLOTS"); v && *v) {
        ram_slots = std::max(top_k, std::atoi(v));
    } else {
        // Auto-cap at <= 28 GiB pinned RAM (leaves ~19.7 GiB for Windows/OS on 48 GB host; spills to NVMe if > 28 GiB)
        const size_t max_auto_ram_bytes = 28ULL << 30;
        const int max_auto_slots = std::max(32, static_cast<int>(max_auto_ram_bytes / static_cast<size_t>(impl_->layout.slab_bytes)));
        ram_slots = std::min(ram_slots, max_auto_slots);
    }
    ram_slots = std::min(ram_slots, total_experts);

    bool use_cuda_pinned = true;
    if (const char* v = std::getenv("OPTC_FN_RAM_PINNED"); v && std::string(v) == "0") {
        use_cuda_pinned = false;
    }
    if (ram_slots > 0) {
        if (impl_->tier1_ram.allocate(impl_->shape, impl_->layout, ram_slots, use_cuda_pinned)) {
            impl_->ram_pinned = impl_->tier1_ram.is_cuda_pinned();
            if (use_cuda_pinned && !impl_->tier1_ram.is_fully_pinned()) {
                std::fprintf(stderr,
                    "[FLASH-NEXT] INFO: Tier-1 chunked pinned RAM pinned %d/%d slots (%.2f / %.2f GiB across %d chunks); "
                    "remaining overflow slots use 4 KiB-aligned pageable RAM.\n",
                    impl_->tier1_ram.cuda_pinned_slots(), impl_->tier1_ram.capacity_slots(),
                    static_cast<double>(impl_->tier1_ram.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(impl_->tier1_ram.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    impl_->tier1_ram.num_chunks());
            }
        } else {
            if (!impl_->tier1_ram.allocate(impl_->shape, impl_->layout, ram_slots, false)) {
                throw std::runtime_error("FnTieredExl3Moe: Tier1HostExpertStore allocation failed");
            }
            impl_->ram_pinned = false;
            std::fprintf(stderr,
                "[FLASH-NEXT] WARNING: Tier-1 pinned host RAM allocation (%.2f GiB) failed; fell back to pageable RAM "
                "(async PCIe DMA overlap degraded). Set OPTC_FN_RAM_SLOTS lower to keep Tier-1 pinned.\n",
                static_cast<double>(impl_->tier1_ram.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // Preload initial hot experts [0..vram_slots_per_layer-1] into Tier-0 VRAM, and remaining cold experts into Tier-1 RAM.
    // Enable lossless 2-Tier VRAM<->RAM Zipf swap when OPTC_M5_2TIER_ZIPF=1 (default ON, =0 exact rollback)!
    const bool mirror_hot_in_ram = (impl_->tier1_ram.capacity_slots() >= total_experts);
    const bool two_tier_zipf     = m5_2tier_zipf_enabled() &&
                                   (vram_slots_per_layer > 0) &&
                                   (vram_slots_per_layer < num_experts) &&
                                   (impl_->tier1_ram.capacity_slots() > 0);
    impl_->zipf_swaps_enabled = mirror_hot_in_ram || two_tier_zipf || (impl_->tier1_ram.capacity_slots() < cold_needed);
    impl_->zipf_swaps_enabled = parse_m5_env_flag("OPTC_FN_ZIPF_SWAPS", impl_->zipf_swaps_enabled);
    uint8_t* stage_4k = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(impl_->layout.slab_bytes)));
    if (!stage_4k) throw std::bad_alloc();
    struct StageGuard { uint8_t* p; ~StageGuard() { aligned_free_4k(p); } } stage_guard{stage_4k};

    int ram_loaded = 0;
    for (int l = 0; l < num_layers; ++l) {
        for (int e = 0; e < num_experts; ++e) {
            if (e < vram_slots_per_layer) {
                uint8_t* src_buf = stage_4k;
                if (mirror_hot_in_ram) {
                    int t1_slot = -1;
                    uint8_t* dst = impl_->tier1_ram.bind_or_alloc_slot(l, e, &t1_slot);
                    if (dst != nullptr) {
                        src_buf = dst;
                        ++ram_loaded;
                    }
                }
                if (!impl_->tier2_nvme.read_expert_sync(l, e, src_buf, nullptr)) {
                    throw std::runtime_error("FnTieredExl3Moe: failed to preload hot expert from OPMEv001");
                }
                if (!impl_->tier0_pool.preload_expert_sync(l, e, e, src_buf)) {
                    throw std::runtime_error("FnTieredExl3Moe: preload_expert_sync failed");
                }
            } else if (ram_loaded < impl_->tier1_ram.capacity_slots()) {
                int t1_slot = -1;
                uint8_t* dst = impl_->tier1_ram.bind_or_alloc_slot(l, e, &t1_slot);
                if (dst != nullptr) {
                    if (!impl_->tier2_nvme.read_expert_sync(l, e, dst, nullptr)) {
                        throw std::runtime_error("FnTieredExl3Moe: failed to preload cold expert into Tier-1 RAM");
                    }
                    ++ram_loaded;
                }
            }
        }
    }

    impl_->disp.init(impl_->shape, impl_->layout, max_tokens, cold_scratch_slots);
}

void FnTieredExl3Moe::run_layer(
    int layer,
    int T,
    const __half*  d_X,
    const int32_t* d_top_idx,
    __half*        d_Y_slots,
    cudaStream_t   st_compute,
    bool           allow_zipf_swaps
) {
    optc::tiered_moe::TieredMoeStepStats st{};
    const bool eff_zipf = allow_zipf_swaps && impl_->zipf_swaps_enabled;
    impl_->disp.run_layer(
        layer, T, d_X, d_top_idx, nullptr, d_Y_slots,
        impl_->tier0_pool, impl_->tier1_ram,
        impl_->tier2_nvme.is_open() ? &impl_->tier2_nvme : nullptr,
        st_compute, eff_zipf, &st);
    impl_->total_hot_hits     += static_cast<uint64_t>(st.hot_count);
    impl_->total_cold_streams += static_cast<uint64_t>(st.cold_pcie);
    impl_->total_nvme_faults  += static_cast<uint64_t>(st.nvme_faults);
}

void FnTieredExl3Moe::reset_conversation() noexcept {
    if (!impl_) return;
    impl_->tier0_pool.reset_conversation(/*clear_resident_mappings=*/false);
}

int FnTieredExl3Moe::promote_prefill_hot_experts(cudaStream_t stream, int max_swaps_per_layer) {
    if (!impl_ || !impl_->zipf_swaps_enabled) return 0;
    return optc::tiered_moe::promote_prefill_hot_experts(
        impl_->shape.num_layers, impl_->tier0_pool, impl_->tier1_ram, stream, max_swaps_per_layer);
}

FnTieredMoeStats FnTieredExl3Moe::stats() const noexcept {
    FnTieredMoeStats s{};
    if (!impl_) return s;
    s.bits_x2             = impl_->shape.exl3_bits_x2;
    s.hot_slots_per_layer = impl_->tier0_pool.slots_per_layer();
    s.num_experts         = impl_->shape.num_experts;
    s.ram_slots           = impl_->tier1_ram.capacity_slots();
    s.ram_pinned_slots    = impl_->tier1_ram.cuda_pinned_slots();
    s.ram_chunks          = impl_->tier1_ram.num_chunks();
    s.vram_gib            = static_cast<double>(impl_->tier0_pool.vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
    s.ram_gib             = static_cast<double>(impl_->tier1_ram.allocated_bytes()) / (1024.0 * 1024.0 * 1024.0);
    s.ram_pinned_gib      = static_cast<double>(impl_->tier1_ram.cuda_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0);
    s.ram_pinned          = impl_->ram_pinned;
    s.nvme_open           = impl_->tier2_nvme.is_open();
    s.zipf_enabled        = impl_->zipf_swaps_enabled;
    s.hot_hits            = impl_->total_hot_hits;
    s.cold_streams        = impl_->total_cold_streams;
    s.nvme_faults         = impl_->total_nvme_faults;
    s.zipf_swaps          = impl_->tier0_pool.swaps_committed();
    s.bidir_swaps         = impl_->tier0_pool.bidir_swaps_committed();
    return s;
}

} // namespace optc::fn_tiered
