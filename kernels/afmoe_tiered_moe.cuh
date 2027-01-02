#pragma once
// Phylotic M5 Tiered-MoE EXL3 Dispatcher (`kernels/afmoe_tiered_moe.cuh`)
//
// Coordinates Tier-0 (VRAM Hot-Expert Pool), Tier-1 (Pinned Host RAM), and optional Tier-2
// (Direct IOCP NVMe `OPMEv001 v2`) for `EXL3_MUL1` routed experts using Phylotic's existing
// zero-spill Blackwell `exl3_mul1_moe_csr_gate_up_swiglu` + `exl3_mul1_moe_csr_gemm` kernels!
//
// Execution Modes (all share the exact same canonical `[T, top_k, H]` slot output -> 0-ULP parity):
//   - Path B (All-VRAM): `pool.slots_per_layer() == E` -> 100% hot wave, zero PCIe traffic!
//   - Path A (2-Tier VRAM + Pinned RAM): hot wave runs on `st_compute` overlapped with async H2D
//     of cold experts on `st_copy_` into double-buffered ping-pong `d_cold_scratch_`!
//   - 3-Tier (VRAM + RAM + NVMe `OPMEv001 v2`): cold misses fault from NVMe into pinned Tier-1
//     slots (refcount-pinned until H2D completes) before streaming into `d_cold_scratch_`.

#include "exl3_mul1_gemm.cuh"
#include "optc/tiered_moe_cache.hpp"
#ifdef OPTC_EXL3_CODEBOOK_MCG
#include "optc/exl3_mcg_cpu_exec.hpp"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef OPTC_EXL3_CODEBOOK_MCG
namespace optc::afmoe_mcg {
namespace exl3_impl = optc::kernels::exl3_mcg;
#else
namespace optc::afmoe {
namespace exl3_impl = optc::kernels::exl3;
#endif

// Lever #3: 1-block zero-spill zero-copy mapped top_idx + generation signal kernel.
// Copies `count` router indices into pinned mapped host memory, issues `__threadfence_system()`,
// and publishes monotonic `gen` to host-polled volatile flag (`0 B` spills/stack/SMEM, `0 [R+UR]`).
static __global__ __launch_bounds__(64, 1)
void m5_copy_top_idx_and_signal_kernel(
    const int32_t* __restrict__ d_top_idx,
    int32_t*       __restrict__ d_mapped_top_idx,
    volatile uint64_t*          d_mapped_gen,
    int                         count,
    uint64_t                    gen
) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < count; i += 64) {
        d_mapped_top_idx[i] = d_top_idx[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *d_mapped_gen = gen;
        __threadfence_system();
    }
}

template <typename ActT = __nv_bfloat16>
class TieredExl3MoeDispatcherT {
public:
    static constexpr int kNumMetaBufs = 3; // 0 = hot wave, 1..2 = ping-pong cold waves

    TieredExl3MoeDispatcherT() = default;
    ~TieredExl3MoeDispatcherT() { release(); }

    TieredExl3MoeDispatcherT(const TieredExl3MoeDispatcherT&) = delete;
    TieredExl3MoeDispatcherT& operator=(const TieredExl3MoeDispatcherT&) = delete;

    static size_t workspace_bytes(const optc::tiered_moe::TieredMoeShape& shape, int max_tokens) noexcept {
        const int max_slots = max_tokens * shape.top_k;
        // Split-K partials are only needed for decode/verify (`T <= 64`, `slots <= 640`); large-T prefill uses
        // INT8-TC BM=64 (`max_slots * max(H, I) + 8 MiB`) or X_had (`max_slots * max(H, I) * 2 + 8 MiB`).
        const int sk_slots  = (std::min)(max_slots, 640);
        const size_t ws_gu  = exl3_impl::moe_workspace_bytes(sk_slots, shape.hidden_dim, shape.inter_dim, 8);
        const size_t ws_dn  = exl3_impl::moe_workspace_bytes(sk_slots, shape.inter_dim, shape.hidden_dim, 8);
        const size_t max_d  = static_cast<size_t>((std::max)(shape.hidden_dim, shape.inter_dim));
#ifdef OPTC_EXL3_CODEBOOK_MCG
        // MCG routes gate+up through zero-spill dual-X_had prerot for all T (needs 2 * max_slots * H * sizeof(half) + scratch)
        const size_t ws_pf  = 2ULL * static_cast<size_t>(max_slots) * max_d * sizeof(half) + (8ULL << 20);
#else
        const size_t ws_pf  = static_cast<size_t>(max_slots) * max_d * sizeof(half) + (8ULL << 20);
#endif
        return (std::max)((std::max)(ws_gu, ws_dn), ws_pf);
    }

    void init(
        const optc::tiered_moe::TieredMoeShape& shape,
        const optc::tiered_moe::ExpertSlotLayout& layout,
        int max_tokens,
        int cold_scratch_slots
    ) {
        release();
#ifdef OPTC_EXL3_CODEBOOK_MCG
        constexpr auto kExpectedQuant = optc::tiered_moe::SlabQuantKind::EXL3_MCG;
#else
        constexpr auto kExpectedQuant = optc::tiered_moe::SlabQuantKind::EXL3_MUL1;
#endif
        if (!shape.valid() || shape.quant_kind != kExpectedQuant ||
            max_tokens <= 0 || cold_scratch_slots < 2) {
            throw std::invalid_argument("TieredExl3MoeDispatcher::init: invalid shape or scratch capacity");
        }
        shape_  = shape;
        layout_ = layout;
        max_T_  = max_tokens;
        max_slots_ = max_T_ * shape_.top_k;
        max_active_ = (std::min)(shape_.num_experts, max_slots_);
        half_scratch_ = (std::max)(1, cold_scratch_slots / 2);
        bounce_per_ping_ = (std::min)(half_scratch_, 8);

        try {
            ck(cudaStreamCreateWithFlags(&st_copy_, cudaStreamNonBlocking), "create st_copy");
            ck(cudaEventCreateWithFlags(&ev_hot_meta_done_, cudaEventDisableTiming), "ev_hot_meta_done");
            hot_meta_used_   = false;
            ping_used_[0]    = false;
            ping_used_[1]    = false;
            next_start_ping_ = 0;
            for (int b = 0; b < 2; ++b) {
                ck(cudaEventCreateWithFlags(&ev_h2d_done_[b], cudaEventDisableTiming), "ev_h2d_done");
                ck(cudaEventCreateWithFlags(&ev_comp_done_[b], cudaEventDisableTiming), "ev_comp_done");
            }

            // Compute EXL3 GEMM workspace via shared helper (matches FnTieredExl3Moe::init VRAM reserve byte-for-byte)
            ws_bytes_ = workspace_bytes(shape_, max_T_);
            ck(cudaMalloc(&d_ws_, ws_bytes_), "malloc d_ws");

            ck(cudaMalloc(&d_mid_, static_cast<size_t>(max_slots_) * static_cast<size_t>(shape_.inter_dim) * sizeof(ActT)),
               "malloc d_mid");

            // Host pinned (and zero-copy mapped when supported) top_idx + generation flag for Lever #3
            int dev_id = 0, can_map = 0;
            if (cudaGetDevice(&dev_id) == cudaSuccess &&
                cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev_id) == cudaSuccess &&
                can_map != 0) {
                ck(cudaHostAlloc(&h_top_idx_, static_cast<size_t>(max_slots_) * sizeof(int32_t), cudaHostAllocMapped),
                   "hostAlloc mapped h_top_idx");
                void* flag_raw = nullptr;
                ck(cudaHostAlloc(&flag_raw, sizeof(uint64_t), cudaHostAllocMapped), "hostAlloc mapped h_flag");
                h_flag_mapped_ = static_cast<volatile uint64_t*>(flag_raw);
                *h_flag_mapped_ = 0ULL;
                void* d_idx_p = nullptr;
                void* d_flg_p = nullptr;
                ck(cudaHostGetDevicePointer(&d_idx_p, h_top_idx_, 0), "getDevPtr h_top_idx");
                ck(cudaHostGetDevicePointer(&d_flg_p, flag_raw, 0), "getDevPtr h_flag");
                d_top_idx_mapped_ = static_cast<int32_t*>(d_idx_p);
                d_flag_mapped_    = static_cast<volatile uint64_t*>(d_flg_p);
                mapped_gen_       = 0ULL;
                mapped_poll_ready_ = true;
            } else {
                ck(cudaHostAlloc(&h_top_idx_, static_cast<size_t>(max_slots_) * sizeof(int32_t), cudaHostAllocDefault),
                   "hostAlloc h_top_idx");
                mapped_poll_ready_ = false;
            }

            // Allocate 3 sets of device+pinned-host CSR + pointer tables (hot + 2x cold ping-pong)
            for (int b = 0; b < kNumMetaBufs; ++b) {
                auto& m = meta_[b];
                const int max_u = (b == 0) ? max_active_ : (std::min)(max_active_, half_scratch_);
                m.max_u = max_u;
                ck(cudaMalloc(&m.d_u_active, sizeof(int32_t)), "d_u_active");
                ck(cudaMalloc(&m.d_active_exp, static_cast<size_t>(max_u) * sizeof(int32_t)), "d_active_exp");
                ck(cudaMalloc(&m.d_tok_offsets, static_cast<size_t>(max_u + 1) * sizeof(int32_t)), "d_tok_offsets");
                ck(cudaMalloc(&m.d_tok_ids, static_cast<size_t>(max_slots_) * sizeof(int32_t)), "d_tok_ids");
                ck(cudaMalloc(&m.d_id_slots, static_cast<size_t>(max_slots_) * sizeof(int32_t)), "d_id_slots");
                ck(cudaMalloc(&m.d_out_rows, static_cast<size_t>(max_slots_) * sizeof(int32_t)), "d_out_rows");

                ck(cudaMalloc(&m.d_gate_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*)), "d_gate_t");
                ck(cudaMalloc(&m.d_gate_suh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_gate_suh");
                ck(cudaMalloc(&m.d_gate_svh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_gate_svh");
                ck(cudaMalloc(&m.d_up_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*)), "d_up_t");
                ck(cudaMalloc(&m.d_up_suh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_up_suh");
                ck(cudaMalloc(&m.d_up_svh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_up_svh");
                ck(cudaMalloc(&m.d_down_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*)), "d_down_t");
                ck(cudaMalloc(&m.d_down_suh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_down_suh");
                ck(cudaMalloc(&m.d_down_svh, static_cast<size_t>(max_u) * sizeof(const half*)), "d_down_svh");

                // Pinned host mirrors for async H2D without host stalls
                ck(cudaHostAlloc(&m.h_u_active, sizeof(int32_t), cudaHostAllocDefault), "h_u_active");
                ck(cudaHostAlloc(&m.h_active_exp, static_cast<size_t>(max_u) * sizeof(int32_t), cudaHostAllocDefault), "h_active_exp");
                ck(cudaHostAlloc(&m.h_tok_offsets, static_cast<size_t>(max_u + 1) * sizeof(int32_t), cudaHostAllocDefault), "h_tok_offsets");
                ck(cudaHostAlloc(&m.h_tok_ids, static_cast<size_t>(max_slots_) * sizeof(int32_t), cudaHostAllocDefault), "h_tok_ids");
                ck(cudaHostAlloc(&m.h_out_rows, static_cast<size_t>(max_slots_) * sizeof(int32_t), cudaHostAllocDefault), "h_out_rows");

                ck(cudaHostAlloc(&m.h_gate_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*), cudaHostAllocDefault), "h_gate_t");
                ck(cudaHostAlloc(&m.h_gate_suh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_gate_suh");
                ck(cudaHostAlloc(&m.h_gate_svh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_gate_svh");
                ck(cudaHostAlloc(&m.h_up_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*), cudaHostAllocDefault), "h_up_t");
                ck(cudaHostAlloc(&m.h_up_suh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_up_suh");
                ck(cudaHostAlloc(&m.h_up_svh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_up_svh");
                ck(cudaHostAlloc(&m.h_down_t, static_cast<size_t>(max_u) * sizeof(const uint16_t*), cudaHostAllocDefault), "h_down_t");
                ck(cudaHostAlloc(&m.h_down_suh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_down_suh");
                ck(cudaHostAlloc(&m.h_down_svh, static_cast<size_t>(max_u) * sizeof(const half*), cudaHostAllocDefault), "h_down_svh");

                std::vector<int32_t> id_vec(static_cast<size_t>(max_slots_));
                for (int i = 0; i < max_slots_; ++i) id_vec[static_cast<size_t>(i)] = i;
                ck(cudaMemcpy(m.d_id_slots, id_vec.data(), id_vec.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                   "init d_id_slots");
                for (int i = 0; i < max_u; ++i) m.h_active_exp[i] = i;
                ck(cudaMemcpy(m.d_active_exp, m.h_active_exp, static_cast<size_t>(max_u) * sizeof(int32_t), cudaMemcpyHostToDevice),
                   "init d_active_exp");
            }

            exp_buckets_.resize(static_cast<size_t>(shape_.num_experts));
            initialized_ = true;
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        if (st_copy_) {
            (void)cudaStreamSynchronize(st_copy_);
        }
        if (ev_hot_meta_done_) {
            (void)cudaEventDestroy(ev_hot_meta_done_);
            ev_hot_meta_done_ = nullptr;
        }
        hot_meta_used_   = false;
        ping_used_[0]    = false;
        ping_used_[1]    = false;
        next_start_ping_ = 0;
        for (int b = 0; b < 2; ++b) {
            if (ev_h2d_done_[b])  { (void)cudaEventDestroy(ev_h2d_done_[b]);  ev_h2d_done_[b]  = nullptr; }
            if (ev_comp_done_[b]) { (void)cudaEventDestroy(ev_comp_done_[b]); ev_comp_done_[b] = nullptr; }
        }
        for (int b = 0; b < kNumMetaBufs; ++b) {
            auto& m = meta_[b];
            auto fdev = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
            auto fhst = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
            fdev(m.d_u_active); fdev(m.d_active_exp); fdev(m.d_tok_offsets);
            fdev(m.d_tok_ids);  fdev(m.d_id_slots);   fdev(m.d_out_rows);
            fdev(m.d_gate_t);   fdev(m.d_gate_suh);   fdev(m.d_gate_svh);
            fdev(m.d_up_t);     fdev(m.d_up_suh);     fdev(m.d_up_svh);
            fdev(m.d_down_t);   fdev(m.d_down_suh);   fdev(m.d_down_svh);
            fhst(m.h_u_active); fhst(m.h_active_exp); fhst(m.h_tok_offsets);
            fhst(m.h_tok_ids);  fhst(m.h_out_rows);
            fhst(m.h_gate_t);   fhst(m.h_gate_suh);   fhst(m.h_gate_svh);
            fhst(m.h_up_t);     fhst(m.h_up_suh);     fhst(m.h_up_svh);
            fhst(m.h_down_t);   fhst(m.h_down_suh);   fhst(m.h_down_svh);
            m.max_u = 0;
        }
        if (h_bounce_raw_)  { (void)cudaFreeHost(h_bounce_raw_); h_bounce_raw_ = nullptr; }
        h_bounce_aligned_    = nullptr;
        bounce_alloc_failed_ = false;
        bounce_per_ping_     = 0;
        bounce_pool_.reset();
        if (h_flag_mapped_) { (void)cudaFreeHost(const_cast<uint64_t*>(h_flag_mapped_)); h_flag_mapped_ = nullptr; }
        d_flag_mapped_     = nullptr;
        d_top_idx_mapped_  = nullptr;
        mapped_gen_        = 0ULL;
        mapped_poll_ready_ = false;
        if (h_top_idx_) { (void)cudaFreeHost(h_top_idx_); h_top_idx_ = nullptr; }
        if (d_mid_)     { (void)cudaFree(d_mid_);         d_mid_     = nullptr; }
        if (d_ws_)      { (void)cudaFree(d_ws_);          d_ws_      = nullptr; }
        if (st_copy_)   { (void)cudaStreamDestroy(st_copy_); st_copy_ = nullptr; }
#ifdef OPTC_EXL3_CODEBOOK_MCG
        if (st_cpu_xfer_)     { (void)cudaStreamSynchronize(st_cpu_xfer_); }
        if (ev_x_ready_)      { (void)cudaEventDestroy(ev_x_ready_);      ev_x_ready_      = nullptr; }
        if (ev_cpu_h2d_done_) { (void)cudaEventDestroy(ev_cpu_h2d_done_); ev_cpu_h2d_done_ = nullptr; }
        if (st_cpu_xfer_)     { (void)cudaStreamDestroy(st_cpu_xfer_);    st_cpu_xfer_     = nullptr; }
        if (h_x_cpu_)         { (void)cudaFreeHost(h_x_cpu_);             h_x_cpu_         = nullptr; }
        if (h_y_cpu_)         { (void)cudaFreeHost(h_y_cpu_);             h_y_cpu_         = nullptr; }
        cpu_h2d_used_ = false;
        cpu_exec_.reset();
#endif
        ws_bytes_              = 0;
        bounce_copies_         = 0;
        mapped_poll_hits_      = 0;
        mapped_poll_fallbacks_ = 0;
        deferred_unpins_       = 0;
        initialized_           = false;
    }

    uint64_t bounce_copies() const noexcept { return bounce_copies_; }
    uint64_t mapped_poll_hits() const noexcept { return mapped_poll_hits_; }
    uint64_t mapped_poll_fallbacks() const noexcept { return mapped_poll_fallbacks_; }
    uint64_t deferred_unpins() const noexcept { return deferred_unpins_; }

    // Dispatches `layer`'s routed EXL3 experts for `T` tokens into `d_Y_slots[T * top_k, H]` (ActT).
    // Strict 0-ULP invariance across All-VRAM, 2-Tier VRAM+RAM, and 3-Tier VRAM+RAM+NVMe!
    void run_layer(
        int layer,
        int T,
        const ActT*          d_X,        // [T, H]
        const int32_t*       d_top_idx,  // [T, top_k] on device (or pass h_top_idx_opt != nullptr to skip D2H)
        const int32_t*       h_top_idx_opt,
        ActT*                d_Y_slots,  // [T * top_k, H] output (canonical slot order!)
        optc::tiered_moe::Tier0VramExpertPool&  pool,
        optc::tiered_moe::Tier1HostExpertStore& tier1,
        optc::tiered_moe::Tier2NvmeExpertStore* tier2_opt,
        cudaStream_t         st_compute,
        bool                 allow_zipf_swaps = true,
        optc::tiered_moe::TieredMoeStepStats* out_stats = nullptr
    ) {
        if (out_stats) *out_stats = optc::tiered_moe::TieredMoeStepStats{};
        if (!initialized_ || T <= 0 || T > max_T_) {
            throw std::invalid_argument("TieredExl3MoeDispatcher::run_layer: invalid state or T");
        }
        if (pool.cold_scratch_slots() < 2 * half_scratch_) {
            throw std::invalid_argument("TieredExl3MoeDispatcher::run_layer: pool cold_scratch_slots smaller than dispatcher");
        }

        const int K = shape_.top_k;
        const int total_slots = T * K;
        const bool use_mapped_poll = optc::tiered_moe::m5_mapped_poll_enabled();
        const bool use_avx2_bounce = optc::tiered_moe::m5_avx2_bounce_enabled();

        const int32_t* h_idx = h_top_idx_opt;
        if (h_idx == nullptr) {
            if (use_mapped_poll && mapped_poll_ready_ && T <= 8) {
                const uint64_t target_gen = ++mapped_gen_;
                m5_copy_top_idx_and_signal_kernel<<<1, 64, 0, st_compute>>>(
                    d_top_idx, d_top_idx_mapped_, d_flag_mapped_, total_slots, target_gen);
                ck(cudaGetLastError(), "launch m5_copy_top_idx_and_signal_kernel");
                // Kick WDDM user-mode command buffer immediately without blocking!
                const cudaError_t q0 = cudaStreamQuery(st_compute);
                if (q0 != cudaSuccess && q0 != cudaErrorNotReady) {
                    ck(q0, "cudaStreamQuery kick top_idx");
                }
                bool done = (q0 == cudaSuccess);
                if (!done) {
                    constexpr int kMaxSpins = 20000000;
                    for (int sp = 0; sp < kMaxSpins; ++sp) {
                        if (*h_flag_mapped_ >= target_gen) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            done = true;
                            break;
                        }
                        if ((sp & 4095) == 4095) {
                            const cudaError_t pq = cudaStreamQuery(st_compute);
                            if (pq == cudaSuccess) {
                                done = true;
                                break;
                            }
                            if (pq != cudaErrorNotReady) {
                                ck(pq, "cudaStreamQuery poll top_idx");
                            }
                        }
#if OPTC_TMOE_X86_64
                        _mm_pause();
#endif
                    }
                }
                if (!done) {
                    ck(cudaStreamSynchronize(st_compute), "fallback sync top_idx");
                    ++mapped_poll_fallbacks_;
                } else {
                    ++mapped_poll_hits_;
                }
            } else {
                ck(cudaMemcpyAsync(h_top_idx_, d_top_idx, static_cast<size_t>(total_slots) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st_compute), "D2H top_idx");
                ck(cudaStreamSynchronize(st_compute), "sync top_idx");
            }
            h_idx = h_top_idx_;
        }

        // Reclaim any completed deferred Tier-1 unpins via non-blocking cudaEventQuery
        tier1.poll_deferred_unpins();

        // Validate every expert id BEFORE touching `exp_buckets_` so throw never leaves dirty state.
        // Negative sentinels (`e == -1`) are allowed as masked/pruned slots (e.g. N10 sparse prefill, weight == 0).
        for (int s = 0; s < total_slots; ++s) {
            const int e = h_idx[s];
            if (e < -1 || e >= shape_.num_experts) {
                throw std::runtime_error("TieredExl3MoeDispatcher: expert id out of range");
            }
        }

        // Poll any completed verify-time Zipf swaps BEFORE classifying hot vs cold.
        // If a lossless bidirectional swap for THIS exact layer is still in-flight (e.g. tight 1-layer
        // loop; 0 us wait on multi-layer decode), drain only this layer's swap so neither E_in nor E_out
        // can ever miss RAM!
        int swaps_done = pool.poll_and_commit_swaps();
        if (pool.has_inflight_bidir_swap(layer)) {
            swaps_done += pool.flush_layer_swaps(layer);
        }
        if (out_stats) out_stats->swaps_done = swaps_done;

        // Record routing frequency for Zipf promotion
        pool.tracker().record_access(layer, h_idx, total_slots, nullptr);

        // Group canonical slots (tok, k) by unique expert id
        touched_exps_.clear();
        for (int s = 0; s < total_slots; ++s) {
            const int e = h_idx[s];
            if (e < 0) continue;
            auto& b = exp_buckets_[static_cast<size_t>(e)];
            if (b.empty()) touched_exps_.push_back(e);
            b.push_back(s);
        }

        hot_exps_.clear();
        cold_exps_.clear();
        for (int e : touched_exps_) {
            const int vslot = pool.lookup_hot_slot(layer, e);
            if (vslot >= 0) {
                hot_exps_.push_back({e, vslot});
            } else {
                cold_exps_.push_back(e);
            }
        }

        if (out_stats) {
            out_stats->hot_count = static_cast<int>(hot_exps_.size());
            out_stats->cold_pcie = static_cast<int>(cold_exps_.size());
        }

        const bool had_any_cold = !cold_exps_.empty();
#ifdef OPTC_EXL3_CODEBOOK_MCG
        cpu_cold_exps_.clear();
        cpu_t1_slots_.clear();
        cpu_slab_ptrs_.clear();
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            if (T == 1 && !cold_exps_.empty()) {
                optc::exl3_cpu::partition_cold_for_cpu_t1(
                    layer, shape_, layout_, tier1, cold_exps_,
                    cpu_cold_exps_, cpu_t1_slots_, cpu_slab_ptrs_);
                if (!cpu_cold_exps_.empty()) {
                    ensure_cpu_cold_resources();
                    if (out_stats) {
                        out_stats->cold_cpu  = static_cast<int>(cpu_cold_exps_.size());
                        out_stats->cold_pcie = static_cast<int>(cold_exps_.size());
                    }
                }
            }
        }
#endif

        // --------------------------------------------------------------------
        // Helper: resolve & pin a cold batch in Tier-1 RAM (faulting from Tier-2 NVMe if needed),
        // then launch async H2D into ping-pong buffer `ping` (`0` or `1`) on `st_copy_`!
        // --------------------------------------------------------------------
        struct PinnedBatch {
            std::vector<int> t1_slots;
            int              batch_begin = 0;
            int              u_cnt       = 0;
            int              s_cnt       = 0;
            bool             active      = false;
        };
        std::array<PinnedBatch, 2> batches{};

        // Exception-safe RAII cleanup: always clear buckets and release any Tier-1 DMA/CPU pins on unwind
        struct RunCleanupGuard {
            TieredExl3MoeDispatcherT* self;
            optc::tiered_moe::Tier1HostExpertStore& t1;
            std::array<PinnedBatch, 2>& b;
            cudaStream_t st_comp;
            bool committed = false;
            ~RunCleanupGuard() {
                if (!committed) {
                    if (self->st_copy_) (void)cudaStreamSynchronize(self->st_copy_);
                    if (st_comp)        (void)cudaStreamSynchronize(st_comp);
#ifdef OPTC_EXL3_CODEBOOK_MCG
                    if (self->st_cpu_xfer_) (void)cudaStreamSynchronize(self->st_cpu_xfer_);
                    for (int s : self->cpu_t1_slots_) t1.unpin_slot(s);
                    self->cpu_t1_slots_.clear();
                    self->cpu_cold_exps_.clear();
                    self->cpu_slab_ptrs_.clear();
#endif
                    for (int i = 0; i < 2; ++i) {
                        for (int s : b[i].t1_slots) {
                            if (s >= 0) t1.unpin_slot(s);
                        }
                        b[i].t1_slots.clear();
                        b[i].active = false;
                    }
                    t1.poll_deferred_unpins();
                    for (int e : self->touched_exps_) {
                        self->exp_buckets_[static_cast<size_t>(e)].clear();
                    }
                }
            }
        } cleanup_guard{this, tier1, batches, st_compute, false};

        const int max_batch_u = (tier1.capacity_slots() > 0)
            ? (std::min)(half_scratch_, (std::max)(1, tier1.capacity_slots() / 2))
            : 0;

        auto launch_cold_h2d = [&](int batch_begin, int ping) {
            if (max_batch_u <= 0) {
                throw std::runtime_error("TieredExl3MoeDispatcher: Tier-1 RAM store has zero capacity");
            }
            const int u_cnt = (std::min)(max_batch_u, static_cast<int>(cold_exps_.size()) - batch_begin);
            if (u_cnt <= 0) return;

            auto& pb = batches[ping];
            pb.t1_slots.clear();
            pb.t1_slots.reserve(static_cast<size_t>(u_cnt));

            // 1) Resolve every cold expert into Tier-1 RAM (pinning each slot during DMA!)
            nvme_reqs_.clear();
            nvme_reserved_.clear();
            std::vector<int> batch_t1(static_cast<size_t>(u_cnt), -1);

            for (int u = 0; u < u_cnt; ++u) {
                const int e = cold_exps_[static_cast<size_t>(batch_begin + u)];
                const int t1_slot = tier1.find_slot(layer, e);
                if (t1_slot >= 0) {
                    if (!tier1.pin_slot(t1_slot)) {
                        for (const auto& rs : nvme_reserved_) tier1.abort_reserved_slot(rs.t1_slot);
                        throw std::runtime_error("TieredExl3MoeDispatcher: failed to pin Tier-1 slot");
                    }
                    batch_t1[static_cast<size_t>(u)] = t1_slot;
                    pb.t1_slots.push_back(t1_slot);
                } else {
                    if (tier2_opt == nullptr || !tier2_opt->is_open()) {
                        for (const auto& rs : nvme_reserved_) tier1.abort_reserved_slot(rs.t1_slot);
                        throw std::runtime_error("TieredExl3MoeDispatcher: expert missed Tier-1 RAM and no Tier-2 NVMe pack is open");
                    }
                    int rslot = tier1.reserve_unmapped_slot();
                    if (rslot < 0) {
                        // Drain deferred Tier-1 unpins and/or opposite ping-pong H2D (NOT compute: GPU scratch
                        // still holds its slabs!) so host Tier-1 pins can be released cleanly.
                        tier1.drain_all_deferred_unpins();
                        const int other = 1 - ping;
                        if (batches[other].active && !batches[other].t1_slots.empty()) {
                            ck(cudaEventSynchronize(ev_h2d_done_[other]), "drain other ping for Tier-1 pin");
                            for (int s : batches[other].t1_slots) {
                                if (s >= 0) tier1.unpin_slot(s);
                            }
                            batches[other].t1_slots.clear();
                        }
                        rslot = tier1.reserve_unmapped_slot();
                    }
                    if (rslot < 0) {
                        // Also drain any background verify-time Zipf swaps holding Tier-1 source pins
                        const int flushed = pool.flush_swaps();
                        if (out_stats) out_stats->swaps_done += flushed;
                        rslot = tier1.reserve_unmapped_slot();
                    }
                    if (rslot < 0) {
                        for (const auto& rs : nvme_reserved_) tier1.abort_reserved_slot(rs.t1_slot);
                        throw std::runtime_error("TieredExl3MoeDispatcher: Tier-1 RAM exhausted (all slots pinned)");
                    }
                    batch_t1[static_cast<size_t>(u)] = rslot;
                    nvme_reserved_.push_back({u, e, rslot});
                    nvme_reqs_.push_back(optc::tiered_moe::Tier2NvmeReadReq{layer, e, tier1.slot_ptr(rslot)});
                }
            }

            if (!nvme_reqs_.empty()) {
                if (!tier2_opt->read_experts_batch(nvme_reqs_.data(), nvme_reqs_.size(), 4, nullptr)) {
                    for (const auto& rs : nvme_reserved_) tier1.abort_reserved_slot(rs.t1_slot);
                    throw std::runtime_error("TieredExl3MoeDispatcher: Tier-2 NVMe batch read failed");
                }
                for (const auto& rs : nvme_reserved_) {
                    tier1.commit_reserved_slot(rs.t1_slot, layer, rs.expert_id);
                    pb.t1_slots.push_back(rs.t1_slot);
                }
                if (out_stats) out_stats->nvme_faults += static_cast<int>(nvme_reqs_.size());
            }

            // 2) Wait until prior compute (in this or previous run_layer call!) finished using this
            //    ping-pong scratch half AND prior H2D finished reading `meta_[1 + ping]` / `bounce_[ping]`!
            if (ping_used_[ping]) {
                ck(cudaStreamWaitEvent(st_copy_, ev_comp_done_[ping], 0), "st_copy wait ev_comp_done");
                if (!use_mapped_poll) {
                    ck(cudaEventSynchronize(ev_h2d_done_[ping]), "host sync prior ping meta H2D");
                } else {
                    const cudaError_t q = cudaEventQuery(ev_h2d_done_[ping]);
                    if (q == cudaErrorNotReady) {
                        ck(cudaEventSynchronize(ev_h2d_done_[ping]), "host sync prior ping meta H2D");
                    } else if (q != cudaSuccess) {
                        ck(q, "query prior ping meta H2D");
                    }
                }
            }

            // 3) Launch async H2D of all `u_cnt` cold slabs + populate pointer tables & CSR metadata.
            //    Lever #1b: Launch ALL pinned slabs FIRST (starts PCIe DMA immediately!), then copy any
            //    pageable slabs in parallel via AVX2 non-temporal copy into pinned bounce staging while
            //    PCIe DMA is busy, and launch pinned async H2D from the bounce slot!
            auto& m = meta_[1 + ping];
            int s_cursor = 0;
            m.h_tok_offsets[0] = 0;
            const int scratch_base_slot = ping * half_scratch_;
            const size_t slab_b = static_cast<size_t>(layout_.slab_bytes);
            pageable_jobs_.clear();

            for (int u = 0; u < u_cnt; ++u) {
                const int e       = cold_exps_[static_cast<size_t>(batch_begin + u)];
                const int t1_slot = batch_t1[static_cast<size_t>(u)];
                uint8_t* d_slab   = pool.cold_scratch_slot_ptr(scratch_base_slot + u);

                if (!use_avx2_bounce || tier1.is_slot_pinned(t1_slot)) {
                    const uint8_t* h_slab = tier1.slot_ptr(t1_slot);
                    ck(cudaMemcpyAsync(d_slab, h_slab, slab_b, cudaMemcpyHostToDevice, st_copy_),
                       "H2D cold EXL3 slab");
                } else {
                    pageable_jobs_.push_back(PageableBounceJob{u, t1_slot, d_slab});
                }

                bind_slab_ptrs(m, u, d_slab);
                const auto& slots = exp_buckets_[static_cast<size_t>(e)];
                for (int slot_id : slots) {
                    m.h_tok_ids[s_cursor]  = slot_id / K;
                    m.h_out_rows[s_cursor] = slot_id;
                    ++s_cursor;
                }
                m.h_tok_offsets[u + 1] = s_cursor;
            }

            if (!pageable_jobs_.empty()) {
                if (ensure_bounce_allocated()) {
                    int b_idx = 0;
                    for (const auto& job : pageable_jobs_) {
                        if (b_idx >= bounce_per_ping_) {
                            ck(cudaStreamSynchronize(st_copy_), "flush pinned bounce ring");
                            b_idx = 0;
                        }
                        uint8_t* b_ptr = bounce_slot_ptr(ping * bounce_per_ping_ + b_idx++);
                        optc::tiered_moe::parallel_copy_to_pinned_avx2(
                            *bounce_pool_, b_ptr, tier1.slot_ptr(job.t1_slot), slab_b);
                        ck(cudaMemcpyAsync(job.d_slab, b_ptr, slab_b, cudaMemcpyHostToDevice, st_copy_),
                           "H2D bounced cold EXL3 slab");
                        ++bounce_copies_;
                        // CPU copy from Tier-1 pageable slot is complete; release its Tier-1 pin immediately!
                        for (int& ps : pb.t1_slots) {
                            if (ps == job.t1_slot) {
                                tier1.unpin_slot(ps);
                                ps = -1;
                                break;
                            }
                        }
                    }
                } else {
                    for (const auto& job : pageable_jobs_) {
                        ck(cudaMemcpyAsync(job.d_slab, tier1.slot_ptr(job.t1_slot), slab_b,
                                           cudaMemcpyHostToDevice, st_copy_), "H2D cold EXL3 slab (fallback)");
                    }
                }
            }

            // Lever #3: Transfer any remaining direct-DMA Tier-1 pins to Tier-1's deferred unpin ring
            // BEFORE `ev_h2d_done_[ping]` so `st_compute` completion strictly guarantees unpin readiness!
            if (use_mapped_poll) {
                direct_dma_slots_.clear();
                for (int s : pb.t1_slots) {
                    if (s >= 0) direct_dma_slots_.push_back(s);
                }
                if (direct_dma_slots_.empty()) {
                    pb.t1_slots.clear();
                    ++deferred_unpins_;
                } else if (tier1.defer_unpin_on_stream(st_copy_, direct_dma_slots_.data(), direct_dma_slots_.size())) {
                    pb.t1_slots.clear();
                    ++deferred_unpins_;
                }
            }

            *m.h_u_active = u_cnt;
            upload_meta_async(m, u_cnt, s_cursor, st_copy_);
            ck(cudaEventRecord(ev_h2d_done_[ping], st_copy_), "record ev_h2d_done");

            pb.batch_begin = batch_begin;
            pb.u_cnt       = u_cnt;
            pb.s_cnt       = s_cursor;
            pb.active      = true;
        };

        // NOTE: Do NOT reset `ping_used_[0..1]` here! They persist across back-to-back async
        // `run_layer()` calls so `st_copy_` always waits on prior `ev_comp_done_[ping]` before
        // overwriting `d_cold_scratch_`! Alternating `start_ping` avoids false cross-layer stalls.

        // Kick off tiny 6 KiB D2H of `d_X` for simultaneous CPU-AVX2 cold execution BEFORE Hot Wave!
#ifdef OPTC_EXL3_CODEBOOK_MCG
        bool cpu_cold_pending = false;
        if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
            if (!cpu_cold_exps_.empty()) {
                if (cpu_h2d_used_) {
                    ck(cudaEventSynchronize(ev_cpu_h2d_done_), "sync prior cpu H2D");
                }
                ck(cudaEventRecord(ev_x_ready_, st_compute), "record ev_x_ready");
                ck(cudaStreamWaitEvent(st_cpu_xfer_, ev_x_ready_, 0), "st_cpu_xfer wait ev_x_ready");
                ck(cudaMemcpyAsync(h_x_cpu_, d_X, static_cast<size_t>(shape_.hidden_dim) * sizeof(ActT),
                                   cudaMemcpyDeviceToHost, st_cpu_xfer_), "D2H x_cpu");
                (void)cudaStreamQuery(st_cpu_xfer_); // Flush 6 KiB D2H immediately while host prepares meta!
                cpu_cold_pending = true;
            }
        }
        auto run_cpu_cold_now = [&]() {
            if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
                if (!cpu_cold_pending) return;
                cpu_cold_pending = false;
                // Critical WDDM flush: kick BOTH `st_copy_` (PCIe cold H2D) and `st_compute` (Hot +
                // PCIe cold waves) to the GPU hardware queue BEFORE entering CPU execution so GPU
                // and CPU execute 100% simultaneously instead of serializing behind WDDM batching!
                if (st_copy_) (void)cudaStreamQuery(st_copy_);
                (void)cudaStreamQuery(st_compute);
                ck(cudaStreamSynchronize(st_cpu_xfer_), "sync D2H x_cpu");
                const int n_cpu = static_cast<int>(cpu_cold_exps_.size());
                const auto ct0 = std::chrono::steady_clock::now();
                cpu_exec_->run_experts_t1_bf16(
                    shape_, layout_, cpu_slab_ptrs_.data(), n_cpu,
                    reinterpret_cast<const uint16_t*>(h_x_cpu_),
                    reinterpret_cast<uint16_t*>(h_y_cpu_));
                const auto ct1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats->cpu_cold_ms = std::chrono::duration<double, std::milli>(ct1 - ct0).count();
                }
                for (int s : cpu_t1_slots_) tier1.unpin_slot(s);
                cpu_t1_slots_.clear();
                const size_t row_bytes = static_cast<size_t>(shape_.hidden_dim) * sizeof(ActT);
                for (int c = 0; c < n_cpu; ++c) {
                    const int e = cpu_cold_exps_[static_cast<size_t>(c)];
                    const ActT* src_row = h_y_cpu_ + static_cast<size_t>(c) * static_cast<size_t>(shape_.hidden_dim);
                    for (int slot_id : exp_buckets_[static_cast<size_t>(e)]) {
                        ck(cudaMemcpyAsync(
                            d_Y_slots + static_cast<size_t>(slot_id) * static_cast<size_t>(shape_.hidden_dim),
                            src_row, row_bytes, cudaMemcpyHostToDevice, st_cpu_xfer_), "H2D cpu cold row");
                    }
                }
                ck(cudaEventRecord(ev_cpu_h2d_done_, st_cpu_xfer_), "record ev_cpu_h2d_done");
                (void)cudaStreamQuery(st_cpu_xfer_);
                cpu_h2d_used_ = true;
                ck(cudaStreamWaitEvent(st_compute, ev_cpu_h2d_done_, 0), "st_compute wait ev_cpu_h2d_done");
            }
        };
#endif

        // Kick off first cold batch H2D IMMEDIATELY on `st_copy_` so it overlaps with Hot VRAM wave!
        const int start_ping = next_start_ping_;
        int next_cold = 0;
        if (!cold_exps_.empty()) {
            launch_cold_h2d(0, start_ping);
            next_cold = batches[start_ping].u_cnt;
        }

        // --------------------------------------------------------------------
        // Wave 0: Execute ALL Tier-0 Hot VRAM experts immediately on `st_compute`!
        // --------------------------------------------------------------------
        if (!hot_exps_.empty()) {
            // Ensure prior call's hot-wave metadata H2D completed before overwriting pinned `meta_[0].h_*`
            if (hot_meta_used_) {
                if (!use_mapped_poll) {
                    ck(cudaEventSynchronize(ev_hot_meta_done_), "sync prior hot meta H2D");
                } else {
                    const cudaError_t q = cudaEventQuery(ev_hot_meta_done_);
                    if (q == cudaErrorNotReady) {
                        ck(cudaEventSynchronize(ev_hot_meta_done_), "sync prior hot meta H2D");
                    } else if (q != cudaSuccess) {
                        ck(q, "query prior hot meta H2D");
                    }
                }
            }
            auto& m = meta_[0];
            const int u_cnt = static_cast<int>(hot_exps_.size());
            const uint8_t* layer_base = pool.layer_pool_ptr(layer);
            int s_cursor = 0;
            m.h_tok_offsets[0] = 0;
            for (int u = 0; u < u_cnt; ++u) {
                const int e     = hot_exps_[static_cast<size_t>(u)].first;
                const int vslot = hot_exps_[static_cast<size_t>(u)].second;
                const uint8_t* d_slab = layer_base + static_cast<size_t>(vslot) * static_cast<size_t>(layout_.slab_bytes);
                bind_slab_ptrs(m, u, d_slab);
                const auto& slots = exp_buckets_[static_cast<size_t>(e)];
                for (int slot_id : slots) {
                    m.h_tok_ids[s_cursor]  = slot_id / K;
                    m.h_out_rows[s_cursor] = slot_id;
                    ++s_cursor;
                }
                m.h_tok_offsets[u + 1] = s_cursor;
            }
            *m.h_u_active = u_cnt;
            upload_meta_async(m, u_cnt, s_cursor, st_compute);
            ck(cudaEventRecord(ev_hot_meta_done_, st_compute), "record ev_hot_meta_done");
            hot_meta_used_ = true;
            exec_exl3_wave(m, u_cnt, s_cursor, d_X, d_Y_slots, st_compute);
        }

        // --------------------------------------------------------------------
        // Cold Waves: Double-buffered ping-pong compute + async H2D overlap
        //             (+ Simultaneous CPU-AVX2 cold wave overlapped with GPU!)
        // --------------------------------------------------------------------
        int cur_ping = start_ping;
        bool zipf_scheduled = false;
        while (batches[cur_ping].active) {
            const int next_ping = 1 - cur_ping;
            if (next_cold < static_cast<int>(cold_exps_.size())) {
                launch_cold_h2d(next_cold, next_ping);
                next_cold += batches[next_ping].u_cnt;
            }

            // Compute waits for THIS ping-pong buffer's H2D, executes EXL3 MoE
            ck(cudaStreamWaitEvent(st_compute, ev_h2d_done_[cur_ping], 0), "st_compute wait ev_h2d_done");
            auto& m = meta_[1 + cur_ping];
            exec_exl3_wave(m, batches[cur_ping].u_cnt, batches[cur_ping].s_cnt, d_X, d_Y_slots, st_compute);

#ifdef OPTC_EXL3_CODEBOOK_MCG
            // Run CPU cold experts NOW while GPU executes Hot Wave + PCIe Cold H2D + PCIe Cold Compute!
            run_cpu_cold_now();
#endif

            // Synchronize H2D event ONLY when deferred unpin did not transfer ownership (`OPTC_M5_MAPPED_POLL=0` rollback)
            if (!batches[cur_ping].t1_slots.empty()) {
                ck(cudaEventSynchronize(ev_h2d_done_[cur_ping]), "sync ev_h2d_done for unpin");
                for (int s : batches[cur_ping].t1_slots) {
                    if (s >= 0) tier1.unpin_slot(s);
                }
                batches[cur_ping].t1_slots.clear();
            }

            // On the final cold wave, schedule async Zipf promotion BEFORE recording `ev_comp_done_[cur_ping]`!
            // Any promoted cold expert ALREADY resident in `d_cold_scratch_` uses the Zero-Extra-H2D Fast Path
            // (2x ~2 us D2D on `st_compute` + 1x ~125 us D2H on idle duplex lane `st_swap_`)!
            if (!batches[next_ping].active && allow_zipf_swaps &&
                pool.active_slots(layer) > 0 && pool.active_slots(layer) < shape_.num_experts) {
                std::array<optc::tiered_moe::ColdScratchHint, 32> hints{};
                const int n_hints = (std::min)(batches[cur_ping].u_cnt, 32);
                const int scratch_base = cur_ping * half_scratch_;
                for (int u = 0; u < n_hints; ++u) {
                    hints[static_cast<size_t>(u)].expert_id =
                        cold_exps_[static_cast<size_t>(batches[cur_ping].batch_begin + u)];
                    hints[static_cast<size_t>(u)].d_slab_ptr =
                        pool.cold_scratch_slot_ptr(scratch_base + u);
                }
                const int launched = pool.schedule_zipf_verify_swaps(
                    layer, tier1, touched_exps_.data(), static_cast<int>(touched_exps_.size()),
                    st_compute, /*max_swaps=*/2, /*hysteresis=*/1.25f, /*min_promote=*/1.5f,
                    hints.data(), n_hints);
                if (out_stats) out_stats->swaps_started = launched;
                zipf_scheduled = true;
            }

            ck(cudaEventRecord(ev_comp_done_[cur_ping], st_compute), "record ev_comp_done");
            ping_used_[cur_ping] = true;
            batches[cur_ping].active = false;
            next_start_ping_ = next_ping;

            cur_ping = next_ping;
        }

#ifdef OPTC_EXL3_CODEBOOK_MCG
        // If ALL cold experts were dispatched to CPU (zero PCIe cold waves), execute CPU now while GPU runs Hot!
        run_cpu_cold_now();
#endif

        // Clear per-expert buckets
        for (int e : touched_exps_) {
            exp_buckets_[static_cast<size_t>(e)].clear();
        }
        cleanup_guard.committed = true;

        // Fallback async verify/token-boundary Zipf promotion if not already scheduled in cold loop
        if (!zipf_scheduled && allow_zipf_swaps && had_any_cold && pool.active_slots(layer) > 0 &&
            pool.active_slots(layer) < shape_.num_experts) {
            const int launched = pool.schedule_zipf_verify_swaps(
                layer, tier1, touched_exps_.data(), static_cast<int>(touched_exps_.size()),
                st_compute, /*max_swaps=*/2, /*hysteresis=*/1.25f, /*min_promote=*/1.5f);
            if (out_stats) out_stats->swaps_started = launched;
        }
    }

private:
    struct WaveMeta {
        int             max_u         = 0;
        int32_t*        d_u_active    = nullptr;
        int32_t*        d_active_exp  = nullptr;
        int32_t*        d_tok_offsets = nullptr;
        int32_t*        d_tok_ids     = nullptr;
        int32_t*        d_id_slots    = nullptr;
        int32_t*        d_out_rows    = nullptr;
        const uint16_t** d_gate_t     = nullptr;
        const half**     d_gate_suh   = nullptr;
        const half**     d_gate_svh   = nullptr;
        const uint16_t** d_up_t       = nullptr;
        const half**     d_up_suh     = nullptr;
        const half**     d_up_svh     = nullptr;
        const uint16_t** d_down_t     = nullptr;
        const half**     d_down_suh   = nullptr;
        const half**     d_down_svh   = nullptr;

        int32_t*        h_u_active    = nullptr;
        int32_t*        h_active_exp  = nullptr;
        int32_t*        h_tok_offsets = nullptr;
        int32_t*        h_tok_ids     = nullptr;
        int32_t*        h_out_rows    = nullptr;
        const uint16_t** h_gate_t     = nullptr;
        const half**     h_gate_suh   = nullptr;
        const half**     h_gate_svh   = nullptr;
        const uint16_t** h_up_t       = nullptr;
        const half**     h_up_suh     = nullptr;
        const half**     h_up_svh     = nullptr;
        const uint16_t** h_down_t     = nullptr;
        const half**     h_down_suh   = nullptr;
        const half**     h_down_svh   = nullptr;
    };

    struct ReservedSlot {
        int u_idx     = 0;
        int expert_id = 0;
        int t1_slot   = -1;
    };

    struct PageableBounceJob {
        int      u_idx   = 0;
        int      t1_slot = -1;
        uint8_t* d_slab  = nullptr;
    };

    bool ensure_bounce_allocated() noexcept {
        if (h_bounce_aligned_ != nullptr) return true;
        if (bounce_alloc_failed_ || bounce_per_ping_ <= 0 || layout_.slab_bytes == 0) return false;
        const size_t total_slots = static_cast<size_t>(2 * bounce_per_ping_);
        const size_t bytes = total_slots * static_cast<size_t>(layout_.slab_bytes);
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes + 4096ULL, cudaHostAllocDefault) != cudaSuccess || p == nullptr) {
            (void)cudaGetLastError();
            bounce_alloc_failed_ = true;
            return false;
        }
        h_bounce_raw_ = static_cast<uint8_t*>(p);
        const uintptr_t al = (reinterpret_cast<uintptr_t>(h_bounce_raw_) + 4095ULL) & ~static_cast<uintptr_t>(4095ULL);
        h_bounce_aligned_ = reinterpret_cast<uint8_t*>(al);
        if (!bounce_pool_) {
            const unsigned hc = std::thread::hardware_concurrency();
            const int n_thr = (hc > 8u) ? 8 : (hc > 0u ? static_cast<int>(hc) : 4);
            bounce_pool_ = std::make_unique<optc::tiered_moe::CpuWorkerPool>(n_thr);
        }
        return true;
    }

    uint8_t* bounce_slot_ptr(int idx) noexcept {
        return h_bounce_aligned_ + static_cast<size_t>(idx) * static_cast<size_t>(layout_.slab_bytes);
    }

    static void ck(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("TieredExl3MoeDispatcher CUDA error in ") + what + ": " + cudaGetErrorString(err));
        }
    }

    void bind_slab_ptrs(WaveMeta& m, int u, const uint8_t* d_slab) const noexcept {
        m.h_gate_t[u]   = reinterpret_cast<const uint16_t*>(d_slab + layout_.gate_trellis_off);
        m.h_gate_suh[u] = reinterpret_cast<const half*>(d_slab + layout_.gate_suh_off);
        m.h_gate_svh[u] = reinterpret_cast<const half*>(d_slab + layout_.gate_svh_off);
        m.h_up_t[u]     = reinterpret_cast<const uint16_t*>(d_slab + layout_.up_trellis_off);
        m.h_up_suh[u]   = reinterpret_cast<const half*>(d_slab + layout_.up_suh_off);
        m.h_up_svh[u]   = reinterpret_cast<const half*>(d_slab + layout_.up_svh_off);
        m.h_down_t[u]   = reinterpret_cast<const uint16_t*>(d_slab + layout_.down_trellis_off);
        m.h_down_suh[u] = reinterpret_cast<const half*>(d_slab + layout_.down_suh_off);
        m.h_down_svh[u] = reinterpret_cast<const half*>(d_slab + layout_.down_svh_off);
    }

    static void upload_meta_async(WaveMeta& m, int u_cnt, int s_cnt, cudaStream_t st) {
        ck(cudaMemcpyAsync(m.d_u_active, m.h_u_active, sizeof(int32_t), cudaMemcpyHostToDevice, st), "H2D u_active");
        ck(cudaMemcpyAsync(m.d_tok_offsets, m.h_tok_offsets, static_cast<size_t>(u_cnt + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st), "H2D offsets");
        ck(cudaMemcpyAsync(m.d_tok_ids, m.h_tok_ids, static_cast<size_t>(s_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, st), "H2D tok_ids");
        ck(cudaMemcpyAsync(m.d_out_rows, m.h_out_rows, static_cast<size_t>(s_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, st), "H2D out_rows");

        const size_t ptr_b = static_cast<size_t>(u_cnt) * sizeof(void*);
        ck(cudaMemcpyAsync(m.d_gate_t,   m.h_gate_t,   ptr_b, cudaMemcpyHostToDevice, st), "H2D gate_t");
        ck(cudaMemcpyAsync(m.d_gate_suh, m.h_gate_suh, ptr_b, cudaMemcpyHostToDevice, st), "H2D gate_suh");
        ck(cudaMemcpyAsync(m.d_gate_svh, m.h_gate_svh, ptr_b, cudaMemcpyHostToDevice, st), "H2D gate_svh");
        ck(cudaMemcpyAsync(m.d_up_t,     m.h_up_t,     ptr_b, cudaMemcpyHostToDevice, st), "H2D up_t");
        ck(cudaMemcpyAsync(m.d_up_suh,   m.h_up_suh,   ptr_b, cudaMemcpyHostToDevice, st), "H2D up_suh");
        ck(cudaMemcpyAsync(m.d_up_svh,   m.h_up_svh,   ptr_b, cudaMemcpyHostToDevice, st), "H2D up_svh");
        ck(cudaMemcpyAsync(m.d_down_t,   m.h_down_t,   ptr_b, cudaMemcpyHostToDevice, st), "H2D down_t");
        ck(cudaMemcpyAsync(m.d_down_suh, m.h_down_suh, ptr_b, cudaMemcpyHostToDevice, st), "H2D down_suh");
        ck(cudaMemcpyAsync(m.d_down_svh, m.h_down_svh, ptr_b, cudaMemcpyHostToDevice, st), "H2D down_svh");
    }

    void exec_exl3_wave(
        WaveMeta& m, int u_cnt, int s_cnt,
        const ActT* d_X, ActT* d_Y_slots, cudaStream_t st
    ) {
        using namespace exl3_impl;
        Exl3ExpertWeights w_gate{}, w_up{}, w_down{};
        w_gate.trellis_ptrs = m.d_gate_t;   w_gate.suh_ptrs = m.d_gate_suh; w_gate.svh_ptrs = m.d_gate_svh;
        w_up.trellis_ptrs   = m.d_up_t;     w_up.suh_ptrs   = m.d_up_suh;   w_up.svh_ptrs   = m.d_up_svh;
        w_down.trellis_ptrs = m.d_down_t;   w_down.suh_ptrs = m.d_down_suh; w_down.svh_ptrs = m.d_down_svh;

        Exl3MoeCsrDesc csr_gu{};
        csr_gu.d_u_active  = m.d_u_active;
        csr_gu.active_exp  = m.d_active_exp;
        csr_gu.tok_offsets = m.d_tok_offsets;
        csr_gu.tok_ids     = m.d_tok_ids;
        csr_gu.out_row_ids = nullptr; // packed 0..s_cnt-1 in d_mid_
        csr_gu.max_active  = u_cnt;

        ck(exl3_mul1_moe_csr_gate_up_swiglu<ActT, ActT>(
            d_X, w_gate, w_up, csr_gu, d_mid_, s_cnt,
            shape_.hidden_dim, shape_.inter_dim, shape_.exl3_bits_x2,
            d_ws_, ws_bytes_, st), "exl3_moe_gate_up_swiglu");

        Exl3MoeCsrDesc csr_dn{};
        csr_dn.d_u_active  = m.d_u_active;
        csr_dn.active_exp  = m.d_active_exp;
        csr_dn.tok_offsets = m.d_tok_offsets;
        csr_dn.tok_ids     = m.d_id_slots;
        csr_dn.out_row_ids = m.d_out_rows; // canonical tok * top_k + k!
        csr_dn.max_active  = u_cnt;

        ck(exl3_mul1_moe_csr_gemm<ActT, ActT>(
            d_mid_, w_down, csr_dn, d_Y_slots, s_cnt,
            shape_.inter_dim, shape_.hidden_dim, shape_.exl3_bits_x2,
            d_ws_, ws_bytes_, st), "exl3_moe_down");
    }

    optc::tiered_moe::TieredMoeShape   shape_{};
    optc::tiered_moe::ExpertSlotLayout layout_{};
    bool         initialized_  = false;
    int          max_T_        = 0;
    int          max_slots_    = 0;
    int          max_active_   = 0;
    int          half_scratch_ = 0;

    cudaStream_t st_copy_ = nullptr;
    cudaEvent_t  ev_hot_meta_done_ = nullptr;
    bool         hot_meta_used_    = false;
    std::array<cudaEvent_t, 2> ev_h2d_done_{nullptr, nullptr};
    std::array<cudaEvent_t, 2> ev_comp_done_{nullptr, nullptr};
    std::array<bool, 2>        ping_used_{false, false};
    int                        next_start_ping_ = 0;

    void*    d_ws_             = nullptr;
    size_t   ws_bytes_         = 0;
    ActT*    d_mid_            = nullptr;
    int32_t* h_top_idx_        = nullptr;
    int32_t* d_top_idx_mapped_ = nullptr;
    volatile uint64_t* h_flag_mapped_ = nullptr;
    volatile uint64_t* d_flag_mapped_ = nullptr;
    uint64_t mapped_gen_       = 0ULL;
    bool     mapped_poll_ready_ = false;

    uint8_t* h_bounce_raw_       = nullptr;
    uint8_t* h_bounce_aligned_   = nullptr;
    int      bounce_per_ping_    = 0;
    bool     bounce_alloc_failed_ = false;
    std::unique_ptr<optc::tiered_moe::CpuWorkerPool> bounce_pool_;

    uint64_t bounce_copies_         = 0;
    uint64_t mapped_poll_hits_      = 0;
    uint64_t mapped_poll_fallbacks_ = 0;
    uint64_t deferred_unpins_       = 0;

    std::array<WaveMeta, kNumMetaBufs> meta_{};

    // Reusable host scratch vectors (zero per-call heap allocations)
    std::vector<std::vector<int>>                 exp_buckets_;
    std::vector<int>                              touched_exps_;
    std::vector<std::pair<int, int>>              hot_exps_;
    std::vector<int>                              cold_exps_;
    std::vector<optc::tiered_moe::Tier2NvmeReadReq> nvme_reqs_;
    std::vector<ReservedSlot>                     nvme_reserved_;
    std::vector<PageableBounceJob>                pageable_jobs_;
    std::vector<int>                              direct_dma_slots_;

#ifdef OPTC_EXL3_CODEBOOK_MCG
    void ensure_cpu_cold_resources() {
        if (!st_cpu_xfer_)     ck(cudaStreamCreateWithFlags(&st_cpu_xfer_, cudaStreamNonBlocking), "create st_cpu_xfer");
        if (!ev_x_ready_)      ck(cudaEventCreateWithFlags(&ev_x_ready_, cudaEventDisableTiming), "create ev_x_ready");
        if (!ev_cpu_h2d_done_) ck(cudaEventCreateWithFlags(&ev_cpu_h2d_done_, cudaEventDisableTiming), "create ev_cpu_h2d_done");
        if (!h_x_cpu_)         ck(cudaHostAlloc(&h_x_cpu_, static_cast<size_t>(shape_.hidden_dim) * sizeof(ActT), cudaHostAllocDefault), "hostAlloc h_x_cpu");
        if (!h_y_cpu_)         ck(cudaHostAlloc(&h_y_cpu_, static_cast<size_t>(shape_.top_k) * static_cast<size_t>(shape_.hidden_dim) * sizeof(ActT), cudaHostAllocDefault), "hostAlloc h_y_cpu");
        if (!cpu_exec_)        cpu_exec_ = std::make_unique<optc::exl3_cpu::CpuAvx2Exl3McgExecutor>();
    }

    cudaStream_t st_cpu_xfer_     = nullptr;
    cudaEvent_t  ev_x_ready_      = nullptr;
    cudaEvent_t  ev_cpu_h2d_done_ = nullptr;
    bool         cpu_h2d_used_    = false;
    ActT*        h_x_cpu_         = nullptr;
    ActT*        h_y_cpu_         = nullptr;
    std::unique_ptr<optc::exl3_cpu::CpuAvx2Exl3McgExecutor> cpu_exec_;
    std::vector<int>            cpu_cold_exps_;
    std::vector<int>            cpu_t1_slots_;
    std::vector<const uint8_t*> cpu_slab_ptrs_;
#endif
};

using TieredExl3MoeDispatcher = TieredExl3MoeDispatcherT<__nv_bfloat16>;

#ifdef OPTC_EXL3_CODEBOOK_MCG
} // namespace optc::afmoe_mcg
#else
} // namespace optc::afmoe
#endif
