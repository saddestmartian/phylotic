#pragma once
// Phylotic v3 D1 — Pure C++20 Dual-Mode Continuous Batching Scheduler (`batch_scheduler.hpp`)
// ZERO CUDA headers!
//
// Implements:
//   - `SpscTokenRing<4096>`: lock-free per-slot `(token_id, flags)` ringbuffer (32 KiB/slot)
//   - `SlotTable<64>`: 64-slot state table with per-slot progress, SPSC ring, and slow-client watchdog
//   - Bounded MPSC ingress (`--max-queue 128` -> HTTP 429, `--queue-timeout 300` -> HTTP 503)
//   - Elastic shared `--ctx` pool admission + `--max-slots <auto|1..64>` + `--kv-floor <off|N|full>`
//     + `400 context_kv_room` fail-fast + `--check-request` dry-run report
//   - `SchedulerMode` state machine (`IDLE` / `SOLO` / `BATCH` / `DRAINING`) with 50 ms demote hysteresis,
//     `theta` ref clamped to `min(active_slots, 8)`, and `0.0%` c=1 solo fast-path bypass
//   - `IBatchIngress` implementation for `OptcHttpServer` + hot-swap drain barrier

#include "model_runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace optc {

// PR #39 Batched Speculation env controls (`BatchSpecEnvMode`, `optc_batch_spec_env_mode()`,
// `optc_batch_spec_enabled()`, `optc_batch_spec_is_active_for_caps()`, `optc_batch_spec_max_slots()`,
// `optc_batch_spec_effective_max_slots()`, `optc_batch_spec_k_low_override()`,
// `optc_batch_spec_k_high_override()`, `optc_batch_spec_k_low()`, `optc_batch_spec_k_high()`,
// `compute_adaptive_batch_spec_k()`) live in `model_runner.hpp` (included above) so both
// `BatchScheduler` and all GPU runners share a single zero-drift parser.

enum class SchedulerMode : uint8_t {
    IDLE     = 0,
    SOLO     = 1,
    BATCH    = 2,
    DRAINING = 3,
};

inline const char* scheduler_mode_name(SchedulerMode m) noexcept {
    switch (m) {
        case SchedulerMode::IDLE:     return "idle";
        case SchedulerMode::SOLO:     return "solo";
        case SchedulerMode::BATCH:    return "batch";
        case SchedulerMode::DRAINING: return "draining";
    }
    return "idle";
}

enum class KvFloorKind : uint8_t {
    kOff    = 0,
    kTokens = 1,
    kFull   = 2,
};

struct KvFloorPolicy {
    KvFloorKind kind   = KvFloorKind::kOff;
    int         tokens = 0; // Valid when kind == kTokens

    static bool parse(const std::string& raw, KvFloorPolicy& out) noexcept {
        size_t b = 0;
        size_t e = raw.size();
        while (b < e && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) ++b;
        while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
        if (b >= e) return false;

        const size_t len = e - b;
        auto eq_ci = [&](const char* lit) noexcept -> bool {
            size_t i = 0;
            while (lit[i] != '\0') {
                if (i >= len) return false;
                char c = raw[b + i];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != lit[i]) return false;
                ++i;
            }
            return i == len;
        };

        if (eq_ci("off") || eq_ci("none")) {
            out.kind   = KvFloorKind::kOff;
            out.tokens = 0;
            return true;
        }
        if (eq_ci("full")) {
            out.kind   = KvFloorKind::kFull;
            out.tokens = 0;
            return true;
        }

        int64_t mult = 1;
        size_t num_end = e;
        const char last = raw[e - 1];
        if (last == 'k' || last == 'K') {
            mult = 1024LL;
            --num_end;
        } else if (last == 'm' || last == 'M') {
            mult = 1024LL * 1024LL;
            --num_end;
        }
        if (num_end <= b) return false;

        int64_t val = 0;
        for (size_t i = b; i < num_end; ++i) {
            const char c = raw[i];
            if (c < '0' || c > '9') return false;
            val = val * 10LL + static_cast<int64_t>(c - '0');
            if (val > static_cast<int64_t>(INT_MAX)) return false;
        }
        if (val > static_cast<int64_t>(INT_MAX) / mult) return false;
        val *= mult;

        if (val == 0) {
            out.kind   = KvFloorKind::kOff;
            out.tokens = 0;
        } else {
            out.kind   = KvFloorKind::kTokens;
            out.tokens = static_cast<int>(val);
        }
        return true;
    }

    std::string to_string() const {
        switch (kind) {
            case KvFloorKind::kOff:    return "off";
            case KvFloorKind::kFull:   return "full";
            case KvFloorKind::kTokens: return std::to_string((std::max)(0, tokens));
        }
        return "off";
    }

    int required_decode_tokens(int req_max_tokens, int pool_tokens, int prompt_tokens) const noexcept {
        (void)pool_tokens;
        (void)prompt_tokens;
        switch (kind) {
            case KvFloorKind::kOff:
                return 0;
            case KvFloorKind::kFull:
                return (req_max_tokens > 0) ? req_max_tokens : 0;
            case KvFloorKind::kTokens:
                if (tokens <= 0) return 0;
                return (req_max_tokens > 0) ? (std::min)(tokens, req_max_tokens) : tokens;
        }
        return 0;
    }
};

enum TokenEventFlags : uint8_t {
    kTokFlagNone   = 0,
    kTokFlagEos    = 1u << 0,
    kTokFlagFinish = 1u << 1,
    kTokFlagError  = 1u << 2,
    kTokFlagCancel = 1u << 3,
};

struct alignas(8) TokenRingEntry {
    int32_t token_id = -1;
    uint8_t flags    = kTokFlagNone;
    uint8_t pad[3]   = {0, 0, 0};
};
static_assert(sizeof(TokenRingEntry) == 8, "TokenRingEntry must be 8 bytes");

// Lock-free Single-Producer Single-Consumer ringbuffer (GPU scheduler -> HTTP worker).
template <size_t Capacity = 4096>
class SpscTokenRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 16, "Capacity must be power of 2 >= 16");
public:
    static constexpr size_t kCapacity = Capacity;
    static constexpr size_t kMask     = Capacity - 1;

    SpscTokenRing() = default;

    void reset() noexcept {
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
    }

    bool try_push(TokenRingEntry entry) noexcept {
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        const uint32_t h = head_.load(std::memory_order_acquire);
        if ((t - h) >= static_cast<uint32_t>(kCapacity)) return false;
        buf_[t & kMask] = entry;
        tail_.store(t + 1u, std::memory_order_release);
        return true;
    }

    bool try_pop(TokenRingEntry& out) noexcept {
        const uint32_t h = head_.load(std::memory_order_relaxed);
        const uint32_t t = tail_.load(std::memory_order_acquire);
        if (h == t) return false;
        out = buf_[h & kMask];
        head_.store(h + 1u, std::memory_order_release);
        return true;
    }

    size_t size_approx() const noexcept {
        const uint32_t t = tail_.load(std::memory_order_acquire);
        const uint32_t h = head_.load(std::memory_order_acquire);
        return static_cast<size_t>(t - h);
    }

    bool empty() const noexcept { return size_approx() == 0; }
    bool full()  const noexcept { return size_approx() >= kCapacity; }

private:
    alignas(64) std::atomic<uint32_t> head_{0};
    alignas(64) std::atomic<uint32_t> tail_{0};
    std::array<TokenRingEntry, kCapacity> buf_{};
};

struct BatchSchedulerConfig {
    int           max_slots              = 0;      // 0 = auto from runner BatchCapabilities; 1..64 explicit
    int           max_queue_depth        = 128;    // Overflow -> HTTP 429
    int           queue_timeout_ms       = 300000; // Wait timeout -> HTTP 503
    int           heartbeat_interval_ms  = 2000;   // SSE `: queued pos=K\n\n` interval
    int           demote_hysteresis_ms   = 50;     // BATCH -> SOLO continuous solo+empty-queue window
    int           slow_client_timeout_ms = 10000;  // Cancel stalled slot if SPSC ring stays full > 10s
    int           b_tok_override             = 0;      // 0 = use runner BatchCapabilities::recommended_b_tok
    KvFloorPolicy kv_floor{};
    float         default_presence_penalty   = 0.0f;
    float         default_frequency_penalty  = 0.0f;
    float         default_repetition_penalty = 1.0f;

    static BatchSchedulerConfig from_server_config(const ServerConfig& cfg) {
        BatchSchedulerConfig out;
        if (cfg.max_slots_explicit) {
            out.max_slots = (std::max)(1, (std::min)(cfg.max_slots, kMaxBatchSlots));
        } else if (cfg.max_slots > 0) {
            out.max_slots = (std::min)(cfg.max_slots, kMaxBatchSlots);
        } else {
            out.max_slots = 0;
        }
        out.max_queue_depth = (cfg.max_queue_depth > 0) ? cfg.max_queue_depth : 128;
        if (cfg.queue_timeout_s > 0) {
            const int64_t ms = static_cast<int64_t>(cfg.queue_timeout_s) * 1000LL;
            out.queue_timeout_ms = (ms > static_cast<int64_t>(INT_MAX)) ? INT_MAX : static_cast<int>(ms);
        } else if (cfg.queue_timeout_s == 0) {
            out.queue_timeout_ms = 0;
        }
        if (cfg.demote_hysteresis_ms >= 0) {
            out.demote_hysteresis_ms = cfg.demote_hysteresis_ms;
        }
        KvFloorPolicy parsed;
        if (KvFloorPolicy::parse(cfg.kv_floor_mode, parsed)) {
            out.kv_floor = parsed;
        }
        out.default_presence_penalty   = cfg.default_presence_penalty;
        out.default_frequency_penalty  = cfg.default_frequency_penalty;
        out.default_repetition_penalty = cfg.default_repetition_penalty;
        return out;
    }
};

struct AdmissionCheckReport {
    bool        admitted              = false;
    int         http_status           = 200;
    std::string error_code;
    std::string message;
    int         effective_max_slots   = 1;
    int         context_pool_tokens   = 0;
    int         prompt_tokens         = 0;
    int         max_tokens            = 0;
    int         kv_floor_tokens       = 0;
    int         pages_per_slot        = 0;
    int         total_pages_required  = 0;
    int         total_pages_available = 0;
    bool        will_queue            = false;
    bool        solo_only             = false;

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{"
            << "\"admitted\":" << (admitted ? "true" : "false")
            << ",\"http_status\":" << http_status
            << ",\"error_code\":\"" << json_escape(error_code) << "\""
            << ",\"message\":\"" << json_escape(message) << "\""
            << ",\"effective_max_slots\":" << effective_max_slots
            << ",\"context_pool_tokens\":" << context_pool_tokens
            << ",\"prompt_tokens\":" << prompt_tokens
            << ",\"max_tokens\":" << max_tokens
            << ",\"kv_floor_tokens\":" << kv_floor_tokens
            << ",\"pages_per_slot\":" << pages_per_slot
            << ",\"total_pages_required\":" << total_pages_required
            << ",\"total_pages_available\":" << total_pages_available
            << ",\"will_queue\":" << (will_queue ? "true" : "false")
            << ",\"solo_only\":" << (solo_only ? "true" : "false")
            << "}";
        return oss.str();
    }
};

template <size_t MaxSlots = kMaxBatchSlots>
struct SlotTable {
    static constexpr size_t kMaxSlots = MaxSlots;

    struct Slot {
        int32_t              id                 = 0;
        bool                 occupied           = false;
        bool                 is_prefilling      = false;
        uint64_t             req_id             = 0;
        int32_t              prompt_n           = 0;
        int32_t              cache_n            = 0;
        int32_t              prefill_cursor     = 0;
        int32_t              cur_pos            = 0;
        int32_t              gen_n              = 0;
        int32_t              max_gen            = 0;
        int32_t              pages_leased       = 0;
        int64_t              admitted_us        = 0;
        int64_t              first_tok_us       = 0;
        int64_t              last_tok_us        = 0;
        int64_t              ring_full_since_us = 0;
        double               ttft_ms            = 0.0;
        double               itl_ema_ms         = 0.0;
        bool                 logprobs           = false;
        int32_t              top_logprobs       = 0;
        bool                 response_format_active = false;
        std::vector<int32_t> prompt_tokens;
        SpscTokenRing<4096>  token_ring;

        void reset(int32_t slot_idx) noexcept {
            id                 = slot_idx;
            occupied           = false;
            is_prefilling      = false;
            req_id             = 0;
            prompt_n           = 0;
            cache_n            = 0;
            prefill_cursor     = 0;
            cur_pos            = 0;
            gen_n              = 0;
            max_gen            = 0;
            pages_leased       = 0;
            admitted_us        = 0;
            first_tok_us       = 0;
            last_tok_us        = 0;
            ring_full_since_us = 0;
            ttft_ms            = 0.0;
            itl_ema_ms         = 0.0;
            logprobs           = false;
            top_logprobs       = 0;
            response_format_active = false;
            prompt_tokens.clear();
            token_ring.reset();
        }
    };

    std::array<Slot, kMaxSlots> slots{};

    SlotTable() {
        for (size_t i = 0; i < kMaxSlots; ++i) slots[i].reset(static_cast<int32_t>(i));
    }

    int find_free_slot(int max_slots_limit) const noexcept {
        const int lim = (std::max)(0, (std::min)(max_slots_limit, static_cast<int>(kMaxSlots)));
        for (int i = 0; i < lim; ++i) {
            if (!slots[static_cast<size_t>(i)].occupied) return i;
        }
        return -1;
    }

    int active_count() const noexcept {
        int n = 0;
        for (size_t i = 0; i < kMaxSlots; ++i) {
            if (slots[i].occupied) ++n;
        }
        return n;
    }

    int first_active_slot() const noexcept {
        for (size_t i = 0; i < kMaxSlots; ++i) {
            if (slots[i].occupied) return static_cast<int>(i);
        }
        return -1;
    }
};

class BatchScheduler final : public IBatchIngress {
public:
    explicit BatchScheduler(IModelRunner* runner, BatchSchedulerConfig cfg = {})
        : slots_(std::make_unique<SlotTable<kMaxBatchSlots>>()),
          runner_(runner),
          cfg_(std::move(cfg))
    {
        if (runner_) {
            cached_caps_ = runner_->batch_capabilities();
        }
        effective_max_slots_atomic_.store(
            resolve_effective_max_slots(cached_caps_, cfg_),
            std::memory_order_release);
        telemetry_cache_.kv_pages_total = cached_caps_.total_kv_pages;
        telemetry_cache_.max_slots      = effective_max_slots_atomic_.load(std::memory_order_relaxed);
        telemetry_cache_.max_queue      = cfg_.max_queue_depth;
    }

    ~BatchScheduler() override {
        stop();
    }

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    // Start/stop the dedicated GPU scheduler thread.
    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        start_locked();
    }

    // Registers an optional between-request idle hook invoked on the scheduler thread
    // whenever a solo request or batch run finishes and the scheduler returns to IDLE
    // (`0` active slots, empty queue, not draining/stopping). Zero overhead during active decode!
    void set_on_idle_callback(std::function<void()> cb) {
        std::lock_guard<std::mutex> lk(mu_);
        on_idle_cb_ = std::move(cb);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ && !sched_thread_.joinable()) return;
            stopping_ = true;
            stopping_atomic_.store(true, std::memory_order_release);
            draining_ = true;
            cancel_all_queued_locked(
                IngressRejectKind::kDraining503, 503, "draining",
                "Scheduler stopping", 2);
            if (solo_ticket_) {
                solo_ticket_->ticket_cancelled.store(true, std::memory_order_release);
                solo_ticket_->ticket_cv.notify_all();
            }
            for (size_t i = 0; i < kMaxBatchSlots; ++i) {
                if (slot_rt_[i].ticket) {
                    slot_rt_[i].ticket->ticket_cancelled.store(true, std::memory_order_release);
                    slot_rt_[i].ticket->ticket_cv.notify_all();
                }
            }
        }
        sched_cv_.notify_all();
        drain_cv_.notify_all();
        if (sched_thread_.joinable()) {
            sched_thread_.join();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            started_ = false;
            set_mode_locked(SchedulerMode::IDLE);
        }
    }

    // Hot-swap support: caller MUST hold drain barrier (`begin_drain_and_wait()`) before rebinding!
    void rebind_runner(IModelRunner* runner, BatchSchedulerConfig cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        runner_ = runner;
        cfg_    = std::move(cfg);
        cached_caps_ = runner_ ? runner_->batch_capabilities() : BatchCapabilities{};
        const int eff = resolve_effective_max_slots(cached_caps_, cfg_);
        effective_max_slots_atomic_.store(eff, std::memory_order_release);

        for (size_t i = 0; i < kMaxBatchSlots; ++i) {
            slots_->slots[i].reset(static_cast<int32_t>(i));
            slot_rt_[i].reset();
            sched_slot_tickets_[i].reset();
        }
        demote_eligible_since_us_ = 0;
        step_counter_             = 0;
        prefill_rr_cursor_        = 0;

        telemetry_cache_                    = BatchTelemetrySnapshot{};
        telemetry_cache_.batch_mode         = scheduler_mode_name(mode_);
        telemetry_cache_.max_slots          = eff;
        telemetry_cache_.max_queue          = cfg_.max_queue_depth;
        telemetry_cache_.kv_pages_total     = cached_caps_.total_kv_pages;
        telemetry_cache_.spec_policy_b      = 1;
        batch_spec_rounds_.store(0u, std::memory_order_relaxed);
        batch_spec_drafted_.store(0u, std::memory_order_relaxed);
        batch_spec_accepted_.store(0u, std::memory_order_relaxed);
    }

    // Called from the server's note_prefill telemetry hook on SOLO c=1 requests to mirror
    // prompt_n/cache_n into the active SOLO RequestProgress with 0% per-request hook-swap cost.
    void note_solo_prefill(int prompt_n, int cache_n) noexcept {
        solo_live_prompt_n_.store(prompt_n, std::memory_order_relaxed);
        solo_live_cache_n_.store(cache_n, std::memory_order_relaxed);
        RequestProgress* p = active_solo_progress_.load(std::memory_order_acquire);
        if (p) {
            p->prompt_n.store(prompt_n, std::memory_order_relaxed);
            p->cache_n.store(cache_n, std::memory_order_relaxed);
            p->prefill_noted.store(true, std::memory_order_release);
        }
    }

    static size_t estimated_slab_bytes_for_slots(const BatchCapabilities& caps, int n_slots) noexcept {
        constexpr size_t kVmmChunk = 2ULL << 20;
        const size_t dyn_slabs = (n_slots > 1) ? static_cast<size_t>(n_slots - 1) : 0ULL;
        const size_t raw_slab  = dyn_slabs * caps.fixed_state_bytes_per_slot;
        return (raw_slab > 0ULL)
            ? (((raw_slab + kVmmChunk - 1ULL) / kVmmChunk) * kVmmChunk)
            : 0ULL;
    }

    // Pure dry-run admission evaluator for `--check-request` and unit tests.
    // Computes the live elastic KV page ceiling when `n_slots` concurrent GPU slots are active,
    // accounting for retained `committed_slab_bytes` (e.g. slabs still physically pinned by a
    // high-index surviving slot after a traffic burst).
    // Returns `caps.total_kv_pages` unchanged when elastic pooling (`dynamic_vram_budget_bytes`) is disabled.
    static int effective_kv_pages_for_slots(
        const BatchCapabilities& caps,
        int n_slots,
        size_t committed_slab_bytes = 0) noexcept
    {
        if (caps.total_kv_pages <= 0) return 0;
        if (caps.dynamic_vram_budget_bytes == 0ULL || caps.kv_bytes_per_page == 0ULL) {
            return caps.total_kv_pages;
        }
        constexpr size_t kVmmChunk = 2ULL << 20;
        const size_t est_slab  = estimated_slab_bytes_for_slots(caps, n_slots);
        const size_t slab_comm = (std::max)(est_slab, committed_slab_bytes);
        if (slab_comm >= caps.dynamic_vram_budget_bytes) return 0;
        const size_t kv_avail  = caps.dynamic_vram_budget_bytes - slab_comm;
        if (kv_avail < kVmmChunk) return 0;
        const size_t kv_align  = (kv_avail / kVmmChunk) * kVmmChunk;
        const size_t dyn_pages = kv_align / caps.kv_bytes_per_page;
        return static_cast<int>((std::min)(dyn_pages, static_cast<size_t>(caps.total_kv_pages)));
    }

    static AdmissionCheckReport evaluate_admission(
        const BatchCapabilities& caps,
        const BatchSchedulerConfig& cfg,
        int prompt_tokens,
        int max_tokens,
        int simulated_slots = 1)
    {
        AdmissionCheckReport rep;
        const int eff_max     = resolve_effective_max_slots(caps, cfg);
        const int page_tokens = (caps.kv_page_tokens > 0) ? caps.kv_page_tokens : kKvPageTokens;
        const int sim_slots   = (std::max)(1, simulated_slots);
        const int pool_tokens = (caps.context_pool_tokens > 0)
            ? caps.context_pool_tokens
            : (caps.total_kv_pages > 0 ? caps.total_kv_pages * page_tokens : 0);
        const int base_pages  = (caps.total_kv_pages > 0)
            ? caps.total_kv_pages
            : ((pool_tokens > 0) ? ((pool_tokens + page_tokens - 1) / page_tokens) : 0);
        const int total_pages = (caps.dynamic_vram_budget_bytes > 0ULL && caps.total_kv_pages > 0)
            ? effective_kv_pages_for_slots(caps, sim_slots)
            : base_pages;

        const int p_tok       = (std::max)(0, prompt_tokens);
        const int m_tok       = (std::max)(0, max_tokens);
        const int floor_tok   = cfg.kv_floor.required_decode_tokens(m_tok, pool_tokens, p_tok);
        const int64_t req_tok = static_cast<int64_t>(p_tok) + static_cast<int64_t>(floor_tok);
        const int pages_slot  = (req_tok > 0)
            ? static_cast<int>((req_tok + static_cast<int64_t>(page_tokens) - 1LL) / static_cast<int64_t>(page_tokens))
            : 0;
        const int64_t total_req_64 = static_cast<int64_t>(pages_slot) * static_cast<int64_t>(sim_slots);
        const int total_req = (total_req_64 > static_cast<int64_t>(INT_MAX))
            ? INT_MAX
            : static_cast<int>(total_req_64);

        rep.effective_max_slots   = eff_max;
        rep.context_pool_tokens   = pool_tokens;
        rep.prompt_tokens         = p_tok;
        rep.max_tokens            = m_tok;
        rep.kv_floor_tokens       = floor_tok;
        rep.pages_per_slot        = pages_slot;
        rep.total_pages_required  = total_req;
        rep.total_pages_available = total_pages;

        const int slot_ctx_limit = effective_slot_ctx_limit(caps);
        const bool exceeds_pool_tokens = (pool_tokens > 0) &&
            (p_tok >= pool_tokens || req_tok > static_cast<int64_t>(pool_tokens));
        const bool exceeds_pool_pages  = (total_pages > 0 && pages_slot > total_pages);
        const bool exceeds_slot_ctx    = (slot_ctx_limit > 0 && p_tok >= slot_ctx_limit);
        const bool can_solo_fallback   = (!exceeds_slot_ctx) &&
                                         (caps.max_context_per_slot > 0) &&
                                         (pool_tokens > 0) &&
                                         (caps.max_context_per_slot > pool_tokens) &&
                                         (p_tok < caps.max_context_per_slot);
        if ((exceeds_pool_tokens || exceeds_pool_pages || exceeds_slot_ctx) && !can_solo_fallback) {
            rep.admitted    = false;
            rep.http_status = 400;
            rep.error_code  = "context_kv_room";
            std::ostringstream msg;
            if (exceeds_slot_ctx && !exceeds_pool_tokens) {
                msg << "Prompt length (" << p_tok << " tokens) leaves no room to generate within per-slot context limit ("
                    << slot_ctx_limit << " tokens)";
            } else if (pool_tokens > 0 && p_tok >= pool_tokens) {
                msg << "Prompt length (" << p_tok << " tokens) leaves no room to generate within shared pool capacity ("
                    << pool_tokens << " tokens / " << total_pages << " pages)";
            } else {
                msg << "Request requires " << req_tok << " tokens (" << p_tok << " prompt + "
                    << floor_tok << " kv_floor; " << pages_slot << " KV pages), exceeding shared pool capacity ("
                    << pool_tokens << " tokens / " << total_pages << " pages)";
            }
            rep.message    = msg.str();
            rep.will_queue = false;
            return rep;
        }
        if (exceeds_pool_tokens || exceeds_pool_pages) {
            rep.admitted    = true;
            rep.http_status = 200;
            rep.error_code.clear();
            rep.solo_only   = true;
            rep.will_queue  = (sim_slots > 1);
            rep.message     = "Admitted for solo-only long-context execution (fits max_ctx; exceeds shared batch KV pool)";
            return rep;
        }

        rep.admitted    = true;
        rep.http_status = 200;
        rep.error_code.clear();
        rep.will_queue  = (sim_slots > eff_max) || (total_pages > 0 && total_req > total_pages);
        if (rep.will_queue) {
            rep.message = "Admitted (concurrent load exceeds immediate slot/KV headroom; excess requests will queue)";
        } else {
            rep.message = "Admitted within immediate slot and KV pool headroom";
        }
        return rep;
    }

    // Effective concurrency cap (clamped to [1..kMaxBatchSlots] & runner capabilities).
    int effective_max_slots() const noexcept {
        return effective_max_slots_atomic_.load(std::memory_order_acquire);
    }

    SchedulerMode current_mode() const noexcept {
        return mode_atomic_.load(std::memory_order_acquire);
    }

    ActiveModelLimits active_limits() const {
        std::lock_guard<std::mutex> lk(mu_);
        ActiveModelLimits lim;
        const int eff = resolve_effective_max_slots(cached_caps_, cfg_);
        lim.effective_max_slots          = eff;
        lim.max_slots                    = (cfg_.max_slots > 0)
            ? cfg_.max_slots
            : ((cached_caps_.max_slots_configured > 0) ? cached_caps_.max_slots_configured : eff);
        lim.context_pool_tokens          = cached_caps_.context_pool_tokens;
        lim.max_queue                    = cfg_.max_queue_depth;
        lim.queue_timeout_s              = cfg_.queue_timeout_ms / 1000;
        lim.kv_floor                     = cfg_.kv_floor.to_string();
        lim.supports_continuous_batching = cached_caps_.supports_continuous_batching;
        return lim;
    }

    // --- IBatchIngress implementation ---
    IngressSubmitOutcome execute_request(
        const GenerateRequest& req,
        RequestProgress& progress,
        TokenCallback on_piece,
        QueueHeartbeatCallback on_queued_heartbeat) override
    {
        if (progress.cancelled.load(std::memory_order_acquire)) {
            return make_reject(IngressRejectKind::kCancelled499, 499, "cancelled", "Request cancelled before admission", 0);
        }

        IModelRunner* runner = nullptr;
        BatchCapabilities caps{};
        BatchSchedulerConfig cfg{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (draining_ || stopping_ || runner_ == nullptr) {
                return make_reject(
                    IngressRejectKind::kDraining503, 503, "draining",
                    "Server is draining or no active model runner is bound", 2);
            }
            if (static_cast<int>(queue_.size()) >= cfg_.max_queue_depth) {
                return make_reject(
                    IngressRejectKind::kQueueFull429, 429, "queue_full",
                    "Admission queue is full; retry shortly", 1);
            }
            if (!started_) {
                start_locked();
            }
            ++in_flight_requests_;
            runner = runner_;
            caps   = cached_caps_;
            cfg    = cfg_;
        }

        struct InFlightGuard {
            BatchScheduler* self;
            ~InFlightGuard() {
                std::lock_guard<std::mutex> lk(self->mu_);
                --self->in_flight_requests_;
                if (self->in_flight_requests_ == 0) {
                    self->drain_cv_.notify_all();
                }
            }
        } in_flight_guard{this};

        // Pre-queue tokenization & context/KV room fail-fast (when runner supports tokenize_for_batch).
        // Multimodal requests (`!req.images.empty()`) MUST run exclusively on the SOLO fast path:
        // BatchSlotInit does not carry image payloads, and text-only tokenization under-counts
        // expanded visual tokens in evaluate_admission().
        std::vector<int32_t> prompt_tokens;
        bool tokenized = false;
        const bool req_has_images = !req.images.empty();
        bool solo_only = req_has_images;
        int required_pages = 0;
        if (!req_has_images) {
            std::string tok_err;
            bool tok_ok = false;
            try {
                tok_ok = runner->tokenize_for_batch(req, prompt_tokens, tok_err);
            } catch (const std::exception& e) {
                tok_ok  = false;
                tok_err = e.what();
            } catch (...) {
                tok_ok  = false;
                tok_err = "tokenize_for_batch threw unknown exception";
            }
            if (tok_ok) {
                tokenized = true;
                const AdmissionCheckReport chk = evaluate_admission(
                    caps, cfg, static_cast<int>(prompt_tokens.size()), req.max_tokens, 1);
                if (!chk.admitted) {
                    return make_reject(
                        IngressRejectKind::kContextKvRoom400, 400,
                        chk.error_code.empty() ? "context_kv_room" : chk.error_code,
                        chk.message, 0);
                }
                required_pages = chk.pages_per_slot;
                solo_only      = chk.solo_only ||
                                 (req.logprobs && !caps.supports_batch_logprobs) ||
                                 (req.response_format.active() && !caps.supports_response_format);
            } else if (caps.supports_continuous_batching) {
                return make_reject(
                    IngressRejectKind::kContextKvRoom400, 400, "invalid_request_error",
                    tok_err.empty() ? "tokenize_for_batch failed" : tok_err, 0);
            } else if (req.logprobs || req.response_format.active()) {
                solo_only = true;
            }
        }

        auto ticket = std::make_shared<RequestTicket>();
        ticket->req_id         = next_req_id_.fetch_add(1u, std::memory_order_relaxed);
        ticket->req            = &req;
        ticket->progress       = &progress;
        ticket->on_piece       = std::move(on_piece);
        ticket->prompt_tokens  = std::move(prompt_tokens);
        ticket->tokenized      = tokenized;
        ticket->solo_only      = solo_only;
        ticket->required_pages = required_pages;
        ticket->enqueued_us    = now_us();

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (draining_ || stopping_ || runner_ != runner) {
                return make_reject(
                    IngressRejectKind::kDraining503, 503, "draining",
                    "Server entered draining state before admission", 2);
            }
            if (static_cast<int>(queue_.size()) >= cfg_.max_queue_depth) {
                return make_reject(
                    IngressRejectKind::kQueueFull429, 429, "queue_full",
                    "Admission queue is full; retry shortly", 1);
            }
            queue_.push_back(ticket);
            const bool active_solo_is_solo_only =
                (solo_ticket_ != nullptr &&
                 (solo_ticket_->solo_only ||
                  (solo_ticket_->req != nullptr &&
                   (!solo_ticket_->req->images.empty() ||
                    solo_ticket_->req->logprobs ||
                    solo_ticket_->req->response_format.active()))));
            if (mode_ == SchedulerMode::SOLO && solo_running_ &&
                !active_solo_is_solo_only && !ticket->solo_only &&
                !req_has_images &&
                caps.supports_solo_promotion &&
                resolve_effective_max_slots(caps, cfg_) > 1) {
                solo_promote_signaled_ = true;
                runner->signal_solo_promote(); // noexcept mapped-memory store under mu_ (prevents stale signal race)
            }
        }
        sched_cv_.notify_one();

        // Phase A: Wait in admission queue with periodic SSE heartbeats, timeout, and cancel support.
        const int hb_ms = (cfg.heartbeat_interval_ms > 0) ? cfg.heartbeat_interval_ms : 2000;
        while (true) {
            TicketState st_now = TicketState::kQueued;
            {
                std::unique_lock<std::mutex> tlk(ticket->ticket_mu);
                if (ticket->state != TicketState::kQueued) {
                    st_now = ticket->state;
                } else {
                    int wait_ms = hb_ms;
                    if (cfg.queue_timeout_ms > 0) {
                        const int64_t elapsed_ms = (now_us() - ticket->enqueued_us) / 1000LL;
                        const int64_t rem_ms = static_cast<int64_t>(cfg.queue_timeout_ms) - elapsed_ms;
                        if (rem_ms <= 0) {
                            wait_ms = 0;
                        } else if (rem_ms < static_cast<int64_t>(wait_ms)) {
                            wait_ms = static_cast<int>(rem_ms);
                        }
                    }
                    if (wait_ms > 0) {
                        ticket->ticket_cv.wait_for(
                            tlk,
                            std::chrono::milliseconds(wait_ms),
                            [&]() {
                                return ticket->state != TicketState::kQueued ||
                                       ticket->cancelled ||
                                       progress.cancelled.load(std::memory_order_acquire);
                            });
                    }
                    st_now = ticket->state;
                }
            }

            if (st_now != TicketState::kQueued) {
                break;
            }

            // Check client disconnect / cancel while queued.
            if (progress.cancelled.load(std::memory_order_acquire)) {
                if (try_cancel_queued_ticket(
                        ticket, IngressRejectKind::kCancelled499, 499,
                        "cancelled", "Client disconnected while queued", 0)) {
                    return ticket->outcome;
                }
                continue;
            }

            // Check queue wait timeout.
            if (cfg.queue_timeout_ms > 0) {
                const int64_t elapsed_ms = (now_us() - ticket->enqueued_us) / 1000LL;
                if (elapsed_ms >= static_cast<int64_t>(cfg.queue_timeout_ms)) {
                    if (try_cancel_queued_ticket(
                            ticket, IngressRejectKind::kQueueTimeout503, 503,
                            "queue_timeout", "Request exceeded queue_timeout waiting for a batch slot", 1)) {
                        return ticket->outcome;
                    }
                    continue;
                }
            }

            // Emit queued heartbeat with current 1-based queue position.
            int q_pos = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t i = 0; i < queue_.size(); ++i) {
                    if (queue_[i].get() == ticket.get()) {
                        q_pos = static_cast<int>(i) + 1;
                        break;
                    }
                }
            }
            if (q_pos > 0 && on_queued_heartbeat) {
                const bool alive = on_queued_heartbeat(q_pos);
                if (!alive || progress.cancelled.load(std::memory_order_acquire)) {
                    progress.cancelled.store(true, std::memory_order_release);
                    if (try_cancel_queued_ticket(
                            ticket, IngressRejectKind::kCancelled499, 499,
                            "cancelled", "Client disconnected during queue heartbeat", 0)) {
                        return ticket->outcome;
                    }
                }
            }
        }

        // Phase B: If running in SOLO mode, wait until SOLO completes (or seamlessly promotes to BATCH!).
        {
            std::unique_lock<std::mutex> tlk(ticket->ticket_mu);
            ticket->ticket_cv.wait(tlk, [&]() {
                return ticket->state != TicketState::kRunningSolo;
            });
            if (ticket->state == TicketState::kFinished) {
                return ticket->outcome;
            }
        }

        // Phase C: Running in BATCH mode — HTTP worker drains `Slot::token_ring`, decodes UTF-8 pieces,
        // and invokes `on_piece` strictly off the GPU scheduler thread!
        const int slot_id = ticket->assigned_slot;
        if (slot_id < 0 || slot_id >= kMaxBatchSlots) {
            return make_reject(
                IngressRejectKind::kInternalError500, 500, "internal_error",
                "Invalid assigned batch slot", 0);
        }

        auto& sl = slots_->slots[static_cast<size_t>(slot_id)];
        auto& rt = slot_rt_[static_cast<size_t>(slot_id)];

        std::string utf8_carry = ticket->initial_utf8_carry;
        std::string piece;
        const bool req_logprobs = (ticket->req != nullptr && ticket->req->logprobs);
        const int  vocab_size   = req_logprobs ? runner->info().vocab_size : 0;
        std::vector<TokenLogprobStep> worker_token_logprobs;
        if (req_logprobs) {
            const int reserve_n = (ticket->req->max_tokens > 0)
                ? (std::min)(ticket->req->max_tokens, 8192)
                : 256;
            worker_token_logprobs.reserve(static_cast<size_t>(reserve_n));
        }
        int  worker_consumed_tokens = ticket->promoted_emitted_tokens;
        bool client_cancelled       = false;
        bool stop_matched           = false;
        bool saw_terminal           = false;
        bool saw_error              = false;
        bool saw_cancel             = false;
        bool rechecked_after_done   = false;

        auto mark_stop_matched = [&]() noexcept {
            stop_matched = true;
            ticket->stop_matched_tokens.store(worker_consumed_tokens, std::memory_order_release);
            ticket->stop_matched_finish.store(true, std::memory_order_release);
        };

        // Deliver any stop-filter bytes held back by SOLO before popping the first batch token.
        if (!ticket->promoted_pending_stop_text.empty()) {
            if (ticket->force_cancelled.load(std::memory_order_acquire)) {
                saw_cancel = true;
            } else if (progress.stop_matched.load(std::memory_order_acquire)) {
                mark_stop_matched();
                sched_cv_.notify_one();
            } else if (progress.cancelled.load(std::memory_order_acquire) ||
                       ticket->ticket_cancelled.load(std::memory_order_acquire)) {
                client_cancelled = true;
                sched_cv_.notify_one();
            } else if (ticket->on_piece && !ticket->on_piece(ticket->promoted_pending_stop_text)) {
                if (progress.stop_matched.load(std::memory_order_acquire)) {
                    mark_stop_matched();
                } else {
                    progress.cancelled.store(true, std::memory_order_release);
                    client_cancelled = true;
                }
                sched_cv_.notify_one();
            }
            ticket->promoted_pending_stop_text.clear();
        }

        TokenRingEntry local_batch[64];
        while (!stop_matched && !client_cancelled && !saw_cancel) {
            if (ticket->force_cancelled.load(std::memory_order_acquire)) {
                saw_cancel = true;
                break;
            }
            if (progress.stop_matched.load(std::memory_order_acquire)) {
                mark_stop_matched();
                sched_cv_.notify_one();
                break;
            }
            if (progress.cancelled.load(std::memory_order_acquire) ||
                ticket->ticket_cancelled.load(std::memory_order_acquire)) {
                client_cancelled = true;
                sched_cv_.notify_one();
                break;
            }

            int popped = 0;
            bool owner_lost = false;
            bool cleared_backpressure = false;
            rt.reader_in_ring.fetch_add(1, std::memory_order_seq_cst);
            if (rt.owner_req_id.load(std::memory_order_seq_cst) != ticket->req_id) {
                owner_lost = true;
            } else {
                while (popped < 64 && sl.token_ring.try_pop(local_batch[popped])) {
                    ++popped;
                }
                if (popped > 0) {
                    cleared_backpressure = rt.ring_backpressured.exchange(false, std::memory_order_acq_rel);
                }
            }
            rt.reader_in_ring.fetch_sub(1, std::memory_order_release);

            if (cleared_backpressure) {
                sched_cv_.notify_one();
            }

            if (popped > 0) {
                rechecked_after_done = false;
                for (int i = 0; i < popped; ++i) {
                    const TokenRingEntry& e = local_batch[i];
                    if (e.flags & kTokFlagError) {
                        saw_error    = true;
                        saw_terminal = true;
                        break;
                    }
                    if (e.flags & kTokFlagCancel) {
                        saw_cancel   = true;
                        saw_terminal = true;
                        break;
                    }
                    if (e.token_id >= 0) {
                        const bool is_eos_entry = ((e.flags & kTokFlagEos) != 0);
                        ++worker_consumed_tokens;
                        if (req_logprobs && !is_eos_entry) {
                            GpuTokenLogprobPod pod{};
                            bool has_pod = false;
                            {
                                std::lock_guard<std::mutex> tlk(ticket->ticket_mu);
                                if (!ticket->logprob_queue.empty()) {
                                    pod = ticket->logprob_queue.front();
                                    ticket->logprob_queue.pop_front();
                                    has_pod = true;
                                }
                            }
                            if (!has_pod) {
                                pod.chosen_id      = e.token_id;
                                pod.chosen_logprob = -100.0f;
                                pod.top_k          = 0;
                            }
                            TokenLogprobStep lstep = gpu_logprob_pod_to_step(
                                pod, vocab_size,
                                [&](int32_t id) { return runner->decode_single_token_raw(id); });
                            if (ticket->req->on_token_logprob) {
                                ticket->req->on_token_logprob(lstep);
                            }
                            worker_token_logprobs.push_back(std::move(lstep));
                        }
                        piece.clear();
                        if (runner->decode_token_piece(e.token_id, utf8_carry, piece) && !piece.empty()) {
                            if (ticket->on_piece && !ticket->on_piece(piece)) {
                                if (progress.stop_matched.load(std::memory_order_acquire)) {
                                    mark_stop_matched();
                                } else {
                                    progress.cancelled.store(true, std::memory_order_release);
                                    client_cancelled = true;
                                }
                                sched_cv_.notify_one();
                                break;
                            }
                        }
                    }
                    if ((e.flags & kTokFlagFinish) || (e.flags & kTokFlagEos)) {
                        saw_terminal = true;
                        break;
                    }
                }
                if (saw_terminal || client_cancelled || stop_matched) break;
                continue;
            }

            if (owner_lost) {
                saw_cancel = true;
                break;
            }

            std::unique_lock<std::mutex> tlk(ticket->ticket_mu);
            if (ticket->force_cancelled.load(std::memory_order_acquire)) {
                saw_cancel = true;
                break;
            }
            if (ticket->batch_done) {
                if (rechecked_after_done) {
                    saw_terminal = true;
                    break;
                }
                // Perform one final reader_in_ring-guarded pop pass after observing batch_done.
                rechecked_after_done = true;
                continue;
            }
            ticket->ring_has_data = false;
            ticket->ticket_cv.wait_for(
                tlk,
                std::chrono::milliseconds(5),
                [&]() {
                    return ticket->ring_has_data ||
                           ticket->batch_done ||
                           ticket->force_cancelled.load(std::memory_order_acquire) ||
                           ticket->ticket_cancelled.load(std::memory_order_acquire) ||
                           progress.stop_matched.load(std::memory_order_acquire) ||
                           progress.cancelled.load(std::memory_order_acquire);
                });
        }

        // Flush any remaining UTF-8 carry bytes on clean normal completion.
        if (saw_terminal && !client_cancelled && !saw_cancel && !saw_error && !stop_matched && !utf8_carry.empty()) {
            if (ticket->on_piece) {
                if (!ticket->on_piece(utf8_carry)) {
                    if (progress.stop_matched.load(std::memory_order_acquire)) {
                        mark_stop_matched();
                        sched_cv_.notify_one();
                    } else {
                        progress.cancelled.store(true, std::memory_order_release);
                        client_cancelled = true;
                        sched_cv_.notify_one();
                    }
                }
            }
            utf8_carry.clear();
        }

        // Notify GPU scheduler that worker has finished draining this slot's ring and wait for GPU
        // to finalize `ticket->outcome` (releasing runner slot if client-cancelled or stop-matched).
        IngressSubmitOutcome out;
        {
            std::unique_lock<std::mutex> tlk(ticket->ticket_mu);
            ticket->worker_done = true;
            if (!ticket->batch_done && !ticket->force_cancelled.load(std::memory_order_acquire)) {
                tlk.unlock();
                sched_cv_.notify_one();
                tlk.lock();
                ticket->ticket_cv.wait(tlk, [&]() {
                    return ticket->batch_done ||
                           ticket->force_cancelled.load(std::memory_order_acquire);
                });
            }
            out = ticket->outcome;
        }
        sched_cv_.notify_one();

        if (stop_matched || progress.stop_matched.load(std::memory_order_acquire)) {
            out.reject                  = IngressRejectKind::kNone;
            out.http_status             = 200;
            out.error_code.clear();
            out.error_message.clear();
            out.stats.completion_tokens = worker_consumed_tokens;
            out.stats.finish_reason     = "stop";
        } else if (client_cancelled || saw_cancel) {
            if (out.reject == IngressRejectKind::kNone) {
                out.reject        = IngressRejectKind::kCancelled499;
                out.http_status   = 499;
                out.error_code    = "cancelled";
                out.error_message = "Client cancelled streaming request";
            }
        } else if (saw_error && out.reject == IngressRejectKind::kNone) {
            out.reject        = IngressRejectKind::kInternalError500;
            out.http_status   = 500;
            out.error_code    = "internal_error";
            out.error_message = "Batch execution failed";
        }
        if (req_logprobs) {
            out.stats.token_logprobs = std::move(worker_token_logprobs);
        }
        return out;
    }

    BatchTelemetrySnapshot telemetry_snapshot() const override {
        std::lock_guard<std::mutex> lk(mu_);
        BatchTelemetrySnapshot snap = telemetry_cache_;
        snap.batch_mode          = scheduler_mode_name(mode_);
        snap.queued_requests     = static_cast<int>(queue_.size());
        snap.max_slots           = resolve_effective_max_slots(cached_caps_, cfg_);
        snap.max_queue           = cfg_.max_queue_depth;
        snap.batch_spec_rounds   = batch_spec_rounds_.load(std::memory_order_relaxed);
        snap.batch_spec_drafted  = batch_spec_drafted_.load(std::memory_order_relaxed);
        snap.batch_spec_accepted = batch_spec_accepted_.load(std::memory_order_relaxed);
        if (snap.kv_pages_total == 0) {
            snap.kv_pages_total = cached_caps_.total_kv_pages;
        }
        if (mode_ == SchedulerMode::SOLO && solo_running_ && solo_ticket_) {
            snap.active_slots = 1;
            snap.slots.clear();
            BatchSlotTelemetry st;
            st.id       = 0;
            st.phase    = "solo";
            st.prompt_n = solo_live_prompt_n_.load(std::memory_order_relaxed);
            st.cache_n  = solo_live_cache_n_.load(std::memory_order_relaxed);
            st.gen_n    = solo_gen_tokens_.load(std::memory_order_relaxed);
            snap.slots.push_back(std::move(st));
        }
        return snap;
    }

    void begin_drain_and_wait() override {
        std::unique_lock<std::mutex> lk(mu_);
        draining_ = true;
        cancel_all_queued_locked(
            IngressRejectKind::kDraining503, 503, "draining",
            "Server draining for hot-swap or shutdown", 2);
        if (!started_ || stopping_) {
            set_mode_locked(SchedulerMode::DRAINING);
            drain_cv_.wait(lk, [&]() {
                return in_flight_requests_ == 0 && !solo_running_ && active_slots_locked_count_ == 0;
            });
            return;
        }
        sched_cv_.notify_all();
        drain_cv_.wait(lk, [&]() {
            return in_flight_requests_ == 0 &&
                   queue_.empty() &&
                   !solo_running_ &&
                   active_slots_locked_count_ == 0 &&
                   (mode_ == SchedulerMode::DRAINING || stopping_);
        });
    }

    void end_drain() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            draining_ = false;
            if (mode_ == SchedulerMode::DRAINING) {
                set_mode_locked(SchedulerMode::IDLE);
            }
        }
        sched_cv_.notify_all();
    }

private:
    enum class TicketState : uint8_t {
        kQueued       = 0,
        kRunningSolo  = 1,
        kRunningBatch = 2,
        kFinished     = 3,
    };

    struct RequestTicket {
        uint64_t                 req_id         = 0;
        const GenerateRequest*   req            = nullptr;
        RequestProgress*         progress       = nullptr;
        TokenCallback            on_piece;
        std::vector<int32_t>     prompt_tokens;
        std::string              initial_utf8_carry;
        std::string              promoted_pending_stop_text;
        int                      promoted_emitted_tokens = 0;
        bool                     tokenized      = false;
        bool                     solo_only      = false;
        int                      required_pages = 0;
        int64_t                  enqueued_us    = 0;
        int64_t                  admitted_us    = 0;

        std::mutex               ticket_mu;
        std::condition_variable  ticket_cv;
        TicketState              state          = TicketState::kQueued;
        int                      assigned_slot  = -1;
        bool                     cancelled      = false;
        bool                     ring_has_data  = false;
        bool                     batch_done     = false;
        bool                     worker_done    = false;
        std::atomic<bool>        ticket_cancelled{false};
        std::atomic<bool>        stop_matched_finish{false};
        std::atomic<int>         stop_matched_tokens{-1};
        std::atomic<bool>        force_cancelled{false};
        IngressSubmitOutcome     outcome;
        std::deque<GpuTokenLogprobPod> logprob_queue; // Guarded by ticket_mu; ONLY touched when req->logprobs == true
    };

    struct SlotRuntime {
        std::shared_ptr<RequestTicket> ticket; // Guarded by mu_ for ALL reads/writes/resets!
        bool                           gpu_active           = false;
        bool                           runner_slot_admitted = false;
        bool                           finish_pending       = false;
        int32_t                        last_emitted_tok     = -1;
        double                         solo_prefill_ms      = 0.0;
        double                         solo_decode_ms       = 0.0;
        std::deque<TokenRingEntry>     overflow_queue;
        std::atomic<uint64_t>          owner_req_id{0};
        std::atomic<int>               reader_in_ring{0};
        std::atomic<bool>              ring_backpressured{false};

        void reset_non_ticket() noexcept {
            gpu_active           = false;
            runner_slot_admitted = false;
            finish_pending       = false;
            last_emitted_tok     = -1;
            solo_prefill_ms      = 0.0;
            solo_decode_ms       = 0.0;
            overflow_queue.clear();
            owner_req_id.store(0u, std::memory_order_release);
            // NOTE: Do NOT store 0 to reader_in_ring; fetch_add/fetch_sub is self-balancing.
            ring_backpressured.store(false, std::memory_order_release);
        }

        void reset() noexcept {
            ticket.reset();
            reset_non_ticket();
        }
    };

    template <typename ReqT>
    static void populate_optional_sampling_fields(BatchSlotInit& init, const ReqT& req) noexcept {
        if constexpr (requires(const ReqT& r) { r.min_p; }) {
            init.min_p = req.min_p;
        } else {
            init.min_p = 0.0f;
        }
        if constexpr (requires(const ReqT& r) { r.has_min_p; }) {
            init.has_min_p = req.has_min_p;
        } else {
            init.has_min_p = false;
        }
        if constexpr (requires(const ReqT& r) { r.has_seed; }) {
            init.has_seed = req.has_seed;
        } else {
            init.has_seed = (req.seed != 0);
        }
        if constexpr (requires(const ReqT& r) { r.reasoning_effort; }) {
            init.reasoning_effort = req.reasoning_effort;
        } else {
            init.reasoning_effort.clear();
        }
        if constexpr (requires(const ReqT& r) { r.has_thinkingless_scale; }) {
            init.has_thinkingless_scale = req.has_thinkingless_scale;
        } else {
            init.has_thinkingless_scale = false;
        }
        if constexpr (requires(const ReqT& r) { r.thinkingless_scale; }) {
            init.thinkingless_scale = req.thinkingless_scale;
        } else {
            init.thinkingless_scale = 0.0f;
        }
    }

    int sum_active_leased_pages() const noexcept {
        int sum = 0;
        for (size_t i = 0; i < kMaxBatchSlots; ++i) {
            if (slots_->slots[i].occupied && slot_rt_[i].gpu_active) {
                sum += slots_->slots[i].pages_leased;
            }
        }
        return sum;
    }

    static bool is_ticket_cancelled(const std::shared_ptr<RequestTicket>& t) noexcept {
        if (!t) return true;
        if (t->ticket_cancelled.load(std::memory_order_acquire)) return true;
        if (t->progress && t->progress->cancelled.load(std::memory_order_acquire)) return true;
        return false;
    }

    static bool is_ticket_stop_matched(const std::shared_ptr<RequestTicket>& t) noexcept {
        if (!t) return false;
        if (t->stop_matched_finish.load(std::memory_order_acquire)) return true;
        if (t->progress && t->progress->stop_matched.load(std::memory_order_acquire)) return true;
        return false;
    }

    static bool is_ticket_penalties_active(
        const std::shared_ptr<RequestTicket>& t,
        const BatchSchedulerConfig& cfg) noexcept
    {
        if (!t || !t->req) return false;
        const GenerateRequest& r = *t->req;
        const float eff_pres = r.has_presence_penalty
            ? r.presence_penalty
            : ((r.presence_penalty != 0.0f) ? r.presence_penalty : cfg.default_presence_penalty);
        const float eff_freq = r.has_frequency_penalty
            ? r.frequency_penalty
            : ((r.frequency_penalty != 0.0f) ? r.frequency_penalty : cfg.default_frequency_penalty);
        const float eff_rep  = r.has_repetition_penalty
            ? r.repetition_penalty
            : ((r.repetition_penalty > 0.0f && r.repetition_penalty != 1.0f)
                   ? r.repetition_penalty
                   : cfg.default_repetition_penalty);
        return (eff_pres != 0.0f) || (eff_freq != 0.0f) || (eff_rep > 0.0f && eff_rep != 1.0f);
    }

    static int resolve_stop_matched_tokens(const std::shared_ptr<RequestTicket>& t, int32_t sl_gen_n) noexcept {
        if (!t) return static_cast<int>(sl_gen_n);
        const int matched_toks = t->stop_matched_tokens.load(std::memory_order_acquire);
        if (matched_toks >= 0) {
            return (std::min)(matched_toks, static_cast<int>(sl_gen_n));
        }
        return static_cast<int>(sl_gen_n);
    }

    static int64_t now_us() noexcept {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    static IngressSubmitOutcome make_reject(
        IngressRejectKind kind,
        int http_status,
        std::string code,
        std::string msg,
        int retry_after_s)
    {
        IngressSubmitOutcome out;
        out.reject        = kind;
        out.http_status   = http_status;
        out.error_code    = std::move(code);
        out.error_message = std::move(msg);
        out.retry_after_s = retry_after_s;
        return out;
    }

    static int resolve_effective_max_slots(
        const BatchCapabilities& caps,
        const BatchSchedulerConfig& cfg) noexcept
    {
        if (!caps.supports_continuous_batching) return 1;
        const int hw = (caps.max_slots_hardware > 0) ? caps.max_slots_hardware : 1;
        int base = (caps.max_slots_configured > 0) ? (std::min)(caps.max_slots_configured, hw) : hw;
        if (cfg.max_slots > 0) {
            base = (std::min)(cfg.max_slots, hw);
        }
        return (std::max)(1, (std::min)(base, kMaxBatchSlots));
    }

    static int effective_slot_ctx_limit(const BatchCapabilities& caps) noexcept {
        return (caps.max_context_per_slot > 0) ? caps.max_context_per_slot : caps.context_pool_tokens;
    }

    void set_mode_locked(SchedulerMode m) noexcept {
        mode_ = m;
        mode_atomic_.store(m, std::memory_order_release);
    }

    void start_locked() {
        if (started_) return;
        stopping_ = false;
        stopping_atomic_.store(false, std::memory_order_release);
        draining_ = false;
        started_  = true;
        sched_thread_ = std::thread([this]() { scheduler_loop(); });
    }

    void cancel_all_queued_locked(
        IngressRejectKind kind,
        int http_status,
        const char* code,
        const char* msg,
        int retry_after_s)
    {
        while (!queue_.empty()) {
            auto t = std::move(queue_.front());
            queue_.pop_front();
            {
                std::lock_guard<std::mutex> tlk(t->ticket_mu);
                if (t->state == TicketState::kQueued) {
                    t->cancelled = true;
                    t->outcome   = make_reject(kind, http_status, code, msg, retry_after_s);
                    t->state     = TicketState::kFinished;
                }
            }
            t->ticket_cv.notify_all();
        }
    }

    bool try_cancel_queued_ticket(
        const std::shared_ptr<RequestTicket>& ticket,
        IngressRejectKind kind,
        int http_status,
        const char* code,
        const char* msg,
        int retry_after_s)
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::lock_guard<std::mutex> tlk(ticket->ticket_mu);
        if (ticket->state != TicketState::kQueued) {
            return false;
        }
        ticket->cancelled = true;
        ticket->outcome   = make_reject(kind, http_status, code, msg, retry_after_s);
        ticket->state     = TicketState::kFinished;
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (it->get() == ticket.get()) {
                queue_.erase(it);
                break;
            }
        }
        return true;
    }

    // Pop next live (non-cancelled) ticket from queue_. Caller holds mu_.
    std::shared_ptr<RequestTicket> pop_live_queued_locked() {
        while (!queue_.empty()) {
            auto t = queue_.front();
            queue_.pop_front();
            bool dead = false;
            {
                std::lock_guard<std::mutex> tlk(t->ticket_mu);
                if (t->cancelled || (t->progress && t->progress->cancelled.load(std::memory_order_acquire))) {
                    if (t->state == TicketState::kQueued) {
                        t->cancelled = true;
                        t->outcome   = make_reject(
                            IngressRejectKind::kCancelled499, 499, "cancelled",
                            "Request cancelled before admission", 0);
                        t->state     = TicketState::kFinished;
                    }
                    dead = true;
                }
            }
            if (dead) {
                t->ticket_cv.notify_all();
                continue;
            }
            return t;
        }
        return nullptr;
    }

    // Safely detach slow/cancelled worker from `slot.token_ring` before resetting the slot.
    void detach_ring_reader_and_reset_slot(int slot_id) {
        auto& sl = slots_->slots[static_cast<size_t>(slot_id)];
        auto& rt = slot_rt_[static_cast<size_t>(slot_id)];
        rt.owner_req_id.store(0u, std::memory_order_seq_cst);
        while (rt.reader_in_ring.load(std::memory_order_seq_cst) != 0) {
            std::this_thread::yield();
        }
        sl.reset(slot_id);
        {
            std::lock_guard<std::mutex> lk(mu_);
            rt.ticket.reset();
        }
        sched_slot_tickets_[static_cast<size_t>(slot_id)].reset();
        rt.reset_non_ticket();
    }

    void clear_slot_live_ticket(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        slot_rt_[static_cast<size_t>(slot_id)].ticket.reset();
    }

    bool push_or_overflow(
        SlotTable<kMaxBatchSlots>::Slot& sl,
        SlotRuntime& rt,
        TokenRingEntry entry,
        int64_t now_ts)
    {
        if (rt.overflow_queue.empty() && sl.token_ring.try_push(entry)) {
            return true;
        }
        if (sl.ring_full_since_us == 0) {
            sl.ring_full_since_us = now_ts;
        }
        rt.ring_backpressured.store(true, std::memory_order_release);
        rt.overflow_queue.push_back(entry);
        return false;
    }

    void wake_slot_worker(int slot_id, bool mark_batch_done) {
        auto& t = sched_slot_tickets_[static_cast<size_t>(slot_id)];
        if (!t) return;
        if (mark_batch_done) {
            clear_slot_live_ticket(slot_id);
        }
        {
            std::lock_guard<std::mutex> tlk(t->ticket_mu);
            t->ring_has_data = true;
            if (mark_batch_done) {
                t->batch_done = true;
            }
        }
        t->ticket_cv.notify_all();
    }

    void release_runner_slot_if_admitted(IModelRunner* runner, int slot_id) noexcept {
        auto& rt = slot_rt_[static_cast<size_t>(slot_id)];
        if (rt.runner_slot_admitted && runner) {
            try {
                runner->batch_release_slot(slot_id);
            } catch (...) {
            }
            rt.runner_slot_admitted = false;
        }
    }

    void finish_slot_gracefully(
        IModelRunner* runner,
        int slot_id,
        const char* finish_reason,
        int64_t end_ts)
    {
        auto& sl = slots_->slots[static_cast<size_t>(slot_id)];
        auto& rt = slot_rt_[static_cast<size_t>(slot_id)];
        auto& st_ticket = sched_slot_tickets_[static_cast<size_t>(slot_id)];
        if (!sl.occupied || !rt.gpu_active) return;

        release_runner_slot_if_admitted(runner, slot_id);
        if (st_ticket) {
            const bool stop_hit = is_ticket_stop_matched(st_ticket);
            const int eff_comp_toks = stop_hit
                ? resolve_stop_matched_tokens(st_ticket, sl.gen_n)
                : static_cast<int>(sl.gen_n);
            std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
            st_ticket->outcome.reject                  = IngressRejectKind::kNone;
            st_ticket->outcome.http_status             = 200;
            st_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
            st_ticket->outcome.stats.completion_tokens = eff_comp_toks;
            st_ticket->outcome.stats.cache_n           = sl.cache_n;
            st_ticket->outcome.stats.prefill_ms        =
                (rt.solo_prefill_ms > 0.0) ? rt.solo_prefill_ms : sl.ttft_ms;
            const double batch_dec_ms =
                (sl.first_tok_us > 0 && end_ts >= sl.first_tok_us)
                    ? static_cast<double>(end_ts - sl.first_tok_us) / 1000.0
                    : 0.0;
            st_ticket->outcome.stats.decode_ms         = rt.solo_decode_ms + batch_dec_ms;
            st_ticket->outcome.stats.finish_reason     = stop_hit ? "stop" : finish_reason;
        }
        push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagFinish, {0, 0, 0}}, end_ts);
        sl.pages_leased = 0;
        rt.gpu_active   = false;
        if (rt.overflow_queue.empty()) {
            wake_slot_worker(slot_id, true);
        } else {
            rt.finish_pending = true;
            wake_slot_worker(slot_id, false);
        }
    }

    void refresh_batch_telemetry(
        const BatchStepResult* last_step,
        int spec_policy_b,
        int kv_pages_total_fallback)
    {
        BatchTelemetrySnapshot snap;
        int gpu_active_n = 0;
        int leased_pages_sum = 0;
        for (size_t i = 0; i < kMaxBatchSlots; ++i) {
            const auto& sl = slots_->slots[i];
            const auto& rt = slot_rt_[i];
            if (!sl.occupied || !rt.gpu_active) continue;
            ++gpu_active_n;
            leased_pages_sum += sl.pages_leased;
            BatchSlotTelemetry st;
            st.id       = sl.id;
            st.phase    = sl.is_prefilling ? "prefill" : "decode";
            st.prompt_n = sl.prompt_n;
            st.cache_n  = sl.cache_n;
            st.gen_n    = sl.gen_n;
            st.ttft_ms  = sl.ttft_ms;
            st.itl_ms   = sl.itl_ema_ms;
            snap.slots.push_back(std::move(st));
        }

        std::lock_guard<std::mutex> lk(mu_);
        active_slots_locked_count_           = slots_->active_count();
        telemetry_cache_.active_slots        = gpu_active_n;
        telemetry_cache_.spec_policy_b       = spec_policy_b;
        telemetry_cache_.batch_spec_rounds   = batch_spec_rounds_.load(std::memory_order_relaxed);
        telemetry_cache_.batch_spec_drafted  = batch_spec_drafted_.load(std::memory_order_relaxed);
        telemetry_cache_.batch_spec_accepted = batch_spec_accepted_.load(std::memory_order_relaxed);
        telemetry_cache_.slots               = std::move(snap.slots);
        if (last_step && last_step->ok) {
            telemetry_cache_.kv_pages_used      = (std::max)(last_step->kv_pages_used, leased_pages_sum);
            telemetry_cache_.kv_pages_total     = (last_step->kv_pages_total > 0) ? last_step->kv_pages_total : kv_pages_total_fallback;
            telemetry_cache_.kv_pages_committed = last_step->kv_pages_committed;
            if (last_step->step_ms > 0.0) {
                const double sec = last_step->step_ms / 1000.0;
                if (last_step->decode_tokens_emitted > 0) {
                    const double inst = static_cast<double>(last_step->decode_tokens_emitted) / sec;
                    telemetry_cache_.agg_decode_tps = (telemetry_cache_.agg_decode_tps <= 0.0)
                        ? inst
                        : (0.8 * telemetry_cache_.agg_decode_tps + 0.2 * inst);
                }
                if (last_step->prefill_tokens_processed > 0) {
                    const double inst = static_cast<double>(last_step->prefill_tokens_processed) / sec;
                    telemetry_cache_.agg_prefill_tps = (telemetry_cache_.agg_prefill_tps <= 0.0)
                        ? inst
                        : (0.8 * telemetry_cache_.agg_prefill_tps + 0.2 * inst);
                }
            }
        } else {
            telemetry_cache_.kv_pages_used  = leased_pages_sum;
            telemetry_cache_.kv_pages_total = kv_pages_total_fallback;
        }
    }

    // Run a single request on the 0.0% overhead SOLO fast path (`runner->generate`).
    // Returns true if the request was seamlessly promoted into Slot[handoff.slot_id] for BATCH mode.
    bool run_solo_request(
        const std::shared_ptr<RequestTicket>& ticket,
        IModelRunner* runner,
        const BatchCapabilities& caps)
    {
        solo_gen_tokens_.store(0, std::memory_order_relaxed);
        solo_live_prompt_n_.store(0, std::memory_order_relaxed);
        solo_live_cache_n_.store(0, std::memory_order_relaxed);
        active_solo_progress_.store(ticket->progress, std::memory_order_release);
        struct SoloProgressGuard {
            std::atomic<RequestProgress*>& ptr;
            ~SoloProgressGuard() { ptr.store(nullptr, std::memory_order_release); }
        } solo_guard{active_solo_progress_};

        GenerateStats st;
        IngressSubmitOutcome err_out;
        bool had_error = false;
        try {
            TokenCallback wrapped_cb = [this, &ticket](const std::string& piece) -> bool {
                if (is_ticket_cancelled(ticket)) {
                    return false;
                }
                solo_gen_tokens_.fetch_add(1, std::memory_order_relaxed);
                if (ticket->on_piece) {
                    const bool ok = ticket->on_piece(piece);
                    if (!ok && ticket->progress &&
                        !ticket->progress->stop_matched.load(std::memory_order_acquire)) {
                        ticket->progress->cancelled.store(true, std::memory_order_release);
                    }
                    return ok;
                }
                return true;
            };
            st = runner->generate(*ticket->req, std::move(wrapped_cb));
        } catch (const std::invalid_argument& e) {
            had_error = true;
            err_out = make_reject(
                IngressRejectKind::kContextKvRoom400, 400,
                optc::classify_bad_request_code(e.what()), e.what(), 0);
        } catch (const std::out_of_range& e) {
            had_error = true;
            err_out = make_reject(
                IngressRejectKind::kContextKvRoom400, 400,
                optc::classify_bad_request_code(e.what()), e.what(), 0);
        } catch (const std::exception& e) {
            had_error = true;
            err_out = make_reject(
                IngressRejectKind::kInternalError500, 500, "internal_error", e.what(), 0);
        }

        active_solo_progress_.store(nullptr, std::memory_order_release);

        // Check whether SOLO exited early to promote seamlessly into BATCH mode.
        // Whenever `st.finish_reason == "promoted"` (or a promote signal was sent for this solo run),
        // ALWAYS call `try_promote_solo(handoff)` regardless of `queue_.empty()` or `draining_` so
        // Req1 is never truncated and Slot 0 is never leaked!
        int eff_max = 1;
        bool was_signaled = false;
        bool has_waiting  = false;
        bool stopping_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            eff_max      = resolve_effective_max_slots(caps, cfg_);
            was_signaled = solo_promote_signaled_;
            has_waiting  = !queue_.empty() &&
                           queue_.front() != nullptr &&
                           !queue_.front()->solo_only &&
                           (queue_.front()->req == nullptr || queue_.front()->req->images.empty()) &&
                           !draining_ && !stopping_;
            stopping_now = stopping_;
        }

        const bool solo_stop_matched_early =
            (ticket->progress && ticket->progress->stop_matched.load(std::memory_order_acquire));
        const bool solo_req_images = (ticket->req != nullptr && !ticket->req->images.empty());
        const bool solo_req_logprobs = (ticket->req != nullptr && ticket->req->logprobs);
        const bool solo_req_rf = (ticket->req != nullptr && ticket->req->response_format.active());
        const bool should_try_promote =
            !had_error &&
            !ticket->solo_only &&
            !solo_req_images &&
            !solo_req_logprobs &&
            !solo_req_rf &&
            caps.supports_solo_promotion &&
            (st.finish_reason == "promoted" || was_signaled ||
             (has_waiting && eff_max > 1 && !solo_stop_matched_early && !is_ticket_cancelled(ticket)));

        if (should_try_promote) {
            SoloPromoteHandoff handoff;
            bool promote_ok = false;
            try {
                promote_ok = runner->try_promote_solo(handoff);
            } catch (const std::exception& e) {
                had_error = true;
                err_out   = make_reject(
                    IngressRejectKind::kInternalError500, 500, "internal_error",
                    std::string("try_promote_solo threw: ") + e.what(), 0);
            } catch (...) {
                had_error = true;
                err_out   = make_reject(
                    IngressRejectKind::kInternalError500, 500, "internal_error",
                    "try_promote_solo threw unknown exception", 0);
            }

            if (promote_ok) {
                const bool req1_done_or_aborted =
                    solo_stop_matched_early || is_ticket_cancelled(ticket) || stopping_now;
                if (handoff.slot_id < 0 || handoff.slot_id >= eff_max) {
                    if (handoff.slot_id >= 0) {
                        try { runner->batch_release_slot(handoff.slot_id); } catch (...) {}
                    }
                    had_error = true;
                    err_out   = make_reject(
                        IngressRejectKind::kInternalError500, 500, "internal_error",
                        "Promoted slot_id is out of effective_max_slots range", 0);
                } else if (req1_done_or_aborted) {
                    // Req1 already matched a stop string, was cancelled, or scheduler is stopping:
                    // release staged Slot 0 immediately (0 leak) and finish cleanly in normal SOLO path.
                    try { runner->batch_release_slot(handoff.slot_id); } catch (...) {}
                } else {
                    const int sid         = handoff.slot_id;
                    const int page_tokens = (caps.kv_page_tokens > 0) ? caps.kv_page_tokens : kKvPageTokens;
                    auto& sl = slots_->slots[static_cast<size_t>(sid)];
                    auto& rt = slot_rt_[static_cast<size_t>(sid)];
                    sl.reset(sid);
                    rt.reset_non_ticket();

                    const int64_t ts = now_us();
                    sl.occupied       = true;
                    sl.is_prefilling  = false;
                    sl.req_id         = ticket->req_id;
                    sl.prompt_n       = handoff.prompt_tokens;
                    sl.cache_n        = handoff.cache_n;
                    sl.prefill_cursor = handoff.prompt_tokens;
                    sl.cur_pos        = handoff.committed_pos;
                    sl.gen_n          = handoff.emitted_tokens;
                    sl.max_gen        = (std::max)(0, ticket->req->max_tokens);
                    const int slot_ctx_limit = effective_slot_ctx_limit(caps);
                    bool promoted_hit_ctx_limit = false;
                    if (slot_ctx_limit > 0) {
                        const int max_room = (std::max)(0, slot_ctx_limit - sl.prompt_n);
                        sl.max_gen = (sl.max_gen > 0) ? (std::min)(sl.max_gen, max_room) : max_room;
                        if (sl.gen_n >= sl.max_gen || sl.cur_pos >= slot_ctx_limit) {
                            promoted_hit_ctx_limit = true;
                        }
                    } else if (sl.max_gen > 0 && sl.gen_n >= sl.max_gen) {
                        promoted_hit_ctx_limit = true;
                    }
                    sl.pages_leased   = (ticket->required_pages > 0)
                        ? (std::max)(ticket->required_pages, (handoff.committed_pos + page_tokens) / page_tokens)
                        : ((handoff.committed_pos + page_tokens) / page_tokens);
                    sl.admitted_us    = ticket->admitted_us;
                    sl.first_tok_us   = (handoff.emitted_tokens > 0) ? ts : 0;
                    sl.last_tok_us    = (handoff.emitted_tokens > 0) ? ts : 0;
                    sl.ttft_ms        = (handoff.solo_prefill_ms > 0.0) ? handoff.solo_prefill_ms : st.prefill_ms;

                    if (ticket->progress) {
                        ticket->progress->prompt_n.store(sl.prompt_n, std::memory_order_relaxed);
                        ticket->progress->cache_n.store(sl.cache_n, std::memory_order_relaxed);
                        ticket->progress->prefill_noted.store(true, std::memory_order_release);
                    }

                    ticket->initial_utf8_carry         = handoff.utf8_carry;
                    ticket->promoted_pending_stop_text = handoff.pending_stop_text;
                    ticket->promoted_emitted_tokens    = handoff.emitted_tokens;

                    sched_slot_tickets_[static_cast<size_t>(sid)] = ticket;
                    rt.gpu_active           = true;
                    rt.runner_slot_admitted = true;
                    rt.last_emitted_tok     = handoff.next_anchor_tok;
                    rt.solo_prefill_ms      = (handoff.solo_prefill_ms > 0.0) ? handoff.solo_prefill_ms : st.prefill_ms;
                    rt.solo_decode_ms       = (handoff.solo_decode_ms > 0.0) ? handoff.solo_decode_ms : st.decode_ms;
                    rt.owner_req_id.store(ticket->req_id, std::memory_order_seq_cst);

                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        rt.ticket                  = ticket;
                        solo_running_              = false;
                        solo_promote_signaled_     = false;
                        solo_ticket_.reset();
                        active_slots_locked_count_ = slots_->active_count();
                        set_mode_locked(SchedulerMode::BATCH);
                        std::lock_guard<std::mutex> tlk(ticket->ticket_mu);
                        ticket->assigned_slot = sid;
                        ticket->state         = TicketState::kRunningBatch;
                    }
                    if (promoted_hit_ctx_limit) {
                        finish_slot_gracefully(runner, sid, "length", ts);
                    }
                    ticket->ticket_cv.notify_all();
                    demote_eligible_since_us_ = 0;
                    return true;
                }
            } else if (!had_error && st.finish_reason == "promoted") {
                // NEVER return truncated HTTP 200 with finish_reason == "promoted" if handoff failed!
                had_error = true;
                err_out   = make_reject(
                    IngressRejectKind::kInternalError500, 500, "internal_error",
                    "Solo promotion handoff failed after early promote exit", 0);
            }
        }

        // Normal SOLO finish: clear solo_ticket_ & solo_running_ under mu_ BEFORE marking
        // ticket->state = kFinished and waking execute_request() (prevents stack UAF on RequestProgress*).
        {
            std::lock_guard<std::mutex> lk(mu_);
            solo_running_          = false;
            solo_promote_signaled_ = false;
            solo_ticket_.reset();
            if (draining_) {
                set_mode_locked(SchedulerMode::DRAINING);
                drain_cv_.notify_all();
            } else if (queue_.empty()) {
                telemetry_cache_.agg_decode_tps  = 0.0;
                telemetry_cache_.agg_prefill_tps = 0.0;
                set_mode_locked(SchedulerMode::IDLE);
            }
        }
        {
            std::lock_guard<std::mutex> tlk(ticket->ticket_mu);
            const bool solo_stop_matched =
                (ticket->progress && ticket->progress->stop_matched.load(std::memory_order_acquire));
            if (had_error) {
                ticket->outcome = std::move(err_out);
            } else if (solo_stop_matched) {
                ticket->outcome.reject              = IngressRejectKind::kNone;
                ticket->outcome.http_status         = 200;
                ticket->outcome.stats               = std::move(st);
                ticket->outcome.stats.finish_reason = "stop";
            } else if (is_ticket_cancelled(ticket)) {
                ticket->outcome       = make_reject(
                    IngressRejectKind::kCancelled499, 499, "cancelled",
                    "Client cancelled solo request", 0);
                ticket->outcome.stats = std::move(st);
            } else {
                ticket->outcome.reject      = IngressRejectKind::kNone;
                ticket->outcome.http_status = 200;
                ticket->outcome.stats       = std::move(st);
            }
            ticket->state = TicketState::kFinished;
        }
        ticket->ticket_cv.notify_all();
        return false;
    }

    // One iteration of the BATCH scheduler loop. Returns true if still in BATCH/demoted-slot loop,
    // false once all slots are drained and mode returned to IDLE/DRAINING.
    bool run_batch_iteration(IModelRunner* runner, const BatchCapabilities& caps, const BatchSchedulerConfig& cfg) {
        const int eff_max = resolve_effective_max_slots(caps, cfg);
        const int64_t ts  = now_us();
        const int64_t slow_limit_us = static_cast<int64_t>((std::max)(1, cfg.slow_client_timeout_ms)) * 1000LL;

        // 1. Check client cancellations, overflow ring drains, slow-client watchdog, and completed worker reclamation.
        for (int sid = 0; sid < kMaxBatchSlots; ++sid) {
            auto& sl = slots_->slots[static_cast<size_t>(sid)];
            auto& rt = slot_rt_[static_cast<size_t>(sid)];
            if (!sl.occupied) continue;

            // 1a. Reclaim slots whose GPU work AND worker drain are both done.
            if (!rt.gpu_active && !rt.finish_pending) {
                bool w_done = false;
                auto& st_ticket = sched_slot_tickets_[static_cast<size_t>(sid)];
                if (st_ticket) {
                    std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
                    w_done = st_ticket->worker_done;
                } else {
                    w_done = true;
                }
                if (w_done) {
                    release_runner_slot_if_admitted(runner, sid);
                    detach_ring_reader_and_reset_slot(sid);
                }
                continue;
            }

            // 1b. Handle stop-string clean finish (`progress->stop_matched`) or client-side cancel.
            auto& cur_ticket = sched_slot_tickets_[static_cast<size_t>(sid)];
            if (cur_ticket && is_ticket_stop_matched(cur_ticket)) {
                release_runner_slot_if_admitted(runner, sid);
                auto done_ticket = cur_ticket;
                const int eff_comp_toks = resolve_stop_matched_tokens(done_ticket, sl.gen_n);
                clear_slot_live_ticket(sid);
                {
                    std::lock_guard<std::mutex> tlk(done_ticket->ticket_mu);
                    done_ticket->outcome.reject                  = IngressRejectKind::kNone;
                    done_ticket->outcome.http_status             = 200;
                    done_ticket->outcome.error_code.clear();
                    done_ticket->outcome.error_message.clear();
                    done_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
                    done_ticket->outcome.stats.completion_tokens = eff_comp_toks;
                    done_ticket->outcome.stats.cache_n           = sl.cache_n;
                    done_ticket->outcome.stats.prefill_ms        =
                        (rt.solo_prefill_ms > 0.0) ? rt.solo_prefill_ms : sl.ttft_ms;
                    const double batch_dec_ms =
                        (sl.first_tok_us > 0 && ts >= sl.first_tok_us)
                            ? static_cast<double>(ts - sl.first_tok_us) / 1000.0
                            : 0.0;
                    done_ticket->outcome.stats.decode_ms         = rt.solo_decode_ms + batch_dec_ms;
                    done_ticket->outcome.stats.finish_reason     = "stop";
                    done_ticket->batch_done                      = true;
                }
                done_ticket->ticket_cv.notify_all();
                rt.gpu_active     = false;
                rt.finish_pending = false;
                detach_ring_reader_and_reset_slot(sid);
                continue;
            }
            if (cur_ticket && is_ticket_cancelled(cur_ticket)) {
                release_runner_slot_if_admitted(runner, sid);
                auto done_ticket = cur_ticket;
                clear_slot_live_ticket(sid);
                done_ticket->force_cancelled.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> tlk(done_ticket->ticket_mu);
                    if (done_ticket->outcome.reject == IngressRejectKind::kNone) {
                        done_ticket->outcome = make_reject(
                            IngressRejectKind::kCancelled499, 499, "cancelled",
                            "Client disconnected during batched generation", 0);
                        done_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
                        done_ticket->outcome.stats.completion_tokens = sl.gen_n;
                        done_ticket->outcome.stats.cache_n           = sl.cache_n;
                        done_ticket->outcome.stats.finish_reason     = "cancelled";
                    }
                    done_ticket->batch_done = true;
                }
                done_ticket->ticket_cv.notify_all();
                rt.gpu_active     = false;
                rt.finish_pending = false;
                detach_ring_reader_and_reset_slot(sid);
                continue;
            }

            // 1c. Drain any pending overflow tokens into `sl.token_ring`.
            bool pushed_any = false;
            while (!rt.overflow_queue.empty()) {
                if (sl.token_ring.try_push(rt.overflow_queue.front())) {
                    rt.overflow_queue.pop_front();
                    pushed_any = true;
                } else {
                    break;
                }
            }
            if (pushed_any) {
                wake_slot_worker(sid, false);
            }

            if (rt.overflow_queue.empty() && !sl.token_ring.full()) {
                sl.ring_full_since_us = 0;
                if (rt.finish_pending) {
                    rt.finish_pending = false;
                    wake_slot_worker(sid, true);
                }
            } else {
                if (sl.ring_full_since_us == 0) {
                    sl.ring_full_since_us = ts;
                }
                if ((ts - sl.ring_full_since_us) >= slow_limit_us) {
                    // Slow-client watchdog: cancel ONLY this stalled slot; keep all other slots full-speed!
                    release_runner_slot_if_admitted(runner, sid);
                    auto done_ticket = cur_ticket;
                    clear_slot_live_ticket(sid);
                    if (done_ticket) {
                        done_ticket->force_cancelled.store(true, std::memory_order_release);
                        {
                            std::lock_guard<std::mutex> tlk(done_ticket->ticket_mu);
                            done_ticket->outcome = make_reject(
                                IngressRejectKind::kCancelled499, 499, "slow_client_timeout",
                                "Client stream stalled beyond slow_client_timeout_ms", 0);
                            done_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
                            done_ticket->outcome.stats.completion_tokens = sl.gen_n;
                            done_ticket->outcome.stats.cache_n           = sl.cache_n;
                            done_ticket->outcome.stats.finish_reason     = "cancelled";
                            done_ticket->batch_done                      = true;
                        }
                        done_ticket->ticket_cv.notify_all();
                    }
                    rt.gpu_active     = false;
                    rt.finish_pending = false;
                    detach_ring_reader_and_reset_slot(sid);
                    continue;
                }
            }
        }

        // 2. Admit waiting requests from `queue_` while slots and KV pool headroom permit.
        const int total_kv_pages = caps.total_kv_pages;
        while (true) {
            const int free_slot = slots_->find_free_slot(eff_max);
            if (free_slot < 0) break;

            int gpu_active_n   = 0;
            int dyn_gpu_active = 0;
            int used_pages     = 0;
            for (size_t i = 0; i < kMaxBatchSlots; ++i) {
                if (slots_->slots[i].occupied && slot_rt_[i].gpu_active) {
                    ++gpu_active_n;
                    if (i > 0) ++dyn_gpu_active;
                    used_pages += slots_->slots[i].pages_leased;
                }
            }
            // Account for Slot 0 being occupied-but-draining when `free_slot > 0` requires a dynamic slab.
            const int eff_slots_after = dyn_gpu_active + (free_slot > 0 ? 1 : 0) + 1;
            const size_t cur_slab_bytes  = runner->batch_committed_slab_bytes();
            const size_t cur_pinned_kv   = runner->batch_pinned_kv_bytes();
            const int eff_kv_pages       = effective_kv_pages_for_slots(caps, eff_slots_after, cur_slab_bytes);
            const size_t proj_slab_bytes = estimated_slab_bytes_for_slots(caps, eff_slots_after);
            const bool slab_blocked_by_pinned_kv =
                (caps.dynamic_vram_budget_bytes > 0ULL && gpu_active_n > 0 &&
                 proj_slab_bytes > cur_slab_bytes &&
                 (proj_slab_bytes + cur_pinned_kv) > caps.dynamic_vram_budget_bytes);

            std::shared_ptr<RequestTicket> next_ticket;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (draining_ || stopping_ || queue_.empty()) break;
                // Check KV headroom against the head of queue before popping.
                while (!queue_.empty()) {
                    const auto& front = queue_.front();
                    bool front_dead = false;
                    {
                        std::lock_guard<std::mutex> tlk(front->ticket_mu);
                        if (front->cancelled ||
                            (front->progress && front->progress->cancelled.load(std::memory_order_acquire))) {
                            if (front->state == TicketState::kQueued) {
                                front->cancelled = true;
                                front->outcome   = make_reject(
                                    IngressRejectKind::kCancelled499, 499, "cancelled",
                                    "Request cancelled before admission", 0);
                                front->state     = TicketState::kFinished;
                            }
                            front_dead = true;
                        }
                    }
                    if (front_dead) {
                        auto dropped = std::move(queue_.front());
                        queue_.pop_front();
                        dropped->ticket_cv.notify_all();
                        continue;
                    }
                    if (front->solo_only || (front->req != nullptr && !front->req->images.empty())) {
                        // Long-context or multimodal solo-only request: wait for batch
                        // to drain cleanly to idle, then scheduler_loop runs it in SOLO mode!
                        break;
                    }
                    if ((total_kv_pages > 0 && gpu_active_n > 0 &&
                         (eff_kv_pages <= 0 || (used_pages + front->required_pages) > eff_kv_pages)) ||
                        slab_blocked_by_pinned_kv) {
                        break; // Wait for elastic KV + committed slab VRAM headroom to free up
                    }
                    next_ticket = std::move(queue_.front());
                    queue_.pop_front();
                    break;
                }
            }
            if (!next_ticket) break;

            // If a second request arrives while demoted to SOLO, transition right back to BATCH.
            if (current_mode() == SchedulerMode::SOLO) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!draining_ && !stopping_) {
                    set_mode_locked(SchedulerMode::BATCH);
                }
                demote_eligible_since_us_ = 0;
            }

            BatchSlotInit init;
            init.slot_id                = free_slot;
            init.req_id                 = next_ticket->req_id;
            init.prompt_tokens          = next_ticket->prompt_tokens;
            init.max_tokens             = next_ticket->req->max_tokens;
            init.temperature            = next_ticket->req->temperature;
            init.top_p                  = next_ticket->req->top_p;
            init.top_k                  = next_ticket->req->top_k;
            init.seed                   = next_ticket->req->seed;
            init.presence_penalty       = next_ticket->req->presence_penalty;
            init.frequency_penalty      = next_ticket->req->frequency_penalty;
            init.repetition_penalty     = next_ticket->req->repetition_penalty;
            init.has_temperature        = next_ticket->req->has_temperature;
            init.has_top_p              = next_ticket->req->has_top_p;
            init.has_top_k              = next_ticket->req->has_top_k;
            init.has_presence_penalty   = next_ticket->req->has_presence_penalty;
            init.has_frequency_penalty  = next_ticket->req->has_frequency_penalty;
            init.has_repetition_penalty = next_ticket->req->has_repetition_penalty;
            populate_optional_sampling_fields(init, *next_ticket->req);
            init.enable_thinking        = next_ticket->req->enable_thinking;
            init.stop                   = next_ticket->req->stop;
            init.logprobs               = next_ticket->req->logprobs;
            init.top_logprobs           = next_ticket->req->logprobs
                ? (std::max)(0, (std::min)(next_ticket->req->top_logprobs, kMaxTopLogprobs))
                : 0;
            init.use_raw_prompt         = next_ticket->req->use_raw_prompt;
            init.response_format        = next_ticket->req->response_format;

            int32_t cache_n = 0;
            std::string admit_err;
            bool admit_ok = false;
            try {
                admit_ok = runner->batch_admit_slot(init, cache_n, admit_err);
            } catch (const std::exception& e) {
                admit_ok  = false;
                admit_err = std::string("batch_admit_slot threw: ") + e.what();
            } catch (...) {
                admit_ok  = false;
                admit_err = "batch_admit_slot threw unknown exception";
            }
            if (!admit_ok) {
                {
                    std::lock_guard<std::mutex> tlk(next_ticket->ticket_mu);
                    next_ticket->outcome = make_reject(
                        IngressRejectKind::kInternalError500, 500, "internal_error",
                        admit_err.empty() ? "batch_admit_slot failed" : admit_err, 0);
                    next_ticket->state   = TicketState::kFinished;
                }
                next_ticket->ticket_cv.notify_all();
                continue;
            }

            auto& sl = slots_->slots[static_cast<size_t>(free_slot)];
            auto& rt = slot_rt_[static_cast<size_t>(free_slot)];
            sl.reset(free_slot);
            rt.reset_non_ticket();

            const int64_t admit_ts = now_us();
            const int32_t prompt_n = static_cast<int32_t>(next_ticket->prompt_tokens.size());
            const int32_t clamped_cache = (std::max)(0, (std::min)(cache_n, prompt_n));
            const int32_t start_cursor = (prompt_n > 0 && clamped_cache >= prompt_n)
                ? (prompt_n - 1)
                : clamped_cache;

            sl.occupied       = true;
            sl.req_id         = next_ticket->req_id;
            sl.prompt_n       = prompt_n;
            sl.cache_n        = clamped_cache;
            sl.prefill_cursor = start_cursor;
            sl.cur_pos        = start_cursor;
            sl.is_prefilling  = (prompt_n > 0);
            sl.gen_n          = 0;
            sl.max_gen        = (std::max)(0, next_ticket->req->max_tokens);
            const int admit_ctx_limit = effective_slot_ctx_limit(caps);
            if (admit_ctx_limit > 0) {
                const int max_room = (std::max)(1, admit_ctx_limit - sl.prompt_n);
                sl.max_gen = (sl.max_gen > 0) ? (std::min)(sl.max_gen, max_room) : max_room;
            }
            sl.pages_leased   = next_ticket->required_pages;
            sl.admitted_us    = admit_ts;
            sl.logprobs       = init.logprobs;
            sl.top_logprobs   = static_cast<int32_t>(init.top_logprobs);
            sl.response_format_active = init.response_format.active();
            sl.prompt_tokens  = next_ticket->prompt_tokens;

            if (next_ticket->progress) {
                next_ticket->progress->prompt_n.store(prompt_n, std::memory_order_relaxed);
                next_ticket->progress->cache_n.store(clamped_cache, std::memory_order_relaxed);
                next_ticket->progress->prefill_noted.store(true, std::memory_order_release);
            }

            sched_slot_tickets_[static_cast<size_t>(free_slot)] = next_ticket;
            rt.gpu_active           = true;
            rt.runner_slot_admitted = true;
            rt.last_emitted_tok     = (prompt_n > 0) ? next_ticket->prompt_tokens.back() : 0;
            rt.owner_req_id.store(next_ticket->req_id, std::memory_order_seq_cst);

            next_ticket->admitted_us = admit_ts;
            {
                std::lock_guard<std::mutex> lk(mu_);
                rt.ticket = next_ticket;
                std::lock_guard<std::mutex> tlk(next_ticket->ticket_mu);
                next_ticket->assigned_slot = free_slot;
                next_ticket->state         = TicketState::kRunningBatch;
            }
            next_ticket->ticket_cv.notify_all();
        }

        // 3. Count active slots and check BATCH -> IDLE and 50 ms BATCH -> SOLO demote hysteresis.
        int gpu_active_slots   = 0;
        int surviving_slot     = -1;
        int total_occupied     = 0;
        for (int sid = 0; sid < kMaxBatchSlots; ++sid) {
            if (!slots_->slots[static_cast<size_t>(sid)].occupied) continue;
            ++total_occupied;
            if (slot_rt_[static_cast<size_t>(sid)].gpu_active) {
                ++gpu_active_slots;
                if (surviving_slot < 0) surviving_slot = sid;
            }
        }

        bool queue_empty_now = false;
        bool draining_now    = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_slots_locked_count_ = total_occupied;
            queue_empty_now            = queue_.empty();
            draining_now               = draining_ || stopping_;
        }

        if (gpu_active_slots == 0) {
            demote_eligible_since_us_ = 0;
            if (total_occupied == 0 && queue_empty_now) {
                refresh_batch_telemetry(nullptr, 1, caps.total_kv_pages);
                std::lock_guard<std::mutex> lk(mu_);
                active_slots_locked_count_       = 0;
                telemetry_cache_.agg_decode_tps  = 0.0;
                telemetry_cache_.agg_prefill_tps = 0.0;
                if (draining_ || stopping_) {
                    set_mode_locked(SchedulerMode::DRAINING);
                    drain_cv_.notify_all();
                } else {
                    set_mode_locked(SchedulerMode::IDLE);
                }
                return false;
            }
            if (total_occupied == 0 && !queue_empty_now) {
                // New work arrived right as last batch slot cleared; return to top-level loop to
                // dispatch SOLO (if 1 item) or BATCH (if >= 2 items).
                return false;
            }
            // Workers are still draining final entries out of SPSC rings (microseconds).
            std::unique_lock<std::mutex> lk(mu_);
            sched_cv_.wait_for(lk, std::chrono::milliseconds(1));
            return true;
        }

        // 50 ms demote hysteresis: BATCH -> SOLO only after active_slots == 1 && queue.empty()
        // holds continuously for >= cfg.demote_hysteresis_ms.
        // Note: `try_demote_to_solo(surviving_slot)` trims idle VMM tails while keeping `surviving_slot`
        // live so subsequent `submit_batch_step()` calls finish it cleanly at bucket=1 without restarting.
        if (gpu_active_slots == 1 && queue_empty_now && !draining_now &&
            caps.supports_solo_promotion && current_mode() == SchedulerMode::BATCH) {
            const int64_t check_ts = now_us();
            if (demote_eligible_since_us_ == 0) {
                demote_eligible_since_us_ = check_ts;
            } else if ((check_ts - demote_eligible_since_us_) >=
                       static_cast<int64_t>(cfg.demote_hysteresis_ms) * 1000LL) {
                bool demoted = false;
                try {
                    demoted = runner->try_demote_to_solo(surviving_slot);
                } catch (...) {
                    demoted = false;
                }
                if (demoted) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!draining_ && !stopping_ && queue_.empty()) {
                        set_mode_locked(SchedulerMode::SOLO);
                    }
                }
                demote_eligible_since_us_ = 0;
            }
        } else {
            demote_eligible_since_us_ = 0;
        }

        // 4. Build Sarathi decode-first `BatchStepPlan` with dynamic prefill budget (`b_tok`).
        const int rec_b_tok = (caps.recommended_b_tok > 0) ? caps.recommended_b_tok : 512;
        const int max_pf_b_tok = (std::max)(
            rec_b_tok,
            (caps.max_prefill_b_tok > 0) ? caps.max_prefill_b_tok : rec_b_tok);
        const int decode_b_tok = (cfg.b_tok_override > 0) ? cfg.b_tok_override : rec_b_tok;
        const int spec_b = optc_batch_spec_is_active_for_caps(caps)
            ? compute_batch_spec_cap(gpu_active_slots, caps.uses_heavy_drafter)
            : 1;
        const int theta_ref = (std::min)((std::max)(1, gpu_active_slots), 8);

        BatchStepPlan plan;
        plan.step_id         = ++step_counter_;
        plan.spec_policy_b   = spec_b;
        plan.theta_ref_slots = theta_ref;

        int budget_rem               = (std::max)(1, decode_b_tok);
        bool any_prefill             = false;
        int32_t prefill_tokens_step  = 0;
        const int slot_ctx_limit     = effective_slot_ctx_limit(caps);
        const int page_tokens        = (caps.kv_page_tokens > 0) ? caps.kv_page_tokens : kKvPageTokens;
        bool finished_any_ctx_lim    = false;

        // Pass 1: Decode-first packing (all active non-prefilling, non-backpressured slots).
        for (int sid = 0; sid < eff_max; ++sid) {
            auto& sl = slots_->slots[static_cast<size_t>(sid)];
            auto& rt = slot_rt_[static_cast<size_t>(sid)];
            if (!sl.occupied || !rt.gpu_active || sl.is_prefilling) continue;
            if (!rt.overflow_queue.empty() || sl.token_ring.full()) continue;
            if (slot_ctx_limit > 0 && sl.cur_pos >= slot_ctx_limit) {
                finish_slot_gracefully(runner, sid, "length", ts);
                finished_any_ctx_lim = true;
                continue;
            }
            if (budget_rem <= 0) break;

            BatchStepSeqOp op;
            op.slot_id      = sl.id;
            op.start_pos    = sl.cur_pos;
            op.n_tokens     = 1;
            op.token_offset = static_cast<int32_t>(plan.flat_token_ids.size());
            op.is_prefill   = false;
            op.emit_logits  = true;
            op.logprobs     = sl.logprobs;
            op.top_logprobs = sl.logprobs ? sl.top_logprobs : 0;
            plan.flat_token_ids.push_back(rt.last_emitted_tok);
            plan.seq_ops.push_back(op);
            plan.total_rows += op.n_tokens;
            budget_rem      -= op.n_tokens;
        }

        // Pass 2: Dynamic chunked prefill packing.
        //   - `cfg.b_tok_override > 0`: respect explicit override.
        //   - `active_decode_slots == 0`: pure prefill step -> full `max_prefill_b_tok` (up to 2048-4096)
        //     for Tensor Core + GDN/GDP CTA saturation without hurting any decoding slot's ITL:
        //       * For `prefill_cursor < 4096` (`8 * page_tokens`, with `prompt_n > page_tokens`),
        //         cap chunks onto progressive CoW boundaries (`512 -> 1024 -> 2048 -> 4096`) while
        //         packing multiple ramping slots together up to `effective_prefill_b_tok`.
        //       * Once `prefill_cursor >= 4096`, schedule ONE contiguous slot per step with full
        //         `effective_prefill_b_tok` (snapped down to a `page_tokens` boundary if `< prompt_n`),
        //         rotating fairly via `prefill_rr_cursor_` so Qwen4 dispatches Tensor Core WY
        //         `gdn_tc_prefill_v2` (`n_seqs == 1`) and Muse avoids multi-slot D2H fragmentation.
        //   - `active_decode_slots >= 1`: ALWAYS hold `effective_prefill_b_tok = recommended_b_tok` (512)
        //     so active decoders never suffer prefill-induced ITL spikes.
        // When `caps.separate_decode_prefill_budget` is true, prefill runs in its own runner sub-step
        // with an independent `effective_prefill_b_tok` budget.
        const int active_decode_slots = static_cast<int>(plan.seq_ops.size());
        int effective_prefill_b_tok = rec_b_tok;
        if (cfg.b_tok_override > 0) {
            effective_prefill_b_tok = cfg.b_tok_override;
        } else if (active_decode_slots == 0) {
            effective_prefill_b_tok = max_pf_b_tok;
        } else {
            effective_prefill_b_tok = rec_b_tok;
        }

        int prefill_budget_rem = caps.separate_decode_prefill_budget
            ? (std::max)(1, effective_prefill_b_tok)
            : (std::max)(0, effective_prefill_b_tok - plan.total_rows);

        const int cow_ramp_limit   = 8 * page_tokens; // 4096 tokens when page_tokens == 512
        int eligible_pf_slots      = 0;
        int eligible_ramp_pf_slots = 0;
        for (int sid = 0; sid < eff_max; ++sid) {
            auto& sl = slots_->slots[static_cast<size_t>(sid)];
            auto& rt = slot_rt_[static_cast<size_t>(sid)];
            if (!sl.occupied || !rt.gpu_active || !sl.is_prefilling) continue;
            if (!rt.overflow_queue.empty() || sl.token_ring.full()) continue;
            if (sl.prompt_n - sl.prefill_cursor <= 0) {
                sl.is_prefilling = false;
                continue;
            }
            ++eligible_pf_slots;
            if (sl.prefill_cursor < cow_ramp_limit) {
                ++eligible_ramp_pf_slots;
            }
        }

        if (eligible_pf_slots > 0 && prefill_budget_rem > 0 && eff_max > 0) {
            const bool pure_prefill = (active_decode_slots == 0);
            const int start_sid     = (prefill_rr_cursor_ >= 0) ? (prefill_rr_cursor_ % eff_max) : 0;
            int rem_pf_slots        = eligible_pf_slots;
            int rem_ramp_slots      = eligible_ramp_pf_slots;
            int first_scheduled_sid = -1;
            int last_scheduled_sid  = -1;
            int first_skipped_sid   = -1;

            auto cow_ramp_target = [page_tokens](int cursor) noexcept -> int {
                if (cursor < page_tokens)     return page_tokens;
                if (cursor < 2 * page_tokens) return 2 * page_tokens;
                if (cursor < 4 * page_tokens) return 4 * page_tokens;
                return 8 * page_tokens;
            };

            for (int off = 0; off < eff_max && prefill_budget_rem > 0; ++off) {
                const int sid = (start_sid + off) % eff_max;
                auto& sl = slots_->slots[static_cast<size_t>(sid)];
                auto& rt = slot_rt_[static_cast<size_t>(sid)];
                if (!sl.occupied || !rt.gpu_active || !sl.is_prefilling) continue;
                if (!rt.overflow_queue.empty() || sl.token_ring.full()) continue;

                const int rem_prompt = sl.prompt_n - sl.prefill_cursor;
                if (rem_prompt <= 0) {
                    sl.is_prefilling = false;
                    continue;
                }

                const bool is_post_4k_solo = (pure_prefill && sl.prefill_cursor >= cow_ramp_limit);
                if (is_post_4k_solo && any_prefill) {
                    // Keep post-4K slots on dedicated n_seqs==1 contiguous steps; mark first skipped
                    // so `prefill_rr_cursor_` visits it immediately on the next step without starvation.
                    if (first_skipped_sid < 0) first_skipped_sid = sid;
                    continue;
                }

                // Fair per-slot cap aligned to `page_tokens` when multiple slots pack into one step.
                // Post-4K pure-prefill slots receive the full contiguous `prefill_budget_rem` solo.
                int slot_cap = prefill_budget_rem;
                const int rem_pack_slots = pure_prefill ? rem_ramp_slots : rem_pf_slots;
                if (!is_post_4k_solo && rem_pack_slots > 1) {
                    const int fair = prefill_budget_rem / rem_pack_slots;
                    if (prefill_budget_rem >= page_tokens) {
                        slot_cap = (fair >= page_tokens)
                            ? ((fair / page_tokens) * page_tokens)
                            : page_tokens;
                    } else {
                        slot_cap = prefill_budget_rem;
                    }
                }

                // Progressive CoW opening ramp (`512 -> 1024 -> 2048 -> 4096`) during pure prefill
                // so concurrent prompts capture shared-prefix CoW snapshots at early boundaries.
                if (pure_prefill && sl.prefill_cursor < cow_ramp_limit && sl.prompt_n > page_tokens) {
                    const int ramp_cap = cow_ramp_target(sl.prefill_cursor) - sl.prefill_cursor;
                    if (ramp_cap > 0 && ramp_cap < slot_cap) {
                        slot_cap = ramp_cap;
                    }
                }

                // Snap prefill chunks cleanly onto exact `page_tokens` (512-token) CoW prefix boundaries
                // whenever a chunk would cross a full prefix block boundary strictly before `prompt_n`
                // (including non-multiple prompt endings like `1100` -> `1024 + 76` so `new_pos == blk_end`
                // still fires and captures the CoW GDN/GDP/SWA prefix snapshot!).
                const int next_boundary    = ((sl.prefill_cursor / page_tokens) + 1) * page_tokens;
                const int dist_to_boundary = next_boundary - sl.prefill_cursor;
                if (any_prefill && next_boundary < sl.prompt_n && prefill_budget_rem < dist_to_boundary) {
                    // Avoid fragmenting a second slot into an unaligned partial block (e.g. 511+1)
                    // after an earlier slot's short tail consumed part of the 512-tok budget;
                    // schedule this slot first on the next step for a clean full boundary chunk.
                    if (first_skipped_sid < 0) first_skipped_sid = sid;
                    continue;
                }
                int chunk = (std::min)(rem_prompt, (std::min)(prefill_budget_rem, slot_cap));
                if (next_boundary < sl.prompt_n && chunk > dist_to_boundary) {
                    const int target_end = ((sl.prefill_cursor + chunk) / page_tokens) * page_tokens;
                    if (target_end > sl.prefill_cursor) {
                        chunk = target_end - sl.prefill_cursor;
                    }
                }

                BatchStepSeqOp op;
                op.slot_id      = sl.id;
                op.start_pos    = sl.prefill_cursor;
                op.n_tokens     = chunk;
                op.token_offset = static_cast<int32_t>(plan.flat_token_ids.size());
                op.is_prefill   = true;
                op.emit_logits  = (sl.prefill_cursor + chunk == sl.prompt_n);
                op.logprobs     = op.emit_logits && sl.logprobs;
                op.top_logprobs = op.logprobs ? sl.top_logprobs : 0;
                for (int k = 0; k < chunk; ++k) {
                    plan.flat_token_ids.push_back(
                        sl.prompt_tokens[static_cast<size_t>(sl.prefill_cursor + k)]);
                }
                plan.seq_ops.push_back(op);
                plan.total_rows    += chunk;
                prefill_tokens_step += chunk;
                prefill_budget_rem -= chunk;
                --rem_pf_slots;
                if (sl.prefill_cursor < cow_ramp_limit) --rem_ramp_slots;
                any_prefill = true;
                if (first_scheduled_sid < 0) first_scheduled_sid = sid;
                last_scheduled_sid = sid;

                if (is_post_4k_solo) {
                    break;
                }
            }

            if (first_scheduled_sid >= 0) {
                if (first_skipped_sid >= 0) {
                    prefill_rr_cursor_ = first_skipped_sid;
                } else {
                    prefill_rr_cursor_ = (rem_pf_slots == 0)
                        ? ((first_scheduled_sid + 1) % eff_max)
                        : ((last_scheduled_sid + 1) % eff_max);
                }
            }
        }

        if (plan.seq_ops.empty()) {
            if (finished_any_ctx_lim) {
                refresh_batch_telemetry(nullptr, spec_b, caps.total_kv_pages);
                return true;
            }
            // Every active slot is backpressured on a full SPSC ring — wait briefly so we don't spin CPU.
            int wait_ms = 2;
            const int64_t now_wait = now_us();
            for (int sid = 0; sid < eff_max; ++sid) {
                const auto& sl = slots_->slots[static_cast<size_t>(sid)];
                if (sl.occupied && slot_rt_[static_cast<size_t>(sid)].gpu_active && sl.ring_full_since_us > 0) {
                    const int64_t rem_us = slow_limit_us - (now_wait - sl.ring_full_since_us);
                    if (rem_us <= 0) {
                        wait_ms = 0;
                        break;
                    }
                    const int rem_ms = static_cast<int>((rem_us + 999LL) / 1000LL);
                    if (rem_ms < wait_ms) wait_ms = rem_ms;
                }
            }
            if (wait_ms > 0) {
                std::unique_lock<std::mutex> lk(mu_);
                sched_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms));
            }
            return true;
        }

        int32_t live_active_slots = 0;
        for (int sid = 0; sid < kMaxBatchSlots; ++sid) {
            if (slots_->slots[static_cast<size_t>(sid)].occupied &&
                slot_rt_[static_cast<size_t>(sid)].gpu_active) {
                ++live_active_slots;
            }
        }
        const int32_t n_decode_ops = static_cast<int32_t>(active_decode_slots);
        const int32_t neural_spec_k = compute_adaptive_batch_spec_k(
            caps, n_decode_ops, prefill_tokens_step, live_active_slots);

        bool any_active_decode_rf       = false;
        bool any_active_decode_logprobs = false;
        for (const auto& op : plan.seq_ops) {
            if (op.is_prefill || op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
            const auto& sl = slots_->slots[static_cast<size_t>(op.slot_id)];
            if (sl.response_format_active) any_active_decode_rf = true;
            if (sl.logprobs)               any_active_decode_logprobs = true;
        }

        // Zero-sync parallel batched grammar-collapsed speculation (`c = 1..8`, `100% TVD=0`).
        // Opt-out via `OPTC_BATCH_GRAMMAR_SPEC=0` (default ON). Zero overhead on non-FSM,
        // logprobs-mixed (preserves bucketed decode graph), or `c > 8` batches.
        const bool batch_grammar_spec_allowed =
            any_active_decode_rf &&
            !any_active_decode_logprobs &&
            caps.supports_response_format &&
            optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) &&
            (prefill_tokens_step == 0) &&
            (n_decode_ops >= 1) &&
            (n_decode_ops <= 8) &&
            (live_active_slots <= 8);
        const int32_t grammar_spec_k = !batch_grammar_spec_allowed
            ? int32_t{0}
            : ((n_decode_ops <= 2) ? int32_t{15} : ((n_decode_ops <= 4) ? int32_t{7} : int32_t{3}));

        int32_t n_spec_eligible_ops       = 0;
        bool    any_grammar_spec_eligible = false;
        bool    any_neural_spec_eligible  = false;
        for (auto& op : plan.seq_ops) {
            if (op.is_prefill || op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) {
                op.max_emit_tokens = op.emit_logits ? 1 : 0;
                op.allow_spec      = false;
                continue;
            }
            const auto& sl     = slots_->slots[static_cast<size_t>(op.slot_id)];
            const auto& ticket = sched_slot_tickets_[static_cast<size_t>(op.slot_id)];
            const int32_t slot_target_k = sl.response_format_active
                ? (std::max)(neural_spec_k, grammar_spec_k)
                : neural_spec_k;
            int32_t rem_budget = (sl.max_gen > 0)
                ? (std::max)(int32_t{1}, sl.max_gen - sl.gen_n)
                : (slot_target_k + 1);
            if (slot_ctx_limit > 0) {
                const int32_t ctx_rem = (std::max)(int32_t{1}, slot_ctx_limit - sl.cur_pos);
                rem_budget = (std::min)(rem_budget, ctx_rem);
            }
            op.max_emit_tokens = (std::min)(int32_t{16}, rem_budget);
            const bool base_eligible =
                !sl.logprobs &&
                (op.max_emit_tokens >= 2) &&
                !is_ticket_cancelled(ticket) &&
                !is_ticket_stop_matched(ticket) &&
                !is_ticket_penalties_active(ticket, cfg);
            if (sl.response_format_active) {
                op.allow_spec = (grammar_spec_k > 0) && base_eligible;
                if (op.allow_spec) any_grammar_spec_eligible = true;
            } else {
                op.allow_spec = (neural_spec_k > 0) && base_eligible;
                if (op.allow_spec) any_neural_spec_eligible = true;
            }
            if (op.allow_spec) {
                ++n_spec_eligible_ops;
            }
        }
        int32_t spec_draft_k = 0;
        if (n_spec_eligible_ops > 0) {
            if (any_grammar_spec_eligible && any_neural_spec_eligible) {
                spec_draft_k = (std::max)(neural_spec_k, grammar_spec_k);
            } else if (any_grammar_spec_eligible) {
                spec_draft_k = grammar_spec_k;
            } else {
                spec_draft_k = neural_spec_k;
            }
        }
        plan.n_decode_ops = n_decode_ops;
        plan.spec_draft_k = spec_draft_k;
        if (spec_draft_k > 0) {
            plan.padded_bucket = 0;
            plan.spec_policy_b = spec_draft_k + 1;
        } else {
            plan.padded_bucket = (!any_prefill) ? select_batch_graph_bucket(plan.total_rows) : 0;
            plan.spec_policy_b = 1;
        }
        const int step_spec_policy_b = plan.spec_policy_b;

        // 5. Execute the batched step on the runner (NEVER call `on_piece` on this GPU scheduler thread!).
        BatchStepResult res;
        std::string step_err;
        try {
            res = runner->submit_batch_step(plan);
        } catch (const std::exception& e) {
            res.ok   = false;
            step_err = std::string("submit_batch_step threw: ") + e.what();
        } catch (...) {
            res.ok   = false;
            step_err = "submit_batch_step threw unknown exception";
        }
        const int64_t step_end_us = now_us();

        if (!res.ok) {
            for (const auto& op : plan.seq_ops) {
                if (op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
                auto& sl = slots_->slots[static_cast<size_t>(op.slot_id)];
                auto& rt = slot_rt_[static_cast<size_t>(op.slot_id)];
                auto& st_ticket = sched_slot_tickets_[static_cast<size_t>(op.slot_id)];
                if (!sl.occupied || !rt.gpu_active) continue;
                release_runner_slot_if_admitted(runner, op.slot_id);
                if (st_ticket) {
                    std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
                    st_ticket->outcome = make_reject(
                        IngressRejectKind::kInternalError500, 500, "internal_error",
                        step_err.empty() ? "submit_batch_step returned ok=false" : step_err, 0);
                }
                push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagError, {0, 0, 0}}, step_end_us);
                sl.pages_leased = 0;
                rt.gpu_active   = false;
                if (rt.overflow_queue.empty()) {
                    wake_slot_worker(op.slot_id, true);
                } else {
                    rt.finish_pending = true;
                    wake_slot_worker(op.slot_id, false);
                }
            }
            refresh_batch_telemetry(&res, step_spec_policy_b, caps.total_kv_pages);
            return true;
        }

        // Accumulate batched speculation telemetry counters.
        if (res.spec_rounds > 0) {
            batch_spec_rounds_.fetch_add(static_cast<uint64_t>(res.spec_rounds), std::memory_order_relaxed);
        }
        if (res.spec_drafted > 0) {
            batch_spec_drafted_.fetch_add(static_cast<uint64_t>(res.spec_drafted), std::memory_order_relaxed);
        }
        if (res.spec_accepted > 0) {
            batch_spec_accepted_.fetch_add(static_cast<uint64_t>(res.spec_accepted), std::memory_order_relaxed);
        }

        // Advance prefill cursors for all prefill seq_ops.
        for (const auto& op : plan.seq_ops) {
            if (!op.is_prefill || op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
            auto& sl = slots_->slots[static_cast<size_t>(op.slot_id)];
            auto& rt = slot_rt_[static_cast<size_t>(op.slot_id)];
            if (!sl.occupied || !rt.gpu_active) continue;
            sl.prefill_cursor = op.start_pos + op.n_tokens;
            sl.cur_pos        = sl.prefill_cursor;
            if (sl.prefill_cursor >= sl.prompt_n) {
                sl.is_prefilling = false;
            }
        }

        // Push emitted tokens from `res.slot_outputs` into per-slot `SpscTokenRing<4096>`.
        for (const auto& out : res.slot_outputs) {
            if (out.slot_id < 0 || out.slot_id >= kMaxBatchSlots) continue;
            auto& sl = slots_->slots[static_cast<size_t>(out.slot_id)];
            auto& rt = slot_rt_[static_cast<size_t>(out.slot_id)];
            auto& st_ticket = sched_slot_tickets_[static_cast<size_t>(out.slot_id)];
            if (!sl.occupied || !rt.gpu_active) continue;

            if (out.cache_hit_n > 0 && sl.cache_n == 0) {
                sl.cache_n = out.cache_hit_n;
                if (st_ticket && st_ticket->progress) {
                    st_ticket->progress->cache_n.store(sl.cache_n, std::memory_order_release);
                }
            }
            if (out.new_pos > sl.cur_pos) {
                sl.cur_pos = out.new_pos;
            }

            if (out.failed) {
                release_runner_slot_if_admitted(runner, out.slot_id);
                if (st_ticket) {
                    std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
                    st_ticket->outcome = make_reject(
                        IngressRejectKind::kInternalError500, 500, "internal_error",
                        out.error_msg.empty() ? "Batch slot failed" : out.error_msg, 0);
                }
                push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagError, {0, 0, 0}}, step_end_us);
                sl.pages_leased = 0;
                rt.gpu_active   = false;
                if (rt.overflow_queue.empty()) {
                    wake_slot_worker(out.slot_id, true);
                } else {
                    rt.finish_pending = true;
                    wake_slot_worker(out.slot_id, false);
                }
                continue;
            }

            const int n_emit = (std::max)(0, (std::min)(static_cast<int>(out.n_emitted), 16));
            if (n_emit > 0) {
                if (sl.first_tok_us == 0) {
                    sl.first_tok_us = step_end_us;
                    sl.ttft_ms = (step_end_us >= sl.admitted_us)
                        ? static_cast<double>(step_end_us - sl.admitted_us) / 1000.0
                        : 0.0;
                } else if (sl.last_tok_us > 0) {
                    const double dt_ms = static_cast<double>(step_end_us - sl.last_tok_us) /
                                         (1000.0 * static_cast<double>(n_emit));
                    sl.itl_ema_ms = (sl.itl_ema_ms <= 0.0)
                        ? dt_ms
                        : (0.8 * sl.itl_ema_ms + 0.2 * dt_ms);
                }
                sl.last_tok_us = step_end_us;
            }

            bool finished_slot      = false;
            bool finished_eos       = false;
            bool finished_cancelled = false;
            for (int i = 0; i < n_emit; ++i) {
                const auto& ticket = sched_slot_tickets_[static_cast<size_t>(out.slot_id)];
                if (ticket && is_ticket_cancelled(ticket)) {
                    finished_cancelled = true;
                    break;
                }
                if (ticket && is_ticket_stop_matched(ticket)) {
                    finished_slot = true;
                    break;
                }
                if (sl.max_gen > 0 && sl.gen_n >= sl.max_gen) {
                    push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagFinish, {0, 0, 0}}, step_end_us);
                    finished_slot   = true;
                    break;
                }

                const int32_t tok = out.emitted_tokens[i];
                const bool is_eos = (out.hit_eos && i == (n_emit - 1)) || runner->is_eos_token_id(tok);
                sl.gen_n += 1;
                rt.last_emitted_tok = tok;
                const bool hit_len = (sl.max_gen > 0 && sl.gen_n >= sl.max_gen);
                const bool is_last = is_eos || hit_len;

                uint8_t flags = kTokFlagNone;
                if (is_eos) {
                    flags = static_cast<uint8_t>(kTokFlagEos | kTokFlagFinish);
                } else if (hit_len) {
                    flags = static_cast<uint8_t>(kTokFlagFinish);
                }
                if (sl.logprobs && st_ticket && tok >= 0 && !is_eos) {
                    GpuTokenLogprobPod pod{};
                    if (static_cast<size_t>(i) < out.emitted_logprobs.size()) {
                        pod = out.emitted_logprobs[static_cast<size_t>(i)];
                    } else {
                        pod.chosen_id      = tok;
                        pod.chosen_logprob = -100.0f;
                        pod.top_k          = 0;
                    }
                    std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
                    st_ticket->logprob_queue.push_back(pod);
                }
                push_or_overflow(sl, rt, TokenRingEntry{tok, flags, {0, 0, 0}}, step_end_us);
                if (is_last) {
                    finished_slot   = true;
                    finished_eos    = is_eos;
                    break;
                }
            }

            if (finished_cancelled) {
                release_runner_slot_if_admitted(runner, out.slot_id);
                auto done_ticket = st_ticket;
                clear_slot_live_ticket(out.slot_id);
                if (done_ticket) {
                    done_ticket->force_cancelled.store(true, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> tlk(done_ticket->ticket_mu);
                        if (done_ticket->outcome.reject == IngressRejectKind::kNone) {
                            done_ticket->outcome = make_reject(
                                IngressRejectKind::kCancelled499, 499, "cancelled",
                                "Client disconnected during batched generation", 0);
                            done_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
                            done_ticket->outcome.stats.completion_tokens = sl.gen_n;
                            done_ticket->outcome.stats.cache_n           = sl.cache_n;
                            done_ticket->outcome.stats.finish_reason     = "cancelled";
                        }
                        done_ticket->batch_done = true;
                    }
                    done_ticket->ticket_cv.notify_all();
                }
                sl.pages_leased   = 0;
                rt.gpu_active     = false;
                rt.finish_pending = false;
                detach_ring_reader_and_reset_slot(out.slot_id);
                continue;
            }

            if (!finished_slot && out.hit_eos) {
                push_or_overflow(
                    sl, rt,
                    TokenRingEntry{-1, static_cast<uint8_t>(kTokFlagEos | kTokFlagFinish), {0, 0, 0}},
                    step_end_us);
                finished_slot   = true;
                finished_eos    = true;
            }

            // Track decode KV lease growth across page boundaries (`page_tokens`, e.g. 512).
            // P0-6: incorporate `out.pages_allocated` so speculative lookahead pages are never undercounted.
            // Never silently overcommit `caps.total_kv_pages`; if full, finish the newest decoding
            // slot gracefully with `finish_reason = "length"` to free headroom.
            if (!sl.is_prefilling && sl.gen_n > 0) {
                const int32_t min_committed = sl.prompt_n + sl.gen_n - 1;
                if (min_committed > sl.cur_pos) {
                    sl.cur_pos = min_committed;
                }
            }
            if (!finished_slot) {
                const int page_tokens    = (caps.kv_page_tokens > 0) ? caps.kv_page_tokens : kKvPageTokens;
                const int needed_pages   = (sl.cur_pos + page_tokens) / page_tokens;
                const int eff_needed     = (std::max)(needed_pages, static_cast<int>(out.pages_allocated));
                const int clamped_needed = (caps.total_kv_pages > 0)
                    ? (std::min)(eff_needed, caps.total_kv_pages)
                    : eff_needed;
                if (clamped_needed > sl.pages_leased) {
                    const int delta = clamped_needed - sl.pages_leased;
                    int cur_gpu_active = 0;
                    for (int sidx = 0; sidx < kMaxBatchSlots; ++sidx) {
                        if (slots_->slots[static_cast<size_t>(sidx)].occupied &&
                            slot_rt_[static_cast<size_t>(sidx)].gpu_active) {
                            ++cur_gpu_active;
                        }
                    }
                    const size_t cur_slab_bytes = runner->batch_committed_slab_bytes();
                    const int eff_kv_pages = effective_kv_pages_for_slots(caps, cur_gpu_active, cur_slab_bytes);
                    if (caps.total_kv_pages <= 0 ||
                        (sum_active_leased_pages() + delta) <= eff_kv_pages) {
                        sl.pages_leased = (std::max)(sl.pages_leased, clamped_needed);
                    } else {
                        // Pool is full: find the newest active decoding slot and finish it gracefully.
                        int victim_sid      = -1;
                        int64_t newest_ts   = -1;
                        uint64_t newest_req = 0;
                        for (int cand = 0; cand < kMaxBatchSlots; ++cand) {
                            const auto& csl = slots_->slots[static_cast<size_t>(cand)];
                            const auto& crt = slot_rt_[static_cast<size_t>(cand)];
                            if (!csl.occupied || !crt.gpu_active || csl.is_prefilling) continue;
                            if (victim_sid < 0 ||
                                csl.admitted_us > newest_ts ||
                                (csl.admitted_us == newest_ts && csl.req_id > newest_req)) {
                                victim_sid = cand;
                                newest_ts  = csl.admitted_us;
                                newest_req = csl.req_id;
                            }
                        }
                        if (victim_sid < 0) victim_sid = out.slot_id;

                        if (victim_sid == out.slot_id) {
                            push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagFinish, {0, 0, 0}}, step_end_us);
                            finished_slot = true;
                            finished_eos  = false;
                        } else {
                            finish_slot_gracefully(runner, victim_sid, "length", step_end_us);
                            const size_t post_slab_bytes = runner->batch_committed_slab_bytes();
                            const int post_eff_pages = effective_kv_pages_for_slots(
                                caps, (std::max)(1, cur_gpu_active - 1), post_slab_bytes);
                            if ((sum_active_leased_pages() + delta) <= post_eff_pages) {
                                sl.pages_leased = (std::max)(sl.pages_leased, clamped_needed);
                            } else {
                                push_or_overflow(sl, rt, TokenRingEntry{-1, kTokFlagFinish, {0, 0, 0}}, step_end_us);
                                finished_slot = true;
                                finished_eos  = false;
                            }
                        }
                    }
                }
            }

            if (finished_slot) {
                release_runner_slot_if_admitted(runner, out.slot_id);
                if (st_ticket) {
                    const bool stop_hit = is_ticket_stop_matched(st_ticket);
                    const int eff_comp_toks = stop_hit
                        ? resolve_stop_matched_tokens(st_ticket, sl.gen_n)
                        : static_cast<int>(sl.gen_n);
                    std::lock_guard<std::mutex> tlk(st_ticket->ticket_mu);
                    st_ticket->outcome.reject                  = IngressRejectKind::kNone;
                    st_ticket->outcome.http_status             = 200;
                    st_ticket->outcome.stats.prompt_tokens     = sl.prompt_n;
                    st_ticket->outcome.stats.completion_tokens = eff_comp_toks;
                    st_ticket->outcome.stats.cache_n           = sl.cache_n;
                    st_ticket->outcome.stats.prefill_ms        =
                        (rt.solo_prefill_ms > 0.0) ? rt.solo_prefill_ms : sl.ttft_ms;
                    const double batch_dec_ms =
                        (sl.first_tok_us > 0 && step_end_us >= sl.first_tok_us)
                            ? static_cast<double>(step_end_us - sl.first_tok_us) / 1000.0
                            : 0.0;
                    st_ticket->outcome.stats.decode_ms         = rt.solo_decode_ms + batch_dec_ms;
                    st_ticket->outcome.stats.finish_reason     = (stop_hit || finished_eos) ? "stop" : "length";
                }
                sl.pages_leased = 0;
                rt.gpu_active   = false;
                if (rt.overflow_queue.empty()) {
                    wake_slot_worker(out.slot_id, true);
                } else {
                    rt.finish_pending = true;
                    wake_slot_worker(out.slot_id, false);
                }
            } else if (n_emit > 0) {
                wake_slot_worker(out.slot_id, false);
            }
        }

        refresh_batch_telemetry(&res, step_spec_policy_b, caps.total_kv_pages);
        return true;
    }

    void scheduler_loop() {
        while (true) {
            std::shared_ptr<RequestTicket> solo_ticket;
            IModelRunner* runner = nullptr;
            BatchCapabilities caps{};
            BatchSchedulerConfig cfg{};
            bool enter_batch = false;

            {
                std::unique_lock<std::mutex> lk(mu_);
                sched_cv_.wait(lk, [&]() {
                    return stopping_ ||
                           (draining_ && mode_ != SchedulerMode::DRAINING) ||
                           (!draining_ && !queue_.empty() && runner_ != nullptr);
                });

                if (stopping_) {
                    set_mode_locked(SchedulerMode::DRAINING);
                    drain_cv_.notify_all();
                    break;
                }

                if (draining_) {
                    set_mode_locked(SchedulerMode::DRAINING);
                    drain_cv_.notify_all();
                    continue;
                }

                if (!runner_ || queue_.empty()) {
                    set_mode_locked(SchedulerMode::IDLE);
                    continue;
                }

                runner = runner_;
                caps   = cached_caps_;
                cfg    = cfg_;
                const int eff_max = resolve_effective_max_slots(caps, cfg);

                // Choose SOLO fast path vs BATCH mode (solo_only long-context/multimodal requests always run SOLO!).
                const bool front_solo_only = (!queue_.empty() && queue_.front() != nullptr &&
                    (queue_.front()->solo_only ||
                     (queue_.front()->req != nullptr && !queue_.front()->req->images.empty())));
                if (queue_.size() == 1 || front_solo_only || eff_max == 1 || !caps.supports_continuous_batching) {
                    solo_ticket = pop_live_queued_locked();
                    if (!solo_ticket) {
                        set_mode_locked(SchedulerMode::IDLE);
                        continue;
                    }
                    solo_running_          = true;
                    solo_promote_signaled_ = false;
                    solo_ticket_           = solo_ticket;
                    set_mode_locked(SchedulerMode::SOLO);
                    solo_ticket->admitted_us = now_us();
                    {
                        std::lock_guard<std::mutex> tlk(solo_ticket->ticket_mu);
                        solo_ticket->assigned_slot = 0;
                        solo_ticket->state         = TicketState::kRunningSolo;
                    }
                    solo_ticket->ticket_cv.notify_all();
                } else {
                    enter_batch = true;
                    set_mode_locked(SchedulerMode::BATCH);
                    demote_eligible_since_us_ = 0;
                }
            }

            if (solo_ticket) {
                const bool promoted = run_solo_request(solo_ticket, runner, caps);
                if (promoted) {
                    enter_batch = true;
                }
            }

            if (enter_batch) {
                while (true) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (stopping_) break;
                        cfg = cfg_;
                    }
                    if (!run_batch_iteration(runner, caps, cfg)) {
                        break;
                    }
                }
            }

            // Between-request idle transition hook (runs strictly on scheduler thread with 0 active GPU work).
            std::function<void()> idle_cb;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!stopping_ && !draining_ && !solo_running_ &&
                    active_slots_locked_count_ == 0 && queue_.empty() &&
                    mode_ == SchedulerMode::IDLE && on_idle_cb_) {
                    idle_cb = on_idle_cb_;
                }
            }
            if (idle_cb) {
                try {
                    idle_cb();
                } catch (...) {
                }
            }
        }

        // Cleanup any residual admitted runner slots on stop().
        IModelRunner* r_final = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            r_final = runner_;
        }
        for (int sid = 0; sid < kMaxBatchSlots; ++sid) {
            if (slots_->slots[static_cast<size_t>(sid)].occupied) {
                release_runner_slot_if_admitted(r_final, sid);
                auto done_ticket = sched_slot_tickets_[static_cast<size_t>(sid)];
                clear_slot_live_ticket(sid);
                if (done_ticket) {
                    done_ticket->force_cancelled.store(true, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> tlk(done_ticket->ticket_mu);
                        if (done_ticket->outcome.reject == IngressRejectKind::kNone && !done_ticket->batch_done) {
                            done_ticket->outcome = make_reject(
                                IngressRejectKind::kDraining503, 503, "draining",
                                "Scheduler stopped during batched generation", 2);
                        }
                        done_ticket->batch_done = true;
                    }
                    done_ticket->ticket_cv.notify_all();
                }
                detach_ring_reader_and_reset_slot(sid);
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_slots_locked_count_ = 0;
            solo_running_              = false;
            solo_ticket_.reset();
            drain_cv_.notify_all();
        }
    }

    std::unique_ptr<SlotTable<kMaxBatchSlots>>                slots_;
    std::array<SlotRuntime, kMaxBatchSlots>                   slot_rt_{};
    std::array<std::shared_ptr<RequestTicket>, kMaxBatchSlots> sched_slot_tickets_{}; // Scheduler-thread exclusive!

    mutable std::mutex                              mu_;
    std::condition_variable                         sched_cv_;
    std::condition_variable                         drain_cv_;
    std::thread                                     sched_thread_;

    IModelRunner*                                   runner_                    = nullptr;
    BatchSchedulerConfig                            cfg_{};
    BatchCapabilities                               cached_caps_{};
    SchedulerMode                                   mode_                      = SchedulerMode::IDLE;
    std::atomic<SchedulerMode>                      mode_atomic_{SchedulerMode::IDLE};
    std::atomic<int>                                effective_max_slots_atomic_{1};

    bool                                            started_                   = false;
    bool                                            stopping_                  = false;
    std::atomic<bool>                               stopping_atomic_{false};
    bool                                            draining_                  = false;
    bool                                            solo_running_              = false;
    bool                                            solo_promote_signaled_     = false;
    int                                             in_flight_requests_        = 0;
    int                                             active_slots_locked_count_ = 0;
    std::shared_ptr<RequestTicket>                  solo_ticket_;
    std::deque<std::shared_ptr<RequestTicket>>      queue_;

    std::atomic<uint64_t>                           next_req_id_{1};
    std::atomic<RequestProgress*>                   active_solo_progress_{nullptr};
    std::atomic<int>                                solo_gen_tokens_{0};
    std::atomic<int>                                solo_live_prompt_n_{0};
    std::atomic<int>                                solo_live_cache_n_{0};
    std::atomic<uint64_t>                           batch_spec_rounds_{0};
    std::atomic<uint64_t>                           batch_spec_drafted_{0};
    std::atomic<uint64_t>                           batch_spec_accepted_{0};

    uint64_t                                        step_counter_              = 0;
    int                                             prefill_rr_cursor_         = 0;
    int64_t                                         demote_eligible_since_us_  = 0;
    BatchTelemetrySnapshot                          telemetry_cache_{};
    std::function<void()>                           on_idle_cb_;
};

} // namespace optc
