// Pure C++20 L0 CPU Unit & Stress Test for Dual-Mode Continuous Batching Scheduler
// (`tests/test_batch_scheduler.cpp`) — ZERO CUDA headers!
//
// Verifies:
//   1. KvFloorPolicy parsing, formatting, required_decode_tokens, and BatchSchedulerConfig conversion
//   2. SpscTokenRing<4096> & <16> lock-free wrap-around stress (0 drops, 0 reordering)
//   3. SlotTable<64> lookup, occupancy, and reset invariants
//   4. --check-request dry-run evaluate_admission() + RFC 8259 to_json()
//   5. 0.0% overhead SOLO fast path + note_solo_prefill() + oversized 400 + solo cancel 499
//   6. 64-slot concurrent fuzz (all 64 complete with exact expected tokens, 0 drops, 0 leaked slots)
//   7. theta_ref_slots clamp min(c, 8) and compute_batch_spec_cap(c, heavy_drafter)
//   8. Bounded queue overflow -> HTTP 429 + Retry-After: 1, queue wait timeout -> HTTP 503
//   9. Fail-fast HTTP 400 context_kv_room before queueing
//  10. Client cancellation in queue (via heartbeat) and mid-run in BATCH mode
//  11. Slow-client watchdog isolation (1 stalled client cancelled while other slots complete rapidly)
//  12. IDLE <-> SOLO <-> BATCH state machine + lossless promotion + 50 ms demote hysteresis
//  13. Hot-swap drain barrier (begin_drain_and_wait -> 503 draining -> rebind_runner -> end_drain)
//  14. Concurrent telemetry_snapshot() + stop() race under active SOLO/BATCH traffic + restart
//  15. SOLO-promotion safety when Req2 cancels / drain begins / Req1 cancels (0 truncation, 0 Slot 0 leak)
//  16. submit_batch_step() failures (ok=false / out.failed=true) + full prefix cache hit (cache_n == prompt_n)
//  17. Live OptcHttpServer + BatchScheduler loopback integration (SSE heartbeats, 429/503 Retry-After,
//      400 context_kv_room before SSE headers, /v1/models limits, /v1/telemetry batch fields,
//      concurrent Anthropic /v1/messages isolation, half-closed SHUT_WR survival)
//  18. Runner exceptions in batch_admit_slot() & submit_batch_step() -> clean HTTP 500 (no terminate)
//  19. 4-page pool decode KV lease growth across 512-tok boundaries -> graceful "length" finish (no overcommit)
//  20. tokenize_for_batch() failure on batch-capable runner -> immediate HTTP 400 invalid_request_error
//  21. try_promote_solo() false -> HTTP 500 (never truncated 200) + promotion timing & utf8_carry continuity
//  22. Batch stop-string match (progress.stop_matched) -> clean HTTP 200 "stop" + slot release
//  23. evaluate_admission() rejects prompt_tokens == pool_tokens + OptcHttpServer::stop() w/ non-reading peer + /health under load
//  24. Live OptcHttpServer + BatchScheduler loopback req.stop (SOLO + BATCH, stream + non-stream) + non-KV 400 error_code
//  25. sl.cur_pos regression (decode step 1 == P, step 2 == P+1, exact 0 -> 512 -> P 2-chunk prefill)
//  26. BatchCapabilities::max_context_per_slot clamp (max_tokens=8192, max_context_per_slot=64, prompt=50 -> 200 "length", 14 toks, 0 OOB)
//  27. SoloPromoteHandoff::pending_stop_text lossless handoff + cross-boundary stop match through live OptcHttpServer
//  28. 512-boundary prefill alignment under active decode (shared vs separate_decode_prefill_budget: 5 steps vs 3 steps)
//  29. Batch stop-match metadata (exact completion_tokens == stop_tok & finish_reason == "stop" under overshoot & max_tokens edge cases)

#include "optc/batch_scheduler.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

inline constexpr int32_t kMockEosToken = 2;

static int32_t make_mock_token(uint32_t tag, uint32_t idx) noexcept {
    return static_cast<int32_t>(((tag & 0x7FFFu) << 16) | (idx & 0xFFFFu));
}

static std::string format_mock_token(int32_t tok) {
    const uint32_t u   = static_cast<uint32_t>(tok);
    const uint32_t tag = (u >> 16) & 0x7FFFu;
    const uint32_t idx = u & 0xFFFFu;
    return "[" + std::to_string(tag) + ":" + std::to_string(idx) + "]";
}

static std::string expected_sequence(uint32_t tag, int n_tokens) {
    std::string out;
    out.reserve(static_cast<size_t>(n_tokens) * 8);
    for (int i = 0; i < n_tokens; ++i) {
        out += format_mock_token(make_mock_token(tag, static_cast<uint32_t>(i)));
    }
    return out;
}

static GenerateRequest make_req(uint64_t seed_tag, int max_tokens, const std::string& content = "hello") {
    GenerateRequest r;
    r.seed       = seed_tag;
    r.max_tokens = max_tokens;
    r.stream     = true;
    r.messages.push_back(ChatMessage{"user", content});
    return r;
}

static bool is_valid_bucket(int b) noexcept {
    for (int v : kBatchGraphBuckets) {
        if (v == b) return true;
    }
    return false;
}

// ============================================================================
// MockSoloRunner: solo-only runner (supports_continuous_batching() == false)
// ============================================================================
class MockSoloRunner final : public IModelRunner {
public:
    std::string model_id = "mock-solo-model";
    int max_ctx = 4096;
    int tokens_to_emit = 6;
    int per_token_delay_ms = 0;
    bool throw_on_oversized = true;
    BatchScheduler* prefill_hook_target = nullptr;
    int hook_prompt_n = 128;
    int hook_cache_n  = 64;

    std::atomic<int> generate_calls{0};
    std::atomic<int> batch_step_calls{0};
    std::atomic<bool> hold_gate{false};
    std::atomic<bool> entered_generate{false};

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id    = model_id;
        ri.arch_family = "mock_solo";
        ri.max_context = max_ctx;
        ri.vocab_size  = 32000;
        return ri;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        generate_calls.fetch_add(1, std::memory_order_relaxed);
        entered_generate.store(true, std::memory_order_release);

        if (throw_on_oversized && !req.messages.empty() &&
            req.messages[0].content.rfind("OVERSIZED", 0) == 0) {
            throw std::invalid_argument("Prompt exceeds model max_context");
        }
        if (!req.messages.empty() &&
            req.messages[0].content.rfind("BAD_TEMP", 0) == 0) {
            throw std::invalid_argument("bad temperature");
        }

        if (prefill_hook_target) {
            prefill_hook_target->note_solo_prefill(hook_prompt_n, hook_cache_n);
        }

        while (hold_gate.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        GenerateStats st;
        st.prompt_tokens = hook_prompt_n;
        st.cache_n       = hook_cache_n;
        const int n = (std::min)(tokens_to_emit, req.max_tokens);
        const uint32_t tag = static_cast<uint32_t>(req.seed ? req.seed : 1u);
        for (int i = 0; i < n; ++i) {
            if (per_token_delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(per_token_delay_ms));
            }
            const std::string p = format_mock_token(make_mock_token(tag, static_cast<uint32_t>(i)));
            if (cb && !cb(p)) {
                st.finish_reason = "cancelled";
                return st;
            }
            st.completion_tokens += 1;
        }
        st.finish_reason = "stop";
        return st;
    }

    std::string telemetry_extra_json() const override { return ""; }
    void clear_caches_and_reset_sampling() override {}
    RunnerDiagnostics diagnostics() override { return {}; }
    bool verify_graph_determinism(int, int, std::string&) override { return true; }
    void start_background_warmup() override {}
    void stop_background_warmup() override {}

    BatchStepResult submit_batch_step(const BatchStepPlan&) override {
        batch_step_calls.fetch_add(1, std::memory_order_relaxed);
        return {};
    }
};

// ============================================================================
// MockBatchRunner: deterministic continuous-batching runner (c=1..64)
// ============================================================================
class MockBatchRunner final : public IModelRunner {
public:
    explicit MockBatchRunner(BatchCapabilities caps_in = {})
        : caps_(caps_in)
    {
        if (caps_.max_slots_hardware <= 0) caps_.max_slots_hardware = 64;
        if (caps_.max_slots_configured <= 0) caps_.max_slots_configured = caps_.max_slots_hardware;
        if (caps_.kv_page_tokens <= 0) caps_.kv_page_tokens = kKvPageTokens;
        if (caps_.context_pool_tokens <= 0) caps_.context_pool_tokens = 262144;
        if (caps_.total_kv_pages <= 0) {
            caps_.total_kv_pages = (caps_.context_pool_tokens + caps_.kv_page_tokens - 1) / caps_.kv_page_tokens;
        }
        if (caps_.recommended_b_tok <= 0) caps_.recommended_b_tok = 512;
        caps_.supports_continuous_batching = true;
    }

    std::string model_id = "mock-batch-model";
    BatchScheduler* prefill_hook_target = nullptr;
    int default_emit_len = 12;
    int emit_per_step    = 1;
    int solo_step_ms     = 0;
    int batch_step_ms    = 0;
    std::atomic<bool> gate_solo{false};
    std::atomic<bool> solo_entered{false};
    std::atomic<bool> gate_batch_step{false};
    std::atomic<bool> fail_next_step_ok{false};
    std::atomic<bool> throw_next_step{false};
    std::atomic<bool> throw_next_admit{false};
    std::atomic<bool> fail_tokenize{false};
    std::atomic<bool> fail_try_promote{false};
    std::atomic<int>  fail_slot_id{-1};
    struct RecordedOp {
        uint32_t tag          = 0;
        int32_t  slot_id      = -1;
        int32_t  start_pos    = 0;
        int32_t  n_tokens     = 0;
        bool     is_prefill   = false;
        bool     emit_logits  = false;
        int32_t  new_pos      = 0;
        int      plan_dec_ops = 0;
        uint64_t step_id      = 0;
    };

    bool              simulate_full_prefix_cache = false;
    double            handoff_solo_prefill_ms    = 0.0;
    double            handoff_solo_decode_ms     = 0.0;
    std::string       handoff_utf8_carry;
    std::string       handoff_pending_stop_text;
    bool              record_ops                 = false;
    std::vector<RecordedOp> recorded_ops;
    uint32_t          watch_tag                  = 0;
    std::atomic<int>  watch_tag_emitted{0};
    std::atomic<bool> watch_tag_released{false};
    bool              disable_mock_eos           = false;
    bool              last_init_has_temperature  = false;
    bool              last_init_has_top_p        = false;

    // Instrumentation counters
    std::atomic<int> solo_generate_calls{0};
    std::atomic<int> solo_tokens_emitted{0};
    std::atomic<int> admitted_count{0};
    std::atomic<int> released_count{0};
    std::atomic<int> active_runner_slots{0};
    std::atomic<int> peak_active_slots{0};
    std::atomic<int> step_count{0};
    std::atomic<int> max_theta_ref_observed{0};
    std::atomic<int> theta_violations{0};
    std::atomic<int> spec_cap_violations{0};
    std::atomic<int> bucket_violations{0};
    std::atomic<int> oob_op_violations{0};
    std::atomic<int> promote_signals{0};
    std::atomic<int> promote_handoffs{0};
    std::atomic<int> demote_calls{0};
    std::atomic<int> last_spec_policy_b{0};
    std::atomic<size_t> mock_committed_slab_bytes{0};
    std::atomic<size_t> mock_pinned_kv_bytes{0};

    size_t batch_committed_slab_bytes() const noexcept override {
        return mock_committed_slab_bytes.load(std::memory_order_acquire);
    }

    size_t batch_pinned_kv_bytes() const noexcept override {
        return mock_pinned_kv_bytes.load(std::memory_order_acquire);
    }

    std::vector<RecordedOp> snapshot_recorded_ops() {
        std::lock_guard<std::mutex> lk(mu_);
        return recorded_ops;
    }

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id    = model_id;
        ri.arch_family = "dense_hybrid";
        ri.max_context = caps_.context_pool_tokens;
        ri.vocab_size  = 202048;
        return ri;
    }

    bool supports_continuous_batching() const noexcept override {
        return caps_.supports_continuous_batching;
    }

    BatchCapabilities batch_capabilities() const override {
        return caps_;
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        if (fail_tokenize.load(std::memory_order_acquire)) {
            err_out = "mock tokenizer rejected invalid input";
            return false;
        }
        (void)err_out;
        out_tokens.clear();
        int n = 16;
        if (!req.messages.empty()) {
            const std::string& c = req.messages[0].content;
            if (c.rfind("PROMPT_LEN=", 0) == 0) {
                n = std::atoi(c.c_str() + 11);
                if (n < 1) n = 1;
            } else {
                n = (std::max)(4, static_cast<int>(c.size()));
            }
        }
        out_tokens.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            out_tokens[static_cast<size_t>(i)] = 100 + (i % 64);
        }
        return true;
    }

    bool decode_token_piece(
        int32_t token_id,
        std::string& utf8_carry,
        std::string& out_piece) const override
    {
        if (token_id == kMockEosToken || token_id < 0) {
            out_piece.clear();
            return true;
        }
        out_piece.clear();
        if (!utf8_carry.empty()) {
            out_piece.swap(utf8_carry);
        }
        out_piece += format_mock_token(token_id);
        return true;
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return token_id == kMockEosToken;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        solo_generate_calls.fetch_add(1, std::memory_order_relaxed);
        promote_requested_.store(false, std::memory_order_release);
        solo_entered.store(true, std::memory_order_release);

        std::vector<int32_t> ptoks;
        std::string err;
        tokenize_for_batch(req, ptoks, err);
        const int prompt_n = static_cast<int>(ptoks.size());
        if (prefill_hook_target) {
            prefill_hook_target->note_solo_prefill(prompt_n, 0);
        }

        while (gate_solo.load(std::memory_order_acquire) &&
               !promote_requested_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const uint32_t tag = static_cast<uint32_t>(req.seed ? req.seed : 1u);
        const int target_n = (req.max_tokens > 0 && req.max_tokens < default_emit_len)
            ? req.max_tokens
            : ((req.max_tokens > 0) ? req.max_tokens : default_emit_len);
        const int total_to_gen = (std::min)(target_n, req.max_tokens > 0 ? req.max_tokens : default_emit_len);

        GenerateStats st;
        st.prompt_tokens = prompt_n;
        int32_t last_tok = ptoks.empty() ? 0 : ptoks.back();

        for (int i = 0; i < total_to_gen; ++i) {
            if (caps_.supports_solo_promotion &&
                promote_requested_.load(std::memory_order_acquire)) {
                // Hand off Slot 0 cleanly for seamless BATCH continuation!
                std::lock_guard<std::mutex> lk(mu_);
                SlotData& sd = slots_[0];
                sd.occupied       = true;
                sd.tag            = tag;
                sd.prompt_n       = prompt_n;
                sd.cur_pos        = prompt_n + i;
                sd.next_emit_idx  = i;
                sd.target_tokens  = total_to_gen;
                admitted_count.fetch_add(1, std::memory_order_relaxed);
                const int cur = active_runner_slots.fetch_add(1, std::memory_order_relaxed) + 1;
                update_peak(cur);

                pending_handoff_.slot_id         = 0;
                pending_handoff_.committed_pos   = prompt_n + i;
                pending_handoff_.prompt_tokens   = prompt_n;
                pending_handoff_.cache_n         = 0;
                pending_handoff_.emitted_tokens  = i;
                pending_handoff_.next_anchor_tok = last_tok;
                pending_handoff_.solo_prefill_ms   = handoff_solo_prefill_ms;
                pending_handoff_.solo_decode_ms    = handoff_solo_decode_ms;
                pending_handoff_.utf8_carry        = handoff_utf8_carry;
                pending_handoff_.pending_stop_text = handoff_pending_stop_text;
                has_pending_handoff_               = true;
                st.completion_tokens               = i;
                st.finish_reason                   = "promoted";
                return st;
            }
            if (solo_step_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(solo_step_ms));
            }
            const int32_t tok = make_mock_token(tag, static_cast<uint32_t>(i));
            last_tok = tok;
            if (cb && !cb(format_mock_token(tok))) {
                st.finish_reason = "cancelled";
                return st;
            }
            solo_tokens_emitted.fetch_add(1, std::memory_order_release);
            st.completion_tokens += 1;
        }
        st.finish_reason = "stop";
        return st;
    }

    void signal_solo_promote() noexcept override {
        promote_signals.fetch_add(1, std::memory_order_relaxed);
        promote_requested_.store(true, std::memory_order_release);
    }

    bool try_promote_solo(SoloPromoteHandoff& out_handoff) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (fail_try_promote.load(std::memory_order_acquire)) {
            if (slots_[0].occupied) {
                slots_[0].occupied = false;
                released_count.fetch_add(1, std::memory_order_relaxed);
                active_runner_slots.fetch_sub(1, std::memory_order_relaxed);
            }
            has_pending_handoff_ = false;
            return false;
        }
        if (!has_pending_handoff_) return false;
        out_handoff          = pending_handoff_;
        has_pending_handoff_ = false;
        promote_handoffs.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool try_demote_to_solo(int32_t surviving_slot) override {
        (void)surviving_slot;
        demote_calls.fetch_add(1, std::memory_order_relaxed);
        return caps_.supports_solo_promotion;
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        if (throw_next_admit.exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("mock batch_admit_slot exception");
        }
        std::lock_guard<std::mutex> lk(mu_);
        last_init_has_temperature = init.has_temperature;
        last_init_has_top_p       = init.has_top_p;
        if (init.slot_id < 0 || init.slot_id >= kMaxBatchSlots) {
            err_out = "slot_id out of range";
            return false;
        }
        auto& sd = slots_[static_cast<size_t>(init.slot_id)];
        sd.occupied      = true;
        sd.tag           = static_cast<uint32_t>(init.seed ? init.seed : init.req_id);
        sd.prompt_n      = static_cast<int32_t>(init.prompt_tokens.size());
        sd.cur_pos       = 0;
        sd.next_emit_idx = 0;
        sd.target_tokens = (init.max_tokens > 0) ? init.max_tokens : default_emit_len;
        out_cache_n      = simulate_full_prefix_cache ? sd.prompt_n : 0;
        admitted_count.fetch_add(1, std::memory_order_relaxed);
        const int cur = active_runner_slots.fetch_add(1, std::memory_order_relaxed) + 1;
        update_peak(cur);
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= kMaxBatchSlots) return;
        auto& sd = slots_[static_cast<size_t>(slot_id)];
        if (sd.occupied) {
            if (watch_tag != 0 && sd.tag == watch_tag) {
                watch_tag_released.store(true, std::memory_order_release);
            }
            sd.occupied = false;
            released_count.fetch_add(1, std::memory_order_relaxed);
            active_runner_slots.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        while (gate_batch_step.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (batch_step_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(batch_step_ms));
        }

        step_count.fetch_add(1, std::memory_order_relaxed);
        last_spec_policy_b.store(plan.spec_policy_b, std::memory_order_relaxed);

        if (throw_next_step.exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("mock submit_batch_step exception");
        }
        if (fail_next_step_ok.exchange(false, std::memory_order_acq_rel)) {
            BatchStepResult bad;
            bad.ok = false;
            return bad;
        }

        // Validate plan invariants: theta clamp, spec_policy_b cap, padded_bucket.
        bool any_prefill = false;
        int plan_dec_ops = 0;
        for (const auto& op : plan.seq_ops) {
            if (op.is_prefill) any_prefill = true;
            else if (op.slot_id >= 0) ++plan_dec_ops;
        }
        if (any_prefill || plan.spec_draft_k > 0) {
            if (plan.padded_bucket != 0) bucket_violations.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (!is_valid_bucket(plan.padded_bucket) || plan.padded_bucket < plan.total_rows) {
                bucket_violations.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (plan.theta_ref_slots < 1 || plan.theta_ref_slots > 8) {
            theta_violations.fetch_add(1, std::memory_order_relaxed);
        }
        int prev_theta = max_theta_ref_observed.load(std::memory_order_relaxed);
        while (plan.theta_ref_slots > prev_theta &&
               !max_theta_ref_observed.compare_exchange_weak(prev_theta, plan.theta_ref_slots)) {}

        std::lock_guard<std::mutex> lk(mu_);
        int cur_occ = 0;
        for (const auto& sd : slots_) {
            if (sd.occupied) ++cur_occ;
        }
        if (cur_occ > 0) {
            const int expected_spec = caps_.supports_batch_speculation
                ? compute_batch_spec_cap(cur_occ, caps_.uses_heavy_drafter)
                : 1;
            if (plan.spec_policy_b > expected_spec || plan.spec_policy_b < 1) {
                spec_cap_violations.fetch_add(1, std::memory_order_relaxed);
            }
        }

        BatchStepResult res;
        res.ok                 = true;
        res.step_ms            = 0.5;
        res.kv_pages_total     = caps_.total_kv_pages;
        res.kv_pages_used      = cur_occ;
        res.kv_pages_committed = cur_occ;

        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
            auto& sd = slots_[static_cast<size_t>(op.slot_id)];
            if (!sd.occupied) continue;

            if (caps_.max_context_per_slot > 0 &&
                (op.start_pos < 0 || (op.start_pos + op.n_tokens) > caps_.max_context_per_slot)) {
                oob_op_violations.fetch_add(1, std::memory_order_relaxed);
                BatchStepSlotOutput out;
                out.slot_id   = op.slot_id;
                out.failed    = true;
                out.error_msg = "op position out of bounds for max_context_per_slot";
                res.slot_outputs.push_back(std::move(out));
                continue;
            }

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                sd.cur_pos = op.start_pos + op.n_tokens;
            } else {
                sd.cur_pos = op.start_pos;
            }

            if (op.emit_logits) {
                BatchStepSlotOutput out;
                out.slot_id = op.slot_id;
                if (fail_slot_id.load(std::memory_order_acquire) == op.slot_id) {
                    out.failed    = true;
                    out.error_msg = "mock slot fault";
                    res.slot_outputs.push_back(std::move(out));
                    continue;
                }
                const int k_want = op.is_prefill
                    ? 1
                    : (std::max)(1, (std::min)(emit_per_step, (std::min)(plan.spec_policy_b, 16)));
                for (int k = 0; k < k_want; ++k) {
                    if (!disable_mock_eos && sd.next_emit_idx >= sd.target_tokens) {
                        out.hit_eos = true;
                        break;
                    }
                    out.emitted_tokens[out.n_emitted++] =
                        make_mock_token(sd.tag, static_cast<uint32_t>(sd.next_emit_idx));
                    sd.next_emit_idx += 1;
                    if (watch_tag != 0 && sd.tag == watch_tag) {
                        watch_tag_emitted.fetch_add(1, std::memory_order_release);
                    }
                    if (!op.is_prefill) {
                        sd.cur_pos += 1;
                    }
                    res.decode_tokens_emitted += 1;
                    if (!disable_mock_eos && sd.next_emit_idx >= sd.target_tokens) {
                        out.hit_eos = true;
                        break;
                    }
                }
                if (!op.is_prefill && out.n_emitted == 0) {
                    sd.cur_pos = op.start_pos + op.n_tokens;
                }
                out.new_pos = sd.cur_pos;
                res.slot_outputs.push_back(std::move(out));
            }

            if (record_ops) {
                recorded_ops.push_back(RecordedOp{
                    sd.tag, op.slot_id, op.start_pos, op.n_tokens,
                    op.is_prefill, op.emit_logits, sd.cur_pos, plan_dec_ops, plan.step_id});
            }
        }
        return res;
    }

    std::string telemetry_extra_json() const override { return ""; }
    void clear_caches_and_reset_sampling() override {}
    RunnerDiagnostics diagnostics() override { return {}; }
    bool verify_graph_determinism(int, int, std::string&) override { return true; }
    void start_background_warmup() override {}
    void stop_background_warmup() override {}

private:
    struct SlotData {
        bool     occupied      = false;
        uint32_t tag           = 0;
        int32_t  prompt_n      = 0;
        int32_t  cur_pos       = 0;
        int32_t  next_emit_idx = 0;
        int32_t  target_tokens = 0;
    };

    void update_peak(int cur) noexcept {
        int prev = peak_active_slots.load(std::memory_order_relaxed);
        while (cur > prev && !peak_active_slots.compare_exchange_weak(prev, cur)) {}
    }

    BatchCapabilities                   caps_;
    std::mutex                          mu_;
    std::array<SlotData, kMaxBatchSlots> slots_{};
    std::atomic<bool>                   promote_requested_{false};
    bool                                has_pending_handoff_ = false;
    SoloPromoteHandoff                  pending_handoff_{};
};

// ============================================================================
// Test 1: KvFloorPolicy & BatchSchedulerConfig
// ============================================================================
static void test_kv_floor_and_config() {
    KvFloorPolicy p;
    CHECK(KvFloorPolicy::parse("off", p));
    CHECK(p.kind == KvFloorKind::kOff && p.tokens == 0 && p.to_string() == "off");
    CHECK(p.required_decode_tokens(8192, 65536, 1024) == 0);

    CHECK(KvFloorPolicy::parse("  OFF ", p));
    CHECK(p.kind == KvFloorKind::kOff);

    CHECK(KvFloorPolicy::parse("full", p));
    CHECK(p.kind == KvFloorKind::kFull && p.to_string() == "full");
    CHECK(p.required_decode_tokens(4096, 65536, 1024) == 4096);

    CHECK(KvFloorPolicy::parse("FULL", p));
    CHECK(p.kind == KvFloorKind::kFull);

    CHECK(KvFloorPolicy::parse("4096", p));
    CHECK(p.kind == KvFloorKind::kTokens && p.tokens == 4096 && p.to_string() == "4096");
    CHECK(p.required_decode_tokens(8192, 65536, 1024) == 4096);
    CHECK(p.required_decode_tokens(256, 65536, 1024) == 256);

    CHECK(KvFloorPolicy::parse("4k", p));
    CHECK(p.kind == KvFloorKind::kTokens && p.tokens == 4096);

    CHECK(KvFloorPolicy::parse("1m", p));
    CHECK(p.kind == KvFloorKind::kTokens && p.tokens == 1048576);

    CHECK(KvFloorPolicy::parse("0", p));
    CHECK(p.kind == KvFloorKind::kOff && p.tokens == 0);

    CHECK(!KvFloorPolicy::parse("", p));
    CHECK(!KvFloorPolicy::parse("   ", p));
    CHECK(!KvFloorPolicy::parse("-100", p));
    CHECK(!KvFloorPolicy::parse("abc", p));
    CHECK(!KvFloorPolicy::parse("4g", p));
    CHECK(!KvFloorPolicy::parse("9999999999999", p));

    ServerConfig sc;
    sc.max_slots            = 32;
    sc.max_slots_explicit   = true;
    sc.kv_floor_mode        = "4k";
    sc.max_queue_depth      = 64;
    sc.queue_timeout_s      = 120;
    sc.demote_hysteresis_ms = 75;
    BatchSchedulerConfig bcfg = BatchSchedulerConfig::from_server_config(sc);
    CHECK(bcfg.max_slots == 32);
    CHECK(bcfg.max_queue_depth == 64);
    CHECK(bcfg.queue_timeout_ms == 120000);
    CHECK(bcfg.demote_hysteresis_ms == 75);
    CHECK(bcfg.kv_floor.kind == KvFloorKind::kTokens && bcfg.kv_floor.tokens == 4096);
    std::printf("  [PASS] test_kv_floor_and_config\n");
}

// ============================================================================
// Test 2: SpscTokenRing<4096> & <16> Lock-Free Stress
// ============================================================================
static void test_spsc_token_ring_stress() {
    static_assert(sizeof(TokenRingEntry) == 8, "TokenRingEntry must remain 8 bytes");

    // Fill/full/drain boundary check on small power-of-2 ring
    {
        SpscTokenRing<16> r;
        CHECK(r.empty() && !r.full() && r.size_approx() == 0);
        for (int i = 0; i < 16; ++i) {
            CHECK(r.try_push(TokenRingEntry{i, kTokFlagNone, {0, 0, 0}}));
        }
        CHECK(r.full() && r.size_approx() == 16);
        CHECK(!r.try_push(TokenRingEntry{99, kTokFlagNone, {0, 0, 0}}));
        for (int i = 0; i < 16; ++i) {
            TokenRingEntry e;
            CHECK(r.try_pop(e));
            CHECK(e.token_id == i);
        }
        CHECK(r.empty());
    }

    // Concurrent producer + consumer stress across 200,000 entries on SpscTokenRing<4096>
    {
        auto ring = std::make_unique<SpscTokenRing<4096>>();
        constexpr int kCount = 200000;
        std::thread prod([&]() {
            for (int i = 0; i < kCount; ++i) {
                TokenRingEntry e{i, (i == kCount - 1) ? static_cast<uint8_t>(kTokFlagFinish) : static_cast<uint8_t>(kTokFlagNone), {0, 0, 0}};
                while (!ring->try_push(e)) {
                    std::this_thread::yield();
                }
            }
        });
        int received = 0;
        bool saw_finish = false;
        while (received < kCount) {
            TokenRingEntry e;
            if (ring->try_pop(e)) {
                CHECK(e.token_id == received);
                if (received == kCount - 1) {
                    CHECK((e.flags & kTokFlagFinish) != 0);
                    saw_finish = true;
                } else {
                    CHECK(e.flags == kTokFlagNone);
                }
                ++received;
            } else {
                std::this_thread::yield();
            }
        }
        prod.join();
        CHECK(saw_finish);
        CHECK(ring->empty());
    }
    std::printf("  [PASS] test_spsc_token_ring_stress\n");
}

// ============================================================================
// Test 3: SlotTable<64> Basics
// ============================================================================
static void test_slot_table_basic() {
    auto tbl = std::make_unique<SlotTable<kMaxBatchSlots>>();
    CHECK(tbl->active_count() == 0);
    CHECK(tbl->first_active_slot() == -1);
    CHECK(tbl->find_free_slot(4) == 0);

    tbl->slots[0].occupied = true;
    tbl->slots[1].occupied = true;
    CHECK(tbl->active_count() == 2);
    CHECK(tbl->first_active_slot() == 0);
    CHECK(tbl->find_free_slot(2) == -1);
    CHECK(tbl->find_free_slot(4) == 2);

    tbl->slots[0].reset(0);
    CHECK(tbl->active_count() == 1);
    CHECK(tbl->first_active_slot() == 1);
    CHECK(tbl->find_free_slot(4) == 0);
    std::printf("  [PASS] test_slot_table_basic\n");
}

// ============================================================================
// Test 4: --check-request Dry-Run Evaluator & JSON Output
// ============================================================================
static void test_evaluate_admission_and_json() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.max_slots_hardware           = 16;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 8192;
    caps.kv_page_tokens               = 512;
    caps.total_kv_pages               = 16;

    BatchSchedulerConfig cfg;
    CHECK(KvFloorPolicy::parse("2048", cfg.kv_floor));

    // Fits comfortably at c=1
    AdmissionCheckReport r1 = BatchScheduler::evaluate_admission(caps, cfg, 2000, 4096, 1);
    CHECK(r1.admitted);
    CHECK(r1.http_status == 200);
    CHECK(r1.effective_max_slots == 8);
    CHECK(r1.kv_floor_tokens == 2048);
    CHECK(r1.pages_per_slot == 8); // ceil((2000 + 2048) / 512) = 8
    CHECK(!r1.will_queue);

    // Same request at simulated_slots=4 -> 32 pages > 16 available -> admitted but will_queue=true
    AdmissionCheckReport r2 = BatchScheduler::evaluate_admission(caps, cfg, 2000, 4096, 4);
    CHECK(r2.admitted);
    CHECK(r2.http_status == 200);
    CHECK(r2.total_pages_required == 32);
    CHECK(r2.total_pages_available == 16);
    CHECK(r2.will_queue);

    // Prompt + kv_floor exceeds empty pool -> 400 context_kv_room
    AdmissionCheckReport r3 = BatchScheduler::evaluate_admission(caps, cfg, 7000, 4096, 1);
    CHECK(!r3.admitted);
    CHECK(r3.http_status == 400);
    CHECK(r3.error_code == "context_kv_room");

    // Verify JSON output parses cleanly under strict RFC 8259 parser
    const std::string js = r3.to_json();
    JsonVal parsed;
    size_t pos = 0;
    CHECK(parse_json_value(js, pos, parsed, 0));
    CHECK(parsed.kind == JsonVal::JObj);
    CHECK(parsed.get("admitted") && parsed.get("admitted")->kind == JsonVal::JBool && !parsed.get("admitted")->b);
    CHECK(parsed.get("http_status") && static_cast<int>(parsed.get("http_status")->num) == 400);
    CHECK(parsed.get("error_code") && parsed.get("error_code")->str == "context_kv_room");
    CHECK(parsed.get("effective_max_slots") && static_cast<int>(parsed.get("effective_max_slots")->num) == 8);
    std::printf("  [PASS] test_evaluate_admission_and_json\n");
}

// ============================================================================
// Test 5: SOLO Fast Path (`0.0%` bypass), `note_solo_prefill`, 400 & 499
// ============================================================================
static void test_solo_fast_path_and_prefill_hook() {
    MockSoloRunner runner;
    BatchScheduler sched(&runner);
    runner.prefill_hook_target = &sched;
    sched.start();

    CHECK(sched.effective_max_slots() == 1);
    CHECK(sched.current_mode() == SchedulerMode::IDLE);

    // 5a. Normal solo request
    {
        RequestProgress prog;
        std::string collected;
        GenerateRequest req = make_req(7, 6);
        auto out = sched.execute_request(
            req, prog,
            [&](const std::string& p) { collected += p; return true; },
            nullptr);
        CHECK(out.reject == IngressRejectKind::kNone);
        CHECK(out.http_status == 200);
        CHECK(collected == expected_sequence(7, 6));
        CHECK(prog.prefill_noted.load());
        CHECK(prog.prompt_n.load() == 128);
        CHECK(prog.cache_n.load() == 64);
        CHECK(runner.generate_calls.load() == 1);
        CHECK(runner.batch_step_calls.load() == 0);
        CHECK(sched.current_mode() == SchedulerMode::IDLE);
    }

    // 5b. Oversized prompt throwing std::invalid_argument -> HTTP 400
    {
        RequestProgress prog;
        GenerateRequest req = make_req(8, 4, "OVERSIZED prompt body");
        auto out = sched.execute_request(req, prog, nullptr, nullptr);
        CHECK(out.reject == IngressRejectKind::kContextKvRoom400);
        CHECK(out.http_status == 400);
    }

    // 5c. Solo mid-run cancel via callback returning false -> HTTP 499
    {
        RequestProgress prog;
        int seen = 0;
        GenerateRequest req = make_req(9, 6);
        auto out = sched.execute_request(
            req, prog,
            [&](const std::string&) { return (++seen < 2); },
            nullptr);
        CHECK(out.reject == IngressRejectKind::kCancelled499);
        CHECK(out.http_status == 499);
        CHECK(seen == 2);
    }

    sched.stop();
    std::printf("  [PASS] test_solo_fast_path_and_prefill_hook\n");
}

// ============================================================================
// Test 6: 64-Slot Concurrent Fuzz (All 64 Complete with Exact Tokens, 0 Drops)
// ============================================================================
static void test_64_slot_concurrent_fuzz() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 64;
    caps.max_slots_configured         = 64;
    caps.context_pool_tokens          = 524288;
    caps.total_kv_pages               = 1024;
    caps.recommended_b_tok            = 512;
    caps.supports_batch_speculation   = true;

    MockBatchRunner runner(caps);
    runner.emit_per_step = 2; // Exercise multi-token speculative batch emission too!

    BatchSchedulerConfig cfg;
    cfg.max_slots       = 64;
    cfg.max_queue_depth = 128;
    BatchScheduler sched(&runner, cfg);
    sched.start();
    CHECK(sched.effective_max_slots() == 64);

    constexpr int kNumReqs = 64;
    std::vector<std::thread> workers;
    std::vector<std::string> outputs(kNumReqs);
    std::vector<IngressSubmitOutcome> outcomes(kNumReqs);
    std::vector<int> expected_lens(kNumReqs);

    std::atomic<int> ready_cnt{0};
    std::atomic<bool> go{false};

    for (int i = 0; i < kNumReqs; ++i) {
        expected_lens[i] = 10 + (i % 17);
        workers.emplace_back([&, i]() {
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            RequestProgress prog;
            GenerateRequest req = make_req(static_cast<uint64_t>(i + 1), expected_lens[i], "PROMPT_LEN=32");
            outcomes[i] = sched.execute_request(
                req, prog,
                [&, i](const std::string& p) { outputs[i] += p; return true; },
                nullptr);
        });
    }

    while (ready_cnt.load(std::memory_order_acquire) < kNumReqs) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);

    for (auto& t : workers) t.join();

    for (int i = 0; i < kNumReqs; ++i) {
        CHECK(outcomes[i].reject == IngressRejectKind::kNone);
        CHECK(outcomes[i].http_status == 200);
        CHECK(outputs[i] == expected_sequence(static_cast<uint32_t>(i + 1), expected_lens[i]));
    }

    CHECK(runner.peak_active_slots.load() >= 2);
    CHECK(runner.admitted_count.load() == runner.released_count.load());
    CHECK(runner.active_runner_slots.load() == 0);
    CHECK(runner.theta_violations.load() == 0);
    CHECK(runner.max_theta_ref_observed.load() <= 8);
    CHECK(runner.spec_cap_violations.load() == 0);
    CHECK(runner.bucket_violations.load() == 0);

    // Wait briefly for scheduler to settle to IDLE after last worker returned
    for (int i = 0; i < 100 && sched.current_mode() != SchedulerMode::IDLE; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.current_mode() == SchedulerMode::IDLE);

    sched.stop();
    std::printf("  [PASS] test_64_slot_concurrent_fuzz (peak_slots=%d, steps=%d)\n",
                runner.peak_active_slots.load(), runner.step_count.load());
}

// ============================================================================
// Test 7: `theta` Ref Clamp `min(c, 8)` & Heavy-Drafter `B_cap(c)` Cap
// ============================================================================
static void test_theta_clamp_and_spec_cap() {
    // Pure helper unit assertions
    CHECK(compute_batch_spec_cap(1, true) == 16);
    CHECK(compute_batch_spec_cap(4, true) == 8);
    CHECK(compute_batch_spec_cap(8, true) == 4);
    CHECK(compute_batch_spec_cap(16, true) == 1);
    CHECK(compute_batch_spec_cap(64, true) == 1);
    CHECK(compute_batch_spec_cap(16, false) == 4);
    CHECK(compute_batch_spec_cap(64, false) == 4);

    // Live 20-slot heavy-drafter run: verify theta_ref_slots == 8 (never > 8) and spec_policy_b == 1
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 32;
    caps.max_slots_configured         = 32;
    caps.context_pool_tokens          = 262144;
    caps.total_kv_pages               = 512;
    caps.recommended_b_tok            = 512;
    caps.uses_heavy_drafter           = true;
    caps.supports_batch_speculation   = true;

    MockBatchRunner runner(caps);
    runner.solo_step_ms  = 5;
    runner.batch_step_ms = 3; // Keep all 20 slots overlapping across steps
    BatchSchedulerConfig cfg;
    cfg.max_slots = 32;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    constexpr int kN = 20;
    std::vector<std::thread> ths;
    std::atomic<int> ready_cnt{0};
    std::atomic<bool> go{false};
    std::atomic<int> ok_cnt{0};
    for (int i = 0; i < kN; ++i) {
        ths.emplace_back([&, i]() {
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            RequestProgress prog;
            GenerateRequest req = make_req(static_cast<uint64_t>(100 + i), 8, "PROMPT_LEN=8");
            std::string out;
            auto res = sched.execute_request(
                req, prog,
                [&](const std::string& p) { out += p; return true; },
                nullptr);
            if (res.http_status == 200 && out == expected_sequence(static_cast<uint32_t>(100 + i), 8)) {
                ok_cnt.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    while (ready_cnt.load(std::memory_order_acquire) < kN) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& t : ths) t.join();

    CHECK(ok_cnt.load() == kN);
    CHECK(runner.peak_active_slots.load() >= 16);
    CHECK(runner.max_theta_ref_observed.load() == 8);
    CHECK(runner.theta_violations.load() == 0);
    CHECK(runner.spec_cap_violations.load() == 0);

    sched.stop();

    // Default runner (`supports_batch_speculation == false`): must report truthful spec_policy_b == 1
    {
        BatchCapabilities plain_caps;
        plain_caps.supports_continuous_batching = true;
        plain_caps.supports_solo_promotion      = true;
        plain_caps.max_slots_hardware           = 8;
        plain_caps.max_slots_configured         = 8;
        plain_caps.context_pool_tokens          = 65536;
        plain_caps.total_kv_pages               = 128;
        plain_caps.recommended_b_tok            = 512;
        CHECK(!plain_caps.supports_batch_speculation);

        MockBatchRunner plain_runner(plain_caps);
        plain_runner.solo_step_ms  = 5;
        plain_runner.batch_step_ms = 2;
        BatchSchedulerConfig plain_cfg;
        plain_cfg.max_slots = 8;
        BatchScheduler plain_sched(&plain_runner, plain_cfg);
        plain_sched.start();

        std::atomic<int> rdy{0};
        std::atomic<bool> start_go{false};
        std::vector<std::thread> pts;
        for (int i = 0; i < 4; ++i) {
            pts.emplace_back([&, i]() {
                rdy.fetch_add(1, std::memory_order_release);
                while (!start_go.load(std::memory_order_acquire)) std::this_thread::yield();
                RequestProgress p;
                GenerateRequest r = make_req(static_cast<uint64_t>(180 + i), 6, "PROMPT_LEN=8");
                auto out = plain_sched.execute_request(r, p, [](const std::string&) { return true; }, nullptr);
                CHECK(out.http_status == 200);
            });
        }
        while (rdy.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        start_go.store(true, std::memory_order_release);
        for (auto& t : pts) t.join();

        CHECK(plain_runner.spec_cap_violations.load() == 0);
        CHECK(plain_runner.last_spec_policy_b.load() == 1);
        CHECK(plain_sched.telemetry_snapshot().spec_policy_b == 1);
        plain_sched.stop();
    }
    std::printf("  [PASS] test_theta_clamp_and_spec_cap (peak_slots=%d, max_theta=%d)\n",
                runner.peak_active_slots.load(), runner.max_theta_ref_observed.load());
}

// ============================================================================
// Test 8: Queue Overflow (HTTP 429) & Queue Wait Timeout (HTTP 503) + Heartbeats
// ============================================================================
static void test_queue_overflow_429_and_timeout_503() {
    MockSoloRunner runner;
    runner.hold_gate.store(true, std::memory_order_release);

    BatchSchedulerConfig cfg;
    cfg.max_slots             = 1;
    cfg.max_queue_depth       = 2;
    cfg.heartbeat_interval_ms = 15;
    cfg.queue_timeout_ms      = 90;

    BatchScheduler sched(&runner, cfg);
    sched.start();

    // Active holder request occupying the single slot
    std::thread holder([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(1, 2);
        auto res = sched.execute_request(r, p, nullptr, nullptr);
        CHECK(res.http_status == 200);
    });
    while (!runner.entered_generate.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Launch 2 queued requests (fills max_queue_depth = 2)
    std::atomic<int> hb_count{0};
    IngressSubmitOutcome q1_out, q2_out;
    std::thread q1([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(2, 2);
        q1_out = sched.execute_request(
            r, p, nullptr,
            [&](int pos) { CHECK(pos >= 1); hb_count.fetch_add(1); return true; });
    });
    std::thread q2([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(3, 2);
        q2_out = sched.execute_request(
            r, p, nullptr,
            [&](int pos) { CHECK(pos >= 1); hb_count.fetch_add(1); return true; });
    });

    // Wait until both are in the queue
    for (int i = 0; i < 200; ++i) {
        if (sched.telemetry_snapshot().queued_requests == 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.telemetry_snapshot().queued_requests == 2);

    // 3rd waiting request MUST fail fast with HTTP 429 + Retry-After: 1
    {
        RequestProgress p;
        GenerateRequest r = make_req(4, 2);
        auto ovf = sched.execute_request(r, p, nullptr, nullptr);
        CHECK(ovf.reject == IngressRejectKind::kQueueFull429);
        CHECK(ovf.http_status == 429);
        CHECK(ovf.error_code == "queue_full");
        CHECK(ovf.retry_after_s == 1);
    }

    // Let q1 and q2 expire via queue_timeout_ms -> HTTP 503 queue_timeout
    q1.join();
    q2.join();
    CHECK(q1_out.reject == IngressRejectKind::kQueueTimeout503);
    CHECK(q1_out.http_status == 503);
    CHECK(q1_out.error_code == "queue_timeout");
    CHECK(q2_out.reject == IngressRejectKind::kQueueTimeout503);
    CHECK(q2_out.http_status == 503);
    CHECK(hb_count.load() >= 2);

    // Release active holder
    runner.hold_gate.store(false, std::memory_order_release);
    holder.join();

    sched.stop();
    std::printf("  [PASS] test_queue_overflow_429_and_timeout_503 (heartbeats=%d)\n", hb_count.load());
}

// ============================================================================
// Test 9: Fail-Fast HTTP 400 `context_kv_room` Before Queueing
// ============================================================================
static void test_context_kv_room_400_fail_fast() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.max_slots_hardware           = 8;
    caps.context_pool_tokens          = 2048;
    caps.kv_page_tokens               = 512;
    caps.total_kv_pages               = 4;

    MockBatchRunner runner(caps);
    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    CHECK(KvFloorPolicy::parse("1024", cfg.kv_floor));

    BatchScheduler sched(&runner, cfg);
    sched.start();

    // 1500 prompt + 1024 kv_floor = 2524 > 2048 -> 400 context_kv_room!
    {
        RequestProgress prog;
        GenerateRequest req = make_req(11, 2048, "PROMPT_LEN=1500");
        auto res = sched.execute_request(req, prog, nullptr, nullptr);
        CHECK(res.reject == IngressRejectKind::kContextKvRoom400);
        CHECK(res.http_status == 400);
        CHECK(res.error_code == "context_kv_room");
        CHECK(runner.admitted_count.load() == 0);
        CHECK(runner.solo_generate_calls.load() == 0);
    }

    // 512 prompt + 1024 kv_floor = 1536 <= 2048 -> 200 OK!
    {
        RequestProgress prog;
        std::string out;
        GenerateRequest req = make_req(12, 4, "PROMPT_LEN=512");
        auto res = sched.execute_request(
            req, prog,
            [&](const std::string& p) { out += p; return true; },
            nullptr);
        CHECK(res.reject == IngressRejectKind::kNone);
        CHECK(res.http_status == 200);
        CHECK(out == expected_sequence(12, 4));
    }

    sched.stop();
    std::printf("  [PASS] test_context_kv_room_400_fail_fast\n");
}

// ============================================================================
// Test 10: Cancel-in-Queue (Heartbeat Disconnect) & Mid-Run Cancel in BATCH
// ============================================================================
static void test_cancel_in_queue_and_mid_run() {
    // 10a. Cancel while queued via heartbeat returning false
    {
        MockSoloRunner runner;
        runner.hold_gate.store(true, std::memory_order_release);
        BatchSchedulerConfig cfg;
        cfg.max_slots             = 1;
        cfg.heartbeat_interval_ms = 10;
        cfg.queue_timeout_ms      = 5000;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::thread holder([&]() {
            RequestProgress p;
            GenerateRequest r = make_req(21, 2);
            auto res = sched.execute_request(r, p, nullptr, nullptr);
            CHECK(res.http_status == 200);
        });
        while (!runner.entered_generate.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        RequestProgress qp;
        GenerateRequest qr = make_req(22, 2);
        auto qres = sched.execute_request(
            qr, qp, nullptr,
            [](int) { return false; }); // Simulate client socket disconnect on 1st heartbeat
        CHECK(qres.reject == IngressRejectKind::kCancelled499);
        CHECK(qres.http_status == 499);

        runner.hold_gate.store(false, std::memory_order_release);
        holder.join();
        CHECK(runner.generate_calls.load() == 1); // Cancelled request was NEVER admitted!
        sched.stop();
    }

    // 10b. Mid-run cancel in BATCH mode while sibling slot finishes cleanly
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        IngressSubmitOutcome res_cancel, res_good;
        std::string out_good;
        std::atomic<int> cancelled_seen{0};
        std::atomic<int> ready_cnt{0};
        std::atomic<bool> go{false};

        std::thread t_cancel([&]() {
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest r = make_req(31, 40, "PROMPT_LEN=8");
            res_cancel = sched.execute_request(
                r, p,
                [&](const std::string&) { return (cancelled_seen.fetch_add(1) < 2); },
                nullptr);
        });
        std::thread t_good([&]() {
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest r = make_req(32, 12, "PROMPT_LEN=8");
            res_good = sched.execute_request(
                r, p,
                [&](const std::string& s) { out_good += s; return true; },
                nullptr);
        });
        while (ready_cnt.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        go.store(true, std::memory_order_release);

        t_cancel.join();
        t_good.join();

        CHECK(res_cancel.reject == IngressRejectKind::kCancelled499);
        CHECK(res_cancel.http_status == 499);
        CHECK(res_good.reject == IngressRejectKind::kNone);
        CHECK(res_good.http_status == 200);
        CHECK(out_good == expected_sequence(32, 12));
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        sched.stop();
    }
    std::printf("  [PASS] test_cancel_in_queue_and_mid_run\n");
}

// ============================================================================
// Test 11: Slow-Client Watchdog Isolation (Other Slots Unaffected)
// ============================================================================
static void test_slow_client_isolation() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;
    caps.recommended_b_tok            = 512;
    caps.supports_batch_speculation   = true;

    MockBatchRunner runner(caps);
    runner.emit_per_step = 4; // Fills 4096-entry SPSC ring in ~1024 fast CPU steps (~1-2 ms)
    runner.gate_solo.store(true, std::memory_order_release); // Ensure slow client promotes cleanly into BATCH

    BatchSchedulerConfig cfg;
    cfg.max_slots              = 8;
    cfg.slow_client_timeout_ms = 80;

    BatchScheduler sched(&runner, cfg);
    sched.start();

    std::atomic<bool> slow_blocked{false};
    std::atomic<bool> release_slow{false};
    IngressSubmitOutcome slow_out;

    // Launch 1 stalled client whose on_piece blocks indefinitely until released
    std::thread slow_th([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(200, 8192, "PROMPT_LEN=8");
        slow_out = sched.execute_request(
            r, p,
            [&](const std::string&) {
                slow_blocked.store(true, std::memory_order_release);
                while (!release_slow.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                return true;
            },
            nullptr);
    });

    // Launch 7 healthy clients concurrently — ALL 7 MUST complete rapidly while slow client stays blocked!
    constexpr int kHealthy = 7;
    std::vector<std::thread> healthy_ths;
    std::vector<std::string> healthy_outs(kHealthy);
    std::vector<IngressSubmitOutcome> healthy_res(kHealthy);
    for (int i = 0; i < kHealthy; ++i) {
        healthy_ths.emplace_back([&, i]() {
            RequestProgress p;
            GenerateRequest r = make_req(static_cast<uint64_t>(201 + i), 16, "PROMPT_LEN=8");
            healthy_res[i] = sched.execute_request(
                r, p,
                [&, i](const std::string& s) { healthy_outs[i] += s; return true; },
                nullptr);
        });
    }

    for (auto& t : healthy_ths) t.join();
    for (int i = 0; i < kHealthy; ++i) {
        CHECK(healthy_res[i].reject == IngressRejectKind::kNone);
        CHECK(healthy_res[i].http_status == 200);
        CHECK(healthy_outs[i] == expected_sequence(static_cast<uint32_t>(201 + i), 16));
    }

    // Release solo gate so follow-up single request works cleanly too
    runner.gate_solo.store(false, std::memory_order_release);

    // Wait for watchdog to release the stalled slot on the runner even BEFORE unblocking slow_th!
    for (int i = 0; i < 300; ++i) {
        if (runner.active_runner_slots.load() == 0 && runner.released_count.load() == runner.admitted_count.load()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(slow_blocked.load());
    CHECK(runner.active_runner_slots.load() == 0);
    CHECK(runner.admitted_count.load() == runner.released_count.load());

    // Unblock slow worker and confirm clean cancellation outcome
    release_slow.store(true, std::memory_order_release);
    slow_th.join();
    CHECK(slow_out.reject == IngressRejectKind::kCancelled499);
    CHECK(slow_out.http_status == 499);
    CHECK(slow_out.error_code == "slow_client_timeout");

    // Verify a follow-up request runs cleanly with 0 leaked slots
    {
        RequestProgress p;
        std::string out;
        GenerateRequest r = make_req(250, 6, "PROMPT_LEN=8");
        auto res = sched.execute_request(
            r, p,
            [&](const std::string& s) { out += s; return true; },
            nullptr);
        CHECK(res.http_status == 200);
        CHECK(out == expected_sequence(250, 6));
    }

    sched.stop();
    std::printf("  [PASS] test_slow_client_isolation\n");
}

// ============================================================================
// Test 12: IDLE <-> SOLO <-> BATCH State Machine + Promotion + 50 ms Hysteresis
// ============================================================================
static void test_mode_transitions_and_demote_hysteresis() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    MockBatchRunner runner(caps);
    runner.solo_step_ms  = 8;
    runner.batch_step_ms = 10;

    BatchSchedulerConfig cfg;
    cfg.max_slots            = 8;
    cfg.demote_hysteresis_ms = 60;

    BatchScheduler sched(&runner, cfg);
    sched.start();
    CHECK(sched.current_mode() == SchedulerMode::IDLE);

    // 12a. Start Request 1 -> enters SOLO mode and streams >= 2 solo pieces before promotion
    std::string out1;
    IngressSubmitOutcome res1;
    std::atomic<int> t1_pieces{0};
    std::thread t1([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(301, 18, "PROMPT_LEN=8");
        res1 = sched.execute_request(
            r, p,
            [&](const std::string& s) {
                out1 += s;
                t1_pieces.fetch_add(1, std::memory_order_release);
                return true;
            },
            nullptr);
    });

    while (t1_pieces.load(std::memory_order_acquire) < 2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.current_mode() == SchedulerMode::SOLO);

    // 12b. Request 2 arrives mid-stream while Request 1 is SOLO -> triggers lossless SOLO -> BATCH promotion!
    std::string out2;
    IngressSubmitOutcome res2;
    std::thread t2([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(302, 2, "PROMPT_LEN=8"); // Short: finishes quickly while Req 1 continues!
        res2 = sched.execute_request(
            r, p,
            [&](const std::string& s) { out2 += s; return true; },
            nullptr);
    });

    // Wait for t2 to finish (promotion + short batch run)
    t2.join();
    CHECK(res2.http_status == 200);
    CHECK(out2 == expected_sequence(302, 2));
    CHECK(runner.promote_signals.load() >= 1);
    CHECK(runner.promote_handoffs.load() == 1);

    // 12c. Immediately after t2 finishes (< 60 ms hysteresis), only Req 1 remains -> MUST stay in BATCH!
    CHECK(runner.demote_calls.load() == 0);
    CHECK(sched.current_mode() == SchedulerMode::BATCH);

    // Wait past demote_hysteresis_ms (60 ms) while Req 1 continues stepping (~130 ms remaining)
    bool saw_demoted_solo = false;
    for (int i = 0; i < 40; ++i) {
        if (runner.demote_calls.load() >= 1 && sched.current_mode() == SchedulerMode::SOLO) {
            saw_demoted_solo = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(saw_demoted_solo);

    // Let Req 1 finish -> exact seamless token stream across SOLO -> BATCH -> SOLO -> IDLE!
    t1.join();
    CHECK(res1.http_status == 200);
    CHECK(out1 == expected_sequence(301, 18));

    for (int i = 0; i < 100 && sched.current_mode() != SchedulerMode::IDLE; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.current_mode() == SchedulerMode::IDLE);

    sched.stop();
    std::printf("  [PASS] test_mode_transitions_and_demote_hysteresis (promotes=%d, demotes=%d)\n",
                runner.promote_handoffs.load(), runner.demote_calls.load());
}

// ============================================================================
// Test 13: Hot-Swap Drain Barrier (`begin_drain_and_wait` / `rebind_runner` / `end_drain`)
// ============================================================================
static void test_hot_swap_drain_and_rebind() {
    MockSoloRunner runner_a;
    runner_a.model_id = "model-A";
    runner_a.hold_gate.store(true, std::memory_order_release);

    BatchCapabilities caps_b;
    caps_b.supports_continuous_batching = true;
    caps_b.max_slots_hardware           = 16;
    caps_b.max_slots_configured         = 16;
    caps_b.context_pool_tokens          = 131072;
    caps_b.total_kv_pages               = 256;
    MockBatchRunner runner_b(caps_b);
    runner_b.model_id = "model-B";

    BatchSchedulerConfig cfg_a;
    cfg_a.max_slots = 1;
    BatchScheduler sched(&runner_a, cfg_a);
    sched.start();

    // Start in-flight request on runner_a
    IngressSubmitOutcome inflight_out;
    std::thread inflight([&]() {
        RequestProgress p;
        GenerateRequest r = make_req(401, 4);
        inflight_out = sched.execute_request(r, p, nullptr, nullptr);
    });
    while (!runner_a.entered_generate.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Begin drain on a background thread (it must block until inflight finishes!)
    std::atomic<bool> drain_done{false};
    std::thread drainer([&]() {
        sched.begin_drain_and_wait();
        drain_done.store(true, std::memory_order_release);
    });

    // Wait briefly for draining_ to engage, then confirm new request gets 503 draining!
    IngressSubmitOutcome rejected_out;
    for (int i = 0; i < 100; ++i) {
        RequestProgress p;
        GenerateRequest r = make_req(402, 2);
        rejected_out = sched.execute_request(r, p, nullptr, nullptr);
        if (rejected_out.reject == IngressRejectKind::kDraining503) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(rejected_out.reject == IngressRejectKind::kDraining503);
    CHECK(rejected_out.http_status == 503);
    CHECK(rejected_out.error_code == "draining");
    CHECK(rejected_out.retry_after_s == 2);
    CHECK(!drain_done.load()); // Still waiting for inflight!

    // Release runner_a -> inflight completes -> drain completes!
    runner_a.hold_gate.store(false, std::memory_order_release);
    inflight.join();
    drainer.join();
    CHECK(inflight_out.http_status == 200);
    CHECK(drain_done.load());
    CHECK(sched.current_mode() == SchedulerMode::DRAINING);

    // Rebind to runner_b and end drain
    BatchSchedulerConfig cfg_b;
    cfg_b.max_slots = 16;
    sched.rebind_runner(&runner_b, cfg_b);
    sched.end_drain();

    CHECK(sched.current_mode() == SchedulerMode::IDLE);
    CHECK(sched.effective_max_slots() == 16);
    const ActiveModelLimits lim = sched.active_limits();
    CHECK(lim.supports_continuous_batching);
    CHECK(lim.effective_max_slots == 16);
    CHECK(lim.context_pool_tokens == 131072);

    // Execute concurrent requests on rebound runner_b
    {
        RequestProgress p;
        std::string out;
        GenerateRequest r = make_req(403, 6, "PROMPT_LEN=8");
        auto res = sched.execute_request(
            r, p,
            [&](const std::string& s) { out += s; return true; },
            nullptr);
        CHECK(res.http_status == 200);
        CHECK(out == expected_sequence(403, 6));
        CHECK(runner_b.solo_generate_calls.load() + runner_b.admitted_count.load() >= 1);
    }

    sched.stop();
    std::printf("  [PASS] test_hot_swap_drain_and_rebind\n");
}

// ============================================================================
// Test 14: Concurrent telemetry_snapshot() + stop() Race (SOLO & BATCH) + Restart
// ============================================================================
static void test_concurrent_telemetry_and_stop_race() {
    // 14a. SOLO traffic hammered by telemetry_snapshot() + mid-flight stop()
    {
        MockSoloRunner runner;
        runner.tokens_to_emit     = 10;
        runner.per_token_delay_ms = 1;
        BatchScheduler sched(&runner);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<bool> stop_poller{false};
        std::atomic<int> polls{0};
        std::thread poller([&]() {
            while (!stop_poller.load(std::memory_order_acquire)) {
                auto snap = sched.telemetry_snapshot();
                CHECK(snap.max_slots >= 1);
                polls.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
            }
        });

        std::vector<std::thread> clients;
        for (int i = 0; i < 6; ++i) {
            clients.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest r = make_req(static_cast<uint64_t>(450 + i), 10);
                auto res = sched.execute_request(r, p, [](const std::string&) { return true; }, nullptr);
                CHECK(res.http_status == 200 || res.http_status == 499 || res.http_status == 503);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        sched.stop();
        for (auto& t : clients) t.join();
        stop_poller.store(true, std::memory_order_release);
        poller.join();
        CHECK(polls.load() > 0);
    }

    // 14b. BATCH traffic hammered by telemetry_snapshot() + mid-flight stop() + clean restart
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 16;
        caps.max_slots_configured         = 16;
        caps.context_pool_tokens          = 131072;
        caps.total_kv_pages               = 256;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 2;
        runner.batch_step_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<bool> stop_poller{false};
        std::thread poller1([&]() {
            while (!stop_poller.load(std::memory_order_acquire)) {
                auto snap = sched.telemetry_snapshot();
                CHECK(snap.max_slots == 16);
                std::this_thread::yield();
            }
        });
        std::thread poller2([&]() {
            while (!stop_poller.load(std::memory_order_acquire)) {
                auto snap = sched.telemetry_snapshot();
                CHECK(snap.queued_requests >= 0);
                std::this_thread::yield();
            }
        });

        std::vector<std::thread> clients;
        for (int i = 0; i < 16; ++i) {
            clients.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest r = make_req(static_cast<uint64_t>(460 + i), 32, "PROMPT_LEN=16");
                auto res = sched.execute_request(r, p, [](const std::string&) { return true; }, nullptr);
                CHECK(res.http_status == 200 || res.http_status == 499 || res.http_status == 503);
            });
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        sched.stop();
        for (auto& t : clients) t.join();
        stop_poller.store(true, std::memory_order_release);
        poller1.join();
        poller2.join();
        CHECK(runner.active_runner_slots.load() == 0);
        CHECK(runner.admitted_count.load() == runner.released_count.load());

        // Verify start() after stop() resets draining_ cleanly and serves fresh requests
        runner.solo_step_ms  = 0;
        runner.batch_step_ms = 0;
        sched.start();
        {
            RequestProgress p;
            std::string out;
            GenerateRequest r = make_req(499, 6, "PROMPT_LEN=8");
            auto res = sched.execute_request(
                r, p,
                [&](const std::string& s) { out += s; return true; },
                nullptr);
            CHECK(res.http_status == 200);
            CHECK(out == expected_sequence(499, 6));
        }
        for (int i = 0; i < 100 && sched.current_mode() != SchedulerMode::IDLE; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto idle_snap = sched.telemetry_snapshot();
        CHECK(idle_snap.batch_mode == "idle");
        CHECK(idle_snap.agg_decode_tps == 0.0);
        CHECK(idle_snap.agg_prefill_tps == 0.0);
        sched.stop();
    }
    std::printf("  [PASS] test_concurrent_telemetry_and_stop_race\n");
}

// ============================================================================
// Test 15: SOLO-Promotion When Req2 Cancels / Drain Begins / Req1 Cancels
// ============================================================================
static void test_solo_promote_cancel_and_drain_safety() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    // 15a. Req2 triggers promote then cancels itself out of queue -> Req1 completes ALL tokens, 0 leak!
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 15;
        runner.batch_step_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots             = 8;
        cfg.heartbeat_interval_ms = 2;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::string out1;
        IngressSubmitOutcome res1;
        std::atomic<int> t1_pieces{0};
        std::thread t1([&]() {
            RequestProgress p;
            GenerateRequest r = make_req(501, 12, "PROMPT_LEN=8");
            res1 = sched.execute_request(
                r, p,
                [&](const std::string& s) {
                    out1 += s;
                    t1_pieces.fetch_add(1, std::memory_order_release);
                    return true;
                },
                nullptr);
        });

        while (t1_pieces.load(std::memory_order_acquire) < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Req2 arrives (fires signal_solo_promote()) then immediately cancels on 1st heartbeat
        IngressSubmitOutcome res2;
        std::thread t2([&]() {
            RequestProgress p;
            GenerateRequest r = make_req(502, 4, "PROMPT_LEN=8");
            res2 = sched.execute_request(
                r, p, nullptr,
                [](int) { return false; });
        });

        t2.join();
        t1.join();
        CHECK(res2.http_status == 499 || res2.http_status == 200);
        CHECK(res1.reject == IngressRejectKind::kNone);
        CHECK(res1.http_status == 200);
        CHECK(out1 == expected_sequence(501, 12)); // ZERO truncation!
        CHECK(runner.promote_signals.load() >= 1);
        CHECK(runner.promote_handoffs.load() == 1);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 15b. begin_drain_and_wait() arrives right after promote signal -> Req1 drains to full completion, 0 leak!
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 15;
        runner.batch_step_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::string out1;
        IngressSubmitOutcome res1;
        std::atomic<int> t1_pieces{0};
        std::thread t1([&]() {
            RequestProgress p;
            GenerateRequest r = make_req(503, 12, "PROMPT_LEN=8");
            res1 = sched.execute_request(
                r, p,
                [&](const std::string& s) {
                    out1 += s;
                    t1_pieces.fetch_add(1, std::memory_order_release);
                    return true;
                },
                nullptr);
        });

        while (t1_pieces.load(std::memory_order_acquire) < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Req2 triggers signal_solo_promote(), then drain immediately cancels Req2 in queue!
        IngressSubmitOutcome res2;
        std::thread t2([&]() {
            RequestProgress p;
            GenerateRequest r = make_req(504, 4, "PROMPT_LEN=8");
            res2 = sched.execute_request(r, p, nullptr, nullptr);
        });
        while (runner.promote_signals.load(std::memory_order_acquire) == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sched.begin_drain_and_wait();

        t2.join();
        t1.join();
        CHECK(res1.reject == IngressRejectKind::kNone);
        CHECK(res1.http_status == 200);
        CHECK(out1 == expected_sequence(503, 12)); // ZERO truncation even under drain!
        CHECK(res2.http_status == 503 || res2.http_status == 200);
        CHECK(sched.current_mode() == SchedulerMode::DRAINING);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.end_drain();
        sched.stop();
    }
    std::printf("  [PASS] test_solo_promote_cancel_and_drain_safety\n");
}

// ============================================================================
// Test 16: submit_batch_step() Failures (ok=false / out.failed) & Full Prefix Cache
// ============================================================================
static void test_batch_step_failures_and_full_prefix_cache() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    // 16a. submit_batch_step() returns ok=false -> slots fail with 500 and release cleanly
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;
        runner.fail_next_step_ok.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        IngressSubmitOutcome r0, r1;
        std::thread t0([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(601, 6, "PROMPT_LEN=8");
            r0 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        std::thread t1([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(602, 6, "PROMPT_LEN=8");
            r1 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        t0.join();
        t1.join();

        CHECK(r0.http_status == 500 || r1.http_status == 500);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 16b. Single-slot out.failed=true isolates fault while sibling completes 200 OK
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;
        runner.fail_slot_id.store(1, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        IngressSubmitOutcome r0, r1;
        std::string out0, out1;
        std::thread t0([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(603, 6, "PROMPT_LEN=8");
            r0 = sched.execute_request(req, p, [&](const std::string& s) { out0 += s; return true; }, nullptr);
        });
        std::thread t1([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(604, 6, "PROMPT_LEN=8");
            r1 = sched.execute_request(req, p, [&](const std::string& s) { out1 += s; return true; }, nullptr);
        });
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        t0.join();
        t1.join();

        const bool one_ok_one_500 =
            (r0.http_status == 200 && out0 == expected_sequence(603, 6) && r1.http_status == 500) ||
            (r1.http_status == 200 && out1 == expected_sequence(604, 6) && r0.http_status == 500);
        CHECK(one_ok_one_500);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 16c. Full prefix cache hit (cache_n == prompt_n)
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms               = 5;
        runner.batch_step_ms              = 1;
        runner.simulate_full_prefix_cache = true;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        IngressSubmitOutcome r0, r1;
        std::string out0, out1;
        RequestProgress p0, p1;
        std::thread t0([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            GenerateRequest req = make_req(605, 6, "PROMPT_LEN=64");
            r0 = sched.execute_request(req, p0, [&](const std::string& s) { out0 += s; return true; }, nullptr);
        });
        std::thread t1([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            GenerateRequest req = make_req(606, 6, "PROMPT_LEN=64");
            r1 = sched.execute_request(req, p1, [&](const std::string& s) { out1 += s; return true; }, nullptr);
        });
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        t0.join();
        t1.join();

        CHECK(r0.http_status == 200 && out0 == expected_sequence(605, 6));
        CHECK(r1.http_status == 200 && out1 == expected_sequence(606, 6));
        CHECK(r0.stats.prompt_tokens == 64 && r1.stats.prompt_tokens == 64);
        CHECK(r0.stats.cache_n == 64 || r1.stats.cache_n == 64); // At least batch-admitted slot hit full cache
        sched.stop();
    }
    std::printf("  [PASS] test_batch_step_failures_and_full_prefix_cache\n");
}

// ============================================================================
// Test 17: Live OptcHttpServer + BatchScheduler Loopback Integration Test
// ============================================================================
static std::string http_exchange_loopback(int port, const std::string& raw_req, bool half_close_wr = false) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port   = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        int n = send(cs, raw_req.data() + sent, static_cast<int>(raw_req.size() - sent), 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    if (half_close_wr) {
#ifdef _WIN32
        shutdown(cs, SD_SEND);
#else
        shutdown(cs, SHUT_WR);
#endif
    }
    std::string resp;
    char buf[4096];
    int n = 0;
    while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) {
        resp.append(buf, static_cast<size_t>(n));
    }
    optc_close_sock(cs);
    return resp;
}

static std::string make_http_post(const std::string& path, const std::string& body) {
    return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

static std::string http_extract_body(const std::string& resp) {
    const size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

static void test_http_server_batch_loopback_integration() {
    // Part A: Batch-capable server: /v1/models limits, /v1/telemetry batch fields, 400 context_kv_room
    // before SSE headers, concurrent Anthropic /v1/messages isolation, and half-closed SHUT_WR survival!
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 2048;
        caps.kv_page_tokens               = 512;
        caps.total_kv_pages               = 4;
        caps.recommended_b_tok            = 512;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 4;
        runner.batch_step_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        CHECK(KvFloorPolicy::parse("1024", cfg.kv_floor));

        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-batch-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        ActiveModelMeta meta;
        meta.model_id            = "mock-batch-model";
        meta.arch                = "dense_hybrid";
        meta.capabilities.max_ctx = 2048;
        meta.capabilities.limits = sched.active_limits();
        srv.set_active_model_meta(meta);
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        // 17a. GET /v1/models includes capabilities.limits
        {
            const std::string resp = http_exchange_loopback(
                port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(resp.find("HTTP/1.1 200") != std::string::npos);
            JsonVal root;
            size_t pos = 0;
            const std::string body = http_extract_body(resp);
            CHECK(parse_json_value(body, pos, root, 0));
            const JsonVal* data = root.get("data");
            CHECK(data && data->kind == JsonVal::JArr && !data->arr.empty());
            const JsonVal* capv = data->arr[0].get("capabilities");
            CHECK(capv && capv->kind == JsonVal::JObj);
            const JsonVal* lim = capv->get("limits");
            CHECK(lim && lim->kind == JsonVal::JObj);
            CHECK(lim->get("effective_max_slots") && static_cast<int>(lim->get("effective_max_slots")->num) == 8);
            CHECK(lim->get("kv_floor") && lim->get("kv_floor")->str == "1024");
            CHECK(lim->get("supports_continuous_batching") && lim->get("supports_continuous_batching")->b);
        }

        // 17b. GET /v1/telemetry exposes batch fields
        {
            const std::string resp = http_exchange_loopback(
                port, "GET /v1/telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(resp.find("HTTP/1.1 200") != std::string::npos);
            JsonVal root;
            size_t pos = 0;
            const std::string body = http_extract_body(resp);
            CHECK(parse_json_value(body, pos, root, 0));
            CHECK(root.get("batch_mode") && root.get("batch_mode")->kind == JsonVal::JStr);
            CHECK(root.get("active_slots") && root.get("active_slots")->kind == JsonVal::JNum);
            CHECK(root.get("queued_requests") && root.get("queued_requests")->kind == JsonVal::JNum);
            CHECK(root.get("max_slots") && static_cast<int>(root.get("max_slots")->num) == 8);
            CHECK(root.get("kv_pages_total") && static_cast<int>(root.get("kv_pages_total")->num) == 4);
            CHECK(root.get("spec_policy_b") && root.get("spec_policy_b")->kind == JsonVal::JNum);
            CHECK(root.get("slots") && root.get("slots")->kind == JsonVal::JArr);
        }

        // 17c. Streaming POST with oversized prompt returns HTTP 400 context_kv_room BEFORE SSE headers
        {
            const std::string body =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":2048,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=1500\"}]}";
            const std::string resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(resp.find("HTTP/1.1 400") != std::string::npos);
            CHECK(resp.find("Content-Type: application/json") != std::string::npos);
            CHECK(resp.find("text/event-stream") == std::string::npos);
            CHECK(resp.find("context_kv_room") != std::string::npos);
        }

        // 17d. Concurrent Anthropic /v1/messages streaming: per-request ensure_message_start() isolation!
        {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::string resp_a, resp_b;
            std::thread ta([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":6,\"seed\":701,"
                    "\"thinking\":{\"type\":\"disabled\"},"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=64\"}]}";
                resp_a = http_exchange_loopback(port, make_http_post("/v1/messages", body));
            });
            std::thread tb([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":6,\"seed\":702,"
                    "\"thinking\":{\"type\":\"disabled\"},"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=200\"}]}";
                resp_b = http_exchange_loopback(port, make_http_post("/v1/messages", body));
            });
            while (ready.load() < 2) std::this_thread::yield();
            go.store(true);
            ta.join();
            tb.join();

            CHECK(resp_a.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp_b.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp_a.find("event: message_start") != std::string::npos);
            CHECK(resp_b.find("event: message_start") != std::string::npos);
            // Verify each Anthropic stream received its OWN input_tokens (64 vs 200), zero cross-talk!
            const size_t pos_a = resp_a.find("event: message_start");
            const size_t end_a = resp_a.find("\n\n", pos_a);
            const std::string ms_a = resp_a.substr(pos_a, end_a - pos_a);
            const size_t pos_b = resp_b.find("event: message_start");
            const size_t end_b = resp_b.find("\n\n", pos_b);
            const std::string ms_b = resp_b.substr(pos_b, end_b - pos_b);
            CHECK(ms_a.find("\"input_tokens\":64") != std::string::npos);
            CHECK(ms_b.find("\"input_tokens\":200") != std::string::npos);
        }

        // 17e. Half-closed SHUT_WR (SD_SEND) HTTP/1.1 client survives cleanly (no false 499!)
        {
            const std::string body_stream =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":4,\"seed\":705,"
                "\"enable_thinking\":false,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
            const std::string resp_s = http_exchange_loopback(
                port, make_http_post("/v1/chat/completions", body_stream), true);
            CHECK(resp_s.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp_s.find("[705:0]") != std::string::npos);
            CHECK(resp_s.find("[DONE]") != std::string::npos);

            const std::string body_nonstream =
                "{\"model\":\"mock-batch-model\",\"stream\":false,\"max_tokens\":4,\"seed\":706,"
                "\"enable_thinking\":false,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
            const std::string resp_ns = http_exchange_loopback(
                port, make_http_post("/v1/chat/completions", body_nonstream), true);
            CHECK(resp_ns.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp_ns.find("[706:0]") != std::string::npos);
        }

        srv.stop();
        srv_th.join();
        sched.stop();
    }

    // Part B: Queued SSE `: queued pos=K\n\n` heartbeats + HTTP 429 & 503 Retry-After headers
    {
        MockSoloRunner runner;
        runner.hold_gate.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots             = 1;
        cfg.max_queue_depth       = 1;
        cfg.heartbeat_interval_ms = 20;
        cfg.queue_timeout_ms      = 120;

        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-solo-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "mock_solo");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        // Holder occupies the single slot
        std::string holder_resp;
        std::thread holder([&]() {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":false,\"max_tokens\":2,\"seed\":710,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"hold\"}]}";
            holder_resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        while (!runner.entered_generate.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Q1 (streaming) queues at pos=1 and receives SSE `: queued pos=1\n\n` heartbeat!
        std::string q1_resp;
        std::thread q1([&]() {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":true,\"max_tokens\":2,\"seed\":711,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"queued_sse\"}]}";
            q1_resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        for (int i = 0; i < 200 && sched.telemetry_snapshot().queued_requests < 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == 1);

        // Q2 overflows max_queue_depth=1 -> immediate HTTP 429 Too Many Requests + Retry-After: 1
        {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":true,\"max_tokens\":2,\"seed\":712,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"overflow\"}]}";
            const std::string ovf_resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(ovf_resp.find("HTTP/1.1 429") != std::string::npos);
            CHECK(ovf_resp.find("Retry-After: 1") != std::string::npos);
            CHECK(ovf_resp.find("queue_full") != std::string::npos);
        }

        // Let Q1 receive at least one heartbeat and then time out, OR verify heartbeat + wait for Q1
        q1.join();
        CHECK(q1_resp.find("text/event-stream") != std::string::npos);
        CHECK(q1_resp.find(": queued pos=1\n\n") != std::string::npos);

        // Now send a non-streaming request Q3 while holder is STILL held -> expires with HTTP 503 + Retry-After!
        {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":false,\"max_tokens\":2,\"seed\":713,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"timeout_nonstream\"}]}";
            const std::string to_resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(to_resp.find("HTTP/1.1 503") != std::string::npos);
            CHECK(to_resp.find("Retry-After: 1") != std::string::npos);
            CHECK(to_resp.find("queue_timeout") != std::string::npos);
        }

        runner.hold_gate.store(false, std::memory_order_release);
        holder.join();
        CHECK(holder_resp.find("HTTP/1.1 200") != std::string::npos);

        srv.stop();
        srv_th.join();
        sched.stop();
    }
    std::printf("  [PASS] test_http_server_batch_loopback_integration\n");
}

// ============================================================================
// Test 18: Runner Exceptions in batch_admit_slot & submit_batch_step -> Clean 500
// ============================================================================
static void test_batch_runner_exceptions_return_500() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    // 18a. batch_admit_slot() throws std::runtime_error -> clean 500, no terminate, 0 leaks
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;
        runner.throw_next_admit.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        IngressSubmitOutcome r0, r1;
        std::thread t0([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(751, 6, "PROMPT_LEN=8");
            r0 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        std::thread t1([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(752, 6, "PROMPT_LEN=8");
            r1 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        t0.join();
        t1.join();

        const bool saw_admit_500 =
            (r0.http_status == 500 && r0.error_message.find("batch_admit_slot threw") != std::string::npos) ||
            (r1.http_status == 500 && r1.error_message.find("batch_admit_slot threw") != std::string::npos);
        CHECK(saw_admit_500);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 18b. submit_batch_step() throws std::runtime_error -> clean 500, no terminate, 0 leaks
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;
        runner.throw_next_step.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        IngressSubmitOutcome r0, r1;
        std::thread t0([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(753, 6, "PROMPT_LEN=8");
            r0 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        std::thread t1([&]() {
            ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
            RequestProgress p;
            GenerateRequest req = make_req(754, 6, "PROMPT_LEN=8");
            r1 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        t0.join();
        t1.join();

        const bool saw_step_500 =
            (r0.http_status == 500 && r0.error_message.find("submit_batch_step threw") != std::string::npos) ||
            (r1.http_status == 500 && r1.error_message.find("submit_batch_step threw") != std::string::npos);
        CHECK(saw_step_500);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }
    std::printf("  [PASS] test_batch_runner_exceptions_return_500\n");
}

// ============================================================================
// Test 19: 4-Page Pool Decode Growth -> Bounded Lease & Graceful "length" Finish
// ============================================================================
static void test_decode_kv_lease_growth_and_graceful_length() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 2048;
    caps.kv_page_tokens               = 512;
    caps.total_kv_pages               = 4;
    caps.recommended_b_tok            = 1024;
    caps.supports_batch_speculation   = true;

    MockBatchRunner runner(caps);
    runner.solo_step_ms  = 2;
    runner.batch_step_ms = 0;
    runner.emit_per_step = 4;

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    CHECK(KvFloorPolicy::parse("off", cfg.kv_floor));

    BatchScheduler sched(&runner, cfg);
    runner.prefill_hook_target = &sched;
    sched.start();

    std::string out_a, out_b;
    IngressSubmitOutcome res_a, res_b;
    std::atomic<int> a_pieces{0};
    std::atomic<bool> stop_watch{false};
    std::atomic<int> peak_kv_pages{0};

    std::thread watcher([&]() {
        while (!stop_watch.load(std::memory_order_acquire)) {
            const int used = sched.telemetry_snapshot().kv_pages_used;
            int prev = peak_kv_pages.load(std::memory_order_relaxed);
            while (used > prev && !peak_kv_pages.compare_exchange_weak(prev, used)) {}
            std::this_thread::yield();
        }
    });

    // Req A starts slightly earlier -> older admitted_us -> survives while newest Req B finishes "length"
    std::thread ta([&]() {
        RequestProgress p;
        GenerateRequest req = make_req(801, 700, "PROMPT_LEN=500");
        res_a = sched.execute_request(
            req, p,
            [&](const std::string& s) {
                out_a += s;
                a_pieces.fetch_add(1, std::memory_order_release);
                return true;
            },
            nullptr);
    });
    while (a_pieces.load(std::memory_order_acquire) < 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    std::thread tb([&]() {
        RequestProgress p;
        GenerateRequest req = make_req(802, 700, "PROMPT_LEN=500");
        res_b = sched.execute_request(
            req, p,
            [&](const std::string& s) { out_b += s; return true; },
            nullptr);
    });

    ta.join();
    tb.join();
    stop_watch.store(true, std::memory_order_release);
    watcher.join();

    CHECK(res_a.reject == IngressRejectKind::kNone && res_a.http_status == 200);
    CHECK(res_b.reject == IngressRejectKind::kNone && res_b.http_status == 200);
    // Older slot A survives and completes all 700 tokens; newer slot B finishes gracefully with "length" before overcommit!
    CHECK(out_a == expected_sequence(801, 700));
    CHECK(res_b.stats.finish_reason == "length");
    CHECK(res_b.stats.completion_tokens < 700);
    CHECK(peak_kv_pages.load() <= 4);
    CHECK(runner.admitted_count.load() == runner.released_count.load());
    CHECK(runner.active_runner_slots.load() == 0);

    sched.stop();
    std::printf("  [PASS] test_decode_kv_lease_growth_and_graceful_length (b_tok=%d, peak_pages=%d)\n",
                res_b.stats.completion_tokens, peak_kv_pages.load());
}

// ============================================================================
// Test 20: tokenize_for_batch() Failure on Batch Runner -> Immediate HTTP 400
// ============================================================================
static void test_tokenize_for_batch_failure_returns_400() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.max_slots_hardware           = 8;
    caps.context_pool_tokens          = 8192;
    caps.total_kv_pages               = 16;

    MockBatchRunner runner(caps);
    runner.fail_tokenize.store(true, std::memory_order_release);

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    runner.prefill_hook_target = &sched;
    sched.start();

    RequestProgress p;
    GenerateRequest req = make_req(810, 8, "PROMPT_LEN=16");
    auto out = sched.execute_request(req, p, nullptr, nullptr);
    CHECK(out.reject == IngressRejectKind::kContextKvRoom400);
    CHECK(out.http_status == 400);
    CHECK(out.error_code == "invalid_request_error");
    CHECK(out.error_message.find("mock tokenizer") != std::string::npos);
    CHECK(runner.admitted_count.load() == 0);
    CHECK(runner.solo_generate_calls.load() == 0);

    sched.stop();
    std::printf("  [PASS] test_tokenize_for_batch_failure_returns_400\n");
}

// ============================================================================
// Test 21: try_promote_solo() False -> 500 + Promotion Timing & utf8_carry Continuity
// ============================================================================
static void test_promotion_failure_500_and_timing_utf8_carry() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    // 21a. try_promote_solo() returning false after early "promoted" exit -> HTTP 500 (never truncated 200!)
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 12;
        runner.batch_step_ms = 2;
        runner.fail_try_promote.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> t1_pieces{0};
        IngressSubmitOutcome res1, res2;
        std::thread t1([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(815, 12, "PROMPT_LEN=8");
            res1 = sched.execute_request(
                req, p,
                [&](const std::string&) { t1_pieces.fetch_add(1, std::memory_order_release); return true; },
                nullptr);
        });
        while (t1_pieces.load(std::memory_order_acquire) < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread t2([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(816, 4, "PROMPT_LEN=8");
            res2 = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });

        t1.join();
        t2.join();
        CHECK(res1.reject == IngressRejectKind::kInternalError500);
        CHECK(res1.http_status == 500);
        CHECK(res2.http_status == 200);
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 21b. Successful promotion carries solo_prefill_ms, solo_decode_ms, and utf8_carry seamlessly!
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms            = 10;
        runner.batch_step_ms           = 2;
        runner.handoff_solo_prefill_ms = 12.5;
        runner.handoff_solo_decode_ms  = 3.5;
        runner.handoff_utf8_carry      = "<CARRY>";

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::atomic<int> t1_pieces{0};
        std::string out1, out2;
        IngressSubmitOutcome res1, res2;
        std::thread t1([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(817, 10, "PROMPT_LEN=8");
            res1 = sched.execute_request(
                req, p,
                [&](const std::string& s) {
                    out1 += s;
                    t1_pieces.fetch_add(1, std::memory_order_release);
                    return true;
                },
                nullptr);
        });
        while (t1_pieces.load(std::memory_order_acquire) < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread t2([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(818, 4, "PROMPT_LEN=8");
            res2 = sched.execute_request(
                req, p,
                [&](const std::string& s) { out2 += s; return true; },
                nullptr);
        });

        t1.join();
        t2.join();
        CHECK(res1.http_status == 200);
        CHECK(res2.http_status == 200);
        CHECK(res1.stats.prefill_ms >= 12.5);
        CHECK(res1.stats.decode_ms >= 3.5);
        CHECK(out1.find("<CARRY>") != std::string::npos);
        CHECK(out2 == expected_sequence(818, 4));
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }
    std::printf("  [PASS] test_promotion_failure_500_and_timing_utf8_carry\n");
}

// ============================================================================
// Test 22: Batch Stop-String Match (`progress.stop_matched`) -> Clean HTTP 200 "stop"
// ============================================================================
static void test_batch_stop_string_clean_finish() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    MockBatchRunner runner(caps);
    runner.solo_step_ms  = 5;
    runner.batch_step_ms = 2;
    // Hold solo gate until the sibling arrives and triggers promotion so both requests
    // deterministically execute in BATCH mode (and call batch_admit_slot()).
    runner.gate_solo.store(true, std::memory_order_release);

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    runner.prefill_hook_target = &sched;
    sched.start();

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> stop_seen{0};
    IngressSubmitOutcome res_stop, res_sib;
    std::string out_sib;

    std::thread t_stop([&]() {
        ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
        RequestProgress p;
        GenerateRequest req = make_req(821, 40, "PROMPT_LEN=8");
        req.has_temperature = true;
        req.has_top_p       = true;
        req.stop.push_back("[821:2]");
        res_stop = sched.execute_request(
            req, p,
            [&](const std::string&) {
                if (stop_seen.fetch_add(1) >= 2) {
                    p.stop_matched.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            },
            nullptr);
    });
    std::thread t_sib([&]() {
        ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
        RequestProgress p;
        GenerateRequest req = make_req(822, 10, "PROMPT_LEN=8");
        req.has_temperature = true;
        req.has_top_p       = true;
        res_sib = sched.execute_request(
            req, p,
            [&](const std::string& s) { out_sib += s; return true; },
            nullptr);
    });
    while (ready.load() < 2) std::this_thread::yield();
    go.store(true);
    t_stop.join();
    t_sib.join();

    CHECK(res_stop.reject == IngressRejectKind::kNone);
    CHECK(res_stop.http_status == 200);
    CHECK(res_stop.stats.finish_reason == "stop");
    CHECK(res_sib.reject == IngressRejectKind::kNone);
    CHECK(res_sib.http_status == 200);
    CHECK(out_sib == expected_sequence(822, 10));
    CHECK(runner.last_init_has_temperature && runner.last_init_has_top_p);
    CHECK(runner.admitted_count.load() == runner.released_count.load());
    CHECK(runner.active_runner_slots.load() == 0);

    sched.stop();
    std::printf("  [PASS] test_batch_stop_string_clean_finish\n");
}

// ============================================================================
// Test 23: evaluate_admission prompt==pool Reject + Non-Reading Peer stop() + /health Under Load
// ============================================================================
static void test_prompt_eq_pool_and_stalled_peer_shutdown() {
    // 23a. evaluate_admission rejects prompt_tokens == pool_tokens (must leave >=1 gen token room)
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.max_slots_hardware           = 8;
        caps.context_pool_tokens          = 2048;
        caps.kv_page_tokens               = 512;
        caps.total_kv_pages               = 4;

        BatchSchedulerConfig cfg;
        CHECK(KvFloorPolicy::parse("off", cfg.kv_floor));

        auto rep_eq = BatchScheduler::evaluate_admission(caps, cfg, 2048, 16, 1);
        CHECK(!rep_eq.admitted);
        CHECK(rep_eq.http_status == 400);
        CHECK(rep_eq.error_code == "context_kv_room");

        auto rep_ok = BatchScheduler::evaluate_admission(caps, cfg, 2047, 16, 1);
        CHECK(rep_ok.admitted);
        CHECK(rep_ok.http_status == 200);
    }

    // 23b & 23c. Live OptcHttpServer: /health succeeds under load & stop() does NOT hang on non-reading streaming peer
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 5;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-batch-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        // Open a non-reading streaming peer socket (sends request, intentionally never calls recv!)
        optc_sock_t stalled_cs = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(stalled_cs != INVALID_SOCKET);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port   = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        CHECK(connect(stalled_cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        const std::string body =
            "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":400,\"seed\":830,"
            "\"enable_thinking\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
        const std::string raw = make_http_post("/v1/chat/completions", body);
        size_t sent = 0;
        while (sent < raw.size()) {
            int n = send(stalled_cs, raw.data() + sent, static_cast<int>(raw.size() - sent), 0);
            CHECK(n > 0);
            sent += static_cast<size_t>(n);
        }

        // Wait briefly for stalled request to begin streaming, then verify /health stays 200 OK under load
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const std::string health_resp = http_exchange_loopback(
            port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        CHECK(health_resp.find("HTTP/1.1 200") != std::string::npos);

        // Shut down server BEFORE stopping scheduler while stalled_cs is STILL open and non-reading -> MUST exit promptly!
        const auto t0 = std::chrono::steady_clock::now();
        srv.stop();
        srv_th.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(elapsed_ms < 5000);
        optc_close_sock(stalled_cs);
        sched.stop();
    }
    std::printf("  [PASS] test_prompt_eq_pool_and_stalled_peer_shutdown\n");
}

// ============================================================================
// Test 24: Live OptcHttpServer + BatchScheduler Loopback `req.stop` (SOLO + BATCH)
//          & Solo Non-KV `std::invalid_argument` -> `"invalid_request_error"`
// ============================================================================
static void test_http_loopback_stop_sequences_and_bad_request_code() {
    // 24a. SOLO runner: streaming + non-streaming req.stop & non-KV bad_request classification
    {
        MockSoloRunner runner;
        runner.tokens_to_emit = 8;
        BatchScheduler sched(&runner);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-solo-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "mock_solo");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        // SOLO streaming with stop sequence "[901:2]" -> HTTP 200, stripped stop, finish_reason=="stop", [DONE]
        {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":true,\"max_tokens\":8,\"seed\":901,"
                "\"enable_thinking\":false,\"stop\":[\"[901:2]\"],"
                "\"messages\":[{\"role\":\"user\",\"content\":\"solo stop stream\"}]}";
            const std::string resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(resp.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp.find("[901:0]") != std::string::npos);
            CHECK(resp.find("[901:1]") != std::string::npos);
            CHECK(resp.find("[901:2]") == std::string::npos);
            CHECK(resp.find("[901:3]") == std::string::npos);
            CHECK(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);
            CHECK(resp.find("data: [DONE]") != std::string::npos);
        }

        // SOLO non-streaming with stop sequence "[902:2]" -> HTTP 200, stripped stop, finish_reason=="stop"
        {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":false,\"max_tokens\":8,\"seed\":902,"
                "\"enable_thinking\":false,\"stop\":[\"[902:2]\"],"
                "\"messages\":[{\"role\":\"user\",\"content\":\"solo stop nonstream\"}]}";
            const std::string resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(resp.find("HTTP/1.1 200") != std::string::npos);
            CHECK(resp.find("[902:0]") != std::string::npos);
            CHECK(resp.find("[902:1]") != std::string::npos);
            CHECK(resp.find("[902:2]") == std::string::npos);
            CHECK(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);
        }

        // SOLO non-KV std::invalid_argument("bad temperature") -> 400 "invalid_request_error" (NOT "context_kv_room")
        {
            const std::string body =
                "{\"model\":\"mock-solo-model\",\"stream\":false,\"max_tokens\":4,\"seed\":903,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"BAD_TEMP request\"}]}";
            const std::string resp = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            CHECK(resp.find("HTTP/1.1 400") != std::string::npos);
            CHECK(resp.find("invalid_request_error") != std::string::npos);
            CHECK(resp.find("context_kv_room") == std::string::npos);
        }

        srv.stop();
        srv_th.join();
        sched.stop();
    }

    // 24b. BATCH runner: concurrent streaming + non-streaming req.stop
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-batch-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        // Concurrent BATCH streaming: Req A stops on "[905:2]", Req B runs all 6 tokens
        {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::string ra, rb;
            std::thread ta([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":12,\"seed\":905,"
                    "\"enable_thinking\":false,\"stop\":[\"[905:2]\"],"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
                ra = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            });
            std::thread tb([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":6,\"seed\":906,"
                    "\"enable_thinking\":false,"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
                rb = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            });
            while (ready.load() < 2) std::this_thread::yield();
            go.store(true);
            ta.join();
            tb.join();

            CHECK(ra.find("HTTP/1.1 200") != std::string::npos);
            CHECK(ra.find("[905:0]") != std::string::npos);
            CHECK(ra.find("[905:1]") != std::string::npos);
            CHECK(ra.find("[905:2]") == std::string::npos);
            CHECK(ra.find("\"finish_reason\":\"stop\"") != std::string::npos);
            CHECK(ra.find("data: [DONE]") != std::string::npos);
            CHECK(rb.find("HTTP/1.1 200") != std::string::npos);
            CHECK(rb.find("[906:5]") != std::string::npos);
            CHECK(rb.find("data: [DONE]") != std::string::npos);
        }

        // Concurrent BATCH non-streaming: Req A stops on "[907:2]", Req B runs all 6 tokens
        {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::string ra, rb;
            std::thread ta([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":false,\"max_tokens\":12,\"seed\":907,"
                    "\"enable_thinking\":false,\"stop\":[\"[907:2]\"],"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
                ra = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            });
            std::thread tb([&]() {
                ready.fetch_add(1); while (!go.load()) std::this_thread::yield();
                const std::string body =
                    "{\"model\":\"mock-batch-model\",\"stream\":false,\"max_tokens\":6,\"seed\":908,"
                    "\"enable_thinking\":false,"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=16\"}]}";
                rb = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
            });
            while (ready.load() < 2) std::this_thread::yield();
            go.store(true);
            ta.join();
            tb.join();

            CHECK(ra.find("HTTP/1.1 200") != std::string::npos);
            CHECK(ra.find("[907:0]") != std::string::npos);
            CHECK(ra.find("[907:1]") != std::string::npos);
            CHECK(ra.find("[907:2]") == std::string::npos);
            CHECK(ra.find("\"finish_reason\":\"stop\"") != std::string::npos);
            CHECK(rb.find("HTTP/1.1 200") != std::string::npos);
            CHECK(rb.find("[908:5]") != std::string::npos);
        }

        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);

        srv.stop();
        srv_th.join();
        sched.stop();
    }
    std::printf("  [PASS] test_http_loopback_stop_sequences_and_bad_request_code\n");
}

static std::string extract_sse_content(const std::string& resp) {
    const std::string body = http_extract_body(resp);
    std::string out;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) nl = body.size();
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            const std::string payload = line.substr(6);
            if (payload != "[DONE]") {
                JsonVal root;
                size_t jpos = 0;
                if (parse_json_value(payload, jpos, root, 0) && root.kind == JsonVal::JObj) {
                    const JsonVal* choices = root.get("choices");
                    if (choices && choices->kind == JsonVal::JArr && !choices->arr.empty()) {
                        const JsonVal* delta = choices->arr[0].get("delta");
                        if (delta && delta->kind == JsonVal::JObj) {
                            const JsonVal* content = delta->get("content");
                            if (content && content->kind == JsonVal::JStr) {
                                out += content->str;
                            }
                        }
                    }
                }
            }
        }
        pos = nl + 1;
    }
    return out;
}

// ============================================================================
// Test 25: `sl.cur_pos` Regression (2-Chunk Prefill `0 -> 512 -> P`, Decode `P`, `P + 1`)
// ============================================================================
static void test_cur_pos_regression() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.kv_page_tokens               = 512;
    caps.total_kv_pages               = 128;
    caps.recommended_b_tok            = 512;

    MockBatchRunner runner(caps);
    runner.record_ops = true;
    runner.gate_solo.store(true, std::memory_order_release);

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    runner.prefill_hook_target = &sched;
    sched.start();

    // Hold a 1-token SOLO gate so Req A and Req B enter BATCH together with zero active decode slots.
    IngressSubmitOutcome res_gate;
    std::thread t_gate([&]() {
        RequestProgress p;
        GenerateRequest req = make_req(949, 1, "PROMPT_LEN=8");
        res_gate = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
    });
    while (!runner.solo_entered.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    constexpr int32_t kPromptP = 700;
    constexpr int kGenN = 5;
    std::string out_a, out_b;
    IngressSubmitOutcome res_a, res_b;
    std::thread ta([&]() {
        RequestProgress p;
        GenerateRequest req = make_req(950, kGenN, "PROMPT_LEN=700");
        res_a = sched.execute_request(
            req, p, [&](const std::string& s) { out_a += s; return true; }, nullptr);
    });
    for (int i = 0; i < 200 && sched.telemetry_snapshot().queued_requests < 1; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.telemetry_snapshot().queued_requests == 1);

    std::thread tb([&]() {
        RequestProgress p;
        GenerateRequest req = make_req(951, kGenN, "PROMPT_LEN=700");
        res_b = sched.execute_request(
            req, p, [&](const std::string& s) { out_b += s; return true; }, nullptr);
    });
    for (int i = 0; i < 200 && sched.telemetry_snapshot().queued_requests < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(sched.telemetry_snapshot().queued_requests == 2);

    runner.gate_solo.store(false, std::memory_order_release);
    t_gate.join();
    ta.join();
    tb.join();

    CHECK(res_gate.http_status == 200);
    CHECK(res_a.http_status == 200 && out_a == expected_sequence(950, kGenN));
    CHECK(res_b.http_status == 200 && out_b == expected_sequence(951, kGenN));

    const auto ops = runner.snapshot_recorded_ops();
    std::vector<MockBatchRunner::RecordedOp> a_prefills, a_decodes, b_decodes;
    for (const auto& op : ops) {
        if (op.tag == 950) {
            if (op.is_prefill) a_prefills.push_back(op);
            else               a_decodes.push_back(op);
        } else if (op.tag == 951 && !op.is_prefill) {
            b_decodes.push_back(op);
        }
    }

    // Exact 2-chunk prefill: 0 -> 512 -> 700
    CHECK(a_prefills.size() == 2);
    CHECK(a_prefills[0].start_pos == 0 && a_prefills[0].n_tokens == 512 &&
          !a_prefills[0].emit_logits && a_prefills[0].new_pos == 512);
    CHECK(a_prefills[1].start_pos == 512 && a_prefills[1].n_tokens == (kPromptP - 512) &&
          a_prefills[1].emit_logits && a_prefills[1].new_pos == kPromptP);

    // Exact decode start_pos progression: P, P+1, P+2, P+3 (never P+1 on decode step 1!)
    CHECK(a_decodes.size() == static_cast<size_t>(kGenN - 1));
    CHECK(a_decodes[0].start_pos == kPromptP && a_decodes[0].new_pos == kPromptP + 1);
    CHECK(a_decodes[1].start_pos == kPromptP + 1 && a_decodes[1].new_pos == kPromptP + 2);
    CHECK(a_decodes[2].start_pos == kPromptP + 2 && a_decodes[2].new_pos == kPromptP + 3);
    CHECK(a_decodes[3].start_pos == kPromptP + 3 && a_decodes[3].new_pos == kPromptP + 4);

    CHECK(b_decodes.size() == static_cast<size_t>(kGenN - 1));
    CHECK(b_decodes[0].start_pos == kPromptP);
    CHECK(b_decodes[1].start_pos == kPromptP + 1);

    CHECK(runner.spec_cap_violations.load() == 0);
    CHECK(runner.admitted_count.load() == runner.released_count.load());
    CHECK(runner.active_runner_slots.load() == 0);
    sched.stop();
    std::printf("  [PASS] test_cur_pos_regression\n");
}

// ============================================================================
// Test 26: `BatchCapabilities::max_context_per_slot` Clamp (200 "length", 0 OOB)
// ============================================================================
static void test_max_context_per_slot_clamp() {
    // 26a. Direct batch admission with max_tokens=8192, max_context_per_slot=64, prompt=50 -> 14 tokens, HTTP 200 "length"
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = false;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 4096;
        caps.kv_page_tokens               = 512;
        caps.total_kv_pages               = 8;
        caps.recommended_b_tok            = 512;
        caps.max_context_per_slot         = 64;

        MockBatchRunner runner(caps);
        runner.record_ops = true;
        runner.gate_solo.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        IngressSubmitOutcome res_gate;
        std::thread t_gate([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(960, 1, "PROMPT_LEN=8");
            res_gate = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        while (!runner.solo_entered.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        std::string out_a, out_b;
        IngressSubmitOutcome res_a, res_b;
        std::thread ta([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(961, 8192, "PROMPT_LEN=50");
            res_a = sched.execute_request(
                req, p, [&](const std::string& s) { out_a += s; return true; }, nullptr);
        });
        std::thread tb([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(962, 8192, "PROMPT_LEN=50");
            res_b = sched.execute_request(
                req, p, [&](const std::string& s) { out_b += s; return true; }, nullptr);
        });
        for (int i = 0; i < 200 && sched.telemetry_snapshot().queued_requests < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == 2);

        runner.gate_solo.store(false, std::memory_order_release);
        t_gate.join();
        ta.join();
        tb.join();

        CHECK(res_gate.http_status == 200);
        CHECK(res_a.reject == IngressRejectKind::kNone && res_a.http_status == 200);
        CHECK(res_a.stats.finish_reason == "length");
        CHECK(res_a.stats.completion_tokens == 14);
        CHECK(out_a == expected_sequence(961, 14));

        CHECK(res_b.reject == IngressRejectKind::kNone && res_b.http_status == 200);
        CHECK(res_b.stats.finish_reason == "length");
        CHECK(res_b.stats.completion_tokens == 14);
        CHECK(out_b == expected_sequence(962, 14));

        CHECK(runner.oob_op_violations.load() == 0);
        const auto ops = runner.snapshot_recorded_ops();
        CHECK(!ops.empty());
        for (const auto& op : ops) {
            CHECK(op.start_pos >= 0 && (op.start_pos + op.n_tokens) <= 64);
        }
        auto rep_eq_slot = BatchScheduler::evaluate_admission(caps, cfg, 64, 16, 1);
        CHECK(!rep_eq_slot.admitted && rep_eq_slot.http_status == 400 && rep_eq_slot.error_code == "context_kv_room");
        auto rep_ok_slot = BatchScheduler::evaluate_admission(caps, cfg, 50, 8192, 1);
        CHECK(rep_ok_slot.admitted && rep_ok_slot.http_status == 200);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 26b. SOLO -> BATCH promotion when already at/above max_context_per_slot finishes cleanly with "length" & 0 OOB ops
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 4096;
        caps.kv_page_tokens               = 512;
        caps.total_kv_pages               = 8;
        caps.recommended_b_tok            = 512;
        caps.max_context_per_slot         = 64;

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 4;
        runner.batch_step_ms = 1;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::string out1, out2;
        IngressSubmitOutcome res1, res2;
        std::thread t1([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(963, 8192, "PROMPT_LEN=50");
            res1 = sched.execute_request(
                req, p, [&](const std::string& s) { out1 += s; return true; }, nullptr);
        });
        // Wait until Req 1 has emitted >= 14 solo tokens so committed_pos >= max_context_per_slot (64) upon promotion!
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 14; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 14);

        std::thread t2([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(964, 8192, "PROMPT_LEN=50");
            res2 = sched.execute_request(
                req, p, [&](const std::string& s) { out2 += s; return true; }, nullptr);
        });
        t1.join();
        t2.join();

        CHECK(res1.reject == IngressRejectKind::kNone && res1.http_status == 200);
        CHECK(res1.stats.finish_reason == "length");
        CHECK(res2.reject == IngressRejectKind::kNone && res2.http_status == 200);
        CHECK(res2.stats.finish_reason == "length");
        CHECK(res2.stats.completion_tokens == 14);
        CHECK(out2 == expected_sequence(964, 14));
        CHECK(runner.promote_handoffs.load() == 1);
        CHECK(runner.oob_op_violations.load() == 0);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }
    std::printf("  [PASS] test_max_context_per_slot_clamp\n");
}

// ============================================================================
// Test 27: `SoloPromoteHandoff::pending_stop_text` Lossless Handoff & Cross-Boundary Stop
// ============================================================================
static void test_solo_promote_pending_stop_text() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;

    // 27a. 16-char non-matching stop string: ALL 15 held bytes (" HelloY strengt") appear seamlessly with zero deletion
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms              = 15;
        runner.batch_step_ms             = 2;
        runner.handoff_pending_stop_text = " HelloY strengt";

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-batch-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        std::string resp1, resp2;
        std::thread t1([&]() {
            const std::string body =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":14,\"seed\":927,"
                "\"enable_thinking\":false,\"stop\":[\"__NEVER_MATCH_16\"],"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=8\"}]}";
            resp1 = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 2);

        std::thread t2([&]() {
            const std::string body =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":4,\"seed\":928,"
                "\"enable_thinking\":false,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=8\"}]}";
            resp2 = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        t1.join();
        t2.join();

        CHECK(resp1.find("HTTP/1.1 200") != std::string::npos);
        CHECK(resp1.find("data: [DONE]") != std::string::npos);
        CHECK(resp2.find("HTTP/1.1 200") != std::string::npos);
        CHECK(runner.promote_handoffs.load() == 1);

        const std::string content1 = extract_sse_content(resp1);
        const std::string content2 = extract_sse_content(resp2);
        const size_t pos = content1.find(" HelloY strengt");
        CHECK(pos != std::string::npos);
        std::string without_pending = content1;
        without_pending.erase(pos, std::strlen(" HelloY strengt"));
        CHECK(without_pending == expected_sequence(927, 14));
        CHECK(content2 == expected_sequence(928, 4));
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);

        srv.stop();
        srv_th.join();
        sched.stop();
    }

    // 27b. Stop match spanning `pending_stop_text` ("KEEP_BEFORE_BOUNDARY_") + first batch token ("[929:k]") -> exact clean "stop" trim!
    {
        MockBatchRunner runner(caps);
        runner.solo_step_ms              = 15;
        runner.batch_step_ms             = 2;
        runner.handoff_pending_stop_text = "KEEP_BEFORE_BOUNDARY_";

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        OptcHttpServer srv(
            "mock-batch-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        std::string resp1, resp2;
        std::thread t1([&]() {
            const std::string body =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":14,\"seed\":929,"
                "\"enable_thinking\":false,\"stop\":[\"BOUNDARY_[929:\"],"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=8\"}]}";
            resp1 = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 2);

        std::thread t2([&]() {
            const std::string body =
                "{\"model\":\"mock-batch-model\",\"stream\":true,\"max_tokens\":4,\"seed\":930,"
                "\"enable_thinking\":false,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"PROMPT_LEN=8\"}]}";
            resp2 = http_exchange_loopback(port, make_http_post("/v1/chat/completions", body));
        });
        t1.join();
        t2.join();

        CHECK(resp1.find("HTTP/1.1 200") != std::string::npos);
        CHECK(resp1.find("\"finish_reason\":\"stop\"") != std::string::npos);
        CHECK(resp1.find("data: [DONE]") != std::string::npos);
        CHECK(runner.promote_handoffs.load() == 1);

        const std::string content1 = extract_sse_content(resp1);
        const std::string content2 = extract_sse_content(resp2);
        const std::string keep_suffix = "KEEP_BEFORE_";
        CHECK(content1.size() >= keep_suffix.size());
        CHECK(content1.compare(content1.size() - keep_suffix.size(), keep_suffix.size(), keep_suffix) == 0);
        CHECK(content1.find("BOUNDARY_") == std::string::npos);
        CHECK(content1.find("[929:0]") != std::string::npos);
        CHECK(content1.find("[929:1]") != std::string::npos);
        CHECK(content2 == expected_sequence(930, 4));
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);

        srv.stop();
        srv_th.join();
        sched.stop();
    }
    std::printf("  [PASS] test_solo_promote_pending_stop_text\n");
}

// ============================================================================
// Test 28: 512-Boundary Prefill Alignment Under Active Decode (Shared vs Separate Budget)
// ============================================================================
static void test_512_boundary_prefill_alignment_under_active_decode() {
    // 28a. separate_decode_prefill_budget=false (shared budget_rem=511): 5 steps landing cleanly on 512 & 1024
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = true;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.kv_page_tokens                 = 512;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.separate_decode_prefill_budget = false;

        MockBatchRunner runner(caps);
        runner.record_ops    = true;
        runner.solo_step_ms  = 12;
        runner.batch_step_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::string out_dec, out_pf;
        IngressSubmitOutcome res_dec, res_pf;

        // Req 1: active decoding slot (`n_dec = 1`), promoted from SOLO so it decodes on every prefill step of Req 2
        std::thread t_dec([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(981, 40, "PROMPT_LEN=16");
            res_dec = sched.execute_request(
                req, p, [&](const std::string& s) { out_dec += s; return true; }, nullptr);
        });
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 2);

        // Req 2: 1,271-token prefill arriving while Req 1 is actively decoding (`budget_rem = 512 - 1 = 511`)
        std::thread t_pf([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(982, 4, "PROMPT_LEN=1271");
            res_pf = sched.execute_request(
                req, p, [&](const std::string& s) { out_pf += s; return true; }, nullptr);
        });

        t_dec.join();
        t_pf.join();

        CHECK(res_dec.http_status == 200 && out_dec == expected_sequence(981, 40));
        CHECK(res_pf.http_status == 200 && out_pf == expected_sequence(982, 4));
        CHECK(runner.promote_handoffs.load() == 1);

        const auto ops = runner.snapshot_recorded_ops();
        std::vector<MockBatchRunner::RecordedOp> pf_ops;
        for (const auto& op : ops) {
            if (op.tag == 982 && op.is_prefill) {
                pf_ops.push_back(op);
            }
        }

        // Exact aligned prefill progression under n_dec=1 (shared budget_rem=511):
        //   [0..510] -> [511..511] (new_pos==512!) -> [512..1022] -> [1023..1023] (new_pos==1024!) -> [1024..1270] (emit!)
        CHECK(pf_ops.size() == 5);
        CHECK(pf_ops[0].start_pos == 0    && pf_ops[0].n_tokens == 511 && pf_ops[0].new_pos == 511  && !pf_ops[0].emit_logits && pf_ops[0].plan_dec_ops == 1);
        CHECK(pf_ops[1].start_pos == 511  && pf_ops[1].n_tokens == 1   && pf_ops[1].new_pos == 512  && !pf_ops[1].emit_logits && pf_ops[1].plan_dec_ops == 1);
        CHECK(pf_ops[2].start_pos == 512  && pf_ops[2].n_tokens == 511 && pf_ops[2].new_pos == 1023 && !pf_ops[2].emit_logits && pf_ops[2].plan_dec_ops == 1);
        CHECK(pf_ops[3].start_pos == 1023 && pf_ops[3].n_tokens == 1   && pf_ops[3].new_pos == 1024 && !pf_ops[3].emit_logits && pf_ops[3].plan_dec_ops == 1);
        CHECK(pf_ops[4].start_pos == 1024 && pf_ops[4].n_tokens == 247 && pf_ops[4].new_pos == 1271 &&  pf_ops[4].emit_logits && pf_ops[4].plan_dec_ops == 1);

        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }

    // 28b. separate_decode_prefill_budget=true (independent b_tok=512): exact 3 steps (512, 512, 247) while sibling decodes!
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = true;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.kv_page_tokens                 = 512;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.separate_decode_prefill_budget = true;

        MockBatchRunner runner(caps);
        runner.record_ops    = true;
        runner.solo_step_ms  = 12;
        runner.batch_step_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        std::string out_dec, out_pf;
        IngressSubmitOutcome res_dec, res_pf;

        std::thread t_dec([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(983, 40, "PROMPT_LEN=16");
            res_dec = sched.execute_request(
                req, p, [&](const std::string& s) { out_dec += s; return true; }, nullptr);
        });
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 2);

        std::thread t_pf([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(984, 4, "PROMPT_LEN=1271");
            res_pf = sched.execute_request(
                req, p, [&](const std::string& s) { out_pf += s; return true; }, nullptr);
        });

        t_dec.join();
        t_pf.join();

        CHECK(res_dec.http_status == 200 && out_dec == expected_sequence(983, 40));
        CHECK(res_pf.http_status == 200 && out_pf == expected_sequence(984, 4));
        CHECK(runner.promote_handoffs.load() == 1);

        const auto ops = runner.snapshot_recorded_ops();
        std::vector<MockBatchRunner::RecordedOp> pf_ops;
        for (const auto& op : ops) {
            if (op.tag == 984 && op.is_prefill) {
                pf_ops.push_back(op);
            }
        }

        // Exact 3-step prefill progression under n_dec=1 (independent prefill_budget_rem=512):
        //   [0..511] (new_pos==512!) -> [512..1023] (new_pos==1024!) -> [1024..1270] (emit!)
        CHECK(pf_ops.size() == 3);
        CHECK(pf_ops[0].start_pos == 0    && pf_ops[0].n_tokens == 512 && pf_ops[0].new_pos == 512  && !pf_ops[0].emit_logits && pf_ops[0].plan_dec_ops == 1);
        CHECK(pf_ops[1].start_pos == 512  && pf_ops[1].n_tokens == 512 && pf_ops[1].new_pos == 1024 && !pf_ops[1].emit_logits && pf_ops[1].plan_dec_ops == 1);
        CHECK(pf_ops[2].start_pos == 1024 && pf_ops[2].n_tokens == 247 && pf_ops[2].new_pos == 1271 &&  pf_ops[2].emit_logits && pf_ops[2].plan_dec_ops == 1);

        CHECK(runner.bucket_violations.load() == 0);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    }
    std::printf("  [PASS] test_512_boundary_prefill_alignment_under_active_decode\n");
}

// ============================================================================
// Test 29: Batch Stop-Match Metadata (`completion_tokens == stop_tok`, `finish_reason == "stop"`)
// ============================================================================
static void test_batch_stop_match_metadata() {
    auto run_batch_stop_case = [](uint64_t gate_tag, uint64_t target_tag, uint64_t sib_tag,
                                  int target_max_tokens, int stop_tok,
                                  int wait_emitted_on_first, bool wait_released_on_first) {
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = false;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;

        MockBatchRunner runner(caps);
        runner.watch_tag        = static_cast<uint32_t>(target_tag);
        runner.disable_mock_eos = true; // Ensure GPU hits max_gen ("length"), not synthetic EOS!
        runner.gate_solo.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        IngressSubmitOutcome res_gate;
        std::thread t_gate([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(gate_tag, 1, "PROMPT_LEN=8");
            res_gate = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        while (!runner.solo_entered.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        IngressSubmitOutcome res_target, res_sib;
        std::string out_sib;
        const int sib_len = (std::max)(target_max_tokens + 4, 12);
        std::thread t_target([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(target_tag, target_max_tokens, "PROMPT_LEN=8");
            int seen = 0;
            res_target = sched.execute_request(
                req, p,
                [&](const std::string&) {
                    ++seen;
                    if (seen == 1) {
                        for (int i = 0; i < 2000; ++i) {
                            const bool emitted_ok = (wait_emitted_on_first <= 0) ||
                                (runner.watch_tag_emitted.load(std::memory_order_acquire) >= wait_emitted_on_first);
                            const bool released_ok = !wait_released_on_first ||
                                runner.watch_tag_released.load(std::memory_order_acquire);
                            if (emitted_ok && released_ok) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    }
                    if (seen == stop_tok) {
                        p.stop_matched.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                },
                nullptr);
        });
        std::thread t_sib([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(sib_tag, sib_len, "PROMPT_LEN=8");
            res_sib = sched.execute_request(
                req, p, [&](const std::string& s) { out_sib += s; return true; }, nullptr);
        });
        for (int i = 0; i < 400 && sched.telemetry_snapshot().queued_requests < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == 2);

        runner.gate_solo.store(false, std::memory_order_release);
        t_gate.join();
        t_target.join();
        t_sib.join();

        CHECK(res_gate.http_status == 200);
        if (wait_emitted_on_first > 0) {
            CHECK(runner.watch_tag_emitted.load(std::memory_order_acquire) >= wait_emitted_on_first);
        }
        if (wait_released_on_first) {
            CHECK(runner.watch_tag_released.load(std::memory_order_acquire));
        }
        CHECK(res_target.reject == IngressRejectKind::kNone);
        CHECK(res_target.http_status == 200);
        CHECK(res_target.stats.finish_reason == "stop");
        CHECK(res_target.stats.completion_tokens == stop_tok);
        CHECK(res_sib.reject == IngressRejectKind::kNone && res_sib.http_status == 200);
        CHECK(out_sib == expected_sequence(static_cast<uint32_t>(sib_tag), sib_len));
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        sched.stop();
    };

    // 29a. GPU overshoots 5 tokens past stop_tok (stop_tok=3, GPU emits >=8 before worker pops token 3)
    run_batch_stop_case(990, 991, 992, /*target_max_tokens=*/20, /*stop_tok=*/3,
                        /*wait_emitted_on_first=*/8, /*wait_released_on_first=*/false);

    // 29b. max_tokens == stop_tok (stop_tok=3, max_tokens=3 -> must report "stop", not "length")
    run_batch_stop_case(993, 994, 995, /*target_max_tokens=*/3, /*stop_tok=*/3,
                        /*wait_emitted_on_first=*/0, /*wait_released_on_first=*/false);

    // 29c. max_tokens == stop_tok + 2 (GPU hits max_gen=5, writes "length" & releases slot before worker drains ring!)
    run_batch_stop_case(996, 997, 998, /*target_max_tokens=*/5, /*stop_tok=*/3,
                        /*wait_emitted_on_first=*/5, /*wait_released_on_first=*/true);

    std::printf("  [PASS] test_batch_stop_match_metadata\n");
}

// ============================================================================
// Test 30: Long-Context Solo-Only Fallback (`pool_tokens < p_tok < max_context_per_slot`)
// ============================================================================
static void test_solo_only_long_context_fallback() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 8;
    caps.max_context_per_slot         = 524288;
    caps.context_pool_tokens          = 16384;
    caps.kv_page_tokens               = 512;
    caps.total_kv_pages               = 32;

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    CHECK(KvFloorPolicy::parse("1024", cfg.kv_floor));

    // 30a. Direct `evaluate_admission` checks
    {
        auto rep_batch = BatchScheduler::evaluate_admission(caps, cfg, 4096, 2048, 1);
        CHECK(rep_batch.admitted && !rep_batch.solo_only);
        CHECK(rep_batch.http_status == 200);

        // Prompt exceeds shared batch pool (20000 > 16384) but fits max_context_per_slot (524288) -> solo_only!
        auto rep_solo = BatchScheduler::evaluate_admission(caps, cfg, 20000, 1024, 1);
        CHECK(rep_solo.admitted && rep_solo.solo_only);
        CHECK(rep_solo.http_status == 200);
        CHECK(rep_solo.to_json().find("\"solo_only\":true") != std::string::npos);

        // Prompt >= max_context_per_slot -> still rejected with 400!
        auto rep_oob = BatchScheduler::evaluate_admission(caps, cfg, 524288, 64, 1);
        CHECK(!rep_oob.admitted && !rep_oob.solo_only);
        CHECK(rep_oob.http_status == 400);
        CHECK(rep_oob.error_code == "context_kv_room");
    }

    // 30b. Long `solo_only` request runs in SOLO without promoting when a sibling arrives!
    {
        MockBatchRunner runner(caps);
        runner.gate_solo.store(true, std::memory_order_release);
        BatchScheduler sched(&runner, cfg);
        sched.start();

        IngressSubmitOutcome res_long, res_sib;
        std::string out_long, out_sib;
        std::thread t_long([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3001, 6, "PROMPT_LEN=20000");
            res_long = sched.execute_request(
                req, p, [&](const std::string& s) { out_long += s; return true; }, nullptr);
        });
        for (int i = 0; i < 400 && !runner.solo_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_entered.load(std::memory_order_acquire));

        std::thread t_sib([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3002, 4, "PROMPT_LEN=64");
            res_sib = sched.execute_request(
                req, p, [&](const std::string& s) { out_sib += s; return true; }, nullptr);
        });
        for (int i = 0; i < 400 && sched.telemetry_snapshot().queued_requests < 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == 1);
        // Critical: solo_only long request MUST NOT be signaled to promote to batch!
        CHECK(runner.promote_signals.load(std::memory_order_acquire) == 0);

        runner.gate_solo.store(false, std::memory_order_release);
        t_long.join();
        t_sib.join();

        CHECK(res_long.reject == IngressRejectKind::kNone && res_long.http_status == 200);
        CHECK(res_sib.reject == IngressRejectKind::kNone && res_sib.http_status == 200);
        CHECK(out_long == expected_sequence(3001, 6));
        CHECK(out_sib == expected_sequence(3002, 4));
        CHECK(runner.solo_generate_calls.load() == 2);
        CHECK(runner.admitted_count.load() == 0);
        sched.stop();
    }

    // 30c. Long `solo_only` arriving during active BATCH drains batch first, then runs SOLO!
    {
        MockBatchRunner runner(caps);
        runner.gate_solo.store(true, std::memory_order_release);
        runner.batch_step_ms = 5;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        IngressSubmitOutcome res_b1, res_b2, res_long;
        std::string out_b1, out_b2, out_long;
        std::atomic<bool> b1_started{false};

        std::thread t_b1([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3011, 10, "PROMPT_LEN=64");
            res_b1 = sched.execute_request(
                req, p,
                [&](const std::string& s) {
                    out_b1 += s;
                    b1_started.store(true, std::memory_order_release);
                    return true;
                },
                nullptr);
        });
        for (int i = 0; i < 400 && !runner.solo_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread t_b2([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3012, 10, "PROMPT_LEN=64");
            res_b2 = sched.execute_request(
                req, p, [&](const std::string& s) { out_b2 += s; return true; }, nullptr);
        });
        // Wait for promotion signal & release solo gate so b1+b2 enter BATCH mode
        for (int i = 0; i < 400 && runner.promote_signals.load(std::memory_order_acquire) == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        runner.gate_solo.store(false, std::memory_order_release);
        for (int i = 0; i < 400 && runner.admitted_count.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.admitted_count.load(std::memory_order_acquire) >= 2);

        // Now submit the long `solo_only` request while BATCH is actively running!
        std::thread t_long([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3013, 6, "PROMPT_LEN=20000");
            res_long = sched.execute_request(
                req, p, [&](const std::string& s) { out_long += s; return true; }, nullptr);
        });

        t_b1.join();
        t_b2.join();
        t_long.join();

        CHECK(res_b1.http_status == 200 && out_b1 == expected_sequence(3011, 10));
        CHECK(res_b2.http_status == 200 && out_b2 == expected_sequence(3012, 10));
        CHECK(res_long.http_status == 200 && out_long == expected_sequence(3013, 6));
        // Long request ran SOLO (not admitted as a 3rd batch slot) and all batch slots released cleanly!
        CHECK(runner.admitted_count.load() == 2);
        CHECK(runner.released_count.load() == 2);
        CHECK(runner.active_runner_slots.load() == 0);
        CHECK(runner.solo_generate_calls.load() >= 2); // b1 (promoted) + long (solo_only)
        sched.stop();
    }

    std::printf("  [PASS] test_solo_only_long_context_fallback\n");
}

// ============================================================================
// Test 31: Elastic Dynamic VRAM Pool Sharing (`LazySlotStateSlab` vs `VmmPagedBlockPool`)
// ============================================================================
static void test_elastic_vram_pool_sharing() {
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 64;
    caps.max_context_per_slot         = 524288;
    caps.kv_page_tokens               = 512;
    // Model a 5.5 GiB dynamic pool with 64 MiB/slot recurrent slabs and 4 MiB/page KV:
    //   c=2  -> 1 dyn slab  (64 MiB)  -> ~1,392 pages (~712K tok, clamped to total_kv_pages=1024 = 512K!)
    //   c=32 -> 31 dyn slabs (1984 MiB) -> ~912 pages (~466K tok)
    //   c=64 -> 63 dyn slabs (4032 MiB) -> ~400 pages (~204K tok)
    caps.dynamic_vram_budget_bytes    = 5632ULL << 20;
    caps.fixed_state_bytes_per_slot   = 64ULL << 20;
    caps.kv_bytes_per_page            = 4ULL << 20;
    caps.total_kv_pages               = 1024;
    caps.context_pool_tokens          = 1024 * 512;

    const int p_c2  = BatchScheduler::effective_kv_pages_for_slots(caps, 2);
    const int p_c32 = BatchScheduler::effective_kv_pages_for_slots(caps, 32);
    const int p_c64 = BatchScheduler::effective_kv_pages_for_slots(caps, 64);
    CHECK(p_c2 == 1024);
    CHECK(p_c32 < p_c2 && p_c32 >= 900);
    CHECK(p_c64 < p_c32 && p_c64 >= 390);

    // Tighter elastic pool to exercise live graceful queueing (never HTTP 500!) when slab + KV fills:
    //   budget = 160 MiB, slab = 64 MiB/slot, kv = 4 MiB/page, total_kv_pages = 24
    //   c=2 -> 1 dyn slab (64 MiB)  -> 24 pages avail
    //   c=3 -> 2 dyn slabs (128 MiB) -> 8 pages avail!
    // If 2 slots each lease 6 pages (12 total > 8), a 3rd request MUST queue cleanly until one finishes!
    BatchCapabilities tight = caps;
    tight.max_slots_hardware        = 8;
    tight.dynamic_vram_budget_bytes = 160ULL << 20;
    tight.total_kv_pages            = 24;
    tight.context_pool_tokens       = 24 * 512;
    CHECK(BatchScheduler::effective_kv_pages_for_slots(tight, 2) == 24);
    CHECK(BatchScheduler::effective_kv_pages_for_slots(tight, 3) == 8);

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    CHECK(KvFloorPolicy::parse("512", cfg.kv_floor));

    // evaluate_admission reflects elastic ceiling at sim_slots=3 (8 pages < 3*6=18 -> will_queue=true)
    auto rep3 = BatchScheduler::evaluate_admission(tight, cfg, 2500, 1024, 3);
    CHECK(rep3.admitted && !rep3.solo_only);
    CHECK(rep3.total_pages_available == 8);
    CHECK(rep3.will_queue);

    MockBatchRunner runner(tight);
    runner.solo_step_ms  = 10;
    runner.batch_step_ms = 5;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    std::vector<std::thread> ths;
    std::vector<IngressSubmitOutcome> res(4);
    std::vector<std::string> outs(4);
    for (int i = 0; i < 4; ++i) {
        ths.emplace_back([&, i]() {
            RequestProgress p;
            // PROMPT_LEN=2500 + 512 floor = 3012 tok -> 6 pages/slot -> max 2 active at once under tight elastic cap!
            GenerateRequest req = make_req(static_cast<uint64_t>(3100 + i), 8, "PROMPT_LEN=2500");
            res[i] = sched.execute_request(
                req, p, [&](const std::string& s) { outs[i] += s; return true; }, nullptr);
        });
    }
    for (auto& t : ths) t.join();
    for (int i = 0; i < 4; ++i) {
        CHECK(res[i].reject == IngressRejectKind::kNone);
        CHECK(res[i].http_status == 200);
        CHECK(outs[i] == expected_sequence(static_cast<uint32_t>(3100 + i), 8));
    }
    CHECK(runner.peak_active_slots.load() == 2);
    CHECK(runner.admitted_count.load() == runner.released_count.load());
    sched.stop();

    std::printf("  [PASS] test_elastic_vram_pool_sharing (c2=%d -> c32=%d -> c64=%d pg; tight peak_slots=%d==2)\n",
                p_c2, p_c32, p_c64, runner.peak_active_slots.load());
}

// ============================================================================
// Test 32: Elastic Burst -> Retained Committed Slabs & Pinned KV -> Zero 500s
// ============================================================================
static void test_elastic_burst_retained_slabs_and_pinned_kv() {
    // Models the exact PR #35 finding:
    //   Shared dynamic VRAM budget = 526 MiB, slab = 28 MiB/slot, kv = 2.54 MiB/page, total_kv_pages = 173.
    //   After a 14-request burst leaves 2 survivors with a high-index survivor pinning 354 MiB of slabs,
    //   only ~172 MiB (~67 pages) remain for KV — NOT 498 MiB!
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = true;
    caps.max_slots_hardware           = 16;
    caps.max_context_per_slot         = 65536;
    caps.kv_page_tokens               = 512;
    caps.dynamic_vram_budget_bytes    = 526ULL << 20;
    caps.fixed_state_bytes_per_slot   = 28ULL << 20;
    caps.kv_bytes_per_page            = 2663383ULL; // ~2.54 MiB
    caps.total_kv_pages               = 173;
    caps.context_pool_tokens          = 173 * 512;

    const size_t retained_354m = 354ULL << 20;
    const int p_clean  = BatchScheduler::effective_kv_pages_for_slots(caps, 3, 0ULL);
    const int p_pinned = BatchScheduler::effective_kv_pages_for_slots(caps, 3, retained_354m);
    CHECK(p_clean >= 170);
    CHECK(p_pinned > 0 && p_pinned <= 68);

    // 32a. Burst -> 2 long-running survivors pinning 354 MiB slabs -> 3 concurrent 16K prompts (32 pages each).
    // Survivor 0 promotes from SOLO (1 page for 64 prompt tokens) and Survivor 1 admits from queue (2 pages
    // incl. 512 floor) -> 3 pages total. With 354 MiB slabs pinned (eff_kv_pages = 67):
    // 3 + 2*32 = 67 <= 67 (at most 2 long prompts fit alongside the 2 survivors -> peak_active_slots <= 4),
    // while the 3rd long prompt (67 + 32 = 99 > 67) MUST queue cleanly (0 HTTP 500s)!
    {
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        CHECK(KvFloorPolicy::parse("512", cfg.kv_floor));

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 5;
        // Start with 354 MiB slabs retained by a high-index survivor.
        runner.mock_committed_slab_bytes.store(retained_354m, std::memory_order_release);

        BatchScheduler sched(&runner, cfg);
        sched.start();

        // Launch 2 long-running survivors (short prompts = 1 page + 1 floor = 2 pages each)
        std::vector<IngressSubmitOutcome> surv_res(2);
        std::vector<std::thread> surv_ths;
        for (int i = 0; i < 2; ++i) {
            surv_ths.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest req = make_req(static_cast<uint64_t>(3200 + i), 18, "PROMPT_LEN=64");
                surv_res[i] = sched.execute_request(
                    req, p, [](const std::string&) { return true; }, nullptr);
            });
        }
        // Wait until both survivors are actively running in BATCH
        for (int i = 0; i < 400 && runner.active_runner_slots.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.active_runner_slots.load(std::memory_order_acquire) >= 2);

        // Submit 3 concurrent 16K prompts (PROMPT_LEN=15872 + 512 floor = 32 pages each)
        std::vector<IngressSubmitOutcome> long_res(3);
        std::vector<std::string> long_outs(3);
        std::vector<std::thread> long_ths;
        for (int i = 0; i < 3; ++i) {
            long_ths.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest req = make_req(static_cast<uint64_t>(3210 + i), 6, "PROMPT_LEN=15872");
                long_res[i] = sched.execute_request(
                    req, p, [&](const std::string& s) { long_outs[i] += s; return true; }, nullptr);
            });
        }

        // Wait briefly while survivors + pinned slabs are active: at most 4 slots total (2 survivors + 2 long prompts)
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        CHECK(runner.peak_active_slots.load(std::memory_order_acquire) <= 4);

        // Once survivors exit, release retained slab commitment (simulating trim_unused_tail)
        for (auto& t : surv_ths) t.join();
        runner.mock_committed_slab_bytes.store(0ULL, std::memory_order_release);
        for (auto& t : long_ths) t.join();

        for (int i = 0; i < 2; ++i) {
            CHECK(surv_res[i].http_status == 200);
        }
        for (int i = 0; i < 3; ++i) {
            CHECK(long_res[i].reject == IngressRejectKind::kNone);
            CHECK(long_res[i].http_status == 200);
            CHECK(long_outs[i] == expected_sequence(static_cast<uint32_t>(3210 + i), 6));
        }
        CHECK(runner.peak_active_slots.load() <= 4);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        sched.stop();
    }

    // 32b. Symmetric check: pinned high-index KV page (500 MiB) prevents admitting a new dynamic slab (+28 MiB -> 556 > 526 MiB)
    // until pinned KV clears -> queues cleanly with 0 HTTP 500s!
    {
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        CHECK(KvFloorPolicy::parse("512", cfg.kv_floor));

        MockBatchRunner runner(caps);
        runner.solo_step_ms  = 5;
        runner.batch_step_ms = 5;
        runner.mock_committed_slab_bytes.store(28ULL << 20, std::memory_order_release); // 2 slots committed
        runner.mock_pinned_kv_bytes.store(490ULL << 20, std::memory_order_release);     // 490 + 56 (3rd slot) = 546 > 526!

        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<IngressSubmitOutcome> res(4);
        std::vector<std::thread> ths;
        for (int i = 0; i < 4; ++i) {
            ths.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest req = make_req(static_cast<uint64_t>(3220 + i), 8, "PROMPT_LEN=64");
                res[i] = sched.execute_request(
                    req, p, [](const std::string&) { return true; }, nullptr);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        // While 490 MiB KV is pinned, 3rd dynamic slab (56 MiB -> 546 > 526) cannot be admitted (max 2 slots active!)
        CHECK(runner.peak_active_slots.load(std::memory_order_acquire) <= 2);
        runner.mock_pinned_kv_bytes.store(0ULL, std::memory_order_release);
        for (auto& t : ths) t.join();
        for (int i = 0; i < 4; ++i) {
            CHECK(res[i].reject == IngressRejectKind::kNone);
            CHECK(res[i].http_status == 200);
        }
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        sched.stop();
    }

    std::printf("  [PASS] test_elastic_burst_retained_slabs_and_pinned_kv (clean=%d -> pinned354M=%d pg; 0 HTTP 500s)\n",
                p_clean, p_pinned);
}

// ============================================================================
// Test 33: Dynamic Batched Prefill Budget (`max_prefill_b_tok`) & CoW Alignment
// ============================================================================
static void test_dynamic_prefill_btok_and_cow_alignment() {
    auto run_queued_batch_burst = [](
        const BatchCapabilities& caps,
        const BatchSchedulerConfig& cfg,
        const std::vector<std::pair<uint64_t, int>>& prompt_specs, // (tag, prompt_len)
        int max_gen_tokens
    ) -> std::vector<MockBatchRunner::RecordedOp> {
        MockBatchRunner runner(caps);
        runner.record_ops = true;
        runner.gate_solo.store(true, std::memory_order_release);

        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        // Gate request holds SOLO while all burst prompts enqueue, ensuring they enter BATCH simultaneously!
        IngressSubmitOutcome res_gate;
        std::thread t_gate([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3300, 1, "PROMPT_LEN=8");
            res_gate = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        for (int i = 0; i < 400 && !runner.solo_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_entered.load(std::memory_order_acquire));

        const size_t n = prompt_specs.size();
        std::vector<IngressSubmitOutcome> res(n);
        std::vector<std::string> outs(n);
        std::vector<std::thread> ths;
        for (size_t i = 0; i < n; ++i) {
            ths.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest req = make_req(
                    prompt_specs[i].first, max_gen_tokens,
                    "PROMPT_LEN=" + std::to_string(prompt_specs[i].second));
                res[i] = sched.execute_request(
                    req, p, [&](const std::string& s) { outs[i] += s; return true; }, nullptr);
            });
        }
        for (int i = 0; i < 400 && sched.telemetry_snapshot().queued_requests < static_cast<int>(n); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == static_cast<int>(n));

        runner.gate_solo.store(false, std::memory_order_release);
        t_gate.join();
        for (auto& t : ths) t.join();

        CHECK(res_gate.http_status == 200);
        for (size_t i = 0; i < n; ++i) {
            CHECK(res[i].reject == IngressRejectKind::kNone && res[i].http_status == 200);
            CHECK(outs[i] == expected_sequence(static_cast<uint32_t>(prompt_specs[i].first), max_gen_tokens));
        }
        CHECK(runner.bucket_violations.load() == 0);
        CHECK(runner.admitted_count.load() == runner.released_count.load());
        CHECK(runner.active_runner_slots.load() == 0);
        auto ops = runner.snapshot_recorded_ops();
        sched.stop();
        return ops;
    };

    // 33a. Pure prefill (`active_decode_slots == 0`) ramps progressively through CoW boundaries
    //      (`512 -> 1024 -> 2048 -> 4096`, packing multiple ramping slots together up to `max_prefill_b_tok`)
    //      and once `cursor >= 4096` schedules ONE contiguous slot per step up to `max_prefill_b_tok = 4096`,
    //      rotating fairly across slots via `prefill_rr_cursor_`!
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = false;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.max_prefill_b_tok              = 4096;
        caps.separate_decode_prefill_budget = true;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;

        const auto ops = run_queued_batch_burst(caps, cfg, {{3301, 10000}, {3302, 10000}}, 4);
        auto collect_pf = [&](uint32_t tag) {
            std::vector<MockBatchRunner::RecordedOp> v;
            for (const auto& op : ops) {
                if (op.tag == tag && op.is_prefill) v.push_back(op);
            }
            return v;
        };

        // Verify exact progressive ramp + post-4K contiguous progression on BOTH 10,000-tok prompts:
        // [0..512), [512..1024), [1024..2048), [2048..4096), [4096..8192), [8192..9728), [9728..10000)
        for (uint32_t tag : {3301u, 3302u}) {
            const auto pf = collect_pf(tag);
            CHECK(pf.size() == 7);
            CHECK(pf[0].start_pos == 0    && pf[0].n_tokens == 512  && pf[0].new_pos == 512   && !pf[0].emit_logits && pf[0].plan_dec_ops == 0);
            CHECK(pf[1].start_pos == 512  && pf[1].n_tokens == 512  && pf[1].new_pos == 1024  && !pf[1].emit_logits && pf[1].plan_dec_ops == 0);
            CHECK(pf[2].start_pos == 1024 && pf[2].n_tokens == 1024 && pf[2].new_pos == 2048  && !pf[2].emit_logits && pf[2].plan_dec_ops == 0);
            CHECK(pf[3].start_pos == 2048 && pf[3].n_tokens == 2048 && pf[3].new_pos == 4096  && !pf[3].emit_logits && pf[3].plan_dec_ops == 0);
            CHECK(pf[4].start_pos == 4096 && pf[4].n_tokens == 4096 && pf[4].new_pos == 8192  && !pf[4].emit_logits && pf[4].plan_dec_ops == 0);
            CHECK(pf[5].start_pos == 8192 && pf[5].n_tokens == 1536 && pf[5].new_pos == 9728  && !pf[5].emit_logits && pf[5].plan_dec_ops == 0);
            CHECK(pf[6].start_pos == 9728 && pf[6].n_tokens == 272  && pf[6].new_pos == 10000 &&  pf[6].emit_logits);
        }

        // Verify step-level invariants:
        //  - Ramping steps pack both slots together (up to 2048+2048 == 4096 rows in step 4).
        //  - Every pure-prefill step with `start_pos >= 4096` schedules EXACTLY 1 contiguous slot.
        //  - Post-4K contiguous steps strictly alternate tags via `prefill_rr_cursor_`.
        std::map<uint64_t, std::vector<MockBatchRunner::RecordedOp>> step_pf_ops;
        for (const auto& op : ops) {
            if (!op.is_prefill) continue;
            if (!op.emit_logits) CHECK((op.new_pos % 512) == 0);
            step_pf_ops[op.step_id].push_back(op);
        }
        int max_step_pf_rows = 0;
        int packed_ramp_steps = 0;
        std::vector<uint32_t> post4k_rr_tags;
        for (const auto& kv : step_pf_ops) {
            const auto& v = kv.second;
            int step_rows = 0;
            bool any_post4k = false;
            bool pure_pf    = true;
            for (const auto& op : v) {
                step_rows += op.n_tokens;
                if (op.start_pos >= 4096) any_post4k = true;
                if (op.plan_dec_ops != 0) pure_pf = false;
            }
            if (step_rows > max_step_pf_rows) max_step_pf_rows = step_rows;
            if (pure_pf && !any_post4k && v.size() == 2) ++packed_ramp_steps;
            if (pure_pf && any_post4k) {
                CHECK(v.size() == 1);
                if (!v[0].emit_logits) {
                    post4k_rr_tags.push_back(v[0].tag);
                }
            }
        }
        CHECK(max_step_pf_rows == 4096);
        CHECK(packed_ramp_steps == 4); // 512+512, 512+512, 1024+1024, 2048+2048
        CHECK(post4k_rr_tags.size() == 4); // [4096..8192) x2, [8192..9728) x2
        CHECK(post4k_rr_tags[0] != post4k_rr_tags[1]);
        CHECK(post4k_rr_tags[1] != post4k_rr_tags[2]);
        CHECK(post4k_rr_tags[2] != post4k_rr_tags[3]);
    }

    // 33b. Active decode (`active_decode_slots >= 1`, both n_dec == 1 and n_dec >= 3) ALWAYS holds
    //      `effective_prefill_b_tok = recommended_b_tok` (512) so decoders never see ITL regressions!
    {
        // Single active decoder (`n_dec == 1`): 3000-tok prompt splits strictly at 512-tok chunks:
        // 512 -> 512 -> 512 -> 512 -> 512 -> 440!
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = true;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.max_prefill_b_tok              = 4096;
        caps.separate_decode_prefill_budget = true;

        MockBatchRunner runner(caps);
        runner.record_ops    = true;
        runner.solo_step_ms  = 10;
        runner.batch_step_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        IngressSubmitOutcome res_d1, res_pf;
        std::string out_d1, out_pf;
        std::thread t_d1([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3310, 30, "PROMPT_LEN=16");
            res_d1 = sched.execute_request(req, p, [&](const std::string& s) { out_d1 += s; return true; }, nullptr);
        });
        for (int i = 0; i < 1000 && runner.solo_tokens_emitted.load(std::memory_order_acquire) < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.solo_tokens_emitted.load(std::memory_order_acquire) >= 2);

        std::thread t_pf([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3311, 4, "PROMPT_LEN=3000");
            res_pf = sched.execute_request(req, p, [&](const std::string& s) { out_pf += s; return true; }, nullptr);
        });
        t_d1.join();
        t_pf.join();

        CHECK(res_d1.http_status == 200 && out_d1 == expected_sequence(3310, 30));
        CHECK(res_pf.http_status == 200 && out_pf == expected_sequence(3311, 4));
        const auto ops = runner.snapshot_recorded_ops();
        std::vector<MockBatchRunner::RecordedOp> pf_ops;
        for (const auto& op : ops) {
            if (op.tag == 3311 && op.is_prefill) pf_ops.push_back(op);
        }
        CHECK(pf_ops.size() == 6);
        CHECK(pf_ops[0].start_pos == 0    && pf_ops[0].n_tokens == 512 && pf_ops[0].new_pos == 512  && !pf_ops[0].emit_logits && pf_ops[0].plan_dec_ops == 1);
        CHECK(pf_ops[1].start_pos == 512  && pf_ops[1].n_tokens == 512 && pf_ops[1].new_pos == 1024 && !pf_ops[1].emit_logits && pf_ops[1].plan_dec_ops == 1);
        CHECK(pf_ops[2].start_pos == 1024 && pf_ops[2].n_tokens == 512 && pf_ops[2].new_pos == 1536 && !pf_ops[2].emit_logits && pf_ops[2].plan_dec_ops == 1);
        CHECK(pf_ops[3].start_pos == 1536 && pf_ops[3].n_tokens == 512 && pf_ops[3].new_pos == 2048 && !pf_ops[3].emit_logits && pf_ops[3].plan_dec_ops == 1);
        CHECK(pf_ops[4].start_pos == 2048 && pf_ops[4].n_tokens == 512 && pf_ops[4].new_pos == 2560 && !pf_ops[4].emit_logits && pf_ops[4].plan_dec_ops == 1);
        CHECK(pf_ops[5].start_pos == 2560 && pf_ops[5].n_tokens == 440 && pf_ops[5].new_pos == 3000 &&  pf_ops[5].emit_logits && pf_ops[5].plan_dec_ops == 1);
        sched.stop();
    }
    {
        // Heavy decode (n_dec >= 3): 3 active decoding slots also hold `recommended_b_tok = 512`!
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = false;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.max_prefill_b_tok              = 4096;
        caps.separate_decode_prefill_budget = true;

        MockBatchRunner runner(caps);
        runner.record_ops    = true;
        runner.batch_step_ms = 4;
        runner.watch_tag     = 3320;
        runner.gate_solo.store(true, std::memory_order_release);

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        runner.prefill_hook_target = &sched;
        sched.start();

        IngressSubmitOutcome res_gate;
        std::thread t_gate([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3319, 1, "PROMPT_LEN=8");
            res_gate = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
        });
        for (int i = 0; i < 400 && !runner.solo_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Enqueue 3 decoding requests together so all 3 enter BATCH and begin decoding concurrently.
        std::vector<IngressSubmitOutcome> res_dec(3);
        std::vector<std::thread> th_dec;
        for (int i = 0; i < 3; ++i) {
            th_dec.emplace_back([&, i]() {
                RequestProgress p;
                GenerateRequest req = make_req(static_cast<uint64_t>(3320 + i), 30, "PROMPT_LEN=16");
                res_dec[i] = sched.execute_request(req, p, [](const std::string&) { return true; }, nullptr);
            });
        }
        for (int i = 0; i < 400 && sched.telemetry_snapshot().queued_requests < 3; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(sched.telemetry_snapshot().queued_requests == 3);
        runner.gate_solo.store(false, std::memory_order_release);
        t_gate.join();

        // Wait until all 3 decoding slots have finished their 16-tok prefill and emitted >= 3 tokens!
        for (int i = 0; i < 1000 && runner.watch_tag_emitted.load(std::memory_order_acquire) < 3; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(runner.watch_tag_emitted.load(std::memory_order_acquire) >= 3);

        // Now submit a 1600-tok prompt while all 3 decoding slots are actively decoding!
        IngressSubmitOutcome res_pf;
        std::string out_pf;
        std::thread t_pf([&]() {
            RequestProgress p;
            GenerateRequest req = make_req(3325, 4, "PROMPT_LEN=1600");
            res_pf = sched.execute_request(req, p, [&](const std::string& s) { out_pf += s; return true; }, nullptr);
        });

        t_pf.join();
        for (auto& t : th_dec) t.join();
        CHECK(res_gate.http_status == 200);
        for (int i = 0; i < 3; ++i) CHECK(res_dec[i].http_status == 200);
        CHECK(res_pf.http_status == 200 && out_pf == expected_sequence(3325, 4));

        const auto ops = runner.snapshot_recorded_ops();
        std::vector<MockBatchRunner::RecordedOp> pf_ops;
        for (const auto& op : ops) {
            if (op.tag == 3325 && op.is_prefill) pf_ops.push_back(op);
        }
        // Under n_dec == 3: exact 4-step ITL-safe 512-tok progression: 512 -> 512 -> 512 -> 64!
        CHECK(pf_ops.size() == 4);
        CHECK(pf_ops[0].start_pos == 0    && pf_ops[0].n_tokens == 512 && pf_ops[0].new_pos == 512  && !pf_ops[0].emit_logits && pf_ops[0].plan_dec_ops == 3);
        CHECK(pf_ops[1].start_pos == 512  && pf_ops[1].n_tokens == 512 && pf_ops[1].new_pos == 1024 && !pf_ops[1].emit_logits && pf_ops[1].plan_dec_ops == 3);
        CHECK(pf_ops[2].start_pos == 1024 && pf_ops[2].n_tokens == 512 && pf_ops[2].new_pos == 1536 && !pf_ops[2].emit_logits && pf_ops[2].plan_dec_ops == 3);
        CHECK(pf_ops[3].start_pos == 1536 && pf_ops[3].n_tokens == 64  && pf_ops[3].new_pos == 1600 &&  pf_ops[3].emit_logits && pf_ops[3].plan_dec_ops == 3);
        sched.stop();
    }

    // 33c. `cfg.b_tok_override` overrides cleanly (caps pure prefill to override instead of max_prefill_b_tok).
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = false;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.max_prefill_b_tok              = 4096;
        caps.separate_decode_prefill_budget = true;

        BatchSchedulerConfig cfg;
        cfg.max_slots      = 8;
        cfg.b_tok_override = 1536;

        const auto ops = run_queued_batch_burst(caps, cfg, {{3331, 3500}, {3332, 3500}}, 3);
        int max_step_pf_rows = 0;
        uint64_t cur_step = 0;
        int cur_rows = 0;
        for (const auto& op : ops) {
            if (!op.is_prefill) continue;
            if (op.step_id != cur_step) {
                if (cur_rows > max_step_pf_rows) max_step_pf_rows = cur_rows;
                cur_step = op.step_id;
                cur_rows = 0;
            }
            cur_rows += op.n_tokens;
        }
        if (cur_rows > max_step_pf_rows) max_step_pf_rows = cur_rows;
        CHECK(max_step_pf_rows == 1536);
    }

    // 33d. CoW 512-token boundary alignment & non-multiple ending splits pass cleanly under
    //      progressive ramp (`1100 -> 512+512+76`, `513 -> 512+1`, `512 -> 512`, and pure-prefill
    //      `3100 -> 512+512+1024+1024+28` snapping 1052 -> 1024+28 inside the 2048..4096 stage!).
    {
        BatchCapabilities caps;
        caps.supports_continuous_batching   = true;
        caps.supports_solo_promotion        = false;
        caps.max_slots_hardware             = 8;
        caps.max_slots_configured           = 8;
        caps.context_pool_tokens            = 65536;
        caps.total_kv_pages                 = 128;
        caps.recommended_b_tok              = 512;
        caps.max_prefill_b_tok              = 4096;
        caps.separate_decode_prefill_budget = true;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;

        const auto ops = run_queued_batch_burst(caps, cfg, {{3341, 1100}, {3342, 513}, {3343, 512}}, 3);
        auto collect_pf = [&](uint32_t tag) {
            std::vector<MockBatchRunner::RecordedOp> v;
            for (const auto& op : ops) {
                if (op.tag == tag && op.is_prefill) v.push_back(op);
            }
            return v;
        };
        const auto pf1100 = collect_pf(3341);
        const auto pf513  = collect_pf(3342);
        const auto pf512  = collect_pf(3343);

        // 1100 -> [0..511] (512 CoW!) + [512..1023] (1024 CoW!) + [1024..1099] (76 tok, emit!)
        CHECK(pf1100.size() == 3);
        CHECK(pf1100[0].start_pos == 0    && pf1100[0].n_tokens == 512 && pf1100[0].new_pos == 512  && !pf1100[0].emit_logits);
        CHECK(pf1100[1].start_pos == 512  && pf1100[1].n_tokens == 512 && pf1100[1].new_pos == 1024 && !pf1100[1].emit_logits);
        CHECK(pf1100[2].start_pos == 1024 && pf1100[2].n_tokens == 76  && pf1100[2].new_pos == 1100 &&  pf1100[2].emit_logits);

        // 513 -> [0..511] (new_pos==512 CoW boundary!) + [512] (1 tok, emit!)
        CHECK(pf513.size() == 2);
        CHECK(pf513[0].start_pos == 0   && pf513[0].n_tokens == 512 && pf513[0].new_pos == 512 && !pf513[0].emit_logits);
        CHECK(pf513[1].start_pos == 512 && pf513[1].n_tokens == 1   && pf513[1].new_pos == 513 &&  pf513[1].emit_logits);

        // 512 -> single step [0..511] (no prefix block strictly < 512)
        CHECK(pf512.size() == 1);
        CHECK(pf512[0].start_pos == 0 && pf512[0].n_tokens == 512 && pf512[0].new_pos == 512 && pf512[0].emit_logits);

        // Pure-prefill non-multiple ending inside ramp stage 2048..4096 (3100 -> 512+512+1024+1024+28)
        const auto ops3100 = run_queued_batch_burst(caps, cfg, {{3345, 3100}, {3346, 3100}}, 3);
        for (uint32_t tag : {3345u, 3346u}) {
            std::vector<MockBatchRunner::RecordedOp> pf;
            for (const auto& op : ops3100) {
                if (op.tag == tag && op.is_prefill) pf.push_back(op);
            }
            CHECK(pf.size() == 5);
            CHECK(pf[0].start_pos == 0    && pf[0].n_tokens == 512  && pf[0].new_pos == 512  && !pf[0].emit_logits && pf[0].plan_dec_ops == 0);
            CHECK(pf[1].start_pos == 512  && pf[1].n_tokens == 512  && pf[1].new_pos == 1024 && !pf[1].emit_logits && pf[1].plan_dec_ops == 0);
            CHECK(pf[2].start_pos == 1024 && pf[2].n_tokens == 1024 && pf[2].new_pos == 2048 && !pf[2].emit_logits && pf[2].plan_dec_ops == 0);
            CHECK(pf[3].start_pos == 2048 && pf[3].n_tokens == 1024 && pf[3].new_pos == 3072 && !pf[3].emit_logits && pf[3].plan_dec_ops == 0);
            CHECK(pf[4].start_pos == 3072 && pf[4].n_tokens == 28   && pf[4].new_pos == 3100 &&  pf[4].emit_logits && pf[4].plan_dec_ops == 0);
        }
    }

    std::printf("  [PASS] test_dynamic_prefill_btok_and_cow_alignment (ramp 512->1024->2048->4096->solo4096 RR, dec1=512, dec3=512, override=1536, CoW splits OK)\n");
}

} // namespace

int main() {
    std::printf("Running Phylotic v3 D1 BatchScheduler L0 CPU tests...\n");
    test_kv_floor_and_config();
    test_spsc_token_ring_stress();
    test_slot_table_basic();
    test_evaluate_admission_and_json();
    test_solo_fast_path_and_prefill_hook();
    test_64_slot_concurrent_fuzz();
    test_theta_clamp_and_spec_cap();
    test_queue_overflow_429_and_timeout_503();
    test_context_kv_room_400_fail_fast();
    test_cancel_in_queue_and_mid_run();
    test_slow_client_isolation();
    test_mode_transitions_and_demote_hysteresis();
    test_hot_swap_drain_and_rebind();
    test_concurrent_telemetry_and_stop_race();
    test_solo_promote_cancel_and_drain_safety();
    test_batch_step_failures_and_full_prefix_cache();
    test_http_server_batch_loopback_integration();
    test_batch_runner_exceptions_return_500();
    test_decode_kv_lease_growth_and_graceful_length();
    test_tokenize_for_batch_failure_returns_400();
    test_promotion_failure_500_and_timing_utf8_carry();
    test_batch_stop_string_clean_finish();
    test_prompt_eq_pool_and_stalled_peer_shutdown();
    test_http_loopback_stop_sequences_and_bad_request_code();
    test_cur_pos_regression();
    test_max_context_per_slot_clamp();
    test_solo_promote_pending_stop_text();
    test_512_boundary_prefill_alignment_under_active_decode();
    test_batch_stop_match_metadata();
    test_solo_only_long_context_fallback();
    test_elastic_vram_pool_sharing();
    test_elastic_burst_retained_slabs_and_pinned_kv();
    test_dynamic_prefill_btok_and_cow_alignment();
    std::printf("ALL 33 BatchScheduler L0 CPU TESTS PASSED!\n");
    return 0;
}
