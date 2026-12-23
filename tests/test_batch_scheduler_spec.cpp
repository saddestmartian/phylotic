// Pure C++20 L0 Unit Test for PR #39 Batched Speculation Scheduler Seam
// (`tests/test_batch_scheduler_spec.cpp`) — ZERO CUDA headers!
//
// Covers (§6.2 L0):
//   1. Adaptive `spec_draft_k` policy & env helpers:
//      c=1 -> 0, c=2..4 -> 7, c=5..8 -> 3, c=9..16 -> 0 (auto-disable),
//      prefill-mixed -> 0, OPTC_BATCH_SPEC=0 -> 0, env clamps [2..8], 4*(K+1)<=32, 8*(K+1)<=32
//   2. Live scheduler step-plan verification: `n_decode_ops`, `spec_draft_k`, `padded_bucket==0`
//      when `spec_draft_k > 0`, `spec_policy_b == spec_draft_k + 1`, `op.max_emit_tokens`, `op.allow_spec`
//   3. Mid-burst `max_tokens` clamping (runner emits > remaining budget -> exact length clamp)
//   4. Mid-burst `stop_matched` and `cancelled` handling (clean stop / 499 cancel, zero slot leak)
//   5. Mid-burst EOS flag placement (`kTokFlagEos | kTokFlagFinish` ONLY on final emitted token)
//   6. P0-6 speculative KV page accounting (`out.pages_allocated` lease sync clamped to `total_kv_pages`)
//   7. `BatchTelemetrySnapshot` atomic counters & `to_json()` (`batch_spec_rounds`, `batch_spec_drafted`,
//      `batch_spec_accepted`, `batch_spec_mean_accept`) + reset on `rebind_runner()`

#include "optc/batch_scheduler.hpp"
#include "optc/json_mini.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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

inline constexpr int32_t kSpecMockEos = 2;

static void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(n, v);
    }

    ~ScopedEnv() {
        set_env_var(name.c_str(), had_old ? old_val.c_str() : "");
    }
};

static int32_t make_tok(uint32_t tag, uint32_t idx) noexcept {
    return static_cast<int32_t>(((tag & 0x7FFFu) << 16) | ((idx + 10u) & 0xFFFFu));
}

static std::string fmt_tok(int32_t tok) {
    if (tok == kSpecMockEos) return "<EOS>";
    const uint32_t u   = static_cast<uint32_t>(tok);
    const uint32_t tag = (u >> 16) & 0x7FFFu;
    const uint32_t idx = (u & 0xFFFFu) - 10u;
    return "[" + std::to_string(tag) + ":" + std::to_string(idx) + "]";
}

static std::string expected_seq(uint32_t tag, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += fmt_tok(make_tok(tag, static_cast<uint32_t>(i)));
    return out;
}

static GenerateRequest make_req(uint64_t tag, int max_tokens, const std::string& body = "PROMPT_LEN=8") {
    GenerateRequest r;
    r.seed       = tag;
    r.max_tokens = max_tokens;
    r.stream     = true;
    r.messages.push_back(ChatMessage{"user", body});
    return r;
}

struct ObservedPlan {
    int32_t n_decode_ops  = 0;
    int32_t spec_draft_k  = 0;
    int32_t padded_bucket = 0;
    int32_t spec_policy_b = 1;
    int32_t total_rows    = 0;
    bool    any_prefill   = false;
    std::vector<BatchStepSeqOp> seq_ops;
};

class MockSpecRunner final : public IModelRunner {
public:
    explicit MockSpecRunner(BatchCapabilities c) : caps_(c) {
        caps_.supports_continuous_batching = true;
    }

    int burst_emit_override       = 0;     // If > 0, emit this many tokens per decode op (ignores max_emit_tokens to test clamping!)
    int eos_at_emit_idx           = -1;    // If >= 0, emit kSpecMockEos / hit_eos at this burst index
    bool set_hit_eos_flag_only    = false; // Set out.hit_eos=true without emitting kSpecMockEos token id
    int force_pages_allocated     = 0;     // Report exact out.pages_allocated for P0-6 testing
    int step_delay_ms             = 0;
    bool record_spec_telemetry    = true;
    std::atomic<bool> gate_step{false};
    std::atomic<bool> gate_solo{false};
    std::atomic<bool> solo_entered{false};
    std::atomic<int>  active_slots{0};
    std::atomic<int>  admitted{0};
    std::atomic<int>  released{0};
    std::atomic<int>  step_calls{0};
    std::function<void(const BatchStepPlan&)> on_step_hook;

    std::vector<ObservedPlan> snapshot_plans() {
        std::lock_guard<std::mutex> lk(mu_);
        return plans_;
    }

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id    = "mock-spec-runner";
        ri.arch_family = "dense_hybrid";
        ri.max_context = caps_.context_pool_tokens;
        ri.vocab_size  = 32000;
        return ri;
    }

    bool supports_continuous_batching() const noexcept override { return true; }
    BatchCapabilities batch_capabilities() const override { return caps_; }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        (void)err_out;
        int n = 8;
        if (!req.messages.empty() && req.messages[0].content.rfind("PROMPT_LEN=", 0) == 0) {
            n = (std::max)(1, std::atoi(req.messages[0].content.c_str() + 11));
        }
        out_tokens.assign(static_cast<size_t>(n), 100);
        return true;
    }

    bool decode_token_piece(int32_t tok, std::string&, std::string& out_piece) const override {
        if (tok == kSpecMockEos || tok < 0) {
            out_piece.clear();
            return true;
        }
        out_piece = fmt_tok(tok);
        return true;
    }

    bool is_eos_token_id(int32_t tok) const noexcept override {
        return tok == kSpecMockEos;
    }

    GenerateStats generate(const GenerateRequest&, TokenCallback) override {
        solo_entered.store(true, std::memory_order_release);
        while (gate_solo.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        GenerateStats st;
        st.finish_reason = "stop";
        return st;
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string&) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto& sd = slots_[static_cast<size_t>(init.slot_id)];
        sd.occupied = true;
        sd.tag      = static_cast<uint32_t>(init.seed ? init.seed : init.req_id);
        sd.prompt_n = static_cast<int32_t>(init.prompt_tokens.size());
        sd.cur_pos  = 0;
        sd.gen_idx  = 0;
        sd.max_gen  = init.max_tokens;
        out_cache_n = 0;
        admitted.fetch_add(1, std::memory_order_relaxed);
        active_slots.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void batch_release_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= 0 && slot_id < kMaxBatchSlots && slots_[static_cast<size_t>(slot_id)].occupied) {
            slots_[static_cast<size_t>(slot_id)].occupied = false;
            released.fetch_add(1, std::memory_order_relaxed);
            active_slots.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        while (gate_step.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (step_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(step_delay_ms));
        }
        if (on_step_hook) {
            on_step_hook(plan);
        }
        step_calls.fetch_add(1, std::memory_order_relaxed);

        ObservedPlan obs;
        obs.n_decode_ops  = plan.n_decode_ops;
        obs.spec_draft_k  = plan.spec_draft_k;
        obs.padded_bucket = plan.padded_bucket;
        obs.spec_policy_b = plan.spec_policy_b;
        obs.total_rows    = plan.total_rows;
        obs.seq_ops       = plan.seq_ops;
        for (const auto& op : plan.seq_ops) {
            if (op.is_prefill) obs.any_prefill = true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        plans_.push_back(obs);

        BatchStepResult res;
        res.ok             = true;
        res.step_ms        = 0.5;
        res.kv_pages_total = caps_.total_kv_pages;
        res.kv_pages_used  = active_slots.load(std::memory_order_relaxed);

        bool ran_spec = (plan.spec_draft_k > 0);
        int drafted_sum  = 0;
        int accepted_sum = 0;

        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
            auto& sd = slots_[static_cast<size_t>(op.slot_id)];
            if (!sd.occupied) continue;

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                sd.cur_pos = op.start_pos + op.n_tokens;
            }
            if (!op.emit_logits) continue;

            BatchStepSlotOutput out;
            out.slot_id = op.slot_id;
            int n_want = 1;
            if (!op.is_prefill) {
                if (burst_emit_override > 0) {
                    n_want = burst_emit_override;
                } else if (op.allow_spec && plan.spec_draft_k > 0) {
                    const int k_i = (std::min)(plan.spec_draft_k, (std::max)(0, op.max_emit_tokens - 1));
                    drafted_sum += k_i;
                    n_want = (std::min)(1 + (std::min)(k_i, 2), op.max_emit_tokens); // Accept up to 2 draft tokens -> emit 3
                }
            }
            n_want = (std::max)(1, (std::min)(n_want, 16));

            for (int j = 0; j < n_want; ++j) {
                if (!op.is_prefill && eos_at_emit_idx >= 0 && j == eos_at_emit_idx) {
                    if (set_hit_eos_flag_only) {
                        out.emitted_tokens[out.n_emitted++] = make_tok(sd.tag, static_cast<uint32_t>(sd.gen_idx++));
                        out.hit_eos = true;
                        sd.cur_pos += 1;
                        res.decode_tokens_emitted += 1;
                        break;
                    } else {
                        out.emitted_tokens[out.n_emitted++] = kSpecMockEos;
                        out.hit_eos = true;
                        sd.cur_pos += 1;
                        res.decode_tokens_emitted += 1;
                        break;
                    }
                }
                out.emitted_tokens[out.n_emitted++] = make_tok(sd.tag, static_cast<uint32_t>(sd.gen_idx++));
                if (!op.is_prefill) sd.cur_pos += 1;
                res.decode_tokens_emitted += 1;
            }
            if (!op.is_prefill && op.allow_spec && plan.spec_draft_k > 0 && out.n_emitted > 1) {
                accepted_sum += (out.n_emitted - 1);
            }
            out.new_pos = sd.cur_pos;
            out.pages_allocated = (force_pages_allocated > 0)
                ? force_pages_allocated
                : ((sd.cur_pos + caps_.kv_page_tokens) / caps_.kv_page_tokens);
            res.slot_outputs.push_back(out);
        }

        if (record_spec_telemetry && ran_spec && drafted_sum > 0) {
            res.spec_rounds   = 1;
            res.spec_drafted  = drafted_sum;
            res.spec_accepted = accepted_sum;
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
    struct SlotState {
        bool    occupied = false;
        uint32_t tag     = 0;
        int32_t prompt_n = 0;
        int32_t cur_pos  = 0;
        int32_t gen_idx  = 0;
        int32_t max_gen  = 0;
    };
    BatchCapabilities caps_;
    std::mutex mu_;
    std::array<SlotState, kMaxBatchSlots> slots_{};
    std::vector<ObservedPlan> plans_;
};

// ============================================================================
// Test 1: Pure Adaptive Policy & Environment Helper Matrix
// ============================================================================
static void test_adaptive_policy_and_env() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "");
    ScopedEnv e1("OPTC_BATCH_SPEC_MAX_SLOTS", "");
    ScopedEnv e2("OPTC_BATCH_SPEC_K_LOW", "");
    ScopedEnv e3("OPTC_BATCH_SPEC_K_HIGH", "");

    BatchCapabilities caps;
    CHECK(!caps.supports_batch_speculation); // §1.1 default MUST be false
    CHECK(caps.batch_spec_max_slots == 8);
    CHECK(caps.batch_spec_max_k_low == 7);
    CHECK(caps.batch_spec_max_k_high == 3);
    CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 0);

    caps.supports_batch_speculation = true;
    // c=1 -> 0
    CHECK(compute_adaptive_batch_spec_k(caps, 1, 0) == 0);
    // c=2..4 -> 7
    for (int c = 2; c <= 4; ++c) {
        CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 7);
    }
    // c=5..8 -> 3
    for (int c = 5; c <= 8; ++c) {
        CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 3);
    }
    // c=9..16 -> 0 (auto-disabled!)
    for (int c = 9; c <= 16; ++c) {
        CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 0);
    }
    // Prefill-mixed -> 0
    CHECK(compute_adaptive_batch_spec_k(caps, 2, 1) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 4, 512) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 8, 64) == 0);

    // OPTC_BATCH_SPEC=0 disables globally
    {
        ScopedEnv off("OPTC_BATCH_SPEC", "0");
        CHECK(!optc_batch_spec_enabled());
        CHECK(compute_adaptive_batch_spec_k(caps, 2, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 0);
    }
    CHECK(optc_batch_spec_enabled());

    // OPTC_BATCH_SPEC_MAX_SLOTS clamped to [2..8]
    {
        ScopedEnv ms1("OPTC_BATCH_SPEC_MAX_SLOTS", "1");
        CHECK(optc_batch_spec_max_slots(8) == 2);
        CHECK(compute_adaptive_batch_spec_k(caps, 2, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 3, 0) == 0);
    }
    {
        ScopedEnv ms6("OPTC_BATCH_SPEC_MAX_SLOTS", "6");
        CHECK(optc_batch_spec_max_slots(8) == 6);
        CHECK(compute_adaptive_batch_spec_k(caps, 6, 0) == 3);
        CHECK(compute_adaptive_batch_spec_k(caps, 7, 0) == 0);
    }
    {
        ScopedEnv ms20("OPTC_BATCH_SPEC_MAX_SLOTS", "20");
        CHECK(optc_batch_spec_max_slots(8) == 8);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 3);
        CHECK(compute_adaptive_batch_spec_k(caps, 9, 0) == 0);
    }

    // OPTC_BATCH_SPEC_K_LOW clamped so 4*(K+1) <= 32 (K <= 7), K_HIGH clamped so 8*(K+1) <= 32 (K <= 3)
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "15");
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "9");
        CHECK(optc_batch_spec_k_low(7) == 7);
        CHECK(optc_batch_spec_k_high(3) == 3);
        CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 3);
    }
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "5");
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "2");
        CHECK(compute_adaptive_batch_spec_k(caps, 3, 0) == 5);
        CHECK(compute_adaptive_batch_spec_k(caps, 6, 0) == 2);
    }

    std::printf("  [PASS] test_adaptive_policy_and_env\n");
}

// Helper: holds a 1-request SOLO gate while `n_reqs` worker threads enqueue simultaneously,
// then releases the gate so all `n_reqs` enter BATCH mode together with zero SOLO race.
static void run_synchronized_batch(
    BatchScheduler& sched,
    MockSpecRunner& runner,
    int n_reqs,
    const std::function<void(int)>& worker_fn)
{
    runner.solo_entered.store(false, std::memory_order_release);
    runner.gate_solo.store(true, std::memory_order_release);

    std::thread gate_th([&]() {
        RequestProgress gp;
        GenerateRequest gr = make_req(9999, 1, "PROMPT_LEN=4");
        (void)sched.execute_request(gr, gp, [](const std::string&) { return true; }, nullptr);
    });
    while (!runner.solo_entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(n_reqs));
    for (int i = 0; i < n_reqs; ++i) {
        ths.emplace_back([&, i]() { worker_fn(i); });
    }
    while (sched.telemetry_snapshot().queued_requests < n_reqs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    runner.gate_solo.store(false, std::memory_order_release);
    gate_th.join();
    for (auto& t : ths) t.join();
}

// ============================================================================
// Test 2: Live Scheduler Plan Fields across c=3, c=6, c=10, Prefill-Mixed, OPTC_BATCH_SPEC=0
// ============================================================================
static void test_live_plan_policy_and_telemetry() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");

    auto run_concurrency = [](int n_reqs, int max_toks, const char* spec_env, const std::string& prompt_body) {
        ScopedEnv env_spec("OPTC_BATCH_SPEC", spec_env);
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = false;
        caps.supports_batch_speculation   = true;
        caps.max_slots_hardware           = 16;
        caps.max_slots_configured         = 16;
        caps.context_pool_tokens          = 131072;
        caps.total_kv_pages               = 256;
        caps.recommended_b_tok            = 512;

        MockSpecRunner runner(caps);
        runner.step_delay_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<IngressSubmitOutcome> outs(static_cast<size_t>(n_reqs));
        std::vector<std::string> texts(static_cast<size_t>(n_reqs));
        run_synchronized_batch(sched, runner, n_reqs, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(10 + i), max_toks, prompt_body);
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog, [&](const std::string& p) { texts[static_cast<size_t>(i)] += p; return true; }, nullptr);
        });

        for (int i = 0; i < n_reqs; ++i) {
            CHECK(outs[static_cast<size_t>(i)].http_status == 200);
            CHECK(texts[static_cast<size_t>(i)] == expected_seq(static_cast<uint32_t>(10 + i), max_toks));
        }
        CHECK(runner.admitted.load() == runner.released.load());
        CHECK(runner.active_slots.load() == 0);

        BatchTelemetrySnapshot snap = sched.telemetry_snapshot();
        auto plans = runner.snapshot_plans();
        sched.stop();
        return std::make_pair(plans, snap);
    };

    // c = 3 -> spec_draft_k == 7, spec_policy_b == 8, padded_bucket == 0
    {
        auto [plans, snap] = run_concurrency(3, 12, "1", "PROMPT_LEN=8");
        bool saw_c3_spec = false;
        for (const auto& p : plans) {
            if (!p.any_prefill && p.n_decode_ops == 3) {
                CHECK(p.spec_draft_k == 7);
                CHECK(p.spec_policy_b == 8);
                CHECK(p.padded_bucket == 0);
                for (const auto& op : p.seq_ops) {
                    CHECK(op.max_emit_tokens >= 1 && op.max_emit_tokens <= 16);
                    if (op.max_emit_tokens >= 2) CHECK(op.allow_spec);
                }
                saw_c3_spec = true;
            }
            if (p.any_prefill) {
                CHECK(p.spec_draft_k == 0);
                CHECK(p.padded_bucket == 0);
            }
        }
        CHECK(saw_c3_spec);
        CHECK(snap.batch_spec_rounds > 0);
        CHECK(snap.batch_spec_drafted > 0);
        CHECK(snap.batch_spec_accepted > 0);
        CHECK(snap.batch_spec_mean_accept() > 0.0);

        const std::string js = snap.to_json();
        JsonVal root;
        CHECK(parse_json_root_public(js, root));
        CHECK(root.get("batch_spec_rounds") != nullptr);
        CHECK(root.get("batch_spec_drafted") != nullptr);
        CHECK(root.get("batch_spec_accepted") != nullptr);
        CHECK(root.get("batch_spec_mean_accept") != nullptr);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_rounds")->num) == snap.batch_spec_rounds);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_drafted")->num) == snap.batch_spec_drafted);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_accepted")->num) == snap.batch_spec_accepted);
    }

    // c = 6 -> spec_draft_k == 3, spec_policy_b == 4, padded_bucket == 0
    {
        auto [plans, snap] = run_concurrency(6, 12, "1", "PROMPT_LEN=8");
        bool saw_c6_spec = false;
        for (const auto& p : plans) {
            if (!p.any_prefill && p.n_decode_ops >= 5 && p.n_decode_ops <= 8) {
                CHECK(p.spec_draft_k == 3);
                CHECK(p.spec_policy_b == 4);
                CHECK(p.padded_bucket == 0);
                saw_c6_spec = true;
            }
        }
        CHECK(saw_c6_spec);
        CHECK(snap.batch_spec_rounds > 0);
    }

    // c = 10 -> auto-disabled while n_decode_ops >= 9 (spec_draft_k == 0, valid padded_bucket >= total_rows)
    {
        auto [plans, snap] = run_concurrency(10, 10, "1", "PROMPT_LEN=8");
        bool saw_c10_disabled = false;
        for (const auto& p : plans) {
            if (!p.any_prefill && p.n_decode_ops >= 9) {
                CHECK(p.spec_draft_k == 0);
                CHECK(p.spec_policy_b == 1);
                CHECK(p.padded_bucket >= p.total_rows);
                for (const auto& op : p.seq_ops) CHECK(!op.allow_spec);
                saw_c10_disabled = true;
            }
        }
        CHECK(saw_c10_disabled);
        (void)snap;
    }

    // OPTC_BATCH_SPEC=0 -> disabled even at c = 3
    {
        auto [plans, snap] = run_concurrency(3, 8, "0", "PROMPT_LEN=8");
        for (const auto& p : plans) {
            CHECK(p.spec_draft_k == 0);
            CHECK(p.spec_policy_b == 1);
            if (!p.any_prefill) CHECK(p.padded_bucket >= p.total_rows);
            for (const auto& op : p.seq_ops) CHECK(!op.allow_spec);
        }
        CHECK(snap.batch_spec_rounds == 0);
        CHECK(snap.batch_spec_drafted == 0);
        CHECK(snap.batch_spec_accepted == 0);
        CHECK(snap.batch_spec_mean_accept() == 0.0);
    }

    std::printf("  [PASS] test_live_plan_policy_and_telemetry\n");
}

// ============================================================================
// Test 3: Mid-Burst `max_tokens` Clamping + Per-Slot `max_emit_tokens`
// ============================================================================
static void test_mid_burst_max_tokens_clamp() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.supports_batch_speculation   = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;
    caps.recommended_b_tok            = 512;

    MockSpecRunner runner(caps);
    runner.burst_emit_override = 6; // Force runner to emit 6 tokens even if slot only has 2..3 left!
    runner.step_delay_ms       = 2;

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    IngressSubmitOutcome o1, o2;
    std::string t1, t2;
    run_synchronized_batch(sched, runner, 2, [&](int i) {
        RequestProgress p;
        if (i == 0) {
            GenerateRequest r = make_req(31, 4); // prefill emits 1, then 3 left while runner tries to emit 6!
            o1 = sched.execute_request(r, p, [&](const std::string& s) { t1 += s; return true; }, nullptr);
        } else {
            GenerateRequest r = make_req(32, 2); // prefill emits 1, then 1 left (op.max_emit_tokens==1, allow_spec==false!)
            o2 = sched.execute_request(r, p, [&](const std::string& s) { t2 += s; return true; }, nullptr);
        }
    });

    CHECK(o1.http_status == 200);
    CHECK(o1.stats.completion_tokens == 4);
    CHECK(o1.stats.finish_reason == "length");
    CHECK(t1 == expected_seq(31, 4));

    CHECK(o2.http_status == 200);
    CHECK(o2.stats.completion_tokens == 2);
    CHECK(o2.stats.finish_reason == "length");
    CHECK(t2 == expected_seq(32, 2));

    // Verify slot with rem_budget==1 got max_emit_tokens==1 & allow_spec==false
    auto plans = runner.snapshot_plans();
    bool saw_rem1_no_spec = false;
    for (const auto& p : plans) {
        if (!p.any_prefill && p.spec_draft_k > 0) {
            for (const auto& op : p.seq_ops) {
                if (op.max_emit_tokens == 1) {
                    CHECK(!op.allow_spec);
                    saw_rem1_no_spec = true;
                }
            }
        }
    }
    CHECK(saw_rem1_no_spec);
    CHECK(runner.active_slots.load() == 0);
    sched.stop();
    std::printf("  [PASS] test_mid_burst_max_tokens_clamp\n");
}

// ============================================================================
// Test 4: Mid-Burst `stop_matched` & `cancelled` Isolation
// ============================================================================
static void test_mid_burst_stop_and_cancel() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.supports_batch_speculation   = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;
    caps.recommended_b_tok            = 512;

    MockSpecRunner runner(caps);
    runner.burst_emit_override = 4;
    runner.step_delay_ms       = 3;

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    IngressSubmitOutcome o_stop, o_cancel, o_ok;
    std::string t_stop, t_cancel, t_ok;
    run_synchronized_batch(sched, runner, 3, [&](int i) {
        RequestProgress prog;
        if (i == 0) {
            // Slot A: stop_matched on 3rd piece (mid-burst of 4 tokens)
            GenerateRequest r = make_req(41, 40);
            int seen = 0;
            o_stop = sched.execute_request(
                r, prog,
                [&](const std::string& p) {
                    t_stop += p;
                    if (++seen == 3) {
                        prog.stop_matched.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                }, nullptr);
        } else if (i == 1) {
            // Slot B: client cancel on 2nd piece (mid-burst)
            GenerateRequest r = make_req(42, 40);
            int seen = 0;
            o_cancel = sched.execute_request(
                r, prog,
                [&](const std::string& p) {
                    t_cancel += p;
                    if (++seen == 2) {
                        prog.cancelled.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                }, nullptr);
        } else {
            // Slot C: healthy request must complete full 12 tokens unaffected!
            GenerateRequest r = make_req(43, 12);
            o_ok = sched.execute_request(
                r, prog, [&](const std::string& p) { t_ok += p; return true; }, nullptr);
        }
    });

    CHECK(o_stop.reject == IngressRejectKind::kNone);
    CHECK(o_stop.http_status == 200);
    CHECK(o_stop.stats.finish_reason == "stop");
    CHECK(o_stop.stats.completion_tokens == 3);
    CHECK(t_stop == expected_seq(41, 3));

    CHECK(o_cancel.reject == IngressRejectKind::kCancelled499);
    CHECK(o_cancel.http_status == 499);

    CHECK(o_ok.reject == IngressRejectKind::kNone);
    CHECK(o_ok.http_status == 200);
    CHECK(t_ok == expected_seq(43, 12));

    CHECK(runner.admitted.load() == runner.released.load());
    CHECK(runner.active_slots.load() == 0);
    sched.stop();
    std::printf("  [PASS] test_mid_burst_stop_and_cancel\n");
}

// ============================================================================
// Test 5: Mid-Burst EOS Flag Placement (`kTokFlagEos | kTokFlagFinish` ONLY on final token)
// ============================================================================
static void test_mid_burst_eos_placement() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.supports_batch_speculation   = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.context_pool_tokens          = 65536;
    caps.total_kv_pages               = 128;
    caps.recommended_b_tok            = 512;

    // 5a: out.hit_eos = true with 3 normal tokens emitted -> ALL 3 delivered, finish_reason == "stop"
    {
        MockSpecRunner runner(caps);
        runner.burst_emit_override   = 5;
        runner.eos_at_emit_idx       = 2; // Emits tokens 0, 1, 2 and marks hit_eos=true on final token 2
        runner.set_hit_eos_flag_only = true;
        runner.step_delay_ms         = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        IngressSubmitOutcome o1, o2;
        std::string t1, t2;
        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress p;
            if (i == 0) {
                GenerateRequest r = make_req(51, 20);
                o1 = sched.execute_request(r, p, [&](const std::string& s) { t1 += s; return true; }, nullptr);
            } else {
                GenerateRequest r = make_req(52, 20);
                o2 = sched.execute_request(r, p, [&](const std::string& s) { t2 += s; return true; }, nullptr);
            }
        });

        // Prefill emits 1 token, decode burst emits 3 tokens (idx 0, 1, 2 with hit_eos on final token) => 4 total!
        CHECK(o1.http_status == 200 && o1.stats.finish_reason == "stop");
        CHECK(o1.stats.completion_tokens == 4);
        CHECK(t1 == expected_seq(51, 4));
        CHECK(o2.http_status == 200 && o2.stats.finish_reason == "stop");
        CHECK(o2.stats.completion_tokens == 4);
        CHECK(t2 == expected_seq(52, 4));
        CHECK(runner.active_slots.load() == 0);
        sched.stop();
    }

    // 5b: kSpecMockEos token at index 1 inside burst -> stops at EOS, does NOT emit trailing tokens
    {
        MockSpecRunner runner(caps);
        runner.burst_emit_override   = 5;
        runner.eos_at_emit_idx       = 1;
        runner.set_hit_eos_flag_only = false;
        runner.step_delay_ms         = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        IngressSubmitOutcome o1, o2;
        std::string t1, t2;
        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress p;
            if (i == 0) {
                GenerateRequest r = make_req(53, 20);
                o1 = sched.execute_request(r, p, [&](const std::string& s) { t1 += s; return true; }, nullptr);
            } else {
                GenerateRequest r = make_req(54, 20);
                o2 = sched.execute_request(r, p, [&](const std::string& s) { t2 += s; return true; }, nullptr);
            }
        });

        // Prefill emits 1 token, decode emits 1 non-EOS + 1 EOS => 2 visible pieces, 3 gen_n, finish_reason="stop"
        CHECK(o1.http_status == 200 && o1.stats.finish_reason == "stop");
        CHECK(t1 == expected_seq(53, 2));
        CHECK(o2.http_status == 200 && o2.stats.finish_reason == "stop");
        CHECK(t2 == expected_seq(54, 2));
        CHECK(runner.active_slots.load() == 0);
        sched.stop();
    }

    std::printf("  [PASS] test_mid_burst_eos_placement\n");
}

// ============================================================================
// Test 6: P0-6 Speculative KV Page Accounting (`out.pages_allocated` Lease Sync)
// ============================================================================
static void test_p06_spec_pages_allocated_sync() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.supports_batch_speculation   = true;
    caps.max_slots_hardware           = 8;
    caps.max_slots_configured         = 8;
    caps.kv_page_tokens               = 512;
    caps.context_pool_tokens          = 2048;
    caps.total_kv_pages               = 4; // Tight 4-page pool!
    caps.recommended_b_tok            = 512;

    MockSpecRunner runner(caps);
    runner.force_pages_allocated = 3; // Runner reports 3 physical lookahead pages per slot while cur_pos < 512!
    runner.step_delay_ms         = 4;

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    std::atomic<int> peak_kv_used{0};
    std::atomic<bool> stop_watch{false};
    std::thread watcher([&]() {
        while (!stop_watch.load(std::memory_order_acquire)) {
            const int u = sched.telemetry_snapshot().kv_pages_used;
            int prev = peak_kv_used.load(std::memory_order_relaxed);
            while (u > prev && !peak_kv_used.compare_exchange_weak(prev, u)) {}
            std::this_thread::yield();
        }
    });

    // Two concurrent slots each needing 1 logical page (prompt=8) but reporting pages_allocated=3:
    // Combined 3 + 3 = 6 > 4 total_kv_pages -> P0-6 sync MUST trigger graceful "length" eviction on newest slot
    // AND never let leased pages exceed total_kv_pages (4)!
    IngressSubmitOutcome o1, o2;
    std::string t1, t2;
    run_synchronized_batch(sched, runner, 2, [&](int i) {
        RequestProgress p;
        if (i == 0) {
            GenerateRequest r = make_req(61, 16, "PROMPT_LEN=8");
            o1 = sched.execute_request(r, p, [&](const std::string& s) { t1 += s; return true; }, nullptr);
        } else {
            GenerateRequest r = make_req(62, 16, "PROMPT_LEN=8");
            o2 = sched.execute_request(r, p, [&](const std::string& s) { t2 += s; return true; }, nullptr);
        }
    });
    stop_watch.store(true, std::memory_order_release);
    watcher.join();

    CHECK(o1.http_status == 200);
    CHECK(o2.http_status == 200);
    // At least one slot must have had its pages_leased raised to 3 (so peak kv_pages_used >= 3 and <= 4)
    CHECK(peak_kv_used.load() >= 3);
    CHECK(peak_kv_used.load() <= 4);
    // Because 3 + 3 > 4, at least one slot was finished early with "length" when the second grew to 3
    CHECK(o1.stats.finish_reason == "length" || o2.stats.finish_reason == "length");
    CHECK(runner.active_slots.load() == 0);

    // Also verify rebind_runner resets spec telemetry counters cleanly
    sched.begin_drain_and_wait();
    sched.rebind_runner(&runner, cfg);
    sched.end_drain();
    auto post_rebind = sched.telemetry_snapshot();
    CHECK(post_rebind.batch_spec_rounds == 0);
    CHECK(post_rebind.batch_spec_drafted == 0);
    CHECK(post_rebind.batch_spec_accepted == 0);
    CHECK(post_rebind.batch_spec_mean_accept() == 0.0);

    sched.stop();
    std::printf("  [PASS] test_p06_spec_pages_allocated_sync (peak_kv_used=%d)\n", peak_kv_used.load());
}

} // namespace

int main() {
    std::printf("Running test_batch_scheduler_spec (PR #39 L0)...\n");
    test_adaptive_policy_and_env();
    test_live_plan_policy_and_telemetry();
    test_mid_burst_max_tokens_clamp();
    test_mid_burst_stop_and_cancel();
    test_mid_burst_eos_placement();
    test_p06_spec_pages_allocated_sync();
    std::printf("ALL test_batch_scheduler_spec TESTS PASSED!\n");
    return 0;
}
