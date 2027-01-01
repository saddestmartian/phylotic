// Pure C++20 L0 Unit Test for PR #39 Batched Speculation Scheduler Seam
// (`tests/test_batch_scheduler_spec.cpp`) — ZERO CUDA headers!
//
// Covers (§6.2 L0):
//   1. Adaptive `spec_draft_k` policy & env helpers:
//      c=0 -> 0, c=1..4 -> 7 (keeps draining batch straggler speculative!), c=5..8 -> 3,
//      c=9..16 -> 0 (auto-disable), prefill-mixed -> 0, OPTC_BATCH_SPEC=0 -> 0,
//      env clamps [2..8], 4*(K+1)<=32, 8*(K+1)<=32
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
    std::atomic<bool> force_eos_next{false};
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
                if (!op.is_prefill && force_eos_next.load(std::memory_order_acquire)) {
                    out.emitted_tokens[out.n_emitted++] = kSpecMockEos;
                    out.hit_eos = true;
                    sd.cur_pos += 1;
                    res.decode_tokens_emitted += 1;
                    break;
                }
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
    CHECK(caps.batch_spec_default_on == true);
    CHECK(caps.batch_spec_auto_max_slots == 8);
    CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 0);
    CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::Auto);
    CHECK(optc_batch_spec_enabled());
    CHECK(optc_batch_spec_k_low_override() == -1);
    CHECK(optc_batch_spec_k_high_override() == -1);

    // Even ForceOn must NOT enable a runner with supports_batch_speculation == false
    {
        ScopedEnv on("OPTC_BATCH_SPEC", "1");
        CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::ForceOn);
        CHECK(!optc_batch_spec_is_active_for_caps(caps));
        CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 0);
    }

    caps.supports_batch_speculation = true;
    // c=0 -> 0
    CHECK(compute_adaptive_batch_spec_k(caps, 0, 0) == 0);
    // c=1..4 -> 7 (draining batch straggler stays speculative!)
    for (int c = 1; c <= 4; ++c) {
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
    // n_active_slots > eff_max_spec_slots -> 0 even when n_decode_ops <= 8 (including n_decode_ops == 1!)
    CHECK(compute_adaptive_batch_spec_k(caps, 8, 0, 8) == 3);
    CHECK(compute_adaptive_batch_spec_k(caps, 8, 0, 9) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 4, 0, 9) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 1, 0, 9) == 0);

    // Prefill-mixed -> 0 (including n_decode_ops == 1)
    CHECK(compute_adaptive_batch_spec_k(caps, 1, 1) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 2, 1) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 4, 512) == 0);
    CHECK(compute_adaptive_batch_spec_k(caps, 8, 64) == 0);

    // OPTC_BATCH_SPEC ForceOff variants: "0", "off", "false", "no" (case-insensitive + whitespace)
    for (const char* v : {"0", "off", "OFF", "Off", "false", "FALSE", "no", "NO", " off "}) {
        ScopedEnv off("OPTC_BATCH_SPEC", v);
        CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::ForceOff);
        CHECK(!optc_batch_spec_enabled());
        CHECK(!optc_batch_spec_is_active_for_caps(caps));
        CHECK(compute_adaptive_batch_spec_k(caps, 1, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(caps, 2, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 0);
    }
    CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::Auto);
    CHECK(optc_batch_spec_enabled());

    // OPTC_BATCH_SPEC ForceOn variants: "1", "on", "true", "yes" (case-insensitive + whitespace)
    for (const char* v : {"1", "on", "ON", "On", "true", "TRUE", "yes", "YES", " true "}) {
        ScopedEnv on("OPTC_BATCH_SPEC", v);
        CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::ForceOn);
        CHECK(optc_batch_spec_enabled());
        CHECK(optc_batch_spec_is_active_for_caps(caps));
        CHECK(compute_adaptive_batch_spec_k(caps, 3, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 3);
    }

    // OPTC_BATCH_SPEC Auto variants: "", "auto", "AUTO" + batch_spec_default_on + batch_spec_auto_max_slots
    {
        BatchCapabilities opt_in_caps = caps;
        opt_in_caps.batch_spec_default_on = false;
        for (const char* v : {"", "auto", "AUTO", " Auto "}) {
            ScopedEnv a("OPTC_BATCH_SPEC", v);
            CHECK(optc_batch_spec_env_mode() == BatchSpecEnvMode::Auto);
            CHECK(!optc_batch_spec_is_active_for_caps(opt_in_caps));
            CHECK(compute_adaptive_batch_spec_k(opt_in_caps, 2, 0) == 0);
            CHECK(compute_adaptive_batch_spec_k(opt_in_caps, 4, 0) == 0);
        }
        // ForceOn overrides batch_spec_default_on=false when supports_batch_speculation=true
        for (const char* v : {"1", "on", "true", "yes"}) {
            ScopedEnv on("OPTC_BATCH_SPEC", v);
            CHECK(optc_batch_spec_is_active_for_caps(opt_in_caps));
            CHECK(compute_adaptive_batch_spec_k(opt_in_caps, 3, 0) == 7);
            CHECK(compute_adaptive_batch_spec_k(opt_in_caps, 8, 0) == 3);
        }
    }
    {
        // Qwen4-style Auto cap: c<=3 in Auto, c<=8 in ForceOn
        BatchCapabilities qwen_caps = caps;
        qwen_caps.batch_spec_default_on     = true;
        qwen_caps.batch_spec_max_slots      = 8;
        qwen_caps.batch_spec_auto_max_slots = 3;
        {
            ScopedEnv a("OPTC_BATCH_SPEC", "auto");
            CHECK(optc_batch_spec_effective_max_slots(qwen_caps) == 3);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 2, 0) == 7);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 3, 0) == 7);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 4, 0) == 0);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 3, 0, 4) == 0);
        }
        {
            ScopedEnv on("OPTC_BATCH_SPEC", "on");
            CHECK(optc_batch_spec_effective_max_slots(qwen_caps) == 8);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 4, 0) == 7);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 8, 0) == 3);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 9, 0) == 0);
        }
        {
            ScopedEnv a("OPTC_BATCH_SPEC", "");
            ScopedEnv ms("OPTC_BATCH_SPEC_MAX_SLOTS", "6");
            CHECK(optc_batch_spec_effective_max_slots(qwen_caps) == 6);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 6, 0) == 3);
            CHECK(compute_adaptive_batch_spec_k(qwen_caps, 7, 0) == 0);
        }
        {
            BatchCapabilities single_auto_caps = caps;
            single_auto_caps.batch_spec_auto_max_slots = 1;
            ScopedEnv a("OPTC_BATCH_SPEC", "");
            ScopedEnv ms("OPTC_BATCH_SPEC_MAX_SLOTS", "");
            CHECK(optc_batch_spec_effective_max_slots(single_auto_caps) == 1);
            CHECK(compute_adaptive_batch_spec_k(single_auto_caps, 1, 0) == 7);
            CHECK(compute_adaptive_batch_spec_k(single_auto_caps, 2, 0) == 0);
            ScopedEnv on("OPTC_BATCH_SPEC", "on");
            CHECK(optc_batch_spec_effective_max_slots(single_auto_caps) == 8);
        }
    }

    // OPTC_BATCH_SPEC_MAX_SLOTS clamped to [2..32]; effective max slots also bounded by caps.batch_spec_max_slots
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
        CHECK(optc_batch_spec_max_slots(8) == 20);
        CHECK(optc_batch_spec_effective_max_slots(caps) == 8);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 3);
        CHECK(compute_adaptive_batch_spec_k(caps, 9, 0) == 0);
    }
    {
        ScopedEnv ms64("OPTC_BATCH_SPEC_MAX_SLOTS", "64");
        CHECK(optc_batch_spec_max_slots(8) == 32);
        BatchCapabilities wide_caps = caps;
        wide_caps.batch_spec_max_slots = 32;
        CHECK(optc_batch_spec_effective_max_slots(wide_caps) == 32);
        CHECK(optc_batch_spec_effective_max_slots(caps) == 8);
    }

    // OPTC_BATCH_SPEC_K_LOW clamped so 4*(K+1) <= 32 (K <= 7), K_HIGH clamped so 8*(K+1) <= 32 (K <= 3)
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "15");
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "9");
        CHECK(optc_batch_spec_k_low_override() == 7);
        CHECK(optc_batch_spec_k_high_override() == 3);
        CHECK(optc_batch_spec_k_low(7) == 7);
        CHECK(optc_batch_spec_k_high(3) == 3);
        CHECK(compute_adaptive_batch_spec_k(caps, 1, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 4, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 8, 0) == 3);
    }
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "5");
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "2");
        CHECK(optc_batch_spec_k_low_override() == 5);
        CHECK(optc_batch_spec_k_high_override() == 2);
        CHECK(compute_adaptive_batch_spec_k(caps, 1, 0) == 5);
        CHECK(compute_adaptive_batch_spec_k(caps, 3, 0) == 5);
        CHECK(compute_adaptive_batch_spec_k(caps, 6, 0) == 2);
    }
    // OPTC_BATCH_SPEC_K_LOW=0 disables c=1..4 while c=5..8 still runs
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "0");
        CHECK(optc_batch_spec_k_low_override() == 0);
        CHECK(optc_batch_spec_k_high_override() == -1);
        CHECK(optc_batch_spec_k_low(7) == 0);
        for (int c = 1; c <= 4; ++c) {
            CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 0);
        }
        for (int c = 5; c <= 8; ++c) {
            CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 3);
        }
    }
    // OPTC_BATCH_SPEC_K_HIGH=0 disables c=5..8 while c=1..4 still runs
    {
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "0");
        CHECK(optc_batch_spec_k_low_override() == -1);
        CHECK(optc_batch_spec_k_high_override() == 0);
        CHECK(optc_batch_spec_k_high(3) == 0);
        for (int c = 1; c <= 4; ++c) {
            CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 7);
        }
        for (int c = 5; c <= 8; ++c) {
            CHECK(compute_adaptive_batch_spec_k(caps, c, 0) == 0);
        }
    }
    // Single-source-of-truth `batch_spec_max_k_c1` (Qwen4: c=1 -> 7, c=2..4 -> 4) & `batch_spec_min_decode_ops = 2` (Nano)
    {
        BatchCapabilities q4_caps = caps;
        q4_caps.batch_spec_max_k_low  = 4;
        q4_caps.batch_spec_max_k_high = 3;
        q4_caps.batch_spec_max_k_c1   = 7;
        CHECK(compute_adaptive_batch_spec_k(q4_caps, 1, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(q4_caps, 2, 0) == 4);
        CHECK(compute_adaptive_batch_spec_k(q4_caps, 4, 0) == 4);
        CHECK(compute_adaptive_batch_spec_k(q4_caps, 5, 0) == 3);
        {
            ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "0");
            CHECK(compute_adaptive_batch_spec_k(q4_caps, 1, 0) == 0);
        }
        {
            ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "3");
            CHECK(compute_adaptive_batch_spec_k(q4_caps, 1, 0) == 3);
        }
        BatchCapabilities nano_caps = caps;
        nano_caps.batch_spec_min_decode_ops = 2;
        CHECK(compute_adaptive_batch_spec_k(nano_caps, 1, 0) == 0);
        CHECK(compute_adaptive_batch_spec_k(nano_caps, 2, 0) == 7);
    }
    // Invalid / negative env strings fall back to -1 (unset sentinel)
    {
        ScopedEnv kl("OPTC_BATCH_SPEC_K_LOW", "-1");
        ScopedEnv kh("OPTC_BATCH_SPEC_K_HIGH", "abc");
        CHECK(optc_batch_spec_k_low_override() == -1);
        CHECK(optc_batch_spec_k_high_override() == -1);
        CHECK(compute_adaptive_batch_spec_k(caps, 3, 0) == 7);
        CHECK(compute_adaptive_batch_spec_k(caps, 6, 0) == 3);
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
        CHECK(snap.batch_spec_accept_rate() > 0.0 && snap.batch_spec_accept_rate() <= 1.0);

        const std::string js = snap.to_json();
        JsonVal root;
        CHECK(parse_json_root_public(js, root));
        CHECK(root.get("batch_spec_rounds") != nullptr);
        CHECK(root.get("batch_spec_drafted") != nullptr);
        CHECK(root.get("batch_spec_accepted") != nullptr);
        CHECK(root.get("batch_spec_mean_accept") != nullptr);
        CHECK(root.get("batch_spec_accept_rate") != nullptr);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_rounds")->num) == snap.batch_spec_rounds);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_drafted")->num) == snap.batch_spec_drafted);
        CHECK(static_cast<uint64_t>(root.get("batch_spec_accepted")->num) == snap.batch_spec_accepted);
        CHECK(std::fabs(root.get("batch_spec_accept_rate")->num - snap.batch_spec_accept_rate()) < 1e-2);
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

// ============================================================================
// Test 7: All-Ineligible Decode Batch Stays on Fast Bucketed CUDA-Graph Path
//         (rem_budget == 1 or penalties active -> spec_draft_k == 0 && padded_bucket > 0)
// ============================================================================
static void test_all_ineligible_decode_uses_bucketed_graph() {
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

    // 7a: All 3 decode slots have max_tokens=2 -> prefill emits 1, decode step has rem_budget==1 on ALL slots
    {
        MockSpecRunner runner(caps);
        runner.step_delay_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<IngressSubmitOutcome> outs(3);
        run_synchronized_batch(sched, runner, 3, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(70 + i), 2);
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog, [](const std::string&) { return true; }, nullptr);
        });

        for (int i = 0; i < 3; ++i) {
            CHECK(outs[static_cast<size_t>(i)].http_status == 200);
            CHECK(outs[static_cast<size_t>(i)].stats.completion_tokens == 2);
        }
        bool saw_c3_decode = false;
        for (const auto& p : runner.snapshot_plans()) {
            if (!p.any_prefill && p.n_decode_ops == 3) {
                CHECK(p.spec_draft_k == 0);
                CHECK(p.spec_policy_b == 1);
                CHECK(p.padded_bucket == select_batch_graph_bucket(3));
                CHECK(p.padded_bucket > 0);
                for (const auto& op : p.seq_ops) {
                    CHECK(op.max_emit_tokens == 1);
                    CHECK(!op.allow_spec);
                }
                saw_c3_decode = true;
            }
        }
        CHECK(saw_c3_decode);
        CHECK(sched.telemetry_snapshot().batch_spec_rounds == 0);
        sched.stop();
    }

    // 7b: All 3 decode slots have penalties active -> spec_draft_k == 0 && padded_bucket == 4
    {
        MockSpecRunner runner(caps);
        runner.step_delay_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<IngressSubmitOutcome> outs(3);
        run_synchronized_batch(sched, runner, 3, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(73 + i), 8);
            if (i == 0) {
                r.presence_penalty = 0.5f;
                r.has_presence_penalty = true;
            } else if (i == 1) {
                r.frequency_penalty = 0.25f;
                r.has_frequency_penalty = true;
            } else {
                r.repetition_penalty = 1.15f;
                r.has_repetition_penalty = true;
            }
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog, [](const std::string&) { return true; }, nullptr);
        });

        for (int i = 0; i < 3; ++i) {
            CHECK(outs[static_cast<size_t>(i)].http_status == 200);
            CHECK(outs[static_cast<size_t>(i)].stats.completion_tokens == 8);
        }
        bool saw_c3_penalty_decode = false;
        for (const auto& p : runner.snapshot_plans()) {
            if (!p.any_prefill && p.n_decode_ops == 3) {
                CHECK(p.spec_draft_k == 0);
                CHECK(p.spec_policy_b == 1);
                CHECK(p.padded_bucket == select_batch_graph_bucket(3));
                CHECK(p.padded_bucket > 0);
                for (const auto& op : p.seq_ops) CHECK(!op.allow_spec);
                saw_c3_penalty_decode = true;
            }
        }
        CHECK(saw_c3_penalty_decode);
        CHECK(sched.telemetry_snapshot().batch_spec_rounds == 0);
        sched.stop();
    }

    // 7c: Mixed batch (2 penalty slots + 1 clean slot) -> spec runs with allow_spec=true ONLY on clean slot
    {
        MockSpecRunner runner(caps);
        runner.step_delay_ms = 2;
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<IngressSubmitOutcome> outs(3);
        run_synchronized_batch(sched, runner, 3, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(76 + i), 10);
            if (i < 2) {
                r.presence_penalty = 0.4f;
                r.has_presence_penalty = true;
            }
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog, [](const std::string&) { return true; }, nullptr);
        });

        for (int i = 0; i < 3; ++i) {
            CHECK(outs[static_cast<size_t>(i)].http_status == 200);
        }
        bool saw_mixed_spec = false;
        for (const auto& p : runner.snapshot_plans()) {
            if (!p.any_prefill && p.n_decode_ops == 3 && p.spec_draft_k > 0) {
                int n_allow = 0;
                for (const auto& op : p.seq_ops) {
                    if (op.allow_spec) ++n_allow;
                }
                CHECK(p.spec_draft_k == 7);
                CHECK(p.padded_bucket == 0);
                CHECK(n_allow == 1);
                saw_mixed_spec = true;
            }
        }
        CHECK(saw_mixed_spec);
        sched.stop();
    }

    std::printf("  [PASS] test_all_ineligible_decode_uses_bucketed_graph\n");
}

// ============================================================================
// Test 8: 9 Active Slots with >=1 Backpressured (ring full -> 2..8 scheduled) => spec_draft_k == 0
// ============================================================================
static void test_nine_active_one_backpressured_disables_spec() {
    ScopedEnv e0("OPTC_BATCH_SPEC", "1");
    BatchCapabilities caps;
    caps.supports_continuous_batching = true;
    caps.supports_solo_promotion      = false;
    caps.supports_batch_speculation   = true;
    caps.max_slots_hardware           = 16;
    caps.max_slots_configured         = 16;
    caps.context_pool_tokens          = 524288;
    caps.total_kv_pages               = 1024;
    caps.recommended_b_tok            = 512;

    MockSpecRunner runner(caps);
    runner.burst_emit_override = 16; // Rapidly fills the stalled slot's 4096-entry SpscTokenRing in ~257 steps!
    runner.step_delay_ms       = 0;

    std::atomic<bool> hold_slow{true};
    std::atomic<bool> timed_out{false};
    std::atomic<bool> saw_backpressured_of_9{false};

    runner.on_step_hook = [&](const BatchStepPlan& plan) {
        bool any_pf = false;
        for (const auto& op : plan.seq_ops) {
            if (op.is_prefill) any_pf = true;
        }
        if (any_pf || saw_backpressured_of_9.load(std::memory_order_acquire)) {
            return;
        }
        const int live_active = runner.active_slots.load(std::memory_order_acquire);
        if (live_active == 9 && plan.n_decode_ops >= 2 && plan.n_decode_ops <= 8) {
            // 9 active slots running with >=1 ring-full/backpressured (2..8 scheduled) -> MUST auto-disable spec!
            CHECK(plan.spec_draft_k == 0);
            CHECK(plan.spec_policy_b == 1);
            CHECK(plan.padded_bucket == select_batch_graph_bucket(plan.n_decode_ops));
            for (const auto& op : plan.seq_ops) CHECK(!op.allow_spec);
            saw_backpressured_of_9.store(true, std::memory_order_release);
            runner.force_eos_next.store(true, std::memory_order_release);
            hold_slow.store(false, std::memory_order_release);
        } else if (live_active == 9 && plan.n_decode_ops <= 1) {
            // Under heavy CPU contention multiple worker rings may fill simultaneously; yield briefly
            // so non-stalled workers drain before burning decode budget.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };

    BatchSchedulerConfig cfg;
    cfg.max_slots              = 16;
    cfg.slow_client_timeout_ms = 10000;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    std::vector<IngressSubmitOutcome> outs(9);
    run_synchronized_batch(sched, runner, 9, [&](int i) {
        RequestProgress prog;
        // High max_tokens budget ensures non-stalled slots never finish before slot 0's ring fills.
        GenerateRequest r = make_req(static_cast<uint64_t>(80 + i), 32768);
        outs[static_cast<size_t>(i)] = sched.execute_request(
            r, prog,
            [&, i](const std::string&) {
                if (i == 0 && hold_slow.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (hold_slow.load(std::memory_order_acquire)) {
                        if (std::chrono::steady_clock::now() >= deadline) {
                            timed_out.store(true, std::memory_order_release);
                            hold_slow.store(false, std::memory_order_release);
                            runner.force_eos_next.store(true, std::memory_order_release);
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                return true;
            }, nullptr);
    });

    CHECK(!timed_out.load(std::memory_order_acquire));
    CHECK(saw_backpressured_of_9.load(std::memory_order_acquire));
    for (int i = 0; i < 9; ++i) {
        CHECK(outs[static_cast<size_t>(i)].http_status == 200);
    }
    CHECK(runner.active_slots.load() == 0);
    sched.stop();
    std::printf("  [PASS] test_nine_active_one_backpressured_disables_spec\n");
}

// ============================================================================
// Test 9: Mid-Burst Prefill Arrival (c=2 spec -> 3rd arrives -> prefill K=0 -> c=3 resumes spec)
// ============================================================================
static void test_mid_burst_prefill_arrival_and_resume() {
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
    runner.step_delay_ms = 3;

    std::atomic<bool> launch_third{false};
    std::atomic<bool> third_queued{false};
    runner.on_step_hook = [&](const BatchStepPlan& plan) {
        bool any_pf = false;
        for (const auto& op : plan.seq_ops) {
            if (op.is_prefill) any_pf = true;
        }
        if (!any_pf && plan.n_decode_ops == 2 && plan.spec_draft_k == 7) {
            if (!launch_third.exchange(true, std::memory_order_acq_rel)) {
                // Hold briefly until 3rd thread starts submitting so it arrives while slots 0 & 1 are mid-burst!
                for (int w = 0; w < 200 && !third_queued.load(std::memory_order_acquire); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }
    };

    BatchSchedulerConfig cfg;
    cfg.max_slots = 8;
    BatchScheduler sched(&runner, cfg);
    sched.start();

    IngressSubmitOutcome o3;
    std::string t3;
    std::thread third_th([&]() {
        while (!launch_third.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        third_queued.store(true, std::memory_order_release);
        RequestProgress p3;
        GenerateRequest r3 = make_req(93, 18, "PROMPT_LEN=16");
        o3 = sched.execute_request(r3, p3, [&](const std::string& s) { t3 += s; return true; }, nullptr);
    });

    std::vector<IngressSubmitOutcome> outs(2);
    std::vector<std::string> texts(2);
    run_synchronized_batch(sched, runner, 2, [&](int i) {
        RequestProgress prog;
        GenerateRequest r = make_req(static_cast<uint64_t>(91 + i), 36, "PROMPT_LEN=8");
        outs[static_cast<size_t>(i)] = sched.execute_request(
            r, prog, [&](const std::string& s) { texts[static_cast<size_t>(i)] += s; return true; }, nullptr);
    });
    third_th.join();

    CHECK(outs[0].http_status == 200 && texts[0] == expected_seq(91, 36));
    CHECK(outs[1].http_status == 200 && texts[1] == expected_seq(92, 36));
    CHECK(o3.http_status == 200 && t3 == expected_seq(93, 18));

    // Verify exact 3-phase transition in recorded plans:
    //   phase 1: pure decode c=2 with spec_draft_k==7
    //   phase 2: mixed prefill+decode with spec_draft_k==0
    //   phase 3: pure decode c=3 resuming spec_draft_k==7, padded_bucket==0
    int phase = 0;
    for (const auto& p : runner.snapshot_plans()) {
        if (phase == 0 && !p.any_prefill && p.n_decode_ops == 2 && p.spec_draft_k == 7) {
            CHECK(p.padded_bucket == 0);
            phase = 1;
        } else if (phase == 1 && p.any_prefill && p.n_decode_ops == 2) {
            CHECK(p.spec_draft_k == 0);
            CHECK(p.spec_policy_b == 1);
            CHECK(p.padded_bucket == 0);
            phase = 2;
        } else if (phase == 2 && !p.any_prefill && p.n_decode_ops == 3) {
            CHECK(p.spec_draft_k == 7);
            CHECK(p.spec_policy_b == 8);
            CHECK(p.padded_bucket == 0);
            phase = 3;
            break;
        }
    }
    CHECK(phase == 3);
    CHECK(runner.active_slots.load() == 0);
    sched.stop();
    std::printf("  [PASS] test_mid_burst_prefill_arrival_and_resume\n");
}

// ============================================================================
// Test 10: `batch_spec_accept_rate` + Live `/v1/telemetry` Formatting Parity
// ============================================================================
static std::string http_get_loopback(int port, const std::string& path) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port   = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    size_t sent = 0;
    while (sent < req.size()) {
        int n = send(cs, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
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

static void test_telemetry_accept_rate_and_http_parity() {
    // 10a: Direct BatchTelemetrySnapshot math + to_json()
    {
        BatchTelemetrySnapshot s;
        CHECK(s.batch_spec_mean_accept() == 0.0);
        CHECK(s.batch_spec_accept_rate() == 0.0);
        s.batch_spec_rounds   = 10;
        s.batch_spec_drafted  = 80;
        s.batch_spec_accepted = 52;
        CHECK(std::fabs(s.batch_spec_mean_accept() - 5.2) < 1e-9);
        CHECK(std::fabs(s.batch_spec_accept_rate() - 0.65) < 1e-9);
        const std::string js = s.to_json();
        CHECK(js.find("\"batch_spec_mean_accept\":5.200") != std::string::npos);
        CHECK(js.find("\"batch_spec_accept_rate\":0.650") != std::string::npos);
    }

    // 10b: Live OptcHttpServer `/v1/telemetry` vs `BatchTelemetrySnapshot::to_json()` parity
    {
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
        runner.step_delay_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(100 + i), 12);
            auto out = sched.execute_request(r, prog, [](const std::string&) { return true; }, nullptr);
            CHECK(out.http_status == 200);
        });

        OptcHttpServer srv(
            "mock-spec-model",
            [](const GenerateRequest&, TokenCallback) -> GenerateStats { return {}; },
            "dense_hybrid");
        srv.set_batch_ingress(&sched);
        CHECK(srv.bind_and_listen("127.0.0.1", 0));
        const int port = srv.bound_port();
        std::thread srv_th([&]() { srv.serve_forever(); });

        const BatchTelemetrySnapshot snap = sched.telemetry_snapshot();
        CHECK(snap.batch_spec_rounds > 0);
        CHECK(snap.batch_spec_drafted > 0);
        CHECK(snap.batch_spec_accepted > 0);

        const std::string resp = http_get_loopback(port, "/v1/telemetry");
        CHECK(resp.find("HTTP/1.1 200") != std::string::npos);
        const size_t sep = resp.find("\r\n\r\n");
        CHECK(sep != std::string::npos);
        const std::string http_body = resp.substr(sep + 4);

        JsonVal snap_root, http_root;
        CHECK(parse_json_root_public(snap.to_json(), snap_root));
        CHECK(parse_json_root_public(http_body, http_root));

        for (const char* k : {"batch_spec_rounds", "batch_spec_drafted", "batch_spec_accepted",
                              "batch_spec_mean_accept", "batch_spec_accept_rate"}) {
            const JsonVal* sv = snap_root.get(k);
            const JsonVal* hv = http_root.get(k);
            CHECK(sv != nullptr && sv->kind == JsonVal::JNum);
            CHECK(hv != nullptr && hv->kind == JsonVal::JNum);
            CHECK(std::fabs(sv->num - hv->num) < 1e-6);
        }
        const double expected_rate =
            static_cast<double>(snap.batch_spec_accepted) / static_cast<double>(snap.batch_spec_drafted);
        CHECK(std::fabs(http_root.get("batch_spec_accept_rate")->num - expected_rate) < 1e-3);

        srv.stop();
        srv_th.join();
        sched.stop();
    }

    std::printf("  [PASS] test_telemetry_accept_rate_and_http_parity\n");
}

// ============================================================================
// Test 11: Straggler c=1 Drain Stays Speculative (+ Guards, Cancel & Cold SOLO Parity)
// ============================================================================
static void test_straggler_c1_drain_spec_and_guards() {
    // 11a: Heterogeneous c=4 batch (max_tokens = 4, 6, 8, 34 -> rem < 8 and rem == 1 clamping!)
    //      draining 4 -> 1 with full K=7 (`burst_emit_override = 8`):
    //      proves surviving c=1 straggler keeps spec_draft_k == 7, spec_policy_b == 8,
    //      padded_bucket == 0, exact text sequence parity, and clean rem==1 clamp!
    {
        ScopedEnv e0("OPTC_BATCH_SPEC", "1");
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = false;
        caps.supports_batch_speculation   = true;
        caps.batch_spec_max_k_low         = 4;
        caps.batch_spec_max_k_c1          = 7;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;
        caps.recommended_b_tok            = 512;

        MockSpecRunner runner(caps);
        runner.step_delay_ms       = 2;
        runner.burst_emit_override = 8; // Full K=7 (1 + 7 = 8 tok/step) to test rem < 8 & rem == 1 clamping!

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        // Slot 3 max_tokens = 34: prefill emits 1, then 4 full 8-tok bursts = 33, final step has rem == 1!
        const int lens[4] = {4, 6, 8, 34};
        std::array<IngressSubmitOutcome, 4> outs{};
        std::array<std::string, 4> texts{};
        run_synchronized_batch(sched, runner, 4, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(1100 + i), lens[i]);
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog,
                [&](const std::string& piece) {
                    texts[static_cast<size_t>(i)] += piece;
                    return true;
                },
                nullptr);
        });

        for (int i = 0; i < 4; ++i) {
            CHECK(outs[static_cast<size_t>(i)].http_status == 200);
            CHECK(outs[static_cast<size_t>(i)].stats.completion_tokens == lens[i]);
            CHECK(texts[static_cast<size_t>(i)] == expected_seq(static_cast<uint64_t>(1100 + i), lens[i]));
        }

        const auto plans = runner.snapshot_plans();
        int c1_spec_steps = 0;
        bool saw_c1_rem1_clamp = false;
        for (const auto& p : plans) {
            if (!p.any_prefill && p.n_decode_ops == 1) {
                CHECK(p.seq_ops.size() == 1);
                if (p.seq_ops[0].max_emit_tokens == 1) {
                    // Final 1-token tail must cleanly disable spec (`allow_spec == false`)
                    CHECK(p.seq_ops[0].allow_spec == false);
                    CHECK(p.spec_draft_k == 0);
                    saw_c1_rem1_clamp = true;
                } else {
                    CHECK(p.spec_draft_k == 7);
                    CHECK(p.spec_policy_b == 8);
                    CHECK(p.padded_bucket == 0);
                    CHECK(p.seq_ops[0].allow_spec == true);
                    ++c1_spec_steps;
                }
            }
        }
        CHECK(c1_spec_steps >= 2);
        CHECK(saw_c1_rem1_clamp);

        BatchTelemetrySnapshot snap = sched.telemetry_snapshot();
        for (int w = 0; w < 100 && (snap.active_slots != 0 || snap.queued_requests != 0); ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            snap = sched.telemetry_snapshot();
        }
        CHECK(snap.active_slots == 0 && snap.queued_requests == 0);
        CHECK(runner.admitted.load(std::memory_order_acquire) == runner.released.load(std::memory_order_acquire));
        sched.stop();
    }

    // 11b: Draining c=1 straggler mid-burst EOS inside K=7 burst -> exact stop finish_reason & token parity
    {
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
        runner.step_delay_ms       = 2;
        runner.burst_emit_override = 8;
        std::atomic<bool> saw_c1_eos_step{false};
        runner.on_step_hook = [&](const BatchStepPlan& plan) {
            if (!plan.seq_ops.empty() && plan.n_decode_ops == 1 && plan.spec_draft_k == 7) {
                runner.eos_at_emit_idx = 3; // EOS token at idx 3 inside K=7 c=1 burst -> 3 visible + 1 EOS then stop
                saw_c1_eos_step.store(true, std::memory_order_release);
            }
        };

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::array<IngressSubmitOutcome, 2> outs{};
        std::array<std::string, 2> texts{};
        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(1150 + i), (i == 0) ? 4 : 40);
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog,
                [&](const std::string& piece) {
                    texts[static_cast<size_t>(i)] += piece;
                    return true;
                },
                nullptr);
        });
        CHECK(saw_c1_eos_step.load(std::memory_order_acquire));
        CHECK(outs[0].http_status == 200 && outs[0].stats.completion_tokens == 4);
        CHECK(outs[1].http_status == 200 && outs[1].stats.finish_reason == "stop");
        CHECK(outs[1].stats.completion_tokens < 40 && outs[1].stats.completion_tokens > 4);
        // `kSpecMockEos` counts in completion_tokens (gen_n) without emitting visible text: visible == gen_n - 1
        CHECK(texts[1] == expected_seq(1151, outs[1].stats.completion_tokens - 1));
        CHECK(runner.admitted.load(std::memory_order_acquire) == runner.released.load(std::memory_order_acquire));
        sched.stop();
    }

    // 11c: Draining c=1 straggler with logprobs=true MUST disable speculation (spec_draft_k == 0, bucketed)
    {
        ScopedEnv e0("OPTC_BATCH_SPEC", "1");
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = false;
        caps.supports_batch_speculation   = true;
        caps.supports_batch_logprobs      = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;
        caps.recommended_b_tok            = 512;

        MockSpecRunner runner(caps);
        runner.step_delay_ms = 2;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::array<IngressSubmitOutcome, 2> outs{};
        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(1200 + i), (i == 0) ? 4 : 20);
            if (i == 1) {
                r.logprobs     = true;
                r.top_logprobs = 2;
            }
            outs[static_cast<size_t>(i)] =
                sched.execute_request(r, prog, [](const std::string&) { return true; }, nullptr);
        });
        CHECK(outs[0].http_status == 200 && outs[0].stats.completion_tokens == 4);
        CHECK(outs[1].http_status == 200 && outs[1].stats.completion_tokens == 20);

        const auto plans = runner.snapshot_plans();
        int c1_lp_steps = 0;
        for (const auto& p : plans) {
            if (!p.any_prefill && p.n_decode_ops == 1) {
                CHECK(p.spec_draft_k == 0);
                CHECK(p.spec_policy_b == 1);
                CHECK(p.seq_ops.size() == 1 && p.seq_ops[0].allow_spec == false);
                ++c1_lp_steps;
            }
        }
        CHECK(c1_lp_steps >= 5);
        sched.stop();
    }

    // 11d: Draining c=1 straggler mid-burst cancellation -> clean rollback, 499 status, 0 leaked slots
    {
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
        runner.step_delay_ms       = 2;
        runner.burst_emit_override = 8;

        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::array<IngressSubmitOutcome, 2> outs{};
        run_synchronized_batch(sched, runner, 2, [&](int i) {
            RequestProgress prog;
            GenerateRequest r = make_req(static_cast<uint64_t>(1300 + i), (i == 0) ? 4 : 64);
            int seen = 0;
            outs[static_cast<size_t>(i)] = sched.execute_request(
                r, prog,
                [&](const std::string&) -> bool {
                    ++seen;
                    if (i == 1 && seen >= 16) {
                        prog.cancelled.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                },
                nullptr);
        });
        CHECK(outs[0].http_status == 200 && outs[0].stats.completion_tokens == 4);
        CHECK(outs[1].reject == IngressRejectKind::kCancelled499);
        CHECK(outs[1].http_status == 499);
        BatchTelemetrySnapshot snap = sched.telemetry_snapshot();
        for (int w = 0; w < 100 && (snap.active_slots != 0 || snap.queued_requests != 0); ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            snap = sched.telemetry_snapshot();
        }
        CHECK(snap.active_slots == 0 && snap.queued_requests == 0);
        CHECK(runner.active_slots.load(std::memory_order_acquire) == 0);
        CHECK(runner.admitted.load(std::memory_order_acquire) == runner.released.load(std::memory_order_acquire));
        sched.stop();
    }

    // 11e: Cold c=1 request starting from IDLE STILL enters SOLO fast path (0 batch steps!)
    {
        ScopedEnv e0("OPTC_BATCH_SPEC", "1");
        BatchCapabilities caps;
        caps.supports_continuous_batching = true;
        caps.supports_solo_promotion      = true;
        caps.supports_batch_speculation   = true;
        caps.max_slots_hardware           = 8;
        caps.max_slots_configured         = 8;
        caps.context_pool_tokens          = 65536;
        caps.total_kv_pages               = 128;
        caps.recommended_b_tok            = 512;

        MockSpecRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 8;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        RequestProgress prog;
        GenerateRequest r = make_req(1400, 12);
        auto out = sched.execute_request(r, prog, [](const std::string&) { return true; }, nullptr);
        CHECK(out.http_status == 200);
        CHECK(runner.solo_entered.load(std::memory_order_acquire) == true);
        CHECK(runner.snapshot_plans().empty());
        sched.stop();
    }

    std::printf("  [PASS] test_straggler_c1_drain_spec_and_guards\n");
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
    test_all_ineligible_decode_uses_bucketed_graph();
    test_nine_active_one_backpressured_disables_spec();
    test_mid_burst_prefill_arrival_and_resume();
    test_telemetry_accept_rate_and_http_parity();
    test_straggler_c1_drain_spec_and_guards();
    std::printf("ALL test_batch_scheduler_spec TESTS PASSED!\n");
    return 0;
}
