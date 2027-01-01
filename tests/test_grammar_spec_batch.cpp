// Pure C++20 Unit Test Suite for Batched Grammar-Collapsed Speculation (TVD=0)
// + Nano K=31 Pure-Bridge Bucket (`tests/test_grammar_spec_batch.cpp`).
// ZERO CUDA headers; runs on CPU without touching GPU 0.
//
// Coverage:
//   1. `OPTC_BATCH_GRAMMAR_SPEC` & `OPTC_NANO_GRAMMAR_K31` whole-token case-insensitive bool parsing
//   2. `trim_grammar_spec_plan` & `clamp_batch_grammar_verify_rows` fair budget clamping (T<=16 & T<=32)
//   3. Multi-slot Protocol A coupled `TVD = 0` equivalence (c=4 all-JSON, c=8 all-JSON, c=4 mixed JSON+free)
//      across BOTH greedy (`T=0`) and stochastic (`T=0.7, top_p=0.95, top_k=20`) sampling
//   4. Live `BatchScheduler` integration:
//      - `c=2`/`c=4` all-JSON batch on Nano-like runner (`batch_spec_default_on=false`, `supports_response_format=true`)
//      - `c=4` mixed JSON + unconstrained batch (both `supports_batch_speculation=false` and `true`)
//      - `OPTC_BATCH_GRAMMAR_SPEC=0` bit-exact rollback (`op.allow_spec=false` on FSM slots)
//      - `c=9` > 8 auto-disable (0% overhead) + `logprobs=true` / active penalties bypass
//   5. Nano `K=31` pure-bridge plan (`K > 15`, up to `K=31` -> `T=32` single verify burst) with exact TVD=0!

#include "optc/batch_scheduler.hpp"
#include "optc/json_mini.hpp"
#include "optc/json_schema_fsm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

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

// Realistic byte + multi-char BPE toy tokenizer covering JSON syntax, multi-token keys,
// booleans, numbers, strings, and EOS so we test real multi-tokenization ambiguity under TVD=0!
class ToyJsonTokenizer final : public ITokenizer {
public:
    ToyJsonTokenizer() {
        // ID 0 = <eos> (special EOS)
        add_tok("<eos>", /*special=*/true);
        // Single-byte ASCII printable + whitespace tokens
        for (int c = 32; c <= 126; ++c) {
            add_tok(std::string(1, static_cast<char>(c)), false);
        }
        add_tok("\n", false);
        // Realistic BPE multi-char merges (creates genuine BPE multi-tokenization choices!)
        const char* merges[] = {
            "{\"", "\":", "\": ", "\":\"", "\",\"", "\", \"", "\"}", "]}",
            "true", "false", "null",
            "function", "arguments", "parameters", "location", "unit", "celsius", "fahrenheit",
            "weather", "forecast", "temperature", "humidity", "status", "summary", "items",
            "name", "value", "score", "valid", "count", "result", "error", "code",
            "get_weather", "Paris", "Tokyo", "London", "Seattle", "sunny", "cloudy", "rainy",
            "10", "20", "25", "42", "100", "200", "0.95",
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "omega",
            "request_id", "correlation_token", "execution_environment", "diagnostic_payload",
            "timestamp_utc", "schema_version", "v1.0.0", "ok", "ready", "complete",
            "hello", " world", " the", " and", " json", " batch"
        };
        for (const char* m : merges) add_tok(m, false);
    }

    bool load_from_file(const std::string&) override { return true; }
    size_t vocab_size() const override { return id_to_str_.size(); }
    int32_t bos_token_id() const override { return -1; }
    std::vector<int32_t> eos_token_ids() const override { return {0}; }
    const char* tokenizer_kind() const noexcept override { return "toy_json"; }
    int32_t token_to_id(const std::string& tok) const override {
        auto it = str_to_id_.find(tok);
        return (it != str_to_id_.end()) ? it->second : -1;
    }
    bool is_special_token(int32_t id) const override {
        return (id >= 0 && static_cast<size_t>(id) < is_special_.size()) && is_special_[static_cast<size_t>(id)];
    }
    std::string decode_token(int32_t id) const override {
        if (id < 0 || static_cast<size_t>(id) >= id_to_str_.size()) return {};
        return id_to_str_[static_cast<size_t>(id)];
    }
    std::string decode_stream_piece(int32_t id, std::string&) const override {
        return decode_token(id);
    }
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const override {
        std::string out;
        for (int32_t id : ids) {
            if (skip_special && is_special_token(id)) continue;
            out += decode_token(id);
        }
        return out;
    }
    std::vector<int32_t> encode(std::string_view text, bool /*add_bos*/ = false, bool /*parse_special*/ = false) const override {
        std::vector<int32_t> out;
        size_t pos = 0;
        while (pos < text.size()) {
            int32_t best_id = -1;
            size_t best_len = 0;
            for (size_t id = 1; id < id_to_str_.size(); ++id) {
                const auto& s = id_to_str_[id];
                if (s.size() > best_len && pos + s.size() <= text.size() &&
                    std::memcmp(text.data() + pos, s.data(), s.size()) == 0) {
                    best_id = static_cast<int32_t>(id);
                    best_len = s.size();
                }
            }
            if (best_id < 0) break;
            out.push_back(best_id);
            pos += best_len;
        }
        return out;
    }

private:
    void add_tok(const std::string& s, bool special) {
        if (str_to_id_.count(s)) return;
        const int32_t id = static_cast<int32_t>(id_to_str_.size());
        id_to_str_.push_back(s);
        is_special_.push_back(special);
        str_to_id_.emplace(s, id);
    }
    std::vector<std::string> id_to_str_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int32_t> str_to_id_;
};

// Deterministic pseudo-LLM logit generator keyed on exact prefix history + slot salt.
static uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void compute_target_logits(
    const std::vector<int32_t>& history,
    uint64_t slot_salt,
    int V,
    std::vector<float>& logits_out)
{
    uint64_t h = 0x123456789abcdef0ULL ^ splitmix64(slot_salt);
    for (int32_t tk : history) {
        h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tk)));
    }
    logits_out.resize(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        const uint64_t r = splitmix64(h ^ static_cast<uint64_t>(i));
        // Range [-3.0, +3.0] with occasional strong peaks so top-k/top-p sampling is rich
        const float u = static_cast<float>(r & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        logits_out[static_cast<size_t>(i)] = (u - 0.5f) * 6.0f;
    }
    // Realistic LLM bias: strongly prefer multi-char BPE merges and normal ASCII over `\uXXXX` escapes / scientific notation
    if (V > 100) {
        for (int i = 97; i < V; ++i) logits_out[static_cast<size_t>(i)] += 2.5f;
    }
    // Discourage adversarial `\uXXXX` escapes and scientific exponent spam on const integers
    for (int i = 1; i < 97 && i < V; ++i) {
        const char ch = static_cast<char>(32 + (i - 1));
        if (ch == '\\' || ch == 'e' || ch == 'E') {
            logits_out[static_cast<size_t>(i)] -= 6.0f;
        }
    }
    // Encourage EOS once history gets longer
    if (history.size() > 14u) {
        logits_out[0] += 1.5f;
    }
}

// Protocol A deterministic Gumbel-max sampler matching GPU `batch_sample_logits` (`(seed, abs_pos, tok_id)`).
static int32_t protocol_a_sample(
    const std::vector<float>& raw_logits,
    const std::vector<uint32_t>* mask_opt,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    int32_t abs_pos)
{
    const int V = static_cast<int>(raw_logits.size());
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        if (mask_opt != nullptr) {
            const size_t w = static_cast<size_t>(i) >> 5;
            const uint32_t b = 1u << (static_cast<uint32_t>(i) & 31u);
            if (w >= mask_opt->size() || (((*mask_opt)[w] & b) == 0u)) continue;
        }
        cands.emplace_back(raw_logits[static_cast<size_t>(i)], i);
    }
    CHECK(!cands.empty());
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (temperature <= 0.0f || top_k <= 1 || cands.size() == 1u) {
        return cands[0].second;
    }
    const int K = (std::min)(static_cast<int>(cands.size()), top_k);
    const float inv_t = 1.0f / (std::max)(temperature, 1e-5f);
    std::vector<float> probs(static_cast<size_t>(K));
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) {
        probs[static_cast<size_t>(k)] = std::exp((cands[static_cast<size_t>(k)].first - cands[0].first) * inv_t);
        sum_p += probs[static_cast<size_t>(k)];
    }
    int eff_k = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        const float thresh = top_p * sum_p;
        float cum = 0.0f;
        eff_k = 1;
        for (int k = 0; k < K; ++k) {
            if (k > 0 && cum >= thresh) break;
            cum += probs[static_cast<size_t>(k)];
            eff_k = k + 1;
        }
    }
    float best_sc = -std::numeric_limits<float>::infinity();
    int32_t best_tok = cands[0].second;
    for (int k = 0; k < eff_k; ++k) {
        const int32_t tid = cands[static_cast<size_t>(k)].second;
        const uint64_t r = splitmix64(seed ^ (static_cast<uint64_t>(abs_pos) * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(tid));
        const double u = (static_cast<double>(r >> 11) + 0.5) / static_cast<double>(1ULL << 53);
        const float g = static_cast<float>(-std::log(-std::log(u)));
        const float sc = (cands[static_cast<size_t>(k)].first - cands[0].first) * inv_t + g;
        if (sc > best_sc || (sc == best_sc && tid < best_tok)) {
            best_sc = sc;
            best_tok = tid;
        }
    }
    return best_tok;
}

// ============================================================================
// Test 1: Env Flag Parsing (`OPTC_BATCH_GRAMMAR_SPEC` & `OPTC_NANO_GRAMMAR_K31`)
// ============================================================================
static void test_env_flag_parsing() {
    ScopedEnv e1("OPTC_BATCH_GRAMMAR_SPEC", "");
    ScopedEnv e2("OPTC_NANO_GRAMMAR_K31", "");

    CHECK(optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) == true);
    CHECK(optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true) == true);

    for (const char* v : {"0", "off", "OFF", "Off", "false", "FALSE", "no", "NO", " 0 ", "\toff\n"}) {
        ScopedEnv f1("OPTC_BATCH_GRAMMAR_SPEC", v);
        ScopedEnv f2("OPTC_NANO_GRAMMAR_K31", v);
        CHECK(optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) == false);
        CHECK(optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true) == false);
    }
    for (const char* v : {"1", "on", "ON", "true", "TRUE", "yes", "YES", " 1 ", " true "}) {
        ScopedEnv t1("OPTC_BATCH_GRAMMAR_SPEC", v);
        ScopedEnv t2("OPTC_NANO_GRAMMAR_K31", v);
        CHECK(optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) == true);
        CHECK(optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true) == true);
    }
    // Whole-token validation: prefix substrings must NOT falsely trigger opt-out!
    for (const char* v : {"01", "offish", "falsehood", "nope", "0_extra"}) {
        ScopedEnv inv("OPTC_BATCH_GRAMMAR_SPEC", v);
        CHECK(optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) == true);
    }
    std::printf("[PASS] test_env_flag_parsing\n");
}

// ============================================================================
// Test 2: Row Budget Clamping & Plan Trimming (`T<=16` Muse & `T<=32` Qwen4/FN/Nano)
// ============================================================================
static void test_row_budget_clamping_and_trim() {
    ToyJsonTokenizer tok;
    ResponseFormatSpec rf;
    rf.kind = ResponseFormatKind::JsonSchema;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "function": {"const": "get_weather"},
            "location": {"type": "string"},
            "unit": {"enum": ["celsius", "fahrenheit"]}
        },
        "required": ["function", "location", "unit"],
        "additionalProperties": false
    })";

    auto fsm = JsonSchemaFsm::compile(rf, &tok);
    CHECK(fsm != nullptr);

    // c=4 with T<=16 (Muse exact BF16-act M2 ceiling): each slot wants K=7 -> trimmed fairly to K=3 (4*4=16)!
    std::array<GrammarSpecPlan, 4> plans{};
    std::array<int32_t, 4> ks{};
    for (int i = 0; i < 4; ++i) {
        CHECK(try_build_pure_bridge_plan(*fsm, 12, /*has_neural_drafter=*/false, plans[static_cast<size_t>(i)]));
        ks[static_cast<size_t>(i)] = static_cast<int32_t>(plans[static_cast<size_t>(i)].draft_tokens.size());
        CHECK(ks[static_cast<size_t>(i)] >= 4);
    }
    const int tot16 = clamp_batch_grammar_verify_rows(4, ks.data(), 16, plans.data());
    CHECK(tot16 <= 16);
    for (int i = 0; i < 4; ++i) {
        CHECK(ks[static_cast<size_t>(i)] == 3);
        CHECK(static_cast<int>(plans[static_cast<size_t>(i)].draft_tokens.size()) == 3);
        CHECK(static_cast<int>(plans[static_cast<size_t>(i)].row_states.size()) == 4);
    }

    // c=8 with T<=32 (Qwen4/FN/Nano): 8 slots trimmed fairly to <= 32 rows (each K<=3)!
    std::array<int32_t, 8> ks8{10, 8, 6, 4, 2, 0, 9, 5};
    const int tot32 = clamp_batch_grammar_verify_rows(8, ks8.data(), 32, nullptr);
    CHECK(tot32 == 32);
    for (int i = 0; i < 8; ++i) {
        CHECK(ks8[static_cast<size_t>(i)] <= 4);
    }
    CHECK(ks8[5] == 0); // Zero slot stays zero

    // Test trim_grammar_spec_plan clears `reaches_eos` when EOS token is trimmed off!
    ResponseFormatSpec tiny_rf;
    tiny_rf.kind = ResponseFormatKind::JsonSchema;
    tiny_rf.schema_json = R"({"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false})";
    auto tiny_fsm = JsonSchemaFsm::compile(tiny_rf, &tok);
    CHECK(tiny_fsm != nullptr);
    GrammarSpecPlan ep;
    CHECK(try_build_pure_bridge_plan(*tiny_fsm, 16, false, ep));
    CHECK(ep.reaches_eos);
    CHECK(ep.draft_tokens.size() >= 2u);
    trim_grammar_spec_plan(ep, static_cast<int>(ep.draft_tokens.size()) - 1);
    CHECK(!ep.reaches_eos);
    CHECK(ep.row_states.size() == ep.draft_tokens.size() + 1u);

    std::printf("[PASS] test_row_budget_clamping_and_trim\n");
}

// ============================================================================
// Test 3: Multi-Slot Protocol A Coupled `TVD = 0` Equivalence (Greedy & Sampled,
//         All-JSON c=4/c=8 AND Mixed JSON + Unconstrained c=4!)
// ============================================================================
struct SimSlotCfg {
    bool        use_fsm     = true;
    std::string schema_json;
    uint64_t    salt        = 1;
    uint64_t    seed        = 100;
    float       temperature = 0.0f;
    int         top_k       = 20;
    float       top_p       = 0.95f;
    int         max_gen     = 64;
};

struct SimResult {
    std::vector<std::vector<int32_t>> outputs;
    int steps         = 0;
    int total_drafted = 0;
    int total_acc     = 0;
};

static SimResult run_multi_slot_sim(
    const ToyJsonTokenizer& tok,
    const std::vector<SimSlotCfg>& cfgs,
    bool enable_n5_batch,
    int max_verify_rows,
    bool simulate_neural_drafter)
{
    const int n_slots = static_cast<int>(cfgs.size());
    const int V = tok.vocab_size();
    SimResult res;
    res.outputs.resize(static_cast<size_t>(n_slots));

    struct State {
        std::unique_ptr<JsonSchemaFsm> fsm;
        std::vector<int32_t> hist;
        bool done = false;
    };
    std::vector<State> st(static_cast<size_t>(n_slots));
    for (int s = 0; s < n_slots; ++s) {
        st[static_cast<size_t>(s)].hist = {10, 11, 12, static_cast<int32_t>(20 + s)};
        if (cfgs[static_cast<size_t>(s)].use_fsm) {
            ResponseFormatSpec rf;
            rf.kind = ResponseFormatKind::JsonSchema;
            rf.schema_json = cfgs[static_cast<size_t>(s)].schema_json;
            st[static_cast<size_t>(s)].fsm = JsonSchemaFsm::compile(rf, &tok);
            CHECK(st[static_cast<size_t>(s)].fsm != nullptr);
        }
    }

    std::vector<float> logits;
    std::vector<uint32_t> mask_buf;

    while (true) {
        std::vector<int> active;
        for (int s = 0; s < n_slots; ++s) {
            if (!st[static_cast<size_t>(s)].done) active.push_back(s);
        }
        if (active.empty()) break;
        ++res.steps;

        const int c = static_cast<int>(active.size());
        std::vector<GrammarSpecPlan> plans(static_cast<size_t>(c));
        std::vector<int32_t> ks(static_cast<size_t>(c), 0);
        std::vector<std::vector<int32_t>> unc_drafts(static_cast<size_t>(c));

        if (enable_n5_batch && c <= 8) {
            for (int i = 0; i < c; ++i) {
                const int s = active[static_cast<size_t>(i)];
                const int rem = cfgs[static_cast<size_t>(s)].max_gen - static_cast<int>(res.outputs[static_cast<size_t>(s)].size());
                const int max_k_i = (std::min)(15, (std::max)(0, rem - 1));
                if (max_k_i <= 0) continue;

                if (st[static_cast<size_t>(s)].fsm) {
                    const auto& fsm = *st[static_cast<size_t>(s)].fsm;
                    if (!try_build_pure_bridge_plan(fsm, max_k_i, simulate_neural_drafter, plans[static_cast<size_t>(i)])) {
                        if (simulate_neural_drafter) {
                            // Noisy neural drafter proposals (mix of valid and invalid tokens to exercise rescue & bridge stitch!)
                            std::vector<int32_t> raw_d(3);
                            for (int k = 0; k < 3; ++k) {
                                raw_d[static_cast<size_t>(k)] = static_cast<int32_t>(
                                    (splitmix64(cfgs[static_cast<size_t>(s)].salt + static_cast<uint64_t>(res.steps * 17 + k)) % static_cast<uint64_t>(V)));
                            }
                            plans[static_cast<size_t>(i)] = fsm.build_spec_plan(
                                raw_d.data(), 3, max_k_i, nullptr, true, true);
                        }
                    }
                    ks[static_cast<size_t>(i)] = static_cast<int32_t>(plans[static_cast<size_t>(i)].draft_tokens.size());
                } else if (simulate_neural_drafter) {
                    const int kd = (std::min)(3, max_k_i);
                    unc_drafts[static_cast<size_t>(i)].resize(static_cast<size_t>(kd));
                    for (int k = 0; k < kd; ++k) {
                        unc_drafts[static_cast<size_t>(i)][static_cast<size_t>(k)] = static_cast<int32_t>(
                            1 + (splitmix64(cfgs[static_cast<size_t>(s)].salt + static_cast<uint64_t>(res.steps * 31 + k)) % static_cast<uint64_t>(V - 1)));
                    }
                    ks[static_cast<size_t>(i)] = kd;
                }
            }
            (void)clamp_batch_grammar_verify_rows(c, ks.data(), max_verify_rows, plans.data());
        }

        // Batched verify & Protocol A coupled acceptance across all active slots
        for (int i = 0; i < c; ++i) {
            const int s = active[static_cast<size_t>(i)];
            const auto& cfg = cfgs[static_cast<size_t>(s)];
            const int ki = ks[static_cast<size_t>(i)];
            const auto& gp = plans[static_cast<size_t>(i)];
            res.total_drafted += ki;

            std::vector<int32_t> draft_toks(static_cast<size_t>(ki), 0);
            for (int k = 0; k < ki; ++k) {
                draft_toks[static_cast<size_t>(k)] = st[static_cast<size_t>(s)].fsm
                    ? gp.draft_tokens[static_cast<size_t>(k)]
                    : unc_drafts[static_cast<size_t>(i)][static_cast<size_t>(k)];
            }

            // Compute exact target draws for rows j = 0..ki in parallel
            std::vector<int32_t> target_draws(static_cast<size_t>(ki + 1), 0);
            std::vector<int32_t> row_hist = st[static_cast<size_t>(s)].hist;
            for (int j = 0; j <= ki; ++j) {
                if (j > 0) row_hist.push_back(draft_toks[static_cast<size_t>(j - 1)]);
                const int32_t abs_pos = static_cast<int32_t>(row_hist.size());
                compute_target_logits(row_hist, cfg.salt, V, logits);

                const std::vector<uint32_t>* mask_ptr = nullptr;
                if (st[static_cast<size_t>(s)].fsm) {
                    const JsonFsmSnapshot snap = (static_cast<size_t>(j) < gp.row_states.size())
                        ? gp.row_states[static_cast<size_t>(j)]
                        : st[static_cast<size_t>(s)].fsm->snapshot();
                    if (snap.finished_eos && j > 0) {
                        target_draws[static_cast<size_t>(j)] = 0;
                        continue;
                    }
                    const size_t allowed = st[static_cast<size_t>(s)].fsm->compute_allowed_mask_for_snapshot(snap, mask_buf);
                    CHECK(allowed > 0u);
                    mask_ptr = &mask_buf;
                }
                target_draws[static_cast<size_t>(j)] = protocol_a_sample(
                    logits, mask_ptr, cfg.temperature, cfg.top_k, cfg.top_p, cfg.seed, abs_pos);
            }

            // Protocol A coupled acceptance scan
            int accepted_s = 0;
            for (int j = 0; j <= ki; ++j) {
                const int32_t tok_j = target_draws[static_cast<size_t>(j)];
                if (tok_j == 0) {
                    if (st[static_cast<size_t>(s)].fsm) (void)st[static_cast<size_t>(s)].fsm->advance_token(tok_j);
                    st[static_cast<size_t>(s)].done = true;
                    break;
                }
                res.outputs[static_cast<size_t>(s)].push_back(tok_j);
                st[static_cast<size_t>(s)].hist.push_back(tok_j);
                if (st[static_cast<size_t>(s)].fsm) {
                    CHECK(st[static_cast<size_t>(s)].fsm->advance_token(tok_j));
                }
                if (static_cast<int>(res.outputs[static_cast<size_t>(s)].size()) >= cfg.max_gen) {
                    st[static_cast<size_t>(s)].done = true;
                    break;
                }
                if (j < ki) {
                    if (tok_j == draft_toks[static_cast<size_t>(j)]) {
                        ++accepted_s;
                    } else {
                        break;
                    }
                }
            }
            res.total_acc += accepted_s;
        }
    }
    return res;
}

static void test_multislot_tvd0_exact_equivalence() {
    ToyJsonTokenizer tok;
    const std::string weather_schema = R"({
        "type": "object",
        "properties": {
            "function": {"const": "get_weather"},
            "location": {"enum": ["Paris", "Tokyo", "London", "Seattle"]},
            "unit": {"enum": ["celsius", "fahrenheit"]},
            "temperature": {"type": "integer", "enum": [10, 20, 25, 42]},
            "valid": {"const": true}
        },
        "required": ["function", "location", "unit", "temperature", "valid"],
        "additionalProperties": false
    })";
    const std::string report_schema = R"({
        "type": "object",
        "properties": {
            "status": {"const": "ok"},
            "code": {"type": "integer", "const": 200},
            "summary": {"enum": ["sunny", "cloudy", "rainy"]},
            "ready": {"type": "boolean"}
        },
        "required": ["status", "code", "summary", "ready"],
        "additionalProperties": false
    })";

    // (A) c=4 All-JSON Greedy + Sampled (both T<=16 Muse cap and T<=32 Qwen4/FN/Nano cap!)
    for (float temp : {0.0f, 0.7f}) {
        for (int max_rows : {16, 32}) {
            std::vector<SimSlotCfg> cfgs;
            for (int s = 0; s < 4; ++s) {
                cfgs.push_back(SimSlotCfg{
                    true, (s % 2 == 0) ? weather_schema : report_schema,
                    static_cast<uint64_t>(100 + s), static_cast<uint64_t>(42 + s * 7),
                    temp, 20, 0.95f, 128
                });
            }
            const auto base = run_multi_slot_sim(tok, cfgs, /*enable_n5_batch=*/false, max_rows, false);
            const auto n5_pure = run_multi_slot_sim(tok, cfgs, /*enable_n5_batch=*/true, max_rows, false);
            const auto n5_mix  = run_multi_slot_sim(tok, cfgs, /*enable_n5_batch=*/true, max_rows, true);

            CHECK(n5_pure.outputs == base.outputs);
            CHECK(n5_mix.outputs  == base.outputs);
            CHECK(n5_pure.total_drafted > 0);
            CHECK(n5_pure.total_acc > 0);
            CHECK(n5_pure.steps < base.steps);
            for (int s = 0; s < 4; ++s) {
                const std::string js = tok.decode(n5_pure.outputs[static_cast<size_t>(s)], true);
                JsonVal parsed;
                CHECK(parse_json_root_public(js, parsed) && parsed.kind == JsonVal::JObj);
            }
        }
    }

    // (B) c=8 All-JSON Batch (T<=32) Greedy & Sampled
    for (float temp : {0.0f, 0.8f}) {
        std::vector<SimSlotCfg> cfgs;
        for (int s = 0; s < 8; ++s) {
            cfgs.push_back(SimSlotCfg{
                true, (s % 2 == 0) ? weather_schema : report_schema,
                static_cast<uint64_t>(500 + s), static_cast<uint64_t>(999 + s * 13),
                temp, 20, 0.95f, 64
            });
        }
        const auto base = run_multi_slot_sim(tok, cfgs, false, 32, false);
        const auto n5   = run_multi_slot_sim(tok, cfgs, true, 32, false);
        CHECK(n5.outputs == base.outputs);
        CHECK(n5.total_acc > 0);
        CHECK(n5.steps < base.steps);
    }

    // (C) c=4 Mixed Batch: 2 JSON FSM slots + 2 Unconstrained free-text slots!
    for (float temp : {0.0f, 0.7f}) {
        std::vector<SimSlotCfg> cfgs = {
            SimSlotCfg{true,  weather_schema, 701, 11, temp, 20, 0.95f, 48},
            SimSlotCfg{false, "",             702, 22, temp, 20, 0.95f, 32},
            SimSlotCfg{true,  report_schema,  703, 33, temp, 20, 0.95f, 48},
            SimSlotCfg{false, "",             704, 44, temp, 20, 0.95f, 32},
        };
        const auto base = run_multi_slot_sim(tok, cfgs, false, 32, false);
        const auto n5_pure = run_multi_slot_sim(tok, cfgs, true, 32, false);
        const auto n5_dr   = run_multi_slot_sim(tok, cfgs, true, 32, true);
        CHECK(n5_pure.outputs == base.outputs);
        CHECK(n5_dr.outputs   == base.outputs);
        CHECK(n5_pure.total_acc > 0);
    }

    std::printf("[PASS] test_multislot_tvd0_exact_equivalence (c=4/c=8 all-JSON + mixed, greedy & sampled)\n");
}

// ============================================================================
// Test 4: Live `BatchScheduler` Integration Tests (Batched Grammar-Spec Scheduling, Mixed,
//         `OPTC_BATCH_GRAMMAR_SPEC=0` Rollback, `c=9` Auto-Disable)
// ============================================================================
class MockGrammarBatchRunner final : public IModelRunner {
public:
    explicit MockGrammarBatchRunner(BatchCapabilities caps) : caps_(caps) {
        caps_.supports_continuous_batching = true;
    }

    struct StepObs {
        int32_t n_decode_ops  = 0;
        int32_t spec_draft_k  = 0;
        int32_t padded_bucket = 0;
        std::vector<BatchStepSeqOp> ops;
        std::vector<bool> op_is_fsm;
    };

    std::atomic<bool> gate_solo{false};
    std::atomic<bool> solo_entered{false};
    int step_delay_ms = 2;

    std::vector<StepObs> snapshot() {
        std::lock_guard<std::mutex> lk(mu_);
        return obs_;
    }

    RunnerInfo info() const override {
        RunnerInfo ri;
        ri.model_id = "mock-grammar-batch";
        ri.arch_family = "nemochonk_latent_moe";
        ri.max_context = 4096;
        ri.vocab_size = 1024;
        return ri;
    }
    bool supports_continuous_batching() const noexcept override { return true; }
    BatchCapabilities batch_capabilities() const override { return caps_; }
    bool tokenize_for_batch(const GenerateRequest& req, std::vector<int32_t>& out, std::string&) const override {
        int n = 4;
        if (!req.messages.empty() && req.messages[0].content.rfind("PROMPT_LEN=", 0) == 0) {
            n = (std::max)(1, std::atoi(req.messages[0].content.c_str() + 11));
        }
        out.assign(static_cast<size_t>(n), 10);
        return true;
    }
    bool decode_token_piece(int32_t tok, std::string&, std::string& out) const override {
        if (tok == 2 || tok < 0) { out.clear(); return true; }
        out = "a";
        return true;
    }
    bool is_eos_token_id(int32_t tok) const noexcept override { return tok == 2; }
    GenerateStats generate(const GenerateRequest&, TokenCallback) override {
        solo_entered.store(true, std::memory_order_release);
        while (gate_solo.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        GenerateStats st; st.finish_reason = "stop"; return st;
    }
    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string&) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto& s = slots_[static_cast<size_t>(init.slot_id)];
        s.active = true;
        s.is_fsm = init.response_format.active();
        s.cur_pos = 0;
        s.gen = 0;
        out_cache_n = 0;
        return true;
    }
    void batch_release_slot(int32_t sid) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (sid >= 0 && sid < kMaxBatchSlots) slots_[static_cast<size_t>(sid)].active = false;
    }
    BatchStepResult submit_batch_step(const BatchStepPlan& plan) override {
        if (step_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(step_delay_ms));
        }
        std::lock_guard<std::mutex> lk(mu_);
        StepObs o;
        o.n_decode_ops = plan.n_decode_ops;
        o.spec_draft_k = plan.spec_draft_k;
        o.padded_bucket = plan.padded_bucket;
        o.ops = plan.seq_ops;
        for (const auto& op : plan.seq_ops) {
            bool is_f = (op.slot_id >= 0 && op.slot_id < kMaxBatchSlots) && slots_[static_cast<size_t>(op.slot_id)].is_fsm;
            o.op_is_fsm.push_back(is_f);
        }
        obs_.push_back(o);

        BatchStepResult res;
        res.ok = true;
        res.step_ms = 0.2;
        res.kv_pages_total = caps_.total_kv_pages;
        res.kv_pages_used = 1;
        int drafted = 0, acc = 0;
        for (const auto& op : plan.seq_ops) {
            if (op.slot_id < 0 || op.slot_id >= kMaxBatchSlots) continue;
            auto& s = slots_[static_cast<size_t>(op.slot_id)];
            if (op.is_prefill) {
                s.cur_pos = op.start_pos + op.n_tokens;
                res.prefill_tokens_processed += op.n_tokens;
            }
            if (!op.emit_logits) continue;
            BatchStepSlotOutput out;
            out.slot_id = op.slot_id;
            int n_emit = 1;
            if (!op.is_prefill && op.allow_spec && plan.spec_draft_k > 0) {
                const int k_i = (std::min)(plan.spec_draft_k, (std::max)(0, op.max_emit_tokens - 1));
                drafted += k_i;
                n_emit = (std::min)(op.max_emit_tokens, 1 + (std::min)(k_i, 3));
                acc += (n_emit - 1);
            }
            for (int j = 0; j < n_emit; ++j) {
                out.emitted_tokens[out.n_emitted++] = 42;
                if (!op.is_prefill) s.cur_pos += 1;
                s.gen += 1;
                res.decode_tokens_emitted += 1;
            }
            out.new_pos = s.cur_pos;
            out.pages_allocated = 1;
            res.slot_outputs.push_back(out);
        }
        if (drafted > 0) {
            res.spec_rounds = 1;
            res.spec_drafted = drafted;
            res.spec_accepted = acc;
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
    struct Slot { bool active = false; bool is_fsm = false; int cur_pos = 0; int gen = 0; };
    BatchCapabilities caps_;
    std::mutex mu_;
    std::array<Slot, kMaxBatchSlots> slots_{};
    std::vector<StepObs> obs_;
};

static GenerateRequest make_sched_req(
    bool use_json,
    int max_toks,
    bool logprobs = false,
    float rep_pen = 1.0f,
    float pres_pen = 0.0f,
    float freq_pen = 0.0f,
    const std::string& prompt_body = "hello")
{
    GenerateRequest r;
    r.max_tokens = max_toks;
    r.stream = true;
    r.logprobs = logprobs;
    r.top_logprobs = logprobs ? 5 : 0;
    r.repetition_penalty = rep_pen;
    r.has_repetition_penalty = (rep_pen != 1.0f);
    r.presence_penalty = pres_pen;
    r.has_presence_penalty = (pres_pen != 0.0f);
    r.frequency_penalty = freq_pen;
    r.has_frequency_penalty = (freq_pen != 0.0f);
    if (use_json) {
        r.response_format.kind = ResponseFormatKind::JsonObject;
    }
    r.messages.push_back(ChatMessage{"user", prompt_body});
    return r;
}

static void run_concurrent_requests(
    BatchScheduler& sched,
    MockGrammarBatchRunner& runner,
    const std::vector<GenerateRequest>& reqs)
{
    runner.solo_entered.store(false, std::memory_order_release);
    runner.gate_solo.store(true, std::memory_order_release);

    std::thread gate_th([&]() {
        RequestProgress gp;
        GenerateRequest gr = make_sched_req(false, 1);
        (void)sched.execute_request(gr, gp, [](const std::string&) { return true; }, nullptr);
    });
    while (!runner.solo_entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    const int n_reqs = static_cast<int>(reqs.size());
    std::vector<std::thread> ths;
    ths.reserve(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        ths.emplace_back([&, i]() {
            RequestProgress prog;
            auto out = sched.execute_request(reqs[i], prog, [](const std::string&) { return true; }, nullptr);
            CHECK(out.reject == IngressRejectKind::kNone && out.http_status == 200);
        });
    }
    while (sched.telemetry_snapshot().queued_requests < n_reqs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    runner.gate_solo.store(false, std::memory_order_release);
    gate_th.join();
    for (auto& t : ths) t.join();
}

static void test_batch_scheduler_grammar_spec() {
    ScopedEnv e_bs("OPTC_BATCH_SPEC", "");
    ScopedEnv e_gs("OPTC_BATCH_GRAMMAR_SPEC", "");

    // (A) Nano-like runner: `supports_batch_speculation=true` but `batch_spec_default_on=false`, `supports_response_format=true`!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = true;
        caps.batch_spec_default_on = false; // Nano Auto mode!
        caps.supports_response_format = true;
        caps.supports_batch_logprobs = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        // Mixed c=4: 2 JSON FSM slots + 2 unconstrained slots
        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 16),
            make_sched_req(false, 16),
            make_sched_req(true, 16),
            make_sched_req(false, 16),
        };
        run_concurrent_requests(sched, runner, reqs);
        const auto tel = sched.telemetry_snapshot();
        sched.stop();

        CHECK(tel.batch_spec_rounds > 0u);
        CHECK(tel.batch_spec_drafted > 0u);
        CHECK(tel.batch_spec_accepted > 0u);

        bool saw_mixed_decode = false;
        for (const auto& o : runner.snapshot()) {
            if (o.n_decode_ops == 4 && o.spec_draft_k > 0) {
                saw_mixed_decode = true;
                CHECK(o.padded_bucket == 0);
                for (size_t k = 0; k < o.ops.size(); ++k) {
                    if (o.ops[k].is_prefill) continue;
                    // On Nano Auto (`neural_spec_k == 0`): FSM slots get allow_spec=true, unconstrained get false!
                    if (o.op_is_fsm[k]) {
                        if (o.ops[k].max_emit_tokens >= 2) CHECK(o.ops[k].allow_spec == true);
                    } else {
                        CHECK(o.ops[k].allow_spec == false);
                    }
                }
            }
        }
        CHECK(saw_mixed_decode);
    }

    // (B) Qwen4/Muse/FN-like runner: `supports_batch_speculation=true`, `batch_spec_default_on=true`!
    // Mixed c=4: BOTH FSM slots and unconstrained slots get `allow_spec=true`!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = true;
        caps.batch_spec_default_on = true;
        caps.supports_response_format = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 16),
            make_sched_req(false, 16),
            make_sched_req(true, 16),
            make_sched_req(false, 16),
        };
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        bool saw_both_enabled = false;
        for (const auto& o : runner.snapshot()) {
            if (o.n_decode_ops == 4 && o.spec_draft_k > 0) {
                int fsm_on = 0, unc_on = 0;
                for (size_t k = 0; k < o.ops.size(); ++k) {
                    if (o.ops[k].is_prefill) continue;
                    if (o.ops[k].allow_spec) {
                        if (o.op_is_fsm[k]) ++fsm_on;
                        else ++unc_on;
                    }
                }
                if (fsm_on == 2 && unc_on == 2) saw_both_enabled = true;
            }
        }
        CHECK(saw_both_enabled);
    }

    // (C) `OPTC_BATCH_GRAMMAR_SPEC=0` Rollback: ALL FSM slots MUST have `allow_spec == false`!
    {
        ScopedEnv off("OPTC_BATCH_GRAMMAR_SPEC", "0");
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = true;
        caps.batch_spec_default_on = true;
        caps.supports_response_format = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 12),
            make_sched_req(true, 12),
        };
        run_concurrent_requests(sched, runner, reqs);
        const auto tel = sched.telemetry_snapshot();
        sched.stop();

        CHECK(tel.batch_spec_rounds == 0u);
        for (const auto& o : runner.snapshot()) {
            CHECK(o.spec_draft_k == 0);
            for (const auto& op : o.ops) CHECK(op.allow_spec == false);
        }
    }

    // (D) `c = 9` > 8 Auto-Disable + logprobs/penalties bypass!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = false;
        caps.supports_response_format = true;
        caps.supports_batch_logprobs = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs(9, make_sched_req(true, 6));
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        bool saw_c9 = false;
        for (const auto& o : runner.snapshot()) {
            if (o.n_decode_ops == 9) {
                saw_c9 = true;
                CHECK(o.spec_draft_k == 0);
                for (const auto& op : o.ops) CHECK(op.allow_spec == false);
            }
        }
        CHECK(saw_c9);
    }

    // (E) Active penalties (repetition / presence / frequency) and logprobs on FSM slots MUST disable `allow_spec`!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = false;
        caps.supports_response_format = true;
        caps.supports_batch_logprobs = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 10, /*logprobs=*/false, /*rep_pen=*/1.2f, 0.0f, 0.0f),
            make_sched_req(true, 10, /*logprobs=*/false, /*rep_pen=*/1.0f, 0.5f, 0.0f),
            make_sched_req(true, 10, /*logprobs=*/false, /*rep_pen=*/1.0f, 0.0f, 0.5f),
        };
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        for (const auto& o : runner.snapshot()) {
            CHECK(o.spec_draft_k == 0);
            for (const auto& op : o.ops) CHECK(op.allow_spec == false);
        }
    }

    // (F) Mixed `[FSM + logprobs]` batch MUST keep `spec_draft_k == 0` AND preserve `padded_bucket > 0`
    //     so runners stay on the pre-captured bucketed decode CUDA Graph!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = false;
        caps.supports_response_format = true;
        caps.supports_batch_logprobs = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 10, /*logprobs=*/false),
            make_sched_req(true, 10, /*logprobs=*/true),
        };
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        bool saw_mixed_lp_decode = false;
        for (const auto& o : runner.snapshot()) {
            if (o.n_decode_ops == 2) {
                saw_mixed_lp_decode = true;
                CHECK(o.spec_draft_k == 0);
                CHECK(o.padded_bucket > 0);
                for (const auto& op : o.ops) CHECK(op.allow_spec == false);
            }
        }
        CHECK(saw_mixed_lp_decode);
    }

    // (G) Mixed `[FSM + unconstrained]` under `OPTC_BATCH_GRAMMAR_SPEC=0` with neural spec ON:
    //     FSM slot MUST have `allow_spec == false`, while unconstrained slot keeps `allow_spec == true`!
    {
        ScopedEnv off("OPTC_BATCH_GRAMMAR_SPEC", "0");
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.supports_batch_speculation = true;
        caps.batch_spec_default_on = true;
        caps.supports_response_format = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        std::vector<GenerateRequest> reqs = {
            make_sched_req(true,  12),
            make_sched_req(false, 12),
        };
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        bool saw_mixed_rollback = false;
        for (const auto& o : runner.snapshot()) {
            if (o.n_decode_ops == 2 && o.spec_draft_k > 0) {
                saw_mixed_rollback = true;
                for (size_t k = 0; k < o.ops.size(); ++k) {
                    if (o.ops[k].is_prefill) continue;
                    if (o.op_is_fsm[k]) CHECK(o.ops[k].allow_spec == false);
                    else if (o.ops[k].max_emit_tokens >= 2) CHECK(o.ops[k].allow_spec == true);
                }
            }
        }
        CHECK(saw_mixed_rollback);
    }

    // (H) Prefill-mixed step (`prefill_tokens_step > 0`) MUST disable grammar speculation (`spec_draft_k == 0`)!
    {
        BatchCapabilities caps;
        caps.max_slots_hardware = 16;
        caps.max_slots_configured = 16;
        caps.context_pool_tokens = 4096;
        caps.total_kv_pages = 128;
        caps.recommended_b_tok = 64;
        caps.max_prefill_b_tok = 64;
        caps.supports_batch_speculation = false;
        caps.supports_response_format = true;

        MockGrammarBatchRunner runner(caps);
        BatchSchedulerConfig cfg;
        cfg.max_slots = 16;
        cfg.demote_hysteresis_ms = 500;
        BatchScheduler sched(&runner, cfg);
        sched.start();

        // Slot 0 finishes short prompt quickly -> decodes while Slot 1 is still chunk-prefilling 256 tokens!
        std::vector<GenerateRequest> reqs = {
            make_sched_req(true, 16, false, 1.0f, 0.0f, 0.0f, "PROMPT_LEN=4"),
            make_sched_req(true, 16, false, 1.0f, 0.0f, 0.0f, "PROMPT_LEN=256"),
        };
        run_concurrent_requests(sched, runner, reqs);
        sched.stop();

        bool saw_prefill_mixed = false;
        for (const auto& o : runner.snapshot()) {
            bool any_pf = false;
            for (const auto& op : o.ops) if (op.is_prefill) any_pf = true;
            if (any_pf && o.n_decode_ops > 0) {
                saw_prefill_mixed = true;
                CHECK(o.spec_draft_k == 0);
                for (const auto& op : o.ops) CHECK(op.allow_spec == false);
            }
        }
        CHECK(saw_prefill_mixed);
    }

    std::printf("[PASS] test_batch_scheduler_grammar_spec\n");
}

// ============================================================================
// Test 5: Nano `K=31` Pure-Bridge Bucket Plan & Exact `TVD = 0` Verification
// ============================================================================
static void test_nano_k31_pure_bridge_plan() {
    ToyJsonTokenizer tok;
    // Deep structured schema with long deterministic multi-key boilerplate (>15 tokens in one bridge!)
    ResponseFormatSpec rf;
    rf.kind = ResponseFormatKind::JsonSchema;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "schema_version": {"const": "v1.0.0"},
            "execution_environment": {"const": "ready"},
            "status": {"const": "ok"},
            "code": {"type": "integer", "const": 200},
            "request_id": {"const": "alpha"},
            "correlation_token": {"const": "beta"},
            "diagnostic_payload": {"const": "complete"},
            "timestamp_utc": {"const": "gamma"},
            "result": {"enum": ["delta", "epsilon"]}
        },
        "required": [
            "schema_version", "execution_environment", "status", "code",
            "request_id", "correlation_token", "diagnostic_payload", "timestamp_utc", "result"
        ],
        "additionalProperties": false
    })";
    auto fsm = JsonSchemaFsm::compile(rf, &tok);
    CHECK(fsm != nullptr);

    GrammarSpecPlan plan15, plan31;
    CHECK(try_build_pure_bridge_plan(*fsm, 15, /*has_neural_drafter=*/false, plan15));
    CHECK(try_build_pure_bridge_plan(*fsm, 31, /*has_neural_drafter=*/false, plan31));
    CHECK(plan15.draft_tokens.size() == 15u);
    CHECK(plan31.draft_tokens.size() > 15u);
    CHECK(plan31.draft_tokens.size() <= 31u);
    CHECK(plan31.row_states.size() == plan31.draft_tokens.size() + 1u);

    // Run full TVD=0 verification comparing T=1 vs K<=15 vs K<=31 (greedy & sampled!)
    for (float temp : {0.0f, 0.7f}) {
        std::vector<SimSlotCfg> cfgs = {
            SimSlotCfg{true, rf.schema_json, 888, 12345, temp, 20, 0.95f, 96}
        };
        const auto base = run_multi_slot_sim(tok, cfgs, false, 16, false);
        const auto k16  = run_multi_slot_sim(tok, cfgs, true,  16, false);
        const auto k32  = run_multi_slot_sim(tok, cfgs, true,  32, false);
        CHECK(k16.outputs == base.outputs);
        CHECK(k32.outputs == base.outputs);
        CHECK(k32.steps <= k16.steps);
        CHECK(k32.steps < base.steps);
    }

    std::printf("[PASS] test_nano_k31_pure_bridge_plan (K=%zu > 15, exact TVD=0)\n", plan31.draft_tokens.size());
}

} // namespace

int main() {
    test_env_flag_parsing();
    test_row_budget_clamping_and_trim();
    test_multislot_tvd0_exact_equivalence();
    test_batch_scheduler_grammar_spec();
    test_nano_k31_pure_bridge_plan();
    std::printf("[ALL PASS] test_grammar_spec_batch\n");
    return 0;
}
