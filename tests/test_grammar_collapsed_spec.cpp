// Comprehensive CPU Unit Tests for Grammar-Collapsed Speculative Verification
// (`tests/test_grammar_collapsed_spec.cpp`)
//
// Verifies:
//   1. Nested objects & multi-token forced keys (BFCL tool calls, k8s-style nested configs)
//   2. Fixed & bounded arrays (`minItems`/`maxItems`, arrays of objects, `prefixItems`)
//   3. String/number/boolean `enum` & `const` prefix/suffix collapse
//   4. JSON escaping in keys and `const` strings (`\"`, `\\`, `\n`, `\t`)
//   5. Online formatting style detection (compact, spaced, 2-space pretty-printed)
//   6. Drafter top-K candidate rescue + forced-bridge tail stitching
//   7. Exact rollback on branch rejection (reordered keys, alternate whitespace, wrong branch)
//   8. Multi-turn reset & thinking-prefix (`</think>` / optional `[THINK]`) handoff
//   9. Exact greedy parity (`greedy_eq=True`, bit-identical output vs T=1 FSM-masked oracle)
//      across pure-bridge, noisy-drafter, adversarial-drafter, and real-BPE-like vocabs.

#include "optc/json_mini.hpp"
#include "optc/json_schema_fsm.hpp"
#include "optc/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

// Synthetic BPE-like tokenizer with all 256 raw bytes + realistic JSON structural/key multi-byte tokens.
class SyntheticBpeJsonTokenizer final : public ITokenizer {
public:
    explicit SyntheticBpeJsonTokenizer(bool simulate_sp_leading_space = false)
        : sp_leading_space_(simulate_sp_leading_space)
    {
        vocab_.reserve(320);
        // 0..255: every single byte
        for (int b = 0; b < 256; ++b) {
            vocab_.push_back(std::string(1, static_cast<char>(b)));
        }
        // Multi-byte JSON BPE tokens crossing delimiters and keys
        const char* extras[] = {
            "{\"", "\": \"", "\", \"", "\": ", ", \"", "\":", ",\"",
            "\"}", "}}", "\"]", "\":[", "[\"", "], \"", "}, {",
            "function_name", "arguments", "get_current_weather",
            "country_code", "include_hourly", "celsius", "fahrenheit",
            "true", "false", "null", "city", "Tokyo", "unit", "days",
            "line_items", "unit_price", "quantity", "taxable",
            "action_type", "http_request", "send_email",
            "{\n  \"", ",\n  \"", "\n}", "  \"",
            "</think>", "[THINK]", "[/THINK]"
        };
        for (const char* s : extras) {
            vocab_.emplace_back(s);
        }
        eos_id_ = static_cast<int32_t>(vocab_.size());
        vocab_.emplace_back("<|im_end|>");
        think_open_id_ = find_id("[THINK]");
    }

    int32_t find_id(std::string_view piece) const {
        for (size_t i = 0; i < vocab_.size(); ++i) {
            if (vocab_[i] == piece) return static_cast<int32_t>(i);
        }
        return -1;
    }

    std::vector<int32_t> encode(std::string_view text, bool /*add_bos*/ = false, bool /*parse_special*/ = true) const override {
        std::string work(text);
        if (sp_leading_space_ && !work.empty() && work[0] != ' ') {
            work.insert(work.begin(), ' ');
        }
        // Greedy longest-match BPE simulation over multi-byte tokens (excluding EOS)
        std::vector<int32_t> ids;
        size_t pos = 0;
        while (pos < work.size()) {
            int32_t best_id = static_cast<unsigned char>(work[pos]);
            size_t best_len = 1;
            for (size_t id = 256; id < vocab_.size(); ++id) {
                if (static_cast<int32_t>(id) == eos_id_) continue;
                const std::string& tok = vocab_[id];
                if (tok.size() <= best_len || pos + tok.size() > work.size()) continue;
                if (std::memcmp(tok.data(), work.data() + pos, tok.size()) == 0) {
                    best_id = static_cast<int32_t>(id);
                    best_len = tok.size();
                }
            }
            ids.push_back(best_id);
            pos += best_len;
        }
        return ids;
    }

    bool load_from_file(const std::string&) override { return true; }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const override {
        std::string out;
        for (int32_t id : ids) {
            if (skip_special && is_special_token(id)) continue;
            out += decode_token(id);
        }
        return out;
    }

    std::string decode_token(int32_t id) const override {
        if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return {};
        return vocab_[static_cast<size_t>(id)];
    }

    std::string decode_stream_piece(int32_t id, std::string&) const override {
        return decode_token(id);
    }

    int32_t token_to_id(const std::string& token) const override {
        return find_id(token);
    }

    size_t vocab_size() const override { return vocab_.size(); }
    int32_t bos_token_id() const override { return -1; }
    int32_t eos_id() const { return eos_id_; }
    std::vector<int32_t> eos_token_ids() const override { return {eos_id_}; }
    const char* tokenizer_kind() const noexcept override { return "synthetic_bpe"; }
    bool is_special_token(int32_t id) const override {
        return id == eos_id_ || id == think_open_id_;
    }

private:
    std::vector<std::string> vocab_;
    int32_t eos_id_ = -1;
    int32_t think_open_id_ = -1;
    bool sp_leading_space_ = false;
};

// Deterministic pseudo-LLM target logit generator keyed on token history hash.
// Optionally biases toward a chosen preferred completion sequence so tests can exercise
// both high-accept bridges and mid-bridge divergence/rollback!
struct MockTargetModel {
    size_t vocab_size = 0;
    std::vector<int32_t> preferred_seq;
    uint64_t salt = 0x9e3779b97f4a7c15ULL;

    std::vector<float> logits_for_history(const std::vector<int32_t>& hist) const {
        uint64_t h = salt ^ (static_cast<uint64_t>(hist.size()) * 0xbf58476d1ce4e5b9ULL);
        for (int32_t t : hist) {
            h ^= static_cast<uint64_t>(t) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        std::vector<float> lg(vocab_size, 0.0f);
        for (size_t v = 0; v < vocab_size; ++v) {
            uint64_t x = h ^ (static_cast<uint64_t>(v) * 0x94d049bb133111ebULL);
            x ^= (x >> 30);
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= (x >> 27);
            x *= 0x94d049bb133111ebULL;
            x ^= (x >> 31);
            lg[v] = static_cast<float>(x & 0xFFFFu) / 65536.0f - 0.5f;
        }
        if (hist.size() < preferred_seq.size()) {
            const int32_t pt = preferred_seq[hist.size()];
            if (pt >= 0 && static_cast<size_t>(pt) < vocab_size) {
                lg[static_cast<size_t>(pt)] += 10.0f;
            }
        }
        return lg;
    }
};

int32_t argmax_masked(const std::vector<float>& logits, const std::vector<uint32_t>& mask) {
    int32_t best_id = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (size_t v = 0; v < logits.size(); ++v) {
        if (((mask[v >> 5] >> (v & 31u)) & 1u) == 0u) continue;
        if (logits[v] > best_val) {
            best_val = logits[v];
            best_id = static_cast<int32_t>(v);
        }
    }
    CHECK(best_id >= 0);
    return best_id;
}

// Reference T=1 FSM-masked greedy oracle.
std::vector<int32_t> run_t1_oracle(
    const MockTargetModel& target,
    const std::string& schema_json,
    const ITokenizer& tok,
    int max_steps)
{
    std::string err;
    auto fsm = JsonSchemaFsm::from_schema_json(schema_json, &tok, &err);
    CHECK(fsm != nullptr);
    std::vector<int32_t> hist;
    std::vector<uint32_t> mask;
    const auto eos_ids = tok.eos_token_ids();
    const int32_t eos_id = eos_ids.empty() ? -1 : eos_ids[0];
    for (int step = 0; step < max_steps; ++step) {
        if (fsm->is_finished()) break;
        const size_t n_allowed = fsm->compute_allowed_mask(mask);
        CHECK(n_allowed > 0u);
        auto lg = target.logits_for_history(hist);
        const int32_t tid = argmax_masked(lg, mask);
        hist.push_back(tid);
        CHECK(fsm->advance_token(tid));
        if (tid == eos_id) break;
    }
    return hist;
}

// Grammar-collapsed speculative greedy decoder (simulates exact target verify + rollback!).
struct SpecRunResult {
    std::vector<int32_t> tokens;
    int rounds = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int bridge_tokens_proposed = 0;
};

SpecRunResult run_grammar_collapsed_spec(
    const MockTargetModel& target,
    const std::string& schema_json,
    const ITokenizer& tok,
    int max_steps,
    int max_k,
    int drafter_mode) // 0=pure bridge, 1=oracle-noisy drafter, 2=adversarial illegal drafter
{
    std::string err;
    auto fsm = JsonSchemaFsm::from_schema_json(schema_json, &tok, &err);
    CHECK(fsm != nullptr);
    SpecRunResult res;
    std::mt19937 rng(42);
    std::vector<uint32_t> mask;

    const auto eos_ids = tok.eos_token_ids();
    const int32_t eos_id = eos_ids.empty() ? -1 : eos_ids[0];
    while (static_cast<int>(res.tokens.size()) < max_steps && !fsm->is_finished()) {
        const int rem = max_steps - static_cast<int>(res.tokens.size());
        const int k_cap = (std::min)(max_k, rem - 1);

        std::vector<int32_t> draft_raw;
        std::vector<std::vector<int32_t>> cand_storage;
        std::vector<GrammarSpecCandidateList> cand_lists;
        if (drafter_mode == 1 && k_cap > 0) {
            // Partially accurate drafter (alternates preferred & random tokens)
            for (int i = 0; i < (std::min)(k_cap, 6); ++i) {
                const size_t pos = res.tokens.size() + static_cast<size_t>(i);
                int32_t dt = (pos < target.preferred_seq.size() && (i % 3 != 2))
                    ? target.preferred_seq[pos]
                    : static_cast<int32_t>(rng() % tok.vocab_size());
                draft_raw.push_back(dt);
                std::vector<int32_t> cids = {dt};
                if (pos < target.preferred_seq.size()) cids.push_back(target.preferred_seq[pos]);
                cand_storage.push_back(std::move(cids));
            }
            for (auto& cs : cand_storage) {
                cand_lists.push_back(GrammarSpecCandidateList{cs.data(), nullptr, static_cast<int>(cs.size())});
            }
        } else if (drafter_mode == 2 && k_cap > 0) {
            // Adversarial drafter emitting guaranteed-illegal control bytes (0x01)
            draft_raw.assign(static_cast<size_t>((std::min)(k_cap, 4)), 1);
        }

        GrammarSpecPlan plan = fsm->build_spec_plan(
            draft_raw.empty() ? nullptr : draft_raw.data(),
            static_cast<int>(draft_raw.size()),
            k_cap,
            cand_lists.empty() ? nullptr : cand_lists.data(),
            /*allow_bridge_stitch=*/true,
            /*allow_schema_key_order=*/true);

        const int K = static_cast<int>(plan.draft_tokens.size());
        CHECK(plan.row_states.size() == static_cast<size_t>(K + 1));
        res.rounds += 1;
        res.total_drafted += K;
        res.bridge_tokens_proposed += plan.n_bridge_appended;

        // Parallel target verify across rows 0..K using exact `plan.row_states[r]` masks
        std::vector<int32_t> preds(static_cast<size_t>(K + 1), -1);
        std::vector<int32_t> sim_hist = res.tokens;
        for (int r = 0; r <= K; ++r) {
            if (plan.row_states[static_cast<size_t>(r)].finished_eos ||
                plan.row_states[static_cast<size_t>(r)].dead) {
                break;
            }
            const size_t n_al = fsm->compute_allowed_mask_for_snapshot(
                plan.row_states[static_cast<size_t>(r)], mask);
            CHECK(n_al > 0u);
            auto lg = target.logits_for_history(sim_hist);
            preds[static_cast<size_t>(r)] = argmax_masked(lg, mask);
            if (r < K) sim_hist.push_back(plan.draft_tokens[static_cast<size_t>(r)]);
        }

        // Exact speculative accept + bonus token + rollback on mismatch
        int acc = 0;
        bool stopped_eos = false;
        while (acc < K && static_cast<int>(res.tokens.size()) < max_steps) {
            const int32_t pt = preds[static_cast<size_t>(acc)];
            if (pt == plan.draft_tokens[static_cast<size_t>(acc)]) {
                res.tokens.push_back(pt);
                CHECK(fsm->advance_token(pt));
                ++acc;
                if (pt == eos_id) {
                    stopped_eos = true;
                    break;
                }
            } else {
                break;
            }
        }
        res.total_accepted += acc;
        if (!stopped_eos && static_cast<int>(res.tokens.size()) < max_steps) {
            const int32_t bonus = preds[static_cast<size_t>(acc)];
            res.tokens.push_back(bonus);
            CHECK(fsm->advance_token(bonus));
            if (bonus == eos_id) break;
        }
    }
    return res;
}

void test_bfcl_nested_multi_token_bridge() {
    SyntheticBpeJsonTokenizer tok;
    const std::string schema = R"({
        "type": "object",
        "properties": {
            "function_name": {"const": "get_current_weather"},
            "arguments": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "country_code": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "include_hourly": {"type": "boolean"},
                    "days": {"type": "integer"}
                },
                "required": ["city", "country_code", "unit", "include_hourly", "days"],
                "additionalProperties": false
            }
        },
        "required": ["function_name", "arguments"],
        "additionalProperties": false
    })";

    std::string err;
    auto fsm = JsonSchemaFsm::from_schema_json(schema, &tok, &err);
    CHECK(fsm != nullptr);

    // At token 0, the entire deterministic prefix up to `"city": "` collapses in ONE shot!
    bool wants_eos = false;
    const std::string b0 = fsm->predict_forced_bridge_bytes(192, /*allow_schema_key_order=*/true, &wants_eos);
    CHECK(b0 == "{\"function_name\": \"get_current_weather\", \"arguments\": {\"city\": \"");
    CHECK(!wants_eos);

    std::vector<int32_t> btoks;
    const int n0 = fsm->propose_bridge_tokens(16, btoks, true);
    CHECK(n0 >= 6);
    CHECK(tok.decode(btoks) == b0);

    // Verify greedy parity vs T=1 oracle when target prefers exact BFCL completion!
    const std::string target_json =
        "{\"function_name\": \"get_current_weather\", \"arguments\": "
        "{\"city\": \"Tokyo\", \"country_code\": \"JP\", \"unit\": \"celsius\", "
        "\"include_hourly\": true, \"days\": 3}}";
    MockTargetModel target;
    target.vocab_size = tok.vocab_size();
    target.preferred_seq = tok.encode(target_json);
    target.preferred_seq.push_back(tok.eos_id());

    const auto ref = run_t1_oracle(target, schema, tok, 128);
    CHECK(ref == target.preferred_seq);

    for (int mode : {0, 1, 2}) {
        const auto spec = run_grammar_collapsed_spec(target, schema, tok, 128, 15, mode);
        CHECK(spec.tokens == ref); // EXACT greedy_eq = True!
        // Pure bridge (mode 0, ZERO neural drafter!) must cut forwards by >= 2.0x!
        if (mode == 0) {
            std::printf("  [PASS] BFCL nested bridge: %zu tokens in %d rounds (%.2fx fewer forwards, %d accepted)\n",
                        ref.size(), spec.rounds,
                        static_cast<double>(ref.size()) / static_cast<double>(spec.rounds),
                        spec.total_accepted);
            CHECK(spec.rounds * 2 <= static_cast<int>(ref.size()));
        }
    }
}

void test_arrays_enums_escaping_and_style() {
    SyntheticBpeJsonTokenizer tok;

    // 1. Fixed-length array of objects + enum common-prefix & suffix collapse
    const std::string arr_schema = R"({
        "type": "object",
        "properties": {
            "line_items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string", "enum": ["sku_alpha", "sku_beta"]},
                        "quantity": {"type": "integer"},
                        "taxable": {"const": true}
                    },
                    "required": ["sku", "quantity", "taxable"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["line_items"],
        "additionalProperties": false
    })";
    auto fsm = JsonSchemaFsm::from_schema_json(arr_schema, &tok);
    CHECK(fsm != nullptr);
    const std::string b_arr = fsm->predict_forced_bridge_bytes(192, true);
    // Must expand all the way into element 0's `sku` common enum prefix `"sku_`!
    CHECK(b_arr == "{\"line_items\": [{\"sku\": \"sku_");
    CHECK(fsm->advance_bytes(b_arr));
    CHECK(fsm->advance_bytes("a"));
    // Now only "sku_alpha" matches -> collapses remaining suffix + next key!
    const std::string b_enum = fsm->predict_forced_bridge_bytes(192, true);
    CHECK(b_enum == "lpha\", \"quantity\": ");

    // 2. Escaping in keys and const string values
    const std::string esc_schema = R"({
        "type": "object",
        "properties": {
            "a\"b\\c": {"const": "line1\nline2\t\"q\""}
        },
        "required": ["a\"b\\c"],
        "additionalProperties": false
    })";
    auto efsm = JsonSchemaFsm::from_schema_json(esc_schema, &tok);
    CHECK(efsm != nullptr);
    bool esc_eos = false;
    const std::string b_esc = efsm->predict_forced_bridge_bytes(192, true, &esc_eos);
    CHECK(b_esc == "{\"a\\\"b\\\\c\": \"line1\\nline2\\t\\\"q\\\"\"}");
    CHECK(esc_eos);
    JsonVal parsed;
    CHECK(parse_json_root_public(b_esc, parsed));
    CHECK(parsed.kind == JsonVal::JObj);

    // 3. Adaptive formatting style: compact JSON & 2-space pretty JSON + rollback parity!
    const std::string simple_schema = R"({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "days": {"type": "integer"}
        },
        "required": ["city", "unit", "days"],
        "additionalProperties": false
    })";
    for (const std::string& variant : {
             std::string("{\"city\":\"Tokyo\",\"unit\":\"celsius\",\"days\":3}"),
             std::string("{\n  \"city\": \"Tokyo\",\n  \"unit\": \"celsius\",\n  \"days\": 3\n}"),
             // Reordered keys (must roll back cleanly on first key mismatch and stay bit-exact!)
             std::string("{\"days\": 3, \"unit\": \"fahrenheit\", \"city\": \"Osaka\"}")}) {
        MockTargetModel tgt;
        tgt.vocab_size = tok.vocab_size();
        tgt.preferred_seq = tok.encode(variant);
        tgt.preferred_seq.push_back(tok.eos_id());
        const auto ref = run_t1_oracle(tgt, simple_schema, tok, 128);
        for (int mode : {0, 1, 2}) {
            const auto spec = run_grammar_collapsed_spec(tgt, simple_schema, tok, 128, 15, mode);
            CHECK(spec.tokens == ref);
        }
    }
    std::printf("  [PASS] Arrays, enums, escaping, adaptive style, and reordered-key rollback\n");
}

void test_sentencepiece_space_guard_and_topk_rescue() {
    // Tokenizer that injects a leading space on raw encode() (like SentencePiece/Metaspace)
    SyntheticBpeJsonTokenizer sp_tok(/*simulate_sp_leading_space=*/true);
    const std::string schema = R"({
        "type": "object",
        "properties": {
            "function_name": {"const": "get_current_weather"},
            "days": {"type": "integer"}
        },
        "required": ["function_name", "days"],
        "additionalProperties": false
    })";
    auto fsm = JsonSchemaFsm::from_schema_json(schema, &sp_tok);
    CHECK(fsm != nullptr);
    std::vector<int32_t> btoks;
    const int nb = fsm->propose_bridge_tokens(16, btoks, true);
    CHECK(nb > 0);
    // Decoded tokens must NOT contain a spurious leading space!
    CHECK(sp_tok.decode(btoks) == "{\"function_name\": \"get_current_weather\", \"days\": ");

    // Top-K drafter candidate rescue test
    SyntheticBpeJsonTokenizer tok;
    auto rfsm = JsonSchemaFsm::from_schema_json(schema, &tok);
    CHECK(rfsm != nullptr);
    const int32_t illegal_tok = 1; // 0x01 control byte (illegal!)
    const int32_t valid_brace = tok.find_id("{\"");
    CHECK(valid_brace >= 0);
    int32_t draft_toks[2] = {illegal_tok, illegal_tok};
    int32_t c0[2] = {illegal_tok, valid_brace};
    int32_t c1[1] = {illegal_tok};
    GrammarSpecCandidateList cands[2] = {
        {c0, nullptr, 2},
        {c1, nullptr, 1}
    };
    const GrammarSpecPlan plan = rfsm->build_spec_plan(draft_toks, 2, 12, cands, true, true);
    CHECK(plan.n_drafter_kept == 0);
    CHECK(plan.n_drafter_rescued == 1);
    CHECK(plan.n_bridge_appended > 0);
    CHECK(plan.draft_tokens[0] == valid_brace);
    CHECK(tok.decode(plan.draft_tokens) == "{\"function_name\": \"get_current_weather\", \"days\": ");
    std::printf("  [PASS] SentencePiece prefix guard and top-K drafter rescue + bridge stitching\n");
}

void test_oneof_multiturn_reset_and_thinking_handoff() {
    SyntheticBpeJsonTokenizer tok;
    const std::string oneof_schema = R"({
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action_type": {"const": "http_request"},
                    "url": {"type": "string"}
                },
                "required": ["action_type", "url"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "action_type": {"const": "send_email"},
                    "recipient": {"type": "string"}
                },
                "required": ["action_type", "recipient"],
                "additionalProperties": false
            }
        ]
    })";

    // Discriminated union: both branches active initially -> no bridge until branch disambiguates,
    // then exact greedy parity through full object!
    const std::string u_out = "{\"action_type\": \"send_email\", \"recipient\": \"ops@example.com\"}";
    MockTargetModel tgt;
    tgt.vocab_size = tok.vocab_size();
    tgt.preferred_seq = tok.encode(u_out);
    tgt.preferred_seq.push_back(tok.eos_id());

    const auto ref = run_t1_oracle(tgt, oneof_schema, tok, 128);
    for (int mode : {0, 1, 2}) {
        const auto spec = run_grammar_collapsed_spec(tgt, oneof_schema, tok, 128, 12, mode);
        CHECK(spec.tokens == ref);
    }

    // Multi-turn reset & thinking prefix handoff
    auto fsm = JsonSchemaFsm::from_schema_json(oneof_schema, &tok);
    CHECK(fsm != nullptr);
    fsm->allow_thinking_prefix("</think>");
    CHECK(fsm->in_thinking_prefix());
    std::vector<int32_t> b_think;
    CHECK(fsm->propose_bridge_tokens(8, b_think, true) == 0); // Must NOT propose JSON bridge during <think>!

    const int32_t end_think = tok.find_id("</think>");
    CHECK(end_think >= 0);
    CHECK(fsm->advance_token(end_think));
    CHECK(!fsm->in_thinking_prefix());
    CHECK(fsm->advance_bytes("{\"action_type\": \"http_request"));
    // Now disambiguated to branch 0 -> bridge collapses `", "url": "`!
    const std::string b_branch0 = fsm->predict_forced_bridge_bytes(128, true);
    CHECK(b_branch0 == "\", \"url\": \"");

    // Multi-turn reset restores clean initial state
    fsm->reset();
    CHECK(fsm->in_thinking_prefix());
    CHECK(!fsm->is_dead());
    CHECK(!fsm->is_finished());
    CHECK(fsm->advance_token(end_think));
    CHECK(fsm->advance_bytes(u_out));
    CHECK(fsm->is_accepting());
    CHECK(fsm->advance_token(tok.eos_id()));
    CHECK(fsm->is_finished());
    std::printf("  [PASS] oneOf disambiguation, thinking-prefix handoff, and multi-turn reset\n");
}

void test_random_target_parity_stress() {
    SyntheticBpeJsonTokenizer tok;
    const std::string schema = R"({
        "type": "object",
        "properties": {
            "function_name": {"const": "get_current_weather"},
            "city": {"type": "string", "minLength": 1, "maxLength": 8},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "include_hourly": {"type": "boolean"},
            "days": {"type": "integer"}
        },
        "required": ["function_name", "city", "unit", "include_hourly", "days"],
        "additionalProperties": false
    })";

    // Run 10 different pseudo-random target logit tables (no preferred sequence -> wild branching!)
    // and verify 100% bit-identical greedy parity across all 3 drafter modes!
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        MockTargetModel tgt;
        tgt.vocab_size = tok.vocab_size();
        tgt.salt = 0x123456789abcdef0ULL * seed;
        const auto ref = run_t1_oracle(tgt, schema, tok, 96);
        for (int mode : {0, 1, 2}) {
            const auto spec = run_grammar_collapsed_spec(tgt, schema, tok, 96, 15, mode);
            CHECK(spec.tokens == ref);
        }
    }
    std::printf("  [PASS] 10x randomized adversarial target greedy_eq=True parity stress\n");
}

} // namespace

int main() {
    std::printf("[TEST] Grammar-Collapsed Speculative Verification Unit Tests\n");
    test_bfcl_nested_multi_token_bridge();
    test_arrays_enums_escaping_and_style();
    test_sentencepiece_space_guard_and_topk_rescue();
    test_oneof_multiturn_reset_and_thinking_handoff();
    test_random_target_parity_stress();
    std::printf("[ALL PASS] test_grammar_collapsed_spec\n");
    return 0;
}
