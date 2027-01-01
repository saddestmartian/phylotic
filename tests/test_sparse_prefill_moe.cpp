// Pure-CPU C++20 unit tests for opt-in Prefill-Only Adaptive Sparse-MoE routing policy
// (`include/optc/tier_c_codesign.hpp`: SparsePrefillMoeConfig, SparsePrefillMoePod, fail-closed parsers).

#include "optc/tier_c_codesign.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

void clear_sparse_pp_env() {
    set_env_var("OPTC_SPARSE_PP_MOE", "");
    set_env_var("OPTC_SPARSE_PP_K_LOW", "");
    set_env_var("OPTC_SPARSE_PP_TAU", "");
    set_env_var("OPTC_SPARSE_PP_BETA_TAU", "");
    set_env_var("OPTC_SPARSE_PP_SINK", "");
    set_env_var("OPTC_SPARSE_PP_TAIL", "");
    set_env_var("OPTC_SPARSE_PP_MIN_PROMPT", "");
    set_env_var("OPTC_SPARSE_PP_LAYER_MIN", "");
    set_env_var("OPTC_SPARSE_PP_LAYER_MAX", "");
    set_env_var("OPTC_SPARSE_PP_QSA_POLICY", "");
    set_env_var("OPTC_SPARSE_PP_STATS", "");
}

void test_mode_parsing_fail_closed() {
    using optc::tier_c::detail::parse_sparse_pp_mode_str;
    CHECK(parse_sparse_pp_mode_str(nullptr) == 0, "nullptr -> OFF");
    CHECK(parse_sparse_pp_mode_str("") == 0, "empty -> OFF");
    CHECK(parse_sparse_pp_mode_str("   ") == 0, "whitespace -> OFF");
    CHECK(parse_sparse_pp_mode_str("0") == 0, "0 -> OFF");
    CHECK(parse_sparse_pp_mode_str(" OFF ") == 0, "trimmed OFF -> OFF");
    CHECK(parse_sparse_pp_mode_str("false") == 0, "false -> OFF");
    CHECK(parse_sparse_pp_mode_str("no") == 0, "no -> OFF");
    CHECK(parse_sparse_pp_mode_str("1") == 1, "1 -> uniform");
    CHECK(parse_sparse_pp_mode_str(" Uniform ") == 1, "Uniform -> uniform");
    CHECK(parse_sparse_pp_mode_str("2") == 2, "2 -> router_conc");
    CHECK(parse_sparse_pp_mode_str("router_conc") == 2, "router_conc -> 2");
    CHECK(parse_sparse_pp_mode_str("rconc") == 2, "rconc -> 2");
    CHECK(parse_sparse_pp_mode_str("3") == 3, "3 -> gdn_beta");
    CHECK(parse_sparse_pp_mode_str("gdn_beta") == 3, "gdn_beta -> 3");
    CHECK(parse_sparse_pp_mode_str("BETA") == 3, "BETA -> 3");
    CHECK(parse_sparse_pp_mode_str("4") == 4, "4 -> hybrid");
    CHECK(parse_sparse_pp_mode_str("hybrid") == 4, "hybrid -> 4");
    // Fail-closed on garbage, negative numbers, partial prefixes
    CHECK(parse_sparse_pp_mode_str("5") == 0, "5 -> fail closed OFF");
    CHECK(parse_sparse_pp_mode_str("-1") == 0, "-1 -> fail closed OFF");
    CHECK(parse_sparse_pp_mode_str("yes") == 0, "yes -> fail closed OFF");
    CHECK(parse_sparse_pp_mode_str("uniform_extra") == 0, "prefix garbage -> fail closed OFF");
    CHECK(parse_sparse_pp_mode_str("banana") == 0, "garbage -> fail closed OFF");
}

void test_env_validation_and_defaults() {
    clear_sparse_pp_env();
    {
        const auto cfg = optc::tier_c::sparse_prefill_moe_config_from_env();
        CHECK(!cfg.enabled(), "default OFF");
        CHECK(cfg.mode == 0, "default mode == 0");
        CHECK(cfg.k_low == 4, "default k_low == 4");
        CHECK(std::fabs(cfg.beta_tau - (-1.20f)) < 1e-6f, "default beta_tau == -1.20");
        CHECK(cfg.sink_tokens == 512, "default sink == 512");
        CHECK(cfg.tail_tokens == 2048, "default tail == 2048");
        CHECK(cfg.min_prompt == 4096, "default min_prompt == 4096");
        CHECK(cfg.layer_min == 0 && cfg.layer_max == 0, "default all layers");
    }

    // Valid overrides + invalid NaN/Inf/zero/out-of-range fail-closed retention of defaults
    set_env_var("OPTC_SPARSE_PP_MOE", "gdn_beta");
    set_env_var("OPTC_SPARSE_PP_K_LOW", "999");       // out of [1,16] -> keep default 4
    set_env_var("OPTC_SPARSE_PP_TAU", "nan");         // NaN -> keep default 0.75
    set_env_var("OPTC_SPARSE_PP_BETA_TAU", "0.0");    // 0.0 invalid -> keep default -1.20
    set_env_var("OPTC_SPARSE_PP_SINK", "-5");         // negative -> keep default 512
    set_env_var("OPTC_SPARSE_PP_MIN_PROMPT", "16");   // <64 -> keep default 4096
    {
        const auto cfg = optc::tier_c::sparse_prefill_moe_config_from_env();
        CHECK(cfg.enabled() && cfg.mode == 3 && cfg.uses_beta(), "gdn_beta enabled");
        CHECK(cfg.k_low == 4, "out-of-range k_low rejected");
        CHECK(std::fabs(cfg.tau - 0.75f) < 1e-6f, "NaN tau rejected");
        CHECK(std::fabs(cfg.beta_tau - (-1.20f)) < 1e-6f, "zero beta_tau rejected");
        CHECK(cfg.sink_tokens == 512, "negative sink rejected");
        CHECK(cfg.min_prompt == 4096, "too-small min_prompt rejected");
    }

    set_env_var("OPTC_SPARSE_PP_BETA_TAU", "inf");
    {
        const auto cfg = optc::tier_c::sparse_prefill_moe_config_from_env();
        CHECK(std::fabs(cfg.beta_tau - (-1.20f)) < 1e-6f, "Inf beta_tau rejected");
    }

    // Strict fail-closed stats flag parsing
    using optc::tier_c::detail::parse_sparse_pp_bool_str;
    CHECK(!parse_sparse_pp_bool_str(nullptr), "nullptr stats -> false");
    CHECK(!parse_sparse_pp_bool_str(""), "empty stats -> false");
    CHECK(!parse_sparse_pp_bool_str("0"), "0 stats -> false");
    CHECK(!parse_sparse_pp_bool_str("false"), "false stats -> false");
    CHECK(!parse_sparse_pp_bool_str("off"), "off stats -> false");
    CHECK(!parse_sparse_pp_bool_str("banana"), "garbage stats -> false");
    CHECK(!parse_sparse_pp_bool_str("2"), "numeric 2 stats -> false");
    CHECK(parse_sparse_pp_bool_str(" 1 "), "trimmed 1 stats -> true");
    CHECK(parse_sparse_pp_bool_str("True"), "True stats -> true");
    CHECK(parse_sparse_pp_bool_str(" ON "), "ON stats -> true");
    CHECK(parse_sparse_pp_bool_str("yes"), "yes stats -> true");
    set_env_var("OPTC_SPARSE_PP_STATS", "");
    CHECK(!optc::tier_c::sparse_prefill_stats_enabled(), "default unset stats -> false");
    clear_sparse_pp_env();
}

void test_chunk_bulk_boundaries() {
    optc::tier_c::SparsePrefillMoeConfig cfg{};
    cfg.mode = 3;
    cfg.sink_tokens = 512;
    cfg.tail_tokens = 2048;
    cfg.min_prompt  = 4096;

    int b0 = -1, b1 = -1;
    // Prompt below min_prompt -> disabled
    CHECK(!cfg.chunk_bulk_range(0, 4096, 4095, b0, b1), "below min_prompt disabled");

    // 60000-token prompt in 4096-token chunks:
    // Chunk 0 [0..4096): sink [0..512) protected -> bulk [512..4096)
    CHECK(cfg.chunk_bulk_range(0, 4096, 60000, b0, b1) && b0 == 512 && b1 == 4096, "chunk 0 protects sink");
    // Interior chunk [4096..8192): entire chunk prunable -> [0..4096)
    CHECK(cfg.chunk_bulk_range(4096, 4096, 60000, b0, b1) && b0 == 0 && b1 == 4096, "interior chunk full bulk");
    // Straddling tail chunk [57344..60000): prot_end = 57952 -> bulk [0..608)
    CHECK(cfg.chunk_bulk_range(57344, 2656, 60000, b0, b1) && b0 == 0 && b1 == 608, "straddling tail chunk clamped");
    // Final decode/suffix chunk entirely inside tail [58000..60000): disabled
    CHECK(!cfg.chunk_bulk_range(58000, 2000, 60000, b0, b1), "tail chunk fully protected");

    // Degenerate sink + tail >= prompt_len -> disabled
    cfg.sink_tokens = 3000;
    cfg.tail_tokens = 3000;
    CHECK(!cfg.chunk_bulk_range(0, 4096, 5000, b0, b1), "sink+tail>=prompt disabled");
}

void test_layer_and_pod_policies() {
    optc::tier_c::SparsePrefillMoeConfig cfg{};
    cfg.mode = 3; // gdn_beta
    cfg.k_low = 4;
    cfg.layer_min = 2;
    cfg.layer_max = -8; // 48L -> [2..40)

    CHECK(!cfg.layer_eligible(0, 48) && !cfg.layer_eligible(1, 48), "early layers excluded");
    CHECK(cfg.layer_eligible(2, 48) && cfg.layer_eligible(39, 48), "mid layers included");
    CHECK(!cfg.layer_eligible(40, 48) && !cfg.layer_eligible(47, 48), "late 8 layers excluded");

    float dummy_score = 0.5f;
    float dummy_sum   = 10.0f;

    // GDN layer with invalid/null beta -> fail closed!
    auto p_bad = cfg.build_pod(10, 48, /*is_gdn=*/true, 10, 4096, 4096, 60000, nullptr, nullptr, false);
    CHECK(!p_bad.active(10), "null beta on GDN fails closed");

    // GDN layer with valid beta -> active mode=3
    auto p_gdn = cfg.build_pod(10, 48, /*is_gdn=*/true, 10, 4096, 4096, 60000, &dummy_score, &dummy_sum, true);
    CHECK(p_gdn.active(10) && p_gdn.mode == 3 && p_gdn.bulk_beg == 0 && p_gdn.bulk_end == 4096, "GDN pod active");
    CHECK(!p_gdn.active(4), "k_low >= K disables pruning");
    CHECK(!p_gdn.active(17), "K > 16 fails closed");

    // QSA layer with auto qsa_policy (1 = reuse prev GDN beta)
    auto p_qsa_reuse = cfg.build_pod(11, 48, /*is_gdn=*/false, 10, 4096, 4096, 60000, &dummy_score, &dummy_sum, true);
    CHECK(p_qsa_reuse.active(10) && p_qsa_reuse.mode == 3 && p_qsa_reuse.beta_score == &dummy_score, "QSA reuses GDN beta");

    // QSA layer with qsa_policy=0 -> full K (inactive)
    cfg.qsa_policy = 0;
    auto p_qsa_full = cfg.build_pod(11, 48, /*is_gdn=*/false, 10, 4096, 4096, 60000, &dummy_score, &dummy_sum, true);
    CHECK(!p_qsa_full.active(10), "qsa_policy=0 keeps full K");

    // QSA layer with qsa_policy=2 (or beta unavailable) -> router_conc fallback (mode=2)
    cfg.qsa_policy = 2;
    auto p_qsa_rc = cfg.build_pod(11, 48, /*is_gdn=*/false, 10, 4096, 4096, 60000, nullptr, nullptr, false);
    CHECK(p_qsa_rc.active(10) && p_qsa_rc.mode == 2 && p_qsa_rc.beta_score == nullptr, "qsa_policy=2 falls back to router_conc");
}

} // namespace

int main() {
    test_mode_parsing_fail_closed();
    test_env_validation_and_defaults();
    test_chunk_bulk_boundaries();
    test_layer_and_pod_policies();
    if (g_failures == 0) {
        std::printf("[PASS] test_sparse_prefill_moe: all 4 suites passed.\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_sparse_prefill_moe: %d assertion(s) failed.\n", g_failures);
    return 1;
}
