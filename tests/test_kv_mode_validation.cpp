// Pure C++20 L0 CPU Unit Test for Track E E8-0 Unified RequestedKvMode & Validation
// (`test_kv_mode_validation.cpp`) — ZERO CUDA headers required!
//
// Verifies:
//   1. `parse_kv_mode` for all canonical names (case-insensitive), legacy aliases, and invalid inputs
//      (leaving `out` untouched on failure) + `kv_mode_name` round-trips.
//   2. `supported_kv_modes_for_arch` & `supported_kv_mode_names_for_arch` across all 4 `ArchFamily`s
//      plus unknown enum fail-closed behavior.
//   3. `validate_kv_mode_for_arch` exhaustive 4x8 matrix: `Auto` acceptance, exact supported sets,
//      and fail-closed error messages listing exact supported modes (covering all 5 former
//      silent-fallback bugs).
//   4. `ServerConfig` backward-compat flag sync (`apply_requested_kv_mode`, `effective_requested_kv_mode`),
//      Track D3a default fields, and `RunnerInfo::supported_kv_modes`.

#include "optc/model_runner.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

static void test_parse_kv_mode_and_names() {
    struct ValidCase {
        const char* input;
        RequestedKvMode expected;
        const char* canonical;
    };
    const ValidCase valid_cases[] = {
        {"auto",       RequestedKvMode::Auto,   "auto"},
        {"AUTO",       RequestedKvMode::Auto,   "auto"},
        {"AuTo",       RequestedKvMode::Auto,   "auto"},
        {"bf16",       RequestedKvMode::Bf16,   "bf16"},
        {"BF16",       RequestedKvMode::Bf16,   "bf16"},
        {"Bf16",       RequestedKvMode::Bf16,   "bf16"},
        {"fp16",       RequestedKvMode::Fp16,   "fp16"},
        {"FP16",       RequestedKvMode::Fp16,   "fp16"},
        {"k8v8",       RequestedKvMode::K8v8,   "k8v8"},
        {"K8V8",       RequestedKvMode::K8v8,   "k8v8"},
        {"nvfp4",      RequestedKvMode::Nvfp4,  "nvfp4"},
        {"NVFP4",      RequestedKvMode::Nvfp4,  "nvfp4"},
        {"nvfp4-g16",  RequestedKvMode::Nvfp4,  "nvfp4"},
        {"NVFP4_G16",  RequestedKvMode::Nvfp4,  "nvfp4"},
        {"k6v4",       RequestedKvMode::K6v4,   "k6v4"},
        {"K6V4",       RequestedKvMode::K6v4,   "k6v4"},
        {"k4v4",       RequestedKvMode::K4v4,   "k4v4"},
        {"K4V4",       RequestedKvMode::K4v4,   "k4v4"},
        {"k4v2",       RequestedKvMode::K4v2,   "k4v2"},
        {"K4V2",       RequestedKvMode::K4v2,   "k4v2"},
        {"defect",     RequestedKvMode::Defect, "defect"},
        {"DEFECT",     RequestedKvMode::Defect, "defect"},
        {"defect2",    RequestedKvMode::Defect, "defect"},
        {"DEFECT-544", RequestedKvMode::Defect, "defect"},
    };
    for (const auto& tc : valid_cases) {
        RequestedKvMode out = RequestedKvMode::Auto;
        CHECK(parse_kv_mode(tc.input, out));
        CHECK(out == tc.expected);
        CHECK(std::string(kv_mode_name(out)) == tc.canonical);
    }

    const char* invalid_cases[] = {
        "",
        " ",
        " bf16",
        "bf16 ",
        "fp8",
        "fp32",
        "bf32",
        "int4",
        "int8",
        "k8v4",
        "k4v8",
        "k2v2",
        "defect3",
        "nvfp4-g32",
        "none",
        "unknown",
    };
    for (const char* bad : invalid_cases) {
        RequestedKvMode out = RequestedKvMode::K4v4;
        CHECK(!parse_kv_mode(bad, out));
        // `out` must remain unmodified on failure
        CHECK(out == RequestedKvMode::K4v4);
    }
    CHECK(std::string(kv_mode_name(static_cast<RequestedKvMode>(255))) == "unknown");
    std::printf("  [PASS 1/4] parse_kv_mode (all canonical, mixed-case, aliases, invalid inputs) + kv_mode_name\n");
}

static bool vec_contains(const std::vector<RequestedKvMode>& v, RequestedKvMode m) {
    for (RequestedKvMode x : v) {
        if (x == m) return true;
    }
    return false;
}

static void test_supported_modes_table() {
    const auto qwen4 = supported_kv_modes_for_arch(ArchFamily::QWEN4_EXP);
    CHECK(qwen4 == (std::vector<RequestedKvMode>{
        RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::Nvfp4,
        RequestedKvMode::K6v4, RequestedKvMode::K4v4, RequestedKvMode::Defect}));

    const auto muse = supported_kv_modes_for_arch(ArchFamily::DENSE_HYBRID);
    CHECK(muse == (std::vector<RequestedKvMode>{
        RequestedKvMode::Bf16, RequestedKvMode::K8v8, RequestedKvMode::Nvfp4,
        RequestedKvMode::K6v4, RequestedKvMode::K4v4}));

    const auto nano = supported_kv_modes_for_arch(ArchFamily::NEMOCHONK_LATENT_MOE);
    CHECK(nano == (std::vector<RequestedKvMode>{
        RequestedKvMode::Fp16, RequestedKvMode::K8v8, RequestedKvMode::Nvfp4,
        RequestedKvMode::K6v4, RequestedKvMode::K4v4, RequestedKvMode::Defect}));

    const auto fn = supported_kv_modes_for_arch(ArchFamily::FLASH_NEXT_EXL3);
    CHECK(fn == (std::vector<RequestedKvMode>{
        RequestedKvMode::Nvfp4, RequestedKvMode::K6v4, RequestedKvMode::K4v4, RequestedKvMode::Defect}));

    const auto afmoe = supported_kv_modes_for_arch(ArchFamily::AFMOE);
    CHECK(afmoe == (std::vector<RequestedKvMode>{
        RequestedKvMode::K8v8, RequestedKvMode::Bf16, RequestedKvMode::K4v4, RequestedKvMode::K4v2, RequestedKvMode::Defect}));

    const auto mm2 = supported_kv_modes_for_arch(ArchFamily::MINIMAX_M2);
    CHECK(mm2 == (std::vector<RequestedKvMode>{
        RequestedKvMode::K8v8, RequestedKvMode::Bf16, RequestedKvMode::K4v4, RequestedKvMode::K4v2, RequestedKvMode::Defect}));

    const auto muse_names = supported_kv_mode_names_for_arch(ArchFamily::DENSE_HYBRID);
    CHECK(muse_names == (std::vector<std::string>{"bf16", "k8v8", "nvfp4", "k6v4", "k4v4"}));

    const auto bad_arch = supported_kv_modes_for_arch(static_cast<ArchFamily>(99));
    CHECK(bad_arch.empty());
    std::printf("  [PASS 2/4] supported_kv_modes_for_arch & supported_kv_mode_names_for_arch (all 4 arches + unknown)\n");
}

static void test_validate_kv_mode_matrix() {
    const ArchFamily all_arches[] = {
        ArchFamily::QWEN4_EXP,
        ArchFamily::DENSE_HYBRID,
        ArchFamily::NEMOCHONK_LATENT_MOE,
        ArchFamily::FLASH_NEXT_EXL3,
        ArchFamily::AFMOE,
        ArchFamily::MINIMAX_M2,
    };
    const RequestedKvMode all_modes[] = {
        RequestedKvMode::Auto,
        RequestedKvMode::Bf16,
        RequestedKvMode::Fp16,
        RequestedKvMode::K8v8,
        RequestedKvMode::Nvfp4,
        RequestedKvMode::K6v4,
        RequestedKvMode::K4v4,
        RequestedKvMode::K4v2,
        RequestedKvMode::Defect,
    };

    for (ArchFamily arch : all_arches) {
        const auto supported = supported_kv_modes_for_arch(arch);
        const auto supported_names = supported_kv_mode_names_for_arch(arch);

        // Auto must always be accepted with empty error output.
        std::string auto_err = "stale";
        CHECK(validate_kv_mode_for_arch(arch, RequestedKvMode::Auto, auto_err));
        CHECK(auto_err.empty());

        for (RequestedKvMode mode : all_modes) {
            if (mode == RequestedKvMode::Auto) continue;
            std::string err = "stale";
            const bool ok = validate_kv_mode_for_arch(arch, mode, err);
            const bool expected = vec_contains(supported, mode);
            CHECK(ok == expected);
            if (expected) {
                CHECK(err.empty());
            } else {
                CHECK(!err.empty());
                CHECK(err.find(kv_mode_name(mode)) != std::string::npos);
                // Error message MUST enumerate every supported mode for this architecture.
                for (const std::string& sm : supported_names) {
                    CHECK(err.find(sm) != std::string::npos);
                }
            }
        }
    }

    // Explicit regression assertions for Wave 2 E8-2/E8-3 parity + fail-closed unsupported modes:
    std::string err;
    // E8-2/E8-3: NVFP4 and K6V4 are now accepted across ALL 4 legacy architectures!
    for (ArchFamily arch : {ArchFamily::QWEN4_EXP, ArchFamily::DENSE_HYBRID,
                            ArchFamily::NEMOCHONK_LATENT_MOE, ArchFamily::FLASH_NEXT_EXL3}) {
        CHECK(validate_kv_mode_for_arch(arch, RequestedKvMode::Nvfp4, err));
        CHECK(err.empty());
        CHECK(validate_kv_mode_for_arch(arch, RequestedKvMode::K6v4, err));
        CHECK(err.empty());
        // K4V2 is D=128 codec specific (AFMoE / MiniMax-M2) and must fail-closed on non-D128 arches
        CHECK(!validate_kv_mode_for_arch(arch, RequestedKvMode::K4v2, err));
        CHECK(err.find("k4v2") != std::string::npos);
    }
    CHECK(validate_kv_mode_for_arch(ArchFamily::AFMOE, RequestedKvMode::K4v2, err));
    CHECK(err.empty());
    CHECK(validate_kv_mode_for_arch(ArchFamily::MINIMAX_M2, RequestedKvMode::K4v2, err));
    CHECK(err.empty());
    // Unsupported pairs MUST still fail closed with full supported-mode enumeration:
    // Qwen4 + fp16
    CHECK(!validate_kv_mode_for_arch(ArchFamily::QWEN4_EXP, RequestedKvMode::Fp16, err));
    CHECK(err.find("qwen4_exp") != std::string::npos && err.find("fp16") != std::string::npos);
    // Muse + defect (and fp16)
    CHECK(!validate_kv_mode_for_arch(ArchFamily::DENSE_HYBRID, RequestedKvMode::Defect, err));
    CHECK(err.find("dense_hybrid") != std::string::npos && err.find("defect") != std::string::npos);
    // Nano + bf16
    CHECK(!validate_kv_mode_for_arch(ArchFamily::NEMOCHONK_LATENT_MOE, RequestedKvMode::Bf16, err));
    CHECK(err.find("nemochonk_latent_moe") != std::string::npos && err.find("fp16") != std::string::npos);
    // Flash-Next + bf16/fp16/k8v8
    CHECK(!validate_kv_mode_for_arch(ArchFamily::FLASH_NEXT_EXL3, RequestedKvMode::Bf16, err));
    CHECK(!validate_kv_mode_for_arch(ArchFamily::FLASH_NEXT_EXL3, RequestedKvMode::Fp16, err));
    CHECK(!validate_kv_mode_for_arch(ArchFamily::FLASH_NEXT_EXL3, RequestedKvMode::K8v8, err));
    CHECK(err.find("flash_next_exl3") != std::string::npos && err.find("nvfp4") != std::string::npos &&
          err.find("k6v4") != std::string::npos && err.find("k4v4") != std::string::npos && err.find("defect") != std::string::npos);

    // Unknown architecture must fail closed even for Auto.
    CHECK(!validate_kv_mode_for_arch(static_cast<ArchFamily>(99), RequestedKvMode::Auto, err));
    CHECK(!err.empty());
    std::printf("  [PASS 3/4] validate_kv_mode_for_arch (full 4x8 matrix + all 5 silent-fallback regressions + unknown arch)\n");
}

static void test_server_config_sync_and_d3a_fields() {
    ServerConfig cfg;
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Auto);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::Auto);
    CHECK(cfg.cold_kv_spill_dir.empty());
    CHECK(cfg.cold_kv_ram_gb == 0.0);
    CHECK(cfg.cold_kv_nvme_gb == 0.0);
    CHECK(cfg.prefix_ram_mb == 0);

    apply_requested_kv_mode(cfg, RequestedKvMode::Nvfp4);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Nvfp4);
    CHECK(cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::Nvfp4);

    apply_requested_kv_mode(cfg, RequestedKvMode::Defect);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Defect);
    CHECK(!cfg.nvfp4_kv && cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::Defect);

    apply_requested_kv_mode(cfg, RequestedKvMode::K4v4);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::K4v4);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::K4v4);

    apply_requested_kv_mode(cfg, RequestedKvMode::K8v8);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::K8v8);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && cfg.k8v8_only_kv && !cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::K8v8);

    apply_requested_kv_mode(cfg, RequestedKvMode::Bf16);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Bf16);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::Bf16);

    apply_requested_kv_mode(cfg, RequestedKvMode::Fp16);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Fp16);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::Fp16);

    apply_requested_kv_mode(cfg, RequestedKvMode::K6v4);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::K6v4);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::K6v4);

    apply_requested_kv_mode(cfg, RequestedKvMode::K4v2);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::K4v2);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && cfg.k8v8_only_explicit_off);
    CHECK(effective_requested_kv_mode(cfg) == RequestedKvMode::K4v2);

    apply_requested_kv_mode(cfg, RequestedKvMode::Auto);
    CHECK(cfg.requested_kv_mode == RequestedKvMode::Auto);
    CHECK(!cfg.nvfp4_kv && !cfg.defect_kv && !cfg.k4v4_only_kv && !cfg.k8v8_only_kv && !cfg.k8v8_only_explicit_off);

    // Legacy bool-only callers still resolve cleanly via `effective_requested_kv_mode`.
    ServerConfig legacy_cfg;
    legacy_cfg.defect_kv = true;
    CHECK(effective_requested_kv_mode(legacy_cfg) == RequestedKvMode::Defect);

    RunnerInfo ri;
    ri.supported_kv_modes = supported_kv_mode_names_for_arch(ArchFamily::QWEN4_EXP);
    CHECK(ri.supported_kv_modes.size() == 6);
    std::printf("  [PASS 4/4] ServerConfig KV-flag sync + legacy bool fallback + D3a fields + RunnerInfo::supported_kv_modes\n");
}

int main() {
    std::printf("[TEST] Track E E8-0 RequestedKvMode & Validation Suite (L0 CPU)\n");
    test_parse_kv_mode_and_names();
    test_supported_modes_table();
    test_validate_kv_mode_matrix();
    test_server_config_sync_and_d3a_fields();
    std::printf("[ALL PASS] test_kv_mode_validation: 4/4 suites passed!\n");
    return 0;
}
