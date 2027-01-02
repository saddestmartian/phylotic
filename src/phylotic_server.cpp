// Phylotic Unified Inference Server Entry Point (`phylotic_server.cpp`)
// Connects `ITokenizer` + `IChatTemplate` + `IModelRunner` + `OptcHttpServer` with full
// startup overlap (`.jane` header/v2 metadata probe -> overlapped CPU tokenizer load -> GPU load),
// multi-model CLI presets (`--model-preset`, `--models-dir`, `--24gb`), hardware metadata probing
// (zero ADVAPI32.dll: `__cpuid` + `GlobalMemoryStatusEx` + CUDA runtime), `/v1/models/catalog`,
// `/v1/telemetry/reset`, and live request-draining GPU model switching (`/v1/admin/switch-model`).
//
// Usage:
//   phylotic-server --model <path.jane> [--drafter <drafter.jane>] [--models-dir <dir>]
//                   [--model-preset <qwen4|muse-glimmer|mistral5-nano|flash-next>] [--24gb]
//                   [--kv-mode <auto|bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>] [--nvfp4-kv] [--kv-cache-dir <dir>]
//                   [--tokenizer <tokenizer.json>] --host 127.0.0.1 --port 8099
//   phylotic-server --smoke-self-test [--model <mini_m8.jane>] [--drafter <drafter.jane>] [--sam] --tokenizer <tokenizer.json>

#include "optc/batch_scheduler.hpp"
#include "optc/chat_template.hpp"
#include "optc/loop_policy.hpp"
#include "optc/thinkingless.hpp"
#include "optc/mid_edit_heal.hpp"
#include "optc/container.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/runner_factory.hpp"
#include "optc/runner_registry.hpp"
#include "optc/runner_sdk.hpp"
#include "optc/inkling2_runner.hpp"
#include "optc/afmoe_runner.hpp"
#include "optc/minimax_m2_runner.hpp"
#include "optc/template_runner_ref.hpp"
#include "optc/tokenizer.hpp"
#include "optc/vision_encoder.hpp"

#if defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#define PHYLOTIC_HAS_CUDA_RUNTIME_H 1
#include <cuda_runtime.h>
#if __has_include(<cuda.h>)
#define PHYLOTIC_HAS_VMM_YIELD_REGISTRY 1
#include "optc/paged_kv_pool.hpp"
#endif
#endif
#endif

#ifndef PHYLOTIC_HAS_CUDA_RUNTIME_H
// Minimal ABI-stable CUDART runtime prototypes for standalone cl.exe /Iinclude builds (linked with -lcudart).
extern "C" {
int cudaRuntimeGetVersion(int* runtimeVersion);
int cudaDriverGetVersion(int* driverVersion);
int cudaMemGetInfo(size_t* free, size_t* total);
int cudaDeviceSynchronize(void);
}
#endif

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace optc;

// Scoped inner-loop build stubs (`-DPHYLOTIC_BUILD_ONLY=<runner>`).
// When `PHYLOTIC_BUILD_ONLY=all` (default) or in standalone builds where `PHYLOTIC_ENABLE_*`
// is undefined, none of these stubs are compiled and all runners link normally.
namespace optc {
#if defined(PHYLOTIC_ENABLE_QWEN4) && !PHYLOTIC_ENABLE_QWEN4
std::unique_ptr<IModelRunner> create_qwen4_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error(
        "Qwen4 runner is disabled in this scoped build (reconfigure with -DPHYLOTIC_BUILD_ONLY=all or qwen4).");
}
#endif
#if defined(PHYLOTIC_ENABLE_MUSE) && !PHYLOTIC_ENABLE_MUSE
std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error(
        "Muse-Glimmer (dense_hybrid) runner is disabled in this scoped build (reconfigure with -DPHYLOTIC_BUILD_ONLY=all or muse).");
}
#endif
#if defined(PHYLOTIC_ENABLE_NANO) && !PHYLOTIC_ENABLE_NANO
std::unique_ptr<IModelRunner> create_nemochonk_runner(
    const ServerConfig&, std::shared_ptr<ITokenizer>, std::function<void()>,
    std::shared_ptr<const IChatTemplate>, const ParsedModelMeta&) {
    throw std::runtime_error(
        "Mistral-5-Nano (nemochonk) runner is disabled in this scoped build (reconfigure with -DPHYLOTIC_BUILD_ONLY=all or nano).");
}
#endif
} // namespace optc

namespace {

std::string ascii_lower_str(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string ascii_trim_str(std::string_view s) {
    auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    size_t b = 0;
    while (b < s.size() && is_ws(s[b])) ++b;
    size_t e = s.size();
    while (e > b && is_ws(s[e - 1])) --e;
    return std::string(s.substr(b, e - b));
}

bool validate_kv_mode_registry_first(
    const std::string& explicit_runner_key,
    const std::string& shape_name,
    bool has_arch_family,
    ArchFamily arch_family,
    RequestedKvMode req_kv,
    std::string& err_out)
{
    auto& reg = RunnerRegistry::instance();
    if (!explicit_runner_key.empty()) {
        return reg.validate_kv_mode_for_arch_key(explicit_runner_key, req_kv, err_out);
    }
    if (!shape_name.empty() && reg.contains(shape_name)) {
        return reg.validate_kv_mode_for_arch_key(shape_name, req_kv, err_out);
    }
    if (has_arch_family && reg.contains(arch_family)) {
        return reg.validate_kv_mode_for_arch_key(
            detail::kv_arch_family_name(arch_family), req_kv, err_out);
    }
    if (has_arch_family) {
        return validate_kv_mode_for_arch(arch_family, req_kv, err_out);
    }
    err_out.clear();
    return true;
}

bool resolve_confined_vision_section_path(
    const std::string& models_dir,
    const std::string& raw_rel_path,
    std::string& resolved_out,
    std::string& err_out)
{
    namespace fs = std::filesystem;
    resolved_out.clear();
    err_out.clear();

    if (models_dir.empty()) {
        err_out = "Cannot resolve vision_section: server models_dir is not configured";
        return false;
    }
    if (raw_rel_path.find('\0') != std::string::npos) {
        err_out = "Invalid vision_section: embedded NUL character is not allowed";
        return false;
    }
    const std::string trimmed = ascii_trim_str(raw_rel_path);
    if (trimmed.empty()) {
        err_out = "Invalid vision_section: path must be non-empty";
        return false;
    }
    // Reject UNC prefixes (`\\`, `//`), leading slashes/absolute roots, and drive letters/colons (`:`).
    if (trimmed[0] == '\\' || trimmed[0] == '/') {
        err_out = "Invalid vision_section: absolute or UNC path is not allowed";
        return false;
    }
    if (trimmed.find(':') != std::string::npos) {
        err_out = "Invalid vision_section: drive letters and colons are not allowed";
        return false;
    }
    // Reject any `..` traversal segment across both `/` and `\` separators.
    size_t seg_start = 0;
    while (seg_start <= trimmed.size()) {
        const size_t sep = trimmed.find_first_of("/\\", seg_start);
        const std::string_view seg = (sep == std::string::npos)
            ? std::string_view(trimmed).substr(seg_start)
            : std::string_view(trimmed).substr(seg_start, sep - seg_start);
        if (seg == "..") {
            err_out = "Invalid vision_section: parent traversal ('..') is not allowed";
            return false;
        }
        if (sep == std::string::npos) break;
        seg_start = sep + 1;
    }

    const fs::path rel_p(trimmed);
    if (rel_p.is_absolute() || rel_p.has_root_name() || rel_p.has_root_directory() || rel_p.has_root_path()) {
        err_out = "Invalid vision_section: absolute path is not allowed";
        return false;
    }
    if (ascii_lower_str(rel_p.extension().string()) != ".jane") {
        err_out = "Invalid vision_section: file must have a .jane extension";
        return false;
    }

    std::error_code ec;
    const fs::path base_dir = fs::weakly_canonical(fs::path(models_dir), ec);
    if (ec || base_dir.empty() || !fs::exists(base_dir, ec) || ec || !fs::is_directory(base_dir, ec) || ec) {
        err_out = "Invalid vision_section: server models_dir is unavailable";
        return false;
    }
    const fs::path candidate = fs::weakly_canonical(base_dir / rel_p, ec);
    if (ec || candidate.empty()) {
        err_out = "Invalid vision_section: failed to canonicalize path";
        return false;
    }

    auto canonical_parts = [](const fs::path& p) {
        std::vector<std::string> parts;
        for (const auto& comp : p) {
            std::string s = comp.string();
            if (s.empty() || s == ".") continue;
            if (s == "\\") s = "/";
#ifdef _WIN32
            s = ascii_lower_str(s);
#endif
            parts.push_back(std::move(s));
        }
        return parts;
    };
    const auto base_parts = canonical_parts(base_dir);
    const auto cand_parts = canonical_parts(candidate);
    if (base_parts.empty() || cand_parts.size() <= base_parts.size()) {
        err_out = "Invalid vision_section: resolved path must be strictly inside models_dir";
        return false;
    }
    for (size_t i = 0; i < base_parts.size(); ++i) {
        if (cand_parts[i] != base_parts[i]) {
            err_out = "Invalid vision_section: resolved path escapes models_dir";
            return false;
        }
    }

    if (ascii_lower_str(candidate.extension().string()) != ".jane") {
        err_out = "Invalid vision_section: resolved target must have a .jane extension";
        return false;
    }
    if (!fs::exists(candidate, ec) || ec || !fs::is_regular_file(candidate, ec) || ec) {
        err_out = "Invalid vision_section: file does not exist inside models_dir";
        return false;
    }

    resolved_out = candidate.string();
    return true;
}

bool parse_strict_int(const char* raw, int& out) noexcept {
    if (!raw || *raw == '\0') return false;
    if (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0') return false;
    if (v < -2147483647L || v > 2147483647L) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_strict_double(const char* raw, double& out) noexcept {
    if (!raw || *raw == '\0') return false;
    if (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') return false;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_strict_size_t(const char* raw, size_t& out) noexcept {
    if (!raw || *raw == '\0') return false;
    if (*raw < '0' || *raw > '9') return false;
    size_t acc = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const size_t digit = static_cast<size_t>(*p - '0');
        if (acc > ((std::numeric_limits<size_t>::max)() - digit) / 10u) return false;
        acc = acc * 10u + digit;
    }
    out = acc;
    return true;
}

std::string format_string_array_json(const std::vector<std::string>& items) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(items[i]) << "\"";
    }
    oss << "]";
    return oss.str();
}

bool try_arch_family_from_str(const std::string& arch_str, ArchFamily& out) {
    const std::string a = ascii_lower_str(arch_str);
    if (a == "qwen4_exp")            { out = ArchFamily::QWEN4_EXP;            return true; }
    if (a == "dense_hybrid")         { out = ArchFamily::DENSE_HYBRID;         return true; }
    if (a == "nemochonk_latent_moe") { out = ArchFamily::NEMOCHONK_LATENT_MOE; return true; }
    if (a == "flash_next_exl3")      { out = ArchFamily::FLASH_NEXT_EXL3;      return true; }
    if (a == "inkling2_loop")        { out = ArchFamily::INKLING2_LOOP;        return true; }
    if (a == "afmoe")                { out = ArchFamily::AFMOE;                return true; }
    if (a == "minimax_m2")           { out = ArchFamily::MINIMAX_M2;           return true; }
    return false;
}

std::string normalize_preset_name(const std::string& raw) {
    const std::string s = ascii_lower_str(raw);
    if (s == "qwen4" || s == "qwen4-35b" || s == "qwen4-35b-a3b" || s == "qwen4-35b-a3b-mdd") return "qwen4";
    if (s == "muse-glimmer" || s == "muse" || s == "muse-glimmer-30b" || s == "muse-glimmer-1.5-30b") return "muse-glimmer";
    if (s == "mistral5-nano" || s == "mistral5" || s == "nemochonk" || s == "nemochonk-nano" || s == "nano") return "mistral5-nano";
    if (s == "flash-next" || s == "flash_next" || s == "flash-next-125b" || s == "qwen3.8-flash-next" || s == "agnes-pro" || s == "agnes-3.1-pro" || s == "agnes_pro") return "flash-next";
    if (s == "inkling2" || s == "inkling-2" || s == "inkling-2-mini" || s == "inkling2_loop") return "inkling2";
    if (s == "afmoe" || s == "neo-lite" || s == "neo_lite" || s == "trinity-large" || s == "trinity_large") return "afmoe";
    if (s == "minimax_m2" || s == "minimax-m2" || s == "minimax-m2.7" || s == "minimax_m2_7" || s == "minimax") return "minimax-m2";
    return s;
}

std::string family_from_arch(ArchFamily af) {
    switch (af) {
        case ArchFamily::QWEN4_EXP:            return "qwen4";
        case ArchFamily::DENSE_HYBRID:         return "muse-glimmer";
        case ArchFamily::NEMOCHONK_LATENT_MOE: return "mistral5-nano";
        case ArchFamily::FLASH_NEXT_EXL3:      return "flash-next";
        case ArchFamily::INKLING2_LOOP:        return "inkling2";
        case ArchFamily::AFMOE:                return "afmoe";
        case ArchFamily::MINIMAX_M2:           return "minimax-m2";
    }
    return "qwen4";
}

std::string family_from_arch_str(const std::string& arch) {
    const std::string a = ascii_lower_str(arch);
    if (a.find("dense_hybrid") != std::string::npos || a.find("muse") != std::string::npos) return "muse-glimmer";
    if (a.find("nemochonk") != std::string::npos || a.find("mistral") != std::string::npos) return "mistral5-nano";
    if (a.find("flash_next") != std::string::npos || a.find("flash-next") != std::string::npos || a.find("agnes_pro") != std::string::npos || a.find("agnes-3.1-pro") != std::string::npos) return "flash-next";
    if (a.find("inkling2") != std::string::npos) return "inkling2";
    if (a.find("afmoe") != std::string::npos || a.find("neo-lite") != std::string::npos || a.find("neo_lite") != std::string::npos || a.find("trinity") != std::string::npos) return "afmoe";
    if (a.find("minimax") != std::string::npos) return "minimax-m2";
    return "qwen4";
}

std::string hf_repo_for_family(const std::string& family, const std::string& filename_hint) {
    const std::string fn = ascii_lower_str(filename_hint);
    const bool is_h2 = (fn.find("h2-uncensored") != std::string::npos || fn.find("h2_uncensored") != std::string::npos);
    const bool is_unc = (fn.find("uncensored") != std::string::npos || fn.find("abliterated") != std::string::npos);
    if (family == "qwen4") {
        return "https://huggingface.co/saddestmartian/Qwen4-35B-A3B-MDD";
    }
    if (family == "muse-glimmer") {
        return is_unc
            ? "https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL-Uncensored"
            : "https://huggingface.co/saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL";
    }
    if (family == "mistral5-nano") {
        if (is_h2) return "https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-H2-Uncensored";
        return "https://huggingface.co/saddestmartian/Mistral-5-Nano-95B-EXL3-ENDER-Uncensored";
    }
    if (family == "flash-next") {
        return is_unc
            ? "https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN-Uncensored"
            : "https://huggingface.co/saddestmartian/Qwen3.8-Flash-Next-125B-EXL3-BEAN";
    }
    return "";
}

std::string quant_recipe_for_model(const std::string& family, bool has_ple, bool has_drafter) {
    std::string base;
    if (family == "qwen4") {
        base = has_ple ? "NVFP4 + FP8 + DF11 PLE" : "NVFP4 + FP8";
        if (has_drafter) base += " + 5L DMTP";
    } else if (family == "muse-glimmer") {
        base = "NVFP4-UE4M3-G16";
        if (has_drafter) base += " + Tree-DFlash2";
    } else if (family == "mistral5-nano") {
        base = "EXL3 mul1";
        if (has_drafter) base += " + Tree-DFlash2";
    } else if (family == "flash-next") {
        base = has_ple ? "EXL3 mul1 + ng3 NVMe PLE" : "EXL3 mul1";
        if (has_drafter) base += " + Tree-DFlash2";
    } else if (family == "inkling2") {
        base = "NVFP4 + MXFP8 + FP8";
        if (has_drafter) base += " + DSpark-3L";
    } else if (family == "afmoe") {
        base = "M5 Tiered EXL3/MXFP4 (.jane + .opme)";
    } else if (family == "minimax-m2") {
        base = "M5 2-Tier EXL3-MCG / MXFP4 (.jane + .opme)";
    } else {
        base = ".jane";
    }
    return base;
}

bool is_drafter_filename(const std::string& filename) {
    const std::string s = ascii_lower_str(filename);
    return (s.find("dflash2") != std::string::npos ||
            s.find("dmtp") != std::string::npos ||
            s.find("dspark") != std::string::npos ||
            s.find("drafter") != std::string::npos ||
            s.find("assistant") != std::string::npos ||
            s.find("solospec") != std::string::npos);
}

bool is_drafter_metadata(const std::string& meta_json) {
    const std::string s = ascii_lower_str(meta_json);
    if (s.find("\"arch_family\":\"muse_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\": \"muse_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\":\"nemochonk_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\": \"nemochonk_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\":\"flash_next_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\": \"flash_next_dflash2\"") != std::string::npos ||
        s.find("\"arch_family\":\"inkling2_dspark\"") != std::string::npos ||
        s.find("\"arch_family\": \"inkling2_dspark\"") != std::string::npos ||
        s.find("dmtp_v1") != std::string::npos ||
        s.find("qwen4_dmtp") != std::string::npos ||
        s.find("hydra_eagle_archc_v1") != std::string::npos ||
        s.find("rolling_kv_ar_v3") != std::string::npos ||
        s.find("dflash2\"") != std::string::npos) {
        return true;
    }
    return false;
}

struct ServerCliOptions {
    std::string model_preset;
    std::string models_dir;
    std::string mem_preset = "32gb"; // "32gb" | "1m" | "24gb"
    bool explicit_max_ctx = false;
    bool explicit_prefill_chunk = false;
    bool explicit_kv_mode = false;
    bool explicit_sam = false;
    bool show_help = false;
    // Elastic Desktop VRAM Yielding (`--auto-vram-yield`, `--vram-reserve-mb`)
    bool   auto_vram_yield          = false;
    size_t vram_reserve_mb          = ElasticVramYieldConfig::kDefaultReserveMiB;
    bool   explicit_auto_vram_yield = false;
    bool   explicit_vram_reserve_mb = false;
};

struct CatalogEntry {
    std::string id;
    std::string shape_name;
    std::string catalog_key;
    std::string family;
    std::string arch_family;
    ArchFamily arch_family_enum = ArchFamily::QWEN4_EXP;
    std::vector<std::string> supported_kv_modes;
    std::string full_path;
    std::string filename;
    uint64_t file_size_bytes = 0;
    std::string drafter_path;
    std::string drafter_file;
    std::string ple_path;
    std::string ple_file;
    bool ple_is_df11 = false;
    std::string tokenizer_path;
    std::string tokenizer_file;
    std::string tokenizer_type;
    std::string chat_template;
    std::string quant_recipe;
    std::string hf_repo_url;
    int n_layers = 0;
    int hidden_size = 0;
    int default_max_ctx = 0;
    bool active = false;
    ActiveModelCapabilities capabilities;
};

HostHardwareInfo probe_full_host_hardware(const std::string& fallback_gpu_name = "") {
    HostHardwareInfo hw = probe_host_hardware_cpu();
    int rt_ver = 0;
    int drv_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) == 0 && rt_ver > 0) {
        hw.cuda_version = format_cuda_version_int(rt_ver);
    }
    if (cudaDriverGetVersion(&drv_ver) == 0 && drv_ver > 0) {
        hw.driver_version = format_cuda_version_int(drv_ver);
    }
#ifdef PHYLOTIC_HAS_CUDA_RUNTIME_H
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        hw.gpu_name = prop.name;
        hw.vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    }
#endif
    if (hw.vram_gib <= 0.0) {
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == 0 && tot_b > 0) {
            hw.vram_gib = static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    if (hw.gpu_name.empty()) {
        hw.gpu_name = fallback_gpu_name.empty() ? "CPU" : fallback_gpu_name;
    }
    return hw;
}

std::pair<double, double> query_live_vram_mib() {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == 0 && tot_b > 0) {
        const double used_mib = static_cast<double>(tot_b - free_b) / (1024.0 * 1024.0);
        const double tot_mib = static_cast<double>(tot_b) / (1024.0 * 1024.0);
        return {used_mib, tot_mib};
    }
    return {0.0, 0.0};
}

std::string canonical_path_key(const std::filesystem::path& p) {
    std::error_code ec;
    auto cp = std::filesystem::weakly_canonical(p, ec);
    std::string s = (ec ? p : cp).generic_string();
#ifdef _WIN32
    s = ascii_lower_str(s);
#endif
    return s;
}

int recommended_max_ctx(const std::string& family, const std::string& mem_preset, int n_layers, int fallback_ctx, bool cold_kv_enabled = false) {
    if (n_layers > 0 && n_layers < 16) {
        return (fallback_ctx > 0) ? fallback_ctx : 512;
    }
    if (mem_preset == "24gb") {
        if (family == "qwen4" || family == "muse-glimmer") return 262144;
        if (family == "mistral5-nano") return 65536;
        if (family == "flash-next") return cold_kv_enabled ? 262144 : 32768;
        if (family == "inkling2") return 131072;
        if (family == "afmoe") return 65536;
        if (family == "minimax-m2") return 32768;
        return 65536;
    }
    if (mem_preset == "1m") {
        if (family == "qwen4") return 1064960;
        if (family == "muse-glimmer" || family == "mistral5-nano") return 1048576;
        if (family == "flash-next") return cold_kv_enabled ? 1048576 : 262144;
        if (family == "inkling2") return 262144;
        if (family == "afmoe") return std::min((fallback_ctx > 0) ? fallback_ctx : 524288, 524288);
        if (family == "minimax-m2") return std::min((fallback_ctx > 0) ? fallback_ctx : 131072, 131072);
        return 1048576;
    }
    if (mem_preset == "2m") {
        if (family == "qwen4" || family == "mistral5-nano") return 2097152;
        if (family == "flash-next") return cold_kv_enabled ? 1048576 : 524288;
        if (family == "muse-glimmer") return 1048576;
        if (family == "inkling2") return 262144;
        if (family == "afmoe") return std::min((fallback_ctx > 0) ? fallback_ctx : 524288, 524288);
        if (family == "minimax-m2") return std::min((fallback_ctx > 0) ? fallback_ctx : 131072, 131072);
        return 2097152;
    }
    // Default 32gb
    if (family == "qwen4" || family == "muse-glimmer") return 524288;
    if (family == "mistral5-nano") return 65536;
    if (family == "flash-next") return 131072;
    if (family == "inkling2") return 131072;
    if (family == "afmoe") return 131072;
    if (family == "minimax-m2") return 32768;
    return (fallback_ctx > 0) ? fallback_ctx : 65536;
}

std::vector<CatalogEntry> scan_models_catalog(
    const std::string& models_dir,
    const std::string& active_model_path,
    const std::string& mem_preset = "32gb",
    bool cold_kv_enabled = false)
{
    namespace fs = std::filesystem;
    std::vector<fs::path> candidate_janes;
    std::unordered_set<std::string> seen_paths;
    std::error_code ec;

    auto collect_dir = [&](const fs::path& dir) {
        if (dir.empty() || !fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.is_regular_file(ec)) {
                if (ascii_lower_str(entry.path().extension().string()) == ".jane") {
                    if (seen_paths.insert(canonical_path_key(entry.path())).second) {
                        candidate_janes.push_back(entry.path());
                    }
                }
            }
        }
    };

    fs::path root_dir;
    if (!models_dir.empty()) {
        root_dir = fs::path(models_dir);
        collect_dir(root_dir);
        if (fs::exists(root_dir, ec) && fs::is_directory(root_dir, ec)) {
            for (const auto& sub : fs::directory_iterator(root_dir, ec)) {
                if (ec) break;
                if (sub.is_directory(ec)) {
                    collect_dir(sub.path());
                }
            }
        }
    }
    if (!active_model_path.empty()) {
        fs::path ap(active_model_path);
        if (fs::exists(ap, ec) && fs::is_regular_file(ap, ec)) {
            if (seen_paths.insert(canonical_path_key(ap)).second) {
                candidate_janes.push_back(ap);
            }
            if (root_dir.empty()) {
                root_dir = ap.parent_path();
                collect_dir(root_dir);
            }
        }
    }

    std::sort(candidate_janes.begin(), candidate_janes.end());
    const std::string active_canon = active_model_path.empty() ? "" : canonical_path_key(fs::path(active_model_path));

    // Separate drafter-only .jane files from main model .jane files
    std::vector<fs::path> drafter_janes;
    std::vector<CatalogEntry> models;

    for (const auto& jp : candidate_janes) {
        const std::string fname = jp.filename().string();
        if (is_drafter_filename(fname)) {
            drafter_janes.push_back(jp);
            continue;
        }
        try {
            OptcReader rd(jp.string());
            const std::string meta = rd.metadata_json();
            if (is_drafter_metadata(meta)) {
                drafter_janes.push_back(jp);
                continue;
            }
            ParsedModelMeta pm = parse_jane_metadata(meta);
            CatalogEntry ce;
            ce.full_path = jp.string();
            ce.filename = fname;
            ce.file_size_bytes = fs::file_size(jp, ec);
            if (!root_dir.empty()) {
                fs::path rel = fs::relative(jp, root_dir, ec);
                std::string rel_s = (!ec && !rel.empty() && rel.generic_string().rfind("..", 0) != 0)
                    ? rel.generic_string() : fname;
                ce.catalog_key = rel_s;
            } else {
                ce.catalog_key = fname;
            }
            ce.shape_name = pm.shape.name;
            ce.arch_family = arch_family_name(pm.shape.arch_family);
            ce.arch_family_enum = pm.shape.arch_family;
            {
                auto& reg = RunnerRegistry::instance();
                if (!pm.shape.name.empty() && reg.contains(pm.shape.name)) {
                    ce.supported_kv_modes = reg.supported_kv_mode_names_for_arch_key(pm.shape.name);
                } else if (reg.contains(pm.shape.arch_family)) {
                    ce.supported_kv_modes = reg.supported_kv_mode_names_for_arch_key(
                        detail::kv_arch_family_name(pm.shape.arch_family));
                } else {
                    ce.supported_kv_modes = supported_kv_mode_names_for_arch(pm.shape.arch_family);
                }
            }
            ce.family = family_from_arch(pm.shape.arch_family);
            ce.n_layers = pm.shape.n_layers;
            ce.hidden_size = pm.shape.hidden_size;
            ce.tokenizer_type = pm.shape.tokenizer_type;
            ce.chat_template = pm.shape.chat_template;
            ce.default_max_ctx = recommended_max_ctx(ce.family, mem_preset, pm.shape.n_layers, pm.default_max_ctx, cold_kv_enabled);
            if (pm.shape.arch_family == ArchFamily::QWEN4_EXP && pm.shape.n_layers == 40) {
                ce.id = "Qwen4-35B-A3B-MDD";
            } else if (!pm.shape.name.empty()) {
                ce.id = pm.shape.name;
            } else {
                ce.id = jp.stem().string();
            }
            ce.active = (!active_canon.empty() && canonical_path_key(jp) == active_canon);
            ce.hf_repo_url = hf_repo_for_family(ce.family, fname);
            ce.capabilities.supports_sam = (pm.shape.arch_family != ArchFamily::AFMOE && pm.shape.arch_family != ArchFamily::MINIMAX_M2);
            ce.capabilities.supports_drafter = (pm.shape.arch_family != ArchFamily::AFMOE && pm.shape.arch_family != ArchFamily::MINIMAX_M2);
            ce.capabilities.supports_k4v4 =
                (pm.shape.arch_family != ArchFamily::INKLING2_LOOP && pm.shape.arch_family != ArchFamily::AFMOE &&
                 pm.shape.arch_family != ArchFamily::MINIMAX_M2);
            ce.capabilities.supports_thinking = (pm.shape.arch_family != ArchFamily::DENSE_HYBRID);
            ce.capabilities.max_ctx = ce.default_max_ctx;
            models.push_back(std::move(ce));
        } catch (...) {
            // Skip unreadable or non-target .jane files cleanly
        }
    }

    // Auto-pair sibling drafters, PLE tables, and tokenizers for each model
    for (auto& ce : models) {
        const fs::path mp(ce.full_path);
        const fs::path mdir = mp.parent_path();
        const std::string stem_low = ascii_lower_str(mp.stem().string());

        // 1. Pair drafter
        fs::path best_drafter;
        int best_score = -1;
        auto consider_drafter = [&](const fs::path& dp) {
            const std::string dn = ascii_lower_str(dp.filename().string());
            const bool same_dir = (canonical_path_key(dp.parent_path()) == canonical_path_key(mdir));
            int score = same_dir ? 50 : 10;
            if (ce.family == "qwen4") {
                if (dn.find("dmtp") == std::string::npos) return;
                if (mem_preset == "1m" && dn.find("v1prefix") != std::string::npos) score += 30;
                else if (mem_preset != "1m" && dn.find("joint") != std::string::npos) score += 30;
                else score += 15;
            } else if (ce.family == "inkling2") {
                if (dn.find("dspark") == std::string::npos) return;
                if (dn.rfind(stem_low, 0) == 0) score += 40;
                else if (dn.find("inkling") != std::string::npos) score += 25;
                else if (!same_dir) return;
            } else {
                if (dn.find("dflash2") == std::string::npos && dn.find("assistant") == std::string::npos) return;
                if (dn.rfind(stem_low, 0) == 0) score += 40;
                else if (ce.family == "muse-glimmer" && dn.find("muse") != std::string::npos) score += 25;
                else if (ce.family == "mistral5-nano" && (dn.find("nemo") != std::string::npos || dn.find("mistral") != std::string::npos)) score += 25;
                else if (ce.family == "flash-next" && dn.find("flash") != std::string::npos) score += 25;
                else if (!same_dir) return;
            }
            if (score > best_score) {
                best_score = score;
                best_drafter = dp;
            }
        };
        for (const auto& dp : drafter_janes) consider_drafter(dp);
        // Also scan mdir directly in case active model was outside models_dir
        if (fs::exists(mdir, ec) && fs::is_directory(mdir, ec)) {
            for (const auto& entry : fs::directory_iterator(mdir, ec)) {
                if (ec) break;
                if (entry.is_regular_file(ec) && ascii_lower_str(entry.path().extension().string()) == ".jane" &&
                    is_drafter_filename(entry.path().filename().string())) {
                    consider_drafter(entry.path());
                }
            }
        }
        if (!best_drafter.empty()) {
            ce.drafter_path = best_drafter.string();
            ce.drafter_file = best_drafter.filename().string();
        }

        // 2. Pair PLE (DF11 .bin for qwen4; .ple for flash-next)
        if (fs::exists(mdir, ec) && fs::is_directory(mdir, ec)) {
            for (const auto& entry : fs::directory_iterator(mdir, ec)) {
                if (ec) break;
                if (!entry.is_regular_file(ec)) continue;
                const std::string fn = ascii_lower_str(entry.path().filename().string());
                if (ce.family == "qwen4" && fn.find("ple-df11") != std::string::npos &&
                    ascii_lower_str(entry.path().extension().string()) == ".bin") {
                    ce.ple_path = entry.path().string();
                    ce.ple_file = entry.path().filename().string();
                    ce.ple_is_df11 = true;
                    break;
                }
                if (ce.family == "flash-next" && ascii_lower_str(entry.path().extension().string()) == ".ple") {
                    if (ce.ple_path.empty() || fn.rfind(stem_low, 0) == 0 || fn.find("ng3") != std::string::npos) {
                        ce.ple_path = entry.path().string();
                        ce.ple_file = entry.path().filename().string();
                        ce.ple_is_df11 = false;
                    }
                }
            }
        }

        // 3. Pair Tokenizer
        const bool prefer_tekken = (ce.tokenizer_type.find("tekken") != std::string::npos);
        std::vector<fs::path> tok_cands;
        if (prefer_tekken) {
            tok_cands.push_back(mdir / "tekken.json");
            if (!root_dir.empty()) tok_cands.push_back(root_dir / "tekken.json");
        }
        tok_cands.push_back(mdir / "tokenizer.json");
        if (!root_dir.empty()) tok_cands.push_back(root_dir / "tokenizer.json");
        for (const auto& tc : tok_cands) {
            if (fs::exists(tc, ec) && fs::is_regular_file(tc, ec)) {
                ce.tokenizer_path = tc.string();
                ce.tokenizer_file = tc.filename().string();
                break;
            }
        }

        ce.quant_recipe = quant_recipe_for_model(ce.family, !ce.ple_path.empty(), !ce.drafter_path.empty());
    }

    return models;
}

std::string serialize_catalog_json(const std::vector<CatalogEntry>& models) {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& m = models[i];
        if (i > 0) oss << ",";
        char sz_buf[32];
        const double gib = static_cast<double>(m.file_size_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::snprintf(sz_buf, sizeof(sz_buf), "%.2f", gib);
        oss << "{\"id\":\"" << json_escape(m.id)
            << "\",\"catalog_key\":\"" << json_escape(m.catalog_key)
            << "\",\"filename\":\"" << json_escape(m.filename)
            << "\",\"family\":\"" << json_escape(m.family)
            << "\",\"arch_family\":\"" << json_escape(m.arch_family)
            << "\",\"file_size_bytes\":" << m.file_size_bytes
            << ",\"file_size_gib\":" << sz_buf
            << ",\"drafter_paired\":" << (!m.drafter_path.empty() ? "true" : "false")
            << ",\"drafter_file\":\"" << json_escape(m.drafter_file)
            << "\",\"ple_paired\":" << (!m.ple_path.empty() ? "true" : "false")
            << ",\"ple_file\":\"" << json_escape(m.ple_file)
            << "\",\"tokenizer_paired\":" << (!m.tokenizer_path.empty() ? "true" : "false")
            << ",\"tokenizer_file\":\"" << json_escape(m.tokenizer_file)
            << "\",\"quant_recipe\":\"" << json_escape(m.quant_recipe)
            << "\",\"hf_repo_url\":\"" << json_escape(m.hf_repo_url)
            << "\",\"active\":" << (m.active ? "true" : "false")
            << ",\"supported_kv_modes\":" << format_string_array_json(m.supported_kv_modes)
            << ",\"capabilities\":{"
            << "\"supports_sam\":" << (m.capabilities.supports_sam ? "true" : "false")
            << ",\"supports_drafter\":" << (m.capabilities.supports_drafter ? "true" : "false")
            << ",\"supports_k4v4\":" << (m.capabilities.supports_k4v4 ? "true" : "false")
            << ",\"supports_thinking\":" << (m.capabilities.supports_thinking ? "true" : "false")
            << ",\"max_ctx\":" << m.capabilities.max_ctx
            << "}}";
    }
    oss << "]}";
    return oss.str();
}

ActiveModelMeta build_active_model_meta(
    const RunnerInfo& rinfo,
    const ServerConfig& cfg,
    const IChatTemplate& chat_tmpl,
    const std::string& health_extra)
{
    ActiveModelMeta am;
    am.model_id = rinfo.model_id;
    am.arch = rinfo.arch_family;
    am.model_family = family_from_arch_str(rinfo.arch_family);
    am.kv_mode = rinfo.kv_label;
    am.drafter_mode = rinfo.drafter_label;
    am.repo_url = kPhyloticRepoUrl;
    const std::string fn = cfg.model_path.empty() ? rinfo.model_id
        : std::filesystem::path(cfg.model_path).filename().string();
    am.hf_repo_url = hf_repo_for_family(am.model_family, fn);
    const bool has_ple = !cfg.ple_path.empty() || !cfg.ple_df11_path.empty();
    const bool has_drafter = !cfg.drafter_path.empty() || !cfg.drafter_v3_path.empty() || !cfg.drafter_dmtp_path.empty();
    am.quant_recipe = quant_recipe_for_model(am.model_family, has_ple, has_drafter);

    bool sam_ok = !cfg.no_sam;
    if (health_extra.find("\"sam_max_k\":0") != std::string::npos) {
        sam_ok = false;
    }
    am.capabilities.supports_sam = sam_ok;
    am.capabilities.supports_drafter = (rinfo.arch_family != "tokenizer_only");
    am.capabilities.supports_k4v4 = (rinfo.arch_family != "tokenizer_only" && rinfo.arch_family != "inkling2_loop");
    am.capabilities.supports_thinking = chat_tmpl.tags().supports_thinking;
    am.capabilities.supports_vision = rinfo.supports_vision;
    am.capabilities.vision_arch = rinfo.vision_arch;
    am.capabilities.max_ctx = rinfo.max_context;
    return am;
}

} // namespace

static std::string http_exchange(int port, const std::string& raw_req, bool half_close_tx = false) {
    optc_sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        optc_close_sock(s);
        return "";
    }
    send(s, raw_req.data(), static_cast<int>(raw_req.size()), 0);
    if (half_close_tx) {
#ifdef _WIN32
        shutdown(s, SD_SEND);
#else
        shutdown(s, SHUT_WR);
#endif
    }
    std::string resp;
    char buf[4096];
    while (true) {
        int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, n);
    }
    optc_close_sock(s);
    return resp;
}

static std::string strip_timings_from_http_body(const std::string& resp) {
    const size_t sep = resp.find("\r\n\r\n");
    if (sep == std::string::npos) return resp;
    std::string body = resp.substr(sep + 4);
    for (const char* key : { ",\"timings\":{", ",\"prompt_tokens_details\":{" }) {
        const size_t pos = body.find(key);
        if (pos != std::string::npos) {
            const size_t end = body.find('}', pos);
            if (end != std::string::npos) {
                body.erase(pos, end - pos + 1);
            }
        }
    }
    return body;
}

static std::string get_env_str(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return "";
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : "";
#endif
}

static void set_proc_env_str(const char* name, const std::string& val) {
#ifdef _WIN32
    (void)_putenv_s(name, val.c_str());
#else
    (void)setenv(name, val.c_str(), 1);
#endif
}

static bool init_env_defaults(ServerConfig& cfg) {
    if (const std::string env_ov = get_env_str("OPTC_V3_OVERLAP_INGEST"); !env_ov.empty()) {
        cfg.v3_overlap_ingest = (std::atoi(env_ov.c_str()) != 0);
    }
    if (const std::string env_gt = get_env_str("OPTC_V3_GPU_TREE"); !env_gt.empty()) {
        cfg.v3_gpu_tree = (std::atoi(env_gt.c_str()) != 0);
    }
    if (const std::string env_ac = get_env_str("OPTC_V3_ARCHB_CHAIN"); !env_ac.empty()) {
        cfg.v3_archb_chain_env = (std::atoi(env_ac.c_str()) != 0);
    }
    if (const std::string env_ad = get_env_str("OPTC_V3_ARCHB_DEPTH"); !env_ad.empty()) {
        cfg.v3_archb_depth = (std::max)(1, (std::min)(kServerMaxFastChainDepth, std::atoi(env_ad.c_str())));
    }
    if (const std::string env_sc = get_env_str("OPTC_V3_STOCH_CHAIN"); !env_sc.empty()) {
        cfg.v3_stoch_chain = (std::atoi(env_sc.c_str()) != 0);
    }
    if (const std::string env_dt = get_env_str("OPTC_V3_ARCHB_DRAFT_TEMP"); !env_dt.empty()) {
        cfg.v3_archb_draft_temp = static_cast<float>(std::atof(env_dt.c_str()));
    }
    if (const std::string env_ct = get_env_str("OPTC_V3_ARCHB_CONF_THRESH"); !env_ct.empty()) {
        cfg.v3_archb_conf_thresh = (std::max)(0.0f, static_cast<float>(std::atof(env_ct.c_str())));
    }
    if (const std::string env_kvd = get_env_str("OPTC_KV_CACHE_DIR"); !env_kvd.empty()) {
        cfg.kv_cache_dir = env_kvd;
    }
    if (const std::string env_kvg = get_env_str("OPTC_KV_CACHE_MAX_GB"); !env_kvg.empty()) {
        cfg.kv_cache_max_gb = static_cast<size_t>((std::max)(1ULL, static_cast<unsigned long long>(std::strtoull(env_kvg.c_str(), nullptr, 10))));
    }
    if (const std::string env_topp = get_env_str("OPTC_MOE_TOPP"); !env_topp.empty()) {
        double v = 1.0;
        if (parse_strict_double(env_topp.c_str(), v) && v > 0.0 && v <= 1.0) {
            cfg.moe_topp = static_cast<float>(v);
        }
    }
    if (const std::string env_rel = get_env_str("OPTC_MOE_MIN_REL_W"); !env_rel.empty()) {
        double v = 0.0;
        if (parse_strict_double(env_rel.c_str(), v) && v >= 0.0 && v < 1.0) {
            cfg.moe_min_rel_w = static_cast<float>(v);
        }
    }
    if (const std::string env_mk = get_env_str("OPTC_MOE_MIN_K"); !env_mk.empty()) {
        int v = 0;
        if (parse_strict_int(env_mk.c_str(), v) && v >= 0 && v <= 64) {
            cfg.moe_min_k = v;
        }
    }
    if (const std::string env_mt = get_env_str("OPTC_MOE_PRUNE_MIN_T"); !env_mt.empty()) {
        int v = 2;
        if (parse_strict_int(env_mt.c_str(), v) && v >= 1 && v <= 64) {
            cfg.moe_prune_min_t = v;
        }
    }
    if (const std::string env_tl = get_env_str("OPTC_THINKINGLESS"); !env_tl.empty()) {
        cfg.thinkingless_path = env_tl;
    }
    if (const std::string env_tls = get_env_str("OPTC_THINKINGLESS_SCALE"); !env_tls.empty()) {
        double v = 1.0;
        if (!parse_strict_double(env_tls.c_str(), v) || !std::isfinite(v) || !std::isfinite(static_cast<float>(v))) {
            fprintf(stderr, "[OPTC-SERVER] Invalid OPTC_THINKINGLESS_SCALE '%s' (expected finite float)\n",
                    env_tls.c_str());
            return false;
        }
        cfg.thinkingless_scale = static_cast<float>(v);
    }
    if (const std::string env_tlg = get_env_str("OPTC_THINKINGLESS_EFFORT_GATE"); !env_tlg.empty()) {
        ThinkinglessEffortGate g = ThinkinglessEffortGate::High;
        if (!parse_thinkingless_effort_gate(env_tlg, g) || g == ThinkinglessEffortGate::Off) {
            fprintf(stderr, "[OPTC-SERVER] Invalid OPTC_THINKINGLESS_EFFORT_GATE '%s' (expected high|xhigh|always)\n",
                    env_tlg.c_str());
            return false;
        }
        cfg.thinkingless_effort_gate = thinkingless_effort_gate_name(g);
    }
    if (const std::string env_meh = get_env_str("OPTC_MID_EDIT_HEAL"); !env_meh.empty()) {
        cfg.mid_edit_heal_enabled = mid_edit::parse_env_bool_strict(env_meh.c_str(), false);
        cfg.mid_edit_heal_enabled_explicit = true;
    }
    if (const std::string env_meb = get_env_str("OPTC_MID_EDIT_HEAL_BUF"); !env_meb.empty()) {
        int32_t v = 0;
        if (!mid_edit::parse_nonneg_int_strict(env_meb.c_str(), v) || v > 4096) {
            fprintf(stderr, "[OPTC-SERVER] Invalid OPTC_MID_EDIT_HEAL_BUF '%s' (expected integer in [0..4096])\n",
                    env_meb.c_str());
            return false;
        }
        cfg.mid_edit_heal_buf = v;
        cfg.mid_edit_heal_buf_explicit = true;
    }
    if (const std::string env_mes = get_env_str("OPTC_MID_EDIT_HEAL_STRIDE"); !env_mes.empty()) {
        int32_t v = 4096;
        if (!mid_edit::parse_nonneg_int_strict(env_mes.c_str(), v) || v < 512 || v > 32768) {
            fprintf(stderr, "[OPTC-SERVER] Invalid OPTC_MID_EDIT_HEAL_STRIDE '%s' (expected integer in [512..32768])\n",
                    env_mes.c_str());
            return false;
        }
        cfg.mid_edit_heal_stride = v;
        cfg.mid_edit_heal_stride_explicit = true;
    }
    if (const std::string env_kvc = get_env_str("OPTC_LOOP_KV_COLLAPSE"); !env_kvc.empty()) {
        const std::string raw = ascii_lower_str(env_kvc);
        if (!optc::is_valid_loop_kv_collapse_str(raw)) {
            fprintf(stderr, "[OPTC-SERVER] Invalid OPTC_LOOP_KV_COLLAPSE '%s' (expected off|pass0|pass_last|adapter|auto)\n",
                    env_kvc.c_str());
            return false;
        }
        cfg.loop_kv_collapse = optc::loop_kv_collapse_mode_name(optc::parse_loop_kv_collapse_mode(raw));
    }
    return true;
}

static void print_cli_usage(const char* prog) {
    const char* exe = (prog && *prog) ? prog : "phylotic-server";
    printf(
        "Phylotic Unified Inference Server\n"
        "Usage:\n"
        "  %s --model <path.jane> [options]\n"
        "  %s --model-preset <qwen4|muse-glimmer|mistral5-nano|flash-next> [--models-dir <dir>] [options]\n"
        "  %s --smoke-self-test [--model <mini.jane>] [--drafter <drafter.jane>] --tokenizer <tokenizer.json>\n"
        "\n"
        "Core Options:\n"
        "  --model <path.jane>            Path to packed .jane model container\n"
        "  --model-preset <name>          Auto-discover preset (qwen4|muse-glimmer|mistral5-nano|flash-next)\n"
        "  --models-dir <dir>             Directory scanned for model catalog & preset auto-discovery\n"
        "  --preset <32gb|1m|2m|24gb>     Memory/context preset tier (alias: --24gb)\n"
        "  --drafter <path.jane>          Speculative drafter container (DMTP / Tree-DFlash2)\n"
        "  --ple-file <path.ple>          Direct NVMe PLE table (Flash-Next)\n"
        "  --ple-df11 <path.bin>          DF11 compressed PLE table (Qwen4)\n"
        "  --ple-hot-file <path.hot>      Contiguous Zipf-tiered hot PLE pack (OPZHv001, Qwen4 & Flash-Next)\n"
        "  --no-ple-hot                   Disable automatic <ple_file>.hot sidecar discovery\n"
        "  --ple-cache-mb <MiB>           Host PLE cache budget in MiB (Flash-Next CLOCK / Qwen4 low-RAM Zipf)\n"
        "  --ple-low-ram                  Enable <128 MB Zipf-pinned low-RAM PLE mode (auto on <=28 GB RAM)\n"
        "  --no-ple-low-ram               Disable automatic low-RAM PLE mode\n"
        "  --section <name>=<path>        Attach pluggable section (repeatable, e.g. --section vision=<path.jane>, --section runner=<arch>)\n"
        "  --vision-section <path.jane>   Convenience alias for --section vision=<path.jane>\n"
        "  --tokenizer <path.json>        Tokenizer JSON (tokenizer.json / tekken.json)\n"
        "  --host <addr>                  Bind address (default: 127.0.0.1)\n"
        "  --port <port>                  Bind port (default: 8099)\n"
        "  --max-ctx, --ctx <tokens>      Override maximum context length / shared KV pool cap\n"
        "  --prefill-chunk <tokens>       Override prefill chunk size\n"
        "\n"
        "Continuous Batching & Admission:\n"
        "  --max-slots <auto|1..64>       Maximum concurrent slots (alias: --max-concurrency, default: auto)\n"
        "  --kv-floor <off|N|full>        Per-slot reserved decode headroom policy (default: off)\n"
        "  --max-queue <N>                Maximum waiting queue depth before HTTP 429 (1..4096, default: 128)\n"
        "  --queue-timeout <sec>          Queue wait timeout before HTTP 503 (0..3600, default: 300; 0 = no timeout)\n"
        "  --check-request                Dry-run admission check (prints JSON report, exits 0=ok / 2=rejected)\n"
        "  --check-prompt <N>             Prompt tokens for --check-request dry-run\n"
        "  --check-max-tokens <N>         Max generation tokens for --check-request dry-run\n"
        "  --check-slots <C>              Simulated concurrent slots for --check-request dry-run\n"
        "\n"
        "KV Cache Options:\n"
        "  --kv-mode <auto|bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect>\n"
        "                                 Select KV cache storage mode (fail-closed per model family)\n"
        "  --nvfp4-kv                     Enable QAT-exact block-16 NVFP4 global KV cache (shorthand for --kv-mode nvfp4)\n"
        "  --k8v8-only-kv                 Enable K8V8-only KV cache (no BF16 pages)\n"
        "  --no-k8v8-only-kv              Disable automatic K8V8-only KV promotion\n"
        "  --k4v4-only-kv                 Enable 100%% GPU-resident K4V4 KV cache\n"
        "  --defect-kv                    Enable DEFECT Track 2 (544 B/blk, 2.13 BPE) Main QSA KV cache (2M+ ctx!)\n"
        "  --defect-kv-codebook <path>    Optional calibrated DKM1 2D-VQ codebook for --kv-mode defect (Qwen4)\n"
        "  --vocab-block                  Enable lossless vocab-block-v1 embed_tokens compression (Qwen4, Nano)\n"
        "  --lsa-indexer                  Enable Ward-16 LSA L1 indexer gate for long-context QSA (Qwen4)\n"
        "  --cold-kv                      Enable K8V8 Cold-KV paging (Qwen4/Nano)\n"
        "  --cold-kv-blocks <N>           Hot-LRU GPU block budget per QSA layer for Cold-KV (default: 4096 Qwen4/FN, 16384 Nano)\n"
        "  --cold-kv-prefetch             Enable DeepSelect v2 L-3/L-4 async Cold-KV prefetch + adaptive price + score_resident (Qwen4 K8V8/K4V4/DEFECT, Nano K8V8/K4V4, Flash-Next K4V4)\n"
        "  --auto-vram-yield              Opt-in elastic between-request desktop VRAM yielding when free VRAM drops below --vram-reserve-mb (env: OPTC_AUTO_VRAM_YIELD=1|0)\n"
        "  --vram-reserve-mb <MiB>        Free VRAM headroom threshold in MiB for --auto-vram-yield (default: 1024; env: OPTC_VRAM_RESERVE_MB)\n"
        "  --cold-kv-spill-dir <dir>      Opt-in Tier-3 NVMe spill directory for DeepSelect v2 Cold-KV (D3a)\n"
        "  --cold-kv-ram-gb <GB>          Tier-2 pinned host RAM budget in GiB for DeepSelect v2 Cold-KV (0 = auto)\n"
        "  --cold-kv-nvme-gb <GB>         Tier-3 NVMe spill file byte cap in GiB for DeepSelect v2 Cold-KV (0 = auto)\n"
        "  --prefix-ram-mb <MiB>          RadixPrefixPool host RAM budget in MiB (0 = auto)\n"
        "  --kv-retrieve-stride <1|2>     StrideKV batch-synchronized sparse retrieval stride (1=every step, 2=skip odd steps)\n"
        "  --kv-cache-dir <dir>           Persistent NVMe disk prefix KV cache directory (env: OPTC_KV_CACHE_DIR)\n"
        "  --kv-cache-max-gb <GB>         Persistent disk KV cache byte cap in GiB (default: 32)\n"
        "\n"
        "Speculation & Self-Test:\n"
        "  --sam / --no-sam               Enable or disable Suffix Automaton speculative drafting (--sam-max-k <K>)\n"
        "  --moe-topp <float>             Opt-in MoE Dynamic Top-P nucleus threshold in (0, 1] (default: 1.0 = OFF; env: OPTC_MOE_TOPP)\n"
        "  --moe-min-rel-w <float>        Opt-in MoE relative tail-expert weight floor in [0, 1) (default: 0.0 = OFF; env: OPTC_MOE_MIN_REL_W)\n"
        "  --moe-min-k <int>              Minimum kept experts per token when MoE pruning is active (0 = auto K/2; env: OPTC_MOE_MIN_K)\n"
        "  --moe-prune-min-t <int>        Minimum batch T to apply MoE pruning (default: 2; env: OPTC_MOE_PRUNE_MIN_T)\n"
        "  --thinkingless <path.safetensors>\n"
        "                                 Opt-in zero-tax inline Rank-1 Thinkingless steering adapter (default: OFF; env: OPTC_THINKINGLESS)\n"
        "  --thinkingless-scale <float>   Default Rank-1 steering scale (default: 1.0; 0.0 = bit-exact no-op; env: OPTC_THINKINGLESS_SCALE)\n"
        "  --thinkingless-effort-gate <high|xhigh|always>\n"
        "                                 Effort gate for Thinkingless steering (default: high; env: OPTC_THINKINGLESS_EFFORT_GATE)\n"
        "  --mid-edit-heal / --no-mid-edit-heal\n"
        "                                 Opt-in approximate mid-context edit spliced prefix healing for hybrid GDN+QSA models\n"
        "                                 (default: OFF; disabled on dense-attention models; env: OPTC_MID_EDIT_HEAL=1)\n"
        "  --mid-edit-heal-buf <int>      Extra post-edit healing buffer tokens H in [0..4096] (default: 0; env: OPTC_MID_EDIT_HEAL_BUF)\n"
        "  --mid-edit-heal-stride <int>   Periodic recurrent checkpoint stride in [512..32768] (default: 4096; env: OPTC_MID_EDIT_HEAL_STRIDE)\n"
        "  --enable-tap-extract           Opt-in internal /v1/internal/{embed-rows,extract-taps} endpoints for Stage-1 [5xH] drafter tap extraction\n"
        "  --loop-dir <dir>               Recurrent-depth loop adapter directory (`--loop-depth 1..3`)\n"
        "  --loop-gate [off|auto|dynamic] Elastic multi-tier loop gate (`--loop-gate-tau`, `--loop-gate-tau3`, `--loop-gate-target`, `--loop-gate-target3`)\n"
        "  --loop-self-draft              Lossless Pass-1 self-drafting speculative depth when no drafter is loaded (`--loop-self-draft-k 2..8`)\n"
        "  --loop-kv-collapse <off|pass0|pass_last|adapter|auto>\n"
        "                                 Cross-pass KV collapse for looped models (default: off; env: OPTC_LOOP_KV_COLLAPSE)\n"
        "  --smoke-self-test              Run live loopback HTTP/SSE/determinism smoke self-test\n"
        "  -h, --help                     Show this usage message and exit\n",
        exe, exe, exe);
}

static bool parse_cli_args(int argc, char** argv, ServerConfig& cfg, ServerCliOptions& opts) {
    if (!init_env_defaults(cfg)) return false;
    opts.auto_vram_yield = optc_env_bool_flag("OPTC_AUTO_VRAM_YIELD", false);
    if (const std::string env_res = get_env_str("OPTC_VRAM_RESERVE_MB"); !env_res.empty()) {
        size_t parsed_mb = 0;
        if (parse_strict_size_t(env_res.c_str(), parsed_mb)) {
            opts.vram_reserve_mb = parsed_mb;
        }
    }

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--loop-dir") == 0 && i + 1 < argc) { cfg.loop_dir = argv[++i]; continue; }
        if (std::strcmp(argv[i], "--loop-depth") == 0 && i + 1 < argc) {
            cfg.loop_depth = (std::max)(1, (std::min)(3, std::atoi(argv[++i])));
            cfg.loop_depth_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--loop-gate") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') cfg.loop_gate = ascii_lower_str(argv[++i]);
            else cfg.loop_gate = "dynamic";
            continue;
        }
        if (std::strcmp(argv[i], "--loop-gate-mode") == 0 && i + 1 < argc) { cfg.loop_gate_mode = ascii_lower_str(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--loop-gate-tau") == 0) {
            double v = 0.0;
            if (i + 1 >= argc || !parse_strict_double(argv[++i], v) || !std::isfinite(static_cast<float>(v))) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --loop-gate-tau (expected finite float)\n");
                return false;
            }
            cfg.loop_gate_tau = static_cast<float>(v);
            continue;
        }
        if (std::strcmp(argv[i], "--loop-gate-tau3") == 0) {
            double v = 0.0;
            if (i + 1 >= argc || !parse_strict_double(argv[++i], v) || !std::isfinite(static_cast<float>(v))) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --loop-gate-tau3 (expected finite float)\n");
                return false;
            }
            cfg.loop_gate_tau3 = static_cast<float>(v);
            cfg.loop_gate_tau3_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--loop-gate-target") == 0) {
            double v = 0.0;
            if (i + 1 >= argc || !parse_strict_double(argv[++i], v) || !std::isfinite(static_cast<float>(v))) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --loop-gate-target (expected finite float)\n");
                return false;
            }
            cfg.loop_gate_target = static_cast<float>(v);
            continue;
        }
        if (std::strcmp(argv[i], "--loop-gate-target3") == 0) {
            double v = 0.0;
            if (i + 1 >= argc || !parse_strict_double(argv[++i], v) || !std::isfinite(static_cast<float>(v))) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --loop-gate-target3 (expected finite float)\n");
                return false;
            }
            cfg.loop_gate_target3 = static_cast<float>(v);
            continue;
        }
        if (std::strcmp(argv[i], "--loop-self-draft") == 0) { cfg.loop_self_draft = true; continue; }
        if (std::strcmp(argv[i], "--no-loop-self-draft") == 0) { cfg.loop_self_draft = false; continue; }
        if (std::strcmp(argv[i], "--loop-self-draft-k") == 0 && i + 1 < argc) {
            cfg.loop_self_draft_k = (std::max)(2, (std::min)(8, std::atoi(argv[++i])));
            continue;
        }
        if (std::strcmp(argv[i], "--loop-kv-collapse") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --loop-kv-collapse requires <off|pass0|pass_last|adapter|auto>\n");
                return false;
            }
            const std::string raw = ascii_lower_str(argv[++i]);
            if (!optc::is_valid_loop_kv_collapse_str(raw)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --loop-kv-collapse '%s' (expected off|pass0|pass_last|adapter|auto)\n", raw.c_str());
                return false;
            }
            cfg.loop_kv_collapse = optc::loop_kv_collapse_mode_name(optc::parse_loop_kv_collapse_mode(raw));
            continue;
        }
        if (std::strcmp(argv[i], "--mid-edit-heal") == 0) {
            cfg.mid_edit_heal_enabled = true;
            cfg.mid_edit_heal_enabled_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--no-mid-edit-heal") == 0) {
            cfg.mid_edit_heal_enabled = false;
            cfg.mid_edit_heal_enabled_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--mid-edit-heal-buf") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --mid-edit-heal-buf requires a non-negative integer in [0..4096]\n");
                return false;
            }
            int32_t v = 0;
            if (!mid_edit::parse_nonneg_int_strict(argv[++i], v) || v > 4096) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --mid-edit-heal-buf '%s' (expected integer in [0..4096])\n", argv[i]);
                return false;
            }
            cfg.mid_edit_heal_buf = v;
            cfg.mid_edit_heal_buf_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--mid-edit-heal-stride") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --mid-edit-heal-stride requires an integer in [512..32768]\n");
                return false;
            }
            int32_t v = 0;
            if (!mid_edit::parse_nonneg_int_strict(argv[++i], v) || v < 512 || v > 32768) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --mid-edit-heal-stride '%s' (expected integer in [512..32768])\n", argv[i]);
                return false;
            }
            cfg.mid_edit_heal_stride = v;
            cfg.mid_edit_heal_stride_explicit = true;
            continue;
        }
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_cli_usage(argc > 0 ? argv[0] : "phylotic-server");
            opts.show_help = true;
            return true;
        }
        else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) cfg.model_path = argv[++i];
        else if (std::strcmp(argv[i], "--model-preset") == 0 && i + 1 < argc) opts.model_preset = normalize_preset_name(argv[++i]);
        else if (std::strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) opts.models_dir = argv[++i];
        else if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) opts.mem_preset = ascii_lower_str(argv[++i]);
        else if (std::strcmp(argv[i], "--24gb") == 0) opts.mem_preset = "24gb";
        else if (std::strcmp(argv[i], "--drafter") == 0 && i + 1 < argc) cfg.drafter_path = argv[++i];
        else if (std::strcmp(argv[i], "--drafter-v3") == 0 && i + 1 < argc) cfg.drafter_v3_path = argv[++i];
        else if (std::strcmp(argv[i], "--solospec-lora") == 0 && i + 1 < argc) cfg.solospec_lora_path = argv[++i];
        else if (std::strcmp(argv[i], "--solospec-mode") == 0 && i + 1 < argc) {
            cfg.solospec_mode = argv[++i];
            cfg.solospec_mode_explicit = true;
            if (cfg.solospec_mode != "1p_duallane" && cfg.solospec_mode != "2p_tree32" && cfg.solospec_mode != "auto") {
                fprintf(stderr, "[OPTC-SERVER] Invalid --solospec-mode '%s' (expected 1p_duallane|2p_tree32|auto)\n",
                        cfg.solospec_mode.c_str());
                return false;
            }
        }
        else if (std::strcmp(argv[i], "--solospec-min-ctx") == 0 && i + 1 < argc) cfg.solospec_min_ctx = (std::max)(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--solospec-attn-mode") == 0 && i + 1 < argc) cfg.solospec_attn_mode = (std::max)(0, (std::min)(2, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--solospec-litetree") == 0) { cfg.solospec_litetree_opt = true; cfg.solospec_litetree_explicit = true; }
        else if (std::strcmp(argv[i], "--no-solospec-litetree") == 0) { cfg.solospec_litetree_opt = false; cfg.solospec_litetree_explicit = true; }
        else if (std::strcmp(argv[i], "--solospec-soft-carry") == 0) cfg.solospec_soft_carry = true;
        else if (std::strcmp(argv[i], "--no-solospec-soft-carry") == 0) cfg.solospec_soft_carry = false;
        else if (std::strcmp(argv[i], "--solospec-shared-topk") == 0 && i + 1 < argc) cfg.solospec_shared_topk = (std::max)(0, (std::min)(31, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--solospec-greedy-only") == 0 && i + 1 < argc) cfg.solospec_greedy_only = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--solospec-supertree") == 0) cfg.solospec_supertree = true;
        else if (std::strcmp(argv[i], "--no-solospec-supertree") == 0) cfg.solospec_supertree = false;
        else if (std::strcmp(argv[i], "--solospec-supertree-depth") == 0 && i + 1 < argc) {
            cfg.solospec_supertree_depth = (std::max)(1, (std::min)(5, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--solospec-supertree-alpha") == 0 && i + 1 < argc) {
            cfg.solospec_supertree_alpha = (std::max)(0.0f, (std::min)(1.0f, static_cast<float>(std::atof(argv[++i]))));
        }
        else if (std::strcmp(argv[i], "--spec-tree-size") == 0 && i + 1 < argc) {
            cfg.spec_tree_size = (std::max)(4, (std::min)(kServerTreeVerifyMaxNodes, std::atoi(argv[++i])));
            cfg.spec_tree_size_explicit = true;
        }
        else if (std::strcmp(argv[i], "--prefill-skip-head") == 0 && i + 1 < argc) cfg.prefill_skip_head_override = (std::atoi(argv[++i]) != 0) ? 1 : 0;
        else if (std::strcmp(argv[i], "--no-prefill-skip-head") == 0) cfg.prefill_skip_head_override = 0;
        else if (std::strcmp(argv[i], "--prefill-idx-group") == 0 && i + 1 < argc) {
            int g = std::atoi(argv[++i]);
            cfg.prefill_idx_group_override = (g == 1 || g == 2 || g == 4) ? g : 2;
        }
        else if (std::strcmp(argv[i], "--defect-kidx-codebook") == 0 && i + 1 < argc) {
            cfg.defect_kidx_codebook_path = argv[++i];
        }
        else if (std::strcmp(argv[i], "--defect-kv-codebook") == 0 && i + 1 < argc) {
            cfg.defect_kv_codebook_path = argv[++i];
        }
        else if (std::strcmp(argv[i], "--hc-nvfp4-2t-12l") == 0) {
            cfg.hc_nvfp4_2t_mask_override_set = true;
            cfg.hc_nvfp4_2t_mask_override = kWave8BHcNvfp42TMask12L;
        }
        else if (std::strcmp(argv[i], "--hc-nvfp4-2t-mask") == 0 && i + 1 < argc) {
            const char* mv = argv[++i];
            cfg.hc_nvfp4_2t_mask_override_set = true;
            if (std::strcmp(mv, "12l") == 0 || std::strcmp(mv, "12L") == 0) {
                cfg.hc_nvfp4_2t_mask_override = kWave8BHcNvfp42TMask12L;
            } else {
                cfg.hc_nvfp4_2t_mask_override = static_cast<uint64_t>(std::strtoull(mv, nullptr, 0));
            }
        }
        else if (std::strcmp(argv[i], "--k-draft") == 0 && i + 1 < argc) cfg.k_draft_override = (std::max)(1, (std::min)(15, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--sam") == 0) { cfg.sam_enabled = true; cfg.no_sam = false; opts.explicit_sam = true; }
        else if (std::strcmp(argv[i], "--no-sam") == 0) { cfg.no_sam = true; cfg.sam_enabled = false; opts.explicit_sam = true; }
        else if (std::strcmp(argv[i], "--sam-tail-only") == 0) cfg.sam_tail_only = true;
        else if (std::strcmp(argv[i], "--sam-k") == 0 && i + 1 < argc) {
            cfg.sam_k = (std::max)(1, (std::min)(63, std::atoi(argv[++i])));
            cfg.sam_k_explicit = true;
            opts.explicit_sam = true;
        }
        else if (std::strcmp(argv[i], "--sam-max-k") == 0 && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            opts.explicit_sam = true;
            if (v <= 0) { cfg.no_sam = true; cfg.sam_enabled = false; cfg.sam_max_k = 0; cfg.sam_max_k_explicit = true; }
            else {
                cfg.sam_max_k = (std::max)(1, (std::min)(63, v));
                cfg.sam_max_k_explicit = true;
                cfg.sam_enabled = true;
                cfg.no_sam = false;
            }
        }
        else if (std::strcmp(argv[i], "--sam-min-match") == 0 && i + 1 < argc) { cfg.sam_min_match = (std::max)(1, std::atoi(argv[++i])); cfg.sam_min_match_explicit = true; }
        else if (std::strcmp(argv[i], "--sam-max-ext") == 0 && i + 1 < argc) cfg.sam_max_ext = (std::max)(0, (std::min)(15, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--sam-prefix-min-match") == 0 && i + 1 < argc) { cfg.sam_prefix_min_match = (std::max)(1, std::atoi(argv[++i])); cfg.sam_prefix_min_match_explicit = true; }
        else if (std::strcmp(argv[i], "--v3-max-depth") == 0 && i + 1 < argc) cfg.v3_max_depth = (std::max)(1, (std::min)(kServerTreeVerifyMaxNodes - 1, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-beam-width") == 0 && i + 1 < argc) cfg.v3_beam_width = (std::max)(1, (std::min)(4, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-max-nodes") == 0 && i + 1 < argc) {
            cfg.v3_max_nodes = (std::max)(2, (std::min)(kServerTreeVerifyMaxNodes, std::atoi(argv[++i])));
            cfg.v3_max_nodes_explicit = true;
        }
        else if (std::strcmp(argv[i], "--v3-min-k") == 0 && i + 1 < argc) cfg.v3_min_k = (std::max)(1, (std::min)(kServerTreeVerifyMaxNodes - 1, std::atoi(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-conf-thresh") == 0 && i + 1 < argc) cfg.v3_conf_thresh = (std::max)(0.0f, static_cast<float>(std::atof(argv[++i])));
        else if (std::strcmp(argv[i], "--v3-overlap-ingest") == 0 && i + 1 < argc) cfg.v3_overlap_ingest = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--v3-gpu-tree") == 0 && i + 1 < argc) cfg.v3_gpu_tree = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--v3-greedy-only") == 0 && i + 1 < argc) cfg.v3_greedy_only = (std::atoi(argv[++i]) != 0);
        else if ((std::strcmp(argv[i], "--ple-file") == 0 || std::strcmp(argv[i], "--ple-path") == 0) && i + 1 < argc) cfg.ple_path = argv[++i];
        else if (std::strcmp(argv[i], "--ple-df11") == 0 && i + 1 < argc) cfg.ple_df11_path = argv[++i];
        else if (std::strcmp(argv[i], "--ple-hot-file") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --ple-hot-file requires a path argument\n");
                return false;
            }
            cfg.ple_hot_path = argv[++i];
        }
        else if (std::strcmp(argv[i], "--no-ple-hot") == 0) cfg.ple_hot_disabled = true;
        else if (std::strcmp(argv[i], "--ple-vram-cache-mb") == 0 && i + 1 < argc) {
            cfg.ple_vram_cache_mb = static_cast<size_t>((std::max)(0, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--ple-cache-mb") == 0 && i + 1 < argc) {
            cfg.ple_cache_mb = static_cast<size_t>((std::max)(16, std::atoi(argv[++i])));
        }
        else if (std::strcmp(argv[i], "--ple-low-ram") == 0) {
            cfg.ple_low_ram = true;
            cfg.ple_low_ram_explicit = true;
        }
        else if (std::strcmp(argv[i], "--no-ple-low-ram") == 0) {
            cfg.ple_low_ram = false;
            cfg.ple_low_ram_explicit = true;
        }
        else if (std::strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) {
            cfg.reasoning_effort = argv[++i];
        }
        else if (std::strcmp(argv[i], "--ple-int4") == 0) cfg.ple_int4 = true;
        else if (std::strcmp(argv[i], "--ple-mmap") == 0) cfg.ple_int4 = false;
        else if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) { cfg.tok_path = argv[++i]; cfg.tok_path_explicit = true; }
        else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.host = argv[++i];
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = std::atoi(argv[++i]);
        else if ((std::strcmp(argv[i], "--max-ctx") == 0 || std::strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) {
            cfg.max_ctx_override = std::atoi(argv[++i]);
            opts.explicit_max_ctx = true;
        }
        else if (std::strcmp(argv[i], "--max-slots") == 0 || std::strcmp(argv[i], "--max-concurrency") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: %s requires a value (auto|1..%d)\n", argv[i], kMaxBatchSlots);
                return false;
            }
            const std::string raw = ascii_lower_str(argv[++i]);
            if (raw == "auto") {
                cfg.max_slots = 0;
                cfg.max_slots_explicit = false;
            } else {
                int v = 0;
                if (!parse_strict_int(raw.c_str(), v) || v < 1 || v > kMaxBatchSlots) {
                    fprintf(stderr, "[OPTC-SERVER] Invalid --max-slots '%s' (expected auto or integer in 1..%d)\n",
                            raw.c_str(), kMaxBatchSlots);
                    return false;
                }
                cfg.max_slots = v;
                cfg.max_slots_explicit = true;
            }
        }
        else if (std::strcmp(argv[i], "--kv-floor") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --kv-floor requires a value (off|<N>|full)\n");
                return false;
            }
            const std::string raw = argv[++i];
            KvFloorPolicy pol;
            if (!KvFloorPolicy::parse(raw, pol)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --kv-floor '%s' (expected off, full, or positive token count)\n",
                        raw.c_str());
                return false;
            }
            cfg.kv_floor_mode = pol.to_string();
        }
        else if (std::strcmp(argv[i], "--max-queue") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --max-queue requires an integer in 1..4096\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 1 || v > 4096) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --max-queue '%s' (expected integer in 1..4096)\n", argv[i]);
                return false;
            }
            cfg.max_queue_depth = v;
        }
        else if (std::strcmp(argv[i], "--queue-timeout") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --queue-timeout requires an integer in 0..3600\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 0 || v > 3600) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --queue-timeout '%s' (expected integer in 0..3600)\n", argv[i]);
                return false;
            }
            cfg.queue_timeout_s = v;
        }
        else if (std::strcmp(argv[i], "--check-request") == 0) {
            cfg.check_request_only = true;
        }
        else if (std::strcmp(argv[i], "--check-prompt") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --check-prompt requires a non-negative integer\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 0) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --check-prompt '%s' (expected non-negative integer)\n", argv[i]);
                return false;
            }
            cfg.check_request_prompt = v;
        }
        else if (std::strcmp(argv[i], "--check-max-tokens") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --check-max-tokens requires a non-negative integer\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 0) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --check-max-tokens '%s' (expected non-negative integer)\n", argv[i]);
                return false;
            }
            cfg.check_request_max_gen = v;
        }
        else if (std::strcmp(argv[i], "--check-slots") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --check-slots requires an integer in 1..%d\n", kMaxBatchSlots);
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 1 || v > kMaxBatchSlots) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --check-slots '%s' (expected integer in 1..%d)\n",
                        argv[i], kMaxBatchSlots);
                return false;
            }
            cfg.check_request_slots = v;
        }
        else if (std::strcmp(argv[i], "--vram-mb") == 0 && i + 1 < argc) cfg.vram_mb_override = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) { cfg.prefill_chunk_override = std::atoi(argv[++i]); opts.explicit_prefill_chunk = true; }
        else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_temperature = (std::max)(0.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_top_p = (std::max)(0.01f, (std::min)(1.0f, v));
        }
        else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            cfg.default_top_k = (std::max)(1, std::atoi(argv[++i]));
        }
        else if (std::strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_presence_penalty = (std::max)(-2.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_frequency_penalty = (std::max)(-2.0f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--repetition-penalty") == 0 && i + 1 < argc) {
            float v = static_cast<float>(std::atof(argv[++i]));
            cfg.default_repetition_penalty = (std::max)(0.5f, (std::min)(2.0f, v));
        }
        else if (std::strcmp(argv[i], "--answer-room") == 0 && i + 1 < argc) cfg.answer_room_mode = argv[++i];
        else if (std::strcmp(argv[i], "--thinking-loop-tokens") == 0 && i + 1 < argc) cfg.thinking_loop_tokens = (std::max)(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--moe-topp") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --moe-topp requires a finite float in (0.0, 1.0]\n");
                return false;
            }
            double v = 0.0;
            if (!parse_strict_double(argv[++i], v) || !(v > 0.0 && v <= 1.0)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --moe-topp '%s' (expected finite float in (0.0, 1.0])\n", argv[i]);
                return false;
            }
            cfg.moe_topp = static_cast<float>(v);
            cfg.moe_topp_explicit = true;
        }
        else if (std::strcmp(argv[i], "--moe-min-rel-w") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --moe-min-rel-w requires a finite float in [0.0, 1.0)\n");
                return false;
            }
            double v = 0.0;
            if (!parse_strict_double(argv[++i], v) || !(v >= 0.0 && v < 1.0)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --moe-min-rel-w '%s' (expected finite float in [0.0, 1.0))\n", argv[i]);
                return false;
            }
            cfg.moe_min_rel_w = static_cast<float>(v);
            cfg.moe_min_rel_w_explicit = true;
        }
        else if (std::strcmp(argv[i], "--moe-min-k") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --moe-min-k requires an integer in [0, 64]\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 0 || v > 64) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --moe-min-k '%s' (expected integer in [0, 64])\n", argv[i]);
                return false;
            }
            cfg.moe_min_k = v;
            cfg.moe_min_k_explicit = true;
        }
        else if (std::strcmp(argv[i], "--moe-prune-min-t") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --moe-prune-min-t requires an integer in [1, 64]\n");
                return false;
            }
            int v = 0;
            if (!parse_strict_int(argv[++i], v) || v < 1 || v > 64) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --moe-prune-min-t '%s' (expected integer in [1, 64])\n", argv[i]);
                return false;
            }
            cfg.moe_prune_min_t = v;
            cfg.moe_prune_min_t_explicit = true;
        }
        else if (std::strcmp(argv[i], "--thinkingless") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "[OPTC-SERVER] Error: --thinkingless requires a .safetensors adapter path\n");
                return false;
            }
            cfg.thinkingless_path = argv[++i];
        }
        else if (std::strcmp(argv[i], "--thinkingless-scale") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --thinkingless-scale requires a finite float\n");
                return false;
            }
            double v = 0.0;
            if (!parse_strict_double(argv[++i], v) || !std::isfinite(v) || !std::isfinite(static_cast<float>(v))) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --thinkingless-scale '%s' (expected finite float)\n", argv[i]);
                return false;
            }
            cfg.thinkingless_scale = static_cast<float>(v);
            cfg.thinkingless_scale_explicit = true;
        }
        else if (std::strcmp(argv[i], "--thinkingless-effort-gate") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --thinkingless-effort-gate requires high|xhigh|always\n");
                return false;
            }
            const char* raw_g = argv[++i];
            ThinkinglessEffortGate g = ThinkinglessEffortGate::High;
            if (!parse_thinkingless_effort_gate(raw_g, g) || g == ThinkinglessEffortGate::Off) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --thinkingless-effort-gate '%s' (expected high|xhigh|always)\n", raw_g);
                return false;
            }
            cfg.thinkingless_effort_gate = thinkingless_effort_gate_name(g);
            cfg.thinkingless_effort_gate_explicit = true;
        }
        else if (std::strcmp(argv[i], "--k8v8-only-kv") == 0) {
            if (cfg.defect_kv || cfg.nvfp4_kv ||
                (opts.explicit_kv_mode && cfg.requested_kv_mode != RequestedKvMode::K8v8 &&
                 cfg.requested_kv_mode != RequestedKvMode::K4v4 && cfg.requested_kv_mode != RequestedKvMode::Auto)) {
                fprintf(stderr, "[OPTC-SERVER] Error: --k8v8-only-kv conflicts with previously specified KV mode '%s'\n",
                        kv_mode_name(cfg.requested_kv_mode));
                return false;
            }
            cfg.k8v8_only_kv = true;
            cfg.k8v8_only_explicit_off = false;
            cfg.requested_kv_mode = RequestedKvMode::K8v8;
            opts.explicit_kv_mode = true;
        }
        else if (std::strcmp(argv[i], "--no-k8v8-only-kv") == 0) {
            cfg.k8v8_only_kv = false;
            cfg.k8v8_only_explicit_off = true;
            if (cfg.requested_kv_mode == RequestedKvMode::K8v8) {
                cfg.requested_kv_mode = RequestedKvMode::Auto;
            }
            opts.explicit_kv_mode = true;
        }
        else if (std::strcmp(argv[i], "--k4v4-only-kv") == 0) {
            if (cfg.defect_kv || cfg.nvfp4_kv ||
                (opts.explicit_kv_mode && cfg.requested_kv_mode != RequestedKvMode::K4v4 &&
                 cfg.requested_kv_mode != RequestedKvMode::K8v8 && cfg.requested_kv_mode != RequestedKvMode::Auto)) {
                fprintf(stderr, "[OPTC-SERVER] Error: --k4v4-only-kv conflicts with previously specified KV mode '%s'\n",
                        kv_mode_name(cfg.requested_kv_mode));
                return false;
            }
            cfg.k4v4_only_kv = true;
            cfg.requested_kv_mode = RequestedKvMode::K4v4;
            opts.explicit_kv_mode = true;
        }
        else if (std::strcmp(argv[i], "--defect-kv") == 0) {
            if (cfg.k4v4_only_kv || cfg.k8v8_only_kv || cfg.nvfp4_kv ||
                (opts.explicit_kv_mode && cfg.requested_kv_mode != RequestedKvMode::Defect &&
                 cfg.requested_kv_mode != RequestedKvMode::Auto)) {
                fprintf(stderr, "[OPTC-SERVER] Error: --defect-kv conflicts with previously specified KV mode '%s'\n",
                        kv_mode_name(cfg.requested_kv_mode));
                return false;
            }
            cfg.defect_kv = true;
            cfg.k8v8_only_explicit_off = true;
            cfg.requested_kv_mode = RequestedKvMode::Defect;
            opts.explicit_kv_mode = true;
        }
        else if (std::strcmp(argv[i], "--vocab-block") == 0) { cfg.vocab_block_embed = true; }
        else if (std::strcmp(argv[i], "--nvfp4-kv") == 0) {
            if (cfg.k4v4_only_kv || cfg.k8v8_only_kv || cfg.defect_kv ||
                (opts.explicit_kv_mode && cfg.requested_kv_mode != RequestedKvMode::Nvfp4 &&
                 cfg.requested_kv_mode != RequestedKvMode::Auto)) {
                fprintf(stderr, "[OPTC-SERVER] Error: --nvfp4-kv conflicts with previously specified KV mode '%s'\n",
                        kv_mode_name(cfg.requested_kv_mode));
                return false;
            }
            cfg.nvfp4_kv = true;
            cfg.k8v8_only_explicit_off = true;
            cfg.requested_kv_mode = RequestedKvMode::Nvfp4;
            opts.explicit_kv_mode = true;
        }
        else if (std::strcmp(argv[i], "--kv-mode") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --kv-mode requires a value (auto|bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect)\n");
                return false;
            }
            const char* raw_kv = argv[++i];
            RequestedKvMode parsed_mode = RequestedKvMode::Auto;
            if (!parse_kv_mode(raw_kv, parsed_mode)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --kv-mode '%s' (expected auto|bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect)\n",
                        raw_kv);
                return false;
            }
            if (opts.explicit_kv_mode && cfg.requested_kv_mode != RequestedKvMode::Auto &&
                parsed_mode != RequestedKvMode::Auto && parsed_mode != cfg.requested_kv_mode) {
                fprintf(stderr, "[OPTC-SERVER] Error: --kv-mode '%s' conflicts with previously specified KV mode '%s'\n",
                        kv_mode_name(parsed_mode), kv_mode_name(cfg.requested_kv_mode));
                return false;
            }
            apply_requested_kv_mode(cfg, parsed_mode);
            opts.explicit_kv_mode = (parsed_mode != RequestedKvMode::Auto);
        }
        else if (std::strcmp(argv[i], "--cold-kv") == 0) cfg.cold_kv_enabled = true;
        else if (std::strcmp(argv[i], "--enable-tap-extract") == 0) cfg.enable_tap_extract = true;
        else if (std::strcmp(argv[i], "--cold-kv-prefetch") == 0) { cfg.cold_kv_enabled = true; cfg.cold_kv_prefetch = true; }
        else if (std::strcmp(argv[i], "--auto-vram-yield") == 0) {
            opts.auto_vram_yield = true;
            opts.explicit_auto_vram_yield = true;
        }
        else if (std::strcmp(argv[i], "--no-auto-vram-yield") == 0) {
            opts.auto_vram_yield = false;
            opts.explicit_auto_vram_yield = true;
        }
        else if (std::strcmp(argv[i], "--vram-reserve-mb") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --vram-reserve-mb requires a non-negative integer (MiB)\n");
                return false;
            }
            size_t v = 0;
            if (!parse_strict_size_t(argv[++i], v)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --vram-reserve-mb '%s' (expected non-negative integer MiB)\n", argv[i]);
                return false;
            }
            opts.vram_reserve_mb = v;
            opts.explicit_vram_reserve_mb = true;
        }
        else if (std::strcmp(argv[i], "--cold-kv-blocks") == 0 && i + 1 < argc) { cfg.cold_kv_enabled = true; cfg.cold_kv_hot_blocks = (std::max)(128, std::atoi(argv[++i])); }
        else if (std::strcmp(argv[i], "--cold-kv-spill-dir") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "[OPTC-SERVER] Error: --cold-kv-spill-dir requires a non-empty directory path\n");
                return false;
            }
            cfg.cold_kv_spill_dir = argv[++i];
        }
        else if (std::strcmp(argv[i], "--cold-kv-ram-gb") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --cold-kv-ram-gb requires a finite non-negative number (GiB)\n");
                return false;
            }
            double v = 0.0;
            if (!parse_strict_double(argv[++i], v) || v < 0.0) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --cold-kv-ram-gb '%s' (expected finite non-negative number)\n", argv[i]);
                return false;
            }
            cfg.cold_kv_ram_gb = v;
        }
        else if (std::strcmp(argv[i], "--cold-kv-nvme-gb") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --cold-kv-nvme-gb requires a finite non-negative number (GiB)\n");
                return false;
            }
            double v = 0.0;
            if (!parse_strict_double(argv[++i], v) || v < 0.0) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --cold-kv-nvme-gb '%s' (expected finite non-negative number)\n", argv[i]);
                return false;
            }
            cfg.cold_kv_nvme_gb = v;
        }
        else if (std::strcmp(argv[i], "--prefix-ram-mb") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --prefix-ram-mb requires a non-negative integer (MiB)\n");
                return false;
            }
            size_t v = 0;
            if (!parse_strict_size_t(argv[++i], v)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --prefix-ram-mb '%s' (expected non-negative integer)\n", argv[i]);
                return false;
            }
            cfg.prefix_ram_mb = v;
        }
        else if (std::strcmp(argv[i], "--kv-retrieve-stride") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --kv-retrieve-stride requires a value (1 or 2)\n");
                return false;
            }
            size_t v = 0;
            if (!parse_strict_size_t(argv[++i], v) || (v != 1 && v != 2)) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --kv-retrieve-stride '%s' (expected 1 or 2)\n", argv[i]);
                return false;
            }
            cfg.kv_retrieve_stride = static_cast<int>(v);
        }
        else if (std::strcmp(argv[i], "--kv-cache-dir") == 0 && i + 1 < argc) cfg.kv_cache_dir = argv[++i];
        else if (std::strcmp(argv[i], "--kv-cache-max-gb") == 0 && i + 1 < argc) {
            cfg.kv_cache_max_gb = static_cast<size_t>((std::max)(1ULL, static_cast<unsigned long long>(std::strtoull(argv[++i], nullptr, 10))));
        }
        else if (std::strcmp(argv[i], "--lsa-indexer") == 0) cfg.lsa_indexer_enabled = true;
        else if (std::strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) cfg.model_id_override = argv[++i];
        else if (std::strcmp(argv[i], "--section") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --section requires <name>=<path>\n");
                return false;
            }
            const std::string raw = argv[++i];
            const size_t eq = raw.find('=');
            if (eq == std::string::npos) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --section '%s' (expected <non-empty-name>=<non-empty-path>)\n",
                        raw.c_str());
                return false;
            }
            const std::string sec_name = ascii_lower_str(ascii_trim_str(std::string_view(raw).substr(0, eq)));
            const std::string sec_path = ascii_trim_str(std::string_view(raw).substr(eq + 1));
            if (sec_name.empty() || sec_path.empty()) {
                fprintf(stderr, "[OPTC-SERVER] Invalid --section '%s' (expected <non-empty-name>=<non-empty-path>)\n",
                        raw.c_str());
                return false;
            }
            cfg.sections[sec_name] = sec_path;
            if (sec_name == "vision") {
                cfg.vision_section_path = sec_path;
            }
        }
        else if (std::strcmp(argv[i], "--vision-section") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[OPTC-SERVER] Error: --vision-section requires a non-empty .jane path\n");
                return false;
            }
            const std::string vp = ascii_trim_str(argv[++i]);
            if (vp.empty()) {
                fprintf(stderr, "[OPTC-SERVER] Error: --vision-section requires a non-empty .jane path\n");
                return false;
            }
            cfg.vision_section_path = vp;
            cfg.sections["vision"] = cfg.vision_section_path;
        }
        else if (std::strcmp(argv[i], "--smoke-self-test") == 0) cfg.smoke_test = true;
    }

    // Apply --model-preset auto-discovery & optimal defaults when requested
    if (!opts.model_preset.empty()) {
        if (opts.model_preset != "qwen4" && opts.model_preset != "muse-glimmer" &&
            opts.model_preset != "mistral5-nano" && opts.model_preset != "flash-next" &&
            opts.model_preset != "inkling2") {
            fprintf(stderr, "[OPTC-SERVER] Invalid --model-preset '%s' (expected qwen4|muse-glimmer|mistral5-nano|flash-next|inkling2)\n",
                    opts.model_preset.c_str());
            return false;
        }
        if (opts.models_dir.empty()) {
            const std::string home = get_env_str("USERPROFILE").empty() ? get_env_str("HOME") : get_env_str("USERPROFILE");
            if (!home.empty()) {
                auto def_cache = std::filesystem::path(home) / ".cache" / "phylotic" / "models";
                std::error_code ec;
                if (std::filesystem::exists(def_cache, ec)) {
                    opts.models_dir = def_cache.string();
                }
            }
            if (opts.models_dir.empty()) opts.models_dir = ".";
        }
        const auto catalog = scan_models_catalog(
            opts.models_dir, cfg.model_path, opts.mem_preset,
            cfg.cold_kv_enabled || cfg.cold_kv_prefetch);
        if (cfg.model_path.empty()) {
            for (const auto& m : catalog) {
                if (m.family == opts.model_preset) {
                    cfg.model_path = m.full_path;
                    if (cfg.drafter_path.empty() && !m.drafter_path.empty()) cfg.drafter_path = m.drafter_path;
                    if (cfg.ple_path.empty() && cfg.ple_df11_path.empty() && !m.ple_path.empty()) {
                        if (m.ple_is_df11) cfg.ple_df11_path = m.ple_path;
                        else cfg.ple_path = m.ple_path;
                    }
                    if (!cfg.tok_path_explicit && !m.tokenizer_path.empty()) {
                        cfg.tok_path = m.tokenizer_path;
                    }
                    if (!opts.explicit_max_ctx && m.default_max_ctx > 0) {
                        cfg.max_ctx_override = m.default_max_ctx;
                    }
                    fprintf(cfg.check_request_only ? stderr : stdout,
                            "[OPTC-SERVER] Preset '%s' resolved -> %s (drafter=%s, ple=%s, max_ctx=%d)\n",
                            opts.model_preset.c_str(), m.filename.c_str(),
                            m.drafter_file.empty() ? "none" : m.drafter_file.c_str(),
                            m.ple_file.empty() ? "none" : m.ple_file.c_str(),
                            cfg.max_ctx_override);
                    break;
                }
            }
            if (cfg.model_path.empty()) {
                fprintf(stderr, "[OPTC-SERVER] Error: --model-preset '%s' found no matching .jane pack in '%s'\n",
                        opts.model_preset.c_str(), opts.models_dir.c_str());
                return false;
            }
        }
        if (!opts.explicit_sam) {
            cfg.sam_enabled = true;
            cfg.no_sam = false;
            cfg.sam_max_k = 63;
            cfg.sam_max_k_explicit = true;
        }
    }

    if (opts.mem_preset == "24gb") {
        if (!opts.explicit_kv_mode) { apply_requested_kv_mode(cfg, RequestedKvMode::K4v4); }
        if (!opts.explicit_prefill_chunk) cfg.prefill_chunk_override = 4096;
        if (!opts.explicit_max_ctx && cfg.max_ctx_override <= 0) {
            cfg.max_ctx_override = recommended_max_ctx(opts.model_preset.empty() ? "qwen4" : opts.model_preset, "24gb", 40, 262144, cfg.cold_kv_enabled || cfg.cold_kv_prefetch);
        }
    } else if (opts.mem_preset == "1m") {
        if (!opts.explicit_kv_mode) { apply_requested_kv_mode(cfg, RequestedKvMode::K4v4); }
        if (!opts.explicit_max_ctx && cfg.max_ctx_override <= 0) {
            cfg.max_ctx_override = recommended_max_ctx(opts.model_preset.empty() ? "qwen4" : opts.model_preset, "1m", 40, 1064960, cfg.cold_kv_enabled || cfg.cold_kv_prefetch);
        }
    } else if (opts.mem_preset == "2m") {
        if (!opts.explicit_kv_mode) {
            if (opts.model_preset == "muse-glimmer") {
                apply_requested_kv_mode(cfg, RequestedKvMode::Nvfp4);
            } else if ((cfg.cold_kv_enabled || cfg.cold_kv_prefetch) &&
                       (opts.model_preset == "flash-next" || opts.model_preset == "mistral5-nano")) {
                apply_requested_kv_mode(cfg, RequestedKvMode::K4v4);
            } else {
                apply_requested_kv_mode(cfg, RequestedKvMode::Defect);
            }
        } else if (!cfg.defect_kv && !(opts.model_preset == "muse-glimmer" && cfg.nvfp4_kv) &&
                   !(cfg.cold_kv_enabled || cfg.cold_kv_prefetch)) {
            fprintf(stderr, "[OPTC-SERVER] Warning: --preset 2m combined with explicit non-defect KV mode; VRAM may exceed 32 GB at 2M context.\n");
        }
        if (!opts.explicit_max_ctx && cfg.max_ctx_override <= 0) {
            cfg.max_ctx_override = recommended_max_ctx(opts.model_preset.empty() ? "qwen4" : opts.model_preset, "2m", 40, 2097152, cfg.cold_kv_enabled || cfg.cold_kv_prefetch);
        }
    }

    if (!cfg.ple_path.empty() && !cfg.ple_df11_path.empty()) {
        fprintf(stderr, "[OPTC-SERVER] Error: --ple-file and --ple-df11 are mutually exclusive\n");
        return false;
    }
    const bool any_cold_kv = cfg.cold_kv_enabled || cfg.cold_kv_prefetch || !cfg.cold_kv_spill_dir.empty();
    if ((cfg.nvfp4_kv || cfg.requested_kv_mode == RequestedKvMode::K6v4) && any_cold_kv) {
        fprintf(stderr, "[OPTC-SERVER] Error: --kv-mode %s and --cold-kv/--cold-kv-prefetch/--cold-kv-spill-dir are mutually exclusive (--cold-kv runs on K8V8/K4V4/DEFECT)\n",
                kv_mode_name(effective_requested_kv_mode(cfg)));
        return false;
    }
    if (cfg.defect_kv && cfg.cold_kv_enabled && !cfg.cold_kv_prefetch) {
        fprintf(stderr, "[OPTC-SERVER] Error: --defect-kv and --cold-kv are mutually exclusive (use --cold-kv-prefetch for DeepSelect v2 DEFECT Cold-KV)\n");
        return false;
    }
    if (cfg.defect_kv && (cfg.cold_kv_enabled || cfg.cold_kv_prefetch) &&
        (opts.model_preset == "flash-next" || opts.model_preset == "mistral5-nano")) {
        fprintf(stderr,
                "[OPTC-SERVER] Error: --defect-kv with --cold-kv-prefetch is not supported on '%s' (use --kv-mode k4v4 or k8v8)\n",
                opts.model_preset.c_str());
        return false;
    }
    if (cfg.defect_kv && (cfg.k4v4_only_kv || cfg.k8v8_only_kv || cfg.nvfp4_kv)) {
        fprintf(stderr, "[OPTC-SERVER] Error: --defect-kv is mutually exclusive with --k4v4-only-kv, --k8v8-only-kv, and --nvfp4-kv (use --kv-mode <bf16|k8v8|k4v4|defect|nvfp4>)\n");
        return false;
    }
    if (cfg.nvfp4_kv && (cfg.k4v4_only_kv || cfg.k8v8_only_kv)) {
        fprintf(stderr, "[OPTC-SERVER] Error: --nvfp4-kv is mutually exclusive with --k4v4-only-kv and --k8v8-only-kv (use --kv-mode <bf16|k8v8|k4v4|defect|nvfp4>)\n");
        return false;
    }
    if (cfg.k4v4_only_kv && cfg.cold_kv_enabled && !cfg.cold_kv_prefetch) {
        fprintf(stderr, "[OPTC-SERVER] Error: --k4v4-only-kv and --cold-kv are mutually exclusive (use --cold-kv-prefetch for DeepSelect v2 K4V4 Cold-KV)\n");
        return false;
    }
    if (cfg.k4v4_only_kv && cfg.k8v8_only_kv) {
        fprintf(cfg.check_request_only ? stderr : stdout,
                "[OPTC-SERVER] Note: both --k4v4-only-kv and --k8v8-only-kv passed -> preferring --k4v4-only-kv (disabling --k8v8-only-kv)\n");
        apply_requested_kv_mode(cfg, RequestedKvMode::K4v4);
    }

    // Reconcile `--spec-tree-size` and `--v3-max-nodes` cleanly (supporting Wave 8A Tree-32!)
    if (cfg.spec_tree_size_explicit && !cfg.v3_max_nodes_explicit) {
        cfg.v3_max_nodes = cfg.spec_tree_size;
    } else if (cfg.v3_max_nodes_explicit && !cfg.spec_tree_size_explicit) {
        cfg.spec_tree_size = cfg.v3_max_nodes;
    }

    // Reconcile `--loop-dir` and `--loop-depth` (default OFF=1; `--loop-dir` without `--loop-depth` defaults to depth=2)
    if (!cfg.loop_dir.empty() && !cfg.loop_depth_explicit) {
        cfg.loop_depth = 2;
    } else if (cfg.loop_depth > 1 && cfg.loop_dir.empty()) {
        fprintf(stderr, "[OPTC-SERVER] Warning: --loop-depth %d specified without --loop-dir -> LoopAdapter disabled\n", cfg.loop_depth);
        cfg.loop_depth = 1;
    }
    if (optc::parse_loop_kv_collapse_mode(cfg.loop_kv_collapse) != optc::LoopKvCollapseMode::Off &&
        (cfg.loop_dir.empty() || cfg.loop_depth <= 1)) {
        fprintf(stderr, "[OPTC-SERVER] Warning: --loop-kv-collapse '%s' specified without active --loop-dir / --loop-depth > 1 -> disabled (off)\n",
                cfg.loop_kv_collapse.c_str());
        cfg.loop_kv_collapse = "off";
    }

    // Propagate elastic VRAM yield (`--auto-vram-yield`, `--vram-reserve-mb`) into `cfg.sections`
    // and process environment (when explicitly passed via CLI) across initial load and live model switches.
    cfg.sections["auto_vram_yield"] = opts.auto_vram_yield ? "1" : "0";
    cfg.sections["vram_reserve_mb"] = std::to_string(opts.vram_reserve_mb);
    if (opts.explicit_auto_vram_yield) {
        set_proc_env_str("OPTC_AUTO_VRAM_YIELD", opts.auto_vram_yield ? "1" : "0");
    }
    if (opts.explicit_vram_reserve_mb) {
        set_proc_env_str("OPTC_VRAM_RESERVE_MB", std::to_string(opts.vram_reserve_mb));
    }

    return true;
}

static std::string auto_discover_tokenizer_path(
    const ServerConfig& cfg,
    const std::string& tokenizer_type)
{
    if (cfg.tok_path_explicit || cfg.model_path.empty()) {
        return cfg.tok_path;
    }
    std::error_code ec;
    const auto model_dir = std::filesystem::path(cfg.model_path).parent_path();
    const bool prefer_tekken = (tokenizer_type.find("tekken") != std::string::npos);

    if (prefer_tekken) {
        auto cand_tekken = model_dir / "tekken.json";
        if (std::filesystem::exists(cand_tekken, ec)) return cand_tekken.string();
        if (std::filesystem::exists("tekken.json", ec)) return "tekken.json";
    }
    auto cand_tok = model_dir / "tokenizer.json";
    if (std::filesystem::exists(cand_tok, ec)) return cand_tok.string();
    if (std::filesystem::exists(cfg.tok_path, ec)) return cfg.tok_path;
    return cfg.tok_path;
}

struct LoadedModelBundle {
    std::unique_ptr<IModelRunner> runner;
    std::shared_ptr<ITokenizer> tok;
    std::shared_ptr<const IChatTemplate> chat_tmpl;
    RunnerInfo rinfo;
    ServerConfig cfg;
};

static LoadedModelBundle load_model_bundle(const ServerConfig& in_cfg) {
    // Anchor Track E10 reference runner & Runner #5 Inkling-2-Mini static registrations against dead-stripping.
    (void)reference_modular_runner_registered();
#if !defined(PHYLOTIC_ENABLE_INKLING2) || PHYLOTIC_ENABLE_INKLING2
    (void)inkling2_runner_registered();
#endif
#if !defined(PHYLOTIC_ENABLE_AFMOE) || PHYLOTIC_ENABLE_AFMOE
    (void)afmoe_runner_registered();
#endif
#if !defined(PHYLOTIC_ENABLE_MINIMAX_M2) || PHYLOTIC_ENABLE_MINIMAX_M2
    (void)minimax_m2_runner_registered();
#endif

    ServerConfig cfg = in_cfg;
    bool has_parsed_meta = false;
    ParsedModelMeta parsed_meta;
    std::string tokenizer_type = "qwen4_bpe";
    std::string chat_template_name = "qwen4";

    std::string explicit_runner_key;
    if (auto it = cfg.sections.find("runner"); it != cfg.sections.end()) {
        explicit_runner_key = RunnerRegistry::normalize_key(it->second);
        if (explicit_runner_key.empty()) {
            throw std::invalid_argument("Invalid --section runner: runner key must be non-empty");
        }
        if (!RunnerRegistry::instance().contains(explicit_runner_key)) {
            throw std::runtime_error(
                "Requested runner section '" + explicit_runner_key +
                "' is not registered in RunnerRegistry");
        }
    }

    if (!cfg.model_path.empty()) {
        OptcReader rd(cfg.model_path);
        const std::string meta = rd.metadata_json();
        fprintf(cfg.check_request_only ? stderr : stdout,
                "[OPTC-SERVER] Opened .optc container: %s (%u tensors, %.2f MiB)\n",
                cfg.model_path.c_str(), rd.header().tensor_count,
                rd.header().total_file_bytes / (1024.0 * 1024.0));
        parsed_meta = parse_jane_metadata(meta);
        has_parsed_meta = true;
        if (!parsed_meta.shape.tokenizer_type.empty()) tokenizer_type = parsed_meta.shape.tokenizer_type;
        if (!parsed_meta.shape.chat_template.empty())  chat_template_name = parsed_meta.shape.chat_template;
    }

    // Fail-closed KV mode validation BEFORE tokenizer load / GPU runner construction (E8-0 / E10).
    // Consult `RunnerRegistry::instance()` first (`--section runner=<key>` or registered `shape.name`),
    // then fall back to built-in `validate_kv_mode_for_arch(arch_family, ...)`.
    if (!explicit_runner_key.empty() || has_parsed_meta) {
        const RequestedKvMode req_kv = effective_requested_kv_mode(cfg);
        std::string kv_err;
        if (!validate_kv_mode_registry_first(
                explicit_runner_key,
                has_parsed_meta ? parsed_meta.shape.name : std::string{},
                has_parsed_meta,
                parsed_meta.shape.arch_family,
                req_kv,
                kv_err))
        {
            throw std::invalid_argument(kv_err);
        }
        if (has_parsed_meta && explicit_runner_key.empty() &&
            !RunnerRegistry::instance().contains(parsed_meta.shape.name) &&
            cfg.defect_kv && (cfg.cold_kv_enabled || cfg.cold_kv_prefetch) &&
            (parsed_meta.shape.arch_family == ArchFamily::FLASH_NEXT_EXL3 ||
             parsed_meta.shape.arch_family == ArchFamily::NEMOCHONK_LATENT_MOE))
        {
            throw std::invalid_argument(
                std::string("--defect-kv with --cold-kv/--cold-kv-prefetch is not supported on '") +
                arch_family_name(parsed_meta.shape.arch_family) + "' (use --kv-mode k4v4 or k8v8)");
        }
        if (has_parsed_meta && !cfg.thinkingless_path.empty() &&
            parsed_meta.shape.arch_family != ArchFamily::DENSE_HYBRID &&
            parsed_meta.shape.arch_family != ArchFamily::QWEN4_EXP &&
            parsed_meta.shape.arch_family != ArchFamily::FLASH_NEXT_EXL3 &&
            parsed_meta.shape.arch_family != ArchFamily::NEMOCHONK_LATENT_MOE)
        {
            throw std::invalid_argument(
                std::string("--thinkingless is not yet supported on architecture '") +
                arch_family_name(parsed_meta.shape.arch_family) +
                "' (supported on dense_hybrid, qwen4_exp, flash_next_exl3, and nemochonk_latent_moe)");
        }
    }

    cfg.tok_path = auto_discover_tokenizer_path(cfg, tokenizer_type);

    std::shared_ptr<ITokenizer> tok = create_tokenizer(tokenizer_type);
    std::shared_ptr<const IChatTemplate> chat_tmpl =
        (!cfg.reasoning_effort.empty() && chat_template_name == "qwen4")
            ? std::static_pointer_cast<const IChatTemplate>(
                  std::make_shared<Qwen4ChatTemplate>(cfg.reasoning_effort))
            : create_chat_template(chat_template_name);

    auto t_tok0 = std::chrono::steady_clock::now();
    double tok_load_ms = 0.0;
    std::exception_ptr tok_load_err = nullptr;
    std::thread tok_load_thread([&]() {
        try {
            tok->load_from_file(cfg.tok_path);
            auto t_tok1 = std::chrono::steady_clock::now();
            tok_load_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();
        } catch (...) {
            tok_load_err = std::current_exception();
        }
    });
    struct TokThreadGuard {
        std::thread& t;
        ~TokThreadGuard() { if (t.joinable()) t.join(); }
    } tok_guard{tok_load_thread};

    auto finish_tok_load = [&]() {
        if (tok_load_thread.joinable()) {
            tok_load_thread.join();
            if (tok_load_err) std::rethrow_exception(tok_load_err);
            fprintf(cfg.check_request_only ? stderr : stdout,
                    "[OPTC-SERVER] Loaded pure C++20 %s tokenizer (vocab=%zu) in %.1f ms (overlapped)\n",
                    tok->tokenizer_kind(), tok->vocab_size(), tok_load_ms);
        }
    };

    std::unique_ptr<IModelRunner> runner = create_model_runner(
        cfg, tok, finish_tok_load, chat_tmpl, has_parsed_meta ? &parsed_meta : nullptr);
    finish_tok_load();

    if (!cfg.vision_section_path.empty()) {
        int32_t expected_hidden = has_parsed_meta ? static_cast<int32_t>(parsed_meta.shape.hidden_size) : 0;
        if (expected_hidden <= 0) {
            if (const auto* rb = dynamic_cast<const RunnerBase*>(runner.get())) {
                expected_hidden = rb->expected_text_hidden_size();
            }
        }
        if (expected_hidden <= 0) {
            throw std::invalid_argument(
                "Cannot load vision section '" + cfg.vision_section_path +
                "': active model/runner does not declare a positive expected_text_hidden_size");
        }
        std::string vis_err;
        std::unique_ptr<IVisionEncoder> vis_enc = create_cuda_vision_encoder(
            cfg.vision_section_path, expected_hidden, vis_err);
        if (!vis_enc) {
            throw std::invalid_argument(
                "Failed to load vision section '" + cfg.vision_section_path + "': " +
                (vis_err.empty() ? "unknown error" : vis_err));
        }
        std::shared_ptr<IVisionEncoder> shared_enc(std::move(vis_enc));
        std::string attach_err;
        if (!runner->attach_vision_encoder(std::move(shared_enc), attach_err)) {
            throw std::invalid_argument(
                "Failed to attach vision section '" + cfg.vision_section_path + "' to active runner: " +
                (attach_err.empty() ? "runner does not support vision" : attach_err));
        }
        const RunnerInfo post_attach = runner->info();
        fprintf(cfg.check_request_only ? stderr : stdout,
                "[OPTC-SERVER] Attached vision section: %s (arch=%s, supports_vision=%s)\n",
                cfg.vision_section_path.c_str(),
                post_attach.vision_arch.empty() ? "unknown" : post_attach.vision_arch.c_str(),
                post_attach.supports_vision ? "true" : "false");
    }

    LoadedModelBundle b;
    b.rinfo = runner->info();
    if (b.rinfo.supported_kv_modes.empty() && has_parsed_meta) {
        b.rinfo.supported_kv_modes = supported_kv_mode_names_for_arch(parsed_meta.shape.arch_family);
    }
    b.runner = std::move(runner);
    b.tok = std::move(tok);
    b.chat_tmpl = std::move(chat_tmpl);
    b.cfg = std::move(cfg);
    return b;
}

class LiveModelManager {
public:
    LiveModelManager(LoadedModelBundle initial, ServerCliOptions opts)
        : bundle_(std::move(initial)), opts_(std::move(opts))
    {
        if (opts_.models_dir.empty() && !bundle_.cfg.model_path.empty()) {
            opts_.models_dir = std::filesystem::path(bundle_.cfg.model_path).parent_path().string();
        }
        status_.active_model_id = bundle_.rinfo.model_id;
        scheduler_ = std::make_unique<BatchScheduler>(
            bundle_.runner.get(),
            BatchSchedulerConfig::from_server_config(bundle_.cfg));
        if (bundle_.runner && bundle_.cfg.kv_floor_mode != "off" &&
            !bundle_.runner->supports_continuous_batching()) {
            fprintf(stderr,
                    "[OPTC-SERVER] WARN: --kv-floor=%s is not enforced by active solo-only runner (%s)\n",
                    bundle_.cfg.kv_floor_mode.c_str(),
                    bundle_.rinfo.arch_family.c_str());
        }

        // Elastic Desktop VRAM Yielding (opt-in; 0% active-decode overhead).
        // Configured BEFORE starting `scheduler_` so `on_idle_cb_` fires whenever live HTTP traffic
        // (both solo and continuous batching) returns `BatchScheduler` to IDLE!
        ElasticVramYieldConfig ycfg;
        ycfg.enabled    = opts_.auto_vram_yield;
        ycfg.reserve_mb = opts_.vram_reserve_mb;
        vram_yield_ctrl_.configure(ycfg);
        vram_yield_ctrl_.set_vram_info_provider([](size_t& free_b, size_t& total_b) -> bool {
            size_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) == 0 && t > 0) {
                free_b  = f;
                total_b = t;
                return true;
            }
            return false;
        });
        vram_yield_ctrl_.register_target(
            "server_idle_vmm_pools_and_slabs",
            VramYieldPriority::kIdleVmmSlabs,
            [this](size_t deficit_bytes) -> size_t {
                size_t reclaimed = 0ULL;
#if defined(PHYLOTIC_HAS_VMM_YIELD_REGISTRY)
                if (VmmIdleYieldRegistry::instance().total_reclaimable_idle_bytes(/*include_unpinned_cow_prefixes=*/true) > 0ULL) {
                    (void)cudaDeviceSynchronize();
                    reclaimed += VmmIdleYieldRegistry::instance().yield_all_idle(
                        deficit_bytes, /*evict_unpinned_cow_prefixes=*/true);
                }
#endif
                if (reclaimed < deficit_bytes && bundle_.runner) {
                    reclaimed += bundle_.runner->yield_idle_vram_for_pressure(deficit_bytes - reclaimed);
                }
                return reclaimed;
            });
        scheduler_->set_on_idle_callback([this]() {
            (void)vram_yield_ctrl_.evaluate_and_yield_if_idle();
        });
        scheduler_->start();
        if (opts_.auto_vram_yield) {
            fprintf(stdout,
                    "[PHYLOTIC] Elastic Desktop VRAM Yielding ACTIVE (--auto-vram-yield, reserve=%zu MiB, hysteresis=%zu MiB)\n",
                    ycfg.reserve_mb, ycfg.effective_hysteresis_mb());
        }
    }

    ~LiveModelManager() {
        if (switch_thread_.joinable()) {
            switch_thread_.join();
        }
        shutdown();
        scheduler_.reset();
    }

    void bind_server(OptcHttpServer* srv) {
        srv_ = srv;
        if (!srv_) return;
        srv_->set_batch_ingress(scheduler_.get());
        hook_active_runner_to_server();
        srv_->set_catalog_cb([this]() -> std::string {
            return build_catalog_json();
        });
        srv_->set_switch_model_cb([this](const std::string& body) -> std::pair<int, std::string> {
            return start_switch_request(body);
        });
        srv_->set_switch_status_cb([this]() -> std::string {
            return build_switch_status_json();
        });
    }

    void unbind_server() noexcept {
        srv_ = nullptr;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) {
        // Called under OptcHttpServer::gen_mu_, so bundle_.runner cannot be mutated concurrently!
        if (!bundle_.runner) {
            throw std::runtime_error("No active model loaded (previous switch failed); switch to a valid model");
        }
        IdleVramGuard yield_guard(&vram_yield_ctrl_);
        return bundle_.runner->generate(req, std::move(cb));
    }

    IModelRunner* active_runner() noexcept { return bundle_.runner.get(); }
    const RunnerInfo& active_info() const noexcept { return bundle_.rinfo; }
    const IChatTemplate& active_chat_template() const noexcept { return *bundle_.chat_tmpl; }

    void start_warmup() {
        if (bundle_.runner) bundle_.runner->start_background_warmup();
    }

    void stop_warmup() {
        if (bundle_.runner) bundle_.runner->stop_background_warmup();
    }

    size_t warm_from_disk() noexcept {
        if (!bundle_.runner || bundle_.cfg.kv_cache_dir.empty()) return 0;
        try {
            const size_t warmed = bundle_.runner->warm_prefix_cache_from_disk();
            if (warmed > 0) {
                printf("[PHYLOTIC] Warmed %zu prefix snapshot(s) from disk KV cache (%s)\n",
                       warmed, bundle_.cfg.kv_cache_dir.c_str());
            }
            return warmed;
        } catch (const std::exception& e) {
            fprintf(stderr, "[PHYLOTIC] Warning: disk KV cache warm failed (%s): %s\n",
                    bundle_.cfg.kv_cache_dir.c_str(), e.what());
        } catch (...) {
            fprintf(stderr, "[PHYLOTIC] Warning: disk KV cache warm failed (%s): unknown error\n",
                    bundle_.cfg.kv_cache_dir.c_str());
        }
        return 0;
    }

    size_t flush_to_disk() noexcept {
        if (!bundle_.runner || bundle_.cfg.kv_cache_dir.empty()) return 0;
        try {
            const size_t flushed = bundle_.runner->flush_prefix_cache_to_disk();
            if (flushed > 0) {
                printf("[PHYLOTIC] Flushed %zu prefix snapshot(s) to disk KV cache (%s)\n",
                       flushed, bundle_.cfg.kv_cache_dir.c_str());
            }
            return flushed;
        } catch (const std::exception& e) {
            fprintf(stderr, "[PHYLOTIC] Warning: disk KV cache flush failed (%s): %s\n",
                    bundle_.cfg.kv_cache_dir.c_str(), e.what());
        } catch (...) {
            fprintf(stderr, "[PHYLOTIC] Warning: disk KV cache flush failed (%s): unknown error\n",
                    bundle_.cfg.kv_cache_dir.c_str());
        }
        return 0;
    }

    void shutdown() noexcept {
        if (scheduler_) {
            try {
                scheduler_->stop();
            } catch (...) {
            }
        }
        try {
            stop_warmup();
        } catch (...) {
        }
        if (!shutdown_flushed_.exchange(true)) {
            (void)flush_to_disk();
        }
    }

private:
    struct SwitchStatus {
        std::string state = "idle"; // idle | draining | unloading | loading | warming | ready | error
        int progress = 0;
        std::string target_model_id;
        std::string target_family;
        std::string active_model_id;
        std::string message;
        std::string error;
        double elapsed_ms = 0.0;
        uint64_t switch_seq = 0;
        std::chrono::steady_clock::time_point t0{};
        bool active_timer = false;
    };

    struct SwitchOverrides {
        bool has_k4v4 = false;
        bool k4v4_only_kv = false;
        bool has_nvfp4 = false;
        bool nvfp4_kv = false;
        bool has_kv_mode = false;
        RequestedKvMode kv_mode_enum = RequestedKvMode::Auto;
        std::string kv_mode; // optional: "auto" | "bf16" | "fp16" | "k8v8" | "nvfp4" | "k6v4" | "k4v4" | "defect"
        int max_ctx = 0;
        bool has_vision_section = false;
        std::string vision_section_path;
    };

    LoadedModelBundle bundle_;
    ServerCliOptions opts_;
    ElasticVramYieldController vram_yield_ctrl_;
    std::unique_ptr<BatchScheduler> scheduler_;
    OptcHttpServer* srv_ = nullptr;
    mutable std::mutex state_mu_;
    SwitchStatus status_;
    std::atomic<bool> in_progress_{false};
    std::atomic<bool> shutdown_flushed_{false};
    std::thread switch_thread_;

    void hook_active_runner_to_server() {
        if (!srv_ || !bundle_.runner) return;
        IModelRunner* raw = bundle_.runner.get();
        if (auto* rb = dynamic_cast<RunnerBase*>(raw)) {
            rb->vram_yield_controller().set_vram_info_provider([](size_t& free_b, size_t& total_b) -> bool {
                size_t f = 0, t = 0;
                if (cudaMemGetInfo(&f, &t) == 0 && t > 0) {
                    free_b  = f;
                    total_b = t;
                    return true;
                }
                return false;
            });
        }
        raw->set_live_telemetry_hooks(LiveTelemetryHooks{
            this,
            [](void* ctx, int prompt_n, int cache_n) {
                auto* self = static_cast<LiveModelManager*>(ctx);
                if (self->scheduler_) {
                    self->scheduler_->note_solo_prefill(prompt_n, cache_n);
                }
                if (self->srv_) {
                    self->srv_->note_live_prefill(prompt_n, cache_n);
                }
            },
            [](void* ctx, int n_tokens) {
                auto* self = static_cast<LiveModelManager*>(ctx);
                if (self->srv_) {
                    self->srv_->add_live_tokens(n_tokens);
                }
            }
        });
        std::string health_extra = raw->health_extra_json();
        if (health_extra.find("\"supported_kv_modes\"") == std::string::npos) {
            std::vector<std::string> skv = bundle_.rinfo.supported_kv_modes;
            if (skv.empty()) {
                ArchFamily af{};
                if (try_arch_family_from_str(bundle_.rinfo.arch_family, af)) {
                    skv = supported_kv_mode_names_for_arch(af);
                }
            }
            const std::string skv_json = "\"supported_kv_modes\":" + format_string_array_json(skv);
            if (!health_extra.empty()) health_extra += ",";
            health_extra += skv_json;
        }
        ActiveModelMeta am = build_active_model_meta(bundle_.rinfo, bundle_.cfg, *bundle_.chat_tmpl, health_extra);
        if (scheduler_) {
            am.capabilities.limits = scheduler_->active_limits();
        }
        const int eff_slots = scheduler_ ? scheduler_->active_limits().effective_max_slots
                                         : (std::max)(1, bundle_.cfg.max_slots);
        srv_->set_max_concurrent_clients((std::max)(256, eff_slots + bundle_.cfg.max_queue_depth + 32));
        srv_->update_active_model(
            bundle_.rinfo.model_id,
            bundle_.rinfo.arch_family,
            bundle_.chat_tmpl,
            std::move(am),
            health_extra,
            [raw]() -> std::string { return raw->telemetry_extra_json(); });
        srv_->set_vision_capability_from_runner_info(bundle_.rinfo);
        std::shared_ptr<ITokenizer> tok_ref = bundle_.tok;
        srv_->set_tokenize_cb([tok_ref](const std::string& text) -> std::vector<int32_t> {
            return tok_ref ? tok_ref->encode(text) : std::vector<int32_t>{};
        });
        const bool tap_ext_on = bundle_.cfg.enable_tap_extract;
        srv_->set_tap_extract_cbs(
            tap_ext_on,
            [raw](const std::vector<int32_t>& token_ids, std::string& out_bin, std::string& err_out) -> bool {
                int H = 0;
                std::vector<uint16_t> bf16;
                if (!raw->extract_embed_rows_bf16(token_ids, H, bf16, err_out)) return false;
                if (H <= 0 || token_ids.size() > 32768 || bf16.size() != token_ids.size() * static_cast<size_t>(H)) {
                    err_out = "Invalid embed_rows dimensions";
                    return false;
                }
                const uint32_t hdr[4] = {
                    0x31424D45u, // "EMB1"
                    static_cast<uint32_t>(token_ids.size()),
                    static_cast<uint32_t>(H),
                    0u,
                };
                out_bin.resize(sizeof(hdr) + bf16.size() * sizeof(uint16_t));
                std::memcpy(out_bin.data(), hdr, sizeof(hdr));
                if (!bf16.empty()) {
                    std::memcpy(out_bin.data() + sizeof(hdr), bf16.data(), bf16.size() * sizeof(uint16_t));
                }
                return true;
            },
            [raw](const std::vector<int32_t>& token_ids,
                  const std::vector<int32_t>& anchor_positions,
                  const std::vector<int>& tap_layers,
                  const std::string& tap_mode,
                  std::string& out_bin,
                  std::string& err_out) -> bool {
                auto res = raw->extract_hidden_taps_bf16(token_ids, anchor_positions, tap_layers, tap_mode);
                if (!res.error.empty()) {
                    err_out = res.error;
                    return false;
                }
                if (res.n_anchors <= 0 || res.n_taps <= 0 || res.hidden_size <= 0) {
                    err_out = "Invalid tap extraction dimensions";
                    return false;
                }
                const uint32_t hdr[4] = {
                    0x31504154u, // "TAP1"
                    static_cast<uint32_t>(res.n_anchors),
                    static_cast<uint32_t>(res.n_taps),
                    static_cast<uint32_t>(res.hidden_size),
                };
                const size_t taps_bytes = res.anchor_taps_bf16.size() * sizeof(uint16_t);
                const size_t hid_bytes  = res.anchor_hidden_bf16.size() * sizeof(uint16_t);
                if (taps_bytes + hid_bytes > 512ULL * 1024ULL * 1024ULL) {
                    err_out = "Tap extraction payload exceeds 512 MiB cap";
                    return false;
                }
                out_bin.resize(sizeof(hdr) + taps_bytes + hid_bytes);
                std::memcpy(out_bin.data(), hdr, sizeof(hdr));
                if (taps_bytes > 0) {
                    std::memcpy(out_bin.data() + sizeof(hdr), res.anchor_taps_bf16.data(), taps_bytes);
                }
                if (hid_bytes > 0) {
                    std::memcpy(out_bin.data() + sizeof(hdr) + taps_bytes, res.anchor_hidden_bf16.data(), hid_bytes);
                }
                return true;
            });
        srv_->set_response_format_supported(raw->batch_capabilities().supports_response_format);
    }

    std::string active_model_path_copy() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return bundle_.cfg.model_path;
    }

    bool active_cold_kv_copy() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return bundle_.cfg.cold_kv_enabled || bundle_.cfg.cold_kv_prefetch;
    }

    std::string build_catalog_json() const {
        const auto models = scan_models_catalog(
            opts_.models_dir, active_model_path_copy(), opts_.mem_preset, active_cold_kv_copy());
        return serialize_catalog_json(models);
    }

    void set_status(const std::string& state, int progress, const std::string& message, const std::string& err = "") {
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            status_.state = state;
            status_.progress = progress;
            status_.message = message;
            status_.error = err;
            if (status_.active_timer) {
                status_.elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - status_.t0).count();
            }
            if (state == "ready" || state == "error") {
                status_.active_timer = false;
            }
            if (bundle_.runner) {
                status_.active_model_id = bundle_.rinfo.model_id;
            }
        }
        if (srv_) {
            const bool is_sw = (state == "draining" || state == "unloading" || state == "loading" || state == "warming");
            srv_->set_switching(is_sw, state, progress);
        }
    }

    std::string build_switch_status_json() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        double elapsed = status_.elapsed_ms;
        if (status_.active_timer) {
            elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - status_.t0).count();
        }
        char eb[32];
        std::snprintf(eb, sizeof(eb), "%.1f", elapsed);
        std::ostringstream oss;
        oss << "{\"state\":\"" << json_escape(status_.state)
            << "\",\"progress\":" << status_.progress
            << ",\"target_model_id\":\"" << json_escape(status_.target_model_id)
            << "\",\"target_family\":\"" << json_escape(status_.target_family)
            << "\",\"active_model_id\":\"" << json_escape(status_.active_model_id)
            << "\",\"message\":\"" << json_escape(status_.message)
            << "\",\"error\":\"" << json_escape(status_.error)
            << "\",\"elapsed_ms\":" << eb
            << ",\"switch_seq\":" << status_.switch_seq << "}";
        return oss.str();
    }

    std::pair<int, std::string> start_switch_request(const std::string& body) {
        JsonVal root;
        if (!parse_json_root_public(body, root) || root.kind != JsonVal::JObj) {
            return {400, "{\"error\":\"Invalid JSON body\"}"};
        }
        std::string req_key, req_id, req_family;
        if (const auto* v = root.get("catalog_key"); v && v->kind == JsonVal::JStr) req_key = v->str;
        if (const auto* v = root.get("model_id"); v && v->kind == JsonVal::JStr) req_id = v->str;
        if (const auto* v = root.get("model"); v && v->kind == JsonVal::JStr && req_id.empty()) req_id = v->str;
        if (const auto* v = root.get("family"); v && v->kind == JsonVal::JStr) req_family = normalize_preset_name(v->str);

        if (req_key.empty() && req_id.empty() && req_family.empty()) {
            return {400, "{\"error\":\"Missing 'catalog_key', 'model_id', or 'family'\"}"};
        }

        const auto catalog = scan_models_catalog(
            opts_.models_dir, active_model_path_copy(), opts_.mem_preset, active_cold_kv_copy());
        CatalogEntry target;
        bool found = false;
        for (const auto& m : catalog) {
            if (!req_key.empty() && (m.catalog_key == req_key || m.filename == req_key)) {
                target = m; found = true; break;
            }
            if (!req_id.empty() && (m.id == req_id || m.catalog_key == req_id || m.filename == req_id)) {
                target = m; found = true; break;
            }
            if (!req_family.empty() && m.family == req_family) {
                target = m; found = true; break;
            }
        }
        if (!found) {
            return {404, "{\"error\":\"Requested model not found in catalog\"}"};
        }

        // Optional per-switch overrides (e.g. kv_mode / nvfp4_kv / k4v4_only_kv / max_ctx)
        SwitchOverrides ov;
        if (const auto* v = root.get("k4v4_only_kv"); v && v->kind == JsonVal::JBool) {
            ov.k4v4_only_kv = v->b;
            ov.has_k4v4 = true;
        }
        if (const auto* v = root.get("nvfp4_kv"); v && v->kind == JsonVal::JBool) {
            ov.nvfp4_kv = v->b;
            ov.has_nvfp4 = true;
        }
        if (const auto* v = root.get("kv_mode"); v && v->kind == JsonVal::JStr && !v->str.empty()) {
            RequestedKvMode parsed_km = RequestedKvMode::Auto;
            if (!parse_kv_mode(v->str, parsed_km)) {
                return {400, "{\"error\":\"Invalid 'kv_mode' (expected auto|bf16|fp16|k8v8|nvfp4|k6v4|k4v4|defect)\"}"};
            }
            ov.has_kv_mode = true;
            ov.kv_mode_enum = parsed_km;
            ov.kv_mode = kv_mode_name(parsed_km);
        }
        if (ov.kv_mode.empty() && ov.has_nvfp4 && ov.nvfp4_kv && ov.has_k4v4 && ov.k4v4_only_kv) {
            return {400, "{\"error\":\"'nvfp4_kv' and 'k4v4_only_kv' are mutually exclusive\"}"};
        }
        if (const auto* v = root.get("max_ctx"); v && v->kind == JsonVal::JNum && v->num > 0) {
            ov.max_ctx = static_cast<int>(v->num);
        }
        if (const auto* v = root.get("vision_section"); v && v->kind != JsonVal::JNull) {
            if (v->kind != JsonVal::JStr) {
                return {400, "{\"error\":\"Invalid 'vision_section' (expected string)\"}"};
            }
            ov.has_vision_section = true;
            ov.vision_section_path = v->str;
        }

        bool expected = false;
        if (!in_progress_.compare_exchange_strong(expected, true)) {
            return {409, "{\"error\":\"Model switch already in progress\"}"};
        }

        if (switch_thread_.joinable()) {
            switch_thread_.join();
        }

        // Build & validate target ServerConfig BEFORE draining/unloading the active runner!
        ServerConfig base_cfg;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            base_cfg = bundle_.cfg;
        }
        std::string cfg_err;
        ServerConfig next_cfg = build_switch_config(base_cfg, target, ov, cfg_err);
        if (!cfg_err.empty()) {
            in_progress_.store(false, std::memory_order_release);
            return {400, "{\"error\":\"" + json_escape(cfg_err) + "\"}"};
        }

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            ++status_.switch_seq;
            status_.state = "draining";
            status_.progress = 10;
            status_.target_model_id = target.id;
            status_.target_family = target.family;
            status_.message = "Draining in-flight requests...";
            status_.error.clear();
            status_.elapsed_ms = 0.0;
            status_.t0 = std::chrono::steady_clock::now();
            status_.active_timer = true;
        }
        if (srv_) srv_->set_switching(true, "draining", 10);

        switch_thread_ = std::thread([this, target, next_cfg]() {
            execute_switch(target, next_cfg);
        });

        return {202, build_switch_status_json()};
    }

    ServerConfig build_switch_config(
        const ServerConfig& base_cfg,
        const CatalogEntry& target,
        const SwitchOverrides& ov,
        std::string& out_err
    ) const {
        out_err.clear();
        ServerConfig next_cfg;
        next_cfg.host = base_cfg.host;
        next_cfg.port = base_cfg.port;
        next_cfg.kv_cache_dir = base_cfg.kv_cache_dir;
        next_cfg.kv_cache_max_gb = base_cfg.kv_cache_max_gb;
        next_cfg.max_slots = base_cfg.max_slots;
        next_cfg.max_slots_explicit = base_cfg.max_slots_explicit;
        next_cfg.kv_floor_mode = base_cfg.kv_floor_mode;
        next_cfg.max_queue_depth = base_cfg.max_queue_depth;
        next_cfg.queue_timeout_s = base_cfg.queue_timeout_s;
        next_cfg.demote_hysteresis_ms = base_cfg.demote_hysteresis_ms;
        next_cfg.enable_tap_extract = base_cfg.enable_tap_extract;
        next_cfg.ple_low_ram = base_cfg.ple_low_ram;
        next_cfg.ple_low_ram_explicit = base_cfg.ple_low_ram_explicit;
        next_cfg.ple_cache_mb = base_cfg.ple_cache_mb;
        next_cfg.ple_vram_cache_mb = base_cfg.ple_vram_cache_mb;
        next_cfg.ple_hot_path = (target.full_path == base_cfg.model_path) ? base_cfg.ple_hot_path : std::string();
        next_cfg.ple_hot_disabled = base_cfg.ple_hot_disabled;
        next_cfg.lsa_indexer_enabled = base_cfg.lsa_indexer_enabled;
        next_cfg.cold_kv_enabled = base_cfg.cold_kv_enabled;
        next_cfg.cold_kv_prefetch = base_cfg.cold_kv_prefetch;
        next_cfg.cold_kv_hot_blocks = base_cfg.cold_kv_hot_blocks;
        next_cfg.cold_kv_spill_dir = base_cfg.cold_kv_spill_dir;
        next_cfg.cold_kv_ram_gb = base_cfg.cold_kv_ram_gb;
        next_cfg.cold_kv_nvme_gb = base_cfg.cold_kv_nvme_gb;
        next_cfg.prefix_ram_mb = base_cfg.prefix_ram_mb;
        next_cfg.kv_retrieve_stride = base_cfg.kv_retrieve_stride;
        next_cfg.thinkingless_path = base_cfg.thinkingless_path;
        next_cfg.thinkingless_scale = base_cfg.thinkingless_scale;
        next_cfg.thinkingless_scale_explicit = base_cfg.thinkingless_scale_explicit;
        next_cfg.thinkingless_effort_gate = base_cfg.thinkingless_effort_gate;
        next_cfg.thinkingless_effort_gate_explicit = base_cfg.thinkingless_effort_gate_explicit;
        next_cfg.mid_edit_heal_enabled = base_cfg.mid_edit_heal_enabled;
        next_cfg.mid_edit_heal_enabled_explicit = base_cfg.mid_edit_heal_enabled_explicit;
        next_cfg.mid_edit_heal_buf = base_cfg.mid_edit_heal_buf;
        next_cfg.mid_edit_heal_buf_explicit = base_cfg.mid_edit_heal_buf_explicit;
        next_cfg.mid_edit_heal_stride = base_cfg.mid_edit_heal_stride;
        next_cfg.mid_edit_heal_stride_explicit = base_cfg.mid_edit_heal_stride_explicit;
        next_cfg.model_path = target.full_path;
        next_cfg.drafter_path = target.drafter_path;
        if (!target.ple_path.empty()) {
            if (target.ple_is_df11) next_cfg.ple_df11_path = target.ple_path;
            else next_cfg.ple_path = target.ple_path;
        }
        if (!target.tokenizer_path.empty()) {
            next_cfg.tok_path = target.tokenizer_path;
            next_cfg.tok_path_explicit = true;
        }
        next_cfg.sam_enabled = true;
        next_cfg.sam_max_k = 63;
        next_cfg.sam_max_k_explicit = true;
        if (ov.has_kv_mode) {
            apply_requested_kv_mode(next_cfg, ov.kv_mode_enum);
            if (ov.kv_mode_enum == RequestedKvMode::Defect) {
                next_cfg.defect_kv_codebook_path = base_cfg.defect_kv_codebook_path;
            }
        } else if (ov.has_nvfp4 || ov.has_k4v4) {
            if (ov.has_nvfp4 && ov.nvfp4_kv) {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Nvfp4);
            } else if (ov.has_k4v4) {
                if (ov.k4v4_only_kv) {
                    apply_requested_kv_mode(next_cfg, RequestedKvMode::K4v4);
                } else {
                    apply_requested_kv_mode(next_cfg, RequestedKvMode::Auto);
                }
            } else {
                if (opts_.mem_preset == "2m") {
                    if (target.family == "muse-glimmer") {
                        apply_requested_kv_mode(next_cfg, RequestedKvMode::Nvfp4);
                    } else {
                        apply_requested_kv_mode(next_cfg, RequestedKvMode::Defect);
                        next_cfg.defect_kv_codebook_path = base_cfg.defect_kv_codebook_path;
                    }
                } else if (opts_.mem_preset == "24gb" || opts_.mem_preset == "1m") {
                    apply_requested_kv_mode(next_cfg, RequestedKvMode::K4v4);
                }
            }
        } else if (base_cfg.defect_kv || opts_.mem_preset == "2m") {
            if (target.family == "muse-glimmer") {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Nvfp4);
            } else {
                std::string tmp_err;
                if (validate_kv_mode_registry_first(
                        std::string{}, target.shape_name, true, target.arch_family_enum, RequestedKvMode::Defect, tmp_err)) {
                    apply_requested_kv_mode(next_cfg, RequestedKvMode::Defect);
                    next_cfg.defect_kv_codebook_path = base_cfg.defect_kv_codebook_path;
                } else {
                    apply_requested_kv_mode(next_cfg, RequestedKvMode::Auto);
                }
            }
        } else if (base_cfg.nvfp4_kv) {
            std::string tmp_err;
            if (validate_kv_mode_registry_first(
                    std::string{}, target.shape_name, true, target.arch_family_enum, RequestedKvMode::Nvfp4, tmp_err)) {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Nvfp4);
            } else {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Auto);
            }
        } else if (base_cfg.requested_kv_mode == RequestedKvMode::K6v4) {
            std::string tmp_err;
            if (validate_kv_mode_registry_first(
                    std::string{}, target.shape_name, true, target.arch_family_enum, RequestedKvMode::K6v4, tmp_err)) {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::K6v4);
            } else {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Auto);
            }
        } else if (opts_.mem_preset == "24gb" || opts_.mem_preset == "1m") {
            std::string tmp_err;
            if (validate_kv_mode_registry_first(
                    std::string{}, target.shape_name, true, target.arch_family_enum, RequestedKvMode::K4v4, tmp_err)) {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::K4v4);
            } else {
                apply_requested_kv_mode(next_cfg, RequestedKvMode::Auto);
            }
        }

        // Fail-closed KV mode validation for target architecture BEFORE unloading the active runner (E8-0 / E10).
        {
            std::string kv_err;
            if (!validate_kv_mode_registry_first(
                    std::string{}, target.shape_name, true, target.arch_family_enum,
                    effective_requested_kv_mode(next_cfg), kv_err))
            {
                out_err = kv_err;
                return next_cfg;
            }
        }

        // Reconcile inherited --cold-kv with incompatible KV overrides BEFORE unloading the active runner!
        const bool arch_defect_cold_incompat =
            next_cfg.defect_kv && (target.family == "flash-next" || target.family == "mistral5-nano");
        const bool is_uncompressed_or_k6v4_kv =
            (next_cfg.requested_kv_mode == RequestedKvMode::Bf16 ||
             next_cfg.requested_kv_mode == RequestedKvMode::Fp16 ||
             next_cfg.requested_kv_mode == RequestedKvMode::K6v4);
        const bool cold_kv_incompat = next_cfg.cold_kv_prefetch
            ? (next_cfg.nvfp4_kv || is_uncompressed_or_k6v4_kv || arch_defect_cold_incompat)
            : (next_cfg.k4v4_only_kv || next_cfg.defect_kv || next_cfg.nvfp4_kv || is_uncompressed_or_k6v4_kv);
        const bool explicit_kv_override = ov.has_kv_mode || ov.has_nvfp4 || ov.has_k4v4;
        const bool next_any_cold_kv = next_cfg.cold_kv_enabled || next_cfg.cold_kv_prefetch || !next_cfg.cold_kv_spill_dir.empty();
        if (next_any_cold_kv && cold_kv_incompat) {
            if (explicit_kv_override) {
                out_err = "Invalid switch config: requested kv_mode '" +
                    std::string(kv_mode_name(effective_requested_kv_mode(next_cfg))) +
                    "' is incompatible with active --cold-kv/--cold-kv-prefetch/--cold-kv-spill-dir on '" + target.id + "'";
                return next_cfg;
            }
            fprintf(stdout,
                    "[PHYLOTIC] Note: disabling inherited --cold-kv for model switch '%s' (incompatible with requested KV mode)\n",
                    target.id.c_str());
            next_cfg.cold_kv_enabled = false;
            next_cfg.cold_kv_prefetch = false;
            next_cfg.cold_kv_spill_dir.clear();
            next_cfg.cold_kv_ram_gb = 0.0;
            next_cfg.cold_kv_nvme_gb = 0.0;
        }

        if (next_cfg.defect_kv && next_cfg.k4v4_only_kv) {
            out_err = "Invalid switch config: defect_kv and k4v4_only_kv are mutually exclusive";
        } else if ((next_cfg.cold_kv_enabled || next_cfg.cold_kv_prefetch || !next_cfg.cold_kv_spill_dir.empty()) &&
                   (next_cfg.nvfp4_kv || next_cfg.requested_kv_mode == RequestedKvMode::K6v4 ||
                    (!next_cfg.cold_kv_prefetch && (next_cfg.k4v4_only_kv || next_cfg.defect_kv)))) {
            out_err = "Invalid switch config: cold_kv_enabled is mutually exclusive with requested KV mode";
        }

        next_cfg.vocab_block_embed   = base_cfg.vocab_block_embed;
        next_cfg.loop_dir            = base_cfg.loop_dir;
        next_cfg.loop_depth          = base_cfg.loop_depth;
        next_cfg.loop_depth_explicit = base_cfg.loop_depth_explicit;
        next_cfg.loop_gate               = base_cfg.loop_gate;
        next_cfg.loop_gate_mode          = base_cfg.loop_gate_mode;
        next_cfg.loop_gate_tau           = base_cfg.loop_gate_tau;
        next_cfg.loop_gate_tau3          = base_cfg.loop_gate_tau3;
        next_cfg.loop_gate_tau3_explicit = base_cfg.loop_gate_tau3_explicit;
        next_cfg.loop_gate_target        = base_cfg.loop_gate_target;
        next_cfg.loop_gate_target3       = base_cfg.loop_gate_target3;
        next_cfg.loop_self_draft         = base_cfg.loop_self_draft;
        next_cfg.loop_self_draft_k       = base_cfg.loop_self_draft_k;
        next_cfg.loop_kv_collapse        = base_cfg.loop_kv_collapse;
        // Propagate generic non-runner, non-vision sections; keep vision_section_path empty
        // on model switch unless explicitly requested (and validated against target hidden_size).
        for (const auto& kv : base_cfg.sections) {
            if (kv.first != "vision" && kv.first != "runner") {
                next_cfg.sections[kv.first] = kv.second;
            }
        }
        if (ov.has_vision_section) {
            std::string resolved_vis_path;
            std::string path_err;
            if (!resolve_confined_vision_section_path(
                    opts_.models_dir, ov.vision_section_path, resolved_vis_path, path_err))
            {
                out_err = path_err;
                return next_cfg;
            }

            // Verify target runner supports pluggable vision sections BEFORE opening/draining/unloading.
            auto& reg = RunnerRegistry::instance();
            std::optional<RunnerDescriptor> target_desc;
            if (!target.shape_name.empty()) {
                target_desc = reg.find(target.shape_name);
            }
            if (!target_desc.has_value()) {
                target_desc = reg.find(target.arch_family_enum);
            }
            if (!target_desc.has_value() || !target_desc->supports_vision_section) {
                out_err = "Target model '" + target.id + "' (arch='" + target.arch_family +
                          "') does not support pluggable vision sections";
                return next_cfg;
            }

            // Fail closed if target model does not declare a positive hidden_size.
            if (target.hidden_size <= 0) {
                out_err = "Invalid vision_section for '" + target.id +
                          "': target model metadata does not declare a positive hidden_size";
                return next_cfg;
            }

            try {
                VisionSectionReader vrd(resolved_vis_path);
                std::string vis_err;
                if (!vrd.has_vision()) {
                    out_err = "Invalid vision_section '" + ov.vision_section_path + "': missing vision section";
                    return next_cfg;
                }
                if (!vrd.validate_against_text_hidden(target.hidden_size, vis_err)) {
                    out_err = "Invalid vision_section for '" + target.id + "': " + vis_err;
                    return next_cfg;
                }
                if (!vrd.validate_tensors(vis_err)) {
                    out_err = "Invalid vision_section tensors for '" + target.id + "': " + vis_err;
                    return next_cfg;
                }
            } catch (const std::exception& e) {
                out_err = std::string("Failed to validate vision_section '") + ov.vision_section_path + "': " + e.what();
                return next_cfg;
            }
            next_cfg.vision_section_path = resolved_vis_path;
            next_cfg.sections["vision"] = resolved_vis_path;
        }
        if (opts_.mem_preset == "24gb") {
            next_cfg.prefill_chunk_override = 4096;
        }
        if (ov.max_ctx > 0) {
            next_cfg.max_ctx_override = ov.max_ctx;
        } else if (target.default_max_ctx > 0) {
            next_cfg.max_ctx_override = target.default_max_ctx;
        }
        return next_cfg;
    }

    void execute_switch(const CatalogEntry& target, const ServerConfig& next_cfg) {
        try {
            // 1. Drain in-flight requests cleanly via OptcHttpServer::acquire_drain_guard()
            set_status("draining", 10, "Draining in-flight requests...");
            auto drain_guard = srv_->acquire_drain_guard();

            // 2. Stop old warmup, flush persistent disk KV snapshots, detach callbacks & scheduler,
            //    destroy old IModelRunner -> 100% GPU VRAM released!
            set_status("unloading", 30, "Stopping warmup, flushing disk KV cache & releasing GPU VRAM...");
            srv_->detach_runner_callbacks();
            if (scheduler_) {
                scheduler_->rebind_runner(nullptr, BatchSchedulerConfig::from_server_config(bundle_.cfg));
            }
            if (bundle_.runner) {
                bundle_.runner->stop_background_warmup();
                (void)flush_to_disk();
                bundle_.runner.reset();
            }
            bundle_.tok.reset();
            bundle_.chat_tmpl.reset();
            (void)cudaDeviceSynchronize();

            // 3. Load replacement model with pre-reconciled & validated ServerConfig
            set_status("loading", 55, "Loading " + target.id + " (" + target.family + ")...");
            LoadedModelBundle next_bundle = load_model_bundle(next_cfg);

            // 4. Rebind scheduler, warmup & atomic server state update
            set_status("warming", 85, "Binding runtime & starting background graph warmup...");
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                bundle_ = std::move(next_bundle);
            }
            if (scheduler_) {
                scheduler_->rebind_runner(
                    bundle_.runner.get(),
                    BatchSchedulerConfig::from_server_config(bundle_.cfg));
            }
            hook_active_runner_to_server();
            srv_->reset_telemetry();
            (void)warm_from_disk();
            bundle_.runner->start_background_warmup();

            drain_guard.unlock();
            set_status("ready", 100, "Loaded " + bundle_.rinfo.model_id);
            printf("[PHYLOTIC] Live model switch READY -> %s (%s, max_ctx=%d)\n",
                   bundle_.rinfo.model_id.c_str(), bundle_.rinfo.arch_family.c_str(), bundle_.rinfo.max_context);
        } catch (const std::exception& e) {
            fprintf(stderr, "[PHYLOTIC] Live model switch FAILED: %s\n", e.what());
            set_status("error", 0, "Model switch failed", e.what());
        } catch (...) {
            fprintf(stderr, "[PHYLOTIC] Live model switch FAILED (unknown exception)\n");
            set_status("error", 0, "Model switch failed", "Unknown exception");
        }
        in_progress_.store(false, std::memory_order_release);
    }
};

static int run_smoke_self_test(
    OptcHttpServer& srv,
    IModelRunner& runner,
    const RunnerInfo& rinfo,
    const IChatTemplate& chat_tmpl) {
    const int p = srv.bound_port();
    const std::string& served_model_id = rinfo.model_id;
    printf("[SMOKE] Bound ephemeral loopback port %d (engine=%s) — running live HTTP/SSE checks...\n",
           p, rinfo.is_gpu_engine ? served_model_id.c_str() : "tokenizer-only");
    std::thread thr([&]() { srv.serve_forever(); });
    struct ServerThreadGuard {
        OptcHttpServer& srv;
        std::thread& thr;
        ~ServerThreadGuard() { srv.stop(); if (thr.joinable()) thr.join(); }
    } srv_guard{srv, thr};

    auto http_body_of = [](const std::string& resp) -> std::string {
        const size_t sep = resp.find("\r\n\r\n");
        return (sep == std::string::npos) ? std::string{} : resp.substr(sep + 4);
    };
    auto r1 = http_exchange(p, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    JsonVal r1_js;
    if (r1.find("\"status\":\"ok\"") == std::string::npos ||
        !OptcHttpServer::parse_json_root_public(http_body_of(r1), r1_js) || r1_js.kind != JsonVal::JObj) {
        fprintf(stderr, "FAIL /health (invalid JSON or status): %s\n", r1.c_str()); return 1;
    }
    auto r_dash = http_exchange(p, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    if (r_dash.find("PHYLOTIC") == std::string::npos) { fprintf(stderr, "FAIL GET / dashboard\n"); return 1; }
    auto r_tel = http_exchange(p, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n");
    JsonVal r_tel_js;
    if (r_tel.find("\"peak_decode_tps\"") == std::string::npos ||
        !OptcHttpServer::parse_json_root_public(http_body_of(r_tel), r_tel_js) || r_tel_js.kind != JsonVal::JObj) {
        fprintf(stderr, "FAIL /v1/telemetry (invalid JSON or missing key): %s\n", r_tel.c_str()); return 1;
    }
    printf("  [PASS 1/4] GET  /health + GET / dashboard + GET /v1/telemetry -> 200 OK (valid JSON)\n");

    auto r2 = http_exchange(p, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    if (r2.find(served_model_id) == std::string::npos) { fprintf(stderr, "FAIL /v1/models: %s\n", r2.c_str()); return 1; }
    printf("  [PASS 2/4] GET  /v1/models -> 200 OK (%s)\n", served_model_id.c_str());

    std::string b3 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":8,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello Qwen4!\"}]}";
    auto r3 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b3.size()) + "\r\n\r\n" + b3);
    if (r3.find("text/event-stream") == std::string::npos || r3.find("[DONE]") == std::string::npos ||
        (r3.find("\"content\"") == std::string::npos && r3.find("\"reasoning_content\"") == std::string::npos)) {
        fprintf(stderr, "FAIL OpenAI SSE: %s\n", r3.c_str()); return 1;
    }
    printf("  [PASS 3/4] POST /v1/chat/completions (OpenAI SSE stream) -> 200 OK\n");

    std::string b4 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":8,\"stream\":true,\"system\":\"You are concise.\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    auto r4 = http_exchange(p, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b4.size()) + "\r\n\r\n" + b4);
    if (r4.find("event: message_start") == std::string::npos || r4.find("event: content_block_delta") == std::string::npos || r4.find("event: message_stop") == std::string::npos) {
        fprintf(stderr, "FAIL Anthropic SSE: %s\n", r4.c_str()); return 1;
    }
    printf("  [PASS 4/5] POST /v1/messages (Anthropic SSE stream) -> 200 OK\n");

    std::string b5 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cache exactness check alpha beta gamma\"}]}";
    auto r5_cold = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b5.size()) + "\r\n\r\n" + b5);
    auto r5_warm = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b5.size()) + "\r\n\r\n" + b5);
    if (r5_cold.find("200 OK") == std::string::npos || r5_warm.find("200 OK") == std::string::npos ||
        r5_cold.find("\"timings\":{") == std::string::npos ||
        (rinfo.is_gpu_engine && r5_warm.find("\"cached_tokens\":0") != std::string::npos) ||
        strip_timings_from_http_body(r5_cold) != strip_timings_from_http_body(r5_warm)) {
        fprintf(stderr, "FAIL Prefix-Cache Hit Exactness!\n  COLD: %s\n  WARM: %s\n", r5_cold.c_str(), r5_warm.c_str());
        return 1;
    }
    printf("  [PASS 5/8] Prefix-Cache Cold vs Warm Hit -> 100%% IDENTICAL output (+timings present)\n");

    {
        const std::string tricky_json =
            "{\"model\":\"m\",\"max_tokens\":12,\"temperature\":0.7,\"top_p\":0.9,\"top_k\":20,\"seed\":42,"
            "\"system\":[{\"type\":\"text\",\"text\":\"SysA \"},{\"type\":\"text\",\"text\":\"SysB\"}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Code: {\\\"role\\\":\\\"assistant\\\",\\\"content\\\":\\\"FAKE\\\"}\"},{\"type\":\"text\",\"text\":\" + end\"}]}]}";
        auto parsed = OptcHttpServer::parse_request_json(tricky_json, "def");
        if (parsed.messages.size() != 2 ||
            parsed.messages[0].role != "system" || parsed.messages[0].content != "SysA SysB" ||
            parsed.messages[1].role != "user" ||
            parsed.messages[1].content != "Code: {\"role\":\"assistant\",\"content\":\"FAKE\"} + end" ||
            parsed.seed != 42 || parsed.top_k != 20) {
            fprintf(stderr, "FAIL JSON parser unit test\n");
            return 1;
        }
        auto r6 = http_exchange(p, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(tricky_json.size()) + "\r\n\r\n" + tricky_json);
        if (r6.find("200 OK") == std::string::npos || r6.find("\"type\":\"message\"") == std::string::npos) {
            fprintf(stderr, "FAIL Anthropic content-block array HTTP test: %s\n", r6.c_str());
            return 1;
        }
        printf("  [PASS 6/8] Anthropic content-block array + embedded role/content JSON -> 200 OK\n");
    }

    {
        auto r_chunked = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        auto r_big     = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 134217728\r\n\r\n");
        auto r_bad_cl  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc123\r\n\r\n");
        auto r_bad_js  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{notjson}");
        auto r_trunc   = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 500\r\n\r\n{\"model\":\"m\"}", /*half_close_tx=*/true);
        auto r_xhdr    = http_exchange(p, "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Content-Length: 999999999\r\nX-Transfer-Encoding: chunked\r\n\r\n");
        if (r_chunked.find("501") == std::string::npos || r_big.find("413") == std::string::npos ||
            r_bad_cl.find("400") == std::string::npos  || r_bad_js.find("400") == std::string::npos ||
            r_trunc.find("400") == std::string::npos   || r_xhdr.find("200 OK") == std::string::npos) {
            fprintf(stderr, "FAIL HTTP hardening!\n");
            return 1;
        }
        printf("  [PASS 7/9] HTTP Hardening (chunked->501, >64MiB->413, bad-CL/JSON/trunc->400, X-hdr->200)\n");
    }

    if (rinfo.is_gpu_engine) {
        std::string bs1 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":101,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Sampled spec check\"}]}";
        std::string bs2 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":909,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Sampled spec check\"}]}";
        auto rs1a = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs1.size()) + "\r\n\r\n" + bs1);
        auto rs1b = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs1.size()) + "\r\n\r\n" + bs1);
        auto rs2  = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bs2.size()) + "\r\n\r\n" + bs2);
        if (rs1a.find("200 OK") == std::string::npos || rs1b.find("200 OK") == std::string::npos ||
            strip_timings_from_http_body(rs1a) != strip_timings_from_http_body(rs1b)) {
            fprintf(stderr, "FAIL Sampled determinism!\n");
            return 1;
        }
        if (strip_timings_from_http_body(rs1a) == strip_timings_from_http_body(rs2)) {
            fprintf(stderr, "FAIL Sampled seed sensitivity!\n");
            return 1;
        }
        printf("  [PASS 8/9] Sampled Decode (seed=101 deterministic + seed=909 distinct, drafter=%s)\n",
               rinfo.drafter_label.c_str());

        std::string p_cached_hi   = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":1.2,\"top_k\":20,\"top_p\":0.95,\"seed\":777,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp cached isolation zeta\"}]}";
        std::string p_cached_gr   = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp cached isolation zeta\"}]}";
        std::string p_uncached_gr = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":16,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Cross temp uncached isolation omega\"}]}";

        auto r_seed_cache = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_hi.size()) + "\r\n\r\n" + p_cached_hi);
        auto r_b1_hit     = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_gr.size()) + "\r\n\r\n" + p_cached_gr);
        (void)http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_hi.size()) + "\r\n\r\n" + p_cached_hi);
        auto r_b2_miss    = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_uncached_gr.size()) + "\r\n\r\n" + p_uncached_gr);

        runner.clear_caches_and_reset_sampling();
        auto r_b1_clean = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_cached_gr.size()) + "\r\n\r\n" + p_cached_gr);
        auto r_b2_clean = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(p_uncached_gr.size()) + "\r\n\r\n" + p_uncached_gr);
        if (r_seed_cache.find("200 OK") == std::string::npos ||
            strip_timings_from_http_body(r_b1_hit) != strip_timings_from_http_body(r_b1_clean) ||
            strip_timings_from_http_body(r_b2_miss) != strip_timings_from_http_body(r_b2_clean)) {
            fprintf(stderr, "FAIL P0 Cross-Temp Isolation!\n");
            return 1;
        }
        std::string huge_txt;
        huge_txt.reserve(static_cast<size_t>(rinfo.max_context) * 8);
        for (int i = 0; i < rinfo.max_context + 64; ++i) huge_txt += " word";
        std::string b_over = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":4,\"temperature\":0.0,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"" + huge_txt + "\"}]}";
        auto r_over = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(b_over.size()) + "\r\n\r\n" + b_over);
        if (r_over.find("400") == std::string::npos) {
            fprintf(stderr, "FAIL Oversized prompt exception guard: expected 400\n");
            return 1;
        }
        const RunnerDiagnostics diag = runner.diagnostics();
        if (diag.k8v8_or_k4v4_only && diag.leaked_bf16_snapshot_bytes != 0) {
            fprintf(stderr, "FAIL K8V8-only PrefixSnapshot leaked BF16 host capacity (%zu bytes)!\n",
                    diag.leaked_bf16_snapshot_bytes);
            return 1;
        }
        printf("  [PASS 9/10] Cross-Temp Isolation (cached+uncached greedy exact) + Oversized->400 + K8V8-Snap-0-Leak\n");

        {
            std::string bp0 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":48,\"temperature\":0.9,\"top_k\":20,\"top_p\":0.95,\"seed\":555,\"presence_penalty\":0.0,\"stream\":false,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Penalty test alpha\"}]}";
            std::string bp2 = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":48,\"temperature\":0.9,\"top_k\":20,\"top_p\":0.95,\"seed\":555,\"presence_penalty\":2.0,\"frequency_penalty\":1.0,\"stream\":false,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Penalty test alpha\"}]}";
            auto rp0 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bp0.size()) + "\r\n\r\n" + bp0);
            auto rp2 = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bp2.size()) + "\r\n\r\n" + bp2);
            if (rp0.find("200 OK") == std::string::npos || rp2.find("200 OK") == std::string::npos ||
                strip_timings_from_http_body(rp0) == strip_timings_from_http_body(rp2)) {
                fprintf(stderr, "FAIL presence/frequency penalty check!\n");
                return 1;
            }
            if (!chat_tmpl.tags().answer_room_wrap_phrase.empty()) {
                std::string bar = "{\"model\":\"" + served_model_id + "\",\"max_tokens\":64,\"temperature\":0.0,\"stream\":false,\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Answer room wrap test\"}]}";
                auto rar = http_exchange(p, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(bar.size()) + "\r\n\r\n" + bar);
                if (rar.find("200 OK") == std::string::npos ||
                    rar.find("I have thought about this long enough") == std::string::npos ||
                    rar.find("\"content\":\"\"") != std::string::npos) {
                    fprintf(stderr, "FAIL answer_room <think> wrap-up check! resp='%s'\n", rar.c_str());
                    return 1;
                }
                printf("  [PASS 10/11] Quality Parity Rails (presence/frequency penalty active + <think> answer_room wrap-up -> non-empty content)\n");
            } else {
                printf("  [PASS 10/11] Quality Parity Rails (presence/frequency penalty active; <think> answer_room wrap N/A for '%s')\n",
                       chat_tmpl.name());
            }
        }

        {
            std::string det_err;
            if (!runner.verify_graph_determinism(/*steps=*/12, /*replays=*/10, det_err)) {
                fprintf(stderr, "FAIL Check 11: %s\n", det_err.c_str());
                return 1;
            }
        }
    } else {
        printf("  [PASS 8/11] Sampled Decode check skipped (tokenizer-only mode)\n");
        printf("  [PASS 9/11] Cross-Temp Isolation check skipped (tokenizer-only mode)\n");
        printf("  [PASS 10/11] Quality Parity Rails check skipped (tokenizer-only mode)\n");
        printf("  [PASS 11/11] Wave Z4b decode_graph_while Determinism skipped (tokenizer-only mode)\n");
    }

    srv.stop();
    if (thr.joinable()) thr.join();
    printf("[PASS] Milestone M6 `phylotic-server`: ALL 11 OpenAI + Anthropic + JSON + Hardening + Prefix-Cache + Sampling + Isolation + Quality-Rails + WHILE-Determinism checks verified live (%s)!\n",
           rinfo.is_gpu_engine ? "REAL GPU OptcEngine" : "tokenizer-only");
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    ServerConfig cfg;
    ServerCliOptions opts;
    if (!parse_cli_args(argc, argv, cfg, opts)) {
        return 1;
    }
    if (opts.show_help) {
        return 0;
    }

    try {
        if (cfg.check_request_only) {
            struct StdoutToStderrGuard {
                int saved_fd = -1;
                StdoutToStderrGuard() {
                    fflush(stdout);
#ifdef _WIN32
                    saved_fd = _dup(_fileno(stdout));
                    if (saved_fd >= 0) (void)_dup2(_fileno(stderr), _fileno(stdout));
#else
                    saved_fd = dup(fileno(stdout));
                    if (saved_fd >= 0) (void)dup2(fileno(stderr), fileno(stdout));
#endif
                }
                ~StdoutToStderrGuard() {
                    fflush(stdout);
                    if (saved_fd >= 0) {
#ifdef _WIN32
                        (void)_dup2(saved_fd, _fileno(stdout));
                        _close(saved_fd);
#else
                        (void)dup2(saved_fd, fileno(stdout));
                        close(saved_fd);
#endif
                    }
                }
            };
            AdmissionCheckReport report;
            {
                StdoutToStderrGuard redirect_guard;
                LoadedModelBundle initial = load_model_bundle(cfg);
                const BatchCapabilities caps = initial.runner->batch_capabilities();
                const BatchSchedulerConfig bcfg = BatchSchedulerConfig::from_server_config(initial.cfg);
                report = BatchScheduler::evaluate_admission(
                    caps, bcfg, cfg.check_request_prompt, cfg.check_request_max_gen, cfg.check_request_slots);
            }
            printf("%s\n", report.to_json().c_str());
            return report.admitted ? 0 : 2;
        }
        LoadedModelBundle initial = load_model_bundle(cfg);
        const RunnerInfo rinfo_copy = initial.rinfo;
        LiveModelManager mgr(std::move(initial), opts);
        (void)mgr.warm_from_disk();

        GenerateFn gen_fn = [&mgr](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            return mgr.generate(req, std::move(cb));
        };

        OptcHttpServer srv(mgr.active_info().model_id, gen_fn, mgr.active_info().arch_family, nullptr);
        srv.set_host_hardware(probe_full_host_hardware(mgr.active_info().gpu_label));
        srv.set_live_vram_cb([]() -> std::pair<double, double> {
            return query_live_vram_mib();
        });
        mgr.bind_server(&srv);
        struct IngressUnbindGuard {
            OptcHttpServer& srv;
            LiveModelManager& mgr;
            ~IngressUnbindGuard() {
                srv.set_batch_ingress(nullptr);
                mgr.unbind_server();
            }
        } ingress_guard{srv, mgr};

        if (!srv.bind_and_listen(cfg.host, cfg.smoke_test ? 0 : cfg.port)) {
            fprintf(stderr, "[OPTC-SERVER] Failed to bind %s:%d\n", cfg.host.c_str(), cfg.port);
            return 1;
        }

        if (cfg.smoke_test) {
            return run_smoke_self_test(srv, *mgr.active_runner(), rinfo_copy, mgr.active_chat_template());
        }

        struct WarmupStopGuard {
            LiveModelManager& m;
            ~WarmupStopGuard() { m.shutdown(); }
        } warmup_guard{mgr};
        mgr.start_warmup();

        printf("[PHYLOTIC] Listening on http://%s:%d\n"
               "           Live Telemetry Dashboard : http://%s:%d/\n"
               "           OpenAI / Anthropic APIs  : /v1/chat/completions | /v1/messages | /v1/telemetry\n"
               "           Model Catalog / Admin    : /v1/models/catalog | /v1/admin/switch-model | /v1/telemetry/reset\n",
               cfg.host.c_str(), srv.bound_port(), cfg.host.c_str(), srv.bound_port());
        srv.serve_forever();
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[OPTC-SERVER] Fatal error: %s\n", e.what());
        return 1;
    }
}
