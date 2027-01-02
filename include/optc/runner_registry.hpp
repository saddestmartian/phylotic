#pragma once
// Phylotic Track E10 — Pluggable Runner Registry (`include/optc/runner_registry.hpp`)
// Pure C++20 — ZERO CUDA headers!
//
// Allows Runner #5+ (and optional custom overrides of built-in ArchFamilies) to self-register
// via `PHYLOTIC_REGISTER_RUNNER(var_name, descriptor)` without modifying `runner_factory.cpp`
// or `model_shape.hpp`.

#include "model_metadata.hpp"
#include "model_runner.hpp"
#include "runner_factory.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

struct RunnerDescriptor {
    std::string                  arch_key;
    std::string                  display_name;
    std::vector<RequestedKvMode> supported_kv_modes;
    std::string                  default_chat_template  = "plain";
    std::string                  default_tokenizer_type = "qwen4_bpe";
    bool                         supports_vision_section = false;
    RunnerCreateFn               factory = nullptr;
};

class RunnerRegistry {
public:
    static RunnerRegistry& instance() noexcept {
        static RunnerRegistry s_instance;
        return s_instance;
    }

    static std::string normalize_key(std::string_view raw) {
        size_t b = 0;
        while (b < raw.size() && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) {
            ++b;
        }
        size_t e = raw.size();
        while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) {
            --e;
        }
        std::string out;
        out.reserve(e - b);
        for (size_t i = b; i < e; ++i) {
            char c = raw[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            out.push_back(c);
        }
        return out;
    }

    static bool try_builtin_arch_from_key(std::string_view arch_key, ArchFamily& out) noexcept {
        const std::string key = normalize_key(arch_key);
        if (key == "qwen4_exp")            { out = ArchFamily::QWEN4_EXP;            return true; }
        if (key == "dense_hybrid")         { out = ArchFamily::DENSE_HYBRID;         return true; }
        if (key == "nemochonk_latent_moe") { out = ArchFamily::NEMOCHONK_LATENT_MOE; return true; }
        if (key == "flash_next_exl3")      { out = ArchFamily::FLASH_NEXT_EXL3;      return true; }
        if (key == "inkling2_loop")        { out = ArchFamily::INKLING2_LOOP;        return true; }
        if (key == "afmoe")                { out = ArchFamily::AFMOE;                return true; }
        if (key == "minimax_m2")           { out = ArchFamily::MINIMAX_M2;           return true; }
        return false;
    }

    // Registers a pluggable runner descriptor under `desc.arch_key` (normalized lowercase).
    // Returns false if `arch_key` is empty, `factory == nullptr`, or already registered with `!allow_override`.
    bool register_runner(RunnerDescriptor desc, bool allow_override = false) {
        desc.arch_key = normalize_key(desc.arch_key);
        if (desc.arch_key.empty() || desc.factory == nullptr) {
            return false;
        }
        if (desc.display_name.empty()) {
            desc.display_name = desc.arch_key;
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(desc.arch_key);
        if (it != entries_.end()) {
            if (!allow_override) {
                return false;
            }
            it->second = std::move(desc);
            return true;
        }
        entries_.emplace(desc.arch_key, std::move(desc));
        return true;
    }

    bool unregister_runner(std::string_view arch_key) {
        const std::string key = normalize_key(arch_key);
        if (key.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.erase(key) > 0;
    }

    bool contains(std::string_view arch_key) const {
        const std::string key = normalize_key(arch_key);
        if (key.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.find(key) != entries_.end();
    }

    bool contains(ArchFamily arch) const {
        return contains(detail::kv_arch_family_name(arch));
    }

    std::optional<RunnerDescriptor> find(std::string_view arch_key) const {
        const std::string key = normalize_key(arch_key);
        if (key.empty()) return std::nullopt;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return std::nullopt;
        return it->second;
    }

    std::optional<RunnerDescriptor> find(ArchFamily arch) const {
        return find(detail::kv_arch_family_name(arch));
    }

    std::vector<RunnerDescriptor> list_registered_runners() const {
        std::vector<RunnerDescriptor> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            out.reserve(entries_.size());
            for (const auto& kv : entries_) {
                out.push_back(kv.second);
            }
        }
        std::sort(out.begin(), out.end(), [](const RunnerDescriptor& a, const RunnerDescriptor& b) {
            return a.arch_key < b.arch_key;
        });
        return out;
    }

    std::vector<RequestedKvMode> supported_kv_modes_for_arch_key(std::string_view arch_key) const {
        if (const auto desc = find(arch_key); desc.has_value()) {
            return desc->supported_kv_modes;
        }
        ArchFamily builtin_arch{};
        if (try_builtin_arch_from_key(arch_key, builtin_arch)) {
            return supported_kv_modes_for_arch(builtin_arch);
        }
        return {};
    }

    std::vector<std::string> supported_kv_mode_names_for_arch_key(std::string_view arch_key) const {
        const std::vector<RequestedKvMode> modes = supported_kv_modes_for_arch_key(arch_key);
        std::vector<std::string> names;
        names.reserve(modes.size());
        for (RequestedKvMode m : modes) {
            names.emplace_back(kv_mode_name(m));
        }
        return names;
    }

    bool validate_kv_mode_for_arch_key(
        std::string_view arch_key,
        RequestedKvMode req,
        std::string& err_out) const
    {
        err_out.clear();
        const std::string norm = normalize_key(arch_key);
        const std::vector<RequestedKvMode> supported = supported_kv_modes_for_arch_key(norm);
        if (supported.empty()) {
            err_out = "Unsupported or unknown runner architecture '" + norm + "' for KV mode validation.";
            return false;
        }
        if (req == RequestedKvMode::Auto) {
            return true;
        }
        for (RequestedKvMode m : supported) {
            if (m == req) {
                return true;
            }
        }
        std::string list;
        for (size_t i = 0; i < supported.size(); ++i) {
            if (i > 0) list += ", ";
            list += kv_mode_name(supported[i]);
        }
        err_out = std::string("Unsupported KV mode '") + kv_mode_name(req) +
                  "' for architecture '" + norm +
                  "'. Supported modes: " + list + ".";
        return false;
    }

    std::unique_ptr<IModelRunner> create(
        std::string_view arch_key,
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta) const
    {
        const auto desc = find(arch_key);
        if (!desc.has_value() || desc->factory == nullptr) {
            throw std::runtime_error(
                "RunnerRegistry: no runner registered for arch_key '" + normalize_key(arch_key) + "'");
        }
        return desc->factory(
            cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
    }

private:
    RunnerRegistry() = default;
    RunnerRegistry(const RunnerRegistry&) = delete;
    RunnerRegistry& operator=(const RunnerRegistry&) = delete;

    mutable std::mutex mu_;
    std::unordered_map<std::string, RunnerDescriptor> entries_;
};

inline std::vector<RequestedKvMode> supported_kv_modes_for_arch_key(std::string_view arch_key) {
    return RunnerRegistry::instance().supported_kv_modes_for_arch_key(arch_key);
}

inline std::vector<std::string> supported_kv_mode_names_for_arch_key(std::string_view arch_key) {
    return RunnerRegistry::instance().supported_kv_mode_names_for_arch_key(arch_key);
}

inline bool validate_kv_mode_for_arch_key(
    std::string_view arch_key,
    RequestedKvMode req,
    std::string& err_out)
{
    return RunnerRegistry::instance().validate_kv_mode_for_arch_key(arch_key, req, err_out);
}

struct RunnerAutoRegistrar {
    bool registered = false;

    explicit RunnerAutoRegistrar(RunnerDescriptor desc, bool allow_override = false) {
        registered = RunnerRegistry::instance().register_runner(std::move(desc), allow_override);
    }
};

// Static-init registration macro for Runner #5+.
// Uses variadic args so braced `RunnerDescriptor{...}` initializers with commas pass cleanly.
#define PHYLOTIC_REGISTER_RUNNER(var_name, ...) \
    static const ::optc::RunnerAutoRegistrar var_name(__VA_ARGS__)

} // namespace optc
