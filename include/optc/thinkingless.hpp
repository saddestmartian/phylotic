#pragma once
// Zero-Tax Inline Rank-1 Thinkingless Steering (`include/optc/thinkingless.hpp`)
// Pure C++20 header-only — ZERO CUDA headers, ZERO OS headers, L0 CPU testable!
//
// Provides:
//   - Fail-closed HuggingFace `.safetensors` Rank-1 adapter loader (BF16 / F16 / F32 -> FP32 vectors)
//   - Effort gating (`high` | `xhigh` | `always`) with spoof-proof opening-system-turn effort detection
//   - Deterministic KV prefix-cache salting (`0ULL` when scale == 0 -> bit-exact no-op; non-zero salt
//     isolated per `(adapter_fingerprint, effective_scale)` when active so steered and unsteered
//     KV prefixes NEVER cross-contaminate across RadixPrefixPool, VMM CoW blocks, checkpoints, or disk!)

#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace optc {

enum class ThinkinglessEffortGate : uint8_t {
    Off    = 0,
    High   = 1, // Active for high & xhigh (default when --thinkingless is provided)
    XHigh  = 2, // Active for xhigh only
    Always = 3, // Active regardless of effort level
};

enum class ReasoningEffortLevel : uint8_t {
    Unknown = 0,
    Off     = 1,
    Low     = 2,
    Medium  = 3,
    High    = 4,
    XHigh   = 5,
};

enum class ThinkinglessTargetKind : uint8_t {
    AttnOProj    = 0, // self_attn.o_proj / linear_attn.out_proj / qsa.o_proj / gdn.out_proj
    AttnGateProj = 1, // self_attn.gate_proj / output_gate_proj / qsa.gate_proj (strided packed slice)
    AttnResidual = 2, // attn_residual / residual (R^H -> R^H residual steering extracted from taps)
};

namespace thinkingless_detail {

inline std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        out.push_back(c);
    }
    return out;
}

inline std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline float bf16_bits_to_f32(uint16_t u) noexcept {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t fnv1a_64_bytes(const uint8_t* data, size_t n) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline bool parse_nonneg_int_sv(std::string_view sv, int& out) noexcept {
    if (sv.empty() || sv.size() > 9) return false;
    int val = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        val = val * 10 + (c - '0');
    }
    out = val;
    return true;
}

// Parses a safetensors Rank-1 tensor name into `(layer_id, target_kind, is_B)`.
// Accepted canonical patterns:
//   [base_model.model.][language_model.|model.]layers.<L>.<module>.lora_(A|B).weight
// where <module> is one of:
//   self_attn.o_proj | self_attn.out_proj | linear_attn.out_proj | attn.o_proj | qsa.o_proj | gdn.out_proj
//   self_attn.gate_proj | self_attn.output_gate_proj | attn.gate_proj | qsa.gate_proj
//   attn_residual | residual
inline bool parse_rank1_tensor_name(
    std::string_view name,
    int& out_layer_id,
    ThinkinglessTargetKind& out_target,
    bool& out_is_b) noexcept
{
    std::string_view s = name;
    if (s.starts_with("base_model.model.")) s.remove_prefix(17);
    if (s.starts_with("language_model.")) {
        s.remove_prefix(15);
    } else if (s.starts_with("model.")) {
        s.remove_prefix(6);
    }
    if (!s.starts_with("layers.")) return false;
    s.remove_prefix(7);

    const size_t dot1 = s.find('.');
    if (dot1 == std::string_view::npos) return false;
    int lid = -1;
    if (!parse_nonneg_int_sv(s.substr(0, dot1), lid)) return false;
    s.remove_prefix(dot1 + 1);

    constexpr std::string_view kSuffixA = ".lora_A.weight";
    constexpr std::string_view kSuffixB = ".lora_B.weight";
    bool is_b = false;
    if (s.ends_with(kSuffixA)) {
        s.remove_suffix(kSuffixA.size());
        is_b = false;
    } else if (s.ends_with(kSuffixB)) {
        s.remove_suffix(kSuffixB.size());
        is_b = true;
    } else {
        return false;
    }

    ThinkinglessTargetKind kind = ThinkinglessTargetKind::AttnOProj;
    if (s == "self_attn.o_proj" ||
        s == "self_attn.out_proj" ||
        s == "linear_attn.out_proj" ||
        s == "attn.o_proj" ||
        s == "qsa.o_proj" ||
        s == "gdn.out_proj") {
        kind = ThinkinglessTargetKind::AttnOProj;
    } else if (s == "self_attn.gate_proj" ||
               s == "self_attn.output_gate_proj" ||
               s == "attn.gate_proj" ||
               s == "qsa.gate_proj") {
        kind = ThinkinglessTargetKind::AttnGateProj;
    } else if (s == "attn_residual" || s == "residual") {
        kind = ThinkinglessTargetKind::AttnResidual;
    } else {
        return false;
    }

    out_layer_id = lid;
    out_target   = kind;
    out_is_b     = is_b;
    return true;
}

} // namespace thinkingless_detail

inline bool parse_thinkingless_effort_gate(std::string_view raw, ThinkinglessEffortGate& out) noexcept {
    const std::string low = thinkingless_detail::ascii_lower(thinkingless_detail::trim_sv(raw));
    if (low == "high" || low == "high,xhigh") {
        out = ThinkinglessEffortGate::High;
        return true;
    }
    if (low == "xhigh") {
        out = ThinkinglessEffortGate::XHigh;
        return true;
    }
    if (low == "always" || low == "all") {
        out = ThinkinglessEffortGate::Always;
        return true;
    }
    if (low == "off" || low == "none") {
        out = ThinkinglessEffortGate::Off;
        return true;
    }
    return false;
}

inline const char* thinkingless_effort_gate_name(ThinkinglessEffortGate g) noexcept {
    switch (g) {
        case ThinkinglessEffortGate::Off:    return "off";
        case ThinkinglessEffortGate::High:   return "high";
        case ThinkinglessEffortGate::XHigh:  return "xhigh";
        case ThinkinglessEffortGate::Always: return "always";
    }
    return "unknown";
}

inline ReasoningEffortLevel parse_reasoning_effort_level(std::string_view raw) noexcept {
    const std::string low = thinkingless_detail::ascii_lower(thinkingless_detail::trim_sv(raw));
    if (low == "off" || low == "none") return ReasoningEffortLevel::Off;
    if (low == "low")    return ReasoningEffortLevel::Low;
    if (low == "medium") return ReasoningEffortLevel::Medium;
    if (low == "high")   return ReasoningEffortLevel::High;
    if (low == "xhigh")  return ReasoningEffortLevel::XHigh;
    return ReasoningEffortLevel::Unknown;
}

inline const char* reasoning_effort_level_name(ReasoningEffortLevel lvl) noexcept {
    switch (lvl) {
        case ReasoningEffortLevel::Unknown: return "unknown";
        case ReasoningEffortLevel::Off:     return "off";
        case ReasoningEffortLevel::Low:     return "low";
        case ReasoningEffortLevel::Medium:  return "medium";
        case ReasoningEffortLevel::High:    return "high";
        case ReasoningEffortLevel::XHigh:   return "xhigh";
    }
    return "unknown";
}

// Spoof-proof Muse Glimmer 1.5 effort detector operating STRICTLY on the opening
// `<|start|>system<|message|> ... <|eot|>` turn (optional leading `<|begin_of_text|>`).
// User/assistant/tool turns after the first `<|eot|>` are NEVER inspected.
inline ReasoningEffortLevel detect_muse_prompt_effort_from_text(std::string_view formatted_prompt) noexcept {
    std::string_view s = formatted_prompt;
    constexpr std::string_view kBos = "<|begin_of_text|>";
    constexpr std::string_view kSysHdr = "<|start|>system<|message|>";
    constexpr std::string_view kEot = "<|eot|>";

    if (s.starts_with(kBos)) {
        s.remove_prefix(kBos.size());
    }
    if (!s.starts_with(kSysHdr)) {
        return ReasoningEffortLevel::Unknown;
    }
    s.remove_prefix(kSysHdr.size());
    const size_t eot_pos = s.find(kEot);
    if (eot_pos == std::string_view::npos) {
        return ReasoningEffortLevel::Unknown;
    }
    const std::string_view sys_body = s.substr(0, eot_pos);
    const std::string sys_body_low = thinkingless_detail::ascii_lower(sys_body);

    // Scan strictly inside `sys_body` (case-insensitive) for the LAST `reasoning strength: <N>.` marker.
    constexpr std::string_view kMarker = "reasoning strength:";
    ReasoningEffortLevel found = ReasoningEffortLevel::Unknown;
    size_t pos = 0;
    while (pos < sys_body_low.size()) {
        const size_t hit = sys_body_low.find(kMarker, pos);
        if (hit == std::string::npos) break;
        size_t i = hit + kMarker.size();
        while (i < sys_body_low.size() && (sys_body_low[i] == ' ' || sys_body_low[i] == '\t')) ++i;
        const size_t num_start = i;
        while (i < sys_body_low.size() && sys_body_low[i] >= '0' && sys_body_low[i] <= '9') ++i;
        if (i > num_start && i < sys_body_low.size() && sys_body_low[i] == '.') {
            int val = -1;
            if (thinkingless_detail::parse_nonneg_int_sv(
                    std::string_view(sys_body_low).substr(num_start, i - num_start), val)) {
                switch (val) {
                    case 8:   found = ReasoningEffortLevel::Low;    break;
                    case 32:  found = ReasoningEffortLevel::Medium; break;
                    case 256: found = ReasoningEffortLevel::High;   break;
                    case 512: found = ReasoningEffortLevel::XHigh;  break;
                    default:  break;
                }
            }
        }
        pos = hit + kMarker.size();
    }
    return found;
}

// Fast tokenizer-free Muse Glimmer 1.5 effort detector on raw prompt token IDs.
// Inspects STRICTLY the opening `<|start|>system<|message|> ... <|eot|>` token span
// (optional leading BOS 200000, then tokens 200022, 15651, 200023 ... 200008), ignoring everything after `<|eot|>`.
inline ReasoningEffortLevel detect_muse_prompt_effort_from_tokens(std::span<const int32_t> tokens) noexcept {
    constexpr int32_t kBosId = 200000;
    constexpr std::array<int32_t, 3> kSysHdr = {200022, 15651, 200023};
    constexpr int32_t kEotId = 200008;
    constexpr std::array<int32_t, 5> kStrengthPrefix = {34956, 300, 9762, 38, 220};

    const size_t n = tokens.size();
    if (n < 10) return ReasoningEffortLevel::Unknown;

    size_t sys_start = 0;
    if (tokens[0] == kSysHdr[0] && tokens[1] == kSysHdr[1] && tokens[2] == kSysHdr[2]) {
        sys_start = 3;
    } else if (tokens[0] == kBosId && tokens[1] == kSysHdr[0] && tokens[2] == kSysHdr[1] && tokens[3] == kSysHdr[2]) {
        sys_start = 4;
    } else {
        return ReasoningEffortLevel::Unknown;
    }

    const size_t scan_limit = (std::min)(n, sys_start + static_cast<size_t>(16384));
    size_t sys_end = scan_limit;
    bool found_eot = false;
    for (size_t i = sys_start; i < scan_limit; ++i) {
        if (tokens[i] == kEotId) {
            sys_end = i;
            found_eot = true;
            break;
        }
    }
    if (!found_eot || sys_end <= sys_start + kStrengthPrefix.size()) {
        return ReasoningEffortLevel::Unknown;
    }

    ReasoningEffortLevel found = ReasoningEffortLevel::Unknown;
    const size_t limit = sys_end - kStrengthPrefix.size();
    for (size_t i = sys_start; i < limit; ++i) {
        if (tokens[i] != kStrengthPrefix[0]) continue;
        bool match = true;
        for (size_t k = 1; k < kStrengthPrefix.size(); ++k) {
            if (tokens[i + k] != kStrengthPrefix[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            const int32_t num_tok = tokens[i + kStrengthPrefix.size()];
            switch (num_tok) {
                case 36:    found = ReasoningEffortLevel::Low;    break;
                case 1271:  found = ReasoningEffortLevel::Medium; break;
                case 6506:  found = ReasoningEffortLevel::High;   break;
                case 14274: found = ReasoningEffortLevel::XHigh;  break;
                default:    break;
            }
        }
    }
    return found;
}

inline float canonicalize_thinkingless_scale(float s) noexcept {
    if (!std::isfinite(s) || s == 0.0f) return 0.0f;
    return s;
}

// Resolves the effective per-request Rank-1 steering scale.
// Guarantees:
//   - Returns exact +0.0f when adapter is not loaded, gate is Off, default_scale == 0,
//     or request effort falls below `gate`.
//   - Explicit per-request `req_scale_override` overrides effort gating cleanly.
inline float resolve_thinkingless_scale(
    bool adapter_loaded,
    float default_scale,
    ThinkinglessEffortGate gate,
    bool has_req_scale_override,
    float req_scale_override,
    bool enable_thinking,
    std::string_view req_reasoning_effort,
    std::string_view server_default_effort,
    ReasoningEffortLevel prompt_detected_effort = ReasoningEffortLevel::Unknown,
    bool treat_default_thinking_as_high = true) noexcept
{
    if (!adapter_loaded) return 0.0f;
    if (has_req_scale_override) {
        return canonicalize_thinkingless_scale(req_scale_override);
    }
    const float base_scale = canonicalize_thinkingless_scale(default_scale);
    if (base_scale == 0.0f || gate == ThinkinglessEffortGate::Off) {
        return 0.0f;
    }
    if (gate == ThinkinglessEffortGate::Always) {
        return base_scale;
    }

    ReasoningEffortLevel eff = prompt_detected_effort;
    if (eff == ReasoningEffortLevel::Unknown && !req_reasoning_effort.empty()) {
        eff = parse_reasoning_effort_level(req_reasoning_effort);
    }
    if (eff == ReasoningEffortLevel::Unknown) {
        if (!enable_thinking) {
            eff = ReasoningEffortLevel::Off;
        } else if (!server_default_effort.empty()) {
            eff = parse_reasoning_effort_level(server_default_effort);
        } else if (treat_default_thinking_as_high) {
            eff = ReasoningEffortLevel::High;
        }
    }

    bool active = false;
    switch (gate) {
        case ThinkinglessEffortGate::High:
            active = (eff == ReasoningEffortLevel::High || eff == ReasoningEffortLevel::XHigh);
            break;
        case ThinkinglessEffortGate::XHigh:
            active = (eff == ReasoningEffortLevel::XHigh);
            break;
        case ThinkinglessEffortGate::Always:
            active = true;
            break;
        case ThinkinglessEffortGate::Off:
            active = false;
            break;
    }
    return active ? base_scale : 0.0f;
}

// Deterministic 64-bit KV prefix-cache salt.
// CRITICAL SAFETY INVARIANT:
//   - Returns exact `0ULL` when `effective_scale == 0.0f` (unsteered -> 100% bit-identical to baseline!).
//   - Returns a non-zero domain-separated 64-bit hash of `(adapter_fingerprint, effective_scale_bits)`
//     when `effective_scale != 0.0f`, isolating steered and unsteered KV prefixes across every cache tier!
inline uint64_t thinkingless_prefix_salt(float effective_scale, uint64_t adapter_fingerprint) noexcept {
    const float sc = canonicalize_thinkingless_scale(effective_scale);
    if (sc == 0.0f) {
        return 0ULL;
    }
    uint32_t sc_bits = 0;
    std::memcpy(&sc_bits, &sc, sizeof(uint32_t));
    uint64_t h = 0x544C5F53414C5431ULL; // "TL_SALT1"
    h = thinkingless_detail::splitmix64(h ^ adapter_fingerprint);
    h = thinkingless_detail::splitmix64(h ^ (static_cast<uint64_t>(sc_bits) * 0x9E3779B97F4A7C15ULL));
    return (h == 0ULL) ? 1ULL : h;
}

inline std::string thinkingless_salt_hex_tag(uint64_t salt) {
    if (salt == 0ULL) return {};
    char buf[32];
    std::snprintf(buf, sizeof(buf), "tl_%016llx", static_cast<unsigned long long>(salt));
    return std::string(buf);
}

// Canonical disk-persistence deduplication key isolating steered vs unsteered namespaces.
inline std::string thinkingless_disk_cache_key(uint64_t steering_salt, std::string_view prefix_hash_hex) {
    if (steering_salt == 0ULL) return std::string(prefix_hash_hex);
    std::string out = thinkingless_salt_hex_tag(steering_salt);
    out.push_back(':');
    out.append(prefix_hash_hex);
    return out;
}

struct ThinkinglessLayerEntry {
    int                    layer_id = -1;
    ThinkinglessTargetKind target   = ThinkinglessTargetKind::AttnOProj;
    int                    in_dim   = 0;
    int                    out_dim  = 0;
    std::vector<float>     a_vec;   // [in_dim]  read vector v
    std::vector<float>     b_vec;   // [out_dim] write vector u
};

struct ThinkinglessAdapter {
    std::string                         path;
    uint64_t                            fingerprint = 0ULL; // FNV-1a 64-bit hash of file bytes
    std::vector<ThinkinglessLayerEntry> entries;

    bool empty() const noexcept { return entries.empty(); }
    size_t size() const noexcept { return entries.size(); }

    const ThinkinglessLayerEntry* find(int layer_id, ThinkinglessTargetKind target) const noexcept {
        for (const auto& e : entries) {
            if (e.layer_id == layer_id && e.target == target) return &e;
        }
        return nullptr;
    }

    bool has_target_at_layer(int layer_id, ThinkinglessTargetKind target) const noexcept {
        return find(layer_id, target) != nullptr;
    }

    bool has_any_target(ThinkinglessTargetKind target) const noexcept {
        for (const auto& e : entries) {
            if (e.target == target) return true;
        }
        return false;
    }
};

// Fail-closed pure C++20 `.safetensors` Rank-1 Thinkingless adapter loader.
// `dim_resolver(layer_id, target, expected_in_dim, expected_out_dim)` returns true if `(layer_id, target)`
// is supported by the active model and sets the expected `(in_dim, out_dim)`.
template <typename DimResolverFn>
inline bool load_thinkingless_adapter_safetensors(
    const std::string& path,
    int n_layers,
    DimResolverFn&& dim_resolver,
    ThinkinglessAdapter& out,
    std::string& err_out)
{
    out = ThinkinglessAdapter{};
    err_out.clear();

    if (path.empty()) {
        err_out = "Thinkingless adapter path is empty";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err_out = "Failed to open Thinkingless adapter file: " + path;
        return false;
    }
    const std::streamoff fsize_off = ifs.tellg();
    if (fsize_off < 16) {
        err_out = "Thinkingless adapter file is truncated (< 16 bytes): " + path;
        return false;
    }
    // Safety cap: Rank-1 adapters are ~100 KiB - 8 MiB; cap at 64 MiB to reject accidental full checkpoints.
    constexpr size_t kMaxAdapterBytes = 64ULL * 1024ULL * 1024ULL;
    const size_t file_bytes = static_cast<size_t>(fsize_off);
    if (file_bytes > kMaxAdapterBytes) {
        err_out = "Thinkingless adapter exceeds 64 MiB safety limit (" + std::to_string(file_bytes) + " bytes): " + path;
        return false;
    }

    std::vector<uint8_t> buf(file_bytes);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_bytes))) {
        err_out = "Failed to read Thinkingless adapter file: " + path;
        return false;
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, buf.data(), sizeof(uint64_t));
    if (header_len == 0 || header_len > file_bytes - 8ULL) {
        err_out = "Invalid safetensors header length in " + path;
        return false;
    }
    const size_t data_start = 8ULL + static_cast<size_t>(header_len);
    const size_t payload_len = file_bytes - data_start;

    const std::string hdr_str(reinterpret_cast<const char*>(buf.data() + 8), static_cast<size_t>(header_len));
    JsonVal hdr_root;
    if (!parse_json_root_public(hdr_str, hdr_root) || hdr_root.kind != JsonVal::JObj) {
        err_out = "Malformed JSON header in Thinkingless safetensors: " + path;
        return false;
    }

    struct RawPair {
        bool has_a = false;
        bool has_b = false;
        int  in_dim = 0;
        int  out_dim = 0;
        std::vector<float> a_vec;
        std::vector<float> b_vec;
    };
    using Key = std::pair<int, int>; // (layer_id, target_kind)
    std::map<Key, RawPair> grouped;

    auto decode_f32_vec = [&](const uint8_t* ptr, size_t nbytes, const std::string& dtype,
                              size_t expected_elems, std::vector<float>& dst, const std::string& tname) -> bool {
        size_t elem_sz = 0;
        if (dtype == "BF16" || dtype == "F16") elem_sz = 2;
        else if (dtype == "F32") elem_sz = 4;
        else {
            err_out = "Unsupported dtype '" + dtype + "' for tensor '" + tname + "' (expected BF16, F16, or F32)";
            return false;
        }
        if (nbytes != expected_elems * elem_sz) {
            err_out = "Byte length mismatch for tensor '" + tname + "' (got " + std::to_string(nbytes) +
                      ", expected " + std::to_string(expected_elems * elem_sz) + ")";
            return false;
        }
        dst.resize(expected_elems);
        for (size_t i = 0; i < expected_elems; ++i) {
            float v = 0.0f;
            if (dtype == "BF16") {
                uint16_t u = 0;
                std::memcpy(&u, ptr + i * 2ULL, sizeof(uint16_t));
                v = thinkingless_detail::bf16_bits_to_f32(u);
            } else if (dtype == "F16") {
                uint16_t u = 0;
                std::memcpy(&u, ptr + i * 2ULL, sizeof(uint16_t));
                v = thinkingless_detail::fp16_bits_to_f32(u);
            } else {
                std::memcpy(&v, ptr + i * 4ULL, sizeof(float));
            }
            if (!std::isfinite(v)) {
                err_out = "Non-finite value detected in tensor '" + tname + "' at index " + std::to_string(i);
                return false;
            }
            dst[i] = v;
        }
        return true;
    };

    for (const auto& kv : hdr_root.obj) {
        const std::string& tname = kv.first;
        const JsonVal& entry = kv.second;
        if (tname == "__metadata__") continue;
        if (entry.kind != JsonVal::JObj) {
            err_out = "Malformed tensor entry '" + tname + "' in " + path;
            return false;
        }

        int layer_id = -1;
        ThinkinglessTargetKind target = ThinkinglessTargetKind::AttnOProj;
        bool is_b = false;
        if (!thinkingless_detail::parse_rank1_tensor_name(tname, layer_id, target, is_b)) {
            err_out = "Unsupported tensor name '" + tname + "' in Thinkingless adapter " + path;
            return false;
        }
        if (layer_id < 0 || layer_id >= n_layers) {
            err_out = "Layer id " + std::to_string(layer_id) + " out of range [0, " +
                      std::to_string(n_layers - 1) + "] for tensor '" + tname + "'";
            return false;
        }

        int expected_in = 0;
        int expected_out = 0;
        if (!dim_resolver(layer_id, target, expected_in, expected_out) ||
            expected_in <= 0 || expected_out <= 0 ||
            (expected_in % 8) != 0 || (expected_out % 8) != 0) {
            err_out = "Model does not support Thinkingless target for tensor '" + tname + "' at layer " +
                      std::to_string(layer_id);
            return false;
        }

        const JsonVal* dt_v = entry.get("dtype");
        const JsonVal* sh_v = entry.get("shape");
        const JsonVal* off_v = entry.get("data_offsets");
        if (!dt_v || dt_v->kind != JsonVal::JStr ||
            !sh_v || sh_v->kind != JsonVal::JArr || sh_v->arr.size() != 2 ||
            !off_v || off_v->kind != JsonVal::JArr || off_v->arr.size() != 2) {
            err_out = "Missing or malformed dtype/shape/data_offsets for tensor '" + tname + "'";
            return false;
        }
        if (sh_v->arr[0].kind != JsonVal::JNum || sh_v->arr[1].kind != JsonVal::JNum ||
            off_v->arr[0].kind != JsonVal::JNum || off_v->arr[1].kind != JsonVal::JNum ||
            !sh_v->arr[0].has_u64 || !sh_v->arr[1].has_u64 ||
            !off_v->arr[0].has_u64 || !off_v->arr[1].has_u64) {
            err_out = "Non-integer or negative shape/data_offsets for tensor '" + tname + "'";
            return false;
        }
        constexpr uint64_t kMaxI64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        if (sh_v->arr[0].u64 > kMaxI64 || sh_v->arr[1].u64 > kMaxI64) {
            err_out = "Shape dimension exceeds INT64_MAX for tensor '" + tname + "'";
            return false;
        }

        const int64_t d0 = static_cast<int64_t>(sh_v->arr[0].u64);
        const int64_t d1 = static_cast<int64_t>(sh_v->arr[1].u64);
        const int64_t exp_d0 = is_b ? static_cast<int64_t>(expected_out) : 1LL;
        const int64_t exp_d1 = is_b ? 1LL : static_cast<int64_t>(expected_in);
        if (d0 != exp_d0 || d1 != exp_d1) {
            err_out = "Shape mismatch for '" + tname + "': got [" + std::to_string(d0) + ", " +
                      std::to_string(d1) + "], expected [" + std::to_string(exp_d0) + ", " +
                      std::to_string(exp_d1) + "]";
            return false;
        }

        const uint64_t off0 = off_v->arr[0].u64;
        const uint64_t off1 = off_v->arr[1].u64;
        if (off0 > off1 || off1 > payload_len) {
            err_out = "Out-of-bounds data_offsets [" + std::to_string(off0) + ", " +
                      std::to_string(off1) + ") for tensor '" + tname + "'";
            return false;
        }

        auto& slot = grouped[Key{layer_id, static_cast<int>(target)}];
        slot.in_dim  = expected_in;
        slot.out_dim = expected_out;
        if (!is_b) {
            if (slot.has_a) {
                err_out = "Duplicate lora_A tensor at layer " + std::to_string(layer_id);
                return false;
            }
            if (!decode_f32_vec(buf.data() + data_start + off0, static_cast<size_t>(off1 - off0),
                                dt_v->str, static_cast<size_t>(expected_in), slot.a_vec, tname)) {
                return false;
            }
            slot.has_a = true;
        } else {
            if (slot.has_b) {
                err_out = "Duplicate lora_B tensor at layer " + std::to_string(layer_id);
                return false;
            }
            if (!decode_f32_vec(buf.data() + data_start + off0, static_cast<size_t>(off1 - off0),
                                dt_v->str, static_cast<size_t>(expected_out), slot.b_vec, tname)) {
                return false;
            }
            slot.has_b = true;
        }
    }

    if (grouped.empty()) {
        err_out = "Thinkingless adapter contains no rank-1 tensors: " + path;
        return false;
    }

    out.path        = path;
    out.fingerprint = thinkingless_detail::fnv1a_64_bytes(buf.data(), buf.size());
    if (out.fingerprint == 0ULL) out.fingerprint = 1ULL;
    out.entries.reserve(grouped.size());
    for (auto& kv : grouped) {
        auto& pair = kv.second;
        if (!pair.has_a || !pair.has_b) {
            err_out = "Incomplete rank-1 pair at layer " + std::to_string(kv.first.first) +
                      " (missing " + (!pair.has_a ? "lora_A" : "lora_B") + ")";
            return false;
        }
        ThinkinglessLayerEntry e;
        e.layer_id = kv.first.first;
        e.target   = static_cast<ThinkinglessTargetKind>(kv.first.second);
        e.in_dim   = pair.in_dim;
        e.out_dim  = pair.out_dim;
        e.a_vec    = std::move(pair.a_vec);
        e.b_vec    = std::move(pair.b_vec);
        out.entries.push_back(std::move(e));
    }
    return true;
}

} // namespace optc
