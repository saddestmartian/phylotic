#pragma once
// Track 3 Phase 0 (PR #12b) — Model-Agnostic Chat Template Interface (`chat_template.hpp`)
// Pure C++20, zero CUDA & zero socket dependencies.
// Encapsulates chat prompt formatting, thinking/tool tag metadata, and tool-call XML/JSON parsing
// behind `IChatTemplate`, with `Qwen4ChatTemplate` (100% bit-identical to legacy helpers) and
// `PlainChatTemplate` (non-thinking, empty-tag reference implementation).

#include "json_mini.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace optc {

inline constexpr size_t kMaxImagesPerRequest = 16;
inline constexpr size_t kMaxImageBase64Bytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB per image
inline constexpr size_t kMaxTotalImageBase64Bytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB aggregate per request

#ifndef OPTC_IMAGE_INPUT_DEFINED
#define OPTC_IMAGE_INPUT_DEFINED
struct ImageInput {
    std::string media_type;   // e.g. "image/png", "image/jpeg", "image/webp"
    std::string data_base64;  // raw base64 payload (data URI prefix stripped)
    std::string detail;       // optional OpenAI "auto" | "low" | "high"
    int32_t     msg_index = -1;
    int32_t     part_index = -1;
};
#endif

struct ChatContentPart {
    enum class Kind : uint8_t { Text = 0, Image = 1 };
    Kind        kind = Kind::Text;
    std::string text;
    int32_t     image_index = -1; // index into ChatMessage::images when kind == Kind::Image
};

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json = "{}";
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCallSpec> tool_calls;
    std::vector<ImageInput> images;
    std::vector<ChatContentPart> parts; // Optional ordered text/image segments for exact image placement
};

inline constexpr std::string_view kQwenVlImagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>";
inline constexpr std::string_view kPixtralImagePlaceholder = "[IMG]";
inline constexpr std::string_view kMuseImagePlaceholder = "<|image|>";
inline constexpr std::string_view kPlainImagePlaceholder = "<image>";

namespace multimodal_detail {

inline bool starts_with_ascii_ci(std::string_view s, std::string_view prefix_lower) noexcept {
    if (s.size() < prefix_lower.size()) return false;
    for (size_t i = 0; i < prefix_lower.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix_lower[i]) return false;
    }
    return true;
}

inline bool ends_with_ascii_ci(std::string_view s, std::string_view suffix_lower) noexcept {
    if (s.size() < suffix_lower.size()) return false;
    const size_t off = s.size() - suffix_lower.size();
    for (size_t i = 0; i < suffix_lower.size(); ++i) {
        char c = s[off + i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != suffix_lower[i]) return false;
    }
    return true;
}

inline bool has_image_parts(const ChatMessage& m) noexcept {
    for (const auto& part : m.parts) {
        if (part.kind == ChatContentPart::Kind::Image) return true;
    }
    return false;
}

// Neutralize spoofed Qwen4 vision/chat special tokens in untrusted user/tool text
// by inserting a space after `<|` (matching `muse_detail::append_escaped`).
// Preserves normal non-spoofed prompts bit-identically.
inline void append_escaped_qwen4(std::string& dst, std::string_view src) {
    size_t pos = 0;
    const size_t n = src.size();
    while (pos < n) {
        const size_t hit = src.find("<|", pos);
        if (hit == std::string_view::npos) {
            dst.append(src.data() + pos, n - pos);
            break;
        }
        if (hit > pos) {
            dst.append(src.data() + pos, hit - pos);
        }
        const std::string_view tail = src.substr(hit);
        if (tail.starts_with("<|vision_start|>") ||
            tail.starts_with("<|image_pad|>") ||
            tail.starts_with("<|vision_end|>") ||
            tail.starts_with("<|im_start|>") ||
            tail.starts_with("<|im_end|>")) {
            dst.append("< |", 3);
            pos = hit + 2;
        } else {
            dst.append("<|", 2);
            pos = hit + 2;
        }
    }
}

// Neutralize spoofed Pixtral/Mistral image tokens (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`)
// in untrusted user/tool text by escaping `[IMG` -> `[ IMG`.
inline void append_escaped_mistral(std::string& dst, std::string_view src) {
    size_t pos = 0;
    const size_t n = src.size();
    while (pos < n) {
        const size_t hit = src.find("[IMG", pos);
        if (hit == std::string_view::npos) {
            dst.append(src.data() + pos, n - pos);
            break;
        }
        if (hit > pos) {
            dst.append(src.data() + pos, hit - pos);
        }
        dst.append("[ IMG", 5);
        pos = hit + 4;
    }
}

// Neutralize spoofed `<image>` tokens in untrusted user/tool text for PlainChatTemplate.
inline void append_escaped_plain(std::string& dst, std::string_view src) {
    size_t pos = 0;
    const size_t n = src.size();
    while (pos < n) {
        const size_t hit = src.find("<image>", pos);
        if (hit == std::string_view::npos) {
            dst.append(src.data() + pos, n - pos);
            break;
        }
        if (hit > pos) {
            dst.append(src.data() + pos, hit - pos);
        }
        dst.append("< image>", 8);
        pos = hit + 7;
    }
}

template <typename EmitTextFn>
inline void render_message_body(
    std::string& out,
    const ChatMessage& m,
    std::string_view image_placeholder,
    EmitTextFn&& emit_text)
{
    const bool parts_have_images = has_image_parts(m);
    if (m.images.empty() && !parts_have_images) {
        emit_text(out, m.content);
        return;
    }
    if (!m.parts.empty() && parts_have_images) {
        for (const auto& part : m.parts) {
            if (part.kind == ChatContentPart::Kind::Image) {
                out.append(image_placeholder.data(), image_placeholder.size());
            } else if (!part.text.empty()) {
                emit_text(out, part.text);
            }
        }
        return;
    }
    for (size_t i = 0; i < m.images.size(); ++i) {
        out.append(image_placeholder.data(), image_placeholder.size());
    }
    emit_text(out, m.content);
}

} // namespace multimodal_detail

inline bool validate_image_media_type(
    std::string_view raw_media_type,
    std::string& out_media_type,
    std::string& out_err)
{
    out_media_type.clear();
    out_err.clear();
    if (raw_media_type.empty()) {
        out_err = "Missing image media_type (allowed: image/png, image/jpeg, image/jpg, image/webp, image/bmp)";
        return false;
    }
    std::string lower;
    lower.reserve(raw_media_type.size());
    for (char c : raw_media_type) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        lower.push_back(c);
    }
    if (lower == "image/png" || lower == "image/jpeg" || lower == "image/webp" || lower == "image/bmp") {
        out_media_type = std::move(lower);
        return true;
    }
    if (lower == "image/jpg") {
        out_media_type = "image/jpeg";
        return true;
    }
    out_err = "Unsupported image media_type '" + lower +
              "' (allowed: image/png, image/jpeg, image/jpg, image/webp, image/bmp)";
    return false;
}

inline bool validate_image_base64_payload(
    std::string_view raw_base64,
    std::string& out_base64,
    std::string& out_err)
{
    out_base64.clear();
    out_err.clear();
    if (raw_base64.empty()) {
        out_err = "Image base64 payload is empty";
        return false;
    }
    if (raw_base64.size() > kMaxImageBase64Bytes) {
        out_err = "Image base64 payload exceeds 32 MiB limit";
        return false;
    }
    std::string cleaned;
    cleaned.reserve(raw_base64.size());
    size_t pad_count = 0;
    for (char c : raw_base64) {
        if (c == '\r' || c == '\n') {
            continue;
        }
        if (c == '=') {
            ++pad_count;
            if (pad_count > 2) {
                out_err = "Invalid base64 payload: excessive '=' padding";
                return false;
            }
            cleaned.push_back(c);
            continue;
        }
        if (pad_count > 0) {
            out_err = "Invalid base64 payload: non-padding character after '='";
            return false;
        }
        const bool ok =
            (c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') ||
            c == '+' || c == '/';
        if (!ok) {
            out_err = "Invalid base64 payload: illegal character";
            return false;
        }
        cleaned.push_back(c);
    }
    if (cleaned.empty()) {
        out_err = "Image base64 payload is empty";
        return false;
    }
    if (cleaned.size() > kMaxImageBase64Bytes) {
        out_err = "Image base64 payload exceeds 32 MiB limit";
        return false;
    }
    if ((cleaned.size() % 4u) != 0u) {
        out_err = "Invalid base64 payload length/padding (length must be a multiple of 4)";
        return false;
    }
    out_base64 = std::move(cleaned);
    return true;
}

inline bool validate_image_base64_input(
    std::string_view raw_media_type,
    std::string_view raw_base64,
    std::string& out_media_type,
    std::string& out_base64,
    std::string& out_err)
{
    out_media_type.clear();
    out_base64.clear();
    out_err.clear();
    if (!validate_image_media_type(raw_media_type, out_media_type, out_err)) {
        return false;
    }
    if (!validate_image_base64_payload(raw_base64, out_base64, out_err)) {
        out_media_type.clear();
        return false;
    }
    return true;
}

inline bool parse_data_image_uri(
    const std::string& uri,
    std::string& out_media_type,
    std::string& out_base64,
    std::string& out_err)
{
    out_media_type.clear();
    out_base64.clear();
    out_err.clear();

    if (uri.empty()) {
        out_err = "Image URI is empty";
        return false;
    }

    std::string_view sv(uri);
    std::string_view trimmed_lead = sv;
    while (!trimmed_lead.empty() &&
           (trimmed_lead.front() == ' ' || trimmed_lead.front() == '\t' ||
            trimmed_lead.front() == '\r' || trimmed_lead.front() == '\n')) {
        trimmed_lead.remove_prefix(1);
    }

    // Fail closed on remote/local URL schemes to block SSRF.
    static constexpr std::string_view kBlockedSchemes[] = {
        "http://", "https://", "file://", "file:", "ftp://", "ftps://",
        "gopher://", "ws://", "wss://", "dict://", "ldap://", "sftp://"
    };
    for (std::string_view scheme : kBlockedSchemes) {
        if (multimodal_detail::starts_with_ascii_ci(trimmed_lead, scheme)) {
            out_err = "External/remote image URLs (http://, https://, file://, etc.) are rejected for SSRF protection; "
                      "provide an inline data:image/<png|jpeg|jpg|webp|bmp>;base64,<payload> URI";
            return false;
        }
    }

    if (!multimodal_detail::starts_with_ascii_ci(sv, "data:")) {
        out_err = "Unsupported image URI scheme: expected inline data:image/<png|jpeg|jpg|webp|bmp>;base64,<payload>";
        return false;
    }

    const size_t comma = sv.find(',', 5);
    if (comma == std::string_view::npos) {
        out_err = "Malformed data image URI: missing ',' separator";
        return false;
    }

    const std::string_view meta = sv.substr(5, comma - 5);
    if (!multimodal_detail::ends_with_ascii_ci(meta, ";base64")) {
        out_err = "Malformed data image URI: expected ';base64,' encoding specifier";
        return false;
    }

    const std::string_view raw_mime = meta.substr(0, meta.size() - 7);
    const std::string_view raw_payload = sv.substr(comma + 1);
    return validate_image_base64_input(raw_mime, raw_payload, out_media_type, out_base64, out_err);
}

struct ChatTemplateTags {
    std::string think_open;
    std::string think_close;
    std::string tool_open;
    std::string tool_close;
    bool supports_thinking = true;
    std::string answer_room_wrap_phrase;
};

inline std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

inline bool is_ascii_ws_only(std::string_view s) noexcept {
    for (char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

// Strips inline `<think>...</think>` and `[THINK]...[/THINK]` blocks from assistant content.
// - When `empty_only == false` (`preserve_thinking == false`): removes all thinking blocks
//   (including unclosed trailing thinking blocks) without ever injecting empty `<think></think>`.
// - When `empty_only == true` (`preserve_thinking == true` UD3.5 default): preserves all real
//   thinking verbatim while neutralizing empty `<think></think>` / `[THINK][/THINK]` lock-in blocks.
inline std::string strip_thinking_blocks(std::string_view text, bool empty_only = false) {
    if (text.find("<think>") == std::string_view::npos &&
        text.find("[THINK]") == std::string_view::npos) {
        return std::string(text);
    }

    constexpr std::string_view kXmlOpen  = "<think>";
    constexpr std::string_view kXmlClose = "</think>";
    constexpr std::string_view kBrOpen   = "[THINK]";
    constexpr std::string_view kBrClose  = "[/THINK]";

    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t p_xml = text.find(kXmlOpen, pos);
        const size_t p_br  = text.find(kBrOpen, pos);
        if (p_xml == std::string_view::npos && p_br == std::string_view::npos) {
            out.append(text.data() + pos, text.size() - pos);
            break;
        }
        const bool is_xml = (p_xml != std::string_view::npos) &&
                            (p_br == std::string_view::npos || p_xml <= p_br);
        const size_t open_pos = is_xml ? p_xml : p_br;
        const std::string_view open_tag  = is_xml ? kXmlOpen  : kBrOpen;
        const std::string_view close_tag = is_xml ? kXmlClose : kBrClose;

        if (open_pos > pos) {
            out.append(text.data() + pos, open_pos - pos);
        }

        const size_t body_start = open_pos + open_tag.size();
        const size_t close_pos = text.find(close_tag, body_start);
        const size_t next_pos = (close_pos == std::string_view::npos)
            ? text.size()
            : (close_pos + close_tag.size());
        const std::string_view inner = (close_pos == std::string_view::npos)
            ? text.substr(body_start)
            : text.substr(body_start, close_pos - body_start);

        const bool should_strip = empty_only
            ? (close_pos != std::string_view::npos && is_ascii_ws_only(inner))
            : true;

        if (!should_strip) {
            out.append(text.data() + open_pos, next_pos - open_pos);
            pos = next_pos;
            continue;
        }

        size_t adv = next_pos;
        if (out.empty() || out.back() == '\n') {
            while (adv < text.size() && (text[adv] == '\r' || text[adv] == '\n')) {
                ++adv;
            }
        }
        if (adv >= text.size()) {
            while (!out.empty() && (out.back() == '\r' || out.back() == '\n')) {
                out.pop_back();
            }
        }
        pos = adv;
    }
    return out;
}

// Strips historical assistant reasoning (`reasoning_content` and inline `<think>`/`[THINK]` blocks)
// in-place when `preserve_thinking == false`. Leaves user/system/tool messages and tool_calls intact.
inline void strip_historical_thinking(std::vector<ChatMessage>& msgs) {
    for (auto& m : msgs) {
        if (m.role != "assistant") continue;
        m.reasoning_content.clear();
        m.content = strip_thinking_blocks(m.content, /*empty_only=*/false);
        for (auto& part : m.parts) {
            if (part.kind == ChatContentPart::Kind::Text) {
                part.text = strip_thinking_blocks(part.text, /*empty_only=*/false);
            }
        }
    }
}

inline std::vector<ChatMessage> with_stripped_historical_thinking(const std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> copy = msgs;
    strip_historical_thinking(copy);
    return copy;
}

inline std::string format_qwen4_tool_call_xml(const ToolCallSpec& tc) {
    std::string out = "<tool_call>\n<function=" + tc.name + ">\n";
    JsonVal args_v;
    if (!tc.arguments_json.empty() && parse_json_root_public(tc.arguments_json, args_v) &&
        args_v.kind == JsonVal::JObj) {
        for (const auto& kv : args_v.obj) {
            out += "<parameter=" + kv.first + ">\n";
            if (kv.second.kind == JsonVal::JStr) {
                out += kv.second.str;
            } else {
                out += json_val_to_string(kv.second);
            }
            out += "\n</parameter>\n";
        }
    }
    out += "</function>\n</tool_call>";
    return out;
}

inline bool parse_qwen4_tool_calls(const std::string& text, std::string& clean_text, std::vector<ToolCallSpec>& out_calls) {
    out_calls.clear();
    clean_text.clear();
    size_t pos = 0;
    const std::string open_tag = "<tool_call>";
    const std::string close_tag = "</tool_call>";
    while (pos < text.size()) {
        size_t s = text.find(open_tag, pos);
        if (s == std::string::npos) {
            clean_text += text.substr(pos);
            break;
        }
        clean_text += text.substr(pos, s - pos);
        size_t body_start = s + open_tag.size();
        size_t e = text.find(close_tag, body_start);
        std::string inner = (e == std::string::npos) ? text.substr(body_start) : text.substr(body_start, e - body_start);
        std::string trimmed = trim_ascii(inner);

        ToolCallSpec tc;
        bool parsed_one = false;

        // Primary Qwen4 native XML form: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
        size_t fn_pos = trimmed.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_gt = trimmed.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                tc.name = trim_ascii(trimmed.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
                size_t fn_end = trimmed.find("</function>", fn_gt + 1);
                std::string params_str = (fn_end == std::string::npos)
                    ? trimmed.substr(fn_gt + 1)
                    : trimmed.substr(fn_gt + 1, fn_end - (fn_gt + 1));
                std::ostringstream aj;
                aj << "{";
                bool first_p = true;
                size_t pcur = 0;
                while (pcur < params_str.size()) {
                    size_t ps = params_str.find("<parameter=", pcur);
                    if (ps == std::string::npos) break;
                    size_t pgt = params_str.find('>', ps + 11);
                    if (pgt == std::string::npos) break;
                    std::string pkey = trim_ascii(params_str.substr(ps + 11, pgt - (ps + 11)));
                    size_t pe = params_str.find("</parameter>", pgt + 1);
                    std::string pval = (pe == std::string::npos)
                        ? params_str.substr(pgt + 1)
                        : params_str.substr(pgt + 1, pe - (pgt + 1));
                    // Strip single leading/trailing newline added by template around parameter value
                    if (!pval.empty() && pval.front() == '\r') pval.erase(0, 1);
                    if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                    if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                    if (!pval.empty() && pval.back() == '\r') pval.pop_back();
                    if (!first_p) aj << ",";
                    first_p = false;
                    aj << "\"" << json_escape(pkey) << "\":";
                    // Preserve native JSON booleans/numbers/arrays/objects when exact JSON; otherwise quote as string
                    JsonVal pv;
                    std::string ptrim = trim_ascii(pval);
                    if (!ptrim.empty() &&
                        (ptrim == "true" || ptrim == "false" || ptrim == "null" ||
                         ptrim[0] == '{' || ptrim[0] == '[' || ptrim[0] == '-' ||
                         (ptrim[0] >= '0' && ptrim[0] <= '9')) &&
                        parse_json_root_public(ptrim, pv) &&
                        pv.kind != JsonVal::JStr) {
                        aj << json_val_to_string(pv);
                    } else {
                        aj << "\"" << json_escape(pval) << "\"";
                    }
                    pcur = (pe == std::string::npos) ? params_str.size() : (pe + 12);
                }
                aj << "}";
                tc.arguments_json = aj.str();
                parsed_one = !tc.name.empty();
            }
        } else if (!trimmed.empty() && trimmed.front() == '{') {
            // Fallback JSON form: {"name": "...", "arguments": {...}}
            JsonVal jv;
            if (parse_json_root_public(trimmed, jv) && jv.kind == JsonVal::JObj) {
                const auto* nm = jv.get("name");
                const auto* ar = jv.get("arguments");
                if (nm && nm->kind == JsonVal::JStr && !nm->str.empty()) {
                    tc.name = nm->str;
                    if (ar && ar->kind == JsonVal::JObj) tc.arguments_json = json_val_to_string(*ar);
                    else if (ar && ar->kind == JsonVal::JStr) tc.arguments_json = ar->str;
                    else tc.arguments_json = "{}";
                    parsed_one = true;
                }
            }
        }

        if (parsed_one) {
            out_calls.push_back(std::move(tc));
        } else {
            clean_text += (e == std::string::npos) ? text.substr(s) : text.substr(s, (e + close_tag.size()) - s);
        }
        pos = (e == std::string::npos) ? text.size() : (e + close_tag.size());
    }
    clean_text = trim_ascii(clean_text);
    return !out_calls.empty();
}

inline std::string_view qwen4_reasoning_effort_instructions(
    bool enable_thinking,
    std::string_view reasoning_effort)
{
    if (!enable_thinking || reasoning_effort.empty()) {
        return {};
    }
    if (reasoning_effort == "xhigh") {
        return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    }
    if (reasoning_effort == "low") {
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    }
    if (reasoning_effort == "medium" || reasoning_effort == "high") {
        return {};
    }
    throw std::invalid_argument(
        "Unexpected reasoning_effort '" + std::string(reasoning_effort) +
        "'. Supported types are xhigh, high, medium, and low.");
}

inline std::string format_qwen4_chat_prompt(
    const std::vector<ChatMessage>& msgs,
    bool enable_thinking = true,
    const std::vector<std::string>& tools_json = {},
    std::string_view reasoning_effort = {},
    bool preserve_thinking = true)
{
    const std::string_view reasoning_instructions =
        qwen4_reasoning_effort_instructions(enable_thinking, reasoning_effort);

    std::string merged_sys;
    size_t start_idx = 0;
    while (start_idx < msgs.size() && (msgs[start_idx].role == "system" || msgs[start_idx].role == "developer")) {
        if (!msgs[start_idx].content.empty()) {
            if (!merged_sys.empty()) merged_sys += "\n\n";
            merged_sys += msgs[start_idx].content;
        }
        ++start_idx;
    }

    std::string p;
    {
        size_t est = merged_sys.size() + reasoning_instructions.size() + 1024;
        for (const auto& tj : tools_json) est += tj.size() + 2;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            est += msgs[i].content.size() + msgs[i].reasoning_content.size() + msgs[i].images.size() * 48 + 64;
        }
        p.reserve(est);
    }
    if (!tools_json.empty()) {
        p += "<|im_start|>system\n";
        if (!reasoning_instructions.empty()) {
            p.append(reasoning_instructions.data(), reasoning_instructions.size());
            p += "\n\n";
        }
        p += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& tj : tools_json) {
            p += "\n";
            p += tj;
        }
        p += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
             "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
             "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
             "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
             "- Required parameters MUST be specified\n"
             "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
             "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
             "</IMPORTANT>";
        if (!merged_sys.empty()) {
            p += "\n\n";
            p += merged_sys;
        }
        p += "<|im_end|>\n";
    } else if (!merged_sys.empty()) {
        p += "<|im_start|>system\n";
        if (!reasoning_instructions.empty()) {
            p.append(reasoning_instructions.data(), reasoning_instructions.size());
            p += "\n\n";
        }
        p += merged_sys;
        p += "<|im_end|>\n";
    } else if (!reasoning_instructions.empty()) {
        p += "<|im_start|>system\n";
        p.append(reasoning_instructions.data(), reasoning_instructions.size());
        p += "<|im_end|>\n";
    }

    auto emit_raw = [](std::string& dst, std::string_view s) {
        dst.append(s.data(), s.size());
    };
    auto emit_qwen4_esc = [](std::string& dst, std::string_view s) {
        multimodal_detail::append_escaped_qwen4(dst, s);
    };
    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "tool") {
            if (i == start_idx || msgs[i - 1].role != "tool") {
                p += "<|im_start|>user";
            }
            p += "\n<tool_response>\n";
            multimodal_detail::render_message_body(p, m, kQwenVlImagePlaceholder, emit_qwen4_esc);
            p += "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") {
                p += "<|im_end|>\n";
            }
        } else if (m.role == "assistant") {
            p += "<|im_start|>assistant\n";
            if (preserve_thinking) {
                const std::string trimmed_reasoning = trim_ascii(m.reasoning_content);
                if (!trimmed_reasoning.empty()) {
                    p += "<think>\n" + trimmed_reasoning + "\n</think>\n\n";
                }
            }
            const std::string filtered_content = strip_thinking_blocks(m.content, /*empty_only=*/preserve_thinking);
            std::string body = trim_ascii(filtered_content);
            p += body;
            if (!m.tool_calls.empty()) {
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    if (ti == 0) {
                        if (!body.empty()) p += "\n\n";
                    } else {
                        p += "\n";
                    }
                    p += format_qwen4_tool_call_xml(m.tool_calls[ti]);
                }
            }
            p += "<|im_end|>\n";
        } else {
            const std::string role = (m.role == "developer") ? "system" : m.role;
            p += "<|im_start|>" + role + "\n";
            if (role == "system") {
                emit_raw(p, m.content);
            } else {
                multimodal_detail::render_message_body(p, m, kQwenVlImagePlaceholder, emit_qwen4_esc);
            }
            p += "<|im_end|>\n";
        }
    }

    if (enable_thinking) {
        p += "<|im_start|>assistant\n<think>\n";
    } else {
        p += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return p;
}

struct SplitResponseResult {
    std::string reasoning;
    std::string content;
    std::vector<ToolCallSpec> tool_calls;
};

class IResponseStreamSplitter {
public:
    virtual ~IResponseStreamSplitter() = default;

    using TextCb = std::function<bool(const std::string&)>;
    using EndThinkCb = std::function<bool()>;

    virtual bool push(
        const std::string& piece,
        const TextCb& on_thinking,
        const EndThinkCb& on_think_end,
        const TextCb& on_content) = 0;

    virtual bool finish(
        const TextCb& on_thinking,
        const TextCb& on_content,
        std::vector<ToolCallSpec>& out_calls) = 0;
};

class IChatTemplate {
public:
    virtual ~IChatTemplate() = default;

    virtual const char* name() const noexcept = 0;
    virtual const ChatTemplateTags& tags() const noexcept = 0;
    virtual std::string_view image_placeholder_token() const noexcept { return {}; }

    virtual std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const = 0;

    // Optional per-request reasoning_effort hook (e.g. Flash-Next "xhigh" / "medium" / "low").
    // Default delegates directly to format_prompt() so all existing templates stay 100% unchanged.
    virtual std::string format_prompt_with_effort(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking,
        const std::vector<std::string>& tools_json,
        std::string_view /*reasoning_effort*/) const
    {
        return format_prompt(msgs, enable_thinking, tools_json);
    }

    // Extended formatting hook supporting UD3.5 `preserve_thinking` (default: true).
    // Preserves 100% compatibility with existing IChatTemplate subclasses.
    virtual std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view reasoning_effort = {},
        bool preserve_thinking = true) const
    {
        if (preserve_thinking) {
            return reasoning_effort.empty()
                ? format_prompt(msgs, enable_thinking, tools_json)
                : format_prompt_with_effort(msgs, enable_thinking, tools_json, reasoning_effort);
        }
        const auto stripped = with_stripped_historical_thinking(msgs);
        return reasoning_effort.empty()
            ? format_prompt(stripped, enable_thinking, tools_json)
            : format_prompt_with_effort(stripped, enable_thinking, tools_json, reasoning_effort);
    }

    virtual bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const = 0;

    virtual std::string format_tool_call(const ToolCallSpec& tc) const = 0;

    // Optional multi-channel response splitters (e.g. Muse `to=self/user/commentary/<tool>`).
    // Default returns false / nullptr so Qwen4/Plain use the standard tag splitter bit-identically.
    virtual bool split_response(
        bool /*req_enable_thinking*/,
        const std::string& /*full*/,
        const std::string& /*finish_reason*/,
        SplitResponseResult& /*out*/) const
    {
        return false;
    }

    virtual std::unique_ptr<IResponseStreamSplitter> create_stream_splitter(
        bool /*req_enable_thinking*/) const
    {
        return nullptr;
    }
};

class Qwen4ChatTemplate final : public IChatTemplate {
public:
    explicit Qwen4ChatTemplate(std::string default_reasoning_effort = "")
        : default_reasoning_effort_(std::move(default_reasoning_effort))
    {
        if (!default_reasoning_effort_.empty()) {
            (void)qwen4_reasoning_effort_instructions(true, default_reasoning_effort_);
        }
        tags_.think_open = "<think>";
        tags_.think_close = "</think>";
        tags_.tool_open = "<tool_call>";
        tags_.tool_close = "</tool_call>";
        tags_.supports_thinking = true;
        tags_.answer_room_wrap_phrase =
            "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
    }

    const char* name() const noexcept override { return "qwen4"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }
    std::string_view image_placeholder_token() const noexcept override { return kQwenVlImagePlaceholder; }
    const std::string& default_reasoning_effort() const noexcept { return default_reasoning_effort_; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_qwen4_chat_prompt(msgs, enable_thinking, tools_json, default_reasoning_effort_);
    }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking,
        const std::vector<std::string>& tools_json,
        std::string_view reasoning_effort) const
    {
        return format_prompt_with_effort(msgs, enable_thinking, tools_json, reasoning_effort);
    }

    std::string format_prompt_with_effort(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking,
        const std::vector<std::string>& tools_json,
        std::string_view reasoning_effort) const override
    {
        const std::string_view eff = reasoning_effort.empty()
            ? std::string_view(default_reasoning_effort_)
            : reasoning_effort;
        return format_qwen4_chat_prompt(msgs, enable_thinking, tools_json, eff, /*preserve_thinking=*/true);
    }

    std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view reasoning_effort = {},
        bool preserve_thinking = true) const override
    {
        const std::string_view eff = reasoning_effort.empty()
            ? std::string_view(default_reasoning_effort_)
            : reasoning_effort;
        return format_qwen4_chat_prompt(msgs, enable_thinking, tools_json, eff, preserve_thinking);
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        return parse_qwen4_tool_calls(text, clean_text, out_calls);
    }

    std::string format_tool_call(const ToolCallSpec& tc) const override {
        return format_qwen4_tool_call_xml(tc);
    }

private:
    ChatTemplateTags tags_;
    std::string default_reasoning_effort_;
};

class PlainChatTemplate final : public IChatTemplate {
public:
    PlainChatTemplate() {
        tags_.supports_thinking = false;
    }

    const char* name() const noexcept override { return "plain"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }
    std::string_view image_placeholder_token() const noexcept override { return kPlainImagePlaceholder; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool /*enable_thinking*/ = false,
        const std::vector<std::string>& /*tools_json*/ = {}) const override
    {
        auto emit_raw = [](std::string& dst, std::string_view s) {
            dst.append(s.data(), s.size());
        };
        auto emit_plain_esc = [](std::string& dst, std::string_view s) {
            multimodal_detail::append_escaped_plain(dst, s);
        };
        std::string out;
        for (const auto& m : msgs) {
            const std::string role = (m.role == "developer") ? "system" : m.role;
            out += role + ": ";
            if (role == "user" || role == "tool") {
                multimodal_detail::render_message_body(out, m, kPlainImagePlaceholder, emit_plain_esc);
            } else {
                emit_raw(out, m.content);
            }
            out += "\n";
        }
        out += "assistant: ";
        return out;
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        out_calls.clear();
        clean_text = text;
        return false;
    }

    std::string format_tool_call(const ToolCallSpec& /*tc*/) const override {
        return "";
    }

private:
    ChatTemplateTags tags_;
};

namespace muse_detail {

inline void replace_all_inplace(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Single-pass O(N) Muse escape writer: `<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`.
inline void append_escaped(std::string& dst, std::string_view src) {
    size_t pos = 0;
    const size_t n = src.size();
    while (pos < n) {
        const size_t lt = src.find('<', pos);
        if (lt == std::string_view::npos) {
            dst.append(src.data() + pos, n - pos);
            break;
        }
        if (lt > pos) {
            dst.append(src.data() + pos, lt - pos);
        }
        if (lt + 1 < n && src[lt + 1] == '|') {
            dst.append("< |", 3);
            pos = lt + 2;
        } else if (lt + 7 <= n && src.compare(lt, 7, "<image>") == 0) {
            dst.append("< image>", 8);
            pos = lt + 7;
        } else if (lt + 7 <= n && src.compare(lt, 7, "<video>") == 0) {
            dst.append("< video>", 8);
            pos = lt + 7;
        } else {
            dst.push_back('<');
            pos = lt + 1;
        }
    }
}

inline void append_escaped_header(std::string& dst, std::string_view src) {
    size_t run_start = 0;
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const char c = src[i];
        if (c == '<') {
            if (i > run_start) dst.append(src.data() + run_start, i - run_start);
            if (i + 1 < n && src[i + 1] == '|') {
                dst.append("< |", 3);
                i += 2;
            } else if (i + 7 <= n && src.compare(i, 7, "<image>") == 0) {
                dst.append("< image>", 8);
                i += 7;
            } else if (i + 7 <= n && src.compare(i, 7, "<video>") == 0) {
                dst.append("< video>", 8);
                i += 7;
            } else {
                dst.push_back('<');
                ++i;
            }
            run_start = i;
        } else if (c == '\r' || c == '\n') {
            if (i > run_start) dst.append(src.data() + run_start, i - run_start);
            dst.push_back(' ');
            ++i;
            run_start = i;
        } else {
            ++i;
        }
    }
    if (run_start < n) dst.append(src.data() + run_start, n - run_start);
}

inline void append_escaped_attr(std::string& dst, std::string_view src) {
    size_t run_start = 0;
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const char c = src[i];
        if (c == '<') {
            if (i > run_start) dst.append(src.data() + run_start, i - run_start);
            if (i + 1 < n && src[i + 1] == '|') {
                dst.append("&lt; |", 6);
                i += 2;
            } else if (i + 7 <= n && src.compare(i, 7, "<image>") == 0) {
                dst.append("&lt; image&gt;", 14);
                i += 7;
            } else if (i + 7 <= n && src.compare(i, 7, "<video>") == 0) {
                dst.append("&lt; video&gt;", 14);
                i += 7;
            } else {
                dst.append("&lt;", 4);
                ++i;
            }
            run_start = i;
        } else if (c == '>' || c == '&' || c == '"' || c == '\'' || c == '\r' || c == '\n') {
            if (i > run_start) dst.append(src.data() + run_start, i - run_start);
            switch (c) {
                case '>':  dst.append("&gt;", 4); break;
                case '&':  dst.append("&amp;", 5); break;
                case '"':  dst.append("&quot;", 6); break;
                case '\'': dst.append("&#39;", 5); break;
                default:   dst.push_back(' '); break;
            }
            ++i;
            run_start = i;
        } else {
            ++i;
        }
    }
    if (run_start < n) dst.append(src.data() + run_start, n - run_start);
}

inline std::string esc(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    append_escaped(out, s);
    return out;
}

inline std::string esc_header(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    append_escaped_header(out, s);
    return out;
}

inline std::string esc_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    append_escaped_attr(out, s);
    return out;
}

// Single-pass O(N) replacement of the 4 "Reasoning effort" casing variants -> "Reasoning strength".
inline std::string replace_reasoning_effort_single_pass(std::string_view src) {
    if (src.find("ffort") == std::string_view::npos && src.find("FFORT") == std::string_view::npos) {
        return std::string(src);
    }
    std::string out;
    out.reserve(src.size() + 32);
    size_t pos = 0;
    const size_t n = src.size();
    while (pos < n) {
        if (pos + 16 <= n && (src[pos] == 'R' || src[pos] == 'r')) {
            if (src.compare(pos, 16, "Reasoning effort") == 0) {
                out.append("Reasoning strength", 18);
                pos += 16;
                continue;
            }
            if (src.compare(pos, 16, "Reasoning Effort") == 0) {
                out.append("Reasoning Strength", 18);
                pos += 16;
                continue;
            }
            if (src.compare(pos, 16, "reasoning effort") == 0) {
                out.append("reasoning strength", 18);
                pos += 16;
                continue;
            }
            if (src.compare(pos, 16, "REASONING EFFORT") == 0) {
                out.append("REASONING STRENGTH", 18);
                pos += 16;
                continue;
            }
        }
        out.push_back(src[pos]);
        ++pos;
    }
    return out;
}

inline bool contains_ascii_ci(std::string_view hay, std::string_view needle_lower) noexcept {
    const size_t m = needle_lower.size();
    if (m == 0) return true;
    if (hay.size() < m) return false;
    const size_t lim = hay.size() - m;
    const char f_lo = needle_lower[0];
    const char f_hi = (f_lo >= 'a' && f_lo <= 'z') ? static_cast<char>(f_lo - 'a' + 'A') : f_lo;
    for (size_t i = 0; i <= lim; ++i) {
        const char c0 = hay[i];
        if (c0 != f_lo && c0 != f_hi) continue;
        bool ok = true;
        for (size_t j = 1; j < m; ++j) {
            char c = hay[i + j];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != needle_lower[j]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

inline std::string unesc_attr(std::string s) {
    replace_all_inplace(s, "&quot;", "\"");
    replace_all_inplace(s, "&#39;", "'");
    replace_all_inplace(s, "&lt;", "<");
    replace_all_inplace(s, "&gt;", ">");
    replace_all_inplace(s, "&amp;", "&");
    return s;
}

// Jinja2 `| tojson` compatible serialization (uses `", "` and `": "` separators)
inline std::string json_val_to_jinja_string(const JsonVal& v) {
    switch (v.kind) {
        case JsonVal::JNull: return "null";
        case JsonVal::JBool: return v.b ? "true" : "false";
        case JsonVal::JNum:  return v.str.empty() ? "0" : v.str;
        case JsonVal::JStr:  return "\"" + json_escape(v.str) + "\"";
        case JsonVal::JArr: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out += ", ";
                out += json_val_to_jinja_string(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JsonVal::JObj: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i > 0) out += ", ";
                out += "\"" + json_escape(v.obj[i].first) + "\": " + json_val_to_jinja_string(v.obj[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

inline void append_fn_line(std::string& dst, const std::string& name, const JsonVal& fn) {
    std::string desc;
    if (const JsonVal* dv = fn.get("description"); dv && dv->kind == JsonVal::JStr) {
        desc = dv->str;
    }
    const JsonVal* pv = fn.get("parameters");
    std::string p_str;
    if (!pv || pv->kind != JsonVal::JObj || pv->obj.empty()) {
        p_str = R"({"type": "object", "properties": {}, "additionalProperties": false})";
    } else if (!pv->get("additionalProperties")) {
        p_str = json_val_to_jinja_string(*pv);
        if (!p_str.empty() && p_str.back() == '}') {
            p_str.pop_back();
            p_str += ", \"additionalProperties\": false}";
        }
    } else {
        p_str = json_val_to_jinja_string(*pv);
    }
    dst.append("\n{\"name\": \"");
    append_escaped(dst, json_escape(name));
    dst.append("\", \"description\": \"");
    append_escaped(dst, json_escape(desc));
    dst.append("\", \"parameters\": ");
    append_escaped(dst, p_str);
    dst.push_back('}');
}

inline std::string render_fn_line(const std::string& name, const JsonVal& fn) {
    std::string out;
    out.reserve(name.size() + 256);
    append_fn_line(out, name, fn);
    return out;
}

inline std::string render_tool_defs_and_first_name(
    const std::vector<std::string>& tools_json,
    std::string& first_nonempty_name_out)
{
    first_nonempty_name_out.clear();
    size_t est = 2048;
    for (const auto& tj : tools_json) est += tj.size() + 96;
    std::string out;
    out.reserve(est);
    out.append(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n");

    std::string td_meta;
    std::string td_fns;
    td_fns.reserve(est - 1024);
    bool td_loose = false;

    for (const auto& tj : tools_json) {
        JsonVal tv;
        if (!parse_json_root_public(tj, tv) || tv.kind != JsonVal::JObj) continue;
        const JsonVal* fn = tv.get("function");
        const JsonVal& fobj = (fn && fn->kind == JsonVal::JObj) ? *fn : tv;
        const JsonVal* nm = fobj.get("name");
        if (!nm || nm->kind != JsonVal::JStr) continue;
        if (first_nonempty_name_out.empty() && !nm->str.empty()) {
            first_nonempty_name_out = nm->str;
        }
        if (!td_loose) {
            td_meta += "\n{\"name\": \"\", \"description\": \"\"}";
            td_loose = true;
        }
        append_fn_line(td_fns, nm->str, fobj);
    }

    out.append("// Tool metadata");
    out.append(td_meta);
    out.append("\n// Function schemas");
    out.append(td_fns);
    out.append(
        "\n\n"
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return out;
}

inline std::string render_tool_defs(const std::vector<std::string>& tools_json) {
    std::string unused_first;
    return render_tool_defs_and_first_name(tools_json, unused_first);
}

inline std::string render_valid_recipients_from_first(bool has_tools, const std::string& first_tool_name) {
    std::string out;
    out.reserve(640 + first_tool_name.size());
    out.append("Use the appropriate recipient for each message:\n\n");
    out.append("- \"self\": private reasoning and tool planning.\n");
    out.append("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if (has_tools) {
        out.append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    out.append("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.append("\n# Valid recipients: \"self\", \"commentary\"");
    if (has_tools && !first_tool_name.empty()) {
        out.append(", \"");
        append_escaped_header(out, "[func_name] (e.g., " + first_tool_name + ")");
        out.push_back('"');
    }
    out.append(", \"user\".");
    return out;
}

inline std::string render_valid_recipients(const std::vector<std::string>& tools_json) {
    std::string first_name;
    for (const auto& tj : tools_json) {
        JsonVal tv;
        if (!parse_json_root_public(tj, tv) || tv.kind != JsonVal::JObj) continue;
        const JsonVal* fn = tv.get("function");
        const JsonVal& fobj = (fn && fn->kind == JsonVal::JObj) ? *fn : tv;
        const JsonVal* nm = fobj.get("name");
        if (!nm || nm->kind != JsonVal::JStr || nm->str.empty()) continue;
        first_name = nm->str;
        break;
    }
    return render_valid_recipients_from_first(!tools_json.empty(), first_name);
}

inline size_t tail_prefix_len_local(const std::string& buf, const char* tag) noexcept {
    const size_t tlen = std::char_traits<char>::length(tag);
    if (tlen <= 1 || buf.empty()) return 0;
    const size_t max_k = (std::min)(buf.size(), tlen - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, tag, k) == 0) return k;
    }
    return 0;
}

inline bool is_prefix_of_tag(std::string_view s, std::string_view tag) noexcept {
    return s.size() <= tag.size() && tag.compare(0, s.size(), s) == 0;
}

} // namespace muse_detail

inline void append_muse_tool_call_atem(std::string& out, const ToolCallSpec& tc) {
    out.append("<atem:function_calls>\n<atem:invoke name=\"");
    muse_detail::append_escaped_attr(out, tc.name);
    out.append("\">\n");
    JsonVal args_v;
    if (!tc.arguments_json.empty() && parse_json_root_public(tc.arguments_json, args_v) &&
        args_v.kind == JsonVal::JObj) {
        for (const auto& kv : args_v.obj) {
            out.append("<atem:parameter name=\"");
            muse_detail::append_escaped_attr(out, kv.first);
            out.append("\">");
            if (kv.second.kind == JsonVal::JBool) {
                out.append(kv.second.b ? "true" : "false");
            } else if (kv.second.kind == JsonVal::JNull) {
                out.append("null");
            } else if (kv.second.kind == JsonVal::JObj || kv.second.kind == JsonVal::JArr) {
                muse_detail::append_escaped(out, muse_detail::json_val_to_jinja_string(kv.second));
            } else {
                muse_detail::append_escaped(out, kv.second.str);
            }
            out.append("</atem:parameter>\n");
        }
    }
    out.append("</atem:invoke>\n</atem:function_calls>");
}

inline std::string format_muse_tool_call_atem(const ToolCallSpec& tc) {
    std::string out;
    out.reserve(tc.name.size() + tc.arguments_json.size() + 128);
    append_muse_tool_call_atem(out, tc);
    return out;
}

inline bool parse_muse_tool_calls(const std::string& text, std::string& clean_text, std::vector<ToolCallSpec>& out_calls) {
    out_calls.clear();
    clean_text.clear();

    const std::string fc_open = "<atem:function_calls>";
    const std::string fc_close = "</atem:function_calls>";
    const std::string inv_prefix = "<atem:invoke";
    const std::string inv_close = "</atem:invoke>";
    const std::string param_prefix = "<atem:parameter";
    const std::string param_close = "</atem:parameter>";

    auto extract_attr_name = [](const std::string& tag_hdr) -> std::string {
        size_t np = tag_hdr.find("name=\"");
        if (np == std::string::npos) return "";
        np += 6;
        size_t ne = tag_hdr.find('"', np);
        if (ne == std::string::npos) return "";
        return muse_detail::unesc_attr(tag_hdr.substr(np, ne - np));
    };

    auto parse_invokes_in = [&](const std::string& block) -> bool {
        bool any = false;
        size_t p = 0;
        while (p < block.size()) {
            size_t is = block.find(inv_prefix, p);
            if (is == std::string::npos) break;
            size_t igt = block.find('>', is + inv_prefix.size());
            if (igt == std::string::npos) break;
            std::string fn_name = extract_attr_name(block.substr(is, igt - is));
            size_t ie = block.find(inv_close, igt + 1);
            std::string inner = (ie == std::string::npos)
                ? block.substr(igt + 1)
                : block.substr(igt + 1, ie - (igt + 1));

            ToolCallSpec tc;
            tc.name = std::move(fn_name);
            std::ostringstream aj;
            aj << "{";
            bool first_p = true;
            size_t pc = 0;
            while (pc < inner.size()) {
                size_t ps = inner.find(param_prefix, pc);
                if (ps == std::string::npos) break;
                size_t pgt = inner.find('>', ps + param_prefix.size());
                if (pgt == std::string::npos) break;
                std::string pkey = extract_attr_name(inner.substr(ps, pgt - ps));
                size_t pe = inner.find(param_close, pgt + 1);
                std::string pval = (pe == std::string::npos)
                    ? inner.substr(pgt + 1)
                    : inner.substr(pgt + 1, pe - (pgt + 1));
                if (!first_p) aj << ",";
                first_p = false;
                aj << "\"" << json_escape(pkey) << "\":";

                // Official Muse response_template: allow_non_json=true, strip=false!
                // Preserve exact raw whitespace on string values; parse native JSON primitives/containers.
                JsonVal pv;
                const bool has_edge_ws = !pval.empty() &&
                    (pval.front() == ' ' || pval.front() == '\t' || pval.front() == '\r' || pval.front() == '\n' ||
                     pval.back() == ' ' || pval.back() == '\t' || pval.back() == '\r' || pval.back() == '\n');
                if (!pval.empty() && !has_edge_ws &&
                    (pval == "true" || pval == "false" || pval == "null" ||
                     pval[0] == '{' || pval[0] == '[' || pval[0] == '-' ||
                     (pval[0] >= '0' && pval[0] <= '9')) &&
                    parse_json_root_public(pval, pv) &&
                    pv.kind != JsonVal::JStr) {
                    aj << json_val_to_string(pv);
                } else {
                    aj << "\"" << json_escape(pval) << "\"";
                }
                pc = (pe == std::string::npos) ? inner.size() : (pe + param_close.size());
            }
            aj << "}";
            tc.arguments_json = aj.str();
            if (!tc.name.empty()) {
                out_calls.push_back(std::move(tc));
                any = true;
            }
            p = (ie == std::string::npos) ? block.size() : (ie + inv_close.size());
        }
        return any;
    };

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t s_fc = text.find(fc_open, pos);
        const size_t s_inv = text.find(inv_prefix, pos);
        if (s_fc == std::string::npos && s_inv == std::string::npos) {
            clean_text += text.substr(pos);
            break;
        }
        if (s_fc != std::string::npos && (s_inv == std::string::npos || s_fc <= s_inv)) {
            clean_text += text.substr(pos, s_fc - pos);
            const size_t body_s = s_fc + fc_open.size();
            const size_t e_fc = text.find(fc_close, body_s);
            const std::string blk = (e_fc == std::string::npos)
                ? text.substr(body_s)
                : text.substr(body_s, e_fc - body_s);
            if (!parse_invokes_in(blk)) {
                clean_text += (e_fc == std::string::npos)
                    ? text.substr(s_fc)
                    : text.substr(s_fc, (e_fc + fc_close.size()) - s_fc);
            }
            pos = (e_fc == std::string::npos) ? text.size() : (e_fc + fc_close.size());
        } else {
            clean_text += text.substr(pos, s_inv - pos);
            const size_t e_inv = text.find(inv_close, s_inv + inv_prefix.size());
            const size_t end_pos = (e_inv == std::string::npos) ? text.size() : (e_inv + inv_close.size());
            const std::string blk = text.substr(s_inv, end_pos - s_inv);
            if (!parse_invokes_in(blk)) {
                clean_text += blk;
            }
            pos = end_pos;
        }
    }
    clean_text = trim_ascii(clean_text);
    return !out_calls.empty();
}

inline std::string format_muse_chat_prompt(
    const std::vector<ChatMessage>& msgs,
    bool enable_thinking = true,
    const std::vector<std::string>& tools_json = {},
    bool preserve_thinking = true,
    std::string_view reasoning_effort = {})
{
    size_t est_bytes = 2560;
    for (const auto& tj : tools_json) est_bytes += tj.size() + 96;
    for (const auto& m : msgs) {
        est_bytes += m.content.size() + m.reasoning_content.size() + m.images.size() * 16 + 80;
        for (const auto& tc : m.tool_calls) {
            est_bytes += tc.name.size() + tc.arguments_json.size() + 128;
        }
    }

    std::string out;
    out.reserve(est_bytes);
    out.append("<|begin_of_text|>");

    std::string instructions;
    size_t rest_start = 0;

    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        const std::string escaped_sys = muse_detail::esc(msgs[0].content);
        instructions = muse_detail::replace_reasoning_effort_single_pass(escaped_sys);
        rest_start = 1;
    }

    std::string first_tool_name;
    std::string tool_defs_str;
    if (!tools_json.empty()) {
        tool_defs_str = trim_ascii(muse_detail::render_tool_defs_and_first_name(tools_json, first_tool_name));
    }

    out.append("<|start|>system<|message|>");
    out.append("You are an open source large language model trained by Meta Superintelligence Labs\n\n");
    out.append("Knowledge cutoff: 2026-02-28.");
    if (!instructions.empty()) {
        out.append("\n\n");
        out.append(instructions);
    }
    if (!tool_defs_str.empty()) {
        out.append("\n\n");
        out.append(tool_defs_str);
    }
    if (!muse_detail::contains_ascii_ci(instructions, "reasoning strength:")) {
        // Official reasoning_effort_map: {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
        out.append("\n\n");
        if (!enable_thinking || reasoning_effort == "off" || reasoning_effort == "none" || reasoning_effort == "low") {
            out.append("Reasoning strength: 8.");
        } else if (reasoning_effort == "medium") {
            out.append("Reasoning strength: 32.");
        } else if (reasoning_effort == "high") {
            out.append("Reasoning strength: 256.");
        } else {
            out.append("Reasoning strength: 512.");
        }
    }
    out.append("\n\n");
    out.append(trim_ascii(muse_detail::render_valid_recipients_from_first(!tools_json.empty(), first_tool_name)));
    out.append("<|eot|>");

    // Lazy O(1) tool_call_id -> tool name index for multi-turn agentic trajectories (eliminates O(N^2) scan!)
    bool tool_map_built = false;
    std::unordered_map<std::string_view, std::string_view> tool_id_to_name;

    for (size_t i = rest_start; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string& role = m.role;
        const char* end_token = (i + 1 < msgs.size() && msgs[i + 1].role == role) ? "<|eom|>" : "<|eot|>";

        auto emit_muse_esc = [](std::string& dst, std::string_view s) {
            muse_detail::append_escaped(dst, s);
        };
        if (role == "system" || role == "developer") {
            out.append("<|start|>");
            out.append(role);
            out.append("<|message|>");
            multimodal_detail::render_message_body(out, m, kMuseImagePlaceholder, emit_muse_esc);
            out.append("<|eot|>");
        } else if (role == "user") {
            out.append("<|start|>user<|message|>");
            multimodal_detail::render_message_body(out, m, kMuseImagePlaceholder, emit_muse_esc);
            out.append("<|eot|>");
        } else if (role == "tool") {
            std::string_view tname = m.tool_call_id;
            if (!m.tool_call_id.empty()) {
                if (msgs.size() > 8) {
                    if (!tool_map_built) {
                        for (const auto& prev : msgs) {
                            for (const auto& tc : prev.tool_calls) {
                                if (!tc.id.empty()) {
                                    tool_id_to_name[tc.id] = tc.name;
                                }
                            }
                        }
                        tool_map_built = true;
                    }
                    auto it = tool_id_to_name.find(m.tool_call_id);
                    if (it != tool_id_to_name.end()) tname = it->second;
                } else {
                    bool found = false;
                    for (size_t k = msgs.size(); k-- > 0 && !found; ) {
                        const auto& tcs = msgs[k].tool_calls;
                        for (size_t j = tcs.size(); j-- > 0; ) {
                            if (!tcs[j].id.empty() && tcs[j].id == m.tool_call_id) {
                                tname = tcs[j].name;
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (tname.empty()) tname = "tool";
            out.append("<|start|>tool ");
            muse_detail::append_escaped_header(out, tname);
            out.append("<|message|><tool_output name=\"");
            muse_detail::append_escaped_attr(out, tname);
            out.append("\">\n");
            multimodal_detail::render_message_body(out, m, kMuseImagePlaceholder, emit_muse_esc);
            out.append("\n</tool_output><|eot|>");
        } else if (role == "assistant") {
            const bool emit_reasoning = preserve_thinking && !is_ascii_ws_only(m.reasoning_content);
            if (emit_reasoning) {
                out.append("<|start|>assistant to=self<|message|>");
                muse_detail::append_escaped(out, m.reasoning_content);
                out.append("<|eom|>");
            }
            const std::string filtered_content = strip_thinking_blocks(m.content, /*empty_only=*/preserve_thinking);
            if (!m.tool_calls.empty()) {
                if (!filtered_content.empty()) {
                    out.append("<|start|>assistant to=commentary<|message|>");
                    muse_detail::append_escaped(out, filtered_content);
                    out.append("<|eom|>");
                }
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    out.append("<|start|>assistant to=");
                    muse_detail::append_escaped_header(out, tc.name);
                    out.append("<|message|>");
                    append_muse_tool_call_atem(out, tc);
                    out.append((ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>");
                }
            } else if (!filtered_content.empty() || !emit_reasoning) {
                out.append("<|start|>assistant to=user<|message|>");
                muse_detail::append_escaped(out, filtered_content);
                out.append("<|eot|>");
            }
        }
    }

    out.append("<|start|>assistant");
    return out;
}

class MuseResponseStreamSplitter final : public IResponseStreamSplitter {
public:
    explicit MuseResponseStreamSplitter(bool /*req_enable_thinking*/) {}

    bool push(
        const std::string& piece,
        const TextCb& on_thinking,
        const EndThinkCb& on_think_end,
        const TextCb& on_content) override
    {
        buf_ += piece;
        return drain(on_thinking, on_think_end, on_content);
    }

    bool finish(
        const TextCb& on_thinking,
        const TextCb& on_content,
        std::vector<ToolCallSpec>& out_calls) override
    {
        if (!buf_.empty()) {
            // Strip any trailing stop delimiter left in buffer
            strip_trailing_delims(buf_);
            if (state_ == State::IN_THINKING) {
                if (!buf_.empty()) (void)on_thinking(buf_);
            } else if (state_ == State::IN_CONTENT || state_ == State::RAW_PASSTHROUGH) {
                if (!buf_.empty()) (void)on_content(buf_);
            } else if (state_ == State::IN_TOOL) {
                tool_buf_ += buf_;
            } else if (state_ == State::SEEK_HEADER && !had_channel_) {
                if (!buf_.empty()) (void)on_content(buf_);
            }
            buf_.clear();
        }
        if (!tool_buf_.empty()) {
            flush_tool_buf(on_content);
        }
        out_calls = std::move(calls_);
        calls_.clear();
        return !out_calls.empty();
    }

private:
    enum class State {
        SEEK_HEADER,
        IN_THINKING,
        IN_CONTENT,
        IN_TOOL,
        RAW_PASSTHROUGH,
    };

    static constexpr const char* kEom = "<|eom|>";
    static constexpr const char* kEot = "<|eot|>";
    static constexpr const char* kStartAsst = "<|start|>assistant";
    static constexpr const char* kMsg = "<|message|>";
    static constexpr const char* kAtemFc = "<atem:function_calls>";
    static constexpr const char* kAtemInv = "<atem:invoke";

    State state_ = State::SEEK_HEADER;
    bool had_channel_ = false;
    std::string buf_;
    std::string tool_buf_;
    std::vector<ToolCallSpec> calls_;

    static void strip_trailing_delims(std::string& s) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const char* d : {kEot, kEom}) {
                const size_t dl = std::char_traits<char>::length(d);
                if (s.size() >= dl && s.compare(s.size() - dl, dl, d) == 0) {
                    s.erase(s.size() - dl);
                    changed = true;
                }
            }
        }
    }

    void flush_tool_buf(const TextCb& on_content) {
        std::string extra;
        std::vector<ToolCallSpec> parsed;
        if (parse_muse_tool_calls(tool_buf_, extra, parsed) && !parsed.empty()) {
            for (auto& tc : parsed) calls_.push_back(std::move(tc));
            if (!extra.empty()) (void)on_content(extra);
        } else if (!tool_buf_.empty()) {
            (void)on_content(tool_buf_);
        }
        tool_buf_.clear();
    }

    static size_t find_earliest_sep(const std::string& s, bool include_atem, bool& is_atem_out) {
        is_atem_out = false;
        size_t best = std::string::npos;
        for (const char* tag : {kEom, kEot, kStartAsst}) {
            const size_t p = s.find(tag);
            if (p != std::string::npos && p < best) best = p;
        }
        if (include_atem) {
            for (const char* tag : {kAtemFc, kAtemInv}) {
                const size_t p = s.find(tag);
                if (p != std::string::npos && p < best) {
                    best = p;
                    is_atem_out = true;
                }
            }
        }
        return best;
    }

    static size_t max_tail_keep(const std::string& s, bool include_atem) {
        size_t keep = 0;
        for (const char* tag : {kEom, kEot, kStartAsst}) {
            keep = (std::max)(keep, muse_detail::tail_prefix_len_local(s, tag));
        }
        if (include_atem) {
            for (const char* tag : {kAtemFc, kAtemInv}) {
                keep = (std::max)(keep, muse_detail::tail_prefix_len_local(s, tag));
            }
        }
        return keep;
    }

    bool drain(const TextCb& on_thinking, const EndThinkCb& on_think_end, const TextCb& on_content) {
        while (!buf_.empty()) {
            if (state_ == State::SEEK_HEADER) {
                size_t p = 0;
                // Advance past channel delimiters / whitespace / `<|start|>assistant`
                bool progressed = true;
                while (progressed && p < buf_.size()) {
                    progressed = false;
                    while (p < buf_.size() && (buf_[p] == ' ' || buf_[p] == '\t' || buf_[p] == '\r' || buf_[p] == '\n')) {
                        ++p;
                        progressed = true;
                    }
                    if (p + 7 <= buf_.size() && buf_.compare(p, 7, kEom) == 0) {
                        p += 7;
                        progressed = true;
                    } else if (p + 7 <= buf_.size() && buf_.compare(p, 7, kEot) == 0) {
                        p += 7;
                        progressed = true;
                    } else if (p + 18 <= buf_.size() && buf_.compare(p, 18, kStartAsst) == 0) {
                        p += 18;
                        progressed = true;
                    }
                }
                if (p == buf_.size()) {
                    if (had_channel_) buf_.clear();
                    return true; // Wait for channel header to arrive
                }
                const std::string_view rem(buf_.data() + p, buf_.size() - p);
                if (rem.size() >= 3 && rem.compare(0, 3, "to=") == 0) {
                    const size_t msg_pos = buf_.find(kMsg, p + 3);
                    if (msg_pos != std::string::npos) {
                        const std::string recipient = trim_ascii(buf_.substr(p + 3, msg_pos - (p + 3)));
                        buf_.erase(0, msg_pos + 11);
                        had_channel_ = true;
                        if (recipient == "self") {
                            state_ = State::IN_THINKING;
                        } else if (recipient == "user" || recipient == "commentary") {
                            state_ = State::IN_CONTENT;
                        } else {
                            state_ = State::IN_TOOL;
                            tool_buf_.clear();
                        }
                        continue;
                    }
                    // Still waiting for `<|message|>` unless recipient header clearly blew up / hit newline
                    const bool bad_hdr = (rem.size() > 160) || (rem.find('\n') != std::string_view::npos);
                    if (!bad_hdr) return true;
                } else if (muse_detail::is_prefix_of_tag(rem, kStartAsst) ||
                           muse_detail::is_prefix_of_tag(rem, "to=") ||
                           muse_detail::is_prefix_of_tag(rem, kEom) ||
                           muse_detail::is_prefix_of_tag(rem, kEot)) {
                    return true; // Wait for more bytes to complete delimiter/header
                }

                // Diverged from channel header!
                if (!had_channel_) {
                    state_ = State::RAW_PASSTHROUGH;
                    continue;
                }
                buf_.erase(0, p);
                if (buf_.rfind(kAtemFc, 0) == 0 || buf_.rfind(kAtemInv, 0) == 0) {
                    state_ = State::IN_TOOL;
                    tool_buf_.clear();
                } else {
                    state_ = State::IN_CONTENT;
                }
                continue;
            }

            if (state_ == State::IN_THINKING) {
                bool dummy = false;
                const size_t sep = find_earliest_sep(buf_, false, dummy);
                if (sep != std::string::npos) {
                    if (sep > 0 && !on_thinking(buf_.substr(0, sep))) return false;
                    if (!on_think_end()) return false;
                    buf_.erase(0, sep);
                    state_ = State::SEEK_HEADER;
                    continue;
                }
                const size_t keep = max_tail_keep(buf_, false);
                if (buf_.size() > keep) {
                    if (!on_thinking(buf_.substr(0, buf_.size() - keep))) return false;
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }

            if (state_ == State::IN_CONTENT) {
                bool is_atem = false;
                const size_t sep = find_earliest_sep(buf_, true, is_atem);
                if (sep != std::string::npos) {
                    if (sep > 0 && !on_content(buf_.substr(0, sep))) return false;
                    buf_.erase(0, sep);
                    state_ = is_atem ? State::IN_TOOL : State::SEEK_HEADER;
                    if (is_atem) tool_buf_.clear();
                    continue;
                }
                const size_t keep = max_tail_keep(buf_, true);
                if (buf_.size() > keep) {
                    if (!on_content(buf_.substr(0, buf_.size() - keep))) return false;
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }

            if (state_ == State::IN_TOOL) {
                bool dummy = false;
                const size_t sep = find_earliest_sep(buf_, false, dummy);
                if (sep != std::string::npos) {
                    tool_buf_ += buf_.substr(0, sep);
                    buf_.erase(0, sep);
                    flush_tool_buf(on_content);
                    state_ = State::SEEK_HEADER;
                    continue;
                }
                const size_t keep = max_tail_keep(buf_, false);
                if (buf_.size() > keep) {
                    tool_buf_.append(buf_, 0, buf_.size() - keep);
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }

            // RAW_PASSTHROUGH (untagged text, e.g. synthetic mini-model ASCII output)
            {
                bool is_atem = false;
                const size_t sep = find_earliest_sep(buf_, true, is_atem);
                if (sep != std::string::npos) {
                    if (sep > 0 && !on_content(buf_.substr(0, sep))) return false;
                    buf_.erase(0, sep);
                    if (is_atem) {
                        state_ = State::IN_TOOL;
                        tool_buf_.clear();
                    } else {
                        state_ = State::SEEK_HEADER;
                    }
                    continue;
                }
                const size_t keep = max_tail_keep(buf_, true);
                if (buf_.size() > keep) {
                    if (!on_content(buf_.substr(0, buf_.size() - keep))) return false;
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }
        }
        return true;
    }
};

class MuseChatTemplate final : public IChatTemplate {
public:
    MuseChatTemplate() {
        tags_.think_open = "to=self<|message|>";
        tags_.think_close = "<|eom|>";
        tags_.tool_open = "<atem:function_calls>";
        tags_.tool_close = "</atem:function_calls>";
        tags_.supports_thinking = true;
        tags_.answer_room_wrap_phrase = "";
    }

    const char* name() const noexcept override { return "muse"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }
    std::string_view image_placeholder_token() const noexcept override { return kMuseImagePlaceholder; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_muse_chat_prompt(msgs, enable_thinking, tools_json, /*preserve_thinking=*/true);
    }

    std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view reasoning_effort = {},
        bool preserve_thinking = true) const override
    {
        return format_muse_chat_prompt(msgs, enable_thinking, tools_json, preserve_thinking, reasoning_effort);
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        return parse_muse_tool_calls(text, clean_text, out_calls);
    }

    std::string format_tool_call(const ToolCallSpec& tc) const override {
        return format_muse_tool_call_atem(tc);
    }

    bool split_response(
        bool req_enable_thinking,
        const std::string& full,
        const std::string& /*finish_reason*/,
        SplitResponseResult& out) const override
    {
        out = SplitResponseResult{};
        MuseResponseStreamSplitter splitter(req_enable_thinking);
        auto on_think = [&](const std::string& s) -> bool { out.reasoning += s; return true; };
        auto on_end   = []() -> bool { return true; };
        auto on_cont  = [&](const std::string& s) -> bool { out.content += s; return true; };
        (void)splitter.push(full, on_think, on_end, on_cont);
        (void)splitter.finish(on_think, on_cont, out.tool_calls);
        return true;
    }

    std::unique_ptr<IResponseStreamSplitter> create_stream_splitter(bool req_enable_thinking) const override {
        return std::make_unique<MuseResponseStreamSplitter>(req_enable_thinking);
    }

private:
    ChatTemplateTags tags_;
};

inline std::string format_mistral_tool_call(const ToolCallSpec& tc) {
    std::string out;
    const std::string& args = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
    out.reserve(18 + tc.name.size() + args.size());
    out.append("[TOOL_CALLS]");
    out.append(tc.name);
    out.append("[ARGS]");
    out.append(args);
    return out;
}

inline bool parse_mistral_tool_calls(
    const std::string& text,
    std::string& clean_text,
    std::vector<ToolCallSpec>& out_calls)
{
    out_calls.clear();
    clean_text.clear();

    constexpr const char* kTcTag = "[TOOL_CALLS]";
    constexpr size_t kTcLen = 12;
    constexpr const char* kArgsTag = "[ARGS]";
    constexpr size_t kArgsLen = 6;
    constexpr const char* kCallIdTag = "[CALL_ID]";
    constexpr size_t kCallIdLen = 9;

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t tc_pos = text.find(kTcTag, pos);
        if (tc_pos == std::string::npos) {
            clean_text.append(text, pos, text.size() - pos);
            break;
        }
        clean_text.append(text, pos, tc_pos - pos);

        const size_t after_tc = tc_pos + kTcLen;
        const size_t args_pos = text.find(kArgsTag, after_tc);
        const size_t next_tc_before_args = text.find(kTcTag, after_tc);
        if (args_pos == std::string::npos ||
            (next_tc_before_args != std::string::npos && next_tc_before_args < args_pos)) {
            const size_t stop = (next_tc_before_args == std::string::npos) ? text.size() : next_tc_before_args;
            clean_text.append(text, tc_pos, stop - tc_pos);
            pos = stop;
            continue;
        }

        std::string name_seg = text.substr(after_tc, args_pos - after_tc);
        ToolCallSpec tc;
        const size_t cid_pos = name_seg.find(kCallIdTag);
        if (cid_pos != std::string::npos) {
            tc.name = trim_ascii(name_seg.substr(0, cid_pos));
            tc.id = trim_ascii(name_seg.substr(cid_pos + kCallIdLen));
        } else {
            tc.name = trim_ascii(name_seg);
        }

        size_t j = args_pos + kArgsLen;
        skip_ws(text, j);
        size_t j_end = j;
        JsonVal parsed_args;
        if (j < text.size() && parse_json_value(text, j_end, parsed_args, 0)) {
            tc.arguments_json = trim_ascii(text.substr(j, j_end - j));
            pos = j_end;
        } else {
            const size_t next_tc = text.find(kTcTag, j);
            const size_t end_raw = (next_tc == std::string::npos) ? text.size() : next_tc;
            tc.arguments_json = trim_ascii(text.substr(j, end_raw - j));
            if (tc.arguments_json.empty()) tc.arguments_json = "{}";
            pos = end_raw;
        }

        if (!tc.name.empty()) {
            out_calls.push_back(std::move(tc));
        } else {
            clean_text.append(text, tc_pos, pos - tc_pos);
        }
    }

    clean_text = trim_ascii(clean_text);
    return !out_calls.empty();
}

// Byte-identical to Mistral 5 Nano / Tekken official `chat_template.jinja`.
inline std::string format_mistral_chat_prompt(
    const std::vector<ChatMessage>& msgs,
    bool enable_thinking = true,
    const std::vector<std::string>& tools_json = {},
    bool preserve_thinking = true)
{
    std::string system_prompt;
    size_t est = 256;
    for (const auto& tj : tools_json) est += tj.size() + 16;
    for (const auto& m : msgs) {
        if (m.role == "system" || m.role == "developer") {
            system_prompt = m.content;
        }
        est += m.content.size() + m.reasoning_content.size() + m.images.size() * 8 + 48;
        for (const auto& tc : m.tool_calls) {
            est += tc.name.size() + tc.arguments_json.size() + 24;
        }
    }

    std::string out;
    out.reserve(est);
    out.append("<s>");

    if (!system_prompt.empty()) {
        out.append("[SYSTEM_PROMPT]");
        out.append(system_prompt);
        out.append("[/SYSTEM_PROMPT]");
    }

    if (!tools_json.empty()) {
        out.append("[AVAILABLE_TOOLS][");
        for (size_t i = 0; i < tools_json.size(); ++i) {
            if (i > 0) out.append(", ");
            JsonVal tv;
            if (parse_json_root_public(tools_json[i], tv)) {
                out.append(muse_detail::json_val_to_jinja_string(tv));
            } else {
                out.append(tools_json[i]);
            }
        }
        out.append("][/AVAILABLE_TOOLS]");
    }

    out.append("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
    out.append(enable_thinking ? "high" : "none");
    out.append("\"}[/MODEL_SETTINGS]");

    auto emit_mistral_esc = [](std::string& dst, std::string_view s) {
        multimodal_detail::append_escaped_mistral(dst, s);
    };
    for (const auto& m : msgs) {
        if (m.role == "system" || m.role == "developer") {
            continue;
        } else if (m.role == "user") {
            out.append("[INST]");
            multimodal_detail::render_message_body(out, m, kPixtralImagePlaceholder, emit_mistral_esc);
            out.append("[/INST]");
        } else if (m.role == "assistant") {
            if (preserve_thinking && !is_ascii_ws_only(m.reasoning_content)) {
                out.append("[THINK]");
                out.append(m.reasoning_content);
                out.append("[/THINK]");
            }
            const std::string filtered_content = strip_thinking_blocks(m.content, /*empty_only=*/preserve_thinking);
            out.append(filtered_content);
            for (const auto& tc : m.tool_calls) {
                out.append("[TOOL_CALLS]");
                out.append(tc.name);
                out.append("[ARGS]");
                out.append(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
            }
            out.append("</s>");
        } else if (m.role == "tool") {
            out.append("[TOOL_RESULTS]");
            multimodal_detail::render_message_body(out, m, kPixtralImagePlaceholder, emit_mistral_esc);
            out.append("[/TOOL_RESULTS]");
        }
    }

    return out;
}

class MistralResponseStreamSplitter final : public IResponseStreamSplitter {
public:
    explicit MistralResponseStreamSplitter(bool req_enable_thinking)
        : state_(req_enable_thinking ? State::SEEK_START : State::IN_CONTENT) {}

    bool push(
        const std::string& piece,
        const TextCb& on_thinking,
        const EndThinkCb& on_think_end,
        const TextCb& on_content) override
    {
        if (state_ == State::IN_TOOL) {
            tool_buf_ += piece;
            return true;
        }
        buf_ += piece;
        return drain(on_thinking, on_think_end, on_content);
    }

    bool finish(
        const TextCb& on_thinking,
        const TextCb& on_content,
        std::vector<ToolCallSpec>& out_calls) override
    {
        out_calls.clear();
        if (!buf_.empty()) {
            if (state_ == State::IN_THINKING) {
                (void)on_thinking(buf_);
            } else {
                (void)on_content(buf_);
            }
            buf_.clear();
        }
        if (!tool_buf_.empty()) {
            std::string clean;
            std::vector<ToolCallSpec> parsed;
            if (parse_mistral_tool_calls(tool_buf_, clean, parsed) && !parsed.empty()) {
                if (!clean.empty()) (void)on_content(clean);
                out_calls = std::move(parsed);
            } else {
                (void)on_content(tool_buf_);
            }
            tool_buf_.clear();
        }
        return !out_calls.empty();
    }

private:
    enum class State {
        SEEK_START,
        IN_THINKING,
        IN_CONTENT,
        IN_TOOL,
    };

    static constexpr const char* kThinkOpen = "[THINK]";
    static constexpr size_t kThinkOpenLen = 7;
    static constexpr const char* kThinkClose = "[/THINK]";
    static constexpr size_t kThinkCloseLen = 8;
    static constexpr const char* kToolOpen = "[TOOL_CALLS]";

    State state_ = State::IN_CONTENT;
    std::string buf_;
    std::string tool_buf_;

    bool drain(const TextCb& on_thinking, const EndThinkCb& on_think_end, const TextCb& on_content) {
        while (!buf_.empty()) {
            if (state_ == State::SEEK_START) {
                if (buf_.size() >= kThinkOpenLen) {
                    if (buf_.compare(0, kThinkOpenLen, kThinkOpen) == 0) {
                        buf_.erase(0, kThinkOpenLen);
                        state_ = State::IN_THINKING;
                    } else {
                        state_ = State::IN_CONTENT;
                    }
                    continue;
                }
                if (muse_detail::is_prefix_of_tag(buf_, kThinkOpen)) {
                    return true; // wait for more bytes to decide whether [THINK] opens
                }
                state_ = State::IN_CONTENT;
                continue;
            }

            if (state_ == State::IN_THINKING) {
                const size_t close_pos = buf_.find(kThinkClose);
                if (close_pos != std::string::npos) {
                    if (close_pos > 0 && !on_thinking(buf_.substr(0, close_pos))) return false;
                    if (!on_think_end()) return false;
                    buf_.erase(0, close_pos + kThinkCloseLen);
                    while (!buf_.empty() && (buf_[0] == '\r' || buf_[0] == '\n')) buf_.erase(0, 1);
                    state_ = State::IN_CONTENT;
                    continue;
                }
                const size_t keep = muse_detail::tail_prefix_len_local(buf_, kThinkClose);
                if (buf_.size() > keep) {
                    if (!on_thinking(buf_.substr(0, buf_.size() - keep))) return false;
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }

            // State::IN_CONTENT
            {
                const size_t tc_pos = buf_.find(kToolOpen);
                if (tc_pos != std::string::npos) {
                    if (tc_pos > 0 && !on_content(buf_.substr(0, tc_pos))) return false;
                    tool_buf_ = buf_.substr(tc_pos);
                    buf_.clear();
                    state_ = State::IN_TOOL;
                    return true;
                }
                const size_t keep = muse_detail::tail_prefix_len_local(buf_, kToolOpen);
                if (buf_.size() > keep) {
                    if (!on_content(buf_.substr(0, buf_.size() - keep))) return false;
                    buf_.erase(0, buf_.size() - keep);
                }
                return true;
            }
        }
        return true;
    }
};

class MistralChatTemplate final : public IChatTemplate {
public:
    MistralChatTemplate() {
        tags_.think_open = "[THINK]";
        tags_.think_close = "[/THINK]";
        tags_.tool_open = "[TOOL_CALLS]";
        tags_.tool_close = "";
        tags_.supports_thinking = true;
        tags_.answer_room_wrap_phrase =
            "\n\nI have thought about this long enough; time to give my answer.[/THINK]";
    }

    const char* name() const noexcept override { return "mistral_tekken"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }
    std::string_view image_placeholder_token() const noexcept override { return kPixtralImagePlaceholder; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_mistral_chat_prompt(msgs, enable_thinking, tools_json, /*preserve_thinking=*/true);
    }

    std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view /*reasoning_effort*/ = {},
        bool preserve_thinking = true) const override
    {
        return format_mistral_chat_prompt(msgs, enable_thinking, tools_json, preserve_thinking);
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        return parse_mistral_tool_calls(text, clean_text, out_calls);
    }

    std::string format_tool_call(const ToolCallSpec& tc) const override {
        return format_mistral_tool_call(tc);
    }

    bool split_response(
        bool req_enable_thinking,
        const std::string& full,
        const std::string& /*finish_reason*/,
        SplitResponseResult& out) const override
    {
        out = SplitResponseResult{};
        MistralResponseStreamSplitter splitter(req_enable_thinking);
        auto on_think = [&](const std::string& s) -> bool { out.reasoning += s; return true; };
        auto on_end   = []() -> bool { return true; };
        auto on_cont  = [&](const std::string& s) -> bool { out.content += s; return true; };
        (void)splitter.push(full, on_think, on_end, on_cont);
        (void)splitter.finish(on_think, on_cont, out.tool_calls);
        return true;
    }

    std::unique_ptr<IResponseStreamSplitter> create_stream_splitter(bool req_enable_thinking) const override {
        return std::make_unique<MistralResponseStreamSplitter>(req_enable_thinking);
    }

private:
    ChatTemplateTags tags_;
};

class Inkling2ChatTemplate final : public IChatTemplate {
public:
    Inkling2ChatTemplate() {
        tags_.think_open = "<|content_thinking|>";
        tags_.think_close = "<|end_message|>";
        tags_.tool_open = "<|content_invoke_tool_json|>";
        tags_.tool_close = "<|end_message|>";
        tags_.supports_thinking = true;
    }

    const char* name() const noexcept override { return "inkling2"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }
    std::string_view image_placeholder_token() const noexcept override { return "<|unused_200054|>"; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_prompt_with_options(msgs, enable_thinking, tools_json, {}, true);
    }

    std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view reasoning_effort = {},
        bool preserve_thinking = true) const override
    {
        std::string out;
        out.reserve(512);

        // Emit tool declarations if present
        auto append_escaped_inkling2 = [](std::string& dst, std::string_view src) {
            size_t pos = 0;
            const size_t n = src.size();
            while (pos < n) {
                const size_t hit = src.find("<|", pos);
                if (hit == std::string_view::npos) {
                    dst.append(src.data() + pos, n - pos);
                    break;
                }
                if (hit > pos) dst.append(src.data() + pos, hit - pos);
                dst.append("< |", 3);
                pos = hit + 2;
            }
        };
        auto append_json_escaped = [](std::string& dst, std::string_view src) {
            for (unsigned char ch : src) {
                if (ch == '"') dst += "\\\"";
                else if (ch == '\\') dst += "\\\\";
                else if (ch == '\n') dst += "\\n";
                else if (ch == '\r') dst += "\\r";
                else if (ch == '\t') dst += "\\t";
                else if (ch >= 0x20) dst.push_back(static_cast<char>(ch));
            }
        };

        if (!tools_json.empty()) {
            out += "<|message_system|>tool_declare<|content_xml|>[";
            for (size_t i = 0; i < tools_json.size(); ++i) {
                if (i > 0) out.push_back(',');
                append_escaped_inkling2(out, tools_json[i]);
            }
            out += "]<|end_message|>";
        }

        auto emit_effort = [&]() {
            std::string eff = "0.9";
            if (!enable_thinking) {
                eff = "0";
            } else if (!reasoning_effort.empty()) {
                if (reasoning_effort == "none") eff = "0";
                else if (reasoning_effort == "minimal") eff = "0.1";
                else if (reasoning_effort == "low") eff = "0.2";
                else if (reasoning_effort == "medium") eff = "0.7";
                else if (reasoning_effort == "high") eff = "0.9";
                else if (reasoning_effort == "xhigh" || reasoning_effort == "max") eff = "0.99";
                else {
                    // Allowlist numeric effort strings like "0.5" (reject control tokens / injection)
                    bool ok_num = !reasoning_effort.empty() && reasoning_effort.size() <= 8;
                    int dots = 0;
                    for (char c : reasoning_effort) {
                        if (c == '.') { if (++dots > 1) { ok_num = false; break; } }
                        else if (c < '0' || c > '9') { ok_num = false; break; }
                    }
                    if (ok_num) eff = std::string(reasoning_effort);
                }
            }
            out += "<|message_system|><|content_text|>Thinking effort level: ";
            out += eff;
            out += "<|end_message|>";
        };

        bool effort_emitted = false;
        for (const auto& m : msgs) {
            if (!effort_emitted && m.role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string rtok = "<|message_user|>";
            if (m.role == "system") rtok = "<|message_system|>";
            else if (m.role == "assistant") rtok = "<|message_model|>";
            else if (m.role == "tool") rtok = "<|message_tool|>";

            if (m.role == "assistant" && preserve_thinking && !m.reasoning_content.empty()) {
                out += rtok;
                out += "<|content_thinking|>";
                append_escaped_inkling2(out, m.reasoning_content);
                out += "<|end_message|>";
            }
            if (!m.content.empty() || !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
                out += rtok;
                out += "<|content_text|>";
                append_escaped_inkling2(out, m.content);
                out += "<|end_message|>";
            }
            if (m.role == "assistant" && !m.tool_calls.empty()) {
                for (const auto& tc : m.tool_calls) {
                    out += "<|message_model|>";
                    append_escaped_inkling2(out, tc.name);
                    out += "<|content_invoke_tool_json|>{\"name\":\"";
                    append_json_escaped(out, tc.name);
                    out += "\",\"args\":";
                    append_escaped_inkling2(out, tc.arguments_json.empty() ? "{}" : tc.arguments_json);
                    out += "}<|end_message|>";
                }
            }
            if (m.role == "assistant") {
                out += "<|content_model_end_sampling|>";
            }
        }
        if (!effort_emitted) {
            emit_effort();
        }
        out += "<|message_model|>";
        out += enable_thinking ? "<|content_thinking|>" : "<|content_text|>";
        return out;
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        out_calls.clear();
        const std::string_view inv_tag = "<|content_invoke_tool_json|>";
        const std::string_view end_tag = "<|end_message|>";
        const std::string_view mdl_tag = "<|message_model|>";
        if (text.find(inv_tag) == std::string::npos) {
            clean_text = text;
            return false;
        }
        clean_text.clear();
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t inv = text.find(inv_tag, pos);
            if (inv == std::string::npos) {
                clean_text.append(text, pos, std::string::npos);
                break;
            }
            // Optional `<|message_model|><name>` prefix right before invoke tag
            size_t prefix_start = inv;
            std::string fallback_name;
            const size_t mdl = text.rfind(mdl_tag, inv);
            if (mdl != std::string::npos && mdl >= pos && (inv - mdl) <= 160) {
                prefix_start = mdl;
                fallback_name = text.substr(mdl + mdl_tag.size(), inv - (mdl + mdl_tag.size()));
            }
            if (prefix_start > pos) {
                clean_text.append(text, pos, prefix_start - pos);
            }
            const size_t json_start = inv + inv_tag.size();
            const size_t end_p = text.find(end_tag, json_start);
            const size_t json_end = (end_p == std::string::npos) ? text.size() : end_p;
            const std::string payload = text.substr(json_start, json_end - json_start);

            ToolCallSpec tc;
            tc.name = fallback_name;
            tc.arguments_json = "{}";
            // Extract `"name":"..."` and `"args":{...}` if present
            const size_t nk = payload.find("\"name\"");
            if (nk != std::string::npos) {
                const size_t q1 = payload.find('"', payload.find(':', nk) + 1);
                if (q1 != std::string::npos) {
                    size_t q2 = q1 + 1;
                    while (q2 < payload.size() && payload[q2] != '"') {
                        if (payload[q2] == '\\' && q2 + 1 < payload.size()) ++q2;
                        ++q2;
                    }
                    if (q2 < payload.size()) tc.name = payload.substr(q1 + 1, q2 - q1 - 1);
                }
            }
            const size_t ak = payload.find("\"args\"");
            if (ak != std::string::npos) {
                size_t a_start = payload.find(':', ak);
                if (a_start != std::string::npos) {
                    ++a_start;
                    while (a_start < payload.size() && (payload[a_start] == ' ' || payload[a_start] == '\t')) ++a_start;
                    size_t a_end = payload.size();
                    while (a_end > a_start && (payload[a_end - 1] == '}' || payload[a_end - 1] == ' ' || payload[a_end - 1] == '\n')) {
                        if (payload[a_end - 1] == '}') { --a_end; break; }
                        --a_end;
                    }
                    if (a_end > a_start) tc.arguments_json = payload.substr(a_start, a_end - a_start);
                }
            }
            if (!tc.name.empty()) {
                out_calls.push_back(std::move(tc));
            }
            pos = (end_p == std::string::npos) ? text.size() : (end_p + end_tag.size());
        }
        return !out_calls.empty();
    }

    std::string format_tool_call(const ToolCallSpec& tc) const override {
        std::string esc_name;
        for (unsigned char ch : tc.name) {
            if (ch == '"') esc_name += "\\\"";
            else if (ch == '\\') esc_name += "\\\\";
            else if (ch >= 0x20) esc_name.push_back(static_cast<char>(ch));
        }
        return "<|message_model|>" + tc.name + "<|content_invoke_tool_json|>{\"name\":\"" +
               esc_name + "\",\"args\":" + (tc.arguments_json.empty() ? "{}" : tc.arguments_json) +
               "}<|end_message|>";
    }

    bool split_response(
        bool req_enable_thinking,
        const std::string& full,
        const std::string& /*finish_reason*/,
        SplitResponseResult& out) const override
    {
        out = SplitResponseResult{};
        const std::string_view txt_tag = "<|content_text|>";
        auto strip_special = [&](std::string s) {
            for (std::string_view tok : {
                "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>",
                "<|content_thinking|>", "<|message_system|>", "<|message_model|>",
                "<|message_user|>", "<|message_tool|>", "<|content_text|>", "<|end_message|>"
            }) {
                size_t p = 0;
                while ((p = s.find(tok, p)) != std::string::npos) s.erase(p, tok.size());
            }
            return s;
        };
        if (req_enable_thinking) {
            const size_t tpos = full.find(txt_tag);
            if (tpos != std::string::npos) {
                out.reasoning = strip_special(full.substr(0, tpos));
                out.content   = strip_special(full.substr(tpos + txt_tag.size()));
            } else {
                // Length-truncated mid-thinking: matches Inkling2StreamSplitter::finish()
                out.reasoning = strip_special(full);
            }
            return true;
        }
        out.content = strip_special(full);
        return true;
    }

    std::unique_ptr<IResponseStreamSplitter> create_stream_splitter(bool req_enable_thinking) const override {
        class Inkling2StreamSplitter final : public IResponseStreamSplitter {
        public:
            explicit Inkling2StreamSplitter(bool thinking) : in_think_(thinking) {}

            bool push(
                const std::string& piece,
                const std::function<bool(const std::string&)>& on_think,
                const std::function<bool()>& on_think_end,
                const std::function<bool(const std::string&)>& on_content) override
            {
                // Longest Inkling-2 control token is `<|content_model_end_sampling|>` (30 bytes).
                constexpr size_t kHoldbackBytes = 32;
                buf_ += piece;
                while (!buf_.empty()) {
                    if (in_think_) {
                        const size_t p = buf_.find("<|content_text|>");
                        if (p != std::string::npos) {
                            std::string chunk = buf_.substr(0, p);
                            strip_ctrl(chunk);
                            if (!chunk.empty() && !on_think(chunk)) return false;
                            buf_.erase(0, p + 16);
                            in_think_ = false;
                            if (!on_think_end()) return false;
                            continue;
                        }
                        if (buf_.size() > kHoldbackBytes) {
                            std::string emit = buf_.substr(0, buf_.size() - kHoldbackBytes);
                            buf_.erase(0, buf_.size() - kHoldbackBytes);
                            strip_ctrl(emit);
                            if (!emit.empty() && !on_think(emit)) return false;
                        }
                        break;
                    } else {
                        if (buf_.size() > kHoldbackBytes) {
                            std::string emit = buf_.substr(0, buf_.size() - kHoldbackBytes);
                            buf_.erase(0, buf_.size() - kHoldbackBytes);
                            strip_ctrl(emit);
                            if (!emit.empty() && !on_content(emit)) return false;
                        }
                        break;
                    }
                }
                return true;
            }

            bool finish(
                const std::function<bool(const std::string&)>& on_think,
                const std::function<bool(const std::string&)>& on_content,
                std::vector<ToolCallSpec>& out_calls) override
            {
                out_calls.clear();
                strip_ctrl(buf_);
                if (!buf_.empty()) {
                    if (in_think_) {
                        if (!on_think(buf_)) return false;
                    } else {
                        if (!on_content(buf_)) return false;
                    }
                }
                buf_.clear();
                return true;
            }

        private:
            static void strip_ctrl(std::string& s) {
                for (std::string_view tok : {
                    "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>",
                    "<|content_thinking|>", "<|message_system|>", "<|message_model|>",
                    "<|message_user|>", "<|message_tool|>", "<|content_text|>", "<|end_message|>"
                }) {
                    size_t p = 0;
                    while ((p = s.find(tok, p)) != std::string::npos) s.erase(p, tok.size());
                }
            }
            bool in_think_ = false;
            std::string buf_;
        };
        return std::make_unique<Inkling2StreamSplitter>(req_enable_thinking);
    }

private:
    ChatTemplateTags tags_;
};

class MiniMaxM2ChatTemplate final : public IChatTemplate {
public:
    MiniMaxM2ChatTemplate() {
        tags_.think_open  = "<think>";
        tags_.think_close = "</think>";
        tags_.tool_open   = "<minimax:tool_call>";
        tags_.tool_close  = "</minimax:tool_call>";
        tags_.supports_thinking = true;
    }

    const char* name() const noexcept override { return "minimax_m2"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }

    static void append_escaped_minimax(std::string& dst, std::string_view src) {
        size_t pos = 0;
        const size_t n = src.size();
        while (pos < n) {
            const size_t h1 = src.find("]~b]", pos);
            const size_t h2 = src.find("[e~[", pos);
            const size_t h3 = src.find("]~!b[", pos);
            size_t hit = std::string_view::npos;
            if (h1 != std::string_view::npos) hit = h1;
            if (h2 != std::string_view::npos && (hit == std::string_view::npos || h2 < hit)) hit = h2;
            if (h3 != std::string_view::npos && (hit == std::string_view::npos || h3 < hit)) hit = h3;
            if (hit == std::string_view::npos) {
                dst.append(src.data() + pos, n - pos);
                break;
            }
            if (hit > pos) dst.append(src.data() + pos, hit - pos);
            if (hit == h1) {
                dst.append("] ~b]", 5);
                pos = hit + 4;
            } else if (hit == h2) {
                dst.append("[ e~[", 5);
                pos = hit + 4;
            } else {
                dst.append("] ~!b[", 6);
                pos = hit + 5;
            }
        }
    }

    static std::string xml_escape_attr(std::string_view s) {
        std::string esc;
        esc.reserve(s.size());
        for (char c : s) {
            if (c == '&') esc += "&amp;";
            else if (c == '"') esc += "&quot;";
            else if (c == '<') esc += "&lt;";
            else if (c == '>') esc += "&gt;";
            else esc.push_back(c);
        }
        std::string out;
        append_escaped_minimax(out, esc);
        return out;
    }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_prompt_impl(msgs, enable_thinking, tools_json, /*preserve_thinking=*/true);
    }

    std::string format_prompt_with_options(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {},
        std::string_view /*reasoning_effort*/ = {},
        bool preserve_thinking = true) const override
    {
        return format_prompt_impl(msgs, enable_thinking, tools_json, preserve_thinking);
    }

    std::string format_prompt_impl(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking,
        const std::vector<std::string>& tools_json,
        bool preserve_thinking) const
    {
        std::string out;
        out.reserve(512 + msgs.size() * 128);
        out += "]~!b["; // MiniMax-M2 BOS marker (token 200034)
        bool tools_injected = tools_json.empty();
        auto emit_tools_block = [&]() {
            if (tools_injected) return;
            out += "\n\n# Tools\nYou may call one or more tools to assist with the user query.\n"
                   "Here are the tools available in JSONSchema format:\n\n<tools>\n";
            for (const auto& tj : tools_json) {
                out += "<tool>";
                append_escaped_minimax(out, tj);
                out += "</tool>\n";
            }
            out += "</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n"
                   "<minimax:tool_call>\n<invoke name=\"tool-name-1\">\n"
                   "<parameter name=\"param-key-1\">param-value-1</parameter>\n"
                   "</invoke>\n</minimax:tool_call>";
            tools_injected = true;
        };
        for (size_t idx = 0; idx < msgs.size(); ++idx) {
            const auto& m = msgs[idx];
            if (m.role == "system") {
                out += "]~b]system\n";
                append_escaped_minimax(out, m.content);
                emit_tools_block();
                out += "[e~[\n";
            } else if (m.role == "user") {
                if (!tools_injected) {
                    out += "]~b]system\n";
                    emit_tools_block();
                    out += "[e~[\n";
                }
                out += "]~b]user\n";
                append_escaped_minimax(out, m.content);
                out += "[e~[\n";
            } else if (m.role == "tool") {
                if (idx == 0 || msgs[idx - 1].role != "tool") {
                    out += "]~b]tool";
                }
                out += "\n<response>";
                append_escaped_minimax(out, m.content);
                out += "</response>";
                if (idx + 1 >= msgs.size() || msgs[idx + 1].role != "tool") {
                    out += "[e~[\n";
                }
            } else if (m.role == "assistant") {
                out += "]~b]ai\n";
                const bool emit_r = preserve_thinking && !m.reasoning_content.empty();
                if (emit_r) {
                    out += "<think>\n";
                    append_escaped_minimax(out, m.reasoning_content);
                    out += "\n</think>\n\n";
                }
                // Strip inline <think> blocks if reasoning_content was already emitted or !preserve_thinking
                const std::string body = (emit_r || !preserve_thinking)
                    ? strip_thinking_blocks(m.content, /*empty_only=*/false)
                    : strip_thinking_blocks(m.content, /*empty_only=*/true);
                append_escaped_minimax(out, body);
                if (!m.tool_calls.empty()) {
                    if (!body.empty() && body.back() != '\n') out += "\n";
                    for (const auto& tc : m.tool_calls) {
                        out += format_tool_call(tc);
                        out += "\n";
                    }
                }
                out += "[e~[\n";
            } else {
                out += "]~b]user\n";
                append_escaped_minimax(out, m.content);
                out += "[e~[\n";
            }
        }
        if (!tools_injected) {
            out += "]~b]system\n";
            emit_tools_block();
            out += "[e~[\n";
        }
        out += "]~b]ai\n";
        if (enable_thinking) {
            out += "<think>\n";
        } else {
            out += "<think>\n\n</think>\n";
        }
        return out;
    }

    std::string format_tool_call(const ToolCallSpec& tc) const override {
        std::string out = "<minimax:tool_call>\n<invoke name=\"" + xml_escape_attr(tc.name) + "\">\n";
        JsonVal args_v;
        if (!tc.arguments_json.empty() && parse_json_root_public(tc.arguments_json, args_v) &&
            args_v.kind == JsonVal::JObj) {
            for (const auto& kv : args_v.obj) {
                out += "<parameter name=\"" + xml_escape_attr(kv.first) + "\">";
                const std::string val_s = (kv.second.kind == JsonVal::JStr) ? kv.second.str : json_val_to_string(kv.second);
                append_escaped_minimax(out, val_s);
                out += "</parameter>\n";
            }
        }
        out += "</invoke>\n</minimax:tool_call>";
        return out;
    }

    bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const override
    {
        out_calls.clear();
        const std::string_view open_tag  = "<minimax:tool_call>";
        const std::string_view close_tag = "</minimax:tool_call>";
        if (text.find(open_tag) == std::string::npos) {
            clean_text = text;
            return false;
        }
        clean_text.clear();
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t op = text.find(open_tag, pos);
            if (op == std::string::npos) {
                clean_text.append(text, pos, std::string::npos);
                break;
            }
            if (op > pos) clean_text.append(text, pos, op - pos);
            const size_t body_start = op + open_tag.size();
            const size_t cl = text.find(close_tag, body_start);
            const size_t body_end = (cl == std::string::npos) ? text.size() : cl;
            const std::string block = text.substr(body_start, body_end - body_start);

            size_t ip = 0;
            while (true) {
                const size_t inv_s = block.find("<invoke name=\"", ip);
                if (inv_s == std::string::npos) break;
                const size_t n_s = inv_s + 14;
                const size_t n_e = block.find("\">", n_s);
                if (n_e == std::string::npos) break;
                const size_t inv_e = block.find("</invoke>", n_e + 2);
                const size_t seg_e = (inv_e == std::string::npos) ? block.size() : inv_e;
                ToolCallSpec tc;
                tc.name = block.substr(n_s, n_e - n_s);
                const std::string seg = block.substr(n_e + 2, seg_e - (n_e + 2));

                std::string args = "{";
                bool first_p = true;
                size_t pp = 0;
                while (true) {
                    const size_t ps = seg.find("<parameter name=\"", pp);
                    if (ps == std::string::npos) break;
                    const size_t pn_s = ps + 17;
                    const size_t pn_e = seg.find("\">", pn_s);
                    if (pn_e == std::string::npos) break;
                    const size_t pv_s = pn_e + 2;
                    const size_t pv_e = seg.find("</parameter>", pv_s);
                    if (pv_e == std::string::npos) break;
                    const std::string pname = seg.substr(pn_s, pn_e - pn_s);
                    const std::string pval  = seg.substr(pv_s, pv_e - pv_s);
                    if (!first_p) args += ",";
                    first_p = false;
                    args += "\"" + json_escape(pname) + "\":";
                    const std::string pval_t = trim_ascii(pval);
                    JsonVal parsed_v;
                    if (!pval_t.empty() && parse_json_root_public(pval_t, parsed_v)) {
                        args += json_val_to_string(parsed_v);
                    } else {
                        args += "\"" + json_escape(pval) + "\"";
                    }
                    pp = pv_e + 12;
                }
                args += "}";
                tc.arguments_json = std::move(args);
                if (!tc.name.empty()) out_calls.push_back(std::move(tc));
                ip = (inv_e == std::string::npos) ? block.size() : (inv_e + 9);
            }
            pos = (cl == std::string::npos) ? text.size() : (cl + close_tag.size());
        }
        clean_text = trim_ascii(clean_text);
        return !out_calls.empty();
    }

    bool split_response(
        bool req_enable_thinking,
        const std::string& full,
        const std::string& /*finish_reason*/,
        SplitResponseResult& out) const override
    {
        out = SplitResponseResult{};
        auto strip_eos = [](std::string s) {
            size_t p = 0;
            while ((p = s.find("[e~[", p)) != std::string::npos) s.erase(p, 4);
            return s;
        };
        const std::string cleaned = strip_eos(full);
        out.content = trim_ascii(cleaned);
        if (req_enable_thinking) {
            out.content.clear();
            const size_t close_p = cleaned.find("</think>");
            if (close_p != std::string::npos) {
                std::string r = cleaned.substr(0, close_p);
                if (r.rfind("<think>", 0) == 0) r.erase(0, 7);
                out.reasoning = trim_ascii(r);
                out.content   = trim_ascii(cleaned.substr(close_p + 8));
            } else {
                std::string r = cleaned;
                if (r.rfind("<think>", 0) == 0) r.erase(0, 7);
                out.reasoning = trim_ascii(r);
            }
        }
        if (!out.content.empty()) {
            std::string clean_body;
            std::vector<ToolCallSpec> parsed_calls;
            if (parse_tool_calls(out.content, clean_body, parsed_calls)) {
                out.content    = std::move(clean_body);
                out.tool_calls = std::move(parsed_calls);
            }
        }
        return true;
    }

    std::unique_ptr<IResponseStreamSplitter> create_stream_splitter(bool req_enable_thinking) const override {
        class MiniMaxStreamSplitter final : public IResponseStreamSplitter {
        public:
            explicit MiniMaxStreamSplitter(const MiniMaxM2ChatTemplate* tmpl, bool thinking)
                : tmpl_(tmpl), in_think_(thinking) {}

            bool push(
                const std::string& piece,
                const std::function<bool(const std::string&)>& on_think,
                const std::function<bool()>& on_think_end,
                const std::function<bool(const std::string&)>& on_content) override
            {
                if (in_tool_) {
                    tool_buf_ += piece;
                    return true;
                }
                buf_ += piece;
                strip_ctrl(buf_);
                while (!buf_.empty()) {
                    if (in_think_) {
                        if (!saw_think_body_) {
                            if (buf_.rfind("<think>", 0) == 0) {
                                buf_.erase(0, 7);
                                saw_think_body_ = true;
                                continue;
                            }
                            if (buf_.size() < 7 && std::string_view("<think>").starts_with(buf_)) {
                                break;
                            }
                            saw_think_body_ = true;
                        }
                        const size_t p = buf_.find("</think>");
                        if (p != std::string::npos) {
                            std::string chunk = buf_.substr(0, p);
                            if (!chunk.empty() && !on_think(chunk)) return false;
                            buf_.erase(0, p + 8);
                            while (!buf_.empty() && (buf_.front() == '\n' || buf_.front() == '\r')) buf_.erase(0, 1);
                            in_think_ = false;
                            if (!on_think_end()) return false;
                            continue;
                        }
                        const size_t hold = std::max(tail_prefix_len(buf_, "</think>"), tail_prefix_len(buf_, "[e~["));
                        if (buf_.size() > hold) {
                            std::string emit = buf_.substr(0, buf_.size() - hold);
                            buf_.erase(0, buf_.size() - hold);
                            if (!emit.empty() && !on_think(emit)) return false;
                        }
                        break;
                    } else {
                        const size_t tp = buf_.find("<minimax:tool_call>");
                        if (tp != std::string::npos) {
                            std::string before = buf_.substr(0, tp);
                            if (!before.empty() && !on_content(before)) return false;
                            tool_buf_ = buf_.substr(tp);
                            buf_.clear();
                            in_tool_ = true;
                            break;
                        }
                        const size_t hold = std::max(tail_prefix_len(buf_, "<minimax:tool_call>"), tail_prefix_len(buf_, "[e~["));
                        if (buf_.size() > hold) {
                            std::string emit = buf_.substr(0, buf_.size() - hold);
                            buf_.erase(0, buf_.size() - hold);
                            if (!emit.empty() && !on_content(emit)) return false;
                        }
                        break;
                    }
                }
                return true;
            }

            bool finish(
                const std::function<bool(const std::string&)>& on_think,
                const std::function<bool(const std::string&)>& on_content,
                std::vector<ToolCallSpec>& out_calls) override
            {
                out_calls.clear();
                strip_ctrl(buf_);
                if (!buf_.empty()) {
                    if (in_think_) {
                        if (!on_think(buf_)) return false;
                    } else {
                        if (!on_content(buf_)) return false;
                    }
                }
                buf_.clear();
                if (in_tool_ && !tool_buf_.empty()) {
                    strip_ctrl(tool_buf_);
                    std::string clean_tail;
                    if (tmpl_->parse_tool_calls(tool_buf_, clean_tail, out_calls)) {
                        if (!clean_tail.empty() && !on_content(clean_tail)) return false;
                    } else if (!tool_buf_.empty()) {
                        if (!on_content(tool_buf_)) return false;
                    }
                    tool_buf_.clear();
                }
                return true;
            }

        private:
            static size_t tail_prefix_len(std::string_view s, std::string_view tag) noexcept {
                const size_t max_k = std::min(s.size(), tag.size() - 1);
                for (size_t k = max_k; k > 0; --k) {
                    if (s.compare(s.size() - k, k, tag.data(), k) == 0) return k;
                }
                return 0;
            }
            static void strip_ctrl(std::string& s) {
                size_t p = 0;
                while ((p = s.find("[e~[", p)) != std::string::npos) s.erase(p, 4);
            }
            const MiniMaxM2ChatTemplate* tmpl_ = nullptr;
            bool in_think_ = false;
            bool saw_think_body_ = false;
            bool in_tool_ = false;
            std::string buf_;
            std::string tool_buf_;
        };
        return std::make_unique<MiniMaxStreamSplitter>(this, req_enable_thinking);
    }

private:
    ChatTemplateTags tags_;
};

inline std::shared_ptr<const IChatTemplate> create_chat_template(const std::string& name) {
    if (name.empty() || name == "qwen4") {
        return std::make_shared<Qwen4ChatTemplate>();
    }
    if (name == "qwen4_flash_next") {
        return std::make_shared<Qwen4ChatTemplate>("xhigh");
    }
    if (name == "muse") {
        return std::make_shared<MuseChatTemplate>();
    }
    if (name == "mistral_tekken" || name == "nemochonk") {
        return std::make_shared<MistralChatTemplate>();
    }
    if (name == "inkling2" || name == "inkling2_loop") {
        return std::make_shared<Inkling2ChatTemplate>();
    }
    if (name == "minimax_m2" || name == "minimax-m2" || name == "minimax" || name == "minimax_m2_7" || name == "minimax-m2.7") {
        return std::make_shared<MiniMaxM2ChatTemplate>();
    }
    if (name == "plain") {
        return std::make_shared<PlainChatTemplate>();
    }
    throw std::invalid_argument("Unknown chat_template: '" + name + "'");
}

} // namespace optc
