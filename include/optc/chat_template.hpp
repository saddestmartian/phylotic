#pragma once
// Track 3 Phase 0 (PR #12b) — Model-Agnostic Chat Template Interface (`chat_template.hpp`)
// Pure C++20, zero CUDA & zero socket dependencies.
// Encapsulates chat prompt formatting, thinking/tool tag metadata, and tool-call XML/JSON parsing
// behind `IChatTemplate`, with `Qwen4ChatTemplate` (100% bit-identical to legacy helpers) and
// `PlainChatTemplate` (non-thinking, empty-tag reference implementation).

#include "json_mini.hpp"

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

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
};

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

inline std::string format_qwen4_chat_prompt(
    const std::vector<ChatMessage>& msgs,
    bool enable_thinking = true,
    const std::vector<std::string>& tools_json = {})
{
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
    if (!tools_json.empty()) {
        p += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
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
        p += "<|im_start|>system\n" + merged_sys + "<|im_end|>\n";
    }

    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "tool") {
            if (i == start_idx || msgs[i - 1].role != "tool") {
                p += "<|im_start|>user";
            }
            p += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") {
                p += "<|im_end|>\n";
            }
        } else if (m.role == "assistant") {
            p += "<|im_start|>assistant\n";
            if (!m.reasoning_content.empty()) {
                p += "<think>\n" + trim_ascii(m.reasoning_content) + "\n</think>\n\n";
            }
            std::string body = trim_ascii(m.content);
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
            p += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }

    if (enable_thinking) {
        p += "<|im_start|>assistant\n<think>\n";
    } else {
        p += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return p;
}

class IChatTemplate {
public:
    virtual ~IChatTemplate() = default;

    virtual const char* name() const noexcept = 0;
    virtual const ChatTemplateTags& tags() const noexcept = 0;

    virtual std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const = 0;

    virtual bool parse_tool_calls(
        const std::string& text,
        std::string& clean_text,
        std::vector<ToolCallSpec>& out_calls) const = 0;

    virtual std::string format_tool_call(const ToolCallSpec& tc) const = 0;
};

class Qwen4ChatTemplate final : public IChatTemplate {
public:
    Qwen4ChatTemplate() {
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

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_qwen4_chat_prompt(msgs, enable_thinking, tools_json);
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
};

class PlainChatTemplate final : public IChatTemplate {
public:
    PlainChatTemplate() {
        tags_.supports_thinking = false;
    }

    const char* name() const noexcept override { return "plain"; }
    const ChatTemplateTags& tags() const noexcept override { return tags_; }

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool /*enable_thinking*/ = false,
        const std::vector<std::string>& /*tools_json*/ = {}) const override
    {
        std::string out;
        for (const auto& m : msgs) {
            const std::string role = (m.role == "developer") ? "system" : m.role;
            out += role + ": " + m.content + "\n";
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

inline std::shared_ptr<const IChatTemplate> create_chat_template(const std::string& name) {
    if (name.empty() || name == "qwen4") {
        return std::make_shared<Qwen4ChatTemplate>();
    }
    if (name == "plain") {
        return std::make_shared<PlainChatTemplate>();
    }
    throw std::invalid_argument("Unknown chat_template: '" + name + "'");
}

} // namespace optc
