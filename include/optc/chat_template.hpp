#pragma once
// Track 3 Phase 0 (PR #12b) — Model-Agnostic Chat Template Interface (`chat_template.hpp`)
// Pure C++20, zero CUDA & zero socket dependencies.
// Encapsulates chat prompt formatting, thinking/tool tag metadata, and tool-call XML/JSON parsing
// behind `IChatTemplate`, with `Qwen4ChatTemplate` (100% bit-identical to legacy helpers) and
// `PlainChatTemplate` (non-thinking, empty-tag reference implementation).

#include "json_mini.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <set>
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

    virtual std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const = 0;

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

namespace muse_detail {

inline void replace_all_inplace(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline std::string esc(std::string s) {
    replace_all_inplace(s, "<|", "< |");
    replace_all_inplace(s, "<image>", "< image>");
    replace_all_inplace(s, "<video>", "< video>");
    return s;
}

inline std::string esc_header(std::string s) {
    s = esc(std::move(s));
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

inline std::string esc_attr(std::string s) {
    s = esc_header(std::move(s));
    replace_all_inplace(s, "&", "&amp;");
    replace_all_inplace(s, "\"", "&quot;");
    replace_all_inplace(s, "'", "&#39;");
    replace_all_inplace(s, "<", "&lt;");
    replace_all_inplace(s, ">", "&gt;");
    return s;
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

inline std::string render_fn_line(const std::string& name, const JsonVal& fn) {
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
    return "\n{\"name\": " + esc("\"" + json_escape(name) + "\"") +
           ", \"description\": " + esc("\"" + json_escape(desc) + "\"") +
           ", \"parameters\": " + esc(p_str) + "}";
}

inline std::string render_tool_defs(const std::vector<std::string>& tools_json) {
    std::string out =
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
        "Here are the functions available in JSONSchema format:\n";

    std::string td_meta;
    std::string td_fns;
    bool td_loose = false;

    for (const auto& tj : tools_json) {
        JsonVal tv;
        if (!parse_json_root_public(tj, tv) || tv.kind != JsonVal::JObj) continue;
        const JsonVal* fn = tv.get("function");
        const JsonVal& fobj = (fn && fn->kind == JsonVal::JObj) ? *fn : tv;
        const JsonVal* nm = fobj.get("name");
        if (!nm || nm->kind != JsonVal::JStr) continue;
        if (!td_loose) {
            td_meta += "\n{\"name\": \"\", \"description\": \"\"}";
            td_loose = true;
        }
        td_fns += render_fn_line(nm->str, fobj);
    }

    out += "// Tool metadata" + td_meta + "\n// Function schemas" + td_fns + "\n\n"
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
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

inline std::string render_valid_recipients(const std::vector<std::string>& tools_json) {
    std::vector<std::string> recipients;
    std::string out = "Use the appropriate recipient for each message:\n\n";
    recipients.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recipients.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (!tools_json.empty()) {
        std::set<std::string> rt_names;
        bool has_first = false;
        for (const auto& tj : tools_json) {
            JsonVal tv;
            if (!parse_json_root_public(tj, tv) || tv.kind != JsonVal::JObj) continue;
            const JsonVal* fn = tv.get("function");
            const JsonVal& fobj = (fn && fn->kind == JsonVal::JObj) ? *fn : tv;
            const JsonVal* nm = fobj.get("name");
            if (!nm || nm->kind != JsonVal::JStr || nm->str.empty()) continue;
            if (!has_first) {
                rt_names.insert("[func_name] (e.g., " + nm->str + ")");
                has_first = true;
            }
        }
        for (const auto& name : rt_names) {
            recipients.push_back("\"" + esc_header(name) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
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

inline std::string format_muse_tool_call_atem(const ToolCallSpec& tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + muse_detail::esc_attr(tc.name) + "\">\n";
    JsonVal args_v;
    if (!tc.arguments_json.empty() && parse_json_root_public(tc.arguments_json, args_v) &&
        args_v.kind == JsonVal::JObj) {
        for (const auto& kv : args_v.obj) {
            out += "<atem:parameter name=\"" + muse_detail::esc_attr(kv.first) + "\">";
            if (kv.second.kind == JsonVal::JBool) {
                out += kv.second.b ? "true" : "false";
            } else if (kv.second.kind == JsonVal::JNull) {
                out += "null";
            } else if (kv.second.kind == JsonVal::JObj || kv.second.kind == JsonVal::JArr) {
                out += muse_detail::esc(muse_detail::json_val_to_jinja_string(kv.second));
            } else if (kv.second.kind == JsonVal::JStr) {
                out += muse_detail::esc(kv.second.str);
            } else {
                out += muse_detail::esc(kv.second.str);
            }
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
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
    const std::vector<std::string>& tools_json = {})
{
    std::string out = "<|begin_of_text|>";
    std::string instructions;
    size_t rest_start = 0;

    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        instructions = muse_detail::esc(msgs[0].content);
        muse_detail::replace_all_inplace(instructions, "Reasoning effort", "Reasoning strength");
        muse_detail::replace_all_inplace(instructions, "Reasoning Effort", "Reasoning Strength");
        muse_detail::replace_all_inplace(instructions, "reasoning effort", "reasoning strength");
        muse_detail::replace_all_inplace(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        rest_start = 1;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (!tools_json.empty()) {
        sys_parts.push_back(trim_ascii(muse_detail::render_tool_defs(tools_json)));
    }
    std::string instr_lower = instructions;
    for (char& c : instr_lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (instr_lower.find("reasoning strength:") == std::string::npos) {
        // Official reasoning_effort_map: {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
        sys_parts.push_back(enable_thinking ? "Reasoning strength: 512." : "Reasoning strength: 8.");
    }
    sys_parts.push_back(trim_ascii(muse_detail::render_valid_recipients(tools_json)));

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    for (size_t i = rest_start; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string& role = m.role;
        const char* end_token = (i + 1 < msgs.size() && msgs[i + 1].role == role) ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + muse_detail::esc(m.content) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + muse_detail::esc(m.content) + "<|eot|>";
        } else if (role == "tool") {
            std::string tname = m.tool_call_id;
            if (!m.tool_call_id.empty()) {
                for (const auto& prev : msgs) {
                    for (const auto& tc : prev.tool_calls) {
                        if (!tc.id.empty() && tc.id == m.tool_call_id) {
                            tname = tc.name;
                        }
                    }
                }
            }
            if (tname.empty()) tname = "tool";
            out += "<|start|>tool " + muse_detail::esc_header(tname) + "<|message|><tool_output name=\"" +
                   muse_detail::esc_attr(tname) + "\">\n" + muse_detail::esc(m.content) + "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            if (!m.reasoning_content.empty()) {
                out += "<|start|>assistant to=self<|message|>" + muse_detail::esc(m.reasoning_content) + "<|eom|>";
            }
            const std::string body = muse_detail::esc(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    out += "<|start|>assistant to=" + muse_detail::esc_header(tc.name) + "<|message|>" +
                           format_muse_tool_call_atem(tc) +
                           ((ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>");
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
            }
        }
    }

    out += "<|start|>assistant";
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

    std::string format_prompt(
        const std::vector<ChatMessage>& msgs,
        bool enable_thinking = true,
        const std::vector<std::string>& tools_json = {}) const override
    {
        return format_muse_chat_prompt(msgs, enable_thinking, tools_json);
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

inline std::shared_ptr<const IChatTemplate> create_chat_template(const std::string& name) {
    if (name.empty() || name == "qwen4") {
        return std::make_shared<Qwen4ChatTemplate>();
    }
    if (name == "muse") {
        return std::make_shared<MuseChatTemplate>();
    }
    if (name == "plain") {
        return std::make_shared<PlainChatTemplate>();
    }
    throw std::invalid_argument("Unknown chat_template: '" + name + "'");
}

} // namespace optc
