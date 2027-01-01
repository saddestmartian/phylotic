#pragma once
// Track D5 Zero-Dependency Pure C++20 `TVD=0` JSON Schema / `response_format` FSM (`json_schema_fsm.hpp`)
//
// Features:
//   - Compiles OpenAI `response_format` (`json_object` and full practical `json_schema` subset):
//     `type` (single or union array), `properties`, `required`, `additionalProperties` (bool or schema),
//     `items`, `prefixItems`, `enum`, `const`, `anyOf`, `oneOf`, `$defs`/`definitions` + local `$ref`
//     (including recursive `$ref`s), `minItems`/`maxItems`, `minLength`/`maxLength`, `nullable`.
//   - Byte-exact RFC 8259 incremental pushdown automaton handling arbitrary BPE token boundaries,
//     multi-byte UTF-8 sequences, `\uXXXX` + surrogate pairs, and strict number/integer grammars.
//   - O(1) bounded LRU bitmask cache (default 256 states -> `< 1 us` hit latency) + first-byte
//     vocab-bucket pruning and fast-path unconstrained-string ASCII acceleration for 250K+ vocabs.
//   - Exact `snapshot()` / `restore()` / `clone()` for `TVD=0` speculative verification.
//   - Optional `allow_thinking_prefix(end_think_str)` for reasoning models (`<think>...</think>{...}`).

#include "json_mini.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace optc {

#ifndef OPTC_RESPONSE_FORMAT_SPEC_DEFINED
#define OPTC_RESPONSE_FORMAT_SPEC_DEFINED
enum class ResponseFormatKind : uint8_t { Text = 0, JsonObject = 1, JsonSchema = 2 };

struct ResponseFormatSpec {
    ResponseFormatKind kind = ResponseFormatKind::Text;
    std::string        schema_name;
    std::string        schema_json; // Raw JSON schema string when kind == JsonSchema
    bool               strict = true;
    bool active() const noexcept { return kind != ResponseFormatKind::Text; }
};
#endif

namespace json_fsm_detail {

inline constexpr uint8_t kTypeNull    = 1u << 0;
inline constexpr uint8_t kTypeBool    = 1u << 1;
inline constexpr uint8_t kTypeInteger = 1u << 2;
inline constexpr uint8_t kTypeNumber  = 1u << 3;
inline constexpr uint8_t kTypeString  = 1u << 4;
inline constexpr uint8_t kTypeArray   = 1u << 5;
inline constexpr uint8_t kTypeObject  = 1u << 6;
inline constexpr uint8_t kTypeAny     = kTypeNull | kTypeBool | kTypeNumber | kTypeString | kTypeArray | kTypeObject;

inline constexpr uint32_t kInvalidNodeId   = 0xFFFFFFFFu;
inline constexpr size_t   kMaxStackDepth   = 64u;
inline constexpr size_t   kMaxActiveThread = 64u;
inline constexpr size_t   kDefaultCacheCap = 1024u;

inline bool is_json_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_hex_digit(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline int hex_nibble(unsigned char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline bool decode_escaped_simple(unsigned char e, char& out) noexcept {
    switch (e) {
        case '"':  out = '"';  return true;
        case '\\': out = '\\'; return true;
        case '/':  out = '/';  return true;
        case 'b':  out = '\b'; return true;
        case 'f':  out = '\f'; return true;
        case 'n':  out = '\n'; return true;
        case 'r':  out = '\r'; return true;
        case 't':  out = '\t'; return true;
        default:   return false;
    }
}

struct SchemaProperty {
    std::string name;
    uint32_t    schema_id = kInvalidNodeId;
    bool        required  = false;
};

struct SchemaNumLiteral {
    double      val    = 0.0;
    bool        is_int = false;
    std::string canon;      // Canonical decimal string (e.g. "100", "1.5")
    std::string raw;        // Original JSON text from schema (e.g. "1e2")
    std::string sig_digits; // Significant non-zero decimal digits of |val| (e.g. "15" for 1.5, "1" for 1e2)
};

struct SchemaNode {
    uint8_t type_mask = kTypeAny;

    // Composition: anyOf / oneOf
    bool                  has_combinator = false;
    bool                  is_one_of      = false;
    std::vector<uint32_t> branches;

    // Enum / const constraints
    bool                          has_enum    = false;
    bool                          allow_true  = true;
    bool                          allow_false = true;
    bool                          has_str_enum = false;
    std::vector<std::string>      str_enum;
    bool                          has_num_enum = false;
    std::vector<SchemaNumLiteral> num_enum;
    // Complex object/array enum/const values compiled as sub-schemas
    std::vector<uint32_t>         complex_enum_nodes;

    // String constraints
    int32_t min_length = 0;
    int32_t max_length = -1; // < 0 means unbounded

    // Array constraints
    uint32_t              items_schema = kInvalidNodeId; // kInvalidNodeId -> any
    std::vector<uint32_t> prefix_items;
    bool                  allow_extra_items = true;
    int32_t               min_items = 0;
    int32_t               max_items = -1; // < 0 means unbounded

    // Object constraints
    std::vector<SchemaProperty> properties;
    uint64_t                    required_mask_lo = 0; // bit i for properties[i], i < 64
    std::vector<uint32_t>       required_indices_hi;  // indices >= 64
    bool                        additional_props_allowed = true;
    uint32_t                    additional_props_schema  = kInvalidNodeId; // kInvalidNodeId -> any
};

struct SchemaArena {
    std::vector<SchemaNode> nodes;
    uint32_t                root_id = 0;
    uint32_t                any_id  = 0;

    static std::string unescape_json_pointer_token(std::string_view tok) {
        std::string out;
        out.reserve(tok.size());
        for (size_t i = 0; i < tok.size(); ++i) {
            if (tok[i] == '~' && i + 1 < tok.size()) {
                if (tok[i + 1] == '1') { out.push_back('/'); ++i; continue; }
                if (tok[i + 1] == '0') { out.push_back('~'); ++i; continue; }
            }
            out.push_back(tok[i]);
        }
        return out;
    }

    static const JsonVal* resolve_json_pointer(const JsonVal& root, std::string_view ref) {
        if (ref.empty() || ref[0] != '#') return nullptr;
        if (ref == "#") return &root;
        if (ref.size() < 2 || ref[1] != '/') return nullptr;
        const JsonVal* cur = &root;
        size_t pos = 2;
        while (pos <= ref.size()) {
            size_t slash = ref.find('/', pos);
            const std::string_view raw_tok = (slash == std::string_view::npos)
                ? ref.substr(pos)
                : ref.substr(pos, slash - pos);
            const std::string key = unescape_json_pointer_token(raw_tok);
            if (cur->kind == JsonVal::JObj) {
                cur = cur->get(key.c_str());
                if (!cur) return nullptr;
            } else if (cur->kind == JsonVal::JArr) {
                if (key.empty() || (key.size() > 1 && key[0] == '0')) return nullptr;
                for (unsigned char ch : key) {
                    if (ch < '0' || ch > '9') return nullptr;
                }
                char* endp = nullptr;
                unsigned long idx = std::strtoul(key.c_str(), &endp, 10);
                if (!endp || *endp != '\0' || idx >= cur->arr.size()) return nullptr;
                cur = &cur->arr[static_cast<size_t>(idx)];
            } else {
                return nullptr;
            }
            if (slash == std::string_view::npos) break;
            pos = slash + 1;
        }
        return cur;
    }

    static uint8_t parse_type_name(const std::string& s) noexcept {
        if (s == "null")    return kTypeNull;
        if (s == "boolean") return kTypeBool;
        if (s == "integer") return kTypeInteger;
        if (s == "number")  return kTypeNumber;
        if (s == "string")  return kTypeString;
        if (s == "array")   return kTypeArray;
        if (s == "object")  return kTypeObject;
        return 0;
    }

    uint32_t alloc_node() {
        const uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        return id;
    }

    static SchemaNumLiteral make_num_literal(double v, const std::string& raw) {
        SchemaNumLiteral lit;
        lit.val = (v == 0.0) ? 0.0 : v; // normalize -0.0 -> 0.0
        lit.is_int = std::isfinite(lit.val) && (std::floor(lit.val) == lit.val);
        lit.raw = raw;
        char buf[64];
        if (lit.is_int && std::fabs(lit.val) <= 9007199254740992.0) {
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(lit.val));
            lit.canon = buf;
        } else {
            std::snprintf(buf, sizeof(buf), "%.17g", lit.val);
            lit.canon = buf;
        }
        // Extract significant digits of |val| for scientific/trailing-zero equivalence (e.g. 1.5 -> "15", 1e2 -> "1")
        if (lit.val == 0.0) {
            lit.sig_digits = "0";
        } else {
            char ebuf[64];
            std::snprintf(ebuf, sizeof(ebuf), "%.15e", std::fabs(lit.val));
            std::string digs;
            for (const char* p = ebuf; *p && *p != 'e' && *p != 'E'; ++p) {
                if (*p >= '0' && *p <= '9') digs.push_back(*p);
            }
            while (digs.size() > 1 && digs.back() == '0') digs.pop_back();
            lit.sig_digits = std::move(digs);
        }
        return lit;
    }

    static bool parse_nonneg_i32_kw(const JsonVal* v, int32_t& out, const char* name, std::string& err) {
        if (!v) return true;
        if (v->kind != JsonVal::JNum || !std::isfinite(v->num) ||
            v->num < 0.0 || v->num > static_cast<double>((std::numeric_limits<int32_t>::max)()) ||
            std::floor(v->num) != v->num) {
            err = std::string("JSON schema '") + name + "' must be a non-negative 32-bit integer";
            return false;
        }
        out = static_cast<int32_t>(v->num);
        return true;
    }

    // Compiles a literal JSON value (used for complex object/array entries in `const` / `enum`).
    uint32_t compile_literal_value(const JsonVal& lit) {
        const uint32_t id = alloc_node();
        SchemaNode node;
        node.has_enum = true;
        node.allow_true = false;
        node.allow_false = false;
        switch (lit.kind) {
            case JsonVal::JNull:
                node.type_mask = kTypeNull;
                break;
            case JsonVal::JBool:
                node.type_mask = kTypeBool;
                node.allow_true = lit.b;
                node.allow_false = !lit.b;
                break;
            case JsonVal::JNum: {
                SchemaNumLiteral nlit = make_num_literal(lit.num, lit.str);
                node.type_mask = nlit.is_int ? (kTypeInteger | kTypeNumber) : kTypeNumber;
                node.has_num_enum = true;
                node.num_enum.push_back(std::move(nlit));
                break;
            }
            case JsonVal::JStr:
                node.type_mask = kTypeString;
                node.has_str_enum = true;
                node.str_enum.push_back(lit.str);
                break;
            case JsonVal::JArr:
                node.type_mask = kTypeArray;
                node.min_items = static_cast<int32_t>(lit.arr.size());
                node.max_items = static_cast<int32_t>(lit.arr.size());
                node.allow_extra_items = false;
                node.prefix_items.reserve(lit.arr.size());
                for (const auto& elem : lit.arr) {
                    node.prefix_items.push_back(compile_literal_value(elem));
                }
                break;
            case JsonVal::JObj:
                node.type_mask = kTypeObject;
                node.additional_props_allowed = false;
                for (size_t i = 0; i < lit.obj.size(); ++i) {
                    SchemaProperty sp;
                    sp.name = lit.obj[i].first;
                    sp.schema_id = compile_literal_value(lit.obj[i].second);
                    sp.required = true;
                    if (i < 64u) node.required_mask_lo |= (uint64_t{1} << i);
                    else node.required_indices_hi.push_back(static_cast<uint32_t>(i));
                    node.properties.push_back(std::move(sp));
                }
                break;
        }
        nodes[id] = std::move(node);
        return id;
    }

    uint32_t compile_schema_val(
        const JsonVal& root,
        const JsonVal& v,
        std::unordered_map<std::string, uint32_t>& ref_memo,
        std::string& err,
        int depth)
    {
        if (depth > kMaxJsonDepth) {
            err = "JSON schema nesting exceeds maximum depth";
            return kInvalidNodeId;
        }
        if (v.kind == JsonVal::JBool) {
            if (v.b) return any_id;
            const uint32_t id = alloc_node();
            nodes[id].type_mask = 0; // unsatisfiable schema `false`
            return id;
        }
        if (v.kind != JsonVal::JObj) {
            err = "JSON schema node must be an object or boolean";
            return kInvalidNodeId;
        }

        // Local $ref resolution: follows chained aliases iteratively, rejects unguarded cycles (A -> A / A -> B -> A),
        // and memoizes guarded recursive types (e.g. Node -> properties.next -> Node).
        if (const JsonVal* ref_v = v.get("$ref")) {
            if (ref_v->kind != JsonVal::JStr || ref_v->str.empty()) {
                err = "$ref must be a non-empty string";
                return kInvalidNodeId;
            }
            bool any_nullable = false;
            if (const JsonVal* nul = v.get("nullable"); nul && nul->kind == JsonVal::JBool && nul->b) {
                any_nullable = true;
            }
            std::vector<std::string> chain_refs;
            std::unordered_set<std::string> chain_seen;
            std::string cur_ref = ref_v->str;
            const JsonVal* term_target = nullptr;
            uint32_t target_id = kInvalidNodeId;

            while (true) {
                if (!chain_seen.insert(cur_ref).second) {
                    err = "Cyclic unguarded $ref alias: " + cur_ref;
                    return kInvalidNodeId;
                }
                auto mit = ref_memo.find(cur_ref);
                if (mit != ref_memo.end()) {
                    target_id = mit->second;
                    break;
                }
                const JsonVal* resolved = resolve_json_pointer(root, cur_ref);
                if (!resolved) {
                    err = "Unresolved local $ref: " + cur_ref;
                    return kInvalidNodeId;
                }
                chain_refs.push_back(cur_ref);
                if (resolved->kind == JsonVal::JObj) {
                    if (const JsonVal* next_ref = resolved->get("$ref")) {
                        if (next_ref->kind != JsonVal::JStr || next_ref->str.empty()) {
                            err = "$ref must be a non-empty string";
                            return kInvalidNodeId;
                        }
                        if (const JsonVal* nul = resolved->get("nullable"); nul && nul->kind == JsonVal::JBool && nul->b) {
                            any_nullable = true;
                        }
                        cur_ref = next_ref->str;
                        if (static_cast<int>(chain_refs.size()) > kMaxJsonDepth) {
                            err = "JSON schema $ref chain exceeds maximum depth";
                            return kInvalidNodeId;
                        }
                        continue;
                    }
                }
                term_target = resolved;
                break;
            }

            if (target_id == kInvalidNodeId) {
                target_id = alloc_node();
                // Memoize terminal ref (and non-nullable chain aliases) BEFORE recursing so guarded recursion works!
                if (!chain_refs.empty()) {
                    ref_memo[chain_refs.back()] = target_id;
                    if (!any_nullable) {
                        for (const auto& cr : chain_refs) ref_memo[cr] = target_id;
                    }
                }
                if (!compile_schema_into(root, *term_target, target_id, ref_memo, err, depth + 1)) {
                    return kInvalidNodeId;
                }
            } else if (!any_nullable) {
                for (const auto& cr : chain_refs) ref_memo[cr] = target_id;
            }

            // Support `"nullable": true` alongside `$ref`
            if (any_nullable) {
                const uint32_t wrap_id = alloc_node();
                const uint32_t null_id = alloc_node();
                nodes[null_id].type_mask = kTypeNull;
                SchemaNode wrap;
                wrap.type_mask = kTypeAny;
                wrap.has_combinator = true;
                wrap.is_one_of = false;
                wrap.branches = {target_id, null_id};
                nodes[wrap_id] = std::move(wrap);
                return wrap_id;
            }
            return target_id;
        }

        const uint32_t id = alloc_node();
        if (!compile_schema_into(root, v, id, ref_memo, err, depth)) {
            return kInvalidNodeId;
        }
        return id;
    }

    bool compile_schema_into(
        const JsonVal& root,
        const JsonVal& v,
        uint32_t dst_id,
        std::unordered_map<std::string, uint32_t>& ref_memo,
        std::string& err,
        int depth)
    {
        if (depth > kMaxJsonDepth) {
            err = "JSON schema nesting exceeds maximum depth";
            return false;
        }
        if (v.kind == JsonVal::JBool) {
            SchemaNode node;
            node.type_mask = v.b ? kTypeAny : 0u;
            nodes[dst_id] = std::move(node);
            return true;
        }
        if (v.kind != JsonVal::JObj) {
            err = "JSON schema must be an object";
            return false;
        }

        SchemaNode node;
        const bool is_nullable = [&]() {
            const JsonVal* nv = v.get("nullable");
            return nv && nv->kind == JsonVal::JBool && nv->b;
        }();

        // 1. Handle `anyOf` / `oneOf`
        const JsonVal* any_of = v.get("anyOf");
        const JsonVal* one_of = v.get("oneOf");
        if (any_of || one_of) {
            const JsonVal* comb = one_of ? one_of : any_of;
            if (comb->kind != JsonVal::JArr || comb->arr.empty()) {
                err = one_of ? "oneOf must be a non-empty array" : "anyOf must be a non-empty array";
                return false;
            }
            node.has_combinator = true;
            node.is_one_of = (one_of != nullptr);
            node.type_mask = kTypeAny;
            node.branches.reserve(comb->arr.size() + (is_nullable ? 1u : 0u));
            for (const auto& br : comb->arr) {
                const uint32_t bid = compile_schema_val(root, br, ref_memo, err, depth + 1);
                if (bid == kInvalidNodeId) return false;
                node.branches.push_back(bid);
            }
            if (is_nullable) {
                const uint32_t null_id = alloc_node();
                nodes[null_id].type_mask = kTypeNull;
                node.branches.push_back(null_id);
            }
            nodes[dst_id] = std::move(node);
            return true;
        }

        // 2. Handle `const` / `enum`
        const JsonVal* const_v = v.get("const");
        const JsonVal* enum_v  = v.get("enum");
        if (const_v || enum_v) {
            std::vector<const JsonVal*> items;
            if (const_v) {
                items.push_back(const_v);
            } else {
                if (enum_v->kind != JsonVal::JArr || enum_v->arr.empty()) {
                    err = "enum must be a non-empty array";
                    return false;
                }
                for (const auto& el : enum_v->arr) items.push_back(&el);
            }
            node.has_enum = true;
            node.type_mask = 0;
            node.allow_true = false;
            node.allow_false = false;
            for (const JsonVal* item : items) {
                switch (item->kind) {
                    case JsonVal::JNull:
                        node.type_mask |= kTypeNull;
                        break;
                    case JsonVal::JBool:
                        node.type_mask |= kTypeBool;
                        if (item->b) node.allow_true = true;
                        else node.allow_false = true;
                        break;
                    case JsonVal::JNum: {
                        SchemaNumLiteral nlit = make_num_literal(item->num, item->str);
                        node.type_mask |= nlit.is_int ? (kTypeInteger | kTypeNumber) : kTypeNumber;
                        node.has_num_enum = true;
                        node.num_enum.push_back(std::move(nlit));
                        break;
                    }
                    case JsonVal::JStr:
                        node.type_mask |= kTypeString;
                        node.has_str_enum = true;
                        node.str_enum.push_back(item->str);
                        break;
                    case JsonVal::JArr:
                    case JsonVal::JObj:
                        node.complex_enum_nodes.push_back(compile_literal_value(*item));
                        break;
                }
            }
            if (is_nullable) node.type_mask |= kTypeNull;
            // If enum mixes primitives and complex objects/arrays, represent as anyOf combinator
            if (!node.complex_enum_nodes.empty()) {
                std::vector<uint32_t> branches = node.complex_enum_nodes;
                if (node.type_mask != 0) {
                    SchemaNode prim = node;
                    prim.complex_enum_nodes.clear();
                    const uint32_t prim_id = alloc_node();
                    nodes[prim_id] = std::move(prim);
                    branches.push_back(prim_id);
                }
                SchemaNode comb;
                comb.type_mask = kTypeAny;
                comb.has_combinator = true;
                comb.is_one_of = false;
                comb.branches = std::move(branches);
                nodes[dst_id] = std::move(comb);
                return true;
            }
            // If explicit `type` was also given alongside enum/const, intersect with `type`
            if (const JsonVal* tv = v.get("type")) {
                uint8_t explicit_mask = 0;
                if (tv->kind == JsonVal::JStr) {
                    explicit_mask = parse_type_name(tv->str);
                } else if (tv->kind == JsonVal::JArr) {
                    for (const auto& t : tv->arr) {
                        if (t.kind == JsonVal::JStr) explicit_mask |= parse_type_name(t.str);
                    }
                }
                if (is_nullable) explicit_mask |= kTypeNull;
                if (explicit_mask != 0) {
                    // Remember: `number` includes `integer`
                    if (explicit_mask & kTypeNumber) explicit_mask |= kTypeInteger;
                    node.type_mask &= explicit_mask;
                }
            }
            nodes[dst_id] = std::move(node);
            return true;
        }

        // 3. Parse `type` (or infer from structural keywords if omitted)
        const JsonVal* type_v = v.get("type");
        if (type_v) {
            node.type_mask = 0;
            if (type_v->kind == JsonVal::JStr) {
                const uint8_t m = parse_type_name(type_v->str);
                if (m == 0) {
                    err = "Unknown JSON schema type: " + type_v->str;
                    return false;
                }
                node.type_mask |= m;
            } else if (type_v->kind == JsonVal::JArr && !type_v->arr.empty()) {
                for (const auto& el : type_v->arr) {
                    if (el.kind != JsonVal::JStr) {
                        err = "type array entries must be strings";
                        return false;
                    }
                    const uint8_t m = parse_type_name(el.str);
                    if (m == 0) {
                        err = "Unknown JSON schema type: " + el.str;
                        return false;
                    }
                    node.type_mask |= m;
                }
            } else {
                err = "Invalid 'type' field in JSON schema";
                return false;
            }
        } else {
            // Infer type when structural keywords are present without explicit `type`
            const bool has_obj_kw = (v.get("properties") || v.get("required") || v.get("additionalProperties"));
            const bool has_arr_kw = (v.get("items") || v.get("prefixItems") || v.get("minItems") || v.get("maxItems"));
            const bool has_str_kw = (v.get("minLength") || v.get("maxLength"));
            if (has_obj_kw || has_arr_kw || has_str_kw) {
                node.type_mask = 0;
                if (has_obj_kw) node.type_mask |= kTypeObject;
                if (has_arr_kw) node.type_mask |= kTypeArray;
                if (has_str_kw) node.type_mask |= kTypeString;
            } else {
                node.type_mask = kTypeAny;
            }
        }
        if (is_nullable) {
            node.type_mask |= kTypeNull;
        }

        // 4. String keywords: minLength / maxLength
        if (!parse_nonneg_i32_kw(v.get("minLength"), node.min_length, "minLength", err)) return false;
        if (!parse_nonneg_i32_kw(v.get("maxLength"), node.max_length, "maxLength", err)) return false;
        if (node.max_length >= 0 && node.min_length > node.max_length) {
            err = "JSON schema minLength exceeds maxLength";
            return false;
        }

        // 5. Array keywords: items / prefixItems / minItems / maxItems
        if (!parse_nonneg_i32_kw(v.get("minItems"), node.min_items, "minItems", err)) return false;
        if (!parse_nonneg_i32_kw(v.get("maxItems"), node.max_items, "maxItems", err)) return false;
        if (node.max_items >= 0 && node.min_items > node.max_items) {
            err = "JSON schema minItems exceeds maxItems";
            return false;
        }
        if (const JsonVal* pi = v.get("prefixItems"); pi && pi->kind == JsonVal::JArr) {
            node.prefix_items.reserve(pi->arr.size());
            for (const auto& elem : pi->arr) {
                const uint32_t eid = compile_schema_val(root, elem, ref_memo, err, depth + 1);
                if (eid == kInvalidNodeId) return false;
                node.prefix_items.push_back(eid);
            }
        }
        if (const JsonVal* it_v = v.get("items")) {
            if (it_v->kind == JsonVal::JBool) {
                if (!it_v->b) {
                    node.allow_extra_items = false;
                } else {
                    node.items_schema = any_id;
                }
            } else if (it_v->kind == JsonVal::JObj) {
                const uint32_t iid = compile_schema_val(root, *it_v, ref_memo, err, depth + 1);
                if (iid == kInvalidNodeId) return false;
                node.items_schema = iid;
            } else if (it_v->kind == JsonVal::JArr) {
                // Draft-07 tuple validation
                node.prefix_items.reserve(it_v->arr.size());
                for (const auto& elem : it_v->arr) {
                    const uint32_t eid = compile_schema_val(root, elem, ref_memo, err, depth + 1);
                    if (eid == kInvalidNodeId) return false;
                    node.prefix_items.push_back(eid);
                }
            } else {
                err = "Invalid 'items' schema";
                return false;
            }
        }

        // 6. Object keywords: properties / required / additionalProperties
        if (const JsonVal* ap = v.get("additionalProperties")) {
            if (ap->kind == JsonVal::JBool) {
                node.additional_props_allowed = ap->b;
                node.additional_props_schema = any_id;
            } else if (ap->kind == JsonVal::JObj) {
                const uint32_t apid = compile_schema_val(root, *ap, ref_memo, err, depth + 1);
                if (apid == kInvalidNodeId) return false;
                node.additional_props_allowed = true;
                node.additional_props_schema = apid;
            } else {
                err = "Invalid 'additionalProperties' value";
                return false;
            }
        }
        if (const JsonVal* props = v.get("properties")) {
            if (props->kind != JsonVal::JObj) {
                err = "'properties' must be an object";
                return false;
            }
            node.properties.reserve(props->obj.size());
            for (const auto& kv : props->obj) {
                const uint32_t pid = compile_schema_val(root, kv.second, ref_memo, err, depth + 1);
                if (pid == kInvalidNodeId) return false;
                SchemaProperty sp;
                sp.name = kv.first;
                sp.schema_id = pid;
                sp.required = false;
                node.properties.push_back(std::move(sp));
            }
        }
        if (const JsonVal* req_v = v.get("required")) {
            if (req_v->kind != JsonVal::JArr) {
                err = "'required' must be an array";
                return false;
            }
            for (const auto& rv : req_v->arr) {
                if (rv.kind != JsonVal::JStr) {
                    err = "'required' entries must be strings";
                    return false;
                }
                size_t found_idx = node.properties.size();
                for (size_t i = 0; i < node.properties.size(); ++i) {
                    if (node.properties[i].name == rv.str) {
                        found_idx = i;
                        break;
                    }
                }
                if (found_idx == node.properties.size()) {
                    // Required key not listed in `properties`: track it with additionalProperties schema
                    if (!node.additional_props_allowed) {
                        err = "Required property '" + rv.str + "' is forbidden by additionalProperties: false";
                        return false;
                    }
                    SchemaProperty sp;
                    sp.name = rv.str;
                    sp.schema_id = (node.additional_props_schema != kInvalidNodeId)
                        ? node.additional_props_schema
                        : any_id;
                    sp.required = true;
                    node.properties.push_back(std::move(sp));
                } else {
                    node.properties[found_idx].required = true;
                }
                const uint32_t req_sid = node.properties[found_idx].schema_id;
                if (req_sid != kInvalidNodeId && req_sid < nodes.size()) {
                    const SchemaNode& rn = nodes[req_sid];
                    if (rn.type_mask == 0 && !rn.has_enum && !rn.has_combinator) {
                        err = "Required property '" + rv.str + "' has unsatisfiable schema";
                        return false;
                    }
                }
                if (found_idx < 64u) {
                    node.required_mask_lo |= (uint64_t{1} << found_idx);
                } else {
                    if (std::find(node.required_indices_hi.begin(),
                                  node.required_indices_hi.end(),
                                  static_cast<uint32_t>(found_idx)) == node.required_indices_hi.end()) {
                        node.required_indices_hi.push_back(static_cast<uint32_t>(found_idx));
                    }
                }
            }
        }

        nodes[dst_id] = std::move(node);
        return true;
    }
};

// Pre-indexed flat vocabulary table for fast first-byte bucket pruning & O(1) safe-ASCII string masking.
struct VocabIndex {
    struct WsLeadEntry {
        int32_t  id         = 0;
        uint16_t non_ws_off = 0;
    };

    size_t                        vocab_size = 0;
    std::string                   byte_arena;
    std::vector<uint32_t>         tok_off;
    std::vector<uint32_t>         tok_len;
    std::vector<uint8_t>          is_eos;
    std::vector<uint8_t>          is_special;
    std::vector<uint8_t>          is_safe_json_str_ascii; // printable ASCII, no '"', no '\\', len > 0
    std::vector<uint8_t>          is_safe_json_str_utf8;  // complete valid UTF-8, no <0x20/'"'/'\\', len > 0
    std::vector<int32_t>          eos_ids;
    std::array<std::vector<int32_t>, 256> first_byte_buckets;
    std::vector<uint32_t>         safe_str_ascii_mask; // pre-packed ASCII-only safe mask
    size_t                        safe_str_ascii_count = 0;
    std::vector<uint32_t>         safe_str_utf8_mask;  // pre-packed full UTF-8 safe mask (~97% of vocab!)
    size_t                        safe_str_utf8_count = 0;
    int32_t                       safe_str_utf8_last  = -1;
    std::vector<int32_t>          non_safe_str_utf8_tokens; // non-safe tokens without an unescaped <0x20 before '"'
    std::vector<uint32_t>         ws_only_mask;             // tokens composed purely of JSON whitespace
    size_t                        ws_only_count = 0;
    int32_t                       ws_only_last  = -1;
    std::array<std::vector<WsLeadEntry>, 256> ws_then_byte_buckets; // ws-leading tokens grouped by 1st non-ws byte!

    static bool is_valid_safe_json_str_utf8(std::string_view raw) noexcept {
        if (raw.empty()) return false;
        uint8_t rem = 0;
        uint8_t b0 = 0;
        uint8_t exp_b1 = 0;
        for (unsigned char c : raw) {
            if (rem == 0) {
                if (c < 0x20u || c == '"' || c == '\\') return false;
                if (c < 0x80u) continue;
                if (c >= 0xC2u && c <= 0xDFu) {
                    rem = 1; b0 = c; exp_b1 = 0;
                } else if (c >= 0xE0u && c <= 0xEFu) {
                    rem = 2; b0 = c; exp_b1 = 1;
                } else if (c >= 0xF0u && c <= 0xF4u) {
                    rem = 3; b0 = c; exp_b1 = 1;
                } else {
                    return false;
                }
            } else {
                if ((c & 0xC0u) != 0x80u) return false;
                if (exp_b1) {
                    if (b0 == 0xE0u && c < 0xA0u) return false;
                    if (b0 == 0xEDu && c > 0x9Fu) return false;
                    if (b0 == 0xF0u && c < 0x90u) return false;
                    if (b0 == 0xF4u && c > 0x8Fu) return false;
                    exp_b1 = 0;
                }
                --rem;
            }
        }
        return rem == 0;
    }

    static std::shared_ptr<const VocabIndex> build(
        const ITokenizer& tok,
        const std::vector<int32_t>* runner_eos_ids = nullptr)
    {
        auto idx = std::make_shared<VocabIndex>();
        const size_t vsz = tok.vocab_size();
        idx->vocab_size = vsz;
        idx->tok_off.resize(vsz, 0);
        idx->tok_len.resize(vsz, 0);
        idx->is_eos.assign(vsz, 0);
        idx->is_special.assign(vsz, 0);
        idx->is_safe_json_str_ascii.assign(vsz, 0);
        idx->is_safe_json_str_utf8.assign(vsz, 0);
        idx->byte_arena.reserve(vsz * 6);
        const size_t n_words = (vsz + 31u) / 32u;
        idx->safe_str_ascii_mask.assign(n_words, 0u);
        idx->safe_str_utf8_mask.assign(n_words, 0u);
        idx->ws_only_mask.assign(n_words, 0u);

        const std::vector<int32_t> tok_eos =
            (runner_eos_ids != nullptr && !runner_eos_ids->empty())
                ? *runner_eos_ids
                : tok.eos_token_ids();
        for (int32_t eid : tok_eos) {
            if (eid >= 0 && static_cast<size_t>(eid) < vsz && idx->is_eos[static_cast<size_t>(eid)] == 0) {
                idx->is_eos[static_cast<size_t>(eid)] = 1;
                idx->eos_ids.push_back(eid);
            }
        }

        for (size_t id = 0; id < vsz; ++id) {
            const int32_t iid = static_cast<int32_t>(id);
            const bool sp = tok.is_special_token(iid);
            idx->is_special[id] = sp ? 1 : 0;
            const std::string raw = tok.decode_token(iid);
            idx->tok_off[id] = static_cast<uint32_t>(idx->byte_arena.size());
            idx->tok_len[id] = static_cast<uint32_t>(raw.size());
            idx->byte_arena.append(raw);

            if (!raw.empty()) {
                const unsigned char b0 = static_cast<unsigned char>(raw[0]);
                idx->first_byte_buckets[b0].push_back(iid);
                if (!sp && idx->is_eos[id] == 0) {
                    bool safe_ascii = true;
                    for (unsigned char c : raw) {
                        if (c < 0x20u || c >= 0x80u || c == '"' || c == '\\') {
                            safe_ascii = false;
                            break;
                        }
                    }
                    if (safe_ascii) {
                        idx->is_safe_json_str_ascii[id] = 1;
                        idx->safe_str_ascii_mask[id >> 5] |= (1u << (id & 31));
                        ++idx->safe_str_ascii_count;
                        idx->is_safe_json_str_utf8[id] = 1;
                        idx->safe_str_utf8_mask[id >> 5] |= (1u << (id & 31));
                        ++idx->safe_str_utf8_count;
                        idx->safe_str_utf8_last = iid;
                    } else if (is_valid_safe_json_str_utf8(raw)) {
                        idx->is_safe_json_str_utf8[id] = 1;
                        idx->safe_str_utf8_mask[id >> 5] |= (1u << (id & 31));
                        ++idx->safe_str_utf8_count;
                        idx->safe_str_utf8_last = iid;
                    } else {
                        // A token with an unescaped control byte (<0x20) BEFORE any '"' can NEVER
                        // be legal inside a JSON string (RFC 8259 forbids unescaped control chars).
                        bool ctrl_before_quote = false;
                        for (unsigned char c : raw) {
                            if (c == '"') break;
                            if (c < 0x20u) { ctrl_before_quote = true; break; }
                        }
                        if (!ctrl_before_quote) {
                            idx->non_safe_str_utf8_tokens.push_back(iid);
                        }
                    }

                    if (is_json_ws(b0)) {
                        size_t nw_off = 0;
                        while (nw_off < raw.size() && is_json_ws(static_cast<unsigned char>(raw[nw_off]))) {
                            ++nw_off;
                        }
                        if (nw_off == raw.size()) {
                            idx->ws_only_mask[id >> 5] |= (1u << (id & 31));
                            ++idx->ws_only_count;
                            idx->ws_only_last = iid;
                        } else if (nw_off <= 65535u) {
                            const unsigned char nw = static_cast<unsigned char>(raw[nw_off]);
                            idx->ws_then_byte_buckets[nw].push_back(
                                WsLeadEntry{iid, static_cast<uint16_t>(nw_off)});
                        }
                    }
                }
            }
        }
        return idx;
    }

    std::string_view token_bytes(int32_t id) const noexcept {
        const size_t uid = static_cast<size_t>(id);
        return std::string_view(byte_arena.data() + tok_off[uid], tok_len[uid]);
    }
};

enum class FramePhase : uint8_t {
    ExpectValue = 0,
    // String value
    InString,
    InStringEscape,
    InStringUnicode,     // reading 4 hex digits after \u
    InStringSurrSlash,   // after high surrogate \uD800..\uDBFF, expecting '\'
    InStringSurrU,       // after '\', expecting 'u'
    InStringSurrHex,     // reading 4 hex digits of low surrogate \uDC00..\uDFFF
    // Number value
    NumAfterMinus,
    NumZero,
    NumIntDigits,
    NumFracStart,
    NumFracDigits,
    NumExpStart,
    NumExpSign,
    NumExpDigits,
    // Literal (true/false/null)
    InLiteral,
    // Array
    ArrAfterOpen,
    ArrAfterValue,
    ArrAfterComma,
    // Object
    ObjAfterOpen,
    ObjInKey,
    ObjInKeyEscape,
    ObjInKeyUnicode,
    ObjInKeySurrSlash,
    ObjInKeySurrU,
    ObjInKeySurrHex,
    ObjAfterKey,
    ObjAfterValue,
    ObjAfterComma,
    // Root complete
    Done
};

enum class LiteralKind : uint8_t { None = 0, True = 1, False = 2, Null = 3 };

struct OneOfTag {
    uint32_t group_id   = 0;
    uint16_t branch_idx = 0;

    bool operator==(const OneOfTag& o) const noexcept {
        return group_id == o.group_id && branch_idx == o.branch_idx;
    }
};

struct Frame {
    uint32_t    schema_id        = 0;
    FramePhase  phase            = FramePhase::ExpectValue;
    // Object state
    uint64_t    seen_props_lo    = 0;
    std::vector<uint32_t> seen_props_hi;
    std::string cur_key;
    uint32_t    active_prop_schema = kInvalidNodeId;
    // Array state
    int32_t     elem_count       = 0;
    // String / key UTF-8 + escape + length state
    int32_t     str_char_count   = 0;
    uint8_t     utf8_rem         = 0;
    uint8_t     utf8_b0          = 0; // lead byte for range validation of byte 1
    uint8_t     utf8_expect_b1   = 0; // 1 if next byte is byte 1 of 3/4-byte seq
    uint8_t     hex_count        = 0;
    uint16_t    hex_accum        = 0;
    uint16_t    high_surrogate   = 0;
    std::string utf8_buf;        // tiny scratch for multi-byte char when matching enum/key
    std::string cur_str;         // populated ONLY when node has str_enum
    // Number state
    bool        num_integer_only = false;
    std::string cur_num;         // populated ONLY when node has num_enum
    // Literal state
    LiteralKind lit_kind         = LiteralKind::None;
    uint8_t     lit_pos          = 0;
    // oneOf tracking stack on this frame (supports arbitrary nested oneOf combinators)
    std::vector<OneOfTag> oneof_tags;

    bool operator==(const Frame& o) const noexcept {
        return schema_id == o.schema_id &&
               phase == o.phase &&
               seen_props_lo == o.seen_props_lo &&
               seen_props_hi == o.seen_props_hi &&
               cur_key == o.cur_key &&
               active_prop_schema == o.active_prop_schema &&
               elem_count == o.elem_count &&
               str_char_count == o.str_char_count &&
               utf8_rem == o.utf8_rem &&
               utf8_b0 == o.utf8_b0 &&
               utf8_expect_b1 == o.utf8_expect_b1 &&
               hex_count == o.hex_count &&
               hex_accum == o.hex_accum &&
               high_surrogate == o.high_surrogate &&
               utf8_buf == o.utf8_buf &&
               cur_str == o.cur_str &&
               num_integer_only == o.num_integer_only &&
               cur_num == o.cur_num &&
               lit_kind == o.lit_kind &&
               lit_pos == o.lit_pos &&
               oneof_tags == o.oneof_tags;
    }

    void append_key_bytes(std::string& out) const {
        auto put_u8 = [&](uint8_t v) { out.push_back(static_cast<char>(v)); };
        auto put_u16 = [&](uint16_t v) {
            out.push_back(static_cast<char>(v & 0xFFu));
            out.push_back(static_cast<char>((v >> 8) & 0xFFu));
        };
        auto put_u32 = [&](uint32_t v) {
            out.push_back(static_cast<char>(v & 0xFFu));
            out.push_back(static_cast<char>((v >> 8) & 0xFFu));
            out.push_back(static_cast<char>((v >> 16) & 0xFFu));
            out.push_back(static_cast<char>((v >> 24) & 0xFFu));
        };
        auto put_u64 = [&](uint64_t v) {
            put_u32(static_cast<uint32_t>(v & 0xFFFFFFFFu));
            put_u32(static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
        };
        auto put_str = [&](const std::string& s) {
            put_u32(static_cast<uint32_t>(s.size()));
            out.append(s);
        };
        put_u32(schema_id);
        put_u8(static_cast<uint8_t>(phase));
        put_u64(seen_props_lo);
        put_u32(static_cast<uint32_t>(seen_props_hi.size()));
        for (uint32_t idx : seen_props_hi) put_u32(idx);
        put_str(cur_key);
        put_u32(active_prop_schema);
        put_u32(static_cast<uint32_t>(elem_count));
        put_u32(static_cast<uint32_t>(str_char_count));
        put_u8(utf8_rem);
        put_u8(utf8_b0);
        put_u8(utf8_expect_b1);
        put_u8(hex_count);
        put_u16(hex_accum);
        put_u16(high_surrogate);
        put_str(utf8_buf);
        put_str(cur_str);
        put_u8(num_integer_only ? 1u : 0u);
        put_str(cur_num);
        put_u8(static_cast<uint8_t>(lit_kind));
        put_u8(lit_pos);
        put_u32(static_cast<uint32_t>(oneof_tags.size()));
        for (const auto& tg : oneof_tags) {
            put_u32(tg.group_id);
            put_u16(tg.branch_idx);
        }
    }
};

struct ParseThread {
    std::vector<Frame> stack;

    bool operator==(const ParseThread& o) const noexcept {
        return stack == o.stack;
    }
};

enum class ThinkingPhase : uint8_t {
    JsonActive = 0,
    InThinking = 1
};

// Bounded LRU cache (O(1) lookup, bounded memory, thread-safe when shared across clones)
class MaskLruCache {
public:
    explicit MaskLruCache(size_t capacity = kDefaultCacheCap)
        : capacity_((std::max)(size_t{1}, capacity))
    {
        slots_.reserve(capacity_);
    }

    bool lookup(
        const std::string& key,
        std::vector<uint32_t>& out,
        size_t& allowed_cnt_out,
        int32_t* single_tok_out = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return false;
        }
        Entry& e = slots_[it->second];
        e.last_tick = ++tick_;
        out = e.mask;
        allowed_cnt_out = e.allowed_cnt;
        if (single_tok_out) *single_tok_out = e.single_tok;
        ++hits_;
        return true;
    }

    void insert(
        const std::string& key,
        const std::vector<uint32_t>& mask,
        size_t allowed_cnt,
        int32_t single_tok = -1)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            Entry& e = slots_[it->second];
            e.mask = mask;
            e.allowed_cnt = allowed_cnt;
            e.single_tok = single_tok;
            e.last_tick = ++tick_;
            return;
        }
        size_t slot_idx = 0;
        if (slots_.size() < capacity_) {
            slot_idx = slots_.size();
            slots_.emplace_back();
        } else {
            // Evict least recently used slot (capacity <= 256 -> tiny linear scan < 200 ns)
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].last_tick < oldest) {
                    oldest = slots_[i].last_tick;
                    slot_idx = i;
                }
            }
            index_.erase(slots_[slot_idx].key);
        }
        Entry& e = slots_[slot_idx];
        e.key = key;
        e.mask = mask;
        e.allowed_cnt = allowed_cnt;
        e.single_tok = single_tok;
        e.last_tick = ++tick_;
        index_[e.key] = slot_idx;
    }

    size_t hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return hits_;
    }
    size_t misses() const {
        std::lock_guard<std::mutex> lk(mu_);
        return misses_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return slots_.size();
    }
    size_t capacity() const noexcept { return capacity_; }

private:
    struct Entry {
        std::string           key;
        std::vector<uint32_t> mask;
        size_t                allowed_cnt = 0;
        int32_t               single_tok  = -1;
        uint64_t              last_tick   = 0;
    };

    mutable std::mutex                      mu_;
    size_t                                  capacity_ = kDefaultCacheCap;
    uint64_t                                tick_     = 0;
    size_t                                  hits_     = 0;
    size_t                                  misses_   = 0;
    std::vector<Entry>                      slots_;
    std::unordered_map<std::string, size_t> index_;
};

} // namespace json_fsm_detail

struct JsonFormatStyle {
    uint8_t seen_colon   = 0;
    uint8_t colon_space  = 1; // 1 => ": ", 0 => ":"
    uint8_t seen_comma   = 0;
    uint8_t comma_space  = 1; // 1 => ", ", 0 => "," (when pretty_nl == 0)
    uint8_t seen_open    = 0;
    uint8_t pretty_nl    = 0; // 1 => newline + indented pretty JSON
    uint8_t indent_step  = 2; // spaces per nesting level when pretty_nl == 1
    uint8_t pending_kind = 0; // 0=none, 1=after_colon, 2=after_comma, 3=after_open, 4=counting_indent
    uint8_t nl_spaces    = 0;
};

struct JsonFsmSnapshot {
    json_fsm_detail::ThinkingPhase           thinking_phase  = json_fsm_detail::ThinkingPhase::JsonActive;
    size_t                                   think_match_pos = 0;
    bool                                     at_start        = true;
    bool                                     dead            = false;
    bool                                     finished_eos    = false;
    uint32_t                                 next_oneof_id   = 1;
    JsonFormatStyle                          style{};
    std::vector<json_fsm_detail::ParseThread> threads;
};

struct GrammarSpecCandidateList {
    const int32_t* ids   = nullptr;
    const float*   probs = nullptr;
    int            count = 0;
};

struct GrammarSpecPlan {
    std::vector<int32_t>         draft_tokens;        // K <= max_drafts grammar-valid tokens after anchor
    std::vector<uint8_t>         from_forced_bridge;  // 1 if slot came from deterministic bridge / rescue
    std::vector<JsonFsmSnapshot> row_states;          // size = 1 + draft_tokens.size()
    int                          n_drafter_kept    = 0;
    int                          n_drafter_rescued = 0;
    int                          n_bridge_appended = 0;
    bool                         reaches_eos       = false;
};

class JsonSchemaFsm {
public:
    using SharedVocabIndex = std::shared_ptr<const json_fsm_detail::VocabIndex>;

    static SharedVocabIndex build_vocab_index(
        const ITokenizer& tok,
        const std::vector<int32_t>* runner_eos_ids = nullptr)
    {
        return json_fsm_detail::VocabIndex::build(tok, runner_eos_ids);
    }

    JsonSchemaFsm() = default;

    // Compiles a ResponseFormatSpec (`JsonObject` or `JsonSchema`) and optional tokenizer.
    // Returns nullptr and populates `*err_out` on schema error (never throws).
    static std::unique_ptr<JsonSchemaFsm> compile(
        const ResponseFormatSpec& spec,
        const ITokenizer* tokenizer = nullptr,
        std::string* err_out = nullptr,
        size_t cache_capacity = json_fsm_detail::kDefaultCacheCap)
    {
        auto arena = std::make_shared<json_fsm_detail::SchemaArena>();
        // Node 0 is always the canonical `Any` schema
        arena->any_id = arena->alloc_node();
        arena->nodes[arena->any_id].type_mask = json_fsm_detail::kTypeAny;

        if (spec.kind == ResponseFormatKind::JsonObject) {
            arena->root_id = arena->alloc_node();
            auto& root = arena->nodes[arena->root_id];
            root.type_mask = json_fsm_detail::kTypeObject;
            root.additional_props_allowed = true;
            root.additional_props_schema = arena->any_id;
        } else if (spec.kind == ResponseFormatKind::JsonSchema) {
            JsonVal root_js;
            if (!parse_json_root_public(spec.schema_json, root_js) || root_js.kind != JsonVal::JObj) {
                if (err_out) *err_out = "response_format.json_schema.schema must be a valid JSON object";
                return nullptr;
            }
            std::unordered_map<std::string, uint32_t> ref_memo;
            std::string err;
            const uint32_t rid = arena->compile_schema_val(root_js, root_js, ref_memo, err, 0);
            if (rid == json_fsm_detail::kInvalidNodeId) {
                if (err_out) *err_out = err.empty() ? "Failed to compile JSON schema" : err;
                return nullptr;
            }
            arena->root_id = rid;
        } else {
            if (err_out) *err_out = "ResponseFormatKind::Text does not require a JSON FSM";
            return nullptr;
        }

        auto fsm = std::make_unique<JsonSchemaFsm>();
        fsm->arena_ = std::move(arena);
        fsm->cache_ = std::make_shared<json_fsm_detail::MaskLruCache>(cache_capacity);
        if (tokenizer) {
            fsm->bind_tokenizer(*tokenizer);
        }
        fsm->reset();
        return fsm;
    }

    static std::unique_ptr<JsonSchemaFsm> for_json_object(
        const ITokenizer* tokenizer = nullptr,
        std::string* err_out = nullptr)
    {
        ResponseFormatSpec spec;
        spec.kind = ResponseFormatKind::JsonObject;
        return compile(spec, tokenizer, err_out);
    }

    static std::unique_ptr<JsonSchemaFsm> from_schema_json(
        std::string schema_json,
        const ITokenizer* tokenizer = nullptr,
        std::string* err_out = nullptr)
    {
        ResponseFormatSpec spec;
        spec.kind = ResponseFormatKind::JsonSchema;
        spec.schema_json = std::move(schema_json);
        return compile(spec, tokenizer, err_out);
    }

    void bind_tokenizer(const ITokenizer& tok) {
        if (tokenizer_ == &tok && vocab_idx_ && vocab_idx_->vocab_size == tok.vocab_size()) {
            return;
        }
        const bool had_prior = (tokenizer_ != nullptr);
        tokenizer_ = &tok;
        vocab_idx_ = json_fsm_detail::VocabIndex::build(tok);
        if (had_prior) {
            // Allocate a fresh LRU cache so clones bound to the prior tokenizer are untouched and no stale masks alias.
            const size_t cap = cache_ ? cache_->capacity() : json_fsm_detail::kDefaultCacheCap;
            cache_ = std::make_shared<json_fsm_detail::MaskLruCache>(cap);
        }
    }

    // Zero-cost bind using a pre-built immutable VocabIndex (e.g. cached once per runner for 248K+ vocabs).
    void bind_vocab_index(const ITokenizer& tok, SharedVocabIndex idx) {
        if (tokenizer_ == &tok && vocab_idx_ == idx) {
            return;
        }
        const bool had_prior = (tokenizer_ != nullptr);
        tokenizer_ = &tok;
        vocab_idx_ = idx ? std::move(idx) : json_fsm_detail::VocabIndex::build(tok);
        if (had_prior) {
            const size_t cap = cache_ ? cache_->capacity() : json_fsm_detail::kDefaultCacheCap;
            cache_ = std::make_shared<json_fsm_detail::MaskLruCache>(cap);
        }
    }

    void reset() {
        state_ = JsonFsmSnapshot{};
        state_.at_start = true;
        state_.thinking_phase = (!end_think_str_.empty() && opt_open_think_tok_ < 0)
            ? json_fsm_detail::ThinkingPhase::InThinking
            : json_fsm_detail::ThinkingPhase::JsonActive;
        state_.think_match_pos = 0;
        state_.dead = false;
        state_.finished_eos = false;
        state_.next_oneof_id = 1;
        state_.threads.clear();
        if (arena_) {
            json_fsm_detail::ParseThread init;
            json_fsm_detail::Frame root_f;
            root_f.schema_id = arena_->root_id;
            root_f.phase = json_fsm_detail::FramePhase::ExpectValue;
            init.stack.push_back(std::move(root_f));
            expand_combinators(init, state_.threads, state_.next_oneof_id);
            if (state_.threads.empty()) {
                state_.dead = true;
            }
        } else {
            state_.dead = true;
        }
    }

    // Allows an arbitrary `<think>...</think>` reasoning prefix before enforcing the JSON root.
    // Once `end_think_str` (e.g. "</think>") is observed in the output byte stream, the FSM
    // immediately transitions to strict JSON Schema enforcement on the very next byte.
    void allow_thinking_prefix(std::string end_think_str) {
        if (end_think_str != end_think_str_ || opt_open_think_tok_ >= 0) {
            const size_t cap = cache_ ? cache_->capacity() : json_fsm_detail::kDefaultCacheCap;
            cache_ = std::make_shared<json_fsm_detail::MaskLruCache>(cap);
        }
        opt_open_think_tok_ = -1;
        end_think_str_ = std::move(end_think_str);
        build_think_kmp();
        if (!end_think_str_.empty()) {
            state_.thinking_phase = json_fsm_detail::ThinkingPhase::InThinking;
            state_.think_match_pos = 0;
        } else {
            state_.thinking_phase = json_fsm_detail::ThinkingPhase::JsonActive;
            state_.think_match_pos = 0;
        }
    }

    // Allows an OPTIONAL thinking block opened by `open_think_tok_id` (e.g. Mistral `[THINK]`)
    // at token 0 ONLY: if token 0 is `open_think_tok_id`, enters `InThinking` until `end_think_str`
    // (e.g. `[/THINK]`), then enforces strict JSON; if token 0 is any valid JSON token, enforces
    // strict JSON immediately with zero deadlock if the model skips thinking.
    void allow_optional_thinking_token(int32_t open_think_tok_id, std::string end_think_str) {
        if (open_think_tok_id < 0 || end_think_str.empty()) {
            allow_thinking_prefix("");
            return;
        }
        if (opt_open_think_tok_ != open_think_tok_id || end_think_str != end_think_str_) {
            const size_t cap = cache_ ? cache_->capacity() : json_fsm_detail::kDefaultCacheCap;
            cache_ = std::make_shared<json_fsm_detail::MaskLruCache>(cap);
        }
        opt_open_think_tok_ = open_think_tok_id;
        end_think_str_ = std::move(end_think_str);
        build_think_kmp();
        state_.thinking_phase = json_fsm_detail::ThinkingPhase::JsonActive;
        state_.think_match_pos = 0;
        state_.at_start = true;
    }

    bool in_thinking_prefix() const noexcept {
        return state_.thinking_phase == json_fsm_detail::ThinkingPhase::InThinking;
    }

    bool is_dead() const noexcept { return state_.dead; }
    bool is_finished() const noexcept { return state_.finished_eos; }

    JsonFsmSnapshot snapshot() const { return state_; }
    void restore(const JsonFsmSnapshot& snap) { state_ = snap; }

    // Clones runtime state while sharing immutable compiled SchemaArena, VocabIndex, and MaskLruCache.
    JsonSchemaFsm clone() const {
        JsonSchemaFsm copy;
        copy.arena_ = arena_;
        copy.tokenizer_ = tokenizer_;
        copy.vocab_idx_ = vocab_idx_;
        copy.cache_ = cache_;
        copy.end_think_str_ = end_think_str_;
        copy.think_kmp_ = think_kmp_;
        copy.opt_open_think_tok_ = opt_open_think_tok_;
        copy.state_ = state_;
        return copy;
    }

    // True iff the FSM is in an accepting final JSON state where EOS is legal.
    bool is_accepting() const {
        return is_state_accepting(state_);
    }

    // Feeds raw UTF-8 bytes into the FSM. Returns true iff the state remains valid (not dead).
    bool advance_bytes(std::string_view bytes) {
        if (state_.dead || state_.finished_eos) {
            state_.dead = true;
            return false;
        }
        if (!bytes.empty()) {
            state_.at_start = false;
        }
        for (unsigned char c : bytes) {
            if (!step_state_byte(state_, c)) {
                state_.dead = true;
                return false;
            }
        }
        return !state_.dead;
    }

    // Non-mutating check whether feeding `bytes` from current state stays valid.
    bool can_advance_bytes(std::string_view bytes) const {
        if (state_.dead || state_.finished_eos) return false;
        JsonFsmSnapshot probe = state_;
        for (unsigned char c : bytes) {
            if (!step_state_byte(probe, c)) return false;
        }
        return !probe.dead;
    }

    bool advance_token(int32_t token_id) {
        if (!vocab_idx_) return false;
        return advance_token_with_index(token_id, *vocab_idx_);
    }

    bool advance_token(int32_t token_id, const ITokenizer& tok) {
        bind_tokenizer(tok);
        return advance_token_with_index(token_id, *vocab_idx_);
    }

    // Canonical state key for O(1) mask caching.
    std::string state_key() const {
        return compute_state_key(state_);
    }

    // Computes exact packed 32-bit allowed-token bitmask for the bound tokenizer.
    // Bit `id` is 1 iff `advance_token(id)` from the current state succeeds (EOS iff `is_accepting()`).
    // Returns the number of allowed tokens.
    size_t compute_allowed_mask(std::vector<uint32_t>& bitmask_out, int32_t* single_tok_out = nullptr) {
        if (!vocab_idx_) {
            bitmask_out.clear();
            if (single_tok_out) *single_tok_out = -1;
            return 0;
        }
        return compute_allowed_mask_for_state(state_, *vocab_idx_, bitmask_out, single_tok_out);
    }

    size_t compute_allowed_mask(
        const ITokenizer& tok,
        std::vector<uint32_t>& bitmask_out,
        int32_t* single_tok_out = nullptr)
    {
        bind_tokenizer(tok);
        return compute_allowed_mask_for_state(state_, *vocab_idx_, bitmask_out, single_tok_out);
    }

    // Computes exact packed 32-bit allowed-token bitmask for an arbitrary snapshot using
    // this FSM's shared SchemaArena, VocabIndex, and O(1) MaskLruCache without mutating `state_`.
    size_t compute_allowed_mask_for_snapshot(
        const JsonFsmSnapshot& snap,
        std::vector<uint32_t>& bitmask_out,
        int32_t* single_tok_out = nullptr) const
    {
        if (!vocab_idx_) {
            bitmask_out.clear();
            if (single_tok_out) *single_tok_out = -1;
            return 0;
        }
        return compute_allowed_mask_for_state(snap, *vocab_idx_, bitmask_out, single_tok_out);
    }

    // Returns true iff `|allowed_tokens(state_)| == 1`, outputting that unique forced token.
    bool try_get_forced_token(int32_t& tok_out) const {
        tok_out = -1;
        if (!vocab_idx_ || state_.dead || state_.finished_eos) return false;
        std::vector<uint32_t> tmp;
        int32_t single = -1;
        const size_t cnt = compute_allowed_mask_for_state(state_, *vocab_idx_, tmp, &single);
        if (cnt == 1u && single >= 0) {
            tok_out = single;
            return true;
        }
        return false;
    }

    // Expands deterministic schema-forced structural/key/const/enum-suffix bytes from `state_`
    // without mutating `this`. Sets `wants_eos_out = true` if expansion reaches an accepting Done state.
    std::string predict_forced_bridge_bytes(
        size_t max_bytes = 192u,
        bool allow_schema_key_order = true,
        bool* wants_eos_out = nullptr,
        bool* used_key_hint_out = nullptr) const
    {
        if (wants_eos_out) *wants_eos_out = false;
        if (used_key_hint_out) *used_key_hint_out = false;
        if (!arena_ || state_.dead || state_.finished_eos) return {};
        if (state_.thinking_phase != json_fsm_detail::ThinkingPhase::JsonActive) return {};
        if (state_.at_start && opt_open_think_tok_ >= 0) return {};

        JsonFsmSnapshot probe = state_;
        std::string out;
        out.reserve((std::min)(max_bytes, size_t{192}));

        auto emit_str = [&](std::string_view sv) -> bool {
            if (sv.empty()) return false;
            if (out.size() + sv.size() > max_bytes) return false;
            for (unsigned char c : sv) {
                if (!step_state_byte(probe, c)) return false;
                out.push_back(static_cast<char>(c));
            }
            probe.at_start = false;
            return true;
        };

        auto append_indent = [&](std::string& dst, size_t depth) {
            if (!probe.style.pretty_nl) return;
            dst.push_back('\n');
            const size_t nsp = (std::min)(depth * static_cast<size_t>(probe.style.indent_step), size_t{32});
            dst.append(nsp, ' ');
        };

        auto json_escape_str = [](std::string_view raw) -> std::string {
            std::string esc;
            esc.reserve(raw.size() + 4u);
            for (unsigned char c : raw) {
                switch (c) {
                    case '"':  esc += "\\\""; break;
                    case '\\': esc += "\\\\"; break;
                    case '\b': esc += "\\b"; break;
                    case '\f': esc += "\\f"; break;
                    case '\n': esc += "\\n"; break;
                    case '\r': esc += "\\r"; break;
                    case '\t': esc += "\\t"; break;
                    default:
                        if (c < 0x20u) {
                            char buf[8];
                            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                            esc += buf;
                        } else {
                            esc.push_back(static_cast<char>(c));
                        }
                        break;
                }
            }
            return esc;
        };

        auto longest_common_ext = [](const std::vector<std::string_view>& matches, size_t prefix_len) -> std::string_view {
            if (matches.empty()) return {};
            const std::string_view first = matches[0];
            size_t lcp = first.size();
            for (size_t i = 1; i < matches.size(); ++i) {
                const std::string_view cur = matches[i];
                const size_t lim = (std::min)(lcp, cur.size());
                size_t k = prefix_len;
                while (k < lim && first[k] == cur[k]) ++k;
                lcp = k;
                if (lcp <= prefix_len) return {};
            }
            // Trim any trailing incomplete UTF-8 multi-byte sequence so we never split a codepoint
            if (lcp > prefix_len) {
                size_t k = lcp;
                while (k > prefix_len && (static_cast<unsigned char>(first[k - 1u]) & 0xC0u) == 0x80u) {
                    --k;
                }
                if (k > prefix_len) {
                    const unsigned char lead = static_cast<unsigned char>(first[k - 1u]);
                    size_t expected_len = 1u;
                    if ((lead & 0x80u) == 0x00u) expected_len = 1u;
                    else if ((lead & 0xE0u) == 0xC0u) expected_len = 2u;
                    else if ((lead & 0xF0u) == 0xE0u) expected_len = 3u;
                    else if ((lead & 0xF8u) == 0xF0u) expected_len = 4u;
                    const size_t avail = lcp - (k - 1u);
                    if (avail < expected_len) {
                        lcp = k - 1u;
                    }
                } else {
                    lcp = prefix_len;
                }
            }
            return (lcp > prefix_len) ? first.substr(prefix_len, lcp - prefix_len) : std::string_view{};
        };

        auto deterministic_open_byte_for_schema = [&](uint32_t sid) -> char {
            if (sid == json_fsm_detail::kInvalidNodeId || sid >= arena_->nodes.size()) return '\0';
            const auto& n = arena_->nodes[sid];
            if (n.has_combinator) return '\0';
            if (n.type_mask == json_fsm_detail::kTypeObject) return '{';
            if (n.type_mask == json_fsm_detail::kTypeArray) return '[';
            if (n.type_mask == json_fsm_detail::kTypeString) return '"';
            if (n.type_mask == json_fsm_detail::kTypeNull) return 'n';
            if (n.type_mask == json_fsm_detail::kTypeBool && n.allow_true != n.allow_false) {
                return n.allow_true ? 't' : 'f';
            }
            if ((n.type_mask & ~(json_fsm_detail::kTypeInteger | json_fsm_detail::kTypeNumber)) == 0u &&
                n.type_mask != 0u && n.has_num_enum && n.num_enum.size() == 1u &&
                !n.num_enum[0].canon.empty()) {
                return n.num_enum[0].canon[0];
            }
            return '\0';
        };

        for (size_t iter = 0; iter < 64u && out.size() < max_bytes; ++iter) {
            if (probe.dead || probe.finished_eos || probe.threads.size() != 1u) break;
            const auto& stack = probe.threads[0].stack;
            if (stack.empty()) break;
            const auto& f = stack.back();
            const auto& node = arena_->nodes[f.schema_id];
            const size_t depth = stack.size();

            using json_fsm_detail::FramePhase;
            bool progressed = false;

            switch (f.phase) {
                case FramePhase::Done:
                    if (is_state_accepting(probe) && wants_eos_out) {
                        *wants_eos_out = true;
                    }
                    return out;

                case FramePhase::ExpectValue: {
                    if (node.has_combinator) break;
                    if (node.type_mask == json_fsm_detail::kTypeObject) {
                        progressed = emit_str("{");
                    } else if (node.type_mask == json_fsm_detail::kTypeArray) {
                        progressed = emit_str("[");
                    } else if (node.type_mask == json_fsm_detail::kTypeNull) {
                        progressed = emit_str("null");
                    } else if (node.type_mask == json_fsm_detail::kTypeBool &&
                               node.allow_true != node.allow_false) {
                        progressed = emit_str(node.allow_true ? "true" : "false");
                    } else if (node.type_mask == json_fsm_detail::kTypeString) {
                        if (node.has_str_enum && node.str_enum.size() == 1u) {
                            const std::string lit = "\"" + json_escape_str(node.str_enum[0]) + "\"";
                            progressed = emit_str(lit);
                        } else if (node.has_str_enum && node.str_enum.size() > 1u) {
                            std::vector<std::string_view> all;
                            all.reserve(node.str_enum.size());
                            for (const auto& s : node.str_enum) all.push_back(s);
                            const std::string_view lcp = longest_common_ext(all, 0u);
                            const std::string lit = "\"" + json_escape_str(lcp);
                            progressed = emit_str(lit);
                            if (progressed) return out; // branch starts right after common prefix
                        } else {
                            progressed = emit_str("\"");
                            if (progressed) return out; // free-form string content starts here
                        }
                    } else if ((node.type_mask & ~(json_fsm_detail::kTypeInteger | json_fsm_detail::kTypeNumber)) == 0u &&
                               node.type_mask != 0u && node.has_num_enum && node.num_enum.size() == 1u) {
                        progressed = emit_str(node.num_enum[0].canon);
                    }
                    break;
                }

                case FramePhase::InLiteral: {
                    const char* lit = nullptr;
                    if (f.lit_kind == json_fsm_detail::LiteralKind::True) lit = "true";
                    else if (f.lit_kind == json_fsm_detail::LiteralKind::False) lit = "false";
                    else if (f.lit_kind == json_fsm_detail::LiteralKind::Null) lit = "null";
                    if (lit) {
                        const std::string_view sv(lit);
                        if (f.lit_pos < sv.size()) {
                            progressed = emit_str(sv.substr(f.lit_pos));
                        }
                    }
                    break;
                }

                case FramePhase::InString: {
                    if (!node.has_str_enum || f.utf8_rem != 0) break;
                    std::vector<std::string_view> matches;
                    for (const auto& s : node.str_enum) {
                        if (s.size() >= f.cur_str.size() &&
                            std::memcmp(s.data(), f.cur_str.data(), f.cur_str.size()) == 0) {
                            matches.push_back(s);
                        }
                    }
                    if (matches.size() == 1u) {
                        const std::string suffix = json_escape_str(matches[0].substr(f.cur_str.size())) + "\"";
                        progressed = emit_str(suffix);
                    } else if (matches.size() > 1u) {
                        const std::string_view ext = longest_common_ext(matches, f.cur_str.size());
                        if (!ext.empty()) {
                            progressed = emit_str(json_escape_str(ext));
                            if (progressed) return out;
                        }
                    }
                    break;
                }

                case FramePhase::ObjAfterOpen: {
                    if (!node.additional_props_allowed && !has_any_unseen_declared_prop(f, node)) {
                        if (all_required_seen(f, node)) {
                            progressed = emit_str("}");
                        }
                        break;
                    }
                    std::vector<size_t> unseen;
                    std::vector<size_t> unseen_req;
                    for (size_t i = 0; i < node.properties.size(); ++i) {
                        if (!is_prop_seen(f, i)) {
                            unseen.push_back(i);
                            if (node.properties[i].required) unseen_req.push_back(i);
                        }
                    }
                    const bool all_req = all_required_seen(f, node);
                    if (!node.additional_props_allowed && unseen.size() == 1u && !all_req) {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        seg += json_escape_str(node.properties[unseen[0]].name);
                        seg.push_back('"');
                        progressed = emit_str(seg);
                    } else if (allow_schema_key_order && !all_req && !unseen_req.empty()) {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        seg += json_escape_str(node.properties[unseen_req[0]].name);
                        seg.push_back('"');
                        if (used_key_hint_out) *used_key_hint_out = true;
                        progressed = emit_str(seg);
                    } else if (!all_req) {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        progressed = emit_str(seg);
                        if (progressed) return out;
                    }
                    break;
                }

                case FramePhase::ObjInKey: {
                    if (node.additional_props_allowed || f.utf8_rem != 0) break;
                    std::vector<size_t> matches;
                    for (size_t i = 0; i < node.properties.size(); ++i) {
                        if (is_prop_seen(f, i)) continue;
                        const std::string& nm = node.properties[i].name;
                        if (nm.size() >= f.cur_key.size() &&
                            std::memcmp(nm.data(), f.cur_key.data(), f.cur_key.size()) == 0) {
                            matches.push_back(i);
                        }
                    }
                    if (matches.size() == 1u) {
                        const std::string& nm = node.properties[matches[0]].name;
                        const std::string suffix = json_escape_str(std::string_view(nm).substr(f.cur_key.size())) + "\"";
                        progressed = emit_str(suffix);
                    } else if (matches.size() > 1u) {
                        std::vector<std::string_view> mviews;
                        mviews.reserve(matches.size());
                        for (size_t idx : matches) mviews.push_back(node.properties[idx].name);
                        const std::string_view ext = longest_common_ext(mviews, f.cur_key.size());
                        if (!ext.empty()) {
                            progressed = emit_str(json_escape_str(ext));
                            if (progressed && !allow_schema_key_order) return out;
                        }
                        if (!progressed && allow_schema_key_order) {
                            size_t pick = matches[0];
                            for (size_t idx : matches) {
                                if (node.properties[idx].required) { pick = idx; break; }
                            }
                            const std::string& nm = node.properties[pick].name;
                            const std::string suffix = json_escape_str(std::string_view(nm).substr(f.cur_key.size())) + "\"";
                            if (used_key_hint_out) *used_key_hint_out = true;
                            progressed = emit_str(suffix);
                        }
                    }
                    break;
                }

                case FramePhase::ObjAfterKey: {
                    progressed = emit_str(probe.style.colon_space ? ": " : ":");
                    break;
                }

                case FramePhase::ObjAfterValue: {
                    const bool all_req = all_required_seen(f, node);
                    if (!all_req) {
                        std::string seg = ",";
                        if (!probe.style.pretty_nl && probe.style.comma_space) seg.push_back(' ');
                        progressed = emit_str(seg);
                    } else if (!node.additional_props_allowed && !has_any_unseen_declared_prop(f, node)) {
                        std::string seg;
                        if (probe.style.pretty_nl) append_indent(seg, depth > 0 ? depth - 1 : 0);
                        seg.push_back('}');
                        progressed = emit_str(seg);
                    }
                    break;
                }

                case FramePhase::ObjAfterComma: {
                    std::vector<size_t> unseen;
                    std::vector<size_t> unseen_req;
                    for (size_t i = 0; i < node.properties.size(); ++i) {
                        if (!is_prop_seen(f, i)) {
                            unseen.push_back(i);
                            if (node.properties[i].required) unseen_req.push_back(i);
                        }
                    }
                    if (!node.additional_props_allowed && unseen.size() == 1u) {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        seg += json_escape_str(node.properties[unseen[0]].name);
                        seg.push_back('"');
                        progressed = emit_str(seg);
                    } else if (allow_schema_key_order && !unseen_req.empty()) {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        seg += json_escape_str(node.properties[unseen_req[0]].name);
                        seg.push_back('"');
                        if (used_key_hint_out) *used_key_hint_out = true;
                        progressed = emit_str(seg);
                    } else {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back('"');
                        progressed = emit_str(seg);
                        if (progressed) return out;
                    }
                    break;
                }

                case FramePhase::ArrAfterOpen: {
                    if (node.max_items == 0) {
                        progressed = emit_str("]");
                    } else if (node.min_items > 0) {
                        uint32_t child_sid = arena_->any_id;
                        if (static_cast<size_t>(f.elem_count) < node.prefix_items.size()) {
                            child_sid = node.prefix_items[static_cast<size_t>(f.elem_count)];
                        } else if (node.allow_extra_items && node.items_schema != json_fsm_detail::kInvalidNodeId) {
                            child_sid = node.items_schema;
                        }
                        const char open_ch = deterministic_open_byte_for_schema(child_sid);
                        if (open_ch != '\0') {
                            std::string seg;
                            append_indent(seg, depth);
                            seg.push_back(open_ch);
                            progressed = emit_str(seg);
                        }
                    }
                    break;
                }

                case FramePhase::ArrAfterValue: {
                    if (f.elem_count < node.min_items) {
                        std::string seg = ",";
                        if (!probe.style.pretty_nl && probe.style.comma_space) seg.push_back(' ');
                        progressed = emit_str(seg);
                    } else if ((node.max_items >= 0 && f.elem_count >= node.max_items) ||
                               (static_cast<size_t>(f.elem_count) >= node.prefix_items.size() && !node.allow_extra_items)) {
                        std::string seg;
                        if (probe.style.pretty_nl) append_indent(seg, depth > 0 ? depth - 1 : 0);
                        seg.push_back(']');
                        progressed = emit_str(seg);
                    }
                    break;
                }

                case FramePhase::ArrAfterComma: {
                    uint32_t child_sid = arena_->any_id;
                    if (static_cast<size_t>(f.elem_count) < node.prefix_items.size()) {
                        child_sid = node.prefix_items[static_cast<size_t>(f.elem_count)];
                    } else if (!node.allow_extra_items) {
                        break;
                    } else if (node.items_schema != json_fsm_detail::kInvalidNodeId) {
                        child_sid = node.items_schema;
                    }
                    const char open_ch = deterministic_open_byte_for_schema(child_sid);
                    if (open_ch != '\0') {
                        std::string seg;
                        append_indent(seg, depth);
                        seg.push_back(open_ch);
                        progressed = emit_str(seg);
                    }
                    break;
                }

                case FramePhase::NumAfterMinus:
                case FramePhase::NumZero:
                case FramePhase::NumIntDigits:
                case FramePhase::NumFracStart:
                case FramePhase::NumFracDigits:
                case FramePhase::NumExpStart:
                case FramePhase::NumExpSign:
                case FramePhase::NumExpDigits: {
                    // When inside a single-value numeric `const`, emit any remaining canonical digits first;
                    // once exact match is reached, emit the forced parent delimiter (`,` / `}` / `]`).
                    if (!node.has_num_enum || node.num_enum.size() != 1u) {
                        break;
                    }
                    const std::string& canon = node.num_enum[0].canon;
                    if (f.cur_num.size() < canon.size() &&
                        std::memcmp(canon.data(), f.cur_num.data(), f.cur_num.size()) == 0) {
                        progressed = emit_str(std::string_view(canon).substr(f.cur_num.size()));
                        break;
                    }
                    if (!num_enum_exact_match(node, f.cur_num)) {
                        break;
                    }
                    if (stack.size() == 1u) {
                        if (is_state_accepting(probe) && wants_eos_out) *wants_eos_out = true;
                        return out;
                    }
                    const auto& pf = stack[stack.size() - 2u];
                    const auto& pnode = arena_->nodes[pf.schema_id];
                    if (pf.phase == FramePhase::ObjAfterKey) {
                        const bool all_req = all_required_seen(pf, pnode);
                        if (!all_req) {
                            std::string seg = ",";
                            if (!probe.style.pretty_nl && probe.style.comma_space) seg.push_back(' ');
                            progressed = emit_str(seg);
                        } else if (!pnode.additional_props_allowed && !has_any_unseen_declared_prop(pf, pnode)) {
                            std::string seg;
                            if (probe.style.pretty_nl) append_indent(seg, (stack.size() >= 2u) ? (stack.size() - 2u) : 0u);
                            seg.push_back('}');
                            progressed = emit_str(seg);
                        }
                    } else if (pf.phase == FramePhase::ArrAfterOpen || pf.phase == FramePhase::ArrAfterComma) {
                        if (pf.elem_count < pnode.min_items) {
                            std::string seg = ",";
                            if (!probe.style.pretty_nl && probe.style.comma_space) seg.push_back(' ');
                            progressed = emit_str(seg);
                        } else if ((pnode.max_items >= 0 && pf.elem_count >= pnode.max_items) ||
                                   (static_cast<size_t>(pf.elem_count) >= pnode.prefix_items.size() && !pnode.allow_extra_items)) {
                            std::string seg;
                            if (probe.style.pretty_nl) append_indent(seg, (stack.size() >= 2u) ? (stack.size() - 2u) : 0u);
                            seg.push_back(']');
                            progressed = emit_str(seg);
                        }
                    }
                    break;
                }

                default:
                    break;
            }
            if (!progressed) break;
        }

        if (!probe.dead && !probe.finished_eos && is_state_accepting(probe) && wants_eos_out) {
            *wants_eos_out = true;
        }
        return out;
    }

    // Proposes up to `max_tokens` grammar-valid forced-bridge tokens starting from `state_`
    // without mutating `this`. Every returned token is verified legal by the FSM.
    int propose_bridge_tokens(
        int max_tokens,
        std::vector<int32_t>& out_tokens,
        bool allow_schema_key_order = true,
        bool* reaches_eos_out = nullptr) const
    {
        out_tokens.clear();
        if (reaches_eos_out) *reaches_eos_out = false;
        if (max_tokens <= 0 || !vocab_idx_ || state_.dead || state_.finished_eos) return 0;
        if (state_.thinking_phase != json_fsm_detail::ThinkingPhase::JsonActive) return 0;
        if (state_.at_start && opt_open_think_tok_ >= 0) return 0;

        bool wants_eos = false;
        const std::string bridge_bytes = predict_forced_bridge_bytes(
            static_cast<size_t>((std::min)(max_tokens * 12, 256)),
            allow_schema_key_order,
            &wants_eos);

        JsonSchemaFsm probe = clone();
        if (!bridge_bytes.empty()) {
            std::vector<int32_t> cand_ids;
            if (tokenizer_ != nullptr) {
                std::vector<int32_t> enc = tokenizer_->encode(bridge_bytes, /*add_bos=*/false, /*parse_special=*/false);
                if (verify_exact_token_bytes(enc, bridge_bytes)) {
                    cand_ids = std::move(enc);
                } else {
                    // Guard against SentencePiece/Metaspace leading space insertion on offset 0
                    const std::string prefixed = "|" + bridge_bytes;
                    std::vector<int32_t> enc2 = tokenizer_->encode(prefixed, /*add_bos=*/false, /*parse_special=*/false);
                    if (enc2.size() >= 2u &&
                        enc2[0] >= 0 && static_cast<size_t>(enc2[0]) < vocab_idx_->vocab_size &&
                        vocab_idx_->token_bytes(enc2[0]) == "|") {
                        std::vector<int32_t> tail(enc2.begin() + 1, enc2.end());
                        if (verify_exact_token_bytes(tail, bridge_bytes)) {
                            cand_ids = std::move(tail);
                        }
                    }
                }
            }
            if (!cand_ids.empty()) {
                for (int32_t tid : cand_ids) {
                    if (static_cast<int>(out_tokens.size()) >= max_tokens) break;
                    if (!probe.advance_token(tid)) break;
                    out_tokens.push_back(tid);
                }
            } else {
                // Exact greedy longest-match fallback over VocabIndex first-byte buckets
                size_t pos = 0;
                while (pos < bridge_bytes.size() && static_cast<int>(out_tokens.size()) < max_tokens) {
                    const unsigned char b0 = static_cast<unsigned char>(bridge_bytes[pos]);
                    const auto& bucket = vocab_idx_->first_byte_buckets[static_cast<size_t>(b0)];
                    int32_t best_id = -1;
                    size_t best_len = 0;
                    const std::string_view rem(bridge_bytes.data() + pos, bridge_bytes.size() - pos);
                    for (int32_t id : bucket) {
                        const size_t uid = static_cast<size_t>(id);
                        if (vocab_idx_->is_eos[uid] || vocab_idx_->is_special[uid]) continue;
                        const std::string_view raw = vocab_idx_->token_bytes(id);
                        if (raw.size() <= best_len || raw.size() > rem.size()) continue;
                        if (std::memcmp(raw.data(), rem.data(), raw.size()) == 0 &&
                            probe.can_advance_bytes(raw)) {
                            best_id = id;
                            best_len = raw.size();
                        }
                    }
                    if (best_id < 0 || !probe.advance_token(best_id)) break;
                    out_tokens.push_back(best_id);
                    pos += best_len;
                }
            }
        } else {
            // Check exact |allowed| == 1 forced token chain (e.g., last byte of a constrained literal)
            while (static_cast<int>(out_tokens.size()) < max_tokens &&
                   !probe.is_dead() && !probe.is_finished()) {
                int32_t forced_tid = -1;
                if (!probe.try_get_forced_token(forced_tid)) break;
                if (!probe.advance_token(forced_tid)) break;
                out_tokens.push_back(forced_tid);
                if (probe.is_finished()) {
                    if (reaches_eos_out) *reaches_eos_out = true;
                    break;
                }
            }
        }

        if (wants_eos && static_cast<int>(out_tokens.size()) < max_tokens &&
            !probe.is_dead() && !probe.is_finished() &&
            probe.is_accepting() && !vocab_idx_->eos_ids.empty()) {
            const int32_t eid = vocab_idx_->eos_ids[0];
            if (probe.advance_token(eid)) {
                out_tokens.push_back(eid);
                if (reaches_eos_out) *reaches_eos_out = true;
            }
        }

        return static_cast<int>(out_tokens.size());
    }

    // Builds an exact grammar-valid speculative verification plan combining optional neural
    // drafter proposals (with optional per-slot top-K candidate rescue) and deterministic
    // forced-bridge expansion. Does NOT mutate `this`.
    GrammarSpecPlan build_spec_plan(
        const int32_t* drafter_toks,
        int n_drafter,
        int max_total_drafts,
        const GrammarSpecCandidateList* drafter_cands = nullptr,
        bool allow_bridge_stitch = true,
        bool allow_schema_key_order = true) const
    {
        GrammarSpecPlan plan;
        if (max_total_drafts <= 0 || !vocab_idx_ || state_.dead || state_.finished_eos) {
            if (!state_.dead && !state_.finished_eos) {
                plan.row_states.push_back(state_);
            }
            return plan;
        }
        plan.draft_tokens.reserve(static_cast<size_t>(max_total_drafts));
        plan.from_forced_bridge.reserve(static_cast<size_t>(max_total_drafts));
        plan.row_states.reserve(static_cast<size_t>(max_total_drafts + 1));

        JsonSchemaFsm probe = clone();
        plan.row_states.push_back(probe.snapshot());

        // 1. Validate / rescue neural drafter tokens through the live FSM
        if (drafter_toks != nullptr && n_drafter > 0) {
            for (int i = 0; i < n_drafter && static_cast<int>(plan.draft_tokens.size()) < max_total_drafts; ++i) {
                if (probe.is_dead() || probe.is_finished()) break;
                const int32_t dt = drafter_toks[i];
                if (probe.is_token_allowed(dt) && probe.advance_token(dt)) {
                    plan.draft_tokens.push_back(dt);
                    plan.from_forced_bridge.push_back(0u);
                    plan.row_states.push_back(probe.snapshot());
                    ++plan.n_drafter_kept;
                    if (probe.is_finished()) {
                        plan.reaches_eos = true;
                        break;
                    }
                    continue;
                }
                // Try rescuing from drafter's top-K candidates at slot `i`
                int32_t rescued = -1;
                if (drafter_cands != nullptr && drafter_cands[i].ids != nullptr && drafter_cands[i].count > 0) {
                    const auto& cl = drafter_cands[i];
                    for (int c = 0; c < cl.count; ++c) {
                        const int32_t cid = cl.ids[c];
                        if (cid != dt && probe.is_token_allowed(cid)) {
                            rescued = cid;
                            break;
                        }
                    }
                }
                if (rescued >= 0 && probe.advance_token(rescued)) {
                    plan.draft_tokens.push_back(rescued);
                    plan.from_forced_bridge.push_back(1u);
                    plan.row_states.push_back(probe.snapshot());
                    ++plan.n_drafter_rescued;
                    if (probe.is_finished()) {
                        plan.reaches_eos = true;
                    }
                }
                // Subsequent drafter slots were conditioned on the rejected token; stop drafter chain
                // and let deterministic forced-bridge expansion stitch any remaining slots!
                break;
            }
        }

        // 2. Stitch / extend remaining draft slots with deterministic FSM forced bridges
        if (allow_bridge_stitch && !probe.is_dead() && !probe.is_finished() &&
            !probe.in_thinking_prefix() &&
            static_cast<int>(plan.draft_tokens.size()) < max_total_drafts) {
            std::vector<int32_t> bridge;
            const int rem = max_total_drafts - static_cast<int>(plan.draft_tokens.size());
            bool b_eos = false;
            const int nb = probe.propose_bridge_tokens(rem, bridge, allow_schema_key_order, &b_eos);
            for (int i = 0; i < nb && static_cast<int>(plan.draft_tokens.size()) < max_total_drafts; ++i) {
                if (!probe.advance_token(bridge[static_cast<size_t>(i)])) break;
                plan.draft_tokens.push_back(bridge[static_cast<size_t>(i)]);
                plan.from_forced_bridge.push_back(1u);
                plan.row_states.push_back(probe.snapshot());
                ++plan.n_bridge_appended;
                if (probe.is_finished()) {
                    plan.reaches_eos = true;
                    break;
                }
            }
        }

        return plan;
    }

    bool is_token_allowed(int32_t token_id) const {
        if (!vocab_idx_ || token_id < 0 || static_cast<size_t>(token_id) >= vocab_idx_->vocab_size) {
            return false;
        }
        if (state_.dead || state_.finished_eos) return false;
        const size_t uid = static_cast<size_t>(token_id);
        if (state_.at_start && opt_open_think_tok_ >= 0 && token_id == opt_open_think_tok_ &&
            state_.thinking_phase == json_fsm_detail::ThinkingPhase::JsonActive) {
            return true;
        }
        if (vocab_idx_->is_eos[uid]) {
            return is_state_accepting(state_);
        }
        if (state_.thinking_phase == json_fsm_detail::ThinkingPhase::JsonActive &&
            vocab_idx_->is_special[uid]) {
            return false;
        }
        const std::string_view raw = vocab_idx_->token_bytes(token_id);
        if (raw.empty()) return false;
        return can_advance_bytes(raw);
    }

    size_t cache_hits() const { return cache_ ? cache_->hits() : 0; }
    size_t cache_misses() const { return cache_ ? cache_->misses() : 0; }
    size_t cache_size() const { return cache_ ? cache_->size() : 0; }

private:
    std::shared_ptr<const json_fsm_detail::SchemaArena> arena_;
    const ITokenizer*                                   tokenizer_ = nullptr;
    std::shared_ptr<const json_fsm_detail::VocabIndex>  vocab_idx_;
    std::shared_ptr<json_fsm_detail::MaskLruCache>      cache_;
    std::string                                         end_think_str_;
    std::vector<size_t>                                 think_kmp_;
    int32_t                                             opt_open_think_tok_ = -1;
    JsonFsmSnapshot                                     state_;

    void build_think_kmp() {
        think_kmp_.assign(end_think_str_.size(), 0);
        size_t j = 0;
        for (size_t i = 1; i < end_think_str_.size(); ++i) {
            while (j > 0 && end_think_str_[i] != end_think_str_[j]) j = think_kmp_[j - 1];
            if (end_think_str_[i] == end_think_str_[j]) ++j;
            think_kmp_[i] = j;
        }
    }

    bool advance_token_with_index(int32_t token_id, const json_fsm_detail::VocabIndex& vidx) {
        if (state_.dead || state_.finished_eos) {
            state_.dead = true;
            return false;
        }
        if (token_id < 0 || static_cast<size_t>(token_id) >= vidx.vocab_size) {
            state_.dead = true;
            return false;
        }
        const size_t uid = static_cast<size_t>(token_id);
        if (state_.at_start && opt_open_think_tok_ >= 0 && token_id == opt_open_think_tok_ &&
            state_.thinking_phase == json_fsm_detail::ThinkingPhase::JsonActive) {
            state_.at_start = false;
            state_.thinking_phase = json_fsm_detail::ThinkingPhase::InThinking;
            state_.think_match_pos = 0;
            return true;
        }
        if (vidx.is_eos[uid]) {
            if (is_state_accepting(state_)) {
                state_.at_start = false;
                state_.finished_eos = true;
                return true;
            }
            state_.dead = true;
            return false;
        }
        if (state_.thinking_phase == json_fsm_detail::ThinkingPhase::JsonActive && vidx.is_special[uid]) {
            state_.dead = true;
            return false;
        }
        const std::string_view raw = vidx.token_bytes(token_id);
        if (raw.empty()) {
            state_.dead = true;
            return false;
        }
        return advance_bytes(raw);
    }

    static bool is_prop_seen(const json_fsm_detail::Frame& f, size_t prop_idx) noexcept {
        if (prop_idx < 64u) {
            return ((f.seen_props_lo >> prop_idx) & 1ULL) != 0ULL;
        }
        return std::binary_search(f.seen_props_hi.begin(), f.seen_props_hi.end(), static_cast<uint32_t>(prop_idx));
    }

    static void mark_prop_seen(json_fsm_detail::Frame& f, size_t prop_idx) {
        if (prop_idx < 64u) {
            f.seen_props_lo |= (uint64_t{1} << prop_idx);
        } else {
            const uint32_t idx32 = static_cast<uint32_t>(prop_idx);
            auto it = std::lower_bound(f.seen_props_hi.begin(), f.seen_props_hi.end(), idx32);
            if (it == f.seen_props_hi.end() || *it != idx32) {
                f.seen_props_hi.insert(it, idx32);
            }
        }
    }

    static bool all_required_seen(const json_fsm_detail::Frame& f, const json_fsm_detail::SchemaNode& node) noexcept {
        if ((f.seen_props_lo & node.required_mask_lo) != node.required_mask_lo) return false;
        for (uint32_t hi : node.required_indices_hi) {
            if (!std::binary_search(f.seen_props_hi.begin(), f.seen_props_hi.end(), hi)) return false;
        }
        return true;
    }

    static bool has_any_unseen_declared_prop(
        const json_fsm_detail::Frame& f,
        const json_fsm_detail::SchemaNode& node) noexcept
    {
        for (size_t i = 0; i < node.properties.size(); ++i) {
            if (!is_prop_seen(f, i)) return true;
        }
        return false;
    }

    static bool any_unseen_prop_has_prefix(
        const json_fsm_detail::Frame& f,
        const json_fsm_detail::SchemaNode& node,
        std::string_view prefix) noexcept
    {
        for (size_t i = 0; i < node.properties.size(); ++i) {
            if (is_prop_seen(f, i)) continue;
            const std::string& nm = node.properties[i].name;
            if (nm.size() >= prefix.size() &&
                std::memcmp(nm.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    static bool any_unseen_prop_strictly_longer(
        const json_fsm_detail::Frame& f,
        const json_fsm_detail::SchemaNode& node,
        std::string_view prefix) noexcept
    {
        for (size_t i = 0; i < node.properties.size(); ++i) {
            if (is_prop_seen(f, i)) continue;
            const std::string& nm = node.properties[i].name;
            if (nm.size() > prefix.size() &&
                std::memcmp(nm.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    static bool any_str_enum_has_prefix(
        const json_fsm_detail::SchemaNode& node,
        std::string_view prefix) noexcept
    {
        for (const std::string& s : node.str_enum) {
            if (s.size() >= prefix.size() &&
                std::memcmp(s.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    static bool any_str_enum_strictly_longer(
        const json_fsm_detail::SchemaNode& node,
        std::string_view prefix) noexcept
    {
        for (const std::string& s : node.str_enum) {
            if (s.size() > prefix.size() &&
                std::memcmp(s.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    static bool any_num_enum_has_prefix(
        const json_fsm_detail::SchemaNode& node,
        std::string_view prefix,
        bool integer_only = false) noexcept
    {
        if (!node.has_num_enum) return true;
        if (prefix.empty() || prefix.size() > 32u) return false;

        // Fast exact prefix check against canonical decimal or raw schema text
        for (const auto& lit : node.num_enum) {
            if (integer_only && !lit.is_int) continue;
            if (!lit.canon.empty() && lit.canon.size() >= prefix.size() &&
                std::memcmp(lit.canon.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
            if (!integer_only && !lit.raw.empty() && lit.raw.size() >= prefix.size() &&
                std::memcmp(lit.raw.data(), prefix.data(), prefix.size()) == 0) {
                return true;
            }
            if (integer_only && lit.val == 0.0 && (prefix == "-" || prefix == "-0")) {
                return true;
            }
        }
        if (integer_only) return false;

        // Floating / general number enum: also accept numerically equivalent JSON spellings
        // (e.g. "1.50" for 1.5, "100" or "100.0" for 1e2, "15e-1" / "1.5e0" for 1.5).
        const bool neg = (prefix[0] == '-');
        const size_t e_pos = prefix.find_first_of("eE");
        const std::string_view mant = (e_pos == std::string_view::npos) ? prefix : prefix.substr(0, e_pos);
        const std::string_view exp_part = (e_pos == std::string_view::npos) ? std::string_view{} : prefix.substr(e_pos + 1);
        if (exp_part.size() > 5u) return false;

        // Extract stripped mantissa significant digits (ignoring leading '-', '.', leading '0's)
        std::string mant_sig;
        bool seen_nz = false;
        for (size_t i = neg ? 1u : 0u; i < mant.size(); ++i) {
            const char ch = mant[i];
            if (ch == '.') continue;
            if (ch >= '0' && ch <= '9') {
                if (ch != '0') seen_nz = true;
                if (seen_nz) mant_sig.push_back(ch);
            }
        }
        // Trim trailing zeros only if mantissa already has '.' or exponent (e.g. "1.50" or "100e0")
        const bool has_dot = (mant.find('.') != std::string_view::npos);
        std::string mant_sig_trim = mant_sig;
        if (has_dot || e_pos != std::string_view::npos) {
            while (mant_sig_trim.size() > 1u && mant_sig_trim.back() == '0') mant_sig_trim.pop_back();
        }

        for (const auto& lit : node.num_enum) {
            if (neg && lit.val > 0.0) continue;
            if (!neg && lit.val < 0.0) continue;
            if (lit.val == 0.0) {
                if (!seen_nz) return true;
                continue;
            }
            if (e_pos != std::string_view::npos) {
                // Once 'e'/'E' is entered, mantissa significant digits must match lit.sig_digits
                if (mant_sig_trim == lit.sig_digits) return true;
            } else {
                // Before 'e'/'E': allow leading "0" / "0." / "-0." (e.g. "0.15e1") or prefix of sig_digits
                if (!seen_nz) return true;
                if (mant_sig_trim.size() <= lit.sig_digits.size() &&
                    std::memcmp(lit.sig_digits.data(), mant_sig_trim.data(), mant_sig_trim.size()) == 0) {
                    return true;
                }
                // Also allow trailing zeros on integer mantissa before exponent (e.g. "10" for 1e2)
                if (mant_sig.size() >= lit.sig_digits.size() &&
                    std::memcmp(mant_sig.data(), lit.sig_digits.data(), lit.sig_digits.size()) == 0) {
                    bool all_zero_tail = true;
                    for (size_t k = lit.sig_digits.size(); k < mant_sig.size(); ++k) {
                        if (mant_sig[k] != '0') { all_zero_tail = false; break; }
                    }
                    if (all_zero_tail) return true;
                }
            }
        }
        return false;
    }

    // Decodes the single UTF-8 codepoint starting at `s[off]`, returning false if out of range.
    static bool decode_next_utf8_cp(std::string_view s, size_t off, uint32_t& cp_out) noexcept {
        if (off >= s.size()) return false;
        const uint8_t c0 = static_cast<uint8_t>(s[off]);
        if (c0 < 0x80u) { cp_out = c0; return true; }
        if ((c0 & 0xE0u) == 0xC0u && off + 1 < s.size()) {
            cp_out = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[off + 1]) & 0x3Fu);
            return true;
        }
        if ((c0 & 0xF0u) == 0xE0u && off + 2 < s.size()) {
            cp_out = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(s[off + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(s[off + 2]) & 0x3Fu);
            return true;
        }
        if ((c0 & 0xF8u) == 0xF0u && off + 3 < s.size()) {
            cp_out = ((c0 & 0x07u) << 18) |
                     ((static_cast<uint8_t>(s[off + 1]) & 0x3Fu) << 12) |
                     ((static_cast<uint8_t>(s[off + 2]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(s[off + 3]) & 0x3Fu);
            return true;
        }
        return false;
    }

    static bool cp_matches_u16_hex_prefix(uint32_t cp, uint16_t hex_accum, uint8_t hex_count, bool low_surrogate) noexcept {
        uint16_t target_u16 = 0;
        if (!low_surrogate) {
            if (cp < 0x10000u) {
                target_u16 = static_cast<uint16_t>(cp);
            } else {
                target_u16 = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
            }
        } else {
            if (cp < 0x10000u) return false;
            target_u16 = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
        }
        const uint8_t shift = static_cast<uint8_t>((4u - hex_count) * 4u);
        return static_cast<uint16_t>(target_u16 >> shift) == hex_accum;
    }

    static bool any_str_enum_matches_u16_hex(
        const json_fsm_detail::SchemaNode& node,
        std::string_view cur_prefix,
        uint16_t hex_accum,
        uint8_t hex_count,
        bool low_surrogate) noexcept
    {
        for (const std::string& s : node.str_enum) {
            if (s.size() <= cur_prefix.size() ||
                std::memcmp(s.data(), cur_prefix.data(), cur_prefix.size()) != 0) {
                continue;
            }
            uint32_t next_cp = 0;
            if (decode_next_utf8_cp(s, cur_prefix.size(), next_cp) &&
                cp_matches_u16_hex_prefix(next_cp, hex_accum, hex_count, low_surrogate)) {
                return true;
            }
        }
        return false;
    }

    static bool any_unseen_prop_matches_u16_hex(
        const json_fsm_detail::Frame& f,
        const json_fsm_detail::SchemaNode& node,
        std::string_view cur_prefix,
        uint16_t hex_accum,
        uint8_t hex_count,
        bool low_surrogate) noexcept
    {
        for (size_t i = 0; i < node.properties.size(); ++i) {
            if (is_prop_seen(f, i)) continue;
            const std::string& nm = node.properties[i].name;
            if (nm.size() <= cur_prefix.size() ||
                std::memcmp(nm.data(), cur_prefix.data(), cur_prefix.size()) != 0) {
                continue;
            }
            uint32_t next_cp = 0;
            if (decode_next_utf8_cp(nm, cur_prefix.size(), next_cp) &&
                cp_matches_u16_hex_prefix(next_cp, hex_accum, hex_count, low_surrogate)) {
                return true;
            }
        }
        return false;
    }

    static bool str_enum_exact_match(
        const json_fsm_detail::SchemaNode& node,
        std::string_view val) noexcept
    {
        for (const std::string& s : node.str_enum) {
            if (s == val) return true;
        }
        return false;
    }

    static bool num_enum_exact_match(
        const json_fsm_detail::SchemaNode& node,
        const std::string& raw) noexcept
    {
        if (!node.has_num_enum) return true;
        char* endp = nullptr;
        const double v = std::strtod(raw.c_str(), &endp);
        if (!endp || endp != raw.c_str() + raw.size() || !std::isfinite(v)) return false;
        for (const auto& lit : node.num_enum) {
            if (v == lit.val) return true;
        }
        return false;
    }

    static bool is_accepting_num_phase(json_fsm_detail::FramePhase p) noexcept {
        using json_fsm_detail::FramePhase;
        return p == FramePhase::NumZero || p == FramePhase::NumIntDigits ||
               p == FramePhase::NumFracDigits || p == FramePhase::NumExpDigits;
    }

    // Expands any top-of-stack `anyOf`/`oneOf` combinator node into concrete leaf branch threads.
    void expand_combinators(
        const json_fsm_detail::ParseThread& src,
        std::vector<json_fsm_detail::ParseThread>& out,
        uint32_t& next_oneof_id) const
    {
        if (src.stack.empty() || src.stack.size() > json_fsm_detail::kMaxStackDepth) return;
        const auto& top = src.stack.back();
        if (top.phase != json_fsm_detail::FramePhase::ExpectValue) {
            push_unique_thread(out, src);
            return;
        }
        const auto& node = arena_->nodes[top.schema_id];
        if (!node.has_combinator) {
            if (node.type_mask != 0) {
                push_unique_thread(out, src);
            }
            return;
        }
        const uint32_t gid = node.is_one_of ? next_oneof_id++ : 0u;
        for (size_t bi = 0; bi < node.branches.size(); ++bi) {
            if (out.size() >= json_fsm_detail::kMaxActiveThread) break;
            json_fsm_detail::ParseThread forked = src;
            auto& f = forked.stack.back();
            f.schema_id = node.branches[bi];
            if (node.is_one_of) {
                f.oneof_tags.push_back({gid, static_cast<uint16_t>(bi)});
            }
            expand_combinators(forked, out, next_oneof_id);
        }
    }

    static size_t push_unique_thread(
        std::vector<json_fsm_detail::ParseThread>& dst,
        const json_fsm_detail::ParseThread& th)
    {
        for (size_t i = 0; i < dst.size(); ++i) {
            if (dst[i] == th) return i;
        }
        if (dst.size() >= json_fsm_detail::kMaxActiveThread) return dst.size();
        dst.push_back(th);
        return dst.size() - 1u;
    }

    // Completes the current top-of-stack value frame and transitions its parent frame (or root to Done).
    static bool complete_top_value(json_fsm_detail::ParseThread& th) {
        using json_fsm_detail::FramePhase;
        if (th.stack.empty()) return false;
        if (th.stack.size() == 1u) {
            auto& root = th.stack.back();
            root.phase = FramePhase::Done;
            root.cur_str.clear();
            root.cur_num.clear();
            root.cur_key.clear();
            root.utf8_buf.clear();
            return true;
        }
        th.stack.pop_back();
        auto& parent = th.stack.back();
        if (parent.phase == FramePhase::ArrAfterOpen || parent.phase == FramePhase::ArrAfterComma) {
            parent.phase = FramePhase::ArrAfterValue;
            return true;
        }
        if (parent.phase == FramePhase::ObjAfterKey) {
            parent.phase = FramePhase::ObjAfterValue;
            parent.active_prop_schema = json_fsm_detail::kInvalidNodeId;
            return true;
        }
        return false;
    }

    // Canonicalizes unconstrained counters in a frame so repeated states collapse to a single cache key.
    void normalize_frame(json_fsm_detail::Frame& f) const {
        const auto& node = arena_->nodes[f.schema_id];
        if (f.phase == json_fsm_detail::FramePhase::InString) {
            if (node.min_length == 0 && node.max_length < 0) {
                f.str_char_count = 0;
            } else if (node.max_length < 0 && f.str_char_count > node.min_length) {
                f.str_char_count = node.min_length;
            }
        } else if (f.phase == json_fsm_detail::FramePhase::ArrAfterValue ||
                   f.phase == json_fsm_detail::FramePhase::ArrAfterComma) {
            const int32_t cap = (std::max)(
                node.min_items,
                static_cast<int32_t>(node.prefix_items.size()));
            if (node.max_items < 0 && f.elem_count > cap) {
                f.elem_count = cap + 1;
            }
        }
    }

    // Steps a single UTF-8 byte inside a string or object key (handles multi-byte UTF-8 validity).
    // Returns: 0 = invalid byte, 1 = incomplete multi-byte sequence (keep reading), 2 = complete codepoint ready.
    static int step_utf8_byte(json_fsm_detail::Frame& f, unsigned char c, bool record_bytes) {
        if (f.utf8_rem == 0) {
            if (c < 0x20u) return 0; // RFC 8259 forbids unescaped control characters
            if (c < 0x80u) {
                if (record_bytes) {
                    f.utf8_buf.assign(1, static_cast<char>(c));
                }
                return 2;
            }
            if (c >= 0xC2u && c <= 0xDFu) {
                f.utf8_rem = 1;
                f.utf8_b0 = c;
                f.utf8_expect_b1 = 0;
                if (record_bytes) f.utf8_buf.assign(1, static_cast<char>(c));
                return 1;
            }
            if (c >= 0xE0u && c <= 0xEFu) {
                f.utf8_rem = 2;
                f.utf8_b0 = c;
                f.utf8_expect_b1 = 1;
                if (record_bytes) f.utf8_buf.assign(1, static_cast<char>(c));
                return 1;
            }
            if (c >= 0xF0u && c <= 0xF4u) {
                f.utf8_rem = 3;
                f.utf8_b0 = c;
                f.utf8_expect_b1 = 1;
                if (record_bytes) f.utf8_buf.assign(1, static_cast<char>(c));
                return 1;
            }
            return 0; // invalid lead byte (0x80..0xC1 or 0xF5..0xFF)
        }
        // Continuation byte
        if ((c & 0xC0u) != 0x80u) return 0;
        if (f.utf8_expect_b1) {
            if (f.utf8_b0 == 0xE0u && c < 0xA0u) return 0;
            if (f.utf8_b0 == 0xEDu && c > 0x9Fu) return 0; // UTF-16 surrogates forbidden in UTF-8
            if (f.utf8_b0 == 0xF0u && c < 0x90u) return 0;
            if (f.utf8_b0 == 0xF4u && c > 0x8Fu) return 0; // > U+10FFFF
            f.utf8_expect_b1 = 0;
        }
        if (record_bytes) f.utf8_buf.push_back(static_cast<char>(c));
        --f.utf8_rem;
        if (f.utf8_rem == 0) {
            f.utf8_b0 = 0;
            return 2;
        }
        return 1;
    }

    struct OneOfCompletionRec {
        uint32_t group_id   = 0;
        uint16_t branch_idx = 0;
        size_t   depth      = 0;
        size_t   thread_idx = 0;
    };

    // Steps one ParseThread by one byte, appending resulting valid thread(s) into `next_threads`.
    void step_thread_byte(
        json_fsm_detail::ParseThread th,
        unsigned char c,
        std::vector<json_fsm_detail::ParseThread>& next_threads,
        std::vector<OneOfCompletionRec>& oneof_recs,
        uint32_t& next_oneof_id,
        const std::vector<json_fsm_detail::OneOfTag>* pending_oo_tags = nullptr,
        size_t   pending_oo_depth = 0) const
    {
        using namespace json_fsm_detail;
        if (th.stack.empty()) return;

        auto emit_thread = [&](const ParseThread& t,
                               const std::vector<OneOfTag>* oo_tags = nullptr,
                               size_t ood = 0) {
            const size_t idx = push_unique_thread(next_threads, t);
            if (idx < next_threads.size()) {
                if (pending_oo_tags) {
                    for (const auto& tg : *pending_oo_tags) {
                        oneof_recs.push_back({tg.group_id, tg.branch_idx, pending_oo_depth, idx});
                    }
                }
                if (oo_tags) {
                    for (const auto& tg : *oo_tags) {
                        oneof_recs.push_back({tg.group_id, tg.branch_idx, ood, idx});
                    }
                }
            }
        };

        Frame& f = th.stack.back();
        const SchemaNode& node = arena_->nodes[f.schema_id];

        switch (f.phase) {
            case FramePhase::Done:
                if (is_json_ws(c)) {
                    emit_thread(th);
                }
                return;

            case FramePhase::ExpectValue: {
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == '{' && (node.type_mask & kTypeObject)) {
                    f.phase = FramePhase::ObjAfterOpen;
                    f.seen_props_lo = 0;
                    f.seen_props_hi.clear();
                    f.cur_key.clear();
                    emit_thread(th);
                    return;
                }
                if (c == '[' && (node.type_mask & kTypeArray)) {
                    f.phase = FramePhase::ArrAfterOpen;
                    f.elem_count = 0;
                    emit_thread(th);
                    return;
                }
                if (c == '"' && (node.type_mask & kTypeString)) {
                    f.phase = FramePhase::InString;
                    f.str_char_count = 0;
                    f.utf8_rem = 0;
                    f.utf8_b0 = 0;
                    f.utf8_expect_b1 = 0;
                    f.cur_str.clear();
                    f.utf8_buf.clear();
                    normalize_frame(f);
                    emit_thread(th);
                    return;
                }
                if (c == 't' && (node.type_mask & kTypeBool) && node.allow_true) {
                    f.phase = FramePhase::InLiteral;
                    f.lit_kind = LiteralKind::True;
                    f.lit_pos = 1;
                    emit_thread(th);
                    return;
                }
                if (c == 'f' && (node.type_mask & kTypeBool) && node.allow_false) {
                    f.phase = FramePhase::InLiteral;
                    f.lit_kind = LiteralKind::False;
                    f.lit_pos = 1;
                    emit_thread(th);
                    return;
                }
                if (c == 'n' && (node.type_mask & kTypeNull)) {
                    f.phase = FramePhase::InLiteral;
                    f.lit_kind = LiteralKind::Null;
                    f.lit_pos = 1;
                    emit_thread(th);
                    return;
                }
                if ((node.type_mask & (kTypeNumber | kTypeInteger)) &&
                    (c == '-' || (c >= '0' && c <= '9'))) {
                    const bool int_only = ((node.type_mask & kTypeNumber) == 0);
                    f.num_integer_only = int_only;
                    f.cur_num.clear();
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    if (c == '-')      f.phase = FramePhase::NumAfterMinus;
                    else if (c == '0') f.phase = FramePhase::NumZero;
                    else               f.phase = FramePhase::NumIntDigits;
                    emit_thread(th);
                    return;
                }
                return;
            }

            // -----------------------------------------------------------------
            // Literal: true / false / null
            // -----------------------------------------------------------------
            case FramePhase::InLiteral: {
                const char* target = (f.lit_kind == LiteralKind::True)  ? "true"
                                   : (f.lit_kind == LiteralKind::False) ? "false"
                                   : "null";
                const size_t tlen = (f.lit_kind == LiteralKind::False) ? 5u : 4u;
                if (f.lit_pos >= tlen || static_cast<char>(c) != target[f.lit_pos]) return;
                ++f.lit_pos;
                if (f.lit_pos == tlen) {
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    normalize_frame(th.stack.back());
                    emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                } else {
                    emit_thread(th);
                }
                return;
            }

            // -----------------------------------------------------------------
            // String value
            // -----------------------------------------------------------------
            case FramePhase::InString: {
                if (f.utf8_rem == 0) {
                    if (c == '"') {
                        if (f.str_char_count < node.min_length) return;
                        if (node.has_str_enum && !str_enum_exact_match(node, f.cur_str)) return;
                        const auto oo_tags = f.oneof_tags;
                        if (!complete_top_value(th)) return;
                        normalize_frame(th.stack.back());
                        emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                        return;
                    }
                    if (node.max_length >= 0 && f.str_char_count >= node.max_length) {
                        return; // Only closing '"' was legal
                    }
                    if (c == '\\') {
                        if (node.has_str_enum && !any_str_enum_strictly_longer(node, f.cur_str)) {
                            return;
                        }
                        f.phase = FramePhase::InStringEscape;
                        emit_thread(th);
                        return;
                    }
                }
                const bool need_buf = node.has_str_enum;
                const int rc = step_utf8_byte(f, c, need_buf);
                if (rc == 0) return;
                if (need_buf) {
                    std::string candidate = f.cur_str + f.utf8_buf;
                    if (!any_str_enum_has_prefix(node, candidate)) return;
                    if (rc == 2) {
                        f.cur_str = std::move(candidate);
                        f.utf8_buf.clear();
                    }
                }
                if (rc == 2) {
                    ++f.str_char_count;
                    normalize_frame(f);
                }
                emit_thread(th);
                return;
            }

            case FramePhase::InStringEscape: {
                if (c == 'u') {
                    f.phase = FramePhase::InStringUnicode;
                    f.hex_count = 0;
                    f.hex_accum = 0;
                    emit_thread(th);
                    return;
                }
                char decoded = 0;
                if (!decode_escaped_simple(c, decoded)) return;
                if (node.has_str_enum) {
                    f.cur_str.push_back(decoded);
                    if (!any_str_enum_has_prefix(node, f.cur_str)) return;
                }
                f.phase = FramePhase::InString;
                ++f.str_char_count;
                normalize_frame(f);
                emit_thread(th);
                return;
            }

            case FramePhase::InStringUnicode: {
                const int nib = hex_nibble(c);
                if (nib < 0) return;
                f.hex_accum = static_cast<uint16_t>((f.hex_accum << 4) | static_cast<uint16_t>(nib));
                ++f.hex_count;
                // Reject lone low-surrogate prefix 0xDC..0xDF immediately at digit 2 (prevents dead ends!)
                if (f.hex_count == 2 && (f.hex_accum >= 0xDCu && f.hex_accum <= 0xDFu)) return;
                if (node.has_str_enum &&
                    !any_str_enum_matches_u16_hex(node, f.cur_str, f.hex_accum, f.hex_count, /*low_surrogate=*/false)) {
                    return;
                }
                if (f.hex_count < 4) {
                    emit_thread(th);
                    return;
                }
                const uint16_t cp = f.hex_accum;
                f.hex_count = 0;
                f.hex_accum = 0;
                if (cp >= 0xDC00u && cp <= 0xDFFFu) return; // lone low surrogate forbidden
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    f.high_surrogate = cp;
                    f.phase = FramePhase::InStringSurrSlash;
                    emit_thread(th);
                    return;
                }
                if (node.has_str_enum) {
                    append_utf8_cp(cp, f.cur_str);
                    if (!any_str_enum_has_prefix(node, f.cur_str)) return;
                }
                f.phase = FramePhase::InString;
                ++f.str_char_count;
                normalize_frame(f);
                emit_thread(th);
                return;
            }

            case FramePhase::InStringSurrSlash:
                if (c != '\\') return;
                f.phase = FramePhase::InStringSurrU;
                emit_thread(th);
                return;

            case FramePhase::InStringSurrU:
                if (c != 'u') return;
                f.phase = FramePhase::InStringSurrHex;
                f.hex_count = 0;
                f.hex_accum = 0;
                emit_thread(th);
                return;

            case FramePhase::InStringSurrHex: {
                const int nib = hex_nibble(c);
                if (nib < 0) return;
                f.hex_accum = static_cast<uint16_t>((f.hex_accum << 4) | static_cast<uint16_t>(nib));
                ++f.hex_count;
                // Low surrogate MUST be in 0xDC00..0xDFFF (prune early at digits 1 and 2!)
                if (f.hex_count == 1 && f.hex_accum != 0xDu) return;
                if (f.hex_count == 2 && (f.hex_accum < 0xDCu || f.hex_accum > 0xDFu)) return;
                if (node.has_str_enum &&
                    !any_str_enum_matches_u16_hex(node, f.cur_str, f.hex_accum, f.hex_count, /*low_surrogate=*/true)) {
                    return;
                }
                if (f.hex_count < 4) {
                    emit_thread(th);
                    return;
                }
                const uint16_t lo = f.hex_accum;
                f.hex_count = 0;
                f.hex_accum = 0;
                if (lo < 0xDC00u || lo > 0xDFFFu) return;
                const uint32_t full_cp = 0x10000u + (((static_cast<uint32_t>(f.high_surrogate) - 0xD800u) << 10) |
                                                     (static_cast<uint32_t>(lo) - 0xDC00u));
                f.high_surrogate = 0;
                if (node.has_str_enum) {
                    append_utf8_cp(full_cp, f.cur_str);
                    if (!any_str_enum_has_prefix(node, f.cur_str)) return;
                }
                f.phase = FramePhase::InString;
                ++f.str_char_count;
                normalize_frame(f);
                emit_thread(th);
                return;
            }

            // -----------------------------------------------------------------
            // Number / Integer value
            // -----------------------------------------------------------------
            case FramePhase::NumAfterMinus:
                if (c == '0') {
                    f.phase = FramePhase::NumZero;
                    if (node.has_num_enum) {
                        f.cur_num.push_back('0');
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                } else if (c >= '1' && c <= '9') {
                    f.phase = FramePhase::NumIntDigits;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                }
                return;

            case FramePhase::NumZero:
                if (!f.num_integer_only && c == '.') {
                    f.phase = FramePhase::NumFracStart;
                    if (node.has_num_enum) {
                        f.cur_num.push_back('.');
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (!f.num_integer_only && (c == 'e' || c == 'E')) {
                    f.phase = FramePhase::NumExpStart;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (node.has_num_enum && !num_enum_exact_match(node, f.cur_num)) return;
                {
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    step_thread_byte(std::move(th), c, next_threads, oneof_recs, next_oneof_id,
                                     oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                }
                return;

            case FramePhase::NumIntDigits:
                if (c >= '0' && c <= '9') {
                    if (node.has_num_enum) {
                        if (f.cur_num.size() >= 64u) return;
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (!f.num_integer_only && c == '.') {
                    f.phase = FramePhase::NumFracStart;
                    if (node.has_num_enum) {
                        f.cur_num.push_back('.');
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (!f.num_integer_only && (c == 'e' || c == 'E')) {
                    f.phase = FramePhase::NumExpStart;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (node.has_num_enum && !num_enum_exact_match(node, f.cur_num)) return;
                {
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    step_thread_byte(std::move(th), c, next_threads, oneof_recs, next_oneof_id,
                                     oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                }
                return;

            case FramePhase::NumFracStart:
                if (c >= '0' && c <= '9') {
                    f.phase = FramePhase::NumFracDigits;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                }
                return;

            case FramePhase::NumFracDigits:
                if (c >= '0' && c <= '9') {
                    if (node.has_num_enum) {
                        if (f.cur_num.size() >= 64u) return;
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (c == 'e' || c == 'E') {
                    f.phase = FramePhase::NumExpStart;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (node.has_num_enum && !num_enum_exact_match(node, f.cur_num)) return;
                {
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    step_thread_byte(std::move(th), c, next_threads, oneof_recs, next_oneof_id,
                                     oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                }
                return;

            case FramePhase::NumExpStart:
                if (c == '+' || c == '-') {
                    f.phase = FramePhase::NumExpSign;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                } else if (c >= '0' && c <= '9') {
                    f.phase = FramePhase::NumExpDigits;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                }
                return;

            case FramePhase::NumExpSign:
                if (c >= '0' && c <= '9') {
                    f.phase = FramePhase::NumExpDigits;
                    if (node.has_num_enum) {
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                }
                return;

            case FramePhase::NumExpDigits:
                if (c >= '0' && c <= '9') {
                    if (node.has_num_enum) {
                        if (f.cur_num.size() >= 64u) return;
                        f.cur_num.push_back(static_cast<char>(c));
                        if (!any_num_enum_has_prefix(node, f.cur_num, f.num_integer_only)) return;
                    }
                    emit_thread(th);
                    return;
                }
                if (node.has_num_enum && !num_enum_exact_match(node, f.cur_num)) return;
                {
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    step_thread_byte(std::move(th), c, next_threads, oneof_recs, next_oneof_id,
                                     oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                }
                return;

            // -----------------------------------------------------------------
            // Array
            // -----------------------------------------------------------------
            case FramePhase::ArrAfterOpen:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == ']') {
                    if (f.elem_count < node.min_items) return;
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    normalize_frame(th.stack.back());
                    emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                    return;
                }
                {
                    if (node.max_items >= 0 && f.elem_count >= node.max_items) return;
                    uint32_t child_schema = arena_->any_id;
                    if (static_cast<size_t>(f.elem_count) < node.prefix_items.size()) {
                        child_schema = node.prefix_items[static_cast<size_t>(f.elem_count)];
                    } else if (!node.allow_extra_items) {
                        return;
                    } else if (node.items_schema != kInvalidNodeId) {
                        child_schema = node.items_schema;
                    }
                    if (th.stack.size() >= kMaxStackDepth) return;
                    f.elem_count += 1;
                    Frame child;
                    child.schema_id = child_schema;
                    child.phase = FramePhase::ExpectValue;
                    th.stack.push_back(std::move(child));
                    std::vector<ParseThread> expanded;
                    expand_combinators(th, expanded, next_oneof_id);
                    for (auto& et : expanded) {
                        step_thread_byte(std::move(et), c, next_threads, oneof_recs, next_oneof_id);
                    }
                }
                return;

            case FramePhase::ArrAfterValue:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == ']') {
                    if (f.elem_count < node.min_items) return;
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    normalize_frame(th.stack.back());
                    emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                    return;
                }
                if (c == ',') {
                    if (node.max_items >= 0 && f.elem_count >= node.max_items) return;
                    if (static_cast<size_t>(f.elem_count) >= node.prefix_items.size() && !node.allow_extra_items) {
                        return;
                    }
                    f.phase = FramePhase::ArrAfterComma;
                    normalize_frame(f);
                    emit_thread(th);
                    return;
                }
                return;

            case FramePhase::ArrAfterComma:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                {
                    if (node.max_items >= 0 && f.elem_count >= node.max_items) return;
                    uint32_t child_schema = arena_->any_id;
                    if (static_cast<size_t>(f.elem_count) < node.prefix_items.size()) {
                        child_schema = node.prefix_items[static_cast<size_t>(f.elem_count)];
                    } else if (!node.allow_extra_items) {
                        return;
                    } else if (node.items_schema != kInvalidNodeId) {
                        child_schema = node.items_schema;
                    }
                    if (th.stack.size() >= kMaxStackDepth) return;
                    f.elem_count += 1;
                    Frame child;
                    child.schema_id = child_schema;
                    child.phase = FramePhase::ExpectValue;
                    th.stack.push_back(std::move(child));
                    std::vector<ParseThread> expanded;
                    expand_combinators(th, expanded, next_oneof_id);
                    for (auto& et : expanded) {
                        step_thread_byte(std::move(et), c, next_threads, oneof_recs, next_oneof_id);
                    }
                }
                return;

            // -----------------------------------------------------------------
            // Object
            // -----------------------------------------------------------------
            case FramePhase::ObjAfterOpen:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == '}') {
                    if (!all_required_seen(f, node)) return;
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    normalize_frame(th.stack.back());
                    emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                    return;
                }
                if (c == '"') {
                    if (!node.additional_props_allowed && !has_any_unseen_declared_prop(f, node)) {
                        return;
                    }
                    f.phase = FramePhase::ObjInKey;
                    f.cur_key.clear();
                    f.utf8_rem = 0;
                    f.utf8_b0 = 0;
                    f.utf8_expect_b1 = 0;
                    f.utf8_buf.clear();
                    emit_thread(th);
                    return;
                }
                return;

            case FramePhase::ObjInKey: {
                if (f.utf8_rem == 0) {
                    if (c == '"') {
                        size_t match_idx = node.properties.size();
                        for (size_t i = 0; i < node.properties.size(); ++i) {
                            if (node.properties[i].name == f.cur_key) {
                                match_idx = i;
                                break;
                            }
                        }
                        if (match_idx < node.properties.size()) {
                            if (is_prop_seen(f, match_idx)) return;
                            mark_prop_seen(f, match_idx);
                            f.active_prop_schema = node.properties[match_idx].schema_id;
                        } else {
                            if (!node.additional_props_allowed) return;
                            f.active_prop_schema = (node.additional_props_schema != kInvalidNodeId)
                                ? node.additional_props_schema
                                : arena_->any_id;
                        }
                        f.cur_key.clear();
                        f.utf8_buf.clear();
                        f.phase = FramePhase::ObjAfterKey;
                        emit_thread(th);
                        return;
                    }
                    if (c == '\\') {
                        if (!node.additional_props_allowed &&
                            !any_unseen_prop_strictly_longer(f, node, f.cur_key)) {
                            return;
                        }
                        f.phase = FramePhase::ObjInKeyEscape;
                        emit_thread(th);
                        return;
                    }
                }
                const int rc = step_utf8_byte(f, c, /*record_bytes=*/true);
                if (rc == 0) return;
                std::string candidate = f.cur_key + f.utf8_buf;
                if (!node.additional_props_allowed && !any_unseen_prop_has_prefix(f, node, candidate)) {
                    return;
                }
                if (rc == 2) {
                    f.cur_key = std::move(candidate);
                    f.utf8_buf.clear();
                }
                emit_thread(th);
                return;
            }

            case FramePhase::ObjInKeyEscape: {
                if (c == 'u') {
                    f.phase = FramePhase::ObjInKeyUnicode;
                    f.hex_count = 0;
                    f.hex_accum = 0;
                    emit_thread(th);
                    return;
                }
                char decoded = 0;
                if (!decode_escaped_simple(c, decoded)) return;
                f.cur_key.push_back(decoded);
                if (!node.additional_props_allowed && !any_unseen_prop_has_prefix(f, node, f.cur_key)) {
                    return;
                }
                f.phase = FramePhase::ObjInKey;
                emit_thread(th);
                return;
            }

            case FramePhase::ObjInKeyUnicode: {
                const int nib = hex_nibble(c);
                if (nib < 0) return;
                f.hex_accum = static_cast<uint16_t>((f.hex_accum << 4) | static_cast<uint16_t>(nib));
                ++f.hex_count;
                if (f.hex_count == 2 && (f.hex_accum >= 0xDCu && f.hex_accum <= 0xDFu)) return;
                if (!node.additional_props_allowed &&
                    !any_unseen_prop_matches_u16_hex(f, node, f.cur_key, f.hex_accum, f.hex_count, /*low_surrogate=*/false)) {
                    return;
                }
                if (f.hex_count < 4) {
                    emit_thread(th);
                    return;
                }
                const uint16_t cp = f.hex_accum;
                f.hex_count = 0;
                f.hex_accum = 0;
                if (cp >= 0xDC00u && cp <= 0xDFFFu) return;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    f.high_surrogate = cp;
                    f.phase = FramePhase::ObjInKeySurrSlash;
                    emit_thread(th);
                    return;
                }
                append_utf8_cp(cp, f.cur_key);
                if (!node.additional_props_allowed && !any_unseen_prop_has_prefix(f, node, f.cur_key)) {
                    return;
                }
                f.phase = FramePhase::ObjInKey;
                emit_thread(th);
                return;
            }

            case FramePhase::ObjInKeySurrSlash:
                if (c != '\\') return;
                f.phase = FramePhase::ObjInKeySurrU;
                emit_thread(th);
                return;

            case FramePhase::ObjInKeySurrU:
                if (c != 'u') return;
                f.phase = FramePhase::ObjInKeySurrHex;
                f.hex_count = 0;
                f.hex_accum = 0;
                emit_thread(th);
                return;

            case FramePhase::ObjInKeySurrHex: {
                const int nib = hex_nibble(c);
                if (nib < 0) return;
                f.hex_accum = static_cast<uint16_t>((f.hex_accum << 4) | static_cast<uint16_t>(nib));
                ++f.hex_count;
                if (f.hex_count == 1 && f.hex_accum != 0xDu) return;
                if (f.hex_count == 2 && (f.hex_accum < 0xDCu || f.hex_accum > 0xDFu)) return;
                if (!node.additional_props_allowed &&
                    !any_unseen_prop_matches_u16_hex(f, node, f.cur_key, f.hex_accum, f.hex_count, /*low_surrogate=*/true)) {
                    return;
                }
                if (f.hex_count < 4) {
                    emit_thread(th);
                    return;
                }
                const uint16_t lo = f.hex_accum;
                f.hex_count = 0;
                f.hex_accum = 0;
                if (lo < 0xDC00u || lo > 0xDFFFu) return;
                const uint32_t full_cp = 0x10000u + (((static_cast<uint32_t>(f.high_surrogate) - 0xD800u) << 10) |
                                                     (static_cast<uint32_t>(lo) - 0xDC00u));
                f.high_surrogate = 0;
                append_utf8_cp(full_cp, f.cur_key);
                if (!node.additional_props_allowed && !any_unseen_prop_has_prefix(f, node, f.cur_key)) {
                    return;
                }
                f.phase = FramePhase::ObjInKey;
                emit_thread(th);
                return;
            }

            case FramePhase::ObjAfterKey:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == ':') {
                    if (th.stack.size() >= kMaxStackDepth) return;
                    Frame child;
                    child.schema_id = (f.active_prop_schema != kInvalidNodeId) ? f.active_prop_schema : arena_->any_id;
                    child.phase = FramePhase::ExpectValue;
                    th.stack.push_back(std::move(child));
                    expand_combinators(th, next_threads, next_oneof_id);
                    return;
                }
                return;

            case FramePhase::ObjAfterValue:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == '}') {
                    if (!all_required_seen(f, node)) return;
                    const auto oo_tags = f.oneof_tags;
                    if (!complete_top_value(th)) return;
                    normalize_frame(th.stack.back());
                    emit_thread(th, oo_tags.empty() ? nullptr : &oo_tags, th.stack.size());
                    return;
                }
                if (c == ',') {
                    if (!node.additional_props_allowed && !has_any_unseen_declared_prop(f, node)) {
                        return;
                    }
                    f.phase = FramePhase::ObjAfterComma;
                    emit_thread(th);
                    return;
                }
                return;

            case FramePhase::ObjAfterComma:
                if (is_json_ws(c)) {
                    emit_thread(th);
                    return;
                }
                if (c == '"') {
                    if (!node.additional_props_allowed && !has_any_unseen_declared_prop(f, node)) {
                        return;
                    }
                    f.phase = FramePhase::ObjInKey;
                    f.cur_key.clear();
                    f.utf8_rem = 0;
                    f.utf8_b0 = 0;
                    f.utf8_expect_b1 = 0;
                    f.utf8_buf.clear();
                    emit_thread(th);
                    return;
                }
                return;
        }
    }

    bool verify_exact_token_bytes(const std::vector<int32_t>& ids, std::string_view expected) const noexcept {
        if (ids.empty() || !vocab_idx_) return false;
        size_t pos = 0;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= vocab_idx_->vocab_size) return false;
            const size_t uid = static_cast<size_t>(id);
            if (vocab_idx_->is_eos[uid] || vocab_idx_->is_special[uid]) return false;
            const std::string_view raw = vocab_idx_->token_bytes(id);
            if (raw.empty() || pos + raw.size() > expected.size()) return false;
            if (std::memcmp(raw.data(), expected.data() + pos, raw.size()) != 0) return false;
            pos += raw.size();
        }
        return pos == expected.size();
    }

    static void observe_style_byte(JsonFsmSnapshot& st, unsigned char c) noexcept {
        if (st.thinking_phase != json_fsm_detail::ThinkingPhase::JsonActive ||
            st.threads.size() != 1u || st.threads[0].stack.empty()) {
            return;
        }
        auto& sy = st.style;
        const auto& stack = st.threads[0].stack;
        const auto phase = stack.back().phase;
        using json_fsm_detail::FramePhase;

        if (sy.pending_kind == 4u) {
            if (c == ' ') {
                if (sy.nl_spaces < 32u) ++sy.nl_spaces;
                return;
            }
            if (c == '\r') return;
            if (c == '\n') {
                sy.nl_spaces = 0;
                return;
            }
            const size_t depth = stack.size();
            if (depth >= 1u && sy.nl_spaces > 0u) {
                const uint8_t step = static_cast<uint8_t>((sy.nl_spaces + depth / 2u) / depth);
                sy.indent_step = (step < 1u) ? 1u : ((step > 8u) ? 8u : step);
            }
            sy.pending_kind = 0u;
        } else if (sy.pending_kind == 1u) { // just saw ':'
            if (!sy.seen_colon) {
                if (c == ' ') {
                    sy.seen_colon = 1u;
                    sy.colon_space = 1u;
                    sy.pending_kind = 0u;
                } else if (!json_fsm_detail::is_json_ws(c)) {
                    sy.seen_colon = 1u;
                    sy.colon_space = 0u;
                    sy.pending_kind = 0u;
                }
            } else {
                sy.pending_kind = 0u;
            }
        } else if (sy.pending_kind == 2u) { // just saw ','
            if (!sy.seen_comma) {
                if (c == '\n') {
                    sy.seen_comma = 1u;
                    sy.pretty_nl = 1u;
                    sy.pending_kind = 4u;
                    sy.nl_spaces = 0u;
                    return;
                } else if (c == ' ') {
                    sy.seen_comma = 1u;
                    sy.comma_space = 1u;
                    sy.pending_kind = 0u;
                } else if (!json_fsm_detail::is_json_ws(c)) {
                    sy.seen_comma = 1u;
                    sy.comma_space = 0u;
                    sy.pending_kind = 0u;
                }
            } else {
                sy.pending_kind = 0u;
            }
        } else if (sy.pending_kind == 3u) { // just saw '{' or '['
            if (!sy.seen_open) {
                if (c == '\n') {
                    sy.seen_open = 1u;
                    sy.pretty_nl = 1u;
                    sy.pending_kind = 4u;
                    sy.nl_spaces = 0u;
                    return;
                } else if (!json_fsm_detail::is_json_ws(c)) {
                    sy.seen_open = 1u;
                    sy.pretty_nl = 0u;
                    sy.pending_kind = 0u;
                }
            } else {
                sy.pending_kind = 0u;
            }
        }

        if (phase == FramePhase::ObjAfterKey && c == ':') {
            sy.pending_kind = 1u;
        } else if ((phase == FramePhase::ObjAfterValue || phase == FramePhase::ArrAfterValue) && c == ',') {
            sy.pending_kind = 2u;
        } else if (phase == FramePhase::ExpectValue && (c == '{' || c == '[')) {
            sy.pending_kind = 3u;
        }
    }

    bool step_state_byte(JsonFsmSnapshot& st, unsigned char c) const {
        if (st.dead || st.finished_eos) {
            st.dead = true;
            return false;
        }
        // Handle `<think>...</think>` prefix via O(1) amortized KMP matcher
        if (st.thinking_phase == json_fsm_detail::ThinkingPhase::InThinking) {
            size_t j = st.think_match_pos;
            while (j > 0 && static_cast<char>(c) != end_think_str_[j]) {
                j = think_kmp_[j - 1];
            }
            if (static_cast<char>(c) == end_think_str_[j]) {
                ++j;
            }
            if (j == end_think_str_.size()) {
                st.thinking_phase = json_fsm_detail::ThinkingPhase::JsonActive;
                st.think_match_pos = 0;
            } else {
                st.think_match_pos = j;
            }
            return true;
        }

        observe_style_byte(st, c);

        // Advance all active parse threads by byte `c`, enforcing exact `oneOf` completion uniqueness
        std::vector<json_fsm_detail::ParseThread> next_threads;
        next_threads.reserve(st.threads.size() + 2u);
        std::vector<OneOfCompletionRec> oneof_recs;

        for (const auto& th : st.threads) {
            step_thread_byte(th, c, next_threads, oneof_recs, st.next_oneof_id);
        }

        // Prune conflicting `oneOf` completions (when >= 2 distinct branches of the same oneOf group complete simultaneously)
        if (oneof_recs.size() >= 2u) {
            std::vector<uint8_t> drop(next_threads.size(), 0);
            for (size_t i = 0; i < oneof_recs.size(); ++i) {
                for (size_t j = i + 1; j < oneof_recs.size(); ++j) {
                    if (oneof_recs[i].group_id == oneof_recs[j].group_id &&
                        oneof_recs[i].depth == oneof_recs[j].depth &&
                        oneof_recs[i].branch_idx != oneof_recs[j].branch_idx) {
                        drop[oneof_recs[i].thread_idx] = 1;
                        drop[oneof_recs[j].thread_idx] = 1;
                    }
                }
            }
            size_t w = 0;
            for (size_t i = 0; i < next_threads.size(); ++i) {
                if (!drop[i]) {
                    if (w != i) next_threads[w] = std::move(next_threads[i]);
                    ++w;
                }
            }
            next_threads.resize(w);
        }

        st.threads = std::move(next_threads);
        if (st.threads.empty()) {
            st.dead = true;
            return false;
        }
        return true;
    }

    bool is_state_accepting(const JsonFsmSnapshot& st) const {
        if (st.dead || st.finished_eos) return false;
        if (st.thinking_phase == json_fsm_detail::ThinkingPhase::InThinking) return false;

        // Collect all accepting root threads and track distinct accepting branch_idx per oneOf group_id.
        std::vector<const json_fsm_detail::Frame*> acc_frames;
        std::unordered_map<uint32_t, std::unordered_set<uint16_t>> group_branches;
        for (const auto& th : st.threads) {
            if (th.stack.size() != 1u) continue;
            const auto& f = th.stack.back();
            bool acc = false;
            if (f.phase == json_fsm_detail::FramePhase::Done) {
                acc = true;
            } else if (is_accepting_num_phase(f.phase)) {
                const auto& node = arena_->nodes[f.schema_id];
                if (!node.has_num_enum || num_enum_exact_match(node, f.cur_num)) {
                    acc = true;
                }
            }
            if (acc) {
                acc_frames.push_back(&f);
                for (const auto& tg : f.oneof_tags) {
                    group_branches[tg.group_id].insert(tg.branch_idx);
                }
            }
        }
        // Accept iff at least one accepting root thread has ALL its oneOf scopes satisfied uniquely (size == 1).
        for (const auto* fp : acc_frames) {
            bool valid = true;
            for (const auto& tg : fp->oneof_tags) {
                if (group_branches[tg.group_id].size() != 1u) {
                    valid = false;
                    break;
                }
            }
            if (valid) return true;
        }
        return false;
    }

    std::string compute_state_key(const JsonFsmSnapshot& st) const {
        std::string key;
        key.reserve(64 + st.threads.size() * 48);
        key.push_back(static_cast<char>(st.thinking_phase));
        key.push_back((st.at_start && opt_open_think_tok_ >= 0) ? 1 : 0);
        key.push_back(st.dead ? 1 : 0);
        key.push_back(st.finished_eos ? 1 : 0);
        if (st.thinking_phase == json_fsm_detail::ThinkingPhase::InThinking) {
            const uint32_t mp = static_cast<uint32_t>(st.think_match_pos);
            key.push_back(static_cast<char>(mp & 0xFFu));
            key.push_back(static_cast<char>((mp >> 8) & 0xFFu));
            key.push_back(static_cast<char>((mp >> 16) & 0xFFu));
            key.push_back(static_cast<char>((mp >> 24) & 0xFFu));
            return key;
        }
        const uint32_t nt = static_cast<uint32_t>(st.threads.size());
        key.push_back(static_cast<char>(nt & 0xFFu));
        for (const auto& th : st.threads) {
            key.push_back(static_cast<char>(th.stack.size() & 0xFFu));
            for (const auto& f : th.stack) {
                f.append_key_bytes(key);
            }
        }
        return key;
    }

    // Detects the ultra-hot unconstrained InString state (single thread, utf8_rem==0, no length/enum limit)
    // so 95%+ of vocabulary tokens are bit-set via memcpy of `safe_str_ascii_mask` in O(1)!
    bool is_unconstrained_in_string(const JsonFsmSnapshot& st) const noexcept {
        if (st.dead || st.finished_eos ||
            st.thinking_phase != json_fsm_detail::ThinkingPhase::JsonActive ||
            st.threads.size() != 1u || st.threads[0].stack.empty()) {
            return false;
        }
        const auto& f = st.threads[0].stack.back();
        if (f.phase != json_fsm_detail::FramePhase::InString || f.utf8_rem != 0) {
            return false;
        }
        const auto& node = arena_->nodes[f.schema_id];
        return !node.has_str_enum && node.max_length < 0;
    }

    size_t compute_allowed_mask_for_state(
        const JsonFsmSnapshot& st,
        const json_fsm_detail::VocabIndex& vidx,
        std::vector<uint32_t>& bitmask_out,
        int32_t* single_tok_out = nullptr) const
    {
        const size_t vsz = vidx.vocab_size;
        const size_t n_words = (vsz + 31u) / 32u;
        if (single_tok_out) *single_tok_out = -1;
        if (st.dead || st.finished_eos) {
            bitmask_out.assign(n_words, 0u);
            return 0;
        }

        const std::string skey = compute_state_key(st);
        size_t allowed_cnt = 0;
        int32_t cached_single = -1;
        if (cache_ && cache_->lookup(skey, bitmask_out, allowed_cnt, &cached_single)) {
            if (single_tok_out) *single_tok_out = cached_single;
            return allowed_cnt;
        }

        bitmask_out.assign(n_words, 0u);
        int32_t last_allowed = -1;
        auto mark_allowed = [&](size_t uid) {
            const uint32_t bit = (1u << (uid & 31u));
            if ((bitmask_out[uid >> 5] & bit) == 0u) {
                bitmask_out[uid >> 5] |= bit;
                ++allowed_cnt;
                last_allowed = static_cast<int32_t>(uid);
            }
        };

        auto can_advance_from = [&](const JsonFsmSnapshot& base, std::string_view raw) -> bool {
            JsonFsmSnapshot probe = base;
            for (unsigned char c : raw) {
                if (!step_state_byte(probe, c)) return false;
            }
            return !probe.dead;
        };

        // Fast path 1: Inside `<think>...</think>` prefix with think_match_pos == 0:
        // Any non-EOS, non-empty token is valid (except tokens that close `</think>` AND have
        // invalid trailing JSON bytes after `</think>`!).
        if (st.thinking_phase == json_fsm_detail::ThinkingPhase::InThinking) {
            const char lead_end = end_think_str_.empty() ? '\0' : end_think_str_[0];
            for (size_t id = 0; id < vsz; ++id) {
                if (vidx.is_eos[id]) continue;
                const std::string_view raw = vidx.token_bytes(static_cast<int32_t>(id));
                if (raw.empty()) continue;
                // Only tokens that could complete `end_think_str_` need byte-level simulation
                const bool could_close =
                    (st.think_match_pos > 0) ||
                    (raw.find(lead_end) != std::string_view::npos);
                if (!could_close || can_advance_from(st, raw)) {
                    mark_allowed(id);
                }
            }
            const int32_t single_tok = (allowed_cnt == 1u) ? last_allowed : -1;
            if (single_tok_out) *single_tok_out = single_tok;
            if (cache_) cache_->insert(skey, bitmask_out, allowed_cnt, single_tok);
            return allowed_cnt;
        }

        // Fast path 2: Unconstrained InString — copy pre-packed safe UTF-8 mask (~97% of vocab!)
        // in O(1) memcpy, then test ONLY the tiny ~3% `non_safe_str_utf8_tokens` subset!
        const bool fast_str = is_unconstrained_in_string(st);
        if (fast_str) {
            bitmask_out = vidx.safe_str_utf8_mask;
            allowed_cnt = vidx.safe_str_utf8_count;
            if (allowed_cnt == 1u) last_allowed = vidx.safe_str_utf8_last;

            std::array<uint8_t, 256> first_byte_ok{};
            std::array<JsonFsmSnapshot, 256> after_first;
            JsonFsmSnapshot probe;
            for (int b = 0; b < 256; ++b) {
                if (vidx.first_byte_buckets[static_cast<size_t>(b)].empty()) continue;
                probe = st;
                if (step_state_byte(probe, static_cast<unsigned char>(b))) {
                    first_byte_ok[static_cast<size_t>(b)] = 1;
                    after_first[static_cast<size_t>(b)] = std::move(probe);
                }
            }
            for (int32_t id : vidx.non_safe_str_utf8_tokens) {
                const size_t uid = static_cast<size_t>(id);
                const std::string_view raw = vidx.token_bytes(id);
                const unsigned char b0 = static_cast<unsigned char>(raw[0]);
                if (!first_byte_ok[b0]) continue;
                if (raw.size() == 1u) {
                    mark_allowed(uid);
                    continue;
                }
                probe = after_first[b0];
                bool ok = true;
                for (size_t k = 1; k < raw.size(); ++k) {
                    if (!step_state_byte(probe, static_cast<unsigned char>(raw[k]))) {
                        ok = false;
                        break;
                    }
                }
                if (ok) mark_allowed(uid);
            }
        } else {
            auto is_ws_loop_state = [](const JsonFsmSnapshot& s) noexcept -> bool {
                if (s.dead || s.finished_eos || s.threads.empty() ||
                    s.thinking_phase != json_fsm_detail::ThinkingPhase::JsonActive) {
                    return false;
                }
                for (const auto& th : s.threads) {
                    if (th.stack.empty()) return false;
                    using json_fsm_detail::FramePhase;
                    switch (th.stack.back().phase) {
                        case FramePhase::ExpectValue:
                        case FramePhase::Done:
                        case FramePhase::ArrAfterOpen:
                        case FramePhase::ArrAfterValue:
                        case FramePhase::ArrAfterComma:
                        case FramePhase::ObjAfterOpen:
                        case FramePhase::ObjAfterKey:
                        case FramePhase::ObjAfterValue:
                        case FramePhase::ObjAfterComma:
                            break;
                        default:
                            return false;
                    }
                }
                return true;
            };
            const bool ws_self_loop = is_ws_loop_state(st);

            JsonFsmSnapshot probe;
            auto compute_b2_filter = [&](const JsonFsmSnapshot& st1, std::array<uint8_t, 256>& b2_ok) {
                b2_ok.fill(0u);
                for (int b2 = 0; b2 < 256; ++b2) {
                    if (b2 < 0x20 && !json_fsm_detail::is_json_ws(static_cast<unsigned char>(b2))) continue;
                    probe = st1;
                    if (step_state_byte(probe, static_cast<unsigned char>(b2))) {
                        b2_ok[static_cast<size_t>(b2)] = 1u;
                    }
                }
            };

            if (ws_self_loop) {
                // Fast path 3: Structural JSON state!
                // Copy pre-packed `ws_only_mask` in O(1), then visit ONLY non-whitespace first bytes
                // and their corresponding `ws_then_byte_buckets[b]` — skips 99.8% of 100K+ space-prefixed tokens!
                bitmask_out = vidx.ws_only_mask;
                allowed_cnt = vidx.ws_only_count;
                if (allowed_cnt == 1u) last_allowed = vidx.ws_only_last;

                std::array<uint8_t, 256> first_byte_ok{};
                std::array<JsonFsmSnapshot, 256> after_first;
                for (int b = 0; b < 256; ++b) {
                    if (json_fsm_detail::is_json_ws(static_cast<unsigned char>(b))) continue;
                    if (vidx.first_byte_buckets[static_cast<size_t>(b)].empty() &&
                        vidx.ws_then_byte_buckets[static_cast<size_t>(b)].empty()) continue;
                    probe = st;
                    if (step_state_byte(probe, static_cast<unsigned char>(b))) {
                        first_byte_ok[static_cast<size_t>(b)] = 1u;
                        after_first[static_cast<size_t>(b)] = std::move(probe);
                    }
                }

                std::array<uint8_t, 256> b2_ok{};
                for (int b = 0; b < 256; ++b) {
                    if (!first_byte_ok[static_cast<size_t>(b)]) continue;
                    const auto& bucket = vidx.first_byte_buckets[static_cast<size_t>(b)];
                    const auto& ws_bucket = vidx.ws_then_byte_buckets[static_cast<size_t>(b)];
                    const JsonFsmSnapshot& st1 = after_first[static_cast<size_t>(b)];
                    const bool use_b2 = (bucket.size() + ws_bucket.size() > 24u);
                    if (use_b2) compute_b2_filter(st1, b2_ok);

                    for (int32_t id : bucket) {
                        const size_t uid = static_cast<size_t>(id);
                        if (vidx.is_eos[uid] || vidx.is_special[uid]) continue;
                        const std::string_view raw = vidx.token_bytes(id);
                        if (raw.size() == 1u) {
                            mark_allowed(uid);
                            continue;
                        }
                        if (use_b2 && !b2_ok[static_cast<unsigned char>(raw[1])]) continue;
                        probe = st1;
                        bool ok = true;
                        for (size_t k = 1; k < raw.size(); ++k) {
                            if (!step_state_byte(probe, static_cast<unsigned char>(raw[k]))) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) mark_allowed(uid);
                    }

                    for (const auto& entry : ws_bucket) {
                        const size_t uid = static_cast<size_t>(entry.id);
                        const std::string_view raw = vidx.token_bytes(entry.id);
                        const size_t next_off = static_cast<size_t>(entry.non_ws_off) + 1u;
                        if (next_off >= raw.size()) {
                            mark_allowed(uid);
                            continue;
                        }
                        if (use_b2 && !b2_ok[static_cast<unsigned char>(raw[next_off])]) continue;
                        probe = st1;
                        bool ok = true;
                        for (size_t k = next_off; k < raw.size(); ++k) {
                            if (!step_state_byte(probe, static_cast<unsigned char>(raw[k]))) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) mark_allowed(uid);
                    }
                }
            } else {
                // General path (ObjInKey, constrained InString, InLiteral, Number, escapes):
                // 1. Probe live first bytes with a reused `probe`
                std::array<uint8_t, 256> first_byte_ok{};
                std::array<JsonFsmSnapshot, 256> after_first;
                for (int b = 0; b < 256; ++b) {
                    if (vidx.first_byte_buckets[static_cast<size_t>(b)].empty()) continue;
                    probe = st;
                    if (step_state_byte(probe, static_cast<unsigned char>(b))) {
                        first_byte_ok[static_cast<size_t>(b)] = 1u;
                        after_first[static_cast<size_t>(b)] = std::move(probe);
                    }
                }

                // 2. Filter multi-byte tokens with a 1-ns `b2_ok[raw[1]]` lookup before cloning `st1`.
                //    Fast path for Number phases (NumZero/NumIntDigits/NumFracDigits/NumExpDigits):
                //    if whitespace closes the number into a `ws_self_loop` parent state, handle ALL
                //    100K+ whitespace-leading tokens via `ws_only_mask` + `ws_then_byte_buckets` in O(1)!
                const bool ws_transitions_to_loop =
                    first_byte_ok[' '] && first_byte_ok['\t'] && first_byte_ok['\r'] && first_byte_ok['\n'] &&
                    is_ws_loop_state(after_first[' ']) &&
                    after_first[' '].threads == after_first['\t'].threads &&
                    after_first[' '].threads == after_first['\r'].threads &&
                    after_first[' '].threads == after_first['\n'].threads;

                std::array<uint8_t, 256> b2_ok{};
                if (ws_transitions_to_loop) {
                    const JsonFsmSnapshot& ws_st = after_first[' '];
                    for (size_t w = 0; w < n_words; ++w) {
                        const uint32_t add = vidx.ws_only_mask[w] & ~bitmask_out[w];
                        if (add) {
                            bitmask_out[w] |= add;
                            uint32_t tmp = add;
                            while (tmp) {
                                ++allowed_cnt;
                                tmp &= (tmp - 1u);
                            }
                            if (allowed_cnt == 1u) last_allowed = vidx.ws_only_last;
                        }
                    }
                    std::array<uint8_t, 256> ws_next_ok{};
                    std::array<JsonFsmSnapshot, 256> ws_after;
                    for (int nw = 0; nw < 256; ++nw) {
                        if (json_fsm_detail::is_json_ws(static_cast<unsigned char>(nw))) continue;
                        if (vidx.ws_then_byte_buckets[static_cast<size_t>(nw)].empty()) continue;
                        probe = ws_st;
                        if (step_state_byte(probe, static_cast<unsigned char>(nw))) {
                            ws_next_ok[static_cast<size_t>(nw)] = 1u;
                            ws_after[static_cast<size_t>(nw)] = std::move(probe);
                        }
                    }
                    for (int nw = 0; nw < 256; ++nw) {
                        if (!ws_next_ok[static_cast<size_t>(nw)]) continue;
                        const auto& ws_bucket = vidx.ws_then_byte_buckets[static_cast<size_t>(nw)];
                        const JsonFsmSnapshot& st2 = ws_after[static_cast<size_t>(nw)];
                        const bool use_b2 = (ws_bucket.size() > 24u);
                        if (use_b2) compute_b2_filter(st2, b2_ok);
                        for (const auto& entry : ws_bucket) {
                            const size_t uid = static_cast<size_t>(entry.id);
                            const std::string_view raw = vidx.token_bytes(entry.id);
                            const size_t next_off = static_cast<size_t>(entry.non_ws_off) + 1u;
                            if (next_off >= raw.size()) {
                                mark_allowed(uid);
                                continue;
                            }
                            if (use_b2 && !b2_ok[static_cast<unsigned char>(raw[next_off])]) continue;
                            probe = st2;
                            bool ok = true;
                            for (size_t k = next_off; k < raw.size(); ++k) {
                                if (!step_state_byte(probe, static_cast<unsigned char>(raw[k]))) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) mark_allowed(uid);
                        }
                    }
                }

                for (int b = 0; b < 256; ++b) {
                    if (!first_byte_ok[static_cast<size_t>(b)]) continue;
                    if (ws_transitions_to_loop && json_fsm_detail::is_json_ws(static_cast<unsigned char>(b))) continue;
                    const auto& bucket = vidx.first_byte_buckets[static_cast<size_t>(b)];
                    const JsonFsmSnapshot& st1 = after_first[static_cast<size_t>(b)];
                    const bool use_b2 = (bucket.size() > 24u);
                    if (use_b2) compute_b2_filter(st1, b2_ok);

                    for (int32_t id : bucket) {
                        const size_t uid = static_cast<size_t>(id);
                        if (vidx.is_eos[uid] || vidx.is_special[uid]) continue;
                        const std::string_view raw = vidx.token_bytes(id);
                        if (raw.size() == 1u) {
                            mark_allowed(uid);
                            continue;
                        }
                        if (use_b2 && !b2_ok[static_cast<unsigned char>(raw[1])]) continue;
                        probe = st1;
                        bool ok = true;
                        for (size_t k = 1; k < raw.size(); ++k) {
                            if (!step_state_byte(probe, static_cast<unsigned char>(raw[k]))) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) mark_allowed(uid);
                    }
                }
            }
        }

        // 3. EOS tokens allowed iff FSM is in an accepting final state
        if (is_state_accepting(st)) {
            for (int32_t eid : vidx.eos_ids) {
                mark_allowed(static_cast<size_t>(eid));
            }
        }

        // 4. Optional thinking-open token allowed at token 0 before any JSON byte is emitted
        if (st.thinking_phase == json_fsm_detail::ThinkingPhase::JsonActive &&
            st.at_start && opt_open_think_tok_ >= 0 &&
            static_cast<size_t>(opt_open_think_tok_) < vsz) {
            mark_allowed(static_cast<size_t>(opt_open_think_tok_));
        }

        const int32_t single_tok = (allowed_cnt == 1u) ? last_allowed : -1;
        if (single_tok_out) *single_tok_out = single_tok;
        if (cache_) cache_->insert(skey, bitmask_out, allowed_cnt, single_tok);
        return allowed_cnt;
    }
};

// Safely trims a `GrammarSpecPlan` down to at most `max_k` draft tokens while keeping
// `row_states` (`size = 1 + draft_tokens.size()`) and `reaches_eos` exact.
inline void trim_grammar_spec_plan(GrammarSpecPlan& plan, int max_k) {
    const int k_clamped = (max_k > 0) ? max_k : 0;
    if (static_cast<int>(plan.draft_tokens.size()) > k_clamped) {
        plan.draft_tokens.resize(static_cast<size_t>(k_clamped));
        if (plan.from_forced_bridge.size() > static_cast<size_t>(k_clamped)) {
            plan.from_forced_bridge.resize(static_cast<size_t>(k_clamped));
        }
        if (plan.row_states.size() > static_cast<size_t>(k_clamped + 1)) {
            plan.row_states.resize(static_cast<size_t>(k_clamped + 1));
        }
        plan.reaches_eos = (!plan.row_states.empty() && plan.row_states.back().finished_eos);
    }
}

// Fairly trims per-slot draft counts `slot_k[0..n_slots-1]` so `sum(1 + slot_k[i]) <= max_verify_rows`.
// If `slot_plans` is non-null, keeps each `slot_plans[i]` trimmed to `slot_k[i]` in lockstep.
inline int clamp_batch_grammar_verify_rows(
    int n_slots,
    int32_t* slot_k,
    int max_verify_rows,
    GrammarSpecPlan* slot_plans = nullptr)
{
    int total_rows = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (slot_k[i] < 0) slot_k[i] = 0;
        total_rows += 1 + slot_k[i];
    }
    while (total_rows > max_verify_rows) {
        int best_i = -1;
        int32_t best_k = 0;
        for (int i = 0; i < n_slots; ++i) {
            if (slot_k[i] > best_k) {
                best_k = slot_k[i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        --slot_k[best_i];
        --total_rows;
    }
    if (slot_plans != nullptr) {
        for (int i = 0; i < n_slots; ++i) {
            if (!slot_plans[i].draft_tokens.empty()) {
                trim_grammar_spec_plan(slot_plans[i], slot_k[i]);
            }
        }
    }
    return total_rows;
}

// Attempts a zero-drafter-latency deterministic forced-bridge plan for an active FSM slot.
// Returns true and populates `out_plan` when pure-bridge should bypass neural drafting
// (always when `!has_neural_drafter` and >=1 bridge token exists, or when `>= min_bridge_skip_drafter`
// tokens or EOS is reached). Otherwise leaves `out_plan` empty and returns false.
inline bool try_build_pure_bridge_plan(
    const JsonSchemaFsm& fsm,
    int max_k,
    bool has_neural_drafter,
    GrammarSpecPlan& out_plan,
    int min_bridge_skip_drafter = 4)
{
    out_plan = GrammarSpecPlan{};
    if (max_k <= 0 || fsm.is_dead() || fsm.is_finished() || fsm.in_thinking_prefix()) {
        return false;
    }
    GrammarSpecPlan bplan = fsm.build_spec_plan(
        nullptr, 0, max_k, nullptr,
        /*allow_bridge_stitch=*/true,
        /*allow_schema_key_order=*/!has_neural_drafter);
    const int nb = static_cast<int>(bplan.draft_tokens.size());
    if ((!has_neural_drafter && nb >= 1) ||
        (nb >= min_bridge_skip_drafter) ||
        (nb >= 1 && bplan.reaches_eos)) {
        out_plan = std::move(bplan);
        return true;
    }
    return false;
}

} // namespace optc
