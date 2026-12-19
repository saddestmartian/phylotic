// L0 CPU test for ITokenizer & Qwen4Tokenizer:
//   - Exact token-for-token parity against mini_tokenizer.json / mini_tok_ref.json (or custom --tokenizer / --ref)
//   - P0-2 Check 10 invariant: len(tok.encode(think_wrap_str)) <= 20
//   - parse_special=false literal encoding & skip_special=true decoding
//   - decode_stream_piece UTF-8 carry across split 2/3/4-byte sequences (zero U+FFFD!)
//   - P1-5 regressions: '}' inside added_tokens "content" and "special": false respected

#include "optc/json_mini.hpp"
#include "optc/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, \
                         #cond);                                                         \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

static void test_factory() {
    auto t1 = create_tokenizer("qwen4_bpe");
    CHECK(t1 != nullptr);
    CHECK(std::string(t1->tokenizer_kind()) == "qwen4_bpe");

    auto t2 = create_tokenizer("");
    CHECK(t2 != nullptr);
    CHECK(std::string(t2->tokenizer_kind()) == "qwen4_bpe");

    bool threw = false;
    try {
        (void)create_tokenizer("unsupported_tokenizer_kind");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    std::printf("[PASS] create_tokenizer() factory checks\n");
}

static void test_stream_utf8_carry(const ITokenizer& tok) {
    // 1. Stream all tokens of a multi-byte UTF-8 string containing 2-byte, 3-byte (CJK), and 4-byte (emoji) chars
    const std::string utf8_sample = "caf\xC3\xA9 \xCF\x80 \xE2\x89\x88 3.14 \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80";
    const auto ids = tok.encode(utf8_sample, false, true);
    CHECK(!ids.empty());

    std::string carry;
    std::string streamed;
    for (int32_t id : ids) {
        const std::string piece = tok.decode_stream_piece(id, carry);
        // Every flushed piece must be valid UTF-8 (json_escape replaces malformed UTF-8 with U+FFFD)
        const std::string escaped = json_escape(piece);
        CHECK(escaped.find("\xEF\xBF\xBD") == std::string::npos);
        streamed += piece;
    }
    CHECK(carry.empty());
    CHECK(streamed == utf8_sample);

    // 2. Explicitly verify split 3-byte CJK (U+4F60 = E4 BD A0) and 4-byte emoji (U+1F680 = F0 9F 9A 80)
    //    across individual byte tokens when those single-byte tokens exist in the vocab (mini_tokenizer has 0..255).
    const auto cjk_ids = tok.encode("\xE4\xBD\xA0", false, false);
    const auto emoji_ids = tok.encode("\xF0\x9F\x9A\x80", false, false);
    if (cjk_ids.size() >= 2) {
        std::string c;
        std::string acc;
        for (size_t k = 0; k < cjk_ids.size(); ++k) {
            std::string p = tok.decode_stream_piece(cjk_ids[k], c);
            if (k + 1 < cjk_ids.size()) {
                CHECK(p.empty());
                CHECK(!c.empty());
            }
            CHECK(json_escape(p).find("\xEF\xBF\xBD") == std::string::npos);
            acc += p;
        }
        CHECK(c.empty());
        CHECK(acc == "\xE4\xBD\xA0");
    }
    if (emoji_ids.size() >= 2) {
        std::string c;
        std::string acc;
        for (size_t k = 0; k < emoji_ids.size(); ++k) {
            std::string p = tok.decode_stream_piece(emoji_ids[k], c);
            if (k + 1 < emoji_ids.size()) {
                CHECK(p.empty());
                CHECK(!c.empty());
            }
            CHECK(json_escape(p).find("\xEF\xBF\xBD") == std::string::npos);
            acc += p;
        }
        CHECK(c.empty());
        CHECK(acc == "\xF0\x9F\x9A\x80");
    }

    // 3. Direct carry helper verification for 2-byte, 3-byte, 4-byte split across arbitrary chunk boundaries
    {
        std::string c;
        CHECK(detail::flush_utf8_stream_carry(c, "A\xE4") == "A");
        CHECK(c.size() == 1);
        CHECK(detail::flush_utf8_stream_carry(c, "\xBD") == "");
        CHECK(c.size() == 2);
        CHECK(detail::flush_utf8_stream_carry(c, "\xA0\xF0\x9F") == "\xE4\xBD\xA0");
        CHECK(c.size() == 2);
        CHECK(detail::flush_utf8_stream_carry(c, "\x9A\x80Z") == "\xF0\x9F\x9A\x80Z");
        CHECK(c.empty());
    }

    std::printf("[PASS] decode_stream_piece() multi-byte UTF-8 carry (zero U+FFFD)\n");
}

static void test_added_tokens_p15_regressions() {
    // Regression for P1-5:
    //   1) '}' inside added_tokens "content" must NOT truncate the JSON object
    //   2) "special": false must NOT mark the entry in is_special_id_ / special_tokens_
    const std::string mini_json = R"({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "<|brace}|>", "special": true},
            {"id": 11, "content": "{non_special}", "special": false},
            {"id": 12, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4,
                "{": 5, "}": 6, "_": 7, "<": 8, "|": 9,
                "r": 13, ">": 14
            },
            "merges": []
        }
    })";

    const auto tmp_path = std::filesystem::temp_directory_path() / "phylotic_test_tok_p15_reg.json";
    struct TempCleanup {
        std::filesystem::path p;
        ~TempCleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_path};

    {
        std::ofstream wf(tmp_path, std::ios::binary | std::ios::trunc);
        CHECK(wf.good());
        wf.write(mini_json.data(), static_cast<std::streamsize>(mini_json.size()));
    }

    Qwen4Tokenizer tok;
    CHECK(tok.load_from_file(tmp_path.string()));

    // Verify '}' inside "content" parsed cleanly AND subsequent entries parsed cleanly
    CHECK(tok.token_to_id("<|brace}|>") == 10);
    CHECK(tok.is_special_token(10));
    CHECK((tok.encode("<|brace}|>", false, true) == std::vector<int32_t>{10}));
    // With parse_special=false, special token <|brace}|> must NOT match ID 10
    {
        const auto ns = tok.encode("<|brace}|>", false, false);
        CHECK(ns.size() > 1);
        for (int32_t tid : ns) CHECK(tid != 10);
        CHECK(tok.decode(ns, false) == "<|brace}|>");
    }

    CHECK(tok.token_to_id("<|im_end|>") == 12);
    CHECK(tok.is_special_token(12));
    CHECK((tok.encode("<|im_end|>", false, true) == std::vector<int32_t>{12}));
    const auto eos = tok.eos_token_ids();
    CHECK(eos.size() == 1 && eos[0] == 12);

    // Verify "special": false is NOT marked special and NOT skipped by decode(skip_special=true),
    // while still encoding/decoding as a non-special added token (matching HF AddedVocabulary for <think>/</think>)
    CHECK(tok.token_to_id("{non_special}") == 11);
    CHECK(!tok.is_special_token(11));
    CHECK(tok.decode({11}, true) == "{non_special}");
    CHECK(tok.decode({10, 11, 12}, true) == "{non_special}");
    CHECK((tok.encode("{non_special}", false, true) == std::vector<int32_t>{11}));
    CHECK((tok.encode("{non_special}", false, false) == std::vector<int32_t>{11}));

    std::printf("[PASS] P1-5 regressions ('}' inside added_tokens content + \"special\": false)\n");
}

int main(int argc, char** argv) {
    std::string tok_path = "tests/fixtures/mini_tokenizer.json";
    std::string ref_path = "tests/fixtures/mini_tok_ref.json";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tokenizer" && i + 1 < argc) {
            tok_path = argv[++i];
        } else if (arg == "--ref" && i + 1 < argc) {
            ref_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--tokenizer <path>] [--ref <path>]\n", argv[0]);
            return 2;
        }
    }

    test_factory();
    test_added_tokens_p15_regressions();

    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<ITokenizer> tok = create_tokenizer("qwen4_bpe");
    CHECK(tok->load_from_file(tok_path));
    auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[TOK LOAD] Loaded %s (vocab=%zu) in %.2f ms\n",
                tok_path.c_str(), tok->vocab_size(), load_ms);
    CHECK(tok->vocab_size() > 0);
    CHECK(tok->bos_token_id() == -1);

    // Also verify legacy Qwen4Tokenizer::load_from_json() compatibility wrapper
    {
        Qwen4Tokenizer legacy_tok;
        CHECK(legacy_tok.load_from_json(tok_path));
        CHECK(legacy_tok.vocab_size() == tok->vocab_size());
    }

    // Parse reference fixture via json_mini.hpp
    std::ifstream rf(ref_path, std::ios::binary);
    CHECK(rf.good());
    const std::string ref_s((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    JsonVal ref_root;
    CHECK(parse_json_root_public(ref_s, ref_root));
    CHECK(ref_root.kind == JsonVal::JArr);
    CHECK(!ref_root.arr.empty());

    size_t idx = 0;
    for (const auto& entry : ref_root.arr) {
        CHECK(entry.kind == JsonVal::JObj);
        const JsonVal* tv = entry.get("text");
        const JsonVal* iv = entry.get("ids");
        CHECK(tv && tv->kind == JsonVal::JStr);
        CHECK(iv && iv->kind == JsonVal::JArr);

        std::vector<int32_t> ref_ids;
        ref_ids.reserve(iv->arr.size());
        for (const auto& id_node : iv->arr) {
            CHECK(id_node.kind == JsonVal::JNum && id_node.has_u64);
            ref_ids.push_back(static_cast<int32_t>(id_node.u64));
        }

        const auto got = tok->encode(tv->str);
        const auto dec = tok->decode(got, false);
        for (int32_t id : got) {
            CHECK(id >= 0 && static_cast<size_t>(id) < tok->vocab_size());
        }
        const bool ids_ok = (got == ref_ids);
        const bool dec_ok = (dec == tv->str);
        std::printf("  [Prompt %zu] len=%zu/%zu ids=%s | roundtrip_decode=%s\n",
                    idx, got.size(), ref_ids.size(), ids_ok ? "EXACT" : "DIFF", dec_ok ? "EXACT" : "DIFF");
        if (!ids_ok) {
            std::fprintf(stderr, "    REF:");
            for (int32_t x : ref_ids) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n    GOT:");
            for (int32_t x : got) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n");
        }
        CHECK(ids_ok);
        CHECK(dec_ok);
        ++idx;
    }

    // P0-2 Check 10 invariant: think_wrap_str MUST encode to <= 20 tokens!
    {
        const std::string think_wrap_str =
            "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
        const auto wrap_ids = tok->encode(think_wrap_str);
        std::printf("[P0-2] think_wrap_str encoded to %zu tokens (limit <= 20)\n", wrap_ids.size());
        CHECK(wrap_ids.size() <= 20);
        CHECK(tok->decode(wrap_ids, false) == think_wrap_str);
    }

    // parse_special=false must treat <|im_start|> as literal text, not special token ID
    {
        const int32_t im_start_id = tok->token_to_id("<|im_start|>");
        const int32_t im_end_id = tok->token_to_id("<|im_end|>");
        CHECK(im_start_id >= 0 && tok->is_special_token(im_start_id));
        CHECK(im_end_id >= 0 && tok->is_special_token(im_end_id));

        const auto eos = tok->eos_token_ids();
        bool found_im_end = false;
        for (int32_t e : eos) {
            if (e == im_end_id) found_im_end = true;
        }
        CHECK(found_im_end);

        const auto with_spec = tok->encode("<|im_start|>hi", false, true);
        CHECK(!with_spec.empty() && with_spec[0] == im_start_id);
        CHECK(tok->decode(with_spec, true) == "hi");

        const auto no_spec = tok->encode("<|im_start|>hi", false, false);
        CHECK(no_spec.size() > with_spec.size());
        for (int32_t tid : no_spec) {
            CHECK(tid != im_start_id);
        }
        CHECK(tok->decode(no_spec, false) == "<|im_start|>hi");
        std::printf("[PASS] parse_special=false literal encoding & skip_special=true decode\n");
    }

    test_stream_utf8_carry(*tok);

    // Throughput smoke check
    {
        std::string big;
        big.reserve(100000);
        for (int i = 0; i < 1200; ++i) {
            big += "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n";
        }
        auto b0 = std::chrono::steady_clock::now();
        const auto big_ids = tok->encode(big);
        auto b1 = std::chrono::steady_clock::now();
        const double enc_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
        CHECK(!big_ids.empty());
        CHECK(tok->decode(big_ids, false) == big);
        std::printf("[BENCH] Encoded %.1f KB -> %zu tokens in %.2f ms\n",
                    big.size() / 1024.0, big_ids.size(), enc_ms);
    }

    std::printf("[PASS] ALL test_tokenizer checks passed (%zu/%zu reference prompts exact)!\n", idx, idx);
    return 0;
}
