// L0 CPU test for ITokenizer & Qwen4Tokenizer:
//   - Exact token-for-token parity against mini_tokenizer.json / mini_tok_ref.json (or custom --tokenizer / --ref)
//   - P0-2 Check 10 invariant: len(tok.encode(think_wrap_str)) <= 20
//   - parse_special=false literal encoding & skip_special=true decoding
//   - decode_stream_piece UTF-8 carry across split 2/3/4-byte sequences (zero U+FFFD!)
//   - P1-5 regressions: '}' inside added_tokens "content" and "special": false respected

#include "optc/chat_template.hpp"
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
#include <thread>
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

    auto t3 = create_tokenizer("muse_bpe");
    CHECK(t3 != nullptr);
    CHECK(std::string(t3->tokenizer_kind()) == "muse_bpe");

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

static void test_muse_tokenizer_parity_and_perf(const std::string& fixtures_dir) {
    const auto base = fixtures_dir.empty() ? std::filesystem::path("tests/fixtures") : std::filesystem::path(fixtures_dir);
    const std::string muse_tok_path = (base / "mini_muse_tokenizer.json").string();
    const std::string muse_ref_path = (base / "mini_muse_tok_ref.json").string();
    if (!std::filesystem::exists(muse_tok_path) || !std::filesystem::exists(muse_ref_path)) {
        std::fprintf(stderr, "[FAIL] Missing Muse tokenizer fixtures: %s / %s\n",
                     muse_tok_path.c_str(), muse_ref_path.c_str());
        std::abort();
    }

    auto tok = create_tokenizer("muse_bpe");
    CHECK(tok->load_from_file(muse_tok_path));
    CHECK(tok->vocab_size() == 512);
    CHECK(tok->bos_token_id() == 504);

    // Canonical EOS must contain <|end_of_text|> (505) and <|eot|> (507), and MUST NOT contain <|eom|> (506)!
    const auto eos = tok->eos_token_ids();
    CHECK((eos == std::vector<int32_t>{505, 507}));
    CHECK(tok->token_to_id("<|eom|>") == 506);
    CHECK(tok->is_special_token(506));

    // add_bos=true prepends 504; add_bos=false does NOT double-prepend BOS
    const auto with_bos = tok->encode("Hello", /*add_bos=*/true, /*parse_special=*/true);
    const auto no_bos = tok->encode("Hello", /*add_bos=*/false, /*parse_special=*/true);
    CHECK(!with_bos.empty() && with_bos[0] == 504);
    CHECK(with_bos.size() == no_bos.size() + 1);

    // Verify 3-digit grouping `\p{N}{1,3}` ("1234567" -> single merged token "123" + "456" + "7")
    const int32_t id_123 = tok->token_to_id("123");
    const int32_t id_456 = tok->token_to_id("456");
    CHECK(id_123 >= 256 && id_456 >= 256);
    const auto num_ids = tok->encode("1234567", false, true);
    CHECK(num_ids.size() == 3 && num_ids[0] == id_123 && num_ids[1] == id_456);

    // Exact token-for-token parity against Rust HF `tokenizers` reference fixture
    std::ifstream rf(muse_ref_path, std::ios::binary);
    CHECK(rf.good());
    const std::string ref_s((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    JsonVal ref_root;
    CHECK(parse_json_root_public(ref_s, ref_root));
    CHECK(ref_root.kind == JsonVal::JArr && !ref_root.arr.empty());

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

        const auto got = tok->encode(tv->str, false, true);
        const auto dec = tok->decode(got, false);
        if (got != ref_ids) {
            std::fprintf(stderr, "[FAIL] Muse prompt %zu mismatch for text: %s\n  REF:", idx, tv->str.c_str());
            for (int32_t x : ref_ids) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n  GOT:");
            for (int32_t x : got) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n");
            std::abort();
        }
        CHECK(dec == tv->str);
        ++idx;
    }

    // parse_special=false & skip_special=true checks
    const auto sp_on = tok->encode("<|start|>hi<|eot|>", false, true);
    const auto sp_off = tok->encode("<|start|>hi<|eot|>", false, false);
    CHECK(sp_on.front() == 509 && sp_on.back() == 507);
    CHECK(tok->decode(sp_on, true) == "hi");
    CHECK(sp_off.size() > sp_on.size());
    for (int32_t id : sp_off) CHECK(id != 509 && id != 507);
    CHECK(tok->decode(sp_off, false) == "<|start|>hi<|eot|>");

    test_stream_utf8_carry(*tok);

    // O(N) fast `<|...|>` lookup benchmark with 2,048 reserved special tokens (real Muse count!)
    {
        std::string big_tok_json = "{\"version\":\"1.0\",\"added_tokens\":[";
        for (int s = 0; s < 2048; ++s) {
            if (s > 0) big_tok_json += ",";
            std::string nm = (s == 0) ? "<|begin_of_text|>"
                           : (s == 1) ? "<|end_of_text|>"
                           : (s == 8) ? "<|eot|>"
                           : ("<|reserved_special_token_" + std::to_string(s) + "|>");
            big_tok_json += "{\"id\":" + std::to_string(256 + s) + ",\"content\":\"" + nm + "\",\"special\":true}";
        }
        big_tok_json += "],\"model\":{\"type\":\"BPE\",\"vocab\":{";
        for (int c = 33; c <= 126; ++c) {
            if (c > 33) big_tok_json += ",";
            std::string ch(1, static_cast<char>(c));
            big_tok_json += "\"" + json_escape(ch) + "\":" + std::to_string(c);
        }
        big_tok_json += ",\"\xC4\xA0\":32},\"merges\":[]}}";

        const auto tmp_p = std::filesystem::temp_directory_path() / "phylotic_test_muse_2048_spec.json";
        struct Cleanup {
            std::filesystem::path p;
            ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
        } cleanup{tmp_p};
        {
            std::ofstream wf(tmp_p, std::ios::binary | std::ios::trunc);
            CHECK(wf.good());
            wf.write(big_tok_json.data(), static_cast<std::streamsize>(big_tok_json.size()));
        }

        MuseTokenizer m2k;
        CHECK(m2k.load_from_file(tmp_p.string()));
        CHECK(m2k.bos_token_id() == 256);
        CHECK((m2k.eos_token_ids() == std::vector<int32_t>{257, 264}));

        std::string payload;
        payload.reserve(65536);
        for (int k = 0; k < 1000; ++k) {
            payload += "Hello world 123456 <|reserved_special_token_1818|> fast path check ";
        }
        auto t0 = std::chrono::steady_clock::now();
        const auto ids = m2k.encode(payload, false, true);
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(!ids.empty());
        CHECK(m2k.decode(ids, false) == payload);
        CHECK(ms < 1000.0); // O(N) lookup must stay well under 1s (typically ~5-20ms)
        std::printf("[PASS] MuseTokenizer parity (%zu/%zu HF exact) + 2,048-special O(N) bench (%.1f KB in %.2f ms)\n",
                    idx, idx, payload.size() / 1024.0, ms);
    }

    // M3 P1-3: Multi-turn incremental prefix cache bit-exactness + 64K-token encode/decode bench + thread-safety
    {
        auto fresh_encode = [&](std::string_view text, bool add_bos, bool parse_special) {
            MuseTokenizer fresh;
            CHECK(fresh.load_from_file(muse_tok_path));
            return fresh.encode(text, add_bos, parse_special);
        };

        // 1) Synthetic >=64K-token realistic multi-turn Muse prompt
        std::string turn1 =
            "<|begin_of_text|><|start|>system<|message|>You are an open source large language model. "
            "Reasoning strength: 512.<|eot|><|start|>user<|message|>";
        const std::string block =
            "The quick brown fox jumps over the lazy dog 1234567890. "
            "def compute_attention(q, k, v, mask=None):\n"
            "    # Compute scaled dot-product attention for 64K context window\n"
            "    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)\n"
            "    return softmax(scores) @ v\n\n";
        while (turn1.size() < 90000) {
            turn1 += block;
        }
        turn1 += "<|eot|><|start|>assistant";

        const std::string turn2 = turn1 +
            " to=self<|message|>Reviewing the 64K context carefully.<|eom|>"
            "<|start|>assistant to=user<|message|>The attention function looks clean.<|eot|>"
            "<|start|>user<|message|>Now summarize section 42 and optimize it.<|eot|><|start|>assistant";

        const std::string turn3 = turn2 +
            " to=self<|message|>Drafting final optimization notes.<|eom|>"
            "<|start|>assistant to=user<|message|>Use tiled FlashAttention.<|eot|>"
            "<|start|>user<|message|>Thanks!<|eot|><|start|>assistant";

        // Mid-prompt divergence (mutates content halfway through turn1)
        std::string diverged = turn2;
        const size_t mid = turn1.size() / 2;
        diverged[mid] = (diverged[mid] == 'X') ? 'Y' : 'X';

        MuseTokenizer cached_tok;
        CHECK(cached_tok.load_from_file(muse_tok_path));

        auto t0 = std::chrono::steady_clock::now();
        const auto ids1_cached = cached_tok.encode(turn1, false, true);
        auto t1 = std::chrono::steady_clock::now();
        const double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(ids1_cached.size() >= 65536);

        auto t2 = std::chrono::steady_clock::now();
        const auto ids2_cached = cached_tok.encode(turn2, false, true);
        auto t3 = std::chrono::steady_clock::now();
        const double incr_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        // Bit-exact verification vs fresh uncached tokenizer on Turn 1, Turn 2, Turn 3, exact repeat, and mid-prompt edit
        const auto ids2_fresh = fresh_encode(turn2, false, true);
        CHECK(ids2_cached == ids2_fresh);
        CHECK(cached_tok.encode(turn2, false, true) == ids2_fresh); // exact repeat hit
        CHECK(cached_tok.encode(turn3, false, true) == fresh_encode(turn3, false, true));
        CHECK(cached_tok.encode(diverged, false, true) == fresh_encode(diverged, false, true));
        CHECK(cached_tok.encode(turn2, true, true) == fresh_encode(turn2, true, true));
        CHECK(cached_tok.encode(turn2, false, false) == fresh_encode(turn2, false, false));

        // O(1) decode_token() throughput & exact roundtrip over all >=64K tokens
        auto d0 = std::chrono::steady_clock::now();
        std::string rebuilt;
        rebuilt.reserve(turn2.size());
        for (int32_t id : ids2_cached) {
            rebuilt += cached_tok.decode_token(id);
        }
        auto d1 = std::chrono::steady_clock::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
        CHECK(rebuilt == turn2);
        CHECK(cached_tok.decode(ids2_cached, false) == turn2);

        // Concurrent multi-threaded lock-safety stress test on shared MuseTokenizer
        std::vector<std::thread> workers;
        for (int w = 0; w < 4; ++w) {
            workers.emplace_back([&, w]() {
                const std::string& p = (w % 2 == 0) ? turn2 : turn3;
                const auto& expected = (w % 2 == 0) ? ids2_fresh : fresh_encode(turn3, false, true);
                for (int r = 0; r < 3; ++r) {
                    const auto got = cached_tok.encode(p, false, true);
                    CHECK(got == expected);
                    CHECK(cached_tok.decode_token(got.front()) == "<|begin_of_text|>");
                }
            });
        }
        for (auto& th : workers) th.join();

        std::printf("[BENCH] Muse 64K (%zu toks): cold=%.3f ms | Turn2 incremental=%.3f ms | decode_token=%.3f ms (100%% bit-exact)\n",
                    ids2_cached.size(), cold_ms, incr_ms, dec_ms);
    }

    // M3 P1-3: MuseChatTemplate single-pass escape & tool-parse byte-exact oracle parity
    {
        auto oracle_esc = [](std::string s) {
            muse_detail::replace_all_inplace(s, "<|", "< |");
            muse_detail::replace_all_inplace(s, "<image>", "< image>");
            muse_detail::replace_all_inplace(s, "<video>", "< video>");
            return s;
        };
        auto oracle_esc_header = [&](std::string s) {
            s = oracle_esc(std::move(s));
            for (char& c : s) if (c == '\r' || c == '\n') c = ' ';
            return s;
        };
        auto oracle_esc_attr = [&](std::string s) {
            s = oracle_esc_header(std::move(s));
            muse_detail::replace_all_inplace(s, "&", "&amp;");
            muse_detail::replace_all_inplace(s, "\"", "&quot;");
            muse_detail::replace_all_inplace(s, "'", "&#39;");
            muse_detail::replace_all_inplace(s, "<", "&lt;");
            muse_detail::replace_all_inplace(s, ">", "&gt;");
            return s;
        };

        const std::vector<std::string> edge_cases = {
            "",
            "plain text without tags",
            "<|eot|><|start|><image><video>",
            "<<|<|<image><|><video>><imagex><videox>",
            "line1\r\nline2\n<|tag|> & \"quoted\" 'single' <a href=\"x\">",
            "Reasoning effort Reasoning Effort reasoning effort REASONING EFFORT"
        };
        for (const auto& s : edge_cases) {
            CHECK(muse_detail::esc(s) == oracle_esc(s));
            CHECK(muse_detail::esc_header(s) == oracle_esc_header(s));
            CHECK(muse_detail::esc_attr(s) == oracle_esc_attr(s));
        }

        // Verify multi-tool (20 tools, 20 tool-call turns) resolves every tool_call_id cleanly
        std::vector<std::string> tools;
        for (int i = 0; i < 20; ++i) {
            tools.push_back(
                R"({"type":"function","function":{"name":"fn_)" + std::to_string(i) +
                R"(","description":"Tool )" + std::to_string(i) +
                R"( with <|x|>","parameters":{"type":"object","properties":{"p":{"type":"string"}}}}})");
        }
        std::vector<ChatMessage> msgs;
        msgs.push_back({"system", "Check Reasoning effort & <|sys|> <image> <video>.", "", "", {}});
        msgs.push_back({"user", "Run all tools on <|user|> data.", "", "", {}});
        for (int i = 0; i < 20; ++i) {
            msgs.push_back({"assistant", "", "Step " + std::to_string(i), "",
                            {{"cid_" + std::to_string(i), "fn_" + std::to_string(i), R"({"p":"v"})"}}});
            msgs.push_back({"tool", "out_" + std::to_string(i), "", "cid_" + std::to_string(i), {}});
        }
        const std::string formatted = format_muse_chat_prompt(msgs, true, tools);
        CHECK(formatted.find("Check Reasoning strength & < |sys|> < image> < video>.") != std::string::npos);
        CHECK(formatted.find("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., fn_0)\", \"user\".") != std::string::npos);
        for (int i = 0; i < 20; ++i) {
            const std::string expected_tool_hdr = "<|start|>tool fn_" + std::to_string(i) + "<|message|><tool_output name=\"fn_" + std::to_string(i) + "\">";
            CHECK(formatted.find(expected_tool_hdr) != std::string::npos);
        }
        std::printf("[PASS] MuseChatTemplate single-pass escaping + 20-tool O(1) index parity\n");
    }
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
    test_muse_tokenizer_parity_and_perf(std::filesystem::path(tok_path).parent_path().string());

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

    // Qwen4 multi-turn incremental prefix cache bit-exactness check (pipe + non-pipe added tokens)
    {
        Qwen4Tokenizer q_cached;
        CHECK(q_cached.load_from_file(tok_path));
        auto q_fresh_enc = [&](std::string_view s, bool parse_sp) {
            Qwen4Tokenizer f;
            CHECK(f.load_from_file(tok_path));
            return f.encode(s, false, parse_sp);
        };
        std::string qt1 = "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\n";
        for (int i = 0; i < 60; ++i) qt1 += "def fib(n): return n if n <= 1 else fib(n-1)+fib(n-2)\n";
        qt1 += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        const std::string qt2 = qt1 + "Let's verify.\n</think>\n\nDone.<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        const auto q1 = q_cached.encode(qt1, false, true);
        const auto q2 = q_cached.encode(qt2, false, true);
        CHECK(q1 == q_fresh_enc(qt1, true));
        CHECK(q2 == q_fresh_enc(qt2, true));
        CHECK(q_cached.encode(qt2, false, false) == q_fresh_enc(qt2, false));
        std::printf("[PASS] Qwen4Tokenizer incremental prefix cache bit-exactness\n");
    }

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
